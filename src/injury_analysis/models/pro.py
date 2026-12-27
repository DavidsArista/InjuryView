"""Pro stage routing, structured Astra requests and per-invocation spend checks."""

from __future__ import annotations

import base64
import json
import logging
import os

from openai import OpenAI, OpenAIError

from injury_analysis.constants import (
    ASTRA_MODEL,
    ASTRA_STAGES,
    DEFAULT_MUSE_MODEL,
    MUSE_BASE_URL,
    SOL_MODEL,
    STAGE_BLIND,
    STAGE_CANDIDATE,
    STAGE_EVIDENCE,
    STAGE_FINAL,
    STAGE_INVESTIGATE,
    STAGE_OBSERVER,
    STAGE_SECOND_LOOK,
)
from injury_analysis.errors import InjuryAnalysisError, RunStopped
from injury_analysis.models.model_adapter import ModelRequest
from injury_analysis.models.muse_adapter import MuseAdapter
from injury_analysis.models.openai_adapter import _media_type

logger = logging.getLogger(__name__)

# Standard USD per million tokens. Charge cached reads as fresh inputs for budgeting.
MUSE_STAGES = {STAGE_OBSERVER, STAGE_BLIND, STAGE_SECOND_LOOK, STAGE_CANDIDATE}
OUTPUT_LIMIT = {STAGE_EVIDENCE: 16000, STAGE_INVESTIGATE: 10000, STAGE_FINAL: 24000}


def _cost(model: str, inputs: int, outputs: int) -> float:
    if model == DEFAULT_MUSE_MODEL:
        return (inputs * 1.25 + outputs * 4.25) / 1_000_000
    if model == SOL_MODEL:
        long = inputs > 272_000
        return (inputs * (5 if long else 2.5) + outputs * (15 if long else 10)) / 1_000_000
    # Budget every short-context input at the higher 30-minute cache-write rate.
    if inputs > 272_000:
        return (inputs * 20 + outputs * 60) / 1_000_000
    return (inputs * 10 + outputs * 40) / 1_000_000


def _astra_input(request: ModelRequest, effort: str) -> dict:
    content = []
    for image in request.images:
        content.append({"type": "input_text", "text": image.label})
        data = base64.b64encode(image.path.read_bytes()).decode("ascii")
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": f"data:{_media_type(image.path.suffix)};base64,{data}",
            }
        )
    content.append({"type": "input_text", "text": request.user_text})
    return {
        "model": ASTRA_MODEL,
        "instructions": request.system,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": effort},
        "text": {
            "format": {
                "type": "json_schema",
                "name": request.stage,
                "strict": True,
                "schema": request.response_model.model_json_schema(),
            }
        },
    }


class ProRouter:
    """Each attempt, including a validation retry, shares the same budget."""

    def __init__(self, limit: float, *, muse, astra):
        self.limit = limit
        self.spent = 0.0
        self.muse = muse
        self.astra = astra
        self.last_usage: dict = {}

    @classmethod
    def from_env(cls, limit: float, judges_only: bool):
        key = os.environ.get("OPENAI_API_KEY")
        muse_key = os.environ.get("MODEL_API_KEY") or os.environ.get("MUSE_API_KEY")
        if not key or (not judges_only and not muse_key):
            raise RunStopped("Pro requires OPENAI_API_KEY and, for fresh evidence, MODEL_API_KEY.")
        muse = None
        if not judges_only:
            muse = MuseAdapter(
                DEFAULT_MUSE_MODEL,
                client=OpenAI(
                    api_key=muse_key,
                    base_url=MUSE_BASE_URL,
                    max_retries=0,
                ),
            )
        return cls(
            limit,
            muse=muse,
            astra=OpenAI(
                api_key=key,
                base_url="https://api.openai.com/v1",
                max_retries=0,
            ),
        )

    def _require(self, stage: str, amount: float):
        # Leave room for at least the two mandatory output allowances before buying observations.
        if stage in MUSE_STAGES:
            amount += sum(_cost(ASTRA_MODEL, 0, OUTPUT_LIMIT[s]) for s in (STAGE_EVIDENCE, STAGE_FINAL))
        elif stage != STAGE_FINAL:
            amount += _cost(ASTRA_MODEL, 0, OUTPUT_LIMIT[STAGE_FINAL])
        if self.spent + amount > self.limit:
            raise RunStopped(
                f"Pro budget stopped {stage} before generation. Estimated spend ${self.spent:.4f}, "
                f"required reserve ${amount:.4f}, limit ${self.limit:.2f}."
            )

    def _record(self, model: str, usage: dict | None):
        usage = usage or {}
        inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
        if type(inputs) is not int or type(outputs) is not int or min(inputs, outputs) < 0:
            raise RunStopped("Provider did not return token counts. Stopping to protect the budget.")
        cost = _cost(model, inputs, outputs)
        self.spent += cost
        logger.info("%s estimated cost $%.4f (total $%.4f of $%.2f)", model, cost, self.spent, self.limit)
        self.last_usage.update(usage, estimated_cost_usd=cost)
        if self.spent > self.limit:
            raise RunStopped("Reported usage exceeded the estimated budget. No further calls will run.")

    def complete(self, request: ModelRequest):
        stage = request.stage
        self.last_usage = {"generation_started": False}
        try:
            if stage in MUSE_STAGES and self.muse is not None:
                self.last_usage.update(provider="muse", model=DEFAULT_MUSE_MODEL)
                # Meta has no local tokenizer here. Allow a token per byte plus image overhead.
                text = (
                    request.system
                    + request.user_text
                    + json.dumps(request.response_model.model_json_schema())
                )
                inputs = len(text.encode()) + 4096 + sum(8192 + len(i.label.encode()) for i in request.images)
                self._require(stage, _cost(DEFAULT_MUSE_MODEL, inputs, 16000))
                self.last_usage["generation_started"] = True
                try:
                    result = self.muse.complete(request)
                except OpenAIError:
                    raise
                except Exception:
                    self._record(DEFAULT_MUSE_MODEL, self.muse.last_usage)
                    raise
                self._record(DEFAULT_MUSE_MODEL, self.muse.last_usage)
                return result
            if stage not in ASTRA_STAGES:
                raise RunStopped(f"No active Pro route for {stage}")
            effort = request.reasoning_effort or ASTRA_STAGES[stage]
            self.last_usage.update(provider="openai", model=ASTRA_MODEL, effort=effort)
            limit = OUTPUT_LIMIT[stage]
            self._require(stage, _cost(ASTRA_MODEL, 0, limit))
            payload = _astra_input(request, effort)
            count = self.astra.responses.input_tokens.count(**payload).input_tokens
            if not isinstance(count, int) or count <= 0:
                raise RunStopped("Missing Astra input token estimate. No generation started.")
            self._require(stage, _cost(ASTRA_MODEL, count + 512, limit))
            self.last_usage["generation_started"] = True
            response = self.astra.responses.create(**payload, max_output_tokens=limit, store=False)
            usage = response.usage
            self._record(
                ASTRA_MODEL,
                {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                }
                if usage
                else None,
            )
            if response.status != "completed" or not response.output_text:
                raise InjuryAnalysisError(f"{stage} incomplete. Return a shorter structured response.")
            return request.response_model.model_validate_json(response.output_text)
        except OpenAIError as exc:
            # Provider error bodies can contain request data. Never persist them in run logs.
            status = getattr(exc, "status_code", None)
            raise RunStopped(
                f"{stage} provider request failed ({type(exc).__name__}, status {status})."
            ) from None
