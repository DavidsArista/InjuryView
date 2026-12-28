from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from injury_analysis.errors import InjuryAnalysisError, RunStopped, safe_error
from injury_analysis.video.frames import FrameManifest


@dataclass(frozen=True)
class ImagePayload:
    relative_path: str
    path: Path
    label: str


ResponseT = TypeVar("ResponseT", bound=BaseModel)


@dataclass(frozen=True)
class ModelRequest(Generic[ResponseT]):
    stage: str
    system: str
    user_text: str
    images: list[ImagePayload]
    response_model: type[ResponseT]
    manifest: FrameManifest
    reasoning_effort: str | None = None


class ModelAdapter(Protocol):
    def complete(self, request: ModelRequest) -> BaseModel:
        """Return one schema-valid model object for a fresh request."""


@dataclass
class UsageRecorder:
    """Wraps an adapter and records one row per model call: tokens, image count, and latency.

    Adapters that report tokens expose them as `last_usage`. The mock does not, so its rows
    have no token counts.
    """

    adapter: ModelAdapter
    records: list[dict] = field(default_factory=list)

    def complete(self, request: ModelRequest) -> BaseModel:
        angle = _second_look_angle(request)
        attempt = 1 + sum(
            1 for record in self.records if record["stage"] == request.stage and record.get("angle") == angle
        )
        started = time.perf_counter()
        error = None
        try:
            return self.adapter.complete(request)
        except Exception as exc:
            error = safe_error(exc)
            if not isinstance(exc, (InjuryAnalysisError, ValidationError)):
                # The SDK exception body may include the original request or response.
                from anthropic import AnthropicError
                from openai import OpenAIError

                if isinstance(exc, (AnthropicError, OpenAIError)):
                    raise RunStopped(f"{request.stage} request failed ({error}).") from None
            raise
        finally:
            usage = getattr(self.adapter, "last_usage", None) or {}
            if usage.get("generation_started") is False:
                # No billable model generation (e.g. a refused budget reservation).
                usage = {**usage, "estimated_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
            row = {"stage": request.stage, **usage}
            if angle is not None:
                row["angle"] = angle
            self.records.append(
                {
                    **row,
                    "attempt": attempt,
                    "images": len(request.images) if usage.get("generation_started", True) else 0,
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "latency_s": round(time.perf_counter() - started, 3),
                    "error": error,
                }
            )


def _second_look_angle(request: ModelRequest) -> str | None:
    """Second-look calls run once per angle, so their usage rows name the angle."""
    if request.stage != "second_look":
        return None
    angles = {frame.clip_id for frame in request.manifest.frames}
    return angles.pop() if len(angles) == 1 else ""


def complete_with_retry(adapter: ModelAdapter, request: ModelRequest[ResponseT], validate) -> tuple[ResponseT, list[ModelRequest]]:
    """Call the model, then retry once if schema or evidence checks fail."""
    attempts: list[ModelRequest] = []
    pending = request
    last_errors = ["The model was not called"]
    for _ in range(2):
        attempts.append(pending)
        try:
            report = adapter.complete(pending)
            if not isinstance(report, request.response_model):
                raise InjuryAnalysisError("Adapter returned an unexpected response type.")
        except RunStopped:
            raise
        except ValidationError as exc:
            last_errors = [f"Schema error: {e['type']}" for e in exc.errors()[:5]]
        except InjuryAnalysisError as exc:
            last_errors = [str(exc)[:4000]]
        else:
            last_errors = list(validate(report))
            if not last_errors:
                return report, attempts
        pending = _with_feedback(request, last_errors)
    raise InjuryAnalysisError(
        "Model output failed validation after one retry: " + "; ".join(last_errors)
    )


def _with_feedback(request: ModelRequest, errors: list[str]) -> ModelRequest:
    feedback = (
        "Your previous submission was rejected. Fix every issue and submit again.\n"
        + "\n".join(f"- {error}" for error in errors)
        + "\nCite only frame IDs from the manifest. "
        "Do not state a diagnosis, a grade, a recovery time, or an established tissue injury."
    )
    return replace(request, user_text=request.user_text + "\n\n" + feedback)


def render_prompt_log(request: ModelRequest) -> str:
    image_lines = [f"- {image.relative_path} | {image.label}" for image in request.images]
    images = "\n".join(image_lines) if image_lines else "(none)"
    return (
        f"STAGE: {request.stage}\n\n"
        f"SYSTEM:\n{request.system}\n\n"
        f"USER:\n{request.user_text}\n\n"
        f"IMAGES:\n{images}\n"
    )
