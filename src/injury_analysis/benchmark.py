"""Recompute the published comparison from the text-only, rank-one export."""

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.evaluation import EventLabel, load_annotations
from injury_analysis.region_scoring import (
    RegionScore,
    _Injuries,
    _LegacyAssessment,
    _Pick,
    assess,
    region_totals,
)


class Call(BaseModel):
    stage: Literal["find_moments", "region_review", "native_judge"]
    estimated_cost_usd: float | None = Field(ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)


class Export(BaseModel):
    status: Literal["completed", "stopped"]
    video_sha256: dict[str, str]
    first_review: _Pick
    judge: _Pick | None
    calls: list[Call] = Field(min_length=1)
    known_input_tokens: int
    known_output_tokens: int
    known_estimated_usd: float
    wall_seconds: float = Field(gt=0, allow_inf_nan=False)


class Pair(BaseModel):
    previous: Export
    updated: Export


def _row(run: Export, event: EventLabel) -> RegionScore:
    reference = event.reference
    if not reference or (run.status == "completed") != (run.judge is not None):
        raise InjuryAnalysisError(f"Incomplete benchmark record for {event.event_id}.")
    if run.video_sha256 != {a.angle: a.video_sha256 for a in event.angles}:
        raise InjuryAnalysisError(f"Source mismatch for {event.event_id}.")
    spend = sum(c.estimated_cost_usd or 0 for c in run.calls)
    if (
        not math.isclose(spend, run.known_estimated_usd)
        or sum(c.input_tokens or 0 for c in run.calls) != run.known_input_tokens
        or sum(c.output_tokens or 0 for c in run.calls) != run.known_output_tokens
    ):
        raise InjuryAnalysisError(f"Usage mismatch for {event.event_id}.")

    def score(pick: _Pick | None):
        if pick is None:
            return None
        # In this export the leading location and injury pairs coincide.
        answer = _LegacyAssessment(ranking=[pick], injuries=_Injuries(ranking=[pick]))
        return assess(answer, reference)

    if run.judge and any(c.estimated_cost_usd is None for c in run.calls):
        raise InjuryAnalysisError("Completed benchmark run has missing charges.")
    usage = dict(
        known_estimated_cost_usd=spend,
        unknown_usage=any(c.estimated_cost_usd is None for c in run.calls),
        stage_costs_usd={},
        wall_s=run.wall_seconds,
        video_sha256=run.video_sha256,
    )
    return RegionScore(
        event.event_id,
        event.event_id,
        event.annotator,
        run.status,
        False,
        reference.model_dump(),
        score(run.first_review),
        score(run.judge),
        "completed" if run.judge else "failed",
        "judge" if run.judge else None,
        usage,
    )


def _metrics(rows: list[RegionScore]) -> dict:
    totals = region_totals(rows)
    completed = [r.provenance for r in rows if r.status == "completed"]
    return {
        "attempted": totals["runs"],
        "completed": totals["completion"]["count"],
        "first_choices": {
            r.event_id: [
                r.reviewer.first_choice_correct if r.reviewer else None,
                r.judge.first_choice_correct if r.judge else None,
            ]
            for r in rows
        },
        "judge_impact": totals["judge_impact"],
        "known_usd": round(totals["cost"]["known_spend_usd"], 7),
        "unknown_charges": totals["cost"]["unknown_runs"],
        "completed_mean_usd": round(sum(p["known_estimated_cost_usd"] for p in completed) / len(completed), 7),
        "completed_mean_seconds": round(sum(p["wall_s"] for p in completed) / len(completed), 4),
    }


def verify_benchmark(directory: Path) -> str:
    try:
        labels = load_annotations(directory / "architecture-c-labels.json").events
        cases = TypeAdapter(list[Pair]).validate_json((directory / "architecture-c.json").read_text())
        by_source = {tuple(sorted(a.video_sha256 for a in e.angles)): e for e in labels}
        if len(by_source) != len(labels) or len({e.event_id for e in labels}) != len(labels):
            raise InjuryAnalysisError("Duplicate benchmark labels.")
        previous, updated = [], []
        for case in cases:
            event = by_source.pop(tuple(sorted(case.updated.video_sha256.values())))
            previous.append(_row(case.previous, event))
            updated.append(_row(case.updated, event))
        if by_source:
            raise InjuryAnalysisError("Missing benchmark predictions.")
        actual = {"previous": _metrics(previous), "updated": _metrics(updated)}
        expected = json.loads((directory / "expected_metrics.json").read_text())
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise InjuryAnalysisError(f"Invalid benchmark fixtures in {directory} ({type(exc).__name__}).") from exc
    if actual != expected:
        raise InjuryAnalysisError("Benchmark diverged from expected_metrics.json. Computed " + json.dumps(actual))
    lines = ["Verified retrospective first choices · offline · no new inference"]
    for version, metrics in actual.items():
        pairs = metrics["first_choices"].values()
        review, judge = ([v[i] for v in pairs if v[i] is not None] for i in (0, 1))
        lines.append(
            f"{version} · {metrics['completed']}/{metrics['attempted']} completed · "
            f"reviewer {sum(review)}/{len(review)} · judge {sum(judge)}/{len(judge)} · "
            f"${metrics['known_usd']:.5f} known · {metrics['unknown_charges']} with unknown charges · "
            f"${metrics['completed_mean_usd']:.2f} and {metrics['completed_mean_seconds']:.1f}s per completion"
        )
    return "\n".join(lines)
