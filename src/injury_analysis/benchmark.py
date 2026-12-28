"""Recompute the published comparison from the text-only, rank-one export."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.evaluation import EventLabel, load_annotations
from injury_analysis.models.native_sol import RoutingSignals
from injury_analysis.region_scoring import FirstPick, RegionScore, assess_first_pick, region_totals


class Call(BaseModel):
    stage: Literal["find_moments", "region_review", "native_judge"]
    estimated_cost_usd: float | None = Field(ge=0, allow_inf_nan=False)
    latency_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)


class Export(BaseModel):
    status: Literal["completed", "stopped"]
    video_sha256: dict[str, str]
    first_review: FirstPick
    judge: FirstPick | None
    calls: list[Call] = Field(min_length=1)
    known_input_tokens: int
    known_output_tokens: int
    known_estimated_usd: float
    wall_seconds: float = Field(gt=0, allow_inf_nan=False)


class UpdatedExport(Export):
    routing: RoutingSignals


class Pair(BaseModel):
    previous: Export
    updated: UpdatedExport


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
        assess_first_pick(run.first_review, reference),
        assess_first_pick(run.judge, reference),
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


def _stage_totals(exports: list[Export]) -> dict:
    totals = {}
    for stage in ("find_moments", "region_review", "native_judge"):
        calls = [c for export in exports for c in export.calls if c.stage == stage]
        totals[stage] = dict(
            calls=len(calls),
            unknown_charges=sum(c.estimated_cost_usd is None for c in calls),
            known_usd=round(sum(c.estimated_cost_usd or 0 for c in calls), 7),
            input_tokens=sum(c.input_tokens or 0 for c in calls),
            output_tokens=sum(c.output_tokens or 0 for c in calls),
        )
    return totals


def verified_runs(directory: Path) -> tuple[dict, list[tuple[UpdatedExport, RegionScore]]]:
    """Verify both snapshots and metrics before reporting or simulating a policy."""
    try:
        labels = load_annotations(directory / "architecture-c-labels.json").events
        raw = json.loads((directory / "architecture-c.json").read_text())
        cases = TypeAdapter(list[Pair]).validate_python(raw)
        by_source = {tuple(sorted(a.video_sha256 for a in e.angles)): e for e in labels}
        if len(by_source) != len(labels) or len({e.event_id for e in labels}) != len(labels):
            raise InjuryAnalysisError("Duplicate benchmark labels.")
        previous, updated = [], []
        snapshots = {}
        for case, record in zip(cases, raw, strict=True):
            event = by_source.pop(tuple(sorted(case.updated.video_sha256.values())))
            # Include the original fields, even those unused by the scorer. A
            # wrong-to-wrong prediction change must still fail the audit.
            canonical = json.dumps([event.model_dump(mode="json"), record], sort_keys=True, separators=(",", ":"))
            snapshots[event.event_id] = hashlib.sha256(canonical.encode()).hexdigest()
            previous.append(_row(case.previous, event))
            updated.append(_row(case.updated, event))
        if by_source:
            raise InjuryAnalysisError("Missing benchmark predictions.")
        actual = {"previous": _metrics(previous), "updated": _metrics(updated)}
        actual["previous"]["stages"] = _stage_totals([case.previous for case in cases])
        actual["updated"]["stages"] = _stage_totals([case.updated for case in cases])
        actual["snapshot_sha256"] = snapshots
        expected = json.loads((directory / "expected_metrics.json").read_text())
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise InjuryAnalysisError(f"Invalid benchmark fixtures in {directory} ({type(exc).__name__}).") from exc
    if actual != expected:
        raise InjuryAnalysisError("Benchmark diverged from expected_metrics.json. Computed " + json.dumps(actual))
    return actual, [(case.updated, row) for case, row in zip(cases, updated, strict=True)]


def verify_benchmark(directory: Path) -> str:
    actual, _ = verified_runs(directory)
    lines = ["Verified retrospective first choices · offline · no new inference"]
    for version in ("previous", "updated"):
        metrics = actual[version]
        pairs = metrics["first_choices"].values()
        review, judge = ([v[i] for v in pairs if v[i] is not None] for i in (0, 1))
        lines.append(
            f"{version} · {metrics['completed']}/{metrics['attempted']} completed · "
            f"reviewer {sum(review)}/{len(review)} · judge {sum(judge)}/{len(judge)} · "
            f"${metrics['known_usd']:.5f} known · {metrics['unknown_charges']} with unknown charges · "
            f"${metrics['completed_mean_usd']:.2f} and {metrics['completed_mean_seconds']:.1f}s per completion"
        )
    return "\n".join(lines)
