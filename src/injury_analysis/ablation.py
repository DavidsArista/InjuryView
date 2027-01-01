"""Retrospective judge-policy comparison on a fixed, paired cohort."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from injury_analysis.benchmark import UpdatedExport, verified_runs
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.native_sol import JudgePolicy, routing_reasons
from injury_analysis.region_scoring import RegionScore


@dataclass(frozen=True)
class Outcome:
    event: str
    judged: bool
    matched: bool | None
    estimated_usd: float
    wall_seconds: float


def _outcome(policy: JudgePolicy, run: UpdatedExport, row: RegionScore) -> Outcome:
    # Routing must be independent of both the label and the saved judge verdict.
    judged = policy == "always" or (policy == "auto" and bool(routing_reasons(run.routing)))
    choice = row.judge if judged else row.reviewer
    if choice is None:
        raise InjuryAnalysisError(f"Missing paired prediction for {row.event_id}.")
    cost = 0.0
    seconds = run.wall_seconds
    for call in run.calls:
        if call.estimated_cost_usd is None or call.latency_s is None:
            raise InjuryAnalysisError(f"Incomplete paired usage for {row.event_id}.")
        if call.stage == "native_judge" and not judged:
            seconds -= call.latency_s
        else:
            cost += call.estimated_cost_usd
    if seconds <= 0:
        raise InjuryAnalysisError(f"Inconsistent timing for {row.event_id}.")
    return Outcome(row.event_id, judged, choice.first_choice_correct, round(cost, 7), round(seconds, 3))


def compare(directory: Path) -> dict:
    metrics, runs = verified_runs(directory)
    paired = [(run, row) for run, row in runs if run.status == "completed"]
    if not paired:
        raise InjuryAnalysisError("No completed pairs for ablation.")
    incomplete = [
        dict(
            event=row.event_id,
            known_usd=run.known_estimated_usd,
            wall_seconds=run.wall_seconds,
            unknown_charges=sum(c.estimated_cost_usd is None for c in run.calls),
        )
        for run, row in runs
        if run.status != "completed"
    ]
    policies = {}
    modes: tuple[JudgePolicy, ...] = ("always", "auto", "never")
    for mode in modes:
        outcomes = [_outcome(mode, run, row) for run, row in paired]
        eligible = [o.matched for o in outcomes if o.matched is not None]
        policies[mode] = dict(
            basis="recorded" if mode == "always" else "simulated",
            completed=len(outcomes),
            judged=sum(o.judged for o in outcomes),
            matches=sum(eligible),
            eligible=len(eligible),
            estimated_usd=round(sum(o.estimated_usd for o in outcomes), 7),
            mean_seconds=round(sum(o.wall_seconds for o in outcomes) / len(outcomes), 4),
            events=[asdict(o) for o in outcomes],
        )
    return dict(
        attempted=len(runs),
        paired=len(paired),
        known_usd=metrics["updated"]["known_usd"],
        incomplete=incomplete,
        policies=policies,
    )


def ablate(directory: Path, *, as_json: bool = False) -> str:
    report = compare(directory)
    if as_json:
        return json.dumps(report, indent=2)
    lines = [
        "Retrospective judge policies · historical location triggers only · offline · no new inference",
        f"{report['paired']}/{report['attempted']} completed pairs · ${report['known_usd']:.5f} known across all attempts",
        "",
        "| Policy | Basis | Completed in cohort | Judged | Matches | Total estimated USD | Mean seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for policy, stats in report["policies"].items():
        lines.append(
            f"| {policy} | {stats['basis']} | {stats['completed']}/{report['paired']} "
            f"| {stats['judged']} | {stats['matches']}/{stats['eligible']} "
            f"| ${stats['estimated_usd']:.5f} | {stats['mean_seconds']:.1f} |"
        )
    for case in report["incomplete"]:
        lines.append(
            f"Excluded from all policies · {case['event']} incomplete · ${case['known_usd']:.5f} known "
            f"· {case['unknown_charges']} requests with unknown charges"
        )
    lines.append(
        "Simulations substitute the reviewer when skipping a judge and subtract only logged judge charges and latency."
    )
    return "\n".join(lines)
