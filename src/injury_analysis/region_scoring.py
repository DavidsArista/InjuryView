"""Offline, rank-one scoring for Architecture C. No labels enter the analysis path."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, model_validator

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.native import _output_text
from injury_analysis.models.native_sol import RegionReport
from injury_analysis.models.region_table import ROWS, ContactReview, Region, Side, check_review
from injury_analysis.models.schemas import APIModel
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.adaptive_checkpoint import usage_summary
from injury_analysis.video.frames import FrameManifest

if TYPE_CHECKING:
    from injury_analysis.evaluation import AnnotationSet


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


class Reference(APIModel):
    side: Side | None = None
    region: Region | None = None
    structure: str | None = None
    aliases: list[str] = Field(default_factory=list)
    control: bool = False

    @model_validator(mode="after")
    def consistent(self):
        if self.control and any((self.side, self.region, self.structure)):
            raise ValueError("An uninjured control cannot have an injury label.")
        if self.side and self.region and (self.region, self.side) not in ROWS:
            raise ValueError("Invalid region and side pair.")
        if self.aliases and not self.structure:
            raise ValueError("Aliases require a structure.")
        if any(not _words(name) for name in [self.structure, *self.aliases] if name is not None):
            raise ValueError("Expected a nonempty structure or alias.")
        return self


@dataclass
class AssessmentScore:
    side: str | None
    region: str | None
    injury_type: str | None
    side_correct: bool | None
    region_correct: bool | None
    structure_correct: bool | None
    first_choice_correct: bool | None
    false_alarm: bool | None


@dataclass
class RegionScore:
    run: str
    event_id: str
    annotator: str
    status: str
    mock: bool
    reference: dict
    reviewer: AssessmentScore | None
    judge: AssessmentScore | None
    judge_status: str
    final_source: str | None
    provenance: dict


class _Location(BaseModel):
    side: Side
    region: Region


class _Pick(_Location):
    injury_type: str = Field(min_length=1)


class _Injuries(BaseModel):
    ranking: list[_Pick]


class _LegacyAssessment(BaseModel):
    # Earlier C revisions did not save phase observations or always rank a tissue.
    ranking: list[_Location]
    injuries: _Injuries | None = None


class _LegacyReport(BaseModel):
    first_review: _LegacyAssessment
    verdict: _LegacyAssessment | None
    final_source: str
    judge_error: str | None = None


def assess(answer, ref: Reference) -> AssessmentScore | None:
    if answer is None:
        return None
    location = next(iter(answer.ranking), None)
    first = next(iter(answer.injuries.ranking), None) if answer.injuries else None
    if first and (not location or (first.side, first.region) != (location.side, location.region)):
        raise InjuryAnalysisError("First location and injury disagree.")
    side, region = (location.side, location.region) if location else (None, None)
    name = first.injury_type if first else None
    side_ok = side == ref.side if ref.side else None
    region_ok = region == ref.region if ref.region else None
    structure_ok = None
    if ref.structure and answer.injuries is not None:
        words = f" {_words(name or '')} "
        structure_ok = any(f" {_words(term)} " in words for term in [ref.structure, *ref.aliases])
    correct = None
    if None not in (side_ok, region_ok, structure_ok):
        correct = all((side_ok, region_ok, structure_ok))
    return AssessmentScore(side, region, name, side_ok, region_ok, structure_ok, correct,
                           location is not None if ref.control else None)


def score_regions(directory: Path, annotations: AnnotationSet) -> list[RegionScore]:
    try:
        config = json.loads((directory / "run_config.json").read_text())
        manifest = FrameManifest.model_validate_json((directory / "decision_manifest.json").read_text())
        hashes = {c.clip_id: c.video_sha256 for c in manifest.clips}
        if not hashes or not all(hashes.values()) or hashes != config.get("video_sha256", hashes):
            raise InjuryAnalysisError("Missing or inconsistent video fingerprints.")
        if config.get("evidence_sha256", {}).get("decision_manifest.json") not in (
            None, file_sha256(directory / "decision_manifest.json")
        ):
            raise InjuryAnalysisError("Saved frame manifest changed after analysis.")
        path = directory / "region_report.json"
        schema = _LegacyReport if config.get("architecture") == "sol_finder" else RegionReport
        report = schema.model_validate_json(path.read_text()) if path.exists() else None
        status = config["status"]
        if status not in ("completed", "partial", "stopped") or (not report and status != "stopped"):
            raise InjuryAnalysisError("Incomplete or missing Architecture C report.")
        if report and (report.final_source != config.get("final_source", report.final_source)
                       or (report.final_source == "judge") != (report.verdict is not None)):
            raise InjuryAnalysisError("Inconsistent judge verdict and final source.")
        if report and (status == "partial") != bool(report.judge_error):
            raise InjuryAnalysisError("Inconsistent partial report.")
        reviewer = report.first_review if report else None
        if report is None and (directory / "judge_decision.json").is_file():
            # Older interrupted judge runs only kept the raw validated review.
            answers = sorted((directory / "responses").glob("region_review-*.json"))
            if answers:
                response = json.loads(answers[-1].read_text())
                if response["status"] == "completed":
                    reviewer = ContactReview.model_validate_json(_output_text(response["output"]))
                    if check_review(reviewer, manifest)[0]:
                        raise InjuryAnalysisError("Unvalidated first review in stopped run.")
        usage = usage_summary(directory)
        if config.get("usage_sha256", usage["usage_sha256"]) != usage["usage_sha256"]:
            raise InjuryAnalysisError("Saved usage log changed after analysis.")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise InjuryAnalysisError(f"Invalid Architecture C artifacts in {directory}: {exc}") from exc

    provenance = {key: config.get(key) for key in (
        "git_commit", "git_dirty", "resumptions", "finder_model", "model", "finder_effort",
        "effort", "judge_effort", "judge_policy", "wall_s",
    )}
    provenance.update(usage, video_sha256=hashes)
    subjects = config.get("subjects") or []
    rows = []
    for event in annotations.events:
        if sorted(hashes.values()) != sorted(a.video_sha256 for a in event.angles):
            continue
        if event.subject and (not subjects or _words(event.subject) != _words(subjects[0])):
            continue
        ref = event.reference or Reference()
        if report is None:
            judge_status = "failed" if reviewer else "unavailable"
        elif report.verdict:
            judge_status = "completed"
        else:
            judge_status = "failed" if report.judge_error else "skipped"
        rows.append(RegionScore(
            directory.name, event.event_id, event.annotator, status, config["mock"], ref.model_dump(),
            assess(reviewer, ref),
            assess(report.verdict, ref) if report else None, judge_status,
            report.final_source if report else None, provenance,
        ))
    if not rows:
        raise InjuryAnalysisError(f"No labelled event matches all video hashes and subject for {directory}.")
    return rows


def region_summary(rows: list[RegionScore]) -> str:
    def result(value):
        return "—" if value is None else "yes" if value else "no"

    lines = ["| Run | Event | Stage | First choice | Side | Region | Structure | All three | False alarm |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        run = row.run + (" (mock)" if row.mock else "")
        for stage, score in (("review", row.reviewer), ("judge", row.judge)):
            if score is None:
                name = row.judge_status if stage == "judge" else "unavailable"
                values = [None] * 5
            else:
                name = score.injury_type or score.region or "abstained"
                values = [score.side_correct, score.region_correct, score.structure_correct,
                          score.first_choice_correct, score.false_alarm]
            cells = [run, row.event_id, stage, name, *map(result, values)]
            lines.append("| " + " | ".join(" ".join(cell.split()).replace("|", "/") for cell in cells) + " |")
    lines.append("\n— means unscored. Structure uses the supplied terms. Inspect ambiguous wording manually.")
    return "\n".join(lines) + "\n"
