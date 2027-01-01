"""Offline, rank-one scoring for Architecture C. No labels enter the analysis path."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, model_validator

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.native import _output_text
from injury_analysis.models.native_sol import RegionReport, check_verdict
from injury_analysis.models.region_table import ROWS, ContactReview, Region, Side, check_review
from injury_analysis.models.schemas import APIModel
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.adaptive_checkpoint import evidence_hashes, usage_summary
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
    injury_side: str | None
    injury_region: str | None
    structure_id: str | None
    rankings_disagree: bool | None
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


class FirstPick(_Location):
    injury_type: str = Field(min_length=1)


class _Injuries(BaseModel):
    ranking: list[FirstPick]


class _LegacyAssessment(BaseModel):
    # Earlier C revisions did not save phase observations or always rank a tissue.
    ranking: list[_Location]
    injuries: _Injuries | None = None


class _LegacyReport(BaseModel):
    first_review: _LegacyAssessment
    verdict: _LegacyAssessment | None
    final_source: str
    judge_error: str | None = None


# Parse a single affirmative label, never search the explanation for an answer.
# The identifiers and vocabulary are independent of the case under evaluation.
_STRUCTURES = {
    "acl": ("acl", "anterior cruciate ligament"),
    "pcl": ("pcl", "posterior cruciate ligament"),
    "mcl": ("mcl", "medial collateral ligament"),
    "ucl": ("ucl", "ulnar collateral ligament"),
    "lcl": ("lcl", "lateral collateral ligament"),
    "achilles": ("achilles", "achilles tendon"),
    "hamstring": (
        "hamstring", "hamstrings", "hamstring muscle",
        "hamstring musculotendinous", "hamstring muscle tendon",
    ),
    "quadriceps": ("quadriceps", "quadriceps muscle", "quad"),
    "ankle_syndesmosis": ("high ankle", "syndesmosis", "syndesmotic", "ankle syndesmotic",
                          "syndesmotic ankle", "ankle syndesmosis", "distal tibiofibular syndesmosis"),
    "lateral_ankle": ("lateral ankle",),
}
_IDS = {term: key for key, terms in _STRUCTURES.items() for term in terms}
_SITE_STRUCTURES = {
    "elbow": {"ucl"},
    "knee": {"acl", "pcl", "mcl", "lcl"},
    "thigh": {"hamstring", "quadriceps"},
    "ankle": {"achilles", "ankle_syndesmosis", "lateral_ankle"},
}
_AMBIGUOUS = re.compile(
    r"\b(?:no|not|without|unlikely|negative|absent|intact|denies|ruled?|excluded?|"
    r"versus|vs|and|or|either|rather|but|instead|cannot|unclear|alternative)\b"
)


def structure_id(name: str | None) -> str | None:
    """Conservative normalization for both references and saved free-text picks."""
    if not name or re.search(r"[/;,+&?]", name):
        return None
    text = _words(name)
    # Check both ends independently. assess() checks laterality on the original text.
    site = re.search(r" of (?:the )?(?:(?:left|right) )?([a-z]+)$", text)
    if site and site[1] in _SITE_STRUCTURES:
        structure = _normalize_structure(text[:site.start()])
        if structure is None or structure in _STRUCTURES:
            return structure if structure in _SITE_STRUCTURES[site[1]] else None
    return _normalize_structure(text)


def _known_structure(term: str) -> str | None:
    if term in _IDS:
        return _IDS[term]
    # Accept a long name and its own abbreviation in either order.
    if " " in term:
        for left, right in (term.rsplit(" ", 1), term.split(" ", 1)):
            if left in _IDS and _IDS[left] == _IDS.get(right):
                return _IDS[left]
    return None


def _normalize_structure(text: str) -> str | None:
    # A single structure with uncertain severity is still a single structure.
    text = re.sub(r" sprain or tear$", " sprain", text)
    if _AMBIGUOUS.search(text):
        return None
    text = re.sub(r"^(?:(?:possible|suspected|left|right|center|partial|complete|torn|ruptured) )+", "", text)
    text = re.sub(r" (?:injury|strain|sprain|tear|rupture|contusion|fracture)$", "", text)
    # Match entire names first, including aliases such as "ankle syndesmosis".
    if structure := _known_structure(text):
        return structure
    site, _, term = text.partition(" ")
    if site == "medial" and term.startswith("elbow "):
        site, _, term = term.partition(" ")
    if site in _SITE_STRUCTURES and (structure := _known_structure(term)):
        return structure if structure in _SITE_STRUCTURES[site] else None
    # Unlisted structures require an exact normalized name or supplied alias.
    return text.replace(" ", "_") or None


def structure_match(name: str | None, ref: Reference) -> bool | None:
    if not ref.structure:
        return None
    predicted = structure_id(name)
    return predicted is not None and predicted in {structure_id(t) for t in [ref.structure, *ref.aliases]}


def assess(answer, ref: Reference) -> AssessmentScore | None:
    if answer is None:
        return None
    location = next(iter(answer.ranking), None)
    first = next(iter(answer.injuries.ranking), None) if answer.injuries else None
    if first and not any((first.side, first.region) == (g.side, g.region) for g in answer.ranking):
        raise InjuryAnalysisError("First injury points to an unranked location.")
    pair = (first.side, first.region) if first else (None, None)
    side, region = (location.side, location.region) if location else (None, None)
    name = first.injury_type if first else None
    side_ok = side == ref.side if ref.side else None
    region_ok = region == ref.region if ref.region else None
    structure_ok = structure_match(name, ref) if answer.injuries is not None else None
    if name and set(_words(name).split()).intersection({"left", "right"}) - {pair[0]}:
        structure_ok = False if structure_ok is not None else None
    correct = None
    if None not in (side_ok, region_ok, structure_ok):
        correct = pair == (ref.side, ref.region) and structure_ok
    return AssessmentScore(
        side=side, region=region, injury_type=name, injury_side=pair[0], injury_region=pair[1],
        structure_id=structure_id(name), rankings_disagree=pair != (side, region) if first else None,
        side_correct=side_ok, region_correct=region_ok, structure_correct=structure_ok,
        first_choice_correct=correct, false_alarm=location is not None if ref.control else None,
    )


def assess_first_pick(pick: FirstPick | None, reference: Reference) -> AssessmentScore | None:
    """Score a compact export where the leading location and injury pairs coincide."""
    if pick is None:
        return None
    return assess(_LegacyAssessment(ranking=[pick], injuries=_Injuries(ranking=[pick])), reference)


def score_regions(directory: Path, annotations: AnnotationSet) -> list[RegionScore]:
    try:
        config = json.loads((directory / "run_config.json").read_text())
        if not isinstance(config, dict) or type(config.get("mock")) is not bool:
            raise InjuryAnalysisError("Invalid run configuration or missing mock status.")
        status = config["status"]
        digests = config.get("evidence_sha256", {})
        if not isinstance(digests, dict):
            raise InjuryAnalysisError("Invalid evidence fingerprints.")
        path = directory / "region_report.json"
        if status not in ("completed", "partial", "stopped") or (not path.exists() and status != "stopped"):
            raise InjuryAnalysisError("Incomplete or missing Architecture C report.")
        manifest_path = directory / "decision_manifest.json"
        # A planner failure predates the decision manifest. Source hashes are
        # captured from the previews before any paid generation.
        if manifest_path.is_file():
            manifest = FrameManifest.model_validate_json(manifest_path.read_text())
            hashes = {c.clip_id: c.video_sha256 or "" for c in manifest.clips}
            if digests.get("decision_manifest.json") not in (
                None, file_sha256(manifest_path)
            ):
                raise InjuryAnalysisError("Saved frame manifest changed after analysis.")
        elif status == "stopped" and not path.exists():
            manifest = FrameManifest(broad_fps=0, focused_fps=0, frames=[])
            hashes = config.get("video_sha256", {})
        else:
            raise InjuryAnalysisError("Missing decision manifest.")
        if not isinstance(hashes, dict) or not hashes or not all(hashes.values()) or hashes != config.get("video_sha256", hashes):
            raise InjuryAnalysisError("Missing or inconsistent video fingerprints.")
        if config.get("report_sha256") and file_sha256(path) != config["report_sha256"]:
            raise InjuryAnalysisError("Saved prediction report changed after analysis.")
        schema = _LegacyReport if config.get("architecture") == "sol_finder" else RegionReport
        report = schema.model_validate_json(path.read_text()) if path.exists() else None
        if isinstance(report, RegionReport):
            errors = check_review(report.first_review, manifest)[0]
            if report.verdict:
                errors.extend(check_verdict(report.verdict, manifest))
            if errors:
                raise InjuryAnalysisError("Invalid saved evidence. " + " ".join(errors))
            saved = directory / "first_review.json"
            digest = digests.get(saved.name)
            if (digest and file_sha256(saved) != digest) or (
                saved.exists() and ContactReview.model_validate_json(saved.read_text()) != report.first_review
            ):
                raise InjuryAnalysisError("Saved first review changed or disagrees with the report.")
            if "evidence_sha256" in config and digests != evidence_hashes(directory):
                raise InjuryAnalysisError("Saved judge evidence changed after analysis.")
        if report and (report.final_source != config.get("final_source", report.final_source)
                       or (report.final_source == "judge") != (report.verdict is not None)):
            raise InjuryAnalysisError("Inconsistent judge verdict and final source.")
        if report and (status == "partial") != bool(report.judge_error):
            raise InjuryAnalysisError("Inconsistent partial report.")
        reviewer = report.first_review if report else None
        if report is None and (directory / "first_review.json").is_file():
            reviewer = ContactReview.model_validate_json((directory / "first_review.json").read_text())
            if check_review(reviewer, manifest)[0]:
                raise InjuryAnalysisError("Unvalidated first review in stopped run.")
        elif report is None and (directory / "judge_decision.json").is_file():
            # Older interrupted judge runs only kept the raw validated review.
            answers = sorted((directory / "responses").glob("region_review-*.json"))
            if answers:
                response = json.loads(answers[-1].read_text())
                if response["status"] == "completed":
                    reviewer = ContactReview.model_validate_json(_output_text(response["output"]))
                    if check_review(reviewer, manifest)[0]:
                        raise InjuryAnalysisError("Unvalidated first review in stopped run.")
        usage = usage_summary(directory, breakdown=True)
        if config.get("usage_sha256", usage["usage_sha256"]) != usage["usage_sha256"]:
            raise InjuryAnalysisError("Saved usage log changed after analysis.")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise InjuryAnalysisError(f"Invalid Architecture C artifacts in {directory}: {exc}") from exc

    provenance = {key: config.get(key) for key in (
        "architecture", "subjects", "max_frames", "full_size_crops", "git_commit", "git_dirty", "resumptions", "finder_model", "model", "finder_effort",
        "effort", "judge_effort", "judge_policy", "wall_s", "runtime", "experiment_type", "parent_run_id",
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


def _rate(values: list[bool | None]) -> dict:
    scored = [v for v in values if v is not None]
    hits = sum(scored)
    return dict(count=hits, denominator=len(scored), rate=hits / len(scored) if scored else None)


def _repeatability(rows: list[RegionScore], stage: str, *, semantic: bool = False) -> dict:
    """Pairwise agreement on the first specific pick within comparable repeats."""
    groups: dict[str, list[tuple]] = {}
    for row in rows:
        score = getattr(row, stage)
        if score is None:
            continue
        p = row.provenance
        if "subjects" not in p:  # Rank-only exports cannot establish comparable repeats.
            continue
        key = (row.event_id, list(p["video_sha256"].items()), p["subjects"],
               p["architecture"], p["model"], p["finder_model"], p["finder_effort"], p["effort"],
               p["judge_policy"], p["judge_effort"], p["full_size_crops"], p["max_frames"], p["git_commit"],
               p.get("runtime"), p.get("experiment_type"), p.get("parent_run_id"))
        # Keep distinct ambiguous answers distinct. Never count two failed
        # normalizations as an agreement just because both returned None.
        name = _words(score.injury_type or "")
        if semantic and score.structure_id:
            name = score.structure_id
            canonical = structure_id(row.reference.get("structure"))
            if canonical and name in {structure_id(a) for a in row.reference.get("aliases", [])}:
                name = canonical
        pick = (score.side, score.region, score.injury_side, score.injury_region, name)
        groups.setdefault(json.dumps(key, sort_keys=True), []).append(pick)
    return _rate([a == b for group in groups.values() for a, b in combinations(group, 2)])


def region_totals(rows: list[RegionScore]) -> dict:
    """Count a run once. Preserve disagreeing annotations in the individual rows."""
    runs = {r.run: r for r in rows if not r.mock}
    conflicts = {r.run for r in rows if not r.mock and (
        r.reference != runs[r.run].reference or r.event_id != runs[r.run].event_id
    )}
    unique = [r for r in runs.values() if r.run not in conflicts]
    totals: dict = dict(runs=len(runs), excluded_mocks=len({r.run for r in rows if r.mock}),
                        conflicting_labels=sorted(conflicts))
    totals["completion"] = _rate([r.status == "completed" for r in runs.values()])
    totals["statuses"] = {status: sum(r.status == status for r in runs.values())
                          for status in ("completed", "partial", "stopped")}
    for stage in ("reviewer", "judge"):
        scores = [s for r in unique if (s := getattr(r, stage)) is not None]
        lexical = _repeatability(unique, stage)
        totals[stage] = dict(
            available=len(scores), unavailable=len(unique) - len(scores),
            side=_rate([s.side_correct for s in scores]),
            region=_rate([s.region_correct for s in scores]),
            structure=_rate([s.structure_correct for s in scores]),
            first_choice=_rate([s.first_choice_correct for s in scores]),
            false_alarm=_rate([s.false_alarm for s in scores]),
            abstention=_rate([s.region is None for s in scores]),
            repeatability=lexical,  # Preserve the original field for existing consumers.
            lexical_repeatability=lexical,
            semantic_repeatability=_repeatability(unique, stage, semantic=True),
        )
    pairs = [(r.reviewer.first_choice_correct, r.judge.first_choice_correct)
             for r in unique if r.reviewer and r.judge
             and None not in (r.reviewer.first_choice_correct, r.judge.first_choice_correct)]
    totals["judge_impact"] = dict(corrected=pairs.count((False, True)), worsened=pairs.count((True, False)),
                                  unchanged=sum(a == b for a, b in pairs), denominator=len(pairs))
    costs = [r.provenance["known_estimated_cost_usd"] for r in runs.values() if not r.provenance["unknown_usage"]]
    cost = dict(known_runs=len(costs), unknown_runs=len(runs) - len(costs),
                mean_usd=sum(costs) / len(costs) if costs else None,
                known_spend_usd=sum(r.provenance["known_estimated_cost_usd"] for r in runs.values()))
    stages = {}
    for key in ("find_moments", "region_review", "native_judge"):
        amounts = [v for r in runs.values() if (v := r.provenance["stage_costs_usd"].get(key)) is not None]
        stages[key] = dict(runs=len(amounts), mean_usd=sum(amounts) / len(amounts) if amounts else None)
    totals["cost"] = {**cost, "stages": stages}
    return totals


def region_summary(rows: list[RegionScore]) -> str:
    def result(value):
        return "—" if value is None else "yes" if value else "no"

    def rate(metric):
        return (f"{metric['count']}/{metric['denominator']} ({metric['rate']:.0%})"
                if metric["denominator"] else "—")

    def usd(amount):
        return "—" if amount is None else f"${amount:.4f}"

    lines = ["| Run | Event | Annotator | Stage | Top location | Top injury | Side | Region | Structure | Injury match | False alarm |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        run = row.run + (" (mock)" if row.mock else "")
        for stage, score in (("review", row.reviewer), ("judge", row.judge)):
            if score is None:
                location = row.judge_status if stage == "judge" else "unavailable"
                name = "—"
                values: list[bool | None] = [None] * 5
            else:
                location = f"{score.side} {score.region}" if score.region else "abstained"
                name = f"{score.injury_side} {score.injury_region} / {score.injury_type}" if score.injury_type else "—"
                values = [score.side_correct, score.region_correct, score.structure_correct,
                          score.first_choice_correct, score.false_alarm]
            cells = [run, row.event_id, row.annotator, stage, location, name, *map(result, values)]
            lines.append("| " + " | ".join(" ".join(cell.split()).replace("|", "/") for cell in cells) + " |")
    totals = region_totals(rows)
    lines += ["", f"Architecture C totals · {totals['runs']} runs · {totals['excluded_mocks']} mock runs excluded",
              f"Completed · {rate(totals['completion'])} · {totals['statuses']['partial']} partial · "
              f"{totals['statuses']['stopped']} stopped",
              f"Conflicting labels excluded from performance scores · {len(totals['conflicting_labels'])}",
              "", "| Stage | Available | Side | Region | Structure | Injury match | False alarms | Abstentions | Semantic agreement | Lexical agreement |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for stage in ("reviewer", "judge"):
        metrics = totals[stage]
        available = metrics["available"]
        cells = [stage, f"{available}/{available + metrics['unavailable']}"]
        cells += [rate(metrics[k]) for k in ("side", "region", "structure", "first_choice", "false_alarm",
                                              "abstention", "semantic_repeatability", "lexical_repeatability")]
        lines.append("| " + " | ".join(cells) + " |")
    change, cost = totals["judge_impact"], totals["cost"]
    lines += ["", f"Judge impact on {change['denominator']} paired injury scores · {change['corrected']} corrected, "
              f"{change['worsened']} worsened, {change['unchanged']} unchanged",
              f"Estimated spend · {usd(cost['known_spend_usd'])} known · mean {usd(cost['mean_usd'])} across "
              f"{cost['known_runs']} fully priced runs · {cost['unknown_runs']} with unknown charges",
              "Stage means · " + " · ".join(f"{key} {usd(v['mean_usd'])} ({v['runs']} runs)"
                                             for key, v in cost["stages"].items()),
              "", "— means unscored. Injury match uses the top injury’s own side, region and structure.",
              "Structure uses normalized names and aliases. Ambiguous labels receive no credit."]
    return "\n".join(lines) + "\n"
