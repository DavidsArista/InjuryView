"""Prepare or reconcile a private Evaluation Protocol v3 cohort offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from pydantic import Field

from check_phase2 import check_run
from injury_analysis import pilot
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.evaluation import AnnotationSet, load_annotations
from injury_analysis.models.native_sol import AdaptiveSession
from injury_analysis.models.schemas import APIModel
from injury_analysis.provenance import file_sha256
from injury_analysis.region_scoring import RegionScore, region_totals, score_regions, structure_id


class Angle(APIModel):
    angle: str = Field(min_length=1)
    video: Path


class Play(APIModel):
    event_id: str = Field(pattern=r"^p[0-9]{2}$")
    event_date: date
    group: str
    subject: str = Field(min_length=1)
    angles: list[Angle] = Field(min_length=1)


class Cohort(APIModel):
    plays: list[Play] = Field(min_length=1)


def verify_runtime(profile: dict) -> None:
    if Path(__file__).resolve().parents[1] != pilot.ROOT:
        raise ValueError("Activate the frozen worktree's own environment.")
    expected = profile["run_settings"]
    dummy = RunConfig(video_path=Path("."), output_dir=Path("."), mock=True)
    session = AdaptiveSession(dummy, expected["effort"], judge_effort=expected["judge_effort"],
                              judge_policy=expected["judge_policy"])
    if session.runtime_settings() != expected["runtime"]:
        raise ValueError("Runtime sampling or prompts differ from the v3 profile.")


def validate_cohort(path: Path, labels: AnnotationSet, profile: dict) -> list[dict]:
    cohort = Cohort.model_validate_json(path.read_text())
    rules = profile["pilot"]
    if Counter(p.group for p in cohort.plays) != rules["plays"]:
        raise ValueError("Wrong cohort size or group counts.")
    ids = [p.event_id for p in cohort.plays]
    if len(set(ids)) != len(ids) or sorted(ids) != sorted(e.event_id for e in labels.events):
        raise ValueError("Require unique event IDs and one adjudicated label per play.")
    development = load_annotations(pilot.ROOT / "eval/architecture-c-labels.json")
    seen = {a.video_sha256 for e in development.events for a in e.angles}
    plays = []
    for play in cohort.plays:
        event = next(e for e in labels.events if e.event_id == play.event_id)
        if play.event_date <= date.fromisoformat(rules["event_date_after"]):
            raise ValueError(f"{play.event_id} predates the eligibility window.")
        ref = event.reference
        if not ref or ref.control != (play.group == "uninjured_control"):
            raise ValueError(f"{play.event_id} has an inconsistent control label.")
        if not ref.control and (not ref.side or not ref.region or not structure_id(ref.structure)
                                or not all(structure_id(alias) for alias in ref.aliases)):
            raise ValueError(f"{play.event_id} needs a complete, unambiguous reference.")
        clips = [ClipSpec(video_path=path.parent / a.video, label=a.angle) for a in play.angles]
        RunConfig(video_path=clips[0].video_path, clips=clips, output_dir=path.parent,
                  subjects=[play.subject], mock=True)
        angles = [[c.label, file_sha256(c.video_path)] for c in clips]
        if event.subject != play.subject or angles != [[a.angle, a.video_sha256] for a in event.angles]:
            raise ValueError(f"{play.event_id} subject, angle order or hashes differ from the labels.")
        for _, digest in angles:
            if digest in seen:
                raise ValueError("Duplicate or development footage in cohort.")
            seen.add(digest)
        # Group, date, filenames and labels stay out of the analysis schedule.
        plays.append(dict(event_id=play.event_id, subject=play.subject, angles=angles))
    return plays


def prepare(root: Path, cohort: Path, annotations: Path, profile: dict, head: str, mock: bool) -> dict:
    plays = validate_cohort(cohort, load_annotations(annotations), profile)
    lock: dict = dict(version=pilot.VERSION, mock=mock, git_commit=head, environment=pilot.environment(),
                cohort_sha256=file_sha256(cohort), labels_sha256=file_sha256(annotations),
                plays=plays, attempts=list(pilot.schedule(plays, profile)))
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose a new or empty pilot root. Existing attempts cannot be replaced.")
    (root / "claims").mkdir()
    path = root / "pilot-lock.json"
    with path.open("x") as handle:
        json.dump(lock, handle, indent=2)
        handle.write("\n")
    digest = file_sha256(path)
    (root / "pilot-lock.sha256").write_text(digest + "\n")
    return dict(scheduled=len(lock["attempts"]), pilot_sha256=digest, mock=mock)


def summarize(rows: list[RegionScore], ledger: list[dict]) -> dict:
    totals = region_totals(rows)
    totals["scheduled"] = len(ledger)
    totals["ledger_statuses"] = dict(Counter(item["status"] for item in ledger))
    totals["scheduled_completion"] = dict(count=sum(item["status"] == "completed" for item in ledger),
                                          denominator=len(ledger))
    for stage in ("reviewer", "judge"):
        for group, control in (("injury", False), ("control", True)):
            available = sum(getattr(row, stage) is not None and row.reference["control"] == control
                            for row in rows if not row.mock)
            totals[stage][f"{group}_availability"] = dict(
                count=available, denominator=sum(item["control"] == control for item in ledger)
            )
    return totals


def reconcile(root: Path, annotations: Path, profile: dict, head: str, mock: bool) -> dict:
    lock, digest = pilot.read_lock(root, mock, profile, head)
    if file_sha256(annotations) != lock["labels_sha256"]:
        raise ValueError("Adjudicated labels or aliases changed after locking.")
    labels = load_annotations(annotations)
    controls = {e.event_id for e in labels.events if e.reference and e.reference.control}
    attempts = pilot.schedule(lock["plays"], profile)
    extras = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in {*attempts, "claims"})
    claims = root / "claims"
    errors = [f"Unscheduled or duplicate run directory: {name}" for name in extras]
    errors.extend(f"Unscheduled claim: {p.name}" for p in claims.glob("*") if p.name not in attempts)
    ledger: list[dict] = []
    rows: list[RegionScore] = []
    primary = f"-r{profile['pilot']['primary_attempt']}"
    for attempt, play in attempts.items():
        directory = root / attempt
        item: dict = dict(attempt=attempt, event_id=play["event_id"], control=play["event_id"] in controls,
                          status="missing", known_estimated_cost_usd=None, unknown_usage=True)
        ledger.append(item)
        if not directory.exists():
            errors.append(f"{attempt}: missing attempt")
            continue
        try:
            if directory.is_symlink() or (claims / attempt).read_text().strip() != digest:
                raise ValueError("Invalid directory or attempt claim.")
            check_run(directory, profile["run_settings"], head, mock)
            config = json.loads((directory / "run_config.json").read_text())
            if config["attempt_id"] != attempt:
                raise ValueError("Duplicate or misplaced attempt.")
            if (config["pilot_sha256"] != digest or config["environment"] != lock["environment"]
                    or config["subjects"] != [play["subject"]]
                    or list(map(list, config["video_sha256"].items())) != play["angles"]):
                raise ValueError("Attempt inputs or environment differ from the pilot lock.")
            scored = score_regions(directory, labels)
            if len(scored) != 1 or scored[0].event_id != play["event_id"]:
                raise ValueError("Attempt does not match exactly one scheduled event.")
            row = scored[0]
            if row.status == "completed" and row.judge is None:
                raise ValueError("A completed v3 attempt requires a judge verdict.")
            rows.append(row)
            item.update(status=row.status, judge_status=row.judge_status, wall_s=row.provenance["wall_s"],
                        known_estimated_cost_usd=row.provenance["known_estimated_cost_usd"],
                        unknown_usage=not mock and row.provenance["unknown_usage"])
        except (OSError, KeyError, ValueError, TypeError, AttributeError, InjuryAnalysisError) as exc:
            item["status"] = "invalid"
            errors.append(f"{attempt}: {exc}")
    return dict(version=pilot.VERSION, mock=mock, pilot_sha256=digest, ledger=ledger, errors=errors,
                primary=summarize([r for r in rows if r.run.endswith(primary)],
                                  [item for item in ledger if item["attempt"].endswith(primary)]),
                all_attempts=summarize(rows, ledger))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Dedicated directory containing the lock and scheduled runs")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", type=Path, metavar="COHORT", help="Lock a private cohort and schedule")
    action.add_argument("--report", action="store_true", help="Reconcile every scheduled attempt and print JSON")
    parser.add_argument("--annotations", type=Path, help="Adjudicated private annotations for preparation or reporting")
    parser.add_argument("--mock", action="store_true", help="Separate rehearsal using scripted answers")
    args = parser.parse_args(argv)
    if (args.prepare or args.report) and not (args.annotations and args.root):
        parser.error("Preparation and reporting require --root and --annotations.")
    if args.annotations and not args.root:
        parser.error("--annotations requires --root.")
    try:
        profile, head = pilot.frozen_profile()
        verify_runtime(profile)
        if args.prepare:
            result = prepare(args.root, args.prepare, args.annotations, profile, head, args.mock)
        elif args.report:
            result = reconcile(args.root, args.annotations, profile, head, args.mock)
        elif args.root:
            lock, digest = pilot.read_lock(args.root, args.mock, profile, head)
            if args.annotations and file_sha256(args.annotations) != lock["labels_sha256"]:
                raise ValueError("Adjudicated labels or aliases changed after locking.")
            result = dict(scheduled=len(lock["attempts"]), pilot_sha256=digest, mock=args.mock)
        else:
            result = dict(version=pilot.VERSION, git_commit=head, environment=pilot.environment())
    except (OSError, TypeError, ValueError, KeyError, InjuryAnalysisError) as exc:
        parser.exit(2, f"Pilot check failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 2 if result.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
