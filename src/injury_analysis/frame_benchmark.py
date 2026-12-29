"""Offline replay of fixed Architecture C plans. No clients, inference or labels in selection."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from PIL import Image, ImageChops, ImageStat
from pydantic import BaseModel, Field, TypeAdapter

from injury_analysis.benchmark import Call, UpdatedExport, verified_runs
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.constants import ASTRA_MODEL
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.native import _output_text
from injury_analysis.models.native_sol import MomentPlan, RegionReport, check_plan, check_verdict, plan_reads
from injury_analysis.models.pro import _cost
from injury_analysis.models.region_table import ContactReview, check_review
from injury_analysis.stages.region_replay import TOKENS_PER_IMAGE, TOKENS_PER_PATCH
from injury_analysis.video.frames import FrameManifest
from injury_analysis.video.native import VideoLibrary

BUDGETS = (60, 90, 120, 180)
BASELINE = 180
TOLERANCE_US = 100_000


class View(NamedTuple):
    angle: str
    x: int
    y: int
    width: int
    height: int
    output_width: int
    output_height: int


class Sample(NamedTuple):
    view: int
    source_index: int
    time_us: int


class Capture(BaseModel):
    frames: list[Sample] = Field(min_length=1)
    similar: int = Field(ge=0)
    extraction_s: float = Field(ge=0, allow_inf_nan=False)


class Replay(BaseModel):
    video_sha256: dict[str, str]
    views: list[View]
    # IDs refer only to the original 180-cap manifest, never to a new budget.
    reviewer: list[str]
    judge: list[str]
    all_citations: list[str]
    captures: dict[int, Capture]


def _frames(library: VideoLibrary, views: list[View]) -> list[Sample]:
    clips = {c.clip_id: c for c in library.manifest.clips}
    samples = []
    for f in library.manifest.frames:
        clip = clips[f.clip_id]
        c = library.crops.get(f.frame_id)
        view = View(
            f.clip_id,
            c.x if c else 0,
            c.y if c else 0,
            c.width if c else clip.width,
            c.height if c else clip.height,
            f.width,
            f.height,
        )
        if view not in views:
            views.append(view)
        samples.append(Sample(views.index(view), f.source_frame_index, round(f.time_s * 1e6)))
    return samples


def _similar(library: VideoLibrary, frames: list[Sample]) -> int:
    """Count adjacent same-view thumbnails with mean absolute luma change <= 3/255."""
    previous: dict[int, Image.Image] = {}
    count = 0
    pairs = zip(frames, library.manifest.frames, strict=True)
    for frame, record in sorted(pairs, key=lambda p: p[0].time_us):
        with Image.open(library.directory / record.path) as image:
            thumb = image.convert("L").resize((32, 32), Image.Resampling.BOX)
        if frame.view in previous:
            diff = ImageChops.difference(thumb, previous[frame.view])
            count += int(ImageStat.Stat(diff).mean[0] <= 3)
        previous[frame.view] = thumb
    return count


def _citations(value: object) -> set[str]:
    ids: set[str] = set()
    if isinstance(value, dict):
        ids.update(value.get("frame_ids", []))
        for item in value.values():
            ids.update(_citations(item))
    elif isinstance(value, list):
        for item in value:
            ids.update(_citations(item))
    return ids


def _saved_review(directory: Path, manifest: FrameManifest, export: UpdatedExport):
    if export.status == "completed":
        report = RegionReport.model_validate_json((directory / "region_report.json").read_text())
        review, judge = report.first_review, report.verdict
    else:
        # The interrupted historical run predates standalone first_review.json.
        responses = sorted((directory / "responses").glob("region_review-*.json"))
        if not responses:
            raise InjuryAnalysisError("Missing saved reviewer response.")
        raw = json.loads(responses[-1].read_text())
        review = ContactReview.model_validate_json(_output_text(raw["output"]))
        judge = None
    if check_review(review, manifest)[0] or (judge and check_verdict(judge, manifest)):
        raise InjuryAnalysisError("Invalid saved evidence.")
    for answer, prediction in ((review, export.first_review), (judge, export.judge)):
        if answer is None and prediction is None:
            continue
        if not answer or not prediction or not answer.injuries.ranking:
            raise InjuryAnalysisError("Missing historical first choice.")
        first = answer.injuries.ranking[0]
        if (first.side, first.region, first.injury_type) != (
            prediction.side,
            prediction.region,
            prediction.injury_type,
        ):
            raise InjuryAnalysisError("First choice differs from the benchmark.")
    return review, judge


def replay(directory: Path, export: UpdatedExport) -> Replay:
    """Decode all budgets in temporary folders. Never modify the saved run."""
    saved = FrameManifest.model_validate_json((directory / "decision_manifest.json").read_text())
    preview = directory / "previews"
    previews = FrameManifest.model_validate_json((preview / "decision_manifest.json").read_text())
    plan = MomentPlan.model_validate_json((directory / "capture_plan.json").read_text())
    for manifest in (saved, previews):
        if not manifest.clips or {c.clip_id: c.video_sha256 for c in manifest.clips} != export.video_sha256:
            raise InjuryAnalysisError("Manifest fingerprints differ from benchmark.")
    clips = [ClipSpec(label=c.clip_id, video_path=Path(c.video_path)) for c in saved.clips]
    config = RunConfig(
        video_path=clips[0].video_path, clips=clips, output_dir=directory, mock=True, max_frames=BASELINE
    )
    old = VideoLibrary(config, saved=saved)
    planner = VideoLibrary(config.model_copy(update={"output_dir": preview}), saved=previews)
    if check_plan(plan, planner):
        raise InjuryAnalysisError("Invalid saved capture plan.")
    review, judge = _saved_review(directory, saved, export)
    views: list[View] = []
    reference = _frames(old, views)
    captures = {}
    with TemporaryDirectory(prefix="frame-replay-") as temporary:
        root = Path(temporary)
        source = VideoLibrary(config.model_copy(update={"output_dir": root}))
        if {c.clip_id: c.video_sha256 for c in source.sources.values()} != export.video_sha256:
            raise InjuryAnalysisError("Source video changed since analysis.")
        for budget in reversed(BUDGETS):
            folder = root / str(budget)
            folder.mkdir()
            target = VideoLibrary(config.model_copy(update={"output_dir": folder, "max_frames": budget}), reuse=source)
            started = time.perf_counter()
            reads, _ = plan_reads(plan, planner, target)
            target.capture_batch(reads)
            elapsed = time.perf_counter() - started
            frames = _frames(target, views)
            if budget == BASELINE and (
                frames != reference
                or [f.frame_id for f in target.manifest.frames] != [f.frame_id for f in saved.frames]
            ):
                raise InjuryAnalysisError("180-frame replay differs from historical evidence.")
            captures[budget] = Capture(frames=frames, similar=_similar(target, frames), extraction_s=round(elapsed, 4))
    return Replay(
        video_sha256=export.video_sha256,
        views=views,
        captures=captures,
        reviewer=review.injuries.ranking[0].frame_ids,
        judge=judge.injuries.ranking[0].frame_ids if judge else [],
        all_citations=sorted(_citations(review.model_dump()) | (_citations(judge.model_dump()) if judge else set())),
    )


def _logged_call(line: str) -> Call:
    # Historical HTTP 429 rows omit both counts. Preserve unknown usage as null.
    raw = json.loads(line)
    return Call.model_validate({"input_tokens": None, "output_tokens": None, **raw})


def capture_runs(runs_dir: Path, exports: dict[str, UpdatedExport]) -> dict[str, Replay]:
    """Join by source hashes and recorded calls, independently of folder names."""
    cases = {}
    for path in sorted(runs_dir.glob("*/capture_plan.json")):
        directory = path.parent
        required = ("run_config.json", "decision_manifest.json", "usage.jsonl")
        if not all((directory / name).is_file() for name in required):
            continue
        settings = json.loads((directory / "run_config.json").read_text())
        if settings.get("mock") or settings.get("max_frames") != BASELINE or settings.get("full_size_crops"):
            continue
        manifest = FrameManifest.model_validate_json((directory / "decision_manifest.json").read_text())
        sources = {c.clip_id: c.video_sha256 for c in manifest.clips}
        for event, export in exports.items():
            if sources != export.video_sha256 or settings.get("status") != export.status:
                continue
            calls = [_logged_call(line) for line in (directory / "usage.jsonl").read_text().splitlines()]
            if calls != export.calls:
                continue
            if event in cases:
                raise InjuryAnalysisError(f"Duplicate saved run for {event}.")
            cases[event] = replay(directory, export)
    if missing := exports.keys() - cases.keys():
        raise InjuryAnalysisError("Missing historical runs for " + ", ".join(sorted(missing)))
    return cases


def retained(reference: set[Sample], selected: set[Sample]) -> dict[str, int]:
    """Maximum one-to-one matches within a common time tolerance per exact view."""
    nearby = 0
    for view in {f.view for f in reference}:
        times = sorted(f.time_us for f in selected if f.view == view)
        i = 0
        for target in sorted(f.time_us for f in reference if f.view == view):
            while i < len(times) and times[i] < target - TOLERANCE_US:
                i += 1
            if i < len(times) and times[i] <= target + TOLERANCE_US:
                nearby += 1
                i += 1
    return dict(total=len(reference), exact=len(reference & selected), within_100ms=nearby)


def image_tokens(case: Replay, cap: int) -> int:
    patches = 0
    frames = case.captures[cap].frames
    for sample in frames:
        view = case.views[sample.view]
        patches += math.ceil(view.output_width / 32) * math.ceil(view.output_height / 32)
    return math.ceil(patches * TOKENS_PER_PATCH + len(frames) * TOKENS_PER_IMAGE)


def _measure(case: Replay, export: UpdatedExport, cap: int) -> dict:
    capture = case.captures[cap]
    selected = set(capture.frames)
    baseline = {f"f{i:03d}": f for i, f in enumerate(case.captures[BASELINE].frames, 1)}
    groups = dict(reviewer=case.reviewer, judge=case.judge, top=case.reviewer + case.judge, all=case.all_citations)
    evidence = {name: retained({baseline[i] for i in ids}, selected) for name, ids in groups.items()}
    instants = {(case.views[f.view].angle, f.source_index) for f in selected}
    # Apply the image-token *delta* to logged usage only. Text, outputs and
    # planner cost remain fixed, even when a new cap selects more images.
    tokens = image_tokens(case, cap)
    delta = tokens - image_tokens(case, BASELINE)
    projected = reviewer_cost = 0.0
    for call in export.calls:
        if call.estimated_cost_usd is None:
            continue
        cost = call.estimated_cost_usd
        if call.stage in ("region_review", "native_judge"):
            if call.input_tokens is None or call.input_tokens + delta < 0:
                raise InjuryAnalysisError("Inconsistent recorded input usage.")
            cost += _cost(ASTRA_MODEL, call.input_tokens + delta, 0) - _cost(ASTRA_MODEL, call.input_tokens, 0)
        if call.stage == "region_review":
            reviewer_cost += cost
        projected += cost
    return dict(
        images=len(capture.frames),
        unique_instants=len(instants),
        similar=capture.similar,
        image_tokens=tokens,
        extraction_s=capture.extraction_s,
        evidence=evidence,
        reviewer_usd=round(reviewer_cost, 7),
        known_usd=round(projected, 7),
        savings_usd=round(export.known_estimated_usd - projected, 7) or 0.0,
    )


def _aggregate(rows: list[dict]) -> dict:
    totals = {key: round(sum(r[key] for r in rows), 7) for key in rows[0] if key != "evidence"}
    totals["evidence"] = {
        group: {key: sum(r["evidence"][group][key] for r in rows) for key in ("total", "exact", "within_100ms")}
        for group in ("reviewer", "judge", "top", "all")
    }
    return totals


def compare_frames(directory: Path, runs_dir: Path | None = None) -> dict:
    _, runs = verified_runs(directory)
    exports = {row.event_id: run for run, row in runs}
    try:
        snapshot = TypeAdapter(dict[str, Replay]).validate_json((directory / "frame-efficiency.json").read_bytes())
        if snapshot.keys() != exports.keys():
            raise InjuryAnalysisError("Frame replay cohort does not match benchmark.")
        cases = snapshot if runs_dir is None else capture_runs(runs_dir, exports)
        for event, case in cases.items():
            if runs_dir is not None and case.model_dump(exclude={"captures"}) != snapshot[event].model_dump(
                exclude={"captures"}
            ):
                raise InjuryAnalysisError(f"Saved citations or views changed for {event}.")
            if (
                case.video_sha256 != exports[event].video_sha256
                or case.captures.keys() != set(BUDGETS)
                or len(set(case.views)) != len(case.views)
                or any(v.angle not in case.video_sha256 or min(v.x, v.y) < 0 or min(v[3:]) <= 0 for v in case.views)
                or not case.reviewer
                or bool(case.judge) != (exports[event].status == "completed")
                or not set(case.reviewer + case.judge) <= set(case.all_citations)
            ):
                raise InjuryAnalysisError(f"Inconsistent frame replay for {event}.")
            for cap, capture in case.captures.items():
                if (
                    len(capture.frames) > cap
                    or capture.similar > len(capture.frames)
                    or any(f.view < 0 or f.view >= len(case.views) or f.source_index < 0 for f in capture.frames)
                ):
                    raise InjuryAnalysisError(f"Invalid frame selection for {event}.")
                if runs_dir is not None and capture.frames != snapshot[event].captures[cap].frames:
                    raise InjuryAnalysisError(f"Selection for {event} at {cap} differs from snapshot.")
        results = {}
        for cap in BUDGETS:
            events = {key: _measure(cases[key], run, cap) for key, run in exports.items()}
            completed = [events[key] for key, run in exports.items() if run.status == "completed"]
            results[cap] = dict(
                completed=_aggregate(completed), all_attempts=_aggregate(list(events.values())), events=events
            )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise InjuryAnalysisError(f"Invalid or missing frame replay inputs ({type(exc).__name__}).") from exc
    return dict(
        source="local extraction" if runs_dir else "saved frame metadata",
        baseline=BASELINE,
        tolerance_ms=TOLERANCE_US // 1000,
        budgets=results,
        incomplete=[key for key, run in exports.items() if run.status != "completed"],
    )


def frame_benchmark(directory: Path, runs_dir: Path | None = None, *, as_json: bool = False) -> str:
    result = compare_frames(directory, runs_dir)
    if as_json:
        return json.dumps(result, indent=2)
    rows = result["budgets"]
    baseline = rows[BASELINE]["completed"]["known_usd"]
    count = len(rows[BASELINE]["events"]) - len(result["incomplete"])
    lines = [
        f"Offline frame replay · {result['source']} · {count} completed plays · no new inference",
        "Top-choice citations across both stages, matched once per angle, crop and output size.",
        "| Cap | Images | Exact | Within 100 ms | Image tokens per pass | Est. total | Saved |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cap, item in rows.items():
        row = item["completed"]
        e = row["evidence"]["top"]
        lines.append(
            f"| {cap} | {row['images']} | {e['exact']}/{e['total']} | {e['within_100ms']}/{e['total']} "
            f"| {row['image_tokens']:,} | ${row['known_usd']:.4f} | {row['savings_usd'] / baseline:.2%} |"
        )
    lines.append("Estimates hold planner, text and output tokens fixed. Citation coverage does not measure accuracy.")
    if result["incomplete"]:
        lines.append(
            "Incomplete runs excluded from paired totals, included in --json · " + ", ".join(result["incomplete"])
        )
    return "\n".join(lines)
