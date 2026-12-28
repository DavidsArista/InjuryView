"""Replay one saved run's frames through controlled versions of a single Astra review.

Every version sees the same source frames. Only the crop size and the prompt change.
Nothing is sent to a provider unless live is set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.constants import ASTRA_MODEL
from injury_analysis.errors import InjuryAnalysisError, RunStopped
from injury_analysis.models.model_adapter import ModelRequest, render_prompt_log
from injury_analysis.models.native import NativeEvidence, _images, _output_text
from injury_analysis.models.pro import _astra_input, _cost
from injury_analysis.models.region_table import REGION_TABLE, ROWS, RegionReview, check_review
from injury_analysis.models.subscription import OBSERVE
from injury_analysis.models.validation import validate_native_investigation
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.isolation import assert_safe_prompt
from injury_analysis.stages.materials import subject_block
from injury_analysis.video.ffmpeg import run_command
from injury_analysis.video.frames import FrameManifest
from injury_analysis.video.native import VideoLibrary

# Name: (full-size crops, region table prompt)
ARMS = {
    "shrunk-current": (False, False),
    "full-current": (True, False),
    "shrunk-table": (False, True),
    "full-table": (True, True),
}
OUTPUT_LIMIT = 16_000
# Fitted to first judge calls in 18 saved Astra runs: input tokens per 32 px patch, and per image label.
TOKENS_PER_PATCH, TOKENS_PER_IMAGE = 1.17, 12
TYPICAL_OUTPUT = {False: 2_000, True: 4_000}

_PART_WORDS = {
    "ankle_foot": r"foot|feet|ankle|cleat|shoe|heel|toes?", "lower_leg": r"shin|calf|lower leg",
    "knee": r"knee", "hip_thigh": r"hip|thigh", "wrist_hand": r"wrist|hand|fingers?|thumb",
    "elbow_forearm": r"elbow|forearm", "shoulder": r"shoulder", "head_neck": r"head|neck|helmet",
    "trunk": r"trunk|torso|chest|back|ribs?",
}
_LOAD_WORDS = (r"pinn\w*|trapp\w*|caught|under\w*|beneath|weight|on top|lands?|landing|press\w*|against|"
               r"loaded|contact\w*|falls? (?:on|across|over)")


_NEGATIVE_LOAD = re.compile(
    r"\b(?:no|not|never|without|neither|nor|absent|denied|unlikely|unclear|cannot|couldn['’]t|"
    r"wasn['’]t|didn['’]t|isn['’]t|doesn['’]t|free of)\b", re.IGNORECASE
)
_LOAD = re.compile(rf"\b(?:{_LOAD_WORDS})\b", re.IGNORECASE)


@dataclass(frozen=True)
class Expectation:
    """Used for scoring after the answers are saved. Never part of a request."""

    region: str
    side: str
    window: tuple[float, float] | None = None

    @classmethod
    def parse(cls, text: str, window: str | None) -> Expectation:
        side, _, region = text.partition(":")
        if (region, side) not in ROWS:
            raise InjuryAnalysisError("--expect must look like left:ankle_foot or center:trunk.")
        span = None
        if window:
            try:
                start, end = (float(x) for x in window.split("-"))
            except ValueError as exc:
                raise InjuryAnalysisError("--expect-window must look like 1.20-1.53.") from exc
            if not 0 <= start < end:
                raise InjuryAnalysisError("--expect-window must end after it starts.")
            span = (start, end)
        return cls(region, side, span)


def replay_reads(source: Path, angles: list[str], directory: Path, *, full: bool) -> VideoLibrary:
    """Decode the exact source frames a saved run used. Stop if any video or time differs."""
    try:
        settings = json.loads((source / "run_config.json").read_text())
        saved = FrameManifest.model_validate_json((source / "decision_manifest.json").read_text())
        log = [json.loads(line) for line in (source / "video_reads.jsonl").read_text().splitlines() if line]
    except (OSError, ValueError) as exc:
        raise RunStopped(f"{source} is not a finished native video run with saved reads.") from exc
    clips = {clip.clip_id: clip for clip in saved.clips}
    chosen = angles or list(clips)
    if set(chosen) - clips.keys() or len(set(chosen)) != len(chosen):
        raise RunStopped(f"Choose each --angle once, from: {', '.join(clips)}.")
    reads = [r for r in log if r["type"] == "video_read_call" and not r.get("error") and r["angle"] in chosen]
    if not reads:
        raise RunStopped("That run has no saved video reads for the chosen angles.")
    specs = []
    for label in chosen:
        path = Path(clips[label].video_path)
        if not path.is_file():
            path = source / "preparation" / path.name
        if not path.is_file() or file_sha256(path) != clips[label].video_sha256:
            raise RunStopped(f"The video for {label} is missing or has changed since the saved run.")
        specs.append(ClipSpec(video_path=path, label=label))
    config = RunConfig(
        video_path=specs[0].video_path, output_dir=directory, clips=specs, model_name=ASTRA_MODEL,
        max_duration_s=settings["max_duration_s"], max_frames=sum(len(r["frame_ids"]) for r in reads),
        subjects=settings["subjects"], full_size_crops=full,
    )
    library = VideoLibrary(config)
    keys = {clip.clip_id: key for key, clip in library.sources.items()}
    for number, read in enumerate(reads, 1):
        reply = library.respond(dict(
            type="video_read_call", execution="client", status="completed", call_id=f"replay-{number}",
            video_id=keys[read["angle"]], start_seconds=read["start_seconds"], end_seconds=read["end_seconds"],
            modalities=["frames"], frames=read["frames"],
        ))
        if isinstance(reply["output"], str):
            raise RunStopped(f"A saved read could not be replayed. {reply['output']}")
    before = saved.by_id()
    wanted = [(before[i].clip_id, before[i].source_frame_index) for r in reads for i in r["frame_ids"]]
    if [(f.clip_id, f.source_frame_index) for f in library.manifest.frames] != wanted:
        raise RunStopped("The replayed frames differ from the saved run.")
    return library


def build_request(library: VideoLibrary, subjects: list[str], *, table: bool) -> ModelRequest:
    system = REGION_TABLE if table else OBSERVE
    images = _images(library)
    prompt = subject_block(subjects) + "Review the labeled frames."
    names = "\n".join(Path(c.video_path).name for c in library.manifest.clips)
    assert_safe_prompt("native_video", system, prompt + "\n".join(i.label for i in images), names)
    return ModelRequest("region_review" if table else "native_evidence", system, prompt, images,
                        RegionReview if table else NativeEvidence, library.manifest)


def predict_inputs(request: ModelRequest) -> int:
    frames = request.manifest.frames
    patches = sum(math.ceil(f.width / 32) * math.ceil(f.height / 32) for f in frames)
    text = len(request.system) + len(request.user_text) + len(json.dumps(request.response_model.model_json_schema()))
    return math.ceil(TOKENS_PER_PATCH * patches + TOKENS_PER_IMAGE * len(frames) + text / 4)


def grade(answer: str, manifest: FrameManifest, *, table: bool, expected: Expectation | None) -> dict:
    """Read one saved answer. An unusable answer counts as a miss, never as missing data."""
    row: dict = dict(status="completed", reported=False if expected else None, top_region=None, loaded=[],
               errors=[], warnings=[], excerpts=[])
    try:
        review = (RegionReview if table else NativeEvidence).model_validate_json(answer)
    except ValidationError as exc:
        return dict(row, status="invalid", errors=[f"Unreadable answer ({exc.error_count()} field errors)."])
    if isinstance(review, RegionReview):
        row["errors"], row["warnings"] = check_review(review, manifest)
    else:
        row["errors"] = validate_native_investigation(review.review(), manifest)
    if row["errors"]:
        return dict(row, status="invalid")
    frames = manifest.by_id()

    def in_window(ids: list[str]) -> bool:
        times = [frames[i].time_s for i in ids if i in frames]
        window = expected.window if expected else None
        return bool(times) and (window is None or any(window[0] <= t <= window[1] for t in times))

    if isinstance(review, RegionReview):
        row["loaded"] = [f"{r.side} {r.region}" for r in review.rows if r.loaded == "yes"]
        if review.ranking:
            top = review.ranking[0]
            row["top_region"] = f"{top.side} {top.region} ({top.share}%)"
        elif not row["errors"]:
            row["top_region"] = "none"
        for r in review.rows:
            if expected and (r.region, r.side) == (expected.region, expected.side):
                row["reported"] |= r.visibility != "no" and r.loaded == "yes" and in_window(r.frame_ids)
                row["excerpts"].append(f"visible {r.visibility}, loaded {r.loaded}. {r.contact} After: {r.afterward} "
                                       f"Equipment: {r.equipment} [{', '.join(r.frame_ids)}]")
    elif expected:
        part = re.compile(rf"\b(?:{_PART_WORDS[expected.region]})\b", re.IGNORECASE)
        side = re.compile(rf"\b{expected.side}\b" if expected.side != "center" else "", re.IGNORECASE)
        for finding in review.findings:
            text = f"{finding.claim} {finding.rationale}"
            if part.search(text):
                # Require affirmative evidence in one clause. Unrelated loads in
                # the rationale cannot turn a negated observation into a hit.
                clauses = re.split(r"[.;!?\n]|\bbut\b", finding.claim + ". " + finding.rationale, flags=re.I)
                hit = any(part.search(c) and side.search(c) and not _NEGATIVE_LOAD.search(c)
                          and _LOAD.search(c) for c in clauses)
                row["reported"] |= bool(hit) and finding.verdict.value != "not_visible" and in_window(finding.frame_ids)
                row["excerpts"].append(f"{text} [{', '.join(finding.frame_ids)}]")
    return row


def _code_version() -> dict:
    root = str(Path(__file__).resolve().parents[3])
    try:
        return dict(commit=run_command(["git", "-C", root, "rev-parse", "HEAD"]).strip(),
                    uncommitted_changes=bool(run_command(["git", "-C", root, "status", "--porcelain", "src"]).strip()))
    except InjuryAnalysisError:
        return dict(commit=None, uncommitted_changes=None)


def _ask(client: OpenAI, request: ModelRequest, effort: str, folder: Path, spent: float, limit: float) -> dict:
    payload = _astra_input(request, effort)
    started = time.monotonic()
    try:
        count = client.responses.input_tokens.count(**payload).input_tokens
        if type(count) is not int or count <= 0:
            raise RunStopped("Missing input token count. No generation started.")
        if spent + _cost(ASTRA_MODEL, count + 512, OUTPUT_LIMIT) > limit:
            raise RunStopped(f"Stopped before the next review at ${spent:.2f} estimated spend, to stay under ${limit:.2f}. "
                             "Run the same command with a higher --max-cost-usd to continue.")
        response = client.responses.with_raw_response.create(
            **payload, store=False, max_output_tokens=OUTPUT_LIMIT).http_response.json()
    except OpenAIError as exc:
        raise RunStopped(f"API request failed ({type(exc).__name__}, status {getattr(exc, 'status_code', None)}). "
                         "Finished reviews are saved. Run the same command to continue.") from None
    # Save what was paid for before checking anything about it.
    folder.mkdir(parents=True)
    (folder / "response.json").write_text(json.dumps(response, indent=2) + "\n")
    usage = response.get("usage") or {}
    inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    cost = (_cost(ASTRA_MODEL, inputs, outputs) if type(inputs) is int and type(outputs) is int
            and min(inputs, outputs) >= 0 else None)
    record = dict(model=ASTRA_MODEL, effort=effort, images=len(request.images), input_tokens=inputs, output_tokens=outputs,
                  estimated_cost_usd=cost,
                  response_status=response.get("status"), latency_s=round(time.monotonic() - started, 3))
    (folder / "usage.json").write_text(json.dumps(record, indent=2) + "\n")
    if cost is None:
        raise RunStopped("Missing token usage. Stopping to protect the budget.")
    if spent + cost > limit:
        raise RunStopped("Reported usage exceeded the estimated budget. Stopping.")
    return record


def _results(output: Path, arms: list[str], repeats: int, frames: dict[bool, VideoLibrary],
             expected: Expectation | None) -> tuple[list[dict], str]:
    rows = []
    for arm in arms:
        full, table = ARMS[arm]
        for number in range(1, repeats + 1):
            folder = output / arm / f"run-{number:02d}"
            if not (folder / "response.json").is_file():
                continue
            response = json.loads((folder / "response.json").read_text())
            usage = json.loads((folder / "usage.json").read_text())
            if response.get("status") == "completed":
                row = grade(_output_text(response.get("output") or []), frames[full].manifest, table=table, expected=expected)
            else:
                row = dict(status="incomplete", reported=False if expected else None, top_region=None, loaded=[],
                           errors=[], warnings=[], excerpts=[])
            rows.append(dict(arm=arm, run=number, cost_usd=usage["estimated_cost_usd"], **row))
    lines = ["# Region test results", ""]
    if not rows:
        return rows, "\n".join([*lines, "No live reviews yet.", ""])
    if expected:
        lines += [f"Looking for: {expected.side} {expected.region} reported as loaded"
                  + (f", citing a frame from {expected.window[0]:g} to {expected.window[1]:g} s" if expected.window else "")
                  + ". This was used only for scoring.", ""]
    lines += ["| Version | Reviews | Usable | Reported it | First choices | Cost |", "|---|---:|---:|---:|---|---:|"]
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]
        if not mine:
            continue
        tops = Counter(re.sub(r" \(.*", "", r["top_region"]) for r in mine if r['status'] == 'completed' and r["top_region"])
        named = ", ".join(f"{name} x{n}" for name, n in tops.most_common()) or "not asked"
        hits = f"{sum(r['status'] == 'completed' and bool(r['reported']) for r in mine)} of {len(mine)}" if expected else "n/a"
        lines.append(f"| {arm} | {len(mine)} | {sum(r['status'] == 'completed' for r in mine)} | {hits} | {named} | "
                     f"${sum(r['cost_usd'] or 0 for r in mine):.2f} |")
    lines += ["", "The current prompt is graded by a word search, so read its excerpts before trusting that column.", ""]
    for r in rows:
        lines += [f"## {r['arm']} run {r['run']}: {r['status']}", ""]
        if r["top_region"]:
            lines += [f"First choice: {r['top_region']}. Marked as loaded: {', '.join(r['loaded']) or 'nothing'}.", ""]
        lines += [f"- {text}" for text in r["excerpts"]] or (["- Never mentions it."] if expected else [])
        lines += [f"- Error: {text}" for text in r["errors"]] + [f"- Warning: {text}" for text in r["warnings"]] + [""]
    return rows, "\n".join(lines)


def run_region_test(source: Path, output: Path, *, angles: list[str], arms: list[str], repeats: int, effort: str,
                    live: bool, max_cost_usd: float, expected: Expectation | None = None) -> str:
    """Prepare or continue a test. Finished reviews in the output folder are never repeated."""
    source, output = source.resolve(), output.resolve()
    if repeats < 1 or not math.isfinite(max_cost_usd) or max_cost_usd <= 0:
        raise RunStopped("Use at least one repeat and a positive spend limit.")
    path = output / "test_config.json"
    if output.exists() and any(output.iterdir()) and not path.is_file():
        raise RunStopped("Use a new folder, or one from an earlier region test.")
    subjects: list[str] = []
    with tempfile.TemporaryDirectory(prefix="region-test-") as temporary:
        frames: dict[bool, VideoLibrary] = {}
        for full in sorted({ARMS[arm][0] for arm in arms}):
            folder = Path(temporary) / ("full" if full else "shrunk")
            folder.mkdir()
            frames[full] = replay_reads(source, angles, folder, full=full)
            subjects = json.loads((source / "run_config.json").read_text())["subjects"]
        requests = {arm: build_request(frames[ARMS[arm][0]], subjects, table=ARMS[arm][1]) for arm in arms}
        fixed = dict(source_run=source.name, model=ASTRA_MODEL, effort=effort, subjects=subjects,
                     angles=[c.clip_id for c in next(iter(frames.values())).manifest.clips],
                     prompts={name: hashlib.sha256(text.encode()).hexdigest()
                              for name, text in (("current", OBSERVE), ("table", REGION_TABLE))})
        images = {("full" if full else "shrunk"): [file_sha256(lib.directory / f.path) for f in lib.manifest.frames]
                  for full, lib in frames.items()}
        saved = json.loads(path.read_text()) if path.is_file() else None
        if saved and (saved["fixed"] != fixed or any(saved["images"].get(k, v) != v for k, v in images.items())):
            raise RunStopped("That folder holds a different test (other frames, prompts, effort or player). Use a new one.")
        output.mkdir(parents=True, exist_ok=True)
        for full, library in frames.items():
            kept = output / ("frames-full" if full else "frames-shrunk")
            if not kept.exists():
                shutil.copytree(library.directory, kept)
        for arm, request in requests.items():
            (output / arm).mkdir(exist_ok=True)
            (output / arm / "prompt.txt").write_text(render_prompt_log(request))
        settings = dict(fixed=fixed, images={**(saved or {}).get("images", {}), **images},
                        code=_code_version(), repeats=repeats, arms=arms,
                        scoring_only=dict(region=expected.region, side=expected.side, window=expected.window)
                        if expected else None)
        path.write_text(json.dumps(settings, indent=2) + "\n")

        todo = [(arm, n) for n in range(1, repeats + 1) for arm in arms
                if not (output / arm / f"run-{n:02d}" / "response.json").is_file()]
        predicted = {arm: predict_inputs(request) for arm, request in requests.items()}
        lines = ["| Version | Frames | Input tokens | Estimate per review |", "|---|---:|---:|---:|"]
        lines += [f"| {arm} | {len(requests[arm].images)} | about {predicted[arm]:,} | "
                  f"${_cost(ASTRA_MODEL, predicted[arm], TYPICAL_OUTPUT[ARMS[arm][1]]):.2f} |" for arm in arms]
        total = sum(_cost(ASTRA_MODEL, predicted[arm], TYPICAL_OUTPUT[ARMS[arm][1]]) for arm, _ in todo)
        lines += ["", f"{len(todo)} reviews left, about ${total:.2f}. Limit for this command ${max_cost_usd:.2f}."]
        plan = "\n".join(lines)

        stopped = None
        if live and todo:
            logging.info("%s", plan)
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise RunStopped("--live requires OPENAI_API_KEY.")
            client = OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0)
            spent = 0.0
            # One of each version per round, so an early stop still leaves an even comparison.
            for arm, number in todo:
                try:
                    record = _ask(client, requests[arm], effort, output / arm / f"run-{number:02d}", spent, max_cost_usd)
                except RunStopped as exc:
                    stopped = exc
                    break
                spent += record["estimated_cost_usd"]
                logging.info("%s run %d · $%.2f · $%.2f so far", arm, number, record["estimated_cost_usd"], spent)
        rows, summary = _results(output, arms, repeats, frames, expected)
        (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        (output / "results.md").write_text(summary)
    if stopped:
        raise stopped
    if live:
        return summary.split("\n## ")[0].rstrip()
    done = "" if not rows else summary.split("\n## ")[0].rstrip() + "\n\n"
    return done + "No API calls were made.\n\n" + plan + "\n\nAdd --live to run it."
