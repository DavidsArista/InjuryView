"""Local evidence and accounting for an interrupted Architecture C judge."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from injury_analysis.config import RunConfig
from injury_analysis.errors import RunStopped
from injury_analysis.provenance import file_sha256
from injury_analysis.video.frames import FrameManifest
from injury_analysis.video.native import VideoLibrary


def git_version() -> dict:
    """Record the checkout containing the code, never the caller's unrelated repository."""
    root = Path(__file__).resolve().parents[3]
    unknown = dict(git_commit=None, git_dirty=None)
    if not (root / ".git").exists():
        return unknown
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL,
                                           timeout=5).strip()
        return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.SubprocessError):
        return unknown


def usage_summary(directory: Path, *, breakdown: bool = False) -> dict:
    path = directory / "usage.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid usage row.")
        cost = row.get("estimated_cost_usd")
        if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
            raise ValueError("Invalid cost in usage log.")
    summary: dict = dict(
        usage_sha256=file_sha256(path) if path.exists() else None,
        known_input_tokens=sum(r.get("input_tokens", 0) for r in rows),
        known_output_tokens=sum(r.get("output_tokens", 0) for r in rows),
        unknown_usage=any(r.get("estimated_cost_usd") is None for r in rows),
        known_estimated_cost_usd=sum(r.get("estimated_cost_usd") or 0 for r in rows),
    )
    if breakdown:
        summary["stage_costs_usd"] = {}
        for stage in ("find_moments", "region_review", "native_judge"):
            costs = [r.get("estimated_cost_usd") for r in rows if r.get("stage") == stage]
            if costs and None not in costs:
                summary["stage_costs_usd"][stage] = sum(costs)
        summary["unknown_usage"] |= not rows
    return summary


def evidence_hashes(directory: Path) -> dict:
    names = ("capture_plan.json", "moments.json", "decision_manifest.json", "video_reads.jsonl",
             "first_review.json", "judge_decision.json")
    return {name: file_sha256(directory / name) for name in names}


def verify_resume(config: RunConfig, settings: dict, raise_total_usd: float | None = None) -> tuple[dict, VideoLibrary]:
    """Verify the run before writing anything or making even a token-count request."""
    directory = config.output_dir
    try:
        if (directory / ".judge-in-flight").exists():
            raise RunStopped("Interrupted judge request with unknown cost. Cannot safely resume.")
        prior = json.loads((directory / "run_config.json").read_text())
        if prior["status"] != "partial" or prior["final_source"] != "review":
            raise RunStopped("Only a partial Architecture C judge can be resumed.")
        if prior.get("experiment_type") in ("phase2-v2", "phase2-v3"):
            raise RunStopped("The Phase 2 pilot excludes judge resumptions.")
        if "runtime" in prior and any(prior[key] != settings[key] for key in (
            "runtime", "experiment_type", "parent_run_id",
        )):
            raise RunStopped("Resume requires the original runtime settings and experiment metadata.")
        if any(prior[key] != settings[key] for key in (
            "architecture", "model", "effort", "mock", "judge_effort", "subjects", "max_frames",
            "max_duration_s", "full_size_crops", "judge_policy", "max_cost_usd",
        )):
            raise RunStopped("Resume requires the original settings, subjects and total cost limit.")
        usage = usage_summary(directory)
        if (not config.mock and not usage["known_input_tokens"]) or usage["unknown_usage"] or any(
            prior[k] != v for k, v in usage.items()
        ):
            raise RunStopped("Cannot resume with unknown or changed usage.")
        spent = usage["known_estimated_cost_usd"]
        if not math.isfinite(spent) or not 0 <= spent < (raise_total_usd or config.max_cost_usd):
            raise RunStopped("No remaining estimated budget.")
        if prior["evidence_sha256"] != evidence_hashes(directory):
            raise RunStopped("Saved judge evidence changed.")
        if not json.loads((directory / "judge_decision.json").read_text())["requested"]:
            raise RunStopped("No judge was requested.")
        manifest = FrameManifest.model_validate_json((directory / "decision_manifest.json").read_text())
        expected = [(c.clip_id, c.video_sha256) for c in manifest.clips]
        if expected != [(c.label, file_sha256(c.video_path)) for c in config.clips]:
            raise RunStopped("Source angles or video contents changed.")
        if not prior.get("judge_fingerprint"):
            raise RunStopped("No verified judge request to resume.")
        if not all((directory / frame.path).is_file() for frame in manifest.frames):
            raise RunStopped("Missing saved frame. Cannot resume the judge.")
        return prior, VideoLibrary(config, saved=manifest)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise RunStopped("Missing or invalid Architecture C checkpoint.") from exc
