"""Offline checks shared by the v3 runner and the evaluation report.

The analysis process reads the neutral schedule, never the reference labels.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from injury_analysis.config import RunConfig
from injury_analysis.errors import RunStopped
from injury_analysis.provenance import file_sha256
from injury_analysis.video.ffmpeg import run_command

ROOT = Path(__file__).resolve().parents[2]
PROFILE = "eval/phase2-v3.json"
VERSION = "phase2-v3"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL, timeout=15).strip()


def frozen_profile() -> tuple[dict, str]:
    """The first commit adding the profile pins the profile itself without a circular hash."""
    try:
        if _git("rev-parse", "--is-shallow-repository") != "false":
            raise RunStopped("Use a full Git clone for the frozen v3 evaluation.")
        head = _git("rev-parse", "HEAD")
        if head != _git("log", "-1", "--diff-filter=A", "--format=%H", "--", PROFILE):
            raise RunStopped("Use the frozen phase2-v3 checkout. See docs/phase-2-v3.md.")
        if _git("status", "--porcelain", "--untracked-files=all"):
            raise RunStopped("The v3 evaluation requires a clean checkout.")
        profile = json.loads((ROOT / PROFILE).read_text())
        if profile["version"] != VERSION:
            raise RunStopped("Wrong pilot profile version.")
        for path, expected in profile["git_objects"].items():
            if _git("rev-parse", f"HEAD:{path}") != expected:
                raise RunStopped(f"Frozen object mismatch for {path}.")
        return profile, head
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise RunStopped("Cannot verify the frozen phase2-v3 checkout.") from exc


def environment() -> dict:
    """Check the installed runtime dependency closure for this platform against uv.lock."""
    try:
        from packaging.markers import Marker
    except ImportError as exc:
        raise RunStopped("Install the locked dev extra for pilot verification.") from exc
    packages = {p["name"]: p for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    pending = ["injury-analysis", "packaging"]
    versions: dict[str, str] = {}
    while pending:
        name = pending.pop()
        if name in versions:
            continue
        package = packages[name]
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise RunStopped(f"Missing locked package {name}.") from None
        if installed != package["version"]:
            raise RunStopped(f"Installed {name} differs from uv.lock.")
        versions[name] = installed
        pending.extend(d["name"] for d in package.get("dependencies", [])
                       if "marker" not in d or Marker(d["marker"]).evaluate())
    tools = {}
    for name in ("ffmpeg", "ffprobe"):
        lines = run_command([name, "-version"]).splitlines()
        if not lines or not lines[0].startswith(f"{name} version "):
            raise RunStopped(f"Cannot identify {name}.")
        tools[name] = lines[0]
    return dict(python=platform.python_version(), packages=versions, **tools)


def schedule(plays: list[dict], profile: dict) -> dict[str, dict]:
    return {f"{play['event_id']}-r{repeat}": play for repeat in range(1, profile["pilot"]["attempts_per_play"] + 1)
            for play in plays}


def read_lock(root: Path, mock: bool, profile: dict, head: str) -> tuple[dict, str]:
    data = (root / "pilot-lock.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != (root / "pilot-lock.sha256").read_text().strip():
        raise RunStopped("Pilot lock has changed.")
    lock = json.loads(data)
    if lock["mock"] is not mock or lock["git_commit"] != head or lock["version"] != VERSION:
        raise RunStopped("Pilot lock has the wrong mode or revision.")
    if lock["environment"] != environment():
        raise RunStopped("Python, packages or FFmpeg tools changed after the cohort was locked.")
    attempts = schedule(lock["plays"], profile)
    count = sum(profile["pilot"]["plays"].values()) * profile["pilot"]["attempts_per_play"]
    if len(attempts) != count or list(attempts) != lock["attempts"]:
        raise RunStopped("Invalid locked attempt schedule.")
    return lock, digest


def preflight(config: RunConfig, settings: dict) -> dict:
    """Refuse an incompatible attempt before creating a client, run directory or claim."""
    profile, head = frozen_profile()
    expected = {**profile["run_settings"], "git_commit": head, "git_dirty": False}
    mismatches = [k for k, v in expected.items() if k not in settings or settings[k] != v]
    if mismatches:
        raise RunStopped("Incompatible v3 settings: " + ", ".join(mismatches))
    root = config.output_dir.parent
    attempt = config.output_dir.name
    try:
        lock, digest = read_lock(root, config.mock, profile, head)
        play = schedule(lock["plays"], profile).get(attempt)
        if not play or config.output_dir.is_symlink():
            raise RunStopped("Output must be a scheduled attempt under the pilot root.")
        if (root / "claims" / attempt).exists():
            raise RunStopped("Pilot attempt was already claimed.")
        for previous in lock["attempts"][:lock["attempts"].index(attempt)]:
            marker = root / "claims" / previous
            if not marker.is_file() or marker.read_text().strip() != digest:
                raise RunStopped(f"Out of order. Missing prior claim for {previous}.")
        actual = [[c.label, file_sha256(c.video_path)] for c in config.clips]
        if actual != play["angles"] or config.subjects != [play["subject"]]:
            raise RunStopped("Source hashes, angle order or subject differ from the locked play.")
        return dict(attempt_id=attempt, pilot_sha256=digest, environment=lock["environment"],
                    video_sha256=dict(actual))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RunStopped("Missing or invalid v3 cohort lock or input. Run the offline preflight.") from exc


def claim(directory: Path, digest: str) -> None:
    """An interrupted job consumes its scheduled slot, even if its directory goes missing."""
    try:
        with (directory.parent / "claims" / directory.name).open("x") as handle:
            handle.write(digest + "\n")
    except OSError as exc:
        raise RunStopped("Could not exclusively claim the scheduled attempt.") from exc
