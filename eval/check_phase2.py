"""Compare the local checkout and optional run metadata with the frozen pilot. Offline only."""

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "eval" / "phase2.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_run(directory: Path, settings: dict, head: str, mock: bool) -> None:
    config = json.loads((directory / "run_config.json").read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{directory}: invalid run configuration")
    expected = {**settings, "git_commit": head, "git_dirty": False, "mock": mock}
    differences = [
        key for key, value in expected.items()
        if config.get(key) != value or isinstance(config.get(key), bool) != isinstance(value, bool)
    ]
    if config.get("resumptions"):
        differences.append("resumptions")
    if differences:
        raise ValueError(f"{directory}: incompatible fields: {', '.join(differences)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="Run directories from this checkout")
    parser.add_argument("--mock", action="store_true", help="Check scripted demo settings instead of live runs")
    args = parser.parse_args()
    try:
        profile = json.loads(PROFILE.read_text())
        head = git("rev-parse", "HEAD")
        if git("status", "--porcelain", "--untracked-files=all"):
            raise ValueError("Use a clean checkout for the pilot")
        for path, expected in profile["git_objects"].items():
            if git("rev-parse", f"HEAD:{path}") != expected:
                raise ValueError(f"{path} differs from {profile['baseline_commit'][:12]}")
        for directory in args.runs:
            check_run(directory, profile["run_settings"], head, args.mock)
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        parser.exit(1, f"Phase 2 check failed: {exc}\n")
    print(f"Frozen source and dependency files match at {head[:12]}.")
    if args.runs:
        kind = "mock" if args.mock else "live"
        print(f"Settings matched for {len(args.runs)} {kind} runs. Completion and labels require separate checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
