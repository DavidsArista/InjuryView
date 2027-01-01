"""Compare the local checkout and optional run metadata with the frozen pilot. Offline only."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "eval" / "phase2-v2.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_execution(directory: Path, config: dict, stages: dict, mock: bool) -> None:
    """Check every attempt, including retries. A stopped run can predate the first request."""
    status = config.get("status")
    if status not in ("completed", "partial", "stopped"):
        raise ValueError(f"{directory}: missing or unfinished run status")
    path = directory / "usage.jsonl"
    data = path.read_bytes() if path.exists() else None
    digest = hashlib.sha256(data).hexdigest() if data is not None else None
    if "usage_sha256" not in config or config["usage_sha256"] != digest or (mock and data is not None):
        raise ValueError(f"{directory}: inconsistent usage log")

    attempted = set()
    answered = set()
    for line in (data or b"").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("stage") not in stages:
            raise ValueError(f"{directory}: unknown request stage")
        stage = row["stage"]
        attempted.add(stage)
        for key, expected in stages[stage].items():
            if row.get(key) != expected:
                raise ValueError(f"{directory}: {stage} request differs in {key}")
        if "response_model" in row or "input_tokens" in row:
            if row.get("response_model") != stages[stage]["model"]:
                raise ValueError(f"{directory}: {stage} returned a different or unknown model")
            answered.add(stage)

    required = set(stages) if status == "completed" else set()
    if status == "partial":
        required = {"find_moments", "region_review"}
    if not mock and required - answered:
        raise ValueError(f"{directory}: missing stage usage")
    for stage, expected in stages.items():
        prompt = directory / f"{stage}_prompt.txt"
        if stage not in (required | attempted) and not prompt.exists():
            continue
        header = f"STAGE: {stage}\n\nSYSTEM:\n"
        log = prompt.read_text()
        system, separator, _ = log.removeprefix(header).partition("\n\nUSER:\n")
        if (not log.startswith(header) or not separator
                or hashlib.sha256(system.encode()).hexdigest() != expected["system_prompt_sha256"]):
            raise ValueError(f"{directory}: {stage} system prompt differs")


def check_run(directory: Path, settings: dict, head: str, mock: bool) -> None:
    config = json.loads((directory / "run_config.json").read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{directory}: invalid run configuration")
    expected = {**settings, "git_commit": head, "git_dirty": False, "mock": mock}
    differences = [
        key for key, value in expected.items()
        if key not in config or json.dumps(config[key], sort_keys=True) != json.dumps(value, sort_keys=True)
    ]
    if config.get("resumptions"):
        differences.append("resumptions")
    if (directory / "continuation.json").exists():
        differences.append("continuation")
    if differences:
        raise ValueError(f"{directory}: incompatible fields: {', '.join(differences)}")
    check_execution(directory, config, settings["runtime"]["stages"], mock)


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
                raise ValueError(f"{path} differs from {profile['version']} ({expected[:12]})")
        for directory in args.runs:
            check_run(directory, profile["run_settings"], head, args.mock)
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        parser.exit(1, f"Phase 2 check failed: {exc}\n")
    print(f"Frozen {profile['version']} source, checker and dependency files match at {head[:12]}.")
    if args.runs:
        kind = "mock" if args.mock else "live"
        print(f"Settings matched for {len(args.runs)} {kind} runs. Completion and labels require separate checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
