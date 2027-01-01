import hashlib
import json
from pathlib import Path

import pytest

from injury_analysis.cli import main


@pytest.fixture
def rehearsal(monkeypatch, synthetic_video, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "eval"))
    from check_phase2 import PROFILE, check_run

    profile = json.loads(PROFILE.read_text())
    head = "a" * 40
    settings = profile["run_settings"]
    monkeypatch.setattr("injury_analysis.stages.native.git_version", lambda: dict(git_commit=head, git_dirty=False))
    def run(*extra):
        out = tmp_path / "demo"
        assert main([
            "native-video", "--mock", "--adaptive-finder", "--effort", "high", "--judge-effort", "medium",
            "--judge-policy", "always", "--max-duration", "120", "--max-frames", "180", "--max-cost-usd", "2",
            "--video", str(synthetic_video), "--label", "sideline", "--player-number", "7", "--jersey-color", "white",
            "--output", str(out), *extra,
        ]) == 0
        return out, settings, head, check_run

    return run


def test_phase2_rehearsal_and_settings_checks(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v2")
    check_run(out, settings, head, mock=True)
    with pytest.raises(ValueError, match="mock"):
        check_run(out, settings, head, mock=False)

    path = out / "run_config.json"
    original = json.loads(path.read_text())
    for field, change in [
        ("git_dirty", True), ("git_commit", "0" * 40), ("judge_policy", "auto"), ("max_frames", 90),
        ("max_cost_usd", 5), ("effort", "medium"), ("resumptions", [{}]), ("mock", 1),
        ("parent_run_id", "previous"), ("experiment_type", "exploratory"), ("runtime", {}),
    ]:
        path.write_text(json.dumps({**original, field: change}))
        with pytest.raises(ValueError, match=field):
            check_run(out, settings, head, mock=True)
    path.write_text(json.dumps(original))
    (out / "continuation.json").write_text("{}")
    with pytest.raises(ValueError, match="continuation"):
        check_run(out, settings, head, mock=True)


def test_exploratory_followup_is_separate(rehearsal):
    out, settings, head, check_run = rehearsal("--parent-run-id", "p02")
    config = json.loads((out / "run_config.json").read_text())
    assert config["parent_run_id"] == "p02" and config["experiment_type"] == "exploratory"
    with pytest.raises(ValueError, match="experiment_type"):
        check_run(out, settings, head, mock=True)


@pytest.mark.parametrize("override", ["tokens", "prompt", "ffmpeg", "patches"])
def test_runtime_overrides_are_visible_in_clean_checkout(rehearsal, monkeypatch, override):
    from injury_analysis.models import native_sol as sol
    from injury_analysis.video import frames

    if override == "tokens":
        monkeypatch.setattr(sol, "OUTPUT_LIMIT", 11_000)
    elif override == "prompt":
        monkeypatch.setattr(sol, "REGION_JUDGE", sol.REGION_JUDGE + " Changed.")
    elif override == "ffmpeg":
        original = frames.run_command
        monkeypatch.setattr(frames, "run_command", lambda args: original(args))
    else:
        monkeypatch.setattr(sol, "PATCH_LIMIT", 21_000)
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v2")
    with pytest.raises(ValueError, match="runtime"):
        check_run(out, settings, head, mock=True)


def test_phase2_checks_saved_prompts(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v2")
    prompt = out / "region_review_prompt.txt"
    prompt.write_text(prompt.read_text().replace("SYSTEM:\n", "SYSTEM:\nModified "))
    with pytest.raises(ValueError, match="region_review system prompt"):
        check_run(out, settings, head, mock=True)


def test_phase2_checks_each_request_and_preserves_failed_attempts(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v2")
    path = out / "run_config.json"
    config = json.loads(path.read_text())
    # Simulate the saved records only. No provider or credentials are involved.
    config.update(mock=False, status="stopped")
    path.write_text(json.dumps(config))
    check_run(out, settings, head, mock=False)
    rows = [dict(stage=k, response_model=v["model"], **v) for k, v in settings["runtime"]["stages"].items()]

    def save(status):
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (out / "usage.jsonl").write_bytes(data)
        config.update(status=status, usage_sha256=hashlib.sha256(data).hexdigest())
        path.write_text(json.dumps(config))

    save("completed")
    check_run(out, settings, head, mock=False)
    rows[-1].pop("response_model")
    save("partial")
    check_run(out, settings, head, mock=False)
    save("completed")
    with pytest.raises(ValueError, match="missing stage"):
        check_run(out, settings, head, mock=False)
    rows.append(dict(rows[-1], response_model="unexpected"))
    save("completed")
    with pytest.raises(ValueError, match="unknown model"):
        check_run(out, settings, head, mock=False)
    rows[-1]["response_model"] = rows[-1]["model"]
    rows[-2]["max_output_tokens"] = 11_000
    save("completed")
    with pytest.raises(ValueError, match="native_judge request differs in max_output_tokens"):
        check_run(out, settings, head, mock=False)
    (out / "usage.jsonl").write_text("")
    with pytest.raises(ValueError, match="inconsistent usage"):
        check_run(out, settings, head, mock=False)
