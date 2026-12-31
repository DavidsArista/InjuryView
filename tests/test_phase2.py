import json
from pathlib import Path

import pytest

from injury_analysis.cli import main


def test_phase2_rehearsal_and_settings_checks(monkeypatch, synthetic_video, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "eval"))
    from check_phase2 import PROFILE, check_run

    profile = json.loads(PROFILE.read_text())
    head = profile["baseline_commit"]
    settings = profile["run_settings"]
    monkeypatch.setattr("injury_analysis.stages.native.git_version", lambda: dict(git_commit=head, git_dirty=False))
    out = tmp_path / "demo"
    assert main([
        "native-video", "--mock", "--adaptive-finder", "--effort", "high", "--judge-effort", "medium",
        "--judge-policy", "always", "--max-duration", "120", "--max-frames", "180", "--max-cost-usd", "2",
        "--video", str(synthetic_video), "--label", "sideline", "--player-number", "7", "--jersey-color", "white",
        "--output", str(out),
    ]) == 0
    check_run(out, settings, head, mock=True)
    with pytest.raises(ValueError, match="mock"):
        check_run(out, settings, head, mock=False)

    path = out / "run_config.json"
    original = json.loads(path.read_text())
    for field, change in [
        ("git_dirty", True), ("git_commit", "0" * 40), ("judge_policy", "auto"), ("max_frames", 90),
        ("max_cost_usd", 5), ("effort", "medium"), ("resumptions", [{}]), ("mock", 1),
    ]:
        path.write_text(json.dumps({**original, field: change}))
        with pytest.raises(ValueError, match=field):
            check_run(out, settings, head, mock=True)
