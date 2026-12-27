import json
import subprocess

import pytest

from injury_analysis.cli import main
from injury_analysis.errors import RunStopped
from injury_analysis.models import subscription
from injury_analysis.models.native import NativeEvidence, _judge_fixture


def _args(video, output):
    return ["native-video", "--subscription", "--a-plus", "--video", str(video),
            "--label", "wide", "--output", str(output), "--max-frames", "12"]


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Subscription mode must never load .env or initialize provider clients")

    for target in ("injury_analysis.cli.load_project_env", "injury_analysis.models.native.OpenAI",
                   "injury_analysis.models.native_muse.OpenAI"):
        monkeypatch.setattr(target, forbidden)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "MODEL_API_KEY", "MUSE_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.setenv(key, "not-for-codex")


@pytest.mark.parametrize("status", ["Logged in using an API key", "Not logged in", ""])
def test_reject_other_auth(monkeypatch, status):
    def stub(cmd, **kwargs):
        assert cmd == ["codex", "login", "status"]
        return subprocess.CompletedProcess(cmd, 0, "", status)

    monkeypatch.setattr(subprocess, "run", stub)
    with pytest.raises(RunStopped, match="signed in with ChatGPT"):
        subscription._signed_in_review("test", [], NativeEvidence, "high", {})


@pytest.mark.parametrize("flag", ["--mock", "--combined", "--max-cost-usd"])
def test_conflicting_mode(synthetic_video, tmp_path, flag):
    args = _args(synthetic_video, tmp_path)
    if flag == "--combined":
        args.remove("--a-plus")
    assert main(args + [flag] + (["5"] if flag == "--max-cost-usd" else [])) == 2
    assert not (tmp_path / "run_config.json").exists()


def test_subscription_pipeline(monkeypatch, synthetic_video, tmp_path):
    real = subprocess.run
    requests, logins = [], []
    evidence = NativeEvidence.model_validate(dict(findings=[
        dict(claim="The player moves.", verdict="directly_supported", rationale="Steps are visible.",
             frame_ids=[fid]) for fid in ("f001", "f007")
    ], limitations=[]))

    def fake(cmd, **kw):
        if cmd[0] != "codex":
            return real(cmd, **kw)
        assert not any(key.endswith("_API_KEY") or key == "OPENAI_BASE_URL" for key in kw["env"])
        if cmd[1] == "login":
            logins.append(kw["cwd"])
            return subprocess.CompletedProcess(cmd, 0, "", "Logged in using ChatGPT\n")
        root = kw["cwd"]
        assert cmd[1] == "exec" and "--ephemeral" in cmd and "--ignore-user-config" in cmd
        assert 'forced_login_method="chatgpt"' in cmd and "read-only" in cmd
        assert root == logins[-1] and root not in logins[:-1]
        assert all(p.suffix == ".jpg" or p.name == "schema.json" for p in root.iterdir())
        assert cmd.count("--image") == len(list(root.glob("*.jpg")))
        prompt = kw["input"]
        assert synthetic_video.name not in prompt and str(tmp_path) not in prompt
        assert "Describe limitations without frame numbers" in prompt
        assert "'tissue damage'" in prompt
        schema = json.loads((root / "schema.json").read_text())["title"]
        requests.append(schema)
        if schema == "FocusPlan":
            result = json.dumps(dict(
                selections=[dict(anchor=f, event_visible=True, reaction_visible=False, last_reaction="",
                                 obstructed=False, unsafe_caption=False, masks=[]) for f in ("f001", "f021")],
                focuses=[dict(anchor_frame_id=f, x_percent=50, y_percent=50) for f in ("f001", "f021")]))
        elif schema == "NativeEvidence":
            assert "native_evidence" not in prompt and "anchor_frame_id" not in prompt
            result = evidence.model_dump_json()
            if requests.count(schema) == 1:
                result = result.replace("f007", "f999")
            else:
                assert "Correct these errors" in prompt
        else:
            assert schema == "JudgedVerdict"
            assert "<native_evidence>" in prompt and "Steps are visible." in prompt
            assert "f999" not in prompt and "anchor_frame_id" not in prompt
            result = _judge_fixture(evidence)[0]["content"][0]["text"]
        (root / "answer.json").write_text(result)
        return subprocess.CompletedProcess(cmd, 0, '{"type":"turn.completed","usage":{"input_tokens":123}}', "")

    monkeypatch.setattr(subprocess, "run", fake)
    args = _args(synthetic_video, tmp_path) + ["--video", str(synthetic_video), "--label", "other",
                                              "--judge-effort", "xhigh"]
    assert main(args) == 0
    assert requests == ["FocusPlan", "NativeEvidence", "NativeEvidence", "JudgedVerdict"]
    assert all(not path.exists() for path in logins)
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["subscription"] and settings["status"] == "completed"
    assert settings["known_estimated_cost_usd"] == 0
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert [r["effort"] for r in rows] == ["medium", "high", "high", "xhigh"]
    assert [r["status"] for r in rows] == ["completed", "invalid", "completed", "completed"]
    assert rows[-1]["frames"] == 12 and rows[-1]["images"] == 3
    assert "Subscription A+" in (tmp_path / "report.md").read_text()
    assert "Subscription A+" in (tmp_path / "details.md").read_text()


def test_subscription_stops_on_failure(monkeypatch, synthetic_video, tmp_path):
    def fail(*args):
        raise RunStopped("Session unavailable")

    monkeypatch.setattr(subscription, "_signed_in_review", fail)
    assert main(_args(synthetic_video, tmp_path)) == 2
    assert json.loads((tmp_path / "run_config.json").read_text())["status"] == "stopped"
    assert not (tmp_path / "report.md").exists()


@pytest.mark.parametrize("event", [
    '{"type":"turn.failed"}',
    '{"type":"item.completed","item":{"type":"command_execution"}}',
    '{"type":"turn.started"}',
    'bad output',
])
def test_subscription_refuses_unverified_results(monkeypatch, event):
    def stub(cmd, **kw):
        if cmd[1] == "login":
            return subprocess.CompletedProcess(cmd, 0, "", "Logged in using ChatGPT")
        (kw["cwd"] / "answer.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, event, "")

    monkeypatch.setattr(subprocess, "run", stub)
    with pytest.raises(RunStopped):
        subscription._signed_in_review("test", [], NativeEvidence, "high", {})
