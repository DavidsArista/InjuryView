import hashlib
import json
import shutil
from types import SimpleNamespace

import pytest

from injury_analysis import pilot
from injury_analysis.cli import main
from injury_analysis.errors import RunStopped
from injury_analysis.provenance import file_sha256


@pytest.fixture
def workspace(monkeypatch, synthetic_video, tmp_path):
    # Small unit-test cohort. CI also rehearses all 30 slots in the real frozen checkout.
    monkeypatch.syspath_prepend(str(pilot.ROOT / "eval"))
    import check_phase2_v3 as checker

    profile = json.loads((pilot.ROOT / pilot.PROFILE).read_text())
    profile["pilot"]["plays"] = {"knee": 1}
    head = "a" * 40
    monkeypatch.setattr("injury_analysis.stages.native.git_version", lambda: dict(git_commit=head, git_dirty=False))
    monkeypatch.setattr(pilot, "frozen_profile", lambda: (profile, head))
    monkeypatch.setattr(pilot, "environment", lambda: {"python": "test"})
    root, cohort, annotations = [tmp_path / name for name in ("runs", "cohort.json", "labels.json")]
    subject = "Player 7 white jersey"
    play = dict(event_id="p01", event_date="2026-10-15", group="knee", subject=subject,
                angles=[dict(angle="sideline", video=str(synthetic_video))])
    label = dict(event_id="p01", annotator="A", reference=dict(side="left", region="knee", structure="ACL"),
                 subject=subject, angles=[dict(angle="sideline", video_sha256=file_sha256(synthetic_video))])
    cohort.write_text(json.dumps(dict(plays=[play])))
    annotations.write_text(json.dumps(dict(events=[label])))

    def prepare(mock=True):
        return checker.prepare(root, cohort, annotations, profile, head, mock)

    def run(*extra, expected=0, attempt="p01-r1", mock=True):
        out = root / attempt
        assert main([
            "native-video", *(["--mock"] if mock else []), "--adaptive-finder", "--effort", "high",
            "--judge-effort", "medium", "--judge-policy", "always", "--max-duration", "120", "--max-frames", "180",
            "--max-cost-usd", "2", "--video", str(synthetic_video), "--label", "sideline",
            "--player-number", "7", "--jersey-color", "white", "--output", str(out), *extra,
        ]) == expected
        return out, profile["run_settings"], head, checker.check_run

    return SimpleNamespace(root=root, prepare=prepare, run=run, annotations=annotations, cohort=cohort,
                           checker=checker, profile=profile, head=head, play=play, label=label)


@pytest.fixture
def rehearsal(workspace):
    workspace.prepare()
    return workspace.run


def test_phase2_rehearsal_and_settings_checks(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v3")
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
def test_runtime_overrides_block_execution(rehearsal, monkeypatch, override, capsys):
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
    out, *_ = rehearsal("--experiment-type", "phase2-v3", expected=2)
    assert not out.exists()
    assert "runtime" in capsys.readouterr().err


def test_phase2_checks_saved_prompts(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v3")
    prompt = out / "region_review_prompt.txt"
    prompt.write_text(prompt.read_text().replace("SYSTEM:\n", "SYSTEM:\nModified "))
    with pytest.raises(ValueError, match="region_review system prompt"):
        check_run(out, settings, head, mock=True)


def test_phase2_checks_each_request_and_preserves_failed_attempts(rehearsal):
    out, settings, head, check_run = rehearsal("--experiment-type", "phase2-v3")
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


@pytest.mark.parametrize("extra", [
    ["--max-cost-usd", "5"], ["--judge-policy", "auto"], ["--player-number", "8"],
    ["--max-frames", "179"], ["--parent-run-id", "p01"], ["--resume-judge"],
    ["--experiment-type", "phase2-v2"],
])
def test_invalid_pilot_never_constructs_client(workspace, monkeypatch, extra):
    workspace.prepare(mock=False)
    monkeypatch.setattr("injury_analysis.models.native.OpenAI", lambda **kw: pytest.fail("client created"))
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    out, *_ = workspace.run("--experiment-type", pilot.VERSION, *extra, expected=2, mock=False)
    assert not out.exists() and not list((workspace.root / "claims").iterdir())


def test_reject_bad_source_schedule_revision_and_environment(workspace, monkeypatch, capsys):
    workspace.prepare()
    args = ["--experiment-type", pilot.VERSION]
    for attempt in ("p02-r1", "p01-r2"):
        out, *_ = workspace.run(*args, attempt=attempt, expected=2)
        assert not out.exists()
    with monkeypatch.context() as patch:
        patch.setattr(pilot, "environment", lambda: {"python": "changed"})
        workspace.run(*args, expected=2)
        assert "changed after" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr("injury_analysis.stages.native.git_version", lambda: dict(git_commit="other", git_dirty=False))
        workspace.run(*args, expected=2)
        assert "git_commit" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(pilot, "file_sha256", lambda p: "0" * 64)
        workspace.run(*args, expected=2)
        assert "Source hashes" in capsys.readouterr().err
    workspace.run(*args, expected=2, mock=False)
    assert "wrong mode" in capsys.readouterr().err
    lock = workspace.root / "pilot-lock.json"
    lock.write_text(lock.read_text() + " ")
    workspace.run(*args, expected=2)
    assert "lock has changed" in capsys.readouterr().err
    assert not list((workspace.root / "claims").iterdir())


def test_locked_ledger_preserves_missing_and_duplicate_attempts(workspace, capsys):
    workspace.prepare()
    out, *_ = workspace.run("--experiment-type", pilot.VERSION)
    shutil.copytree(out, workspace.root / "rerun")
    capsys.readouterr()
    args = ["--mock", "--root", str(workspace.root), "--report", "--annotations", str(workspace.annotations)]
    assert workspace.checker.main(args) == 2
    report = json.loads(capsys.readouterr().out)
    assert len(report["ledger"]) == 3
    assert report["all_attempts"]["scheduled_completion"] == {"count": 1, "denominator": 3}
    assert report["primary"]["excluded_mocks"] == 1
    assert "duplicate" in report["errors"][0]
    assert report["all_attempts"]["ledger_statuses"] == {"completed": 1, "missing": 2}
    out.rename(workspace.root / "hidden")
    workspace.run("--experiment-type", pilot.VERSION, expected=2)
    assert "already claimed" in capsys.readouterr().err
    workspace.annotations.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        workspace.checker.main(args)
    assert exc.value.code == 2 and "labels or aliases changed" in capsys.readouterr().err


def test_report_separates_primary_partial_and_stopped(workspace, synthetic_video, monkeypatch):
    from test_sol_finder import _install, _moment, _capture_plan, _table, _verdict

    workspace.prepare(mock=False)
    _install(monkeypatch, plan=[_capture_plan(_moment()), _capture_plan(_moment()), 500],
             table=[_table()], verdict=[_verdict(), 500])
    for i, code in enumerate([0, 2, 2], 1):
        workspace.run("--experiment-type", pilot.VERSION, mock=False, expected=code, attempt=f"p01-r{i}")
    report = workspace.checker.reconcile(workspace.root, workspace.annotations, workspace.profile, workspace.head, False)
    assert not report["errors"]
    assert report["primary"]["runs"] == 1
    assert report["all_attempts"]["statuses"] == {"completed": 1, "partial": 1, "stopped": 1}
    assert report["all_attempts"]["reviewer"]["injury_availability"] == {"count": 2, "denominator": 3}
    assert report["all_attempts"]["judge"]["injury_availability"] == {"count": 1, "denominator": 3}
    assert report["all_attempts"]["cost"]["unknown_runs"] == 2
    path = workspace.root / "p01-r2/run_config.json"
    data = json.loads(path.read_text())
    data["attempt_id"] = "p01-r1"
    path.write_text(json.dumps(data))
    report = workspace.checker.reconcile(workspace.root, workspace.annotations, workspace.profile, workspace.head, False)
    assert report["ledger"][1]["status"] == "invalid"
    assert "Duplicate" in report["errors"][0]


@pytest.mark.parametrize("change", ["old", "control", "hash", "missing", "group", "duplicate", "subject"])
def test_reject_invalid_cohort(workspace, change):
    if change == "old":
        workspace.play["event_date"] = "2026-05-18"
    if change == "control":
        workspace.label["reference"] = {"control": True}
    if change == "hash":
        workspace.label["angles"][0]["video_sha256"] = "0" * 64
    if change == "subject":
        workspace.play["subject"] = "Player 5"
    if change == "missing":
        del workspace.label["reference"]["structure"]
    if change == "group":
        workspace.play["group"] = "muscle"
    plays, events = [workspace.play], [workspace.label]
    if change == "duplicate":
        workspace.profile["pilot"]["plays"]["knee"] = 2
        plays.append(dict(workspace.play, event_id="p02"))
        events.append(dict(workspace.label, event_id="p02"))
    workspace.cohort.write_text(json.dumps(dict(plays=plays)))
    workspace.annotations.write_text(json.dumps(dict(events=events)))
    with pytest.raises(ValueError):
        workspace.prepare()
    assert not workspace.root.exists()


def test_reject_unfrozen_checkout_and_installed_drift(monkeypatch):
    def wrong_head(*args):
        if "--is-shallow-repository" in args:
            return "false"
        return "new-head" if args[-1] == "HEAD" else "frozen-head"

    monkeypatch.setattr(pilot, "_git", wrong_head)
    with pytest.raises(RunStopped, match="frozen phase2-v3 checkout"):
        pilot.frozen_profile()
    monkeypatch.setattr(pilot.metadata, "version", lambda name: "changed")
    with pytest.raises(RunStopped, match="differs from uv.lock"):
        pilot.environment()
