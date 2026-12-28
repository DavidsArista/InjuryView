import json
import shutil
from pathlib import Path

import pytest

from injury_analysis.cli import main
from injury_analysis.provenance import file_sha256


PUBLIC = Path(__file__).resolve().parents[1] / "eval"


def test_benchmark_reproduces_both_comparisons_without_local_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["benchmark", "--offline", "--eval-dir", str(PUBLIC)]) == 0
    text = capsys.readouterr().out
    assert "previous · 6/6 completed · reviewer 3/5 · judge 3/5" in text
    assert "updated · 5/6 completed · reviewer 3/5 · judge 5/5" in text
    assert "$6.51424 known · 1 with unknown charges" in text


@pytest.mark.parametrize(
    "change",
    ["prediction", "another_miss", "stage", "timing", "routing", "spend", "hash", "missing", "duplicate", "expected"],
)
def test_benchmark_rejects_drift(change, tmp_path):
    for name in ("architecture-c.json", "architecture-c-labels.json", "expected_metrics.json"):
        shutil.copyfile(PUBLIC / name, tmp_path / name)
    export = tmp_path / "architecture-c.json"
    cases = json.loads(export.read_text())
    run = cases[0]["updated"]
    if change == "prediction":
        run["judge"]["injury_type"] = "Contusion, no evidence of hamstring strain"
    elif change == "another_miss":
        run["first_review"]["injury_type"] = "Thigh bruise"
    elif change == "timing":
        run["calls"][-1]["latency_s"] += 1
    elif change == "routing":
        run["routing"]["loaded"] = "yes"
    elif change == "stage":
        run["calls"][0]["stage"] = "region_review"
    elif change == "spend":
        run["calls"][0]["estimated_cost_usd"] = 0
    elif change == "hash":
        run["video_sha256"]["sideline"] = "a" * 64
    elif change == "missing":
        cases.pop()
    elif change == "duplicate":
        cases.append(cases[0])
    else:
        (tmp_path / "expected_metrics.json").write_text("{}")
    export.write_text(json.dumps(cases))
    for command in ("benchmark", "ablate"):
        assert main([command, "--offline", "--eval-dir", str(tmp_path)]) == 2


@pytest.mark.parametrize("extra", [[], ["--combined"], ["--a-plus"]])
def test_native_score_uses_native_artifacts_without_pooling_with_c(tmp_path, synthetic_video, extra):
    out = tmp_path / "native"
    assert main(["native-video", "--mock", "--video", str(synthetic_video), "--output", str(out), *extra]) == 0
    labels = tmp_path / "annotations.json"
    labels.write_text(
        json.dumps(
            {
                "events": [
                    dict(
                        event_id="play",
                        annotator="a",
                        reference={"control": True},
                        angles=[dict(video_sha256=file_sha256(synthetic_video))],
                    )
                ]
            }
        )
    )
    scores = tmp_path / "scores.json"
    args = ["score", "--annotations", str(labels), "--runs", str(out), "--output", str(scores)]
    assert main(args) == 0
    data = json.loads(scores.read_text())
    assert data["runs"][0]["mock"] and data["runs"][0]["false_alarm"] is False
    assert "region_totals" not in data
    for target in (labels, out / "native_report.json"):
        before = target.read_bytes()
        assert main([*args[:-1], str(target)]) == 2
        assert target.read_bytes() == before
    if "--a-plus" in extra:
        plan = out / "preparation/plan.json"
        original = plan.read_text()
        assert json.loads(original)["clips"][0]["source_sha256"] == file_sha256(synthetic_video)
        assert file_sha256(out / "preparation/angle1.mp4") != file_sha256(synthetic_video)
        plan.write_text(original + " ")
        assert main(args) == 2
        plan.write_text(original)
    (out / "native_report.json").write_text("{}")
    assert main(args) == 2


def test_policy_ablation_pairs_only_completed_attempts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["ablate", "--offline", "--eval-dir", str(PUBLIC)]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["attempted"], report["paired"], report["known_usd"]) == (6, 5, 6.51424)
    assert report["incomplete"] == [
        dict(event="richardson", known_usd=0.89554, wall_seconds=189.296, unknown_charges=2)
    ]
    results = report["policies"]
    for mode, judges, matches, usd, seconds in [
        ("always", 5, 5, 5.61870, 166.2856),
        ("auto", 3, 5, 4.77376, 144.3820),
        ("never", 0, 3, 3.53892, 116.4308),
    ]:
        row = results[mode]
        assert row["basis"] == ("recorded" if mode == "always" else "simulated")
        assert row["completed"] == row["eligible"] == len(row["events"]) == 5
        assert (row["judged"], row["matches"]) == (judges, matches)
        assert (row["estimated_usd"], row["mean_seconds"]) == (usd, seconds)
        assert all(event["event"] != "richardson" for event in row["events"])
    assert {r["event"] for r in results["auto"]["events"] if r["judged"]} == {"williams-long", "milton", "parsons"}
    assert main(args) == 0
    table = capsys.readouterr().out
    assert "| auto | simulated | 5/5 | 3 | 5/5 | $4.77376 | 144.4 |" in table
    assert "richardson incomplete" in table


def test_policy_comparison_is_independent_of_case_order(tmp_path):
    from injury_analysis.ablation import compare

    for name in ("architecture-c.json", "architecture-c-labels.json", "expected_metrics.json"):
        shutil.copyfile(PUBLIC / name, tmp_path / name)
    path = tmp_path / "architecture-c.json"
    path.write_text(json.dumps(json.loads(path.read_text())[::-1]))
    original = compare(PUBLIC)
    reordered = compare(tmp_path)
    for row in reordered["policies"].values():
        row["events"].reverse()
    assert original == reordered
