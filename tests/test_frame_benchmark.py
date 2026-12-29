import json
import shutil
from pathlib import Path

import pytest

from injury_analysis.cli import main
from injury_analysis.frame_benchmark import Sample, _logged_call, retained

PUBLIC = Path(__file__).resolve().parents[1] / "eval"


def test_offline_caps_match_saved_views_and_costs(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def fail(*args, **kwargs):
        pytest.fail("public replay attempted to read video or initialize a client")

    monkeypatch.setattr("injury_analysis.frame_benchmark.VideoLibrary", fail)
    monkeypatch.setattr("injury_analysis.models.native.OpenAI", fail)
    args = ["frame-benchmark", "--offline", "--eval-dir", str(PUBLIC)]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["incomplete"] == ["richardson"]
    assert report["baseline"] == 180
    assert report["tolerance_ms"] == 100
    budgets = report["budgets"]
    assert list(budgets) == ["60", "90", "120", "180"]
    for budget, images, exact, nearby, tokens, cost in (
        ("60", 297, 17, 61, 91717, 4.82424),
        ("90", 419, 75, 86, 126409, 5.51808),
        ("120", 438, 65, 85, 131569, 5.62128),
        ("180", 436, 92, 92, 131440, 5.61870),
    ):
        summary = budgets[budget]["completed"]
        assert summary["evidence"]["top"] == dict(total=92, exact=exact, within_100ms=nearby)
        assert (summary["images"], summary["image_tokens"], summary["known_usd"]) == (images, tokens, cost)
        assert summary["savings_usd"] == pytest.approx(5.61870 - cost)
        assert summary["unique_instants"] <= summary["images"]
        assert all(event["images"] <= int(budget) for event in budgets[budget]["events"].values())
        assert budgets[budget]["events"]["richardson"]["evidence"]["judge"]["total"] == 0
    assert budgets["180"]["all_attempts"]["known_usd"] == 6.51424
    assert budgets["60"]["all_attempts"]["reviewer_usd"] == 2.63102
    assert budgets["120"]["completed"]["savings_usd"] < 0
    assert main(args) == 0
    table = capsys.readouterr().out
    assert "14.14%" in table and "-0.05%" in table and "richardson" in table
    assert not list(tmp_path.iterdir())


def test_rejected_judge_has_unknown_cost_and_tokens():
    call = _logged_call(json.dumps({"stage": "native_judge", "estimated_cost_usd": None, "http_status": 429}))
    assert call.input_tokens is None and call.output_tokens is None and call.estimated_cost_usd is None


def test_same_view_matching_is_one_to_one_and_includes_boundary():
    # View IDs encode angle, crop and output dimensions. Local frame IDs are irrelevant.
    cited = {Sample(0, 10, 1_000_000), Sample(0, 11, 1_050_000)}
    other_crop = Sample(1, 10, 1_000_000)
    assert retained(cited, {other_crop, Sample(0, 12, 1_150_001)})["within_100ms"] == 0
    assert retained(cited, {Sample(0, 11, 1_050_000)}) == dict(total=2, exact=1, within_100ms=1)
    assert retained(cited, {Sample(0, 9, 900_000), Sample(0, 12, 1_150_000)})["within_100ms"] == 2


@pytest.mark.parametrize("change", ["hash", "cap", "missing", "view", "citation"])
def test_inconsistent_frame_data_fails_closed(tmp_path, change):
    for name in ("architecture-c.json", "architecture-c-labels.json", "expected_metrics.json"):
        shutil.copyfile(PUBLIC / name, tmp_path / name)
    file = tmp_path / "frame-efficiency.json"
    data = json.loads((PUBLIC / file.name).read_text())
    case = data["milton"]
    if change == "hash":
        case["video_sha256"]["wide"] = "0" * 64
    elif change == "cap":
        case["captures"]["60"]["frames"] *= 2
    elif change == "missing":
        del data["richardson"]
    elif change == "view":
        case["captures"]["90"]["frames"][0][0] = -1
    else:
        case["all_citations"].append("f999")
    file.write_text(json.dumps(data))
    assert main(["frame-benchmark", "--offline", "--eval-dir", str(tmp_path)]) == 2
