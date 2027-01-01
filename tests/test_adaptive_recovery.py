import json

import httpx2
import pytest

from injury_analysis.models.native_sol import judge_reasons
from injury_analysis.models.region_table import ContactReview
from injury_analysis.video.frames import FrameManifest, FrameRecord
from test_sol_finder import _clear_review, _comparison, _guess, _injury, _install, _run


def test_auto_checks_specific_injury_even_when_top_location_looks_clear(tmp_path, synthetic_video, monkeypatch):
    review = _clear_review()
    review.update(ranking=[_guess(share=65), _guess("knee", share=15)], unresolved_share=20,
                  injuries=_comparison(preference="favored", ranking=[_injury("ACL tear", region="knee")]))
    knee = next(row for row in review["rows"] if (row["region"], row["side"]) == ("knee", "left"))
    knee.update(visibility="no", load_type="cannot_tell", loaded="cannot_tell", frame_ids=[])
    sent = _install(monkeypatch, table=[review])
    out = tmp_path / "auto"
    assert _run(synthetic_video, out) == 0 and len(sent) == 3
    decision = json.loads((out / "judge_decision.json").read_text())
    assert decision["requested"] and len(decision["reasons"]) == 2
    assert "disagree" in decision["reasons"][0] and "load evidence" in decision["reasons"][1]
    assert "ACL tear" not in json.dumps(sent[-1])


def test_tentative_or_unsupported_onset_triggers_auto():
    review = ContactReview.model_validate(_clear_review())
    assert not judge_reasons(review)
    review.injuries.preference = "tentative"
    assert judge_reasons(review) == ["Leading injury is tentative"]
    review.injuries.preference = "favored"
    review.injuries.ranking[0].possible_onset = "after"
    assert "onset phase" in judge_reasons(review)[0]
    review.injuries.ranking[0].possible_onset = "during"
    review.injuries.ranking[0].frame_ids = ["f001"]
    assert len(judge_reasons(review)) == 2


def test_phase_conflict_uses_timestamps_within_one_angle_only():
    review = ContactReview.model_validate(_clear_review())
    frames = [FrameRecord(frame_id=f"f00{i}", clip_id="a", time_s=t, pts_s=t, path=f"{i}.jpg",
                          width=16, height=16, source_frame_index=i, sampling="review")
              for i, t in [(1, 1.5), (2, .5)]]
    manifest = FrameManifest(broad_fps=0, focused_fps=0, frames=frames)
    assert "playback order" in judge_reasons(review, manifest)[0]
    manifest.frames[1].clip_id = "b"
    assert not judge_reasons(review, manifest)


@pytest.mark.parametrize("body,unknown", [
    (b'{"private":"secret-payload"', True),
    (b'[]', True),
    (b'{"usage":"secret-payload"}', True),
    (b'{"usage":{"input_tokens":42,"output_tokens":5},"model":"test","status":"completed","output":[{}]}', False),
    (b'{"usage":{"input_tokens":42,"output_tokens":5},"model":"test","status":"completed","output":[]}', False),
    (b'{"usage":{"input_tokens":42,"output_tokens":5},"status":"completed"}', False),
])
def test_broken_judge_envelopes_preserve_review_and_budget(
    body, unknown, tmp_path, synthetic_video, monkeypatch, capsys
):
    sent = _install(monkeypatch, verdict=[httpx2.Response(200, content=body, headers={"content-type": "application/json"})])
    out = tmp_path / "bad-response"
    assert _run(synthetic_video, out) == 2 and len(sent) == 3
    config = json.loads((out / "run_config.json").read_text())
    assert config["status"] == "partial" and config["final_source"] == "review"
    assert config["unknown_usage"] is unknown
    assert (out / ".judge-in-flight").exists() is unknown
    assert "Partial result" in (out / "report.md").read_text()
    assert "Judge failed" in (out / "details.md").read_text()
    assert "secret-payload" not in capsys.readouterr().err + json.dumps(config) + (out / "usage.jsonl").read_text()
    if unknown:
        assert _run(synthetic_video, out, "--resume-judge") == 2
        assert len(sent) == 3
    else:
        assert config["known_estimated_cost_usd"] > .48
