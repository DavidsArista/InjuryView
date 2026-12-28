import json

import httpx2
import pytest
from openai import OpenAI
from PIL import Image

from injury_analysis.cli import main
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.errors import InjuryAnalysisError, RunStopped
from injury_analysis.models.region_table import REGION_TABLE, ROWS, RegionReview, check_review
from injury_analysis.models.subscription import OBSERVE
from injury_analysis.stages.region_replay import (
    ARMS, Expectation, grade, replay_reads, run_region_test,
)
from injury_analysis.video.native import VideoLibrary
from injury_analysis.video.synthetic import write_synthetic_video

CROP = {"x": 20, "y": 10, "width": 200, "height": 160}


def _read(number, frames, start=0.0, end=1.0):
    return dict(type="video_read_call", execution="client", status="completed", call_id=f"r{number}",
                video_id="angle1", start_seconds=start, end_seconds=end, modalities=["frames"], frames=frames)


def _library(tmp_path, name="library", **changes):
    video = tmp_path / "clip-source.mp4"
    if not video.exists():
        write_synthetic_video(video, duration_s=2.0, fps="30", size="320x240")
    directory = tmp_path / name
    directory.mkdir()
    return VideoLibrary(RunConfig(video_path=video, output_dir=directory, max_frames=40,
                                  clips=[ClipSpec(video_path=video, label="rear")], **changes))


@pytest.fixture
def saved_run(tmp_path):
    """A finished run with one overview read and one crop delivered at half size."""
    library = _library(tmp_path, "saved")
    library.respond(_read(1, {"fps": 4.0, "size": {"width": 160, "height": 120}, "crop": None}))
    library.respond(_read(2, {"fps": 10.0, "size": {"width": 100, "height": 80}, "crop": CROP}, 1.0, 1.5))
    library.respond(_read(3, {"fps": 4.0, "crop": dict(CROP, x=300)}))  # Rejected. Not part of the evidence.
    (library.directory / "run_config.json").write_text(json.dumps(dict(max_duration_s=120.0, subjects=["Player 7"])))
    return library.directory


def _review(**changes):
    rows = [dict(region=r, side=s, visibility="yes", contact="none seen", loaded="no", alignment="usual",
                 afterward="not shown", equipment="none seen", frame_ids=["f001"]) for r, s in ROWS]
    for row in rows:
        if (row["region"], row["side"]) == ("ankle_foot", "left"):
            row.update(loaded="yes", contact="Another player lies across it.", frame_ids=["f006"])
    ranking = [dict(region="ankle_foot", side="left", share=55, support="Held under weight.", against="Brief.",
                    possible_tissue=None, frame_ids=["f006"])]
    return dict(dict(rows=rows, ranking=ranking, unresolved_share=45, rationale="The left foot stays down.",
                     limitations=[]), **changes)


def _evidence(claim, frames=("f006",)):
    return dict(findings=[dict(claim=claim, verdict="directly_supported", rationale="Seen in the crop.",
                               frame_ids=list(frames))], limitations=[])


def _run(source, output, **changes):
    options = dict(angles=[], arms=list(ARMS), repeats=1, effort="high", live=False, max_cost_usd=5.0,
                   expected=Expectation("ankle_foot", "left", (1.0, 1.5)))
    return run_region_test(source, output, **dict(options, **changes))


def _install(monkeypatch, answers, *, fail_at=None, status="completed"):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    sent = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/input_tokens"):
            return httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 20000})
        sent.append(body)
        if fail_at == len(sent):
            return httpx2.Response(500, json={"error": {"message": "offline failure"}})
        answer = answers[body["text"]["format"]["name"]]
        return httpx2.Response(200, json={
            "status": status, "usage": {"input_tokens": 20000, "output_tokens": 1000},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]})

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return OpenAI(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))

    monkeypatch.setattr("injury_analysis.stages.region_replay.OpenAI", client)
    return sent


ANSWERS = {"region_review": _review(), "native_evidence": _evidence("A defender lands on the left foot.")}


def test_crops_shrink_by_default_and_keep_source_size_when_asked(tmp_path):
    shrunk, full = _library(tmp_path, "a"), _library(tmp_path, "b", full_size_crops=True)
    small = {"fps": 4.0, "size": {"width": 100, "height": 80}, "crop": CROP}
    for library in (shrunk, full):
        library.respond(_read(1, small))
        library.respond(_read(2, {"fps": 2.0, "size": {"width": 160, "height": 120}, "crop": None}))
        library.respond(_read(3, {"fps": 2.0, "size": {"width": 400, "height": 320}, "crop": CROP}))

    def sizes(library):
        return [Image.open(library.directory / f.path).size for f in library.manifest.frames]

    assert sizes(shrunk) == [(100, 80)] * 4 + [(160, 120)] * 2 + [(400, 320)] * 2
    # Only the shrunk crop changes. Overviews and enlarged crops are left alone.
    assert sizes(full) == [(200, 160)] * 4 + [(160, 120)] * 2 + [(400, 320)] * 2
    assert [(f.width, f.height) for f in full.manifest.frames] == sizes(full)


def test_replay_uses_the_saved_source_frames(tmp_path, saved_run):
    before = json.loads((saved_run / "decision_manifest.json").read_text())["frames"]
    for name, full in (("one", False), ("two", True)):
        folder = tmp_path / name
        folder.mkdir()
        library = replay_reads(saved_run, ["rear"], folder, full=full)
        assert [f.source_frame_index for f in library.manifest.frames] == [f["source_frame_index"] for f in before]
        assert library.manifest.frames[-1].width == (200 if full else 100)


def test_replay_stops_if_the_video_or_angle_is_wrong(tmp_path, saved_run):
    folder = tmp_path / "x"
    folder.mkdir()
    with pytest.raises(RunStopped, match="Choose each --angle"):
        replay_reads(saved_run, ["front"], folder, full=False)
    write_synthetic_video(tmp_path / "clip-source.mp4", duration_s=2.1, fps="30", size="320x240")
    with pytest.raises(RunStopped, match="changed since"):
        replay_reads(saved_run, [], folder, full=False)


def test_requests_never_contain_the_expected_answer(tmp_path, saved_run):
    _run(saved_run, tmp_path / "with")
    _run(saved_run, tmp_path / "without", expected=None)
    for arm in ARMS:
        prompt = (tmp_path / "with" / arm / "prompt.txt").read_text()
        assert prompt == (tmp_path / "without" / arm / "prompt.txt").read_text()
        assert "clip-source" not in prompt and "1.0-1.5" not in prompt
    # Every region gets the same treatment, so the prompt can't point at one.
    listed = REGION_TABLE.split("region and side pairs:\n")[1].split(".\n")[0].split(", ")
    assert listed == [f"{region} {side}" for region, side in ROWS] and len(listed) == 16


def test_preparing_makes_no_client_and_needs_no_key(tmp_path, saved_run, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("injury_analysis.stages.region_replay.OpenAI", lambda **_: pytest.fail("client created"))
    text = _run(saved_run, tmp_path / "out")
    assert "No API calls were made" in text and "4 reviews left" in text
    with pytest.raises(RunStopped, match="requires OPENAI_API_KEY"):
        _run(saved_run, tmp_path / "out", live=True)


def test_live_versions_differ_only_in_crop_size_and_prompt(tmp_path, saved_run, monkeypatch):
    sent = _install(monkeypatch, ANSWERS)
    text = _run(saved_run, tmp_path / "out", live=True)
    assert [b["text"]["format"]["name"] for b in sent] == ["native_evidence"] * 2 + ["region_review"] * 2
    assert {b["model"] for b in sent} == {"gpt-6.3-astra"} and not any(b.get("tools") for b in sent)
    assert [b["instructions"] for b in sent] == [OBSERVE, OBSERVE, REGION_TABLE, REGION_TABLE]

    def parts(body, kind):
        return [p for p in body["input"][0]["content"] if p["type"] == kind]

    assert len({json.dumps(parts(b, "input_text")) for b in sent}) == 1
    pictures = [[p["image_url"] for p in parts(b, "input_image")] for b in sent]
    assert pictures[0] == pictures[2] and pictures[1] == pictures[3] and pictures[0] != pictures[1]
    assert text.count("1 of 1") == 4 and "left ankle_foot x1" in text


def test_finished_reviews_are_kept_and_never_paid_for_twice(tmp_path, saved_run, monkeypatch):
    sent = _install(monkeypatch, ANSWERS, fail_at=3)
    out = tmp_path / "out"
    with pytest.raises(RunStopped, match="Finished reviews are saved"):
        _run(saved_run, out, live=True)
    assert len(json.loads((out / "results.json").read_text())) == 2
    sent = _install(monkeypatch, ANSWERS)
    _run(saved_run, out, live=True)
    assert len(sent) == 2
    assert _run(saved_run, out).count("1 of 1") == 4 and len(sent) == 2
    with pytest.raises(RunStopped, match="different test"):
        _run(saved_run, out, effort="medium")


def test_spend_limit_stops_before_the_next_review(tmp_path, saved_run, monkeypatch):
    sent = _install(monkeypatch, ANSWERS)
    # Each review logs $0.24. The worst case is held back first, so the second one never starts.
    with pytest.raises(RunStopped, match="to stay under"):
        _run(saved_run, tmp_path / "out", live=True, max_cost_usd=1.0)
    assert len(sent) == 1


def test_overrun_on_final_replay_is_recorded_and_stops(tmp_path, saved_run, monkeypatch):
    from injury_analysis.stages import region_replay

    sent = _install(monkeypatch, ANSWERS)
    price = region_replay._cost
    monkeypatch.setattr(region_replay, "_cost", lambda model, i, o: 6.0 if o == 1000 else price(model, i, o))
    out = tmp_path / "out"
    with pytest.raises(RunStopped, match="exceeded"):
        _run(saved_run, out, live=True, arms=["full-table"])
    assert len(sent) == 1
    assert json.loads((out / "full-table/run-01/usage.json").read_text())["estimated_cost_usd"] == 6


def test_a_cut_off_answer_counts_as_a_miss(tmp_path, saved_run, monkeypatch):
    _install(monkeypatch, ANSWERS, status="incomplete")
    text = _run(saved_run, tmp_path / "out", live=True, arms=["full-table"])
    assert "| full-table | 1 | 0 | 0 of 1 |" in text


def test_grading(tmp_path, saved_run):
    folder = tmp_path / "g"
    folder.mkdir()
    shown = replay_reads(saved_run, [], folder, full=False).manifest
    expected = Expectation("ankle_foot", "left", (1.0, 1.5))
    good = grade(json.dumps(_review()), shown, table=True, expected=expected)
    assert good["status"] == "completed" and good["reported"] and good["top_region"] == "left ankle_foot (55%)"
    # The right row with a frame outside the window doesn't count.
    early = _review()
    next(r for r in early["rows"] if r["loaded"] == "yes")["frame_ids"] = ["f001"]
    assert not grade(json.dumps(early), shown, table=True, expected=expected)["reported"]
    assert grade("{}", shown, table=True, expected=expected)["status"] == "invalid"
    for claim, hit in (("A defender lands on the left foot.", True),
                       ("No defender lands on the left foot.", False),
                       ("The left foot was never pinned.", False),
                       ("The left foot is not trapped.", False),
                       ("The left foot isn't trapped. The other foot is pinned.", False),
                       ("The right foot is free but the left foot is pinned.", True), ("A defender lands on the right foot.", False),
                       ("The left foot is flat.", False), ("The left knee is under a defender.", False)):
        assert grade(json.dumps(_evidence(claim)), shown, table=False, expected=expected)["reported"] is hit, claim


def test_table_problems_are_errors_and_wording_is_only_a_warning(tmp_path, saved_run):
    folder = tmp_path / "t"
    folder.mkdir()
    shown = replay_reads(saved_run, [], folder, full=False).manifest

    def check(**changes):
        return check_review(RegionReview.model_validate(_review(**changes)), shown)

    assert check() == ([], [])
    rows = _review()["rows"]
    assert "Missing rows: ankle_foot right." in check(rows=rows[:-1])[0]
    assert any("Repeated" in e for e in check(rows=[*rows, rows[0]])[0])
    assert any("unknown frame" in e for e in check(rows=[dict(rows[0], frame_ids=["f999"]), *rows[1:]])[0])
    assert any("needs at least one frame" in e for e in check(rows=[dict(rows[0], frame_ids=[]), *rows[1:]])[0])
    hidden = dict(rows[0], visibility="no", loaded="cannot_tell", frame_ids=[])
    assert check(rows=[hidden, *rows[1:]])[0] == []
    assert any("add up to 100" in e for e in check(unresolved_share=10)[0])
    errors, warnings = check(rationale="This looks like a strain.")
    assert errors == [] and warnings


@pytest.mark.parametrize("text", ["ankle_foot", "center:knee", "left:foot", "left:trunk"])
def test_bad_expectations_are_refused(text):
    with pytest.raises(InjuryAnalysisError):
        Expectation.parse(text, None)


def test_command_line(tmp_path, saved_run, capsys):
    out = tmp_path / "out"
    base = ["region-test", "--from-run", str(saved_run), "--output", str(out)]
    assert main([*base, "--arm", "full-table", "--repeats", "3", "--expect", "left:ankle_foot",
                 "--expect-window", "1.0-1.5"]) == 0
    assert "3 reviews left" in capsys.readouterr().out
    assert json.loads((out / "test_config.json").read_text())["scoring_only"]["region"] == "ankle_foot"
    assert main([*base, "--expect-window", "1.0-1.5"]) == 2


def test_invalid_table_is_never_counted_as_a_hit(tmp_path, saved_run, monkeypatch):
    shown = replay_reads(saved_run, [], tmp_path, full=False).manifest
    bad = _review(unresolved_share=10)
    row = grade(json.dumps(bad), shown, table=True, expected=Expectation("ankle_foot", "left"))
    assert row["status"] == "invalid" and row["reported"] is False and row["top_region"] is None
    _install(monkeypatch, {**ANSWERS, "region_review": bad})
    text = _run(saved_run, tmp_path / "out", live=True, arms=["full-table"])
    assert "| full-table | 1 | 0 | 0 of 1 |" in text
