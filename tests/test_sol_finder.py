import hashlib
import json
from types import SimpleNamespace

import httpx2
import pytest
from openai import OpenAI

from injury_analysis.cli import main
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.models import native_sol as sol
from injury_analysis.models.pro import _cost
from injury_analysis.models.region_table import CONTACT_TABLE, ROWS, ContactReview, check_review
from injury_analysis.video.native import VideoLibrary
from injury_analysis.video.synthetic import write_synthetic_video

BODY, FOCUS = dict(left=20, top=10, right=80, bottom=95), dict(left=30, top=55, right=70, bottom=95)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("sol") / "clip-source.mp4"
    write_synthetic_video(path, duration_s=3.0, fps="30", size="640x480")
    return path


def _moment(start="f003", end="f006", kind="contact", **changes):
    return dict(dict(kind=kind, hypothesis_ids=[1], start_frame_id=start, end_frame_id=end, body=BODY,
                     peak_frame_id=start if kind == "contact" else None,
                     focus=FOCUS if kind == "contact" else None, seen="Another player arrives."),
                **changes)


def _guess(region="ankle_foot", side="left", share=60, **changes):
    return dict(dict(region=region, side=side, share=share, support="Held under weight.", against="Brief.",
                     frame_ids=["f002"]), **changes)


def _mechanism(**changes):
    return dict(dict(before=dict(visibility="visible", observation="The stride shortens.", frame_ids=["f001"]),
                     during=dict(visibility="partial", observation="The foot turns.", frame_ids=["f002"]),
                     after=dict(visibility="not_shown", observation="The view cuts away.", frame_ids=[]),
                     observed_movement="He is tackled from the side.", interpretation="Possible twist.",
                     rationale="Shoe stays down as the body turns.", frame_ids=["f002"]), **changes)


def _injury(name="Lateral ankle sprain", region="ankle_foot", **changes):
    return dict(dict(region=region, side="left", injury_type=name, support="The ankle turns inward.",
                     possible_onset="during", reaction_evidence="Later movement is missing.",
                     against="The shoe is obscured.", frame_ids=["f002"]), **changes)


def _comparison(**changes):
    return dict(dict(ranking=[_injury()], preference="tentative",
                     rationale="The turn suggests this, but its direction is unclear."), **changes)


def _table(**changes):
    rows = [dict(region=r, side=s, visibility="yes", contact="none seen", loaded="no", load_type="free", alignment="usual",
                 afterward="not shown", equipment="none seen", frame_ids=["f001"]) for r, s in ROWS]
    return dict(dict(rows=rows, ranking=[_guess()], unresolved_share=40, rationale="FIRST-REVIEW-REASON",
                     mechanism=_mechanism(), injuries=_comparison(), limitations=["One angle."]), **changes)


def _verdict(**changes):
    return dict(dict(table_corrections=[dict(region="knee", side="left", correction="It bends under load.", frame_ids=["f002"])],
                     mechanism=_mechanism(), injuries=_comparison(), ranking=[_guess()], unresolved_share=40,
                     rationale="The foot stays down.", most_useful_missing_view="A closer front view."), **changes)


def _capture_plan(*moments):
    return dict(hypotheses=[dict(possibility="Preliminary hypothesis.", missing_evidence="Missing detail.")],
                moments=list(moments))


def _install(monkeypatch, *, plan=None, table=None, verdict=None):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    answers = {"find_moments": plan or [_capture_plan(_moment())], "region_review": table or [_table()],
               "native_judge": verdict or [_verdict()]}
    sent = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/input_tokens"):
            return httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 20000})
        sent.append(body)
        name = body["text"]["format"]["name"]
        turn = sum(b["text"]["format"]["name"] == name for b in sent) - 1
        answer = answers[name][min(turn, len(answers[name]) - 1)]
        if isinstance(answer, httpx2.Response):
            return answer
        if isinstance(answer, int):
            return httpx2.Response(answer, json={"error": {"message": "Test rejection"}},
                                   headers={"retry-after": "2"})
        if isinstance(answer, Exception):
            raise answer
        return httpx2.Response(200, json={
            "status": "completed", "model": body["model"], "usage": {"input_tokens": 20000, "output_tokens": 1000},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]})

    monkeypatch.setattr("injury_analysis.models.native.OpenAI", lambda **kwargs: OpenAI(
        **kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler))))
    return sent


def _run(video, output, *extra):
    return main(["native-video", "--sol-finder", "--video", str(video), "--subject", "Player 7", "--output", str(output), *extra])


def _content(body, kind):
    return [p for p in body["input"][0]["content"] if p["type"] == kind]


def test_three_calls_use_the_chosen_models_and_efforts(tmp_path, video, monkeypatch, capsys):
    sent = _install(monkeypatch)
    out = tmp_path / "run"
    assert _run(video, out) == 0
    assert [(b["model"], b["reasoning"]["effort"]) for b in sent] == [
        ("gpt-6.3-astra", "medium"), ("gpt-6.3-astra", "high"), ("gpt-6.3-astra", "medium")]
    assert [b["max_output_tokens"] for b in sent] == [4000, 16000, 16000]
    assert not any(b.get("tools") for b in sent)
    assert sent[1]["instructions"] == CONTACT_TABLE
    rows = [json.loads(line) for line in (out / "usage.jsonl").read_text().splitlines()]
    assert [r["estimated_cost_usd"] for r in rows] == pytest.approx([0.24, 0.24, 0.24])
    config = json.loads((out / "run_config.json").read_text())
    assert config["architecture"] == "adaptive_finder" and config["status"] == "completed"
    for body, row in zip(sent, rows, strict=True):
        recorded = config["runtime"]["stages"][row["stage"]]
        assert recorded["max_output_tokens"] == row["max_output_tokens"] == body["max_output_tokens"]
        assert recorded["model"] == row["response_model"] == body["model"]
        assert recorded["system_prompt_sha256"] == row["system_prompt_sha256"] == hashlib.sha256(
            body["instructions"].encode()
        ).hexdigest()
    assert (config["finder_model"], config["effort"], config["judge_effort"]) == ("gpt-6.3-astra", "high", "medium")
    text = capsys.readouterr().out
    assert "#1 injury guess" in text and "Lateral ankle sprain (left ankle or foot)" in text
    assert "The first review agrees on location" in text and "tentative" in text
    details = (out / "details.md").read_text()
    assert details.count("\n| left ") == 7 and "It bends under load" in details and "not calibrated" in text
    assert _run(video, tmp_path / "other", "--effort", "medium", "--judge-effort", "high") == 0
    assert [b["reasoning"]["effort"] for b in sent[3:]] == ["medium", "medium", "high"]


def test_judge_sees_the_same_frames_and_table_but_not_the_first_ranking(tmp_path, video, monkeypatch):
    sent = _install(monkeypatch)
    assert _run(video, tmp_path / "run") == 0
    preview, review, judge = sent
    assert _content(review, "input_image") == _content(judge, "input_image") != _content(preview, "input_image")
    prompt = _content(judge, "input_text")[-1]["text"]
    assert '"rows"' in prompt and "One angle." not in prompt
    assert "FIRST-REVIEW-REASON" not in prompt and '"ranking"' not in prompt and '"share"' not in prompt
    assert "Possible twist" not in prompt and "Lateral ankle sprain" not in prompt
    assert "The stride shortens." not in prompt and "Later movement is missing." not in prompt
    assert "last ordinary movement" in preview["instructions"]
    for body in (review, judge):
        assert sol.CONTACT_ASSESSMENT in body["instructions"]
        assert "possible_tissue" not in json.dumps(body["text"])
        assert "ONE best guess" in body["instructions"]
        schema = body["text"]["format"]["schema"]["$defs"]
        assert {"before", "during", "after"} <= set(schema["Mechanism"]["required"])
        assert {"possible_onset", "reaction_evidence"} <= set(schema["InjuryHypothesis"]["required"])
    for hidden in ("Another player arrives", "Preliminary hypothesis.", "Missing detail."):
        assert not any(hidden in json.dumps(b) for b in (review, judge))
    assert not any("clip-source" in json.dumps(b["input"][0]["content"][-1]) for b in sent)


def test_disagreement_is_shown(tmp_path, video, monkeypatch, capsys):
    _install(monkeypatch, verdict=[_verdict(ranking=[_guess("knee", share=70)], unresolved_share=30,
                                           injuries=_comparison(ranking=[_injury("MCL sprain", "knee")]))])
    assert _run(video, tmp_path / "run") == 0
    text = capsys.readouterr().out
    assert "MCL sprain (left knee)" in text
    assert "two reviews disagree" in text and "put left ankle or foot (60%) first" in text
    assert json.loads((tmp_path / "run" / "region_report.json").read_text())["same_first_choice"] is False


def test_same_region_different_best_guesses(tmp_path, video, monkeypatch):
    judge = _verdict(injuries=_comparison(ranking=[_injury("Ankle contusion"), _injury()],
                                          rationale="Direct contact is clearer than the twist."))
    sent = _install(monkeypatch, verdict=[judge])
    out = tmp_path / "two-guesses"
    assert _run(video, out, "--judge-policy", "always") == 0 and len(sent) == 3
    summary = (out / "report.md").read_text()
    assert summary.startswith("# #1 injury guess · Ankle contusion (left ankle or foot) · tentative")
    assert "agrees on location" in summary and "Lateral ankle sprain" in summary
    assert "Direct contact is clearer" in summary and "Possible twist." in summary
    details = (out / "details.md").read_text()
    assert "| Reviewer | left ankle or foot (60%) | Possible twist. | Lateral ankle sprain" in details
    assert "| Judge | left ankle or foot (60%) | Possible twist. | Ankle contusion" in details
    assert "2. **Lateral ankle sprain" in details and "The shoe is obscured." in details
    assert "The ankle turns inward." in details and "(frames/f002.jpg)" in details


def test_timing_and_reaction_are_independent_for_each_assessment(tmp_path, video, monkeypatch):
    after = dict(visibility="visible", observation="He takes two steps.", frame_ids=["f003"])
    guess = _injury(possible_onset="before", reaction_evidence="Normal steps weaken this guess.",
                    frame_ids=["f001", "f003"])
    judge = _verdict(mechanism=_mechanism(after=after), injuries=_comparison(ranking=[guess]))
    sent = _install(monkeypatch, verdict=[judge])
    out = tmp_path / "phases"
    assert _run(video, out, "--judge-policy", "always") == 0 and len(sent) == 3
    summary = (out / "report.md").read_text()
    assert "Before the main event" in summary and "Normal steps weaken this guess." in summary
    details = (out / "details.md").read_text()
    assert "| Before | visible | The stride shortens." in details
    assert "| During | partial | The foot turns." in details
    assert "| After | not shown | The view cuts away. | none |" in details
    assert "| After | visible | He takes two steps." in details and "(frames/f003.jpg)" in details
    assert "During the main event" in details and "Later movement is missing." in details
    report = json.loads((out / "region_report.json").read_text())
    assert report["first_review"]["mechanism"]["after"]["visibility"] == "not_shown"
    assert report["verdict"]["mechanism"]["after"] == after


@pytest.mark.parametrize("stage", ["region_review", "native_judge"])
def test_phase_citations_checked_in_both_answers(tmp_path, video, monkeypatch, stage):
    bad = _mechanism()
    bad["before"]["frame_ids"] = ["unknown"]
    bad["during"]["frame_ids"] = []
    bad["after"]["frame_ids"] = ["f002"]
    if stage == "region_review":
        sent = _install(monkeypatch, table=[_table(mechanism=bad), _table()])
    else:
        sent = _install(monkeypatch, verdict=[_verdict(mechanism=bad), _verdict()])
    assert _run(video, tmp_path / "fixed") == 0
    correction, = [b for b in sent if len(b["input"]) > 1]
    assert correction["text"]["format"]["name"] == stage
    message = correction["input"][-1]["content"]
    for phase in ("before", "during", "after"):
        assert f"Mechanism {phase}" in message


@pytest.mark.parametrize("stage", ["region_review", "native_judge"])
def test_no_silent_omission_of_best_guess(tmp_path, video, monkeypatch, stage):
    empty = _comparison(ranking=[], preference="no_location")
    if stage == "region_review":
        sent = _install(monkeypatch, table=[_table(injuries=empty), _table()])
    else:
        sent = _install(monkeypatch, verdict=[_verdict(injuries=empty), _verdict()])
    assert _run(video, tmp_path / "fixed") == 0
    corrections = [b for b in sent if len(b["input"]) > 1]
    assert len(corrections) == 1 and "#1 specific injury" in corrections[0]["input"][-1]["content"]


def test_injuries_and_mechanism_must_match_supplied_evidence(libraries):
    previews, _ = libraries
    for bad in (
        _table(mechanism=_mechanism(frame_ids=["unknown"])),
        _table(injuries=_comparison(ranking=[_injury(frame_ids=["unknown"])])),
        _table(injuries=_comparison(ranking=[_injury(side="right")])),
        _table(injuries=_comparison(ranking=[_injury("Possible left ankle injury")])),
        _table(injuries=_comparison(ranking=[_injury("Cannot tell")])),
        _table(injuries=_comparison(ranking=[_injury(), _injury()])),
        _table(injuries=_comparison(preference="no_location")),
        _table(ranking=[], unresolved_share=100),
    ):
        assert check_review(ContactReview.model_validate(bad), previews.manifest)[0]
    # Even unresolved movement permits a tentative first choice.
    answer = _table(mechanism=_mechanism(interpretation=None))
    assert not check_review(ContactReview.model_validate(answer), previews.manifest)[0]


def test_no_location_is_the_only_exception_to_best_guess(tmp_path, video, monkeypatch):
    unknown = dict(ranking=[], unresolved_share=100,
                   injuries=_comparison(ranking=[], preference="no_location", rationale="No player visible."))
    sent = _install(monkeypatch, table=[_table(**unknown)], verdict=[_verdict(**unknown)])
    out = tmp_path / "unknown"
    assert _run(video, out) == 0 and len(sent) == 3
    assert "No player visible." in (out / "report.md").read_text()
    assert "Neither review ranked a location." in (out / "report.md").read_text()


def test_one_correction_then_stop(tmp_path, video, monkeypatch):
    bad = _table(unresolved_share=5)
    sent = _install(monkeypatch, table=[bad, _table()])
    assert _run(video, tmp_path / "fixed") == 0 and len(sent) == 4
    assert "add up to 100" in sent[2]["input"][-1]["content"]
    sent = _install(monkeypatch, table=[bad])
    assert _run(video, tmp_path / "stopped") == 2 and len(sent) == 3
    assert len(list((tmp_path / "stopped" / "responses").iterdir())) == 3
    assert json.loads((tmp_path / "stopped" / "run_config.json").read_text())["status"] == "stopped"


def test_medical_wording_warns_without_another_paid_call(tmp_path, video, monkeypatch):
    sent = _install(monkeypatch, verdict=[_verdict(rationale="This looks like a strain.")])
    assert _run(video, tmp_path / "run") == 0 and len(sent) == 3
    assert "Wording to check" in (tmp_path / "run" / "details.md").read_text()


def test_budget_holds_back_the_later_calls(tmp_path, video, monkeypatch):
    sent = _install(monkeypatch)
    assert _run(video, tmp_path / "none", "--judge-policy", "always", "--max-cost-usd", "1") == 2 and sent == []
    # Enough to find the moments, not enough to finish.
    assert _run(video, tmp_path / "some", "--judge-policy", "always", "--max-cost-usd", "1.65") == 2 and len(sent) == 1


@pytest.fixture
def libraries(tmp_path, video):
    def make(name, limit, clips=("one",)):
        folder = tmp_path / name
        folder.mkdir()
        return VideoLibrary(RunConfig(video_path=video, output_dir=folder, max_frames=limit,
                                      clips=[ClipSpec(video_path=video, label=c) for c in clips]))

    previews = make("previews", 240, ("one", "two"))
    sol._take(previews, sol._overview(previews, sol.PREVIEW_FPS, 240, "preview"))
    return previews, make


def _plan(*moments):
    return sol.MomentPlan.model_validate(_capture_plan(*moments))


def test_competing_hypotheses_get_separate_bursts(tmp_path, video, monkeypatch):
    plan = _capture_plan(_moment(kind="lead_up", peak_frame_id="f003", focus=FOCUS),
                         _moment("f007", "f010", peak_frame_id="f008", hypothesis_ids=[2]),
                         _moment("f010", "f012", "reaction", peak_frame_id="f011", hypothesis_ids=[1, 2]))
    plan["hypotheses"].append(dict(possibility="Second explanation.", missing_evidence="Check landing."))
    sent = _install(monkeypatch, plan=[plan])
    output = tmp_path / "adaptive"
    assert main(["native-video", "--adaptive-finder", "--judge-policy", "always", "--max-cost-usd", "2",
                 "--video", str(video), "--subject", "Player 7", "--output", str(output)]) == 0
    assert len(sent) == 3
    assert json.loads((output / "capture_plan.json").read_text()) == plan
    moments = json.loads((output / "moments.json").read_text())
    assert [m["hypothesis_ids"] for m in moments] == [[1], [2], [1, 2]]
    assert len({tuple(m["windows"]["focus"]) for m in moments}) == 3
    assert "Second explanation." in (output / "details.md").read_text()
    assert all("Second explanation." not in json.dumps(b) for b in sent[1:])


def test_plan_rejects_unlinked_and_unknown_hypotheses(libraries):
    previews, _ = libraries
    plan = _plan(_moment(hypothesis_ids=[2]), _moment("f015", "f018", hypothesis_ids=[2]))
    errors = sol.check_plan(plan, previews)
    assert any("hypothesis IDs" in e for e in errors)
    assert any("Request evidence" in e for e in errors)


def test_every_angle_needs_valid_moments(libraries):
    previews, _ = libraries
    good = [_moment(), _moment("f015", "f018")]
    assert sol.check_plan(_plan(*good), previews) == []
    for moments, message in (
        ([good[0]], "the two angle"), ([good[0]] * 4 + [good[1]], "the one angle"),
        ([_moment("f006", "f003"), good[1]], "later or equal end"), ([_moment("f003", "f015"), good[1]], "from one angle"),
        ([_moment("f003", "f999"), good[1]], "later or equal end"),
        ([_moment(focus=dict(FOCUS, right=101)), good[1]], "invalid focus box"),
        ([_moment(body=dict(BODY, left=80)), good[1]], "invalid body box"),
    ):
        assert any(message in e for e in sol.check_plan(_plan(*moments), previews)), message


def test_capture_keeps_an_overview_and_small_focus_at_source_size(libraries):
    previews, make = libraries
    library = make("evidence", 180, ("one", "two"))
    reads, moments = sol.plan_reads(_plan(_moment(), _moment("f015", "f018", "exit")), previews, library)
    sol._take(library, reads)
    frames = library.manifest.frames
    assert {f.clip_id for f in frames if f.frame_id not in library.crops} == {"one", "two"}
    # 640x480 source. Boxes grow by 4 points on each side and the focus crop is not resized.
    focus = moments[0]["crops"]["focus"]
    assert focus == dict(x=166, y=244, width=307, height=231)
    assert sum((f.width, f.height) == (307, 231) for f in frames) >= 20
    assert moments[0]["start_s"] < 0.5 < moments[0]["end_s"]


def test_tight_limits_thin_contact_focus_last(libraries):
    previews, make = libraries
    library = make("evidence", 70, ("one", "two"))
    plan = _plan(_moment(), _moment("f007", "f012", "reaction"), _moment("f013", "f024", "exit"))
    reads, _ = sol.plan_reads(plan, previews, library)
    sol._take(library, reads)
    assert len(library.manifest.frames) <= 70
    counts = {r["name"]: sol._count(r) for r in reads}
    assert counts["contact-1-focus"] > 20
    assert all(n >= 3 for name, n in counts.items() if not name.startswith("overview"))


def test_sol_prices():
    assert _cost("gpt-6.2-sol", 100_000, 10_000) == pytest.approx(0.35)
    assert _cost("gpt-6.2-sol", 300_000, 10_000) == pytest.approx(1.65)


def test_mock_needs_no_key_and_architectures_do_not_mix(tmp_path, video, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("injury_analysis.models.native.OpenAI", lambda **_: pytest.fail("client created"))
    assert _run(video, tmp_path / "mock", "--mock") == 0
    text = capsys.readouterr().out
    assert "Offline fixture" in text and "No supported injury area" in text
    with pytest.raises(SystemExit):
        _run(video, tmp_path / "mixed", "--a-plus", "--mock")


def _clear_review():
    review = _table()
    review["injuries"]["preference"] = "favored"
    lead = next(r for r in review["rows"] if (r["region"], r["side"]) == ("ankle_foot", "left"))
    lead.update(load_type="entrapment", loaded="yes", contact="Shoe held down.", frame_ids=["f002"])
    return review


@pytest.mark.parametrize(("policy", "uncertain", "judged"), [
    ("auto", False, False), ("auto", True, True), ("always", False, True), ("never", True, False),
])
def test_judge_routing_and_reports(tmp_path, video, monkeypatch, policy, uncertain, judged):
    sent = _install(monkeypatch, table=[_table() if uncertain else _clear_review()])
    out = tmp_path / "run"
    args = [] if policy == "auto" else ["--judge-policy", policy]
    assert _run(video, out, *args) == 0
    assert len(sent) == 2 + int(judged)
    report = json.loads((out / "region_report.json").read_text())
    decision = json.loads((out / "judge_decision.json").read_text())
    settings = json.loads((out / "run_config.json").read_text())
    assert report["judge_policy"] == decision["policy"] == settings["judge_policy"] == policy
    assert decision["requested"] is judged and bool(decision["reasons"]) == uncertain
    assert report["final_source"] == settings["final_source"] == ("judge" if judged else "review")
    assert (report["verdict"] is not None) == judged
    assert report["same_first_choice"] is (True if judged else None)
    assert settings["known_estimated_cost_usd"] == pytest.approx(0.72 if judged else 0.48)
    assert (out / "native_judge_prompt.txt").exists() == judged
    if not judged:
        summary = (out / "report.md").read_text()
        assert "No judge ran" in summary and "agrees" not in summary and "60%" in summary
        details = (out / "details.md").read_text()
        assert "Final ranking (first review)" in details and "Judge's corrections" not in details


def test_auto_judge_thresholds():
    a = ContactReview.model_validate(_clear_review())
    assert not sol.judge_reasons(a)
    a.ranking[0].share, a.unresolved_share = 50, 50
    assert sol.judge_reasons(a) == ["At least 50% unresolved"]
    a.ranking[0].share, a.unresolved_share = 32, 41
    a.ranking.append(sol.LocationGuess.model_validate(_guess("knee", share=27)))
    assert sol.judge_reasons(a) == ["Top two regions within five points"]
    a.ranking[1].share, a.unresolved_share = 26, 42
    assert not sol.judge_reasons(a)
    a.ranking[0].frame_ids = ["f003"]
    assert sol.judge_reasons(a)
    assert sol.judge_reasons(ContactReview.model_validate(_table(ranking=[], unresolved_share=100)))


def test_automatic_budget_charges_only_required_stages(tmp_path, video, monkeypatch):
    sent = _install(monkeypatch, table=[_clear_review()])
    assert _run(video, tmp_path / "clear", "--max-cost-usd", "1.15") == 0
    assert len(sent) == 2
    sent = _install(monkeypatch)
    assert _run(video, tmp_path / "uncertain", "--max-cost-usd", "1.15") == 2
    assert len(sent) == 2
    assert json.loads((tmp_path / "uncertain" / "judge_decision.json").read_text())["requested"]
    assert "Partial result" in (tmp_path / "uncertain" / "report.md").read_text()
    assert "Judge failed" in (tmp_path / "uncertain" / "details.md").read_text()
    assert _run(video, tmp_path / "uncertain", "--max-cost-usd", "1.15", "--resume-judge") == 2
    assert len(sent) == 2  # the prior $0.48 is still counted


def test_load_classification_and_hidden_rows(libraries):
    previews, _ = libraries
    review = ContactReview.model_validate(_clear_review())
    row = review.rows[0]
    for kind, flag in [("normal_support", "no"), ("external_contact", "cannot_tell"),
                       ("compression", "yes"), ("forced_movement", "yes"), ("entrapment", "yes"),
                       ("free", "no"), ("cannot_tell", "cannot_tell")]:
        row.load_type, row.loaded = kind, flag
        assert not check_review(review, previews.manifest)[0]
    row.load_type, row.loaded = "normal_support", "yes"
    assert any("normal_support" in e for e in check_review(review, previews.manifest)[0])
    row.visibility = "no"
    assert any("hidden" in e for e in check_review(review, previews.manifest)[0])


def test_focus_requires_peak_in_same_window_and_angle(libraries):
    previews, _ = libraries
    for peak in ["f001", "f015", "f999", None]:
        plan = _plan(_moment(peak_frame_id=peak), _moment("f015", "f018"))
        assert any("peak frame" in e for e in sol.check_plan(plan, previews))
    plan = _plan(_moment(kind="exit", focus=FOCUS), _moment("f015", "f018"))
    assert any("without a peak" in e for e in sol.check_plan(plan, previews))


def test_unlocalized_contact_uses_whole_player_once(libraries):
    previews, make = libraries
    plan = _plan(_moment("f001", "f012", peak_frame_id="f006", focus=None))
    reads, moments = sol.plan_reads(plan, previews, make("fallback", 180))
    before, burst, after = sorted([r for r in reads if r["crop"]], key=lambda r: r["start"])
    assert before["crop"] == burst["crop"] == after["crop"]
    assert before["end"] <= burst["start"] < burst["end"] <= after["start"]
    assert burst["end"] - burst["start"] <= 1.0
    assert moments[0]["frames_per_second"] == {"focus": 30, "before": 10, "after": 6}


def test_adaptive_upper_body_and_resolution(tmp_path):
    path = tmp_path / "wide.mp4"
    write_synthetic_video(path, duration_s=2.0, fps="30", size="1600x900")

    def library(name, full=False):
        directory = tmp_path / name
        directory.mkdir()
        return VideoLibrary(RunConfig(video_path=path, output_dir=directory, max_frames=180,
                                      clips=[ClipSpec(video_path=path, label="wide")], full_size_crops=full))

    previews = library("previews")
    sol._take(previews, sol._overview(previews, 4, 240, "preview"))
    plan = _plan(_moment("f001", "f008", peak_frame_id="f005", focus=dict(left=20, top=5, right=80, bottom=35)))
    for full in (False, True):
        evidence = library(f"test-{full}", full)
        reads, moments = sol.plan_reads(plan, previews, evidence)
        focus = next(r for r in reads if r["name"].endswith("-focus"))
        assert focus["crop"]["y"] + focus["crop"]["height"] < 450
        assert focus["fps"] == 30 and sol._count(focus) == 30
        assert moments[0]["windows"]["focus"] == [0.5, 1.5]
        sol._take(evidence, reads)
        widths = [f.width for f in evidence.manifest.frames if f.frame_id in evidence.crops]
        assert max(widths) == (1088 if full else 640)
        assert moments[0]["output_sizes"]["focus"]["width"] == max(widths)


@pytest.fixture
def retry_waits(monkeypatch):
    # Replace only this module's clock so unrelated library sleeps keep working.
    waits = []
    monkeypatch.setattr(sol, "time", SimpleNamespace(monotonic=sol.time.monotonic, sleep=waits.append))
    return waits


def test_rate_limit_preserves_review_and_judge_only_resume(tmp_path, video, monkeypatch, retry_waits):
    sent = _install(monkeypatch, verdict=[429, 429, _verdict()])
    out = tmp_path / "partial"
    assert _run(video, out) == 2
    assert retry_waits == [2] and sent[2] == sent[3]
    config = json.loads((out / "run_config.json").read_text())
    assert config["status"] == "partial" and config["final_source"] == "review"
    assert config["known_input_tokens"] == 40000 and config["known_output_tokens"] == 2000
    assert config["known_estimated_cost_usd"] == pytest.approx(.48)
    assert "git_commit" in config and config["video_sha256"]["clip"]
    assert "HTTP 429" in (out / "report.md").read_text()
    assert "First review only" in (out / "details.md").read_text()
    first = (out / "first_review.json").read_bytes()
    saved = json.loads((out / "region_report.json").read_text())
    assert saved["verdict"] is None and saved["first_review"] == json.loads(first)
    assert _run(video, out, "--resume-judge", "--max-cost-usd", "6") == 2
    assert _run(video, out, "--resume-judge", "--judge-effort", "high") == 2
    assert _run(video, out, "--resume-judge", "--subject", "Player 9") == 2
    with monkeypatch.context() as context:
        context.setattr(sol, "OUTPUT_LIMIT", 11_000)
        assert _run(video, out, "--resume-judge") == 2
    frame = out / "frames/f001.jpg"
    original = frame.read_bytes()
    frame.unlink()
    assert _run(video, out, "--resume-judge") == 2
    frame.write_bytes(original)
    for name in ("frames/f001.jpg", "first_review.json", "usage.jsonl"):
        path = out / name
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        assert _run(video, out, "--resume-judge") == 2
        path.write_bytes(old)
    assert len(sent) == 4
    monkeypatch.setattr(sol, "_take", lambda *a: pytest.fail("captured footage again"))
    assert _run(video, out, "--resume-judge") == 0
    assert _run(video, out, "--resume-judge") == 2
    assert len(sent) == 5 and sent[4] == sent[2]
    assert first == (out / "first_review.json").read_bytes()
    config = json.loads((out / "run_config.json").read_text())
    assert config["status"] == "completed" and config["final_source"] == "judge"
    assert config["known_estimated_cost_usd"] == pytest.approx(.72)
    assert len((out / "usage.jsonl").read_text().splitlines()) == 5
    assert "Partial result" not in (out / "report.md").read_text()


def test_transient_429_and_unknown_cost(tmp_path, video, monkeypatch, retry_waits):
    sent = _install(monkeypatch, verdict=[429, _verdict()])
    assert _run(video, tmp_path / "retry") == 0
    assert retry_waits == [2] and len(sent) == 4 and sent[2] == sent[3]
    sent = _install(monkeypatch, verdict=[httpx2.ReadTimeout("test timeout")])
    out = tmp_path / "timeout"
    assert _run(video, out) == 2
    config = json.loads((out / "run_config.json").read_text())
    assert config["status"] == "partial" and config["unknown_usage"]
    assert _run(video, out, "--resume-judge") == 2
    assert _run(video, out, "--resume-judge", "--raise-total-usd", "7") == 2
    assert retry_waits == [2] and len(sent) == 3


@pytest.mark.parametrize("flag,text", [
    ("--subject", "Aaron Rodgers, Jets"), ("--subject", "QB with a left ankle ACL sprain"),
    ("--subject", "jane doe"), ("--label", "shoulder_tear"), ("--label", "purdy"),
])
def test_neutral_metadata_preflight(flag, text, tmp_path, video, monkeypatch):
    sent = _install(monkeypatch)
    assert _run(video, tmp_path / "run", flag, text) == 2
    assert not sent


def test_batch_matches_interactive_frames_and_logs(tmp_path, video, monkeypatch):
    from injury_analysis.video import native
    from injury_analysis.provenance import file_sha256

    for folder in ("individual", "batched"):
        (tmp_path / folder).mkdir()
    config = RunConfig(video_path=video, clips=[ClipSpec(label="side", video_path=video)],
                       output_dir=tmp_path / "individual")
    single = VideoLibrary(config)
    reads = [
        dict(key="angle1", name="context", start=0., end=2., fps=4., size=None, crop=None),
        dict(key="angle1", name="overlap", start=.25, end=2., fps=10., size=dict(width=60, height=50),
             crop=dict(x=5, y=10, width=120, height=100)),
        dict(key="angle1", name="repeat", start=0., end=1., fps=4., size=None, crop=None),
    ]
    for r in reads:
        single.respond(dict(type="video_read_call", call_id=r["name"], execution="client", video_id=r["key"],
                            modalities=["frames"], start_seconds=r["start"], end_seconds=r["end"],
                            frames=dict(fps=r["fps"], size=r["size"], crop=r["crop"])))
    calls = []
    extract = native._extract_selected_jpegs

    def counted(*args, **kwargs):
        calls.append(len(args[2]))
        return extract(*args, **kwargs)

    monkeypatch.setattr(native, "_extract_selected_jpegs", counted)
    monkeypatch.setattr(native, "inspect_video", lambda *a, **kw: pytest.fail("probed twice"))
    batched = VideoLibrary(config.model_copy(update={"output_dir": tmp_path / "batched"}), reuse=single)
    sol._take(batched, reads)
    assert calls == [len({f.pts_s for f in single.manifest.frames})]
    assert batched.manifest == single.manifest and batched.crops == single.crops
    assert batched.history_bytes == 0
    assert (single.directory / "video_reads.jsonl").read_text() == (batched.directory / "video_reads.jsonl").read_text()
    for f in single.manifest.frames:
        assert file_sha256(single.directory / f.path) == file_sha256(batched.directory / f.path)


def _score_case(tmp_path, run, video, reference, *, subject="Player 7"):
    from injury_analysis.provenance import file_sha256
    labels = tmp_path / "annotations.json"
    labels.write_text(json.dumps({"events": [dict(event_id="held-out", annotator="A", subject=subject,
                                                 angles=[dict(video_sha256=file_sha256(video))],
                                                 reference=reference)]}))
    scores = tmp_path / "scores.json"
    assert main(["score", "--annotations", str(labels), "--runs", str(run), "--output", str(scores)]) == 0
    return json.loads(scores.read_text())["runs"][0]


def test_score_region_stages_and_controls(tmp_path, video, monkeypatch):
    out = tmp_path / "two-rankings"
    sent = _install(monkeypatch, verdict=[_verdict(
        ranking=[_guess("knee")], injuries=_comparison(ranking=[_injury("MCL sprain", "knee")]))])
    assert _run(video, out) == 0
    row = _score_case(tmp_path, out, video, dict(side="left", region="knee",
                                                 structure="medial collateral ligament", aliases=["MCL"]))
    assert row["reviewer"]["side_correct"] and not row["reviewer"]["region_correct"]
    assert row["reviewer"]["first_choice_correct"] is False
    assert row["judge"]["structure_correct"] and row["judge"]["first_choice_correct"]
    assert row["judge_status"] == "completed"
    assert row["provenance"]["known_input_tokens"] == 60000
    assert row["provenance"]["known_output_tokens"] == 3000
    assert row["provenance"]["known_estimated_cost_usd"] == pytest.approx(.72)
    assert _score_case(tmp_path, out, video, dict(control=True))["judge"]["false_alarm"]
    unknown = _score_case(tmp_path, out, video, dict(side="left", region="knee"))
    assert unknown["judge"]["first_choice_correct"] is None
    assert unknown["judge"]["structure_correct"] is None
    assert _score_case(tmp_path, out, video, dict(structure="CL"))["judge"]["structure_correct"] is False
    assert len(sent) == 3
    labels = tmp_path / "annotations.json"
    bad = json.loads(labels.read_text())
    bad["events"][0]["angles"][0]["video_sha256"] = "1" * 64
    labels.write_text(json.dumps(bad))
    assert main(["score", "--annotations", str(labels), "--runs", str(out)]) == 2


def test_score_skipped_partial_and_abstention(tmp_path, video, monkeypatch):
    out = tmp_path / "skipped"
    assert _run(video, out, "--mock", "--judge-policy", "never") == 0
    row = _score_case(tmp_path, out, video, dict(control=True))
    assert row["mock"] and row["reviewer"]["false_alarm"] is False
    assert row["judge_status"] == "skipped" and row["judge"] is None
    assert _score_case(tmp_path, out, video, dict(side="right", region="knee",
                                                 structure="ACL"))["reviewer"]["first_choice_correct"] is False
    sent = _install(monkeypatch, verdict=[500])
    out = tmp_path / "partial"
    assert _run(video, out) == 2
    row = _score_case(tmp_path, out, video, dict(side="left"))
    assert row["status"] == "partial" and row["judge"] is None and row["judge_status"] == "failed"
    assert row["provenance"]["unknown_usage"] and row["reviewer"]["side_correct"]
    assert len(sent) == 3


def test_do_not_credit_second_rank_or_wrong_side(tmp_path, video, monkeypatch):
    _install(monkeypatch, verdict=[_verdict(injuries=_comparison(
        ranking=[_injury("Contusion"), _injury("Lateral ankle sprain")]))])
    out = tmp_path / "test"
    assert _run(video, out) == 0
    row = _score_case(tmp_path, out, video, dict(side="right", region="ankle_foot", structure="Lateral ankle"))
    assert row["reviewer"]["structure_correct"] and not row["reviewer"]["first_choice_correct"]
    assert row["judge"]["structure_correct"] is False


def test_resume_total_increase_and_interrupted_locks(tmp_path, video, monkeypatch):
    from filelock import FileLock

    sent = _install(monkeypatch)
    out = tmp_path / "budget"
    original = ("--max-cost-usd", "1.15")
    assert _run(video, out, *original) == 2
    first = (out / "first_review.json").read_bytes()
    prior = (out / "usage.jsonl").read_bytes()
    resume = (*original, "--resume-judge", "--raise-total-usd")
    for invalid in ("1", "1.15", "nan", "inf"):
        assert _run(video, out, *resume, invalid) == 2
    checkpoint = (out / "run_config.json").read_bytes()
    frame = out / "frames/f001.jpg"
    original_frame = frame.read_bytes()
    frame.write_bytes(original_frame + b" ")
    assert _run(video, out, *resume, "2") == 2
    assert (out / "run_config.json").read_bytes() == checkpoint
    frame.write_bytes(original_frame)
    lock = out / ".adaptive-running"
    with FileLock(lock):
        assert _run(video, out, *resume, "2") == 2
    marker = out / ".judge-in-flight"
    marker.touch()
    assert _run(video, out, *resume, "2") == 2
    marker.unlink()
    assert len(sent) == 2 and (out / "usage.jsonl").read_bytes() == prior
    lock.touch()  # Stale file left by a dead process, no lock owner.
    assert _run(video, out, *resume, "2") == 0
    assert len(sent) == 3 and sent[-1]["text"]["format"]["name"] == "native_judge"
    assert (out / "first_review.json").read_bytes() == first
    assert (out / "usage.jsonl").read_bytes().startswith(prior)
    config = json.loads((out / "run_config.json").read_text())
    assert config["known_estimated_cost_usd"] == pytest.approx(.72)
    assert config["max_cost_usd"] == 2
    assert config["resumptions"][-1]["previous_cap_usd"] == 1.15
    assert config["resumptions"][-1]["prior_spend_usd"] == pytest.approx(.48)
    assert not marker.exists()


@pytest.mark.parametrize("mode", [("analyze",), ("native-video",), ("native-video", "--a-plus"),
                                   ("native-video", "--adaptive-finder")])
@pytest.mark.parametrize("flag,text", [
    ("--subject", "Aaron Rodgers, Jets"), ("--subject", "QB with a left ankle ACL sprain"),
    ("--subject", "Player 14 holding his left side"), ("--label", "left_ankle"),
])
def test_identification_guard_for_every_mode(tmp_path, video, mode, flag, text):
    out = tmp_path / "blocked"
    window = ["--clip-window", "0-1"] if mode[0] == "analyze" and flag == "--label" else []
    assert main([*mode, "--mock", "--video", str(video), "--output", str(out), flag, text, *window]) == 2
    assert not out.exists()


def test_structured_identification(tmp_path, video):
    out = tmp_path / "structured"
    args = ["native-video", "--adaptive-finder", "--mock", "--video", str(video), "--output", str(out),
            "--player-number", "0", "--jersey-color", "White", "--pants-color", "blue",
            "--helmet-color", "silver", "--position", "qb", "--screen-position", "left"]
    assert main([*args, "--subject", "Player 9"]) == 2
    assert main(args) == 0
    assert json.loads((out / "run_config.json").read_text())["subjects"] == [
        "QB 0 white jersey blue pants silver helmet initially on screen left"
    ]


def test_split_location_and_injury_rankings_in_batch(tmp_path, video, monkeypatch, capsys):
    split = _table(ranking=[_guess("knee", "right", 40), _guess(share=20)])
    sent = _install(monkeypatch, table=[split, _table()])
    a, b, mock = (tmp_path / name for name in ("a", "b", "mock"))
    assert _run(video, a) == _run(video, b) == _run(video, mock, "--mock") == 0
    ref = dict(side="left", region="ankle_foot", structure="lateral ankle")
    score = _score_case(tmp_path, a, video, ref)["reviewer"]
    assert score["rankings_disagree"] and score["first_choice_correct"]
    assert not score["side_correct"] and not score["region_correct"]
    assert (score["injury_side"], score["injury_region"]) == ("left", "ankle_foot")
    wrong = _score_case(tmp_path, a, video, {**ref, "side": "right", "region": "knee"})["reviewer"]
    assert wrong["side_correct"] and wrong["region_correct"] and not wrong["first_choice_correct"]
    labels = tmp_path / "annotations.json"
    events = json.loads(labels.read_text())["events"]
    events[0]["reference"] = ref
    events.append(dict(events[0], annotator="B"))
    labels.write_text(json.dumps(dict(events=events)))
    output = tmp_path / "batch.json"
    args = ["score", "--annotations", str(labels), "--output", str(output),
            "--runs", str(a), str(b), str(mock), str(a)]
    assert main(args) == 0
    data = json.loads(output.read_text())
    totals = data["region_totals"]
    assert len(data["runs"]) == 6 and totals["runs"] == 2 and totals["excluded_mocks"] == 1
    assert totals["reviewer"]["region"] == dict(count=1, denominator=2, rate=.5)
    assert totals["reviewer"]["first_choice"]["rate"] == 1
    assert totals["reviewer"]["repeatability"]["rate"] == 0
    assert totals["judge"]["repeatability"]["rate"] == 1
    assert totals["judge_impact"] == dict(corrected=0, worsened=0, unchanged=2, denominator=2)
    assert totals["cost"]["known_spend_usd"] == pytest.approx(1.44)
    assert totals["cost"]["stages"]["native_judge"]["mean_usd"] == pytest.approx(.24)
    assert "1/2 (50%)" in capsys.readouterr().out
    assert main([*args, str(tmp_path / "missing")]) == 2
    partial = json.loads(output.read_text())
    assert partial["region_totals"] == totals and len(partial["errors"]) == 1
    assert len(sent) == 6


def test_control_abstention_conflicts_and_missing_judge_cost(tmp_path, video, monkeypatch):
    _install(monkeypatch, table=[_table(ranking=[], unresolved_share=100,
                                         injuries=_comparison(ranking=[], preference="no_location"))],
             verdict=[_verdict(), 500])
    out = tmp_path / "abstain"
    assert _run(video, out, "--judge-policy", "always") == 0
    _score_case(tmp_path, out, video, dict(control=True))
    scores = tmp_path / "scores.json"
    totals = json.loads(scores.read_text())["region_totals"]
    assert totals["reviewer"]["abstention"]["rate"] == 1
    assert totals["reviewer"]["false_alarm"]["rate"] == 0
    assert totals["judge"]["false_alarm"]["rate"] == 1
    assert totals["judge_impact"]["denominator"] == 0
    labels = tmp_path / "annotations.json"
    events = json.loads(labels.read_text())["events"]
    events.append(dict(events[0], annotator="B", reference=dict(side="left")))
    labels.write_text(json.dumps(dict(events=events)))
    assert main(["score", "--runs", str(out), "--annotations", str(labels), "--output", str(scores)]) == 0
    totals = json.loads(scores.read_text())["region_totals"]
    assert totals["conflicting_labels"] == ["abstain"]
    assert totals["judge"]["false_alarm"]["rate"] is None
    assert totals["cost"]["known_runs"] == 1
    out = tmp_path / "partial"
    assert _run(video, out, "--judge-policy", "always") == 2
    _score_case(tmp_path, out, video, dict(control=True))
    totals = json.loads(scores.read_text())["region_totals"]
    assert totals["judge"]["unavailable"] == totals["cost"]["unknown_runs"] == 1
    assert totals["cost"]["mean_usd"] is None
    assert totals["cost"]["known_spend_usd"] == pytest.approx(.48)


def test_judge_corrected_and_worsened_pairs(tmp_path, video, monkeypatch):
    other = _comparison(ranking=[_injury("Contusion")])
    _install(monkeypatch, table=[_table(injuries=other), _table()], verdict=[_verdict(), _verdict(injuries=other)])
    a, b = tmp_path / "better", tmp_path / "worse"
    assert _run(video, a) == _run(video, b) == 0
    _score_case(tmp_path, a, video, dict(side="left", region="ankle_foot", structure="lateral ankle"))
    scores = tmp_path / "scores.json"
    assert main(["score", "--runs", str(a), str(b), "--annotations", str(tmp_path / "annotations.json"),
                 "--output", str(scores)]) == 0
    impact = json.loads(scores.read_text())["region_totals"]["judge_impact"]
    assert impact == dict(corrected=1, worsened=1, unchanged=0, denominator=2)


@pytest.mark.parametrize("name", [
    "Contusion, no evidence of high ankle sprain",
    "High ankle sprain ruled out",
    "Not syndesmotic",
    "Syndesmotic sprain vs. contusion",
    "Contusion or high ankle sprain",
    "Syndesmotic sprain / contusion",
    "Right high ankle sprain",
])
def test_negated_ambiguous_or_contradictory_pick_is_a_miss(name):
    from injury_analysis.region_scoring import Reference, assess

    answer = ContactReview.model_validate(_table(injuries=_comparison(ranking=[_injury(name)])))
    ref = Reference(side="left", region="ankle_foot", structure="syndesmotic", aliases=["high ankle"])
    assert assess(answer, ref).first_choice_correct is False


@pytest.mark.parametrize("name", ["High ankle sprain", "Left ankle syndesmotic sprain", "Syndesmosis injury"])
def test_canonical_pick_matches_without_case_specific_aliases(name):
    from injury_analysis.region_scoring import Reference, assess

    answer = ContactReview.model_validate(_table(injuries=_comparison(ranking=[_injury(name)])))
    result = assess(answer, Reference(side="left", region="ankle_foot", structure="syndesmotic"))
    assert result.structure_id == "ankle_syndesmosis" and result.first_choice_correct


@pytest.mark.parametrize("field", ["limitations", "contact", "afterward", "equipment"])
def test_judge_never_receives_explicit_reviewer_pick(tmp_path, video, monkeypatch, field):
    bad = _table()
    leak = "My leading hypothesis is left ankle sprain."
    if field == "limitations":
        bad[field] = [leak]
    else:
        bad["rows"][0][field] = leak
    sent = _install(monkeypatch, table=[bad, _table()])
    assert _run(video, tmp_path / "run") == 0
    assert len(sent) == 4 and sent[-1]["text"]["format"]["name"] == "native_judge"
    assert leak not in json.dumps(sent[-1])


def test_judge_inputs_exclude_all_reviewer_prose_and_row_order(tmp_path, video, monkeypatch):
    hints = ["I favor the right hamstring above all other explanations.",
             "My number one pick is the right hamstring."]
    review = _table(limitations=hints)
    review["rows"].reverse()
    for row in review["rows"]:
        row.update(contact=hints[0], afterward=hints[1], equipment="FREE TEXT", frame_ids=["f002", "f001", "f001"])
    sent = _install(monkeypatch, table=[review])
    out = tmp_path / "isolation"
    assert _run(video, out) == 0 and len(sent) == 3
    assert json.loads((out / "first_review.json").read_text())["limitations"] == hints
    prompt = _content(sent[-1], "input_text")[-1]["text"]
    evidence = json.loads(prompt.split("<native_evidence>")[1].split("</native_evidence>")[0])
    assert set(evidence) == {"rows"}
    assert [(r["region"], r["side"]) for r in evidence["rows"]] == ROWS
    for row in evidence["rows"]:
        assert set(row) == {"region", "side", "visibility", "loaded", "load_type", "alignment", "frame_ids"}
        assert row["frame_ids"] == ["f001", "f002"]
    for phrase in [*hints, "FREE TEXT"]:
        assert phrase not in json.dumps(sent[-1])
        assert phrase not in (out / "native_judge_prompt.txt").read_text()


def test_injury_explanation_warnings_cover_both_assessments(tmp_path, video, monkeypatch):
    risky = _comparison(rationale="This is a confirmed diagnosis. Recovery time is 6 weeks.")
    sent = _install(monkeypatch, table=[_table(injuries=risky)], verdict=[_verdict(injuries=risky)])
    out = tmp_path / "risk"
    assert _run(video, out) == 0 and len(sent) == 3
    warnings = json.loads((out / "region_report.json").read_text())["wording_warnings"]
    for stage in ("region review", "judge"):
        assert any(w.startswith(stage) for w in warnings)


@pytest.mark.parametrize("stage,spend", [("plan", 0), ("table", .24)])
def test_stopped_before_judge_keeps_attempt_and_usage(tmp_path, video, monkeypatch, stage, spend):
    sent = _install(monkeypatch, **{stage: [500]})
    out = tmp_path / "failed"
    assert _run(video, out) == 2
    row = _score_case(tmp_path, out, video, dict(control=True))
    assert row["status"] == "stopped" and row["reviewer"] is None and row["judge"] is None
    totals = json.loads((tmp_path / "scores.json").read_text())["region_totals"]
    assert totals["completion"] == {"count": 0, "denominator": 1, "rate": 0}
    assert totals["cost"]["known_spend_usd"] == pytest.approx(spend)
    assert totals["cost"]["unknown_runs"] == 1
    assert totals["judge"]["first_choice"]["denominator"] == 0
    assert len(sent) == (1 if stage == "plan" else 2)


def test_score_checks_report_digest_and_revalidates_old_citations(tmp_path, video, monkeypatch):
    from injury_analysis.evaluation import load_annotations, score_run
    from injury_analysis.errors import InjuryAnalysisError

    _install(monkeypatch)
    out = tmp_path / "predictions"
    assert _run(video, out) == 0
    _score_case(tmp_path, out, video, dict(control=True))
    labels = load_annotations(tmp_path / "annotations.json")
    report = out / "region_report.json"
    original = report.read_text()
    report.write_text(original.replace("Lateral ankle sprain", "Contusion"))
    with pytest.raises(InjuryAnalysisError, match="prediction report changed"):
        score_run(out, labels)
    config = out / "run_config.json"
    data = json.loads(config.read_text())
    del data["report_sha256"]
    config.write_text(json.dumps(data))
    for key in ("first_review", "verdict"):
        changed = json.loads(original)
        changed[key]["ranking"][0]["frame_ids"] = ["f9999"]
        report.write_text(json.dumps(changed))
        with pytest.raises(InjuryAnalysisError, match="unknown frame"):
            score_run(out, labels)
    report.write_text(original)
    for filename, message in (("judge_decision.json", "judge evidence"), ("usage.jsonl", "usage log")):
        artifact = out / filename
        saved = artifact.read_text()
        artifact.write_text("{}" + "\n")
        with pytest.raises(InjuryAnalysisError, match=message):
            score_run(out, labels)
        artifact.write_text(saved)
    (out / "first_review.json").write_text("{}")
    with pytest.raises(InjuryAnalysisError, match="first review changed"):
        score_run(out, labels)


def test_adaptive_preview_and_review_limits_are_separate(tmp_path, video):
    out = tmp_path / "limits"
    assert _run(video, out, "--mock", "--max-frames", "4") == 0
    config = json.loads((out / "run_config.json").read_text())
    preview = json.loads((out / "previews/decision_manifest.json").read_text())
    review = json.loads((out / "decision_manifest.json").read_text())
    assert len(review["frames"]) <= config["max_frames"] == 4
    assert 4 < len(preview["frames"]) <= config["max_preview_frames"] == 240


def test_final_overrun_is_recorded_and_never_reported_as_success(tmp_path, video, monkeypatch):
    sent = _install(monkeypatch)
    cost = sol._cost
    # Simulate a final actual charge above the admission estimate.
    def pricing(model, inputs, outputs):
        if len(sent) == 3 and outputs == 1000:
            return 6.0
        return cost(model, inputs, outputs)

    monkeypatch.setattr(sol, "_cost", pricing)
    out = tmp_path / "overrun"
    assert _run(video, out) == 2 and len(sent) == 3
    saved = json.loads((out / "run_config.json").read_text())
    assert saved["status"] == "partial" and saved["known_estimated_cost_usd"] == pytest.approx(6.48)
    assert "budget" in saved["judge_error"] and saved["final_source"] == "review"


def test_frame_replay_uses_saved_plan_and_rejects_changed_baseline(tmp_path, video, monkeypatch):
    from injury_analysis.benchmark import UpdatedExport
    from injury_analysis.errors import InjuryAnalysisError
    from injury_analysis.frame_benchmark import capture_runs, replay
    from injury_analysis.provenance import file_sha256

    sent = _install(monkeypatch)
    out = tmp_path / "synthetic"
    assert _run(video, out) == 0
    calls = [json.loads(line) for line in (out / "usage.jsonl").read_text().splitlines()]
    config = json.loads((out / "run_config.json").read_text())
    assert config["max_frames"] == 180 and config["judge_policy"] == "auto"
    review = ContactReview.model_validate_json((out / "first_review.json").read_text())
    export = UpdatedExport.model_validate(dict(
        status="completed", video_sha256={"clip": file_sha256(video)}, first_review=_injury(), judge=_injury(),
        calls=calls, known_input_tokens=60000, known_output_tokens=3000, known_estimated_usd=.72,
        wall_seconds=1.0, routing=sol.RoutingSignals.from_review(review),
    ))
    before = {p: file_sha256(p) for p in out.rglob("*") if p.is_file()}
    result = capture_runs(tmp_path, {"test": export})["test"]
    assert set(result.captures) == {60, 90, 120, 180}
    assert result.reviewer == result.judge == ["f002"]
    assert before == {p: file_sha256(p) for p in out.rglob("*") if p.is_file()}
    manifest = out / "decision_manifest.json"
    data = json.loads(manifest.read_text())
    data["frames"][0]["source_frame_index"] += 1
    manifest.write_text(json.dumps(data))
    with pytest.raises(InjuryAnalysisError, match="180-frame replay"):
        replay(out, export)
    assert len(sent) == 3
