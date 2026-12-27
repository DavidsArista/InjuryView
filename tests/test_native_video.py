import base64
import json

import httpx2
import pytest
from openai import OpenAI
from PIL import Image

from injury_analysis.cli import main
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.constants import ASTRA_MODEL
from injury_analysis.errors import RunStopped
from injury_analysis.models.native import JUDGE, STRUCTURED_JUDGE, _fixture, _parse
from injury_analysis.models.schemas import EvidenceReview, Finding, NativeVerdict
from injury_analysis.models.validation import validate_native_verdict
from injury_analysis.video.ffmpeg import run_command
from injury_analysis.video.frames import FrameManifest
from injury_analysis.video.native import VideoLibrary


def _args(video, directory):
    return ["native-video", "--video", str(video), "--output", str(directory)]


def _read(key="angle1", call="read-1", **changes):
    return dict({
        "type": "video_read_call", "execution": "client", "call_id": call, "id": "vrc_" + call,
        "status": "completed", "video_id": key, "start_seconds": 0.25, "end_seconds": 1.25,
        "modalities": ["frames"], "frames": {"fps": 4}, "compression": 0.05,
    }, **changes)


def _reply(output, usage=True):
    body = {"status": "completed", "output": output}
    if usage:
        body["usage"] = {"input_tokens": 7000, "output_tokens": 750}
    return httpx2.Response(200, json=body)


def _hypothesis(**changes):
    return dict({
        "name": "Possible left Achilles rupture", "confidence": "moderate",
        "support": "The left foot stays down as the shin advances.",
        "contrary_evidence": "Contact may explain the change in stride.",
        "missing_evidence": "The next step is obscured.", "frame_ids": ["f005", "f012"],
    }, **changes)


def _install(monkeypatch, handler):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return OpenAI(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))

    monkeypatch.setattr("injury_analysis.models.native.OpenAI", client)
    monkeypatch.setattr("injury_analysis.models.native_muse.OpenAI", client)


@pytest.mark.parametrize(("assessment", "summary", "correct"), [
    ("inconclusive", "does not clearly distinguish", False),
    ("suggestive", "leans toward this hypothesis", True),
    ("supports_leading_hypothesis", "favors this hypothesis", False),
])
def test_native_sdk_round_trip(monkeypatch, synthetic_video, tmp_path, assessment, summary, correct, capsys):
    bodies = []

    def handle(request):
        assert request.url.path == "/v1/responses"
        assert synthetic_video.name not in request.content.decode()
        body = json.loads(request.content)
        bodies.append(body)
        assert body["model"] == ASTRA_MODEL
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert body["tools"] == [{"type": "video_read", "execution": "client"}]
        assert body["reasoning"] == {"effort": "medium"}
        assert body["text"]["format"]["strict"]
        assert "insufficient_visual_evidence" not in json.dumps(body["text"]["format"]["schema"])
        assert "Rank it first if a cause cannot be distinguished" not in body["instructions"]
        assert "suggestive" in body["instructions"]
        history = body["input"]
        if len(bodies) == 1:
            assert history[0]["content"][0] == {
                "type": "input_video_reference", "video_id": "angle1", "execution": "client"}
            return _reply([
                {"type": "reasoning", "encrypted_content": "not-for-logs", "id": "rs_1", "summary": []},
                {"type": "video_metadata_call", "call_id": "meta", "id": "vmc_1",
                 "video_id": "angle1", "execution": "client"},
            ])
        if len(bodies) == 2:
            assert history[1]["encrypted_content"] == "not-for-logs"
            assert history[-2] == {
                "type": "video_metadata_call_output", "call_id": "meta", "execution": "client",
                "output": {"width": 320, "height": 240, "source_fps": 30, "duration_seconds": 2, "has_audio": False}}
            return _reply([_read(), _read(call="read-2", frames={
                "fps": 8, "crop": {"x": 80, "y": 10, "width": 120, "height": 100},
                "size": {"width": 60, "height": 50}})])
        if len(bodies) == 3:
            assert history[-5]["compression"] == 0.05
            assert [v["call_id"] for v in history[-3:-1]] == ["read-1", "read-2"]
            assert "f012 clip" in history[-1]["content"]
        else:
            assert correct and len(bodies) == 4
            assert "definitely" in history[-1]["content"]
            assert history[:-2] == bodies[2]["input"]
        finding = dict(claim="The foot remains in contact.", verdict="partially_supported",
                       rationale="The heel is partly obscured.", frame_ids=["f005", "f012"])
        ranked = _hypothesis()
        result = dict(findings=[finding], limitations=[], final_verdict=dict(
            observed_movement="The left foot stays planted during contact.",
            ranking=[ranked, _hypothesis(name="Possible calf strain", confidence="low")],
            evidence_sufficiency=assessment, rationale="The heel is partly obscured in f005.",
            rejected_assumptions=[], unresolved_questions=[],
            evidence_needed=["A side view would show heel movement.", "The subsequent steps."]))
        if correct and len(bodies) == 3:
            ranked["support"] = "Definitely obscured."
        return _reply([{"type": "message", "content": [{"type": "output_text", "text": json.dumps(result)}]}])

    _install(monkeypatch, handle)
    assert main(_args(synthetic_video, tmp_path) + ["--combined"]) == 0
    assert len(bodies) == 3 + int(correct)
    manifest = FrameManifest.model_validate_json((tmp_path / "decision_manifest.json").read_text())
    assert len(manifest.frames) == 12
    for item, group in zip(bodies[2]["input"][-3:-1], [manifest.frames[:4], manifest.frames[4:]], strict=True):
        assert item["type"] == "video_read_call_output"
        for media, frame in zip(item["output"]["frames"], group, strict=True):
            assert 0.25 <= media["timestamp_seconds"] == frame.time_s < 1.25
            assert frame.time_s == pytest.approx(frame.source_frame_index / 30, abs=0.000001)
            assert base64.b64decode(media["image_url"].split(",")[1]) == (tmp_path / frame.path).read_bytes()
    with Image.open(tmp_path / "frames/f005.jpg") as image:
        assert image.size == (60, 50)
    brief = (tmp_path / "report.md").read_text()
    stdout = capsys.readouterr().out
    report = (tmp_path / "details.md").read_text()
    data = json.loads((tmp_path / "native_report.json").read_text())["final_verdict"]
    lead = data["ranking"][0]
    assert brief.startswith(f"# {lead['name']}\n\n{lead['support']}")
    assert stdout.startswith(f"{lead['name']}\n\n{lead['support']}")
    assert "Possible calf strain" not in brief + stdout
    assert "Moderate confidence" in brief and "(details.md)" in brief
    assert ("does not clearly distinguish" in brief) == (assessment == "inconclusive")
    assert data["evidence_sufficiency"] == assessment
    assert data["ranking"][0]["name"] == "Possible left Achilles rupture"
    assert report.index("Possible left Achilles rupture") < report.index(summary)
    assert "Evidence sufficiency —" not in report
    assert "**Key frames**" in report and "f005](frames/f005.jpg)" in report
    assert report.index("What would help most") < report.index("Ranked injury hypotheses")
    assert report.count("A side view would show heel movement.") == 1
    assert "The subsequent steps." in report
    assert "2. Possible calf strain" in report and "(frames/f012.jpg)" in report
    assert "What weighs against it" in report and "The next step is obscured." in report
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert "Definitely" not in report
    assert [r["images"] for r in rows] == [0, 0, 12] + ([12] if correct else [])
    assert sum(r["estimated_cost_usd"] for r in rows) == pytest.approx(0.10 * len(bodies))
    for path in tmp_path.iterdir():
        if path.is_file():
            assert "not-for-logs" not in path.read_text() and "base64," not in path.read_text()


def test_mock_angles_no_keys_or_overwrite(synthetic_video, tmp_path):
    args = _args(synthetic_video, tmp_path) + ["--video", str(synthetic_video), "--mock"]
    assert main(args) == 2
    args.extend(["--label", "front", "--label", "side"])
    assert main(args + ["--subject", "torn Achilles"]) == 2
    assert main(args) == 0
    result = (tmp_path / "report.md").read_text()
    details = (tmp_path / "details.md").read_text()
    assert "Offline fixture" in result and "### side" in details and "### front" in details
    assert "No supported injury hypothesis" in result and "Top-ranked possibility" not in result
    assert "How the explanations compare" not in result
    assert json.loads((tmp_path / "native_report.json").read_text())["final_verdict"]["ranking"] == []
    assert main(args) == 2
    assert (tmp_path / "report.md").read_text() == result


def test_display_crop_and_exclusive_end(synthetic_video, tmp_path):
    portrait = tmp_path / "portrait.mov"
    modern = "-display_rotation" in run_command(["ffmpeg", "-hide_banner", "-h", "full"])
    before = ["-display_rotation:v:0", "90"] if modern else []
    after = [] if modern else ["-metadata:s:v:0", "rotate=90"]
    run_command(["ffmpeg", "-loglevel", "error", *before, "-i", str(synthetic_video),
                 "-c", "copy", *after, str(portrait)])
    reader = VideoLibrary(RunConfig(video_path=portrait, output_dir=tmp_path,
                                   clips=[ClipSpec(video_path=portrait, label="phone")]))
    clip = reader.sources["angle1"]
    assert (clip.width, clip.height) == (240, 320)
    call = _read(start_seconds=0.5, end_seconds=0.6, frames={
        "fps": 120, "crop": {"x": 0, "y": 240, "width": 200, "height": 80}})
    frames = reader.respond(call)["output"]["frames"]
    assert [f["timestamp_seconds"] for f in frames] == pytest.approx([0.5, 16/30, 17/30], abs=1e-6)
    with Image.open(tmp_path / "frames/f001.jpg") as image:
        assert image.size == (200, 80)


def test_reader_rejects_invalid_calls_and_limits(tmp_path, synthetic_video):
    config = RunConfig(video_path=synthetic_video, output_dir=tmp_path, max_frames=4,
                       clips=[ClipSpec(video_path=synthetic_video, label="side")])
    reader = VideoLibrary(config)
    with pytest.raises(RunStopped):
        reader.respond(_read(key="../../.env"))
    for idx, change in enumerate([dict(modalities=["audio"]), dict(start_seconds=2),
                                  dict(frames={"fps": 5}), dict(frames={"fps": 0}),
                                  dict(frames={"fps": 2, "crop": dict(x=310, y=4, width=30, height=40)})]):
        assert isinstance(reader.respond(_read(call=str(idx), **change))["output"], str)
    assert reader.remaining == 4
    reader.respond(_read())
    with pytest.raises(RunStopped):
        reader.respond(_read())
    assert reader.remaining == 0
    assert isinstance(reader.respond(_read(call="repeat"))["output"], str)


def test_evidence_rejections(tmp_path, synthetic_video):
    clips = [ClipSpec(video_path=synthetic_video, label=name) for name in ("front", "back")]
    library = VideoLibrary(RunConfig(video_path=synthetic_video, output_dir=tmp_path, clips=clips))
    library.respond(_read())
    library.respond(_read("angle2", call="second"))
    output = _fixture(3, library)
    data = json.loads(output[0]["content"][0]["text"])
    assert _parse(output, library)
    for edit in ("skipped", "unknown", "crossed", "diagnosis", "unsupported", "empty", "finding"):
        changed = json.loads(json.dumps(data))
        if edit == "skipped":
            changed["findings"].pop()
        elif edit == "unknown":
            changed["final_verdict"]["ranking"] = [_hypothesis(frame_ids=["f001", "f999"])]
            changed["findings"][0]["verdict"] = "directly_supported"
        elif edit == "crossed":
            changed["findings"][0]["frame_ids"] = ["f001", "f005"]
        elif edit == "unsupported":
            changed["final_verdict"]["ranking"] = [_hypothesis(frame_ids=["f001"])]
        elif edit == "empty":
            changed["final_verdict"]["evidence_sufficiency"] = "supports_leading_hypothesis"
        elif edit == "finding":
            changed["findings"][0]["claim"] = "The tendon ruptured."
        else:
            changed["final_verdict"]["rationale"] = "A confirmed tear."
        output[0]["content"][0]["text"] = json.dumps(changed)
        with pytest.raises(RunStopped):
            _parse(output, library)


def test_hypotheses_must_be_distinct_qualified_and_grounded(tmp_path, synthetic_video):
    clip = ClipSpec(video_path=synthetic_video, label="side")
    library = VideoLibrary(RunConfig(video_path=synthetic_video, output_dir=tmp_path, clips=[clip]))
    library.respond(_read())
    findings = [Finding(claim="The foot plants.", verdict="directly_supported",
                        rationale="The cleat touches the ground.", frame_ids=["f001"])]

    def errors(*items, assessment="supports_leading_hypothesis", rationale="The foot is visible in f001.",
               needed=()):
        verdict = NativeVerdict(observed_movement="The foot plants.", ranking=list(items),
                                evidence_sufficiency=assessment, rationale=rationale,
                                rejected_assumptions=[], unresolved_questions=[], evidence_needed=list(needed))
        review = EvidenceReview(findings=findings, limitations=[], request=None)
        return validate_native_verdict(verdict, library.manifest, review)

    first = _hypothesis(frame_ids=["f001"])
    assert not errors(first)
    missing = ["A wider view would show the next step."]
    assert not errors(first, assessment="suggestive", needed=missing)
    assert errors(first, assessment="suggestive")
    assert errors(first, assessment="inconclusive", needed=[" "])
    assert not errors(first, assessment="inconclusive", rationale="Both fit the step.", needed=missing)
    assert errors(assessment="suggestive", needed=missing)
    for level in ("suggestive", "supports_leading_hypothesis"):
        assert errors(first, assessment=level, rationale="No citations.", needed=missing)
        assert errors(first, assessment=level, rationale="See f999.", needed=missing)
        assert errors({**first, "frame_ids": ["f001", "f002"]}, assessment=level,
                      rationale="Only f002 favors the first.", needed=missing)
    assert not errors({**first, "name": "Possible left calf tear"})
    assert not errors({**first, "name": "Possible ankle sprain"})
    assert errors(first, {**first, "name": first["name"].upper()})
    for name in ("insufficient_visual_evidence", "Possible insufficient evidence", "Possible fall",
                 "Left Achilles rupture", "Possible confirmed tear", "Possible Achilles rupture. It is certain."):
        assert errors({**first, "name": name})
    assert errors({**first, "support": "The tendon ruptured."})
    assert errors({**first, "support": "The player suffered a fracture."})
    assert errors({**first, "contrary_evidence": "Contradicted by f002."})
    assert errors({**first, "frame_ids": ["f002"]})
    assert errors({**first, "frame_ids": ["f001", "f999"]})


@pytest.mark.parametrize("mode", ["initial_budget", "shared_budget", "combined_budget", "missing_usage",
                                  "transport", "turn_limit"])
def test_fail_closed(monkeypatch, tmp_path, synthetic_video, capsys, mode):
    calls = []

    def handle(request):
        calls.append(request)
        if mode == "transport":
            return httpx2.Response(400, json={"error": {"message": "do-not-log-this"}})
        metadata = dict(type="video_metadata_call", video_id="angle1", execution="client",
                        id=f"vmc_{len(calls)}", call_id=str(len(calls)))
        return _reply([metadata], usage=mode != "missing_usage")

    _install(monkeypatch, handle)
    limit = {"initial_budget": "0.01", "shared_budget": "0.80", "combined_budget": "0.50"}.get(mode, "5")
    flags = ["--combined"] if mode == "combined_budget" else []
    assert main(_args(synthetic_video, tmp_path) + flags + ["--max-cost-usd", limit]) == 2
    assert len(calls) == {"initial_budget": 0, "turn_limit": 8}.get(mode, 1)
    assert "do-not-log-this" not in capsys.readouterr().err
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["status"] == "stopped"
    assert not (tmp_path / "report.md").exists()


def _answer(data):
    return [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(data)}]}]


def _decision():
    return {
        "observed_movement": "The heel lowers.",
        "location": dict(value="Left ankle", confidence="high", rationale="The left foot is visible.",
                         frame_ids=["f001"]),
        "mechanism": dict(value="Heel lowering", confidence="moderate", rationale="The angle changes.",
                          frame_ids=["f001", "f002"]),
        "structure": dict(value=None, confidence=None, rationale="The view is obstructed.", frame_ids=["f002"]),
        "ranking": [_hypothesis(name="Possible ankle sprain", frame_ids=["f001", "f002"])],
        "rationale": "The heel lowers in f001, though contact could explain it.",
        "evidence_sufficiency": "suggestive",
        "rejected_assumptions": [], "unresolved_questions": [],
        "evidence_needed": ["A closer view of foot placement would clarify contact."],
    }


@pytest.mark.parametrize("mode", ["ok", "abstain", "correction", "hint", "over_budget", "missing_usage",
                                  "bad_frame", "bad_confidence", "bad_structure", "bad_evidence"])
def test_independent_native_judge(monkeypatch, tmp_path, synthetic_video, mode):
    investigations, judges, estimates = [], [], []

    def handle(request):
        data = json.loads(request.content)
        assert data["model"] == ASTRA_MODEL
        assert data["reasoning"] == {"effort": "high"}
        assert synthetic_video.name not in request.content.decode()
        if "tools" in data:
            investigations.append(data)
            schema = data["text"]["format"]["schema"]
            assert set(schema["properties"]) == {"findings", "limitations"}
            assert "ranking" not in json.dumps(schema)
            if len(investigations) == 1:
                return _reply([
                    dict(type="reasoning", id="rs_1", encrypted_content="private-history", summary=[]),
                    _read(), _read(call="crop", frames={"fps": 2, "crop": dict(x=5, y=6, width=100, height=90)}),
                ])
            evidence = dict(findings=[dict(claim="The heel lowers.", verdict="directly_supported",
                                           rationale="The foot stays down.", frame_ids=["f001", "f002"])],
                            limitations=["Partly blocked."])
            if mode == "hint":
                evidence["limitations"] = ["Possible MCL involvement."]
            if mode == "bad_evidence" or (mode == "correction" and len(investigations) == 2):
                evidence["final_verdict"] = {"ranking": ["private-pick"]}
            return _reply(_answer(evidence))

        assert "private-history" not in request.content.decode()
        assert "private-pick" not in request.content.decode()
        assert "previous_response_id" not in data and "include" not in data
        assert "video_read_call" not in request.content.decode()
        assert data["text"]["format"]["name"] == "native_judge"
        assert data["text"]["format"]["strict"]
        if request.url.path.endswith("/input_tokens"):
            estimates.append(data)
            tokens = 60000 if mode == "over_budget" else 7000
            return httpx2.Response(200, json={"input_tokens": tokens})
        judges.append(data)
        assert data["store"] is False
        if len(judges) == 1:
            assert len(data["input"]) == 1
        else:
            assert data["input"][0] == judges[0]["input"][0]
            assert data["input"][-2]["role"] == "assistant"
            assert "Correct the report" in data["input"][-1]["content"]
        verdict = _decision()
        if mode == "abstain":
            verdict.update(ranking=[], evidence_sufficiency="inconclusive",
                           rationale="Ordinary movement could explain the heel position.")
        if mode == "bad_frame" or (mode == "correction" and len(judges) == 1):
            verdict["mechanism"]["frame_ids"] = ["f999"]
        if mode == "bad_confidence":
            verdict["structure"]["confidence"] = "high"
        if mode == "bad_structure":
            verdict["structure"]["value"] = "Torn ligament"
            verdict["structure"]["confidence"] = "low"
        return _reply(_answer(verdict), usage=mode != "missing_usage")

    _install(monkeypatch, handle)
    args = _args(synthetic_video, tmp_path) + ["--subject", "Runner in white"]
    if mode == "over_budget":
        # The judge alone fits this limit. Including the earlier two generations exceeds it.
        args += ["--max-cost-usd", "1.00"]
    ok = mode in ("ok", "abstain", "correction")
    assert main(args) == (0 if ok else 2)
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["architecture"] == "independent_judge"
    assert settings["status"] == ("completed" if ok else "stopped")
    assert (tmp_path / "report.md").exists() == ok
    assert (tmp_path / "native_report.json").exists() == ok
    if mode in ("hint", "bad_evidence"):
        assert len(investigations) == 3 and not judges and not estimates
        assert not (tmp_path / "native_evidence.json").exists()
        return
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert len(investigations) == 2 + int(mode == "correction")
    assert [r["stage"] for r in rows] == (["native_investigator"] * len(investigations)
                                         + ["native_judge"] * len(estimates))
    if mode == "over_budget":
        assert not judges and len(estimates) == 1 and not rows[-1]["generation_started"]
        assert settings["known_estimated_cost_usd"] == pytest.approx(0.20)
        return
    assert len(judges) == len(estimates) == (1 if mode in ("ok", "abstain", "missing_usage") else 2)
    if not ok:
        return
    content = judges[0]["input"][0]["content"]
    assert "Runner in white" in content[-1]["text"] and "The heel lowers." in content[-1]["text"]
    assert "ranking" not in content[-1]["text"] and "final_verdict" not in content[-1]["text"]
    assert len(content) == 13
    for index, key in enumerate(["f001", "f005", "f002", "f003", "f006", "f004"]):
        label, image = content[2 * index:2 * index + 2]
        assert label["text"].startswith(f"{key} clip ")
        assert ("crop x=5 y=6" in label["text"]) == (key in {"f005", "f006"})
        assert image["type"] == "input_image" and image["detail"] == "high"
        assert base64.b64decode(image["image_url"].split(",")[1]) == (tmp_path / f"frames/{key}.jpg").read_bytes()
    assert settings["known_estimated_cost_usd"] == pytest.approx(len(rows) * 0.10)
    brief = (tmp_path / "report.md").read_text()
    report = (tmp_path / "details.md").read_text()
    assert "Left ankle · high confidence" in report and "Heel lowering · moderate confidence" in report
    assert "**Possible structure** — Undetermined" in report
    assert "private-" not in (tmp_path / "judge_prompt.txt").read_text()
    assert "base64," not in (tmp_path / "judge_prompt.txt").read_text()
    final = json.loads((tmp_path / "native_report.json").read_text())["final_verdict"]
    if mode == "abstain":
        assert final["ranking"] == [] and "No supported injury hypothesis" in report
        assert brief.startswith("# No supported injury hypothesis\n\n" + final["rationale"])
        assert "Possible ankle sprain" not in brief
    else:
        assert final == _decision() and "Possible ankle sprain" in report
        assert brief.startswith("# Possible ankle sprain\n\n" + final["ranking"][0]["support"])
        assert "Other explanations remain plausible" in brief


@pytest.mark.parametrize("case", ["direct", "zoom", "zoom_retry", "limit", "bad_anchor", "blocked", "unknown_usage",
                                   "low_budget", "judge_budget", "correction", "transport"])
def test_muse_investigator(monkeypatch, synthetic_video, tmp_path, case):
    from injury_analysis.constants import DEFAULT_MUSE_MODEL

    scouts, judges = [], []

    def handle(request):
        body = json.loads(request.content)
        assert synthetic_video.name not in request.content.decode()
        if request.url.host == "api.meta.ai":
            scouts.append(body)
            assert body["model"] == DEFAULT_MUSE_MODEL
            assert "ranking" not in json.dumps(body["response_format"])
            if case == "transport":
                return httpx2.Response(403, json={"error": {"message": "hidden provider content"}})
            result = {"anchors": ["f999" if case == "bad_anchor" else "f002"],
                      "findings": [dict(claim="The heel lowers.", verdict="directly_supported",
                                        frame_ids=["f001", "f002"], rationale="The foot stays down.")],
                      "limitations": ["Possible torn ACL."] if case == "blocked" else []}
            response = dict(choices=[dict(index=0, finish_reason="stop",
                                          message=dict(role="assistant", content=json.dumps(result)))])
            if case != "unknown_usage":
                response["usage"] = dict(prompt_tokens=2000, completion_tokens=1000, total_tokens=3000)
            return httpx2.Response(200, json=response)
        assert request.url.host == "api.openai.com"
        if request.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"input_tokens": 80000 if case == "judge_budget" else 7000})
        judges.append(body)
        assert body["store"] is False and body["reasoning"]["effort"] == "high"
        assert "tools" not in body
        assert "anchors" not in body["input"][0]["content"][-1]["text"]
        assert "The heel lowers." in body["input"][0]["content"][-1]["text"]
        result = _decision()
        if case == "limit" or (case.startswith("zoom") and len(judges) >= 2):
            assert "decision" not in body["text"]["format"]["schema"]["properties"]
            if case == "zoom_retry" and len(judges) == 2:
                result["mechanism"]["frame_ids"] = ["f999"]
            return _reply(_answer(result))
        if case.startswith("zoom"):
            result = dict(anchor_frame_id="f002", x_percent=100, y_percent=0)
        if case == "correction" and len(judges) == 1:
            result["location"]["frame_ids"] = ["f999"]
        return _reply(_answer({"decision": result}))

    _install(monkeypatch, handle)
    monkeypatch.setenv("MUSE_API_KEY", "mock-muse")
    args = _args(synthetic_video, tmp_path) + ["--muse-investigator"]
    if case == "limit":
        args += ["--max-frames", "10"]
    if case in ("low_budget", "judge_budget"):
        args += ["--max-cost-usd", "0.05" if case == "low_budget" else "1"]
    ok = case in ("direct", "zoom", "zoom_retry", "limit", "correction")
    assert main(args) == (0 if ok else 2)
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["architecture"] == "muse_investigator"
    assert settings["status"] == ("completed" if ok else "stopped")
    assert (tmp_path / "report.md").exists() == ok
    assert len(scouts) == (0 if case == "low_budget" else 2 if case in ("blocked", "bad_anchor") else 1)
    assert len(judges) == {"zoom": 2, "correction": 2, "zoom_retry": 3}.get(case, int(ok))
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    if case not in ("unknown_usage", "transport"):
        assert settings["known_estimated_cost_usd"] == pytest.approx(.00675 * len(scouts) + .1 * len(judges))
    if not ok:
        return
    assert sum(i["type"] == "image_url" for i in scouts[0]["messages"][1]["content"]) == (5 if case == "limit" else 24)
    n = 10 if case == "limit" else 64
    assert rows[1]["images"] == n
    manifest = json.loads((tmp_path / "decision_manifest.json").read_text())
    assert len(manifest["frames"]) == n + (16 if case.startswith("zoom") else 0)
    if case.startswith("zoom"):
        assert (tmp_path / "closeup.json").exists()
        assert rows[2]["images"] == 80
        assert "crop x=160 y=0 w=160 h=120" in json.dumps(judges[1]["input"])
    if case in ("correction", "zoom_retry"):
        assert "Correct the report" in judges[-1]["input"][-1]["content"]


def test_muse_angles_and_shared_frame_limit(synthetic_video, tmp_path):
    args = _args(synthetic_video, tmp_path) + ["--muse-investigator", "--mock", "--label", "side",
                                             "--video", str(synthetic_video), "--label", "front"]
    assert main(args + ["--max-frames", "3"]) == 2
    assert main(args + ["--max-frames", "13"]) == 0
    reads = list(map(json.loads, (tmp_path / "video_reads.jsonl").read_text().splitlines()))
    assert [row["angle"] for row in reads] == ["side", "front", "side", "front"]
    assert [len(row["frame_ids"]) for row in reads] == [3, 3, 4, 3]
    assert not (tmp_path / "usage.jsonl").exists()
    assert not (tmp_path / "closeup.json").exists()
    assert "anchors" not in (tmp_path / "native_evidence.json").read_text()


@pytest.mark.parametrize("case", ["ok", "bad_id", "unsafe", "low_budget", "no_onset", "retry"])
def test_a_plus_isolated_preparation(monkeypatch, tmp_path, synthetic_video, case):
    muse, astra = [], []

    def handle(request):
        body = json.loads(request.content)
        assert synthetic_video.name not in request.content.decode()
        if request.url.host == "api.meta.ai":
            muse.append(body)
            assert "ranking" not in json.dumps(body["response_format"])
            assert sum(i["type"] == "image_url" for i in body["messages"][1]["content"]) == 40
            invalid = case == "bad_id" or (case == "retry" and len(muse) == 1)
            selection = dict(anchor="f999" if invalid else "f001", event_visible=case != "no_onset",
                             reaction_visible=True, last_reaction="f039", obstructed=True,
                             masks=[dict(left=0, top=0, right=20, bottom=15)], unsafe_caption=case == "unsafe")
            message = dict(role="assistant", content=json.dumps(dict(selections=[selection])))
            return httpx2.Response(200, json=dict(choices=[dict(index=0, finish_reason="stop", message=message)],
                                                  usage=dict(prompt_tokens=2000, completion_tokens=1000)))
        assert request.url.host == "api.openai.com"
        assert "last_reaction" not in request.content.decode()
        assert "unsafe_caption" not in request.content.decode()
        assert "f039" not in request.content.decode()
        if request.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"input_tokens": 7000})
        astra.append(body)
        if len(astra) == 1:
            return _reply([_read()])
        if len(astra) == 2:
            evidence = dict(findings=[dict(claim="The heel lowers.", verdict="directly_supported",
                                           rationale="The foot stays down.", frame_ids=["f001", "f002"])],
                            limitations=[])
            return _reply(_answer(evidence))
        assert "tools" not in body
        return _reply(_answer(_decision()))

    _install(monkeypatch, handle)
    monkeypatch.setenv("MUSE_API_KEY", "mock-muse")
    args = _args(synthetic_video, tmp_path) + ["--a-plus", "--max-frames", "4"]
    if case == "low_budget":
        args += ["--max-cost-usd", "0.05"]
    ok = case in ("ok", "no_onset", "retry")
    assert main(args) == (0 if ok else 2)
    assert len(muse) == (0 if case == "low_budget" else 2 if case in ("bad_id", "retry") else 1)
    assert len(astra) == (3 if ok else 0)
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["architecture"] == "a_plus"
    assert settings["status"] == ("completed" if ok else "stopped")
    assert settings["known_estimated_cost_usd"] == pytest.approx(.00675 * len(muse) + .1 * len(astra))
    if ok:
        record = json.loads((tmp_path / "preparation/plan.json").read_text())["clips"][0]
        assert record["frame_count"] == 60
        assert (record["event_s"] is None) == (case == "no_onset")
        assert "Footage quality" in (tmp_path / "report.md").read_text()
        with Image.open(tmp_path / "frames/f001.jpg") as frame:
            assert max(frame.getpixel((25, 20))) < 10


def test_a_plus_keeps_late_reaction_and_removes_audio(tmp_path):
    video = tmp_path / "original.mp4"
    run_command(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=2",
                 "-f", "lavfi", "-i", "anullsrc", "-t", "60", "-metadata", "title=hidden", str(video)])
    from injury_analysis.models.native_plus import Selection, _encode

    source = VideoLibrary(RunConfig(video_path=video, output_dir=tmp_path, mock=True,
                                    clips=[ClipSpec(video_path=video, label="side")]))
    source.respond(_read(start_seconds=0, end_seconds=60, frames=dict(fps=1)))
    item = Selection(anchor="f016", event_visible=True, reaction_visible=True, last_reaction="f046",
                     obstructed=False, masks=[], unsafe_caption=False)
    path = tmp_path / "prepared.mp4"
    record = _encode(source, "angle1", item, path)
    assert record["source_start_s"] == 5 and record["source_last_s"] == 47
    metadata = run_command(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    streams = json.loads(metadata)["streams"]
    assert [s["codec_type"] for s in streams] == ["video"]
    assert int(streams[0]["nb_frames"]) == 85 and "hidden" not in metadata


def test_a_plus_separate_clocks_and_unchanged_astra_prompts(tmp_path, synthetic_video):
    args = ["native-video", "--mock", "--video", str(synthetic_video), "--label", "play",
            "--video", str(synthetic_video), "--label", "later-walk"]
    for name, option in [("a", []), ("plus", ["--a-plus"])]:
        assert main(args + option + ["--output", str(tmp_path / name)]) == 0
    plus = tmp_path / "plus"
    clips = json.loads((plus / "preparation/plan.json").read_text())["clips"]
    assert [v["label"] for v in clips] == ["play", "later-walk"]
    assert [v["selection"]["anchor"] for v in clips] == ["f011", "f031"]
    assert all(v["source_start_s"] == 0 and v["frame_count"] == 60 for v in clips)
    assert not (plus / "usage.jsonl").exists()
    for filename in ["native_prompt.txt", "judge_prompt.txt"]:
        assert (plus / filename).read_text() == (tmp_path / "a" / filename).read_text()


@pytest.mark.parametrize("mode", ["ok", "unsafe", "low_budget", "judge_retry", "structured", "structured_retry"])
def test_astra_preparation_and_separate_efforts(monkeypatch, tmp_path, synthetic_video, mode):
    stages = []
    structured = mode.startswith("structured")
    retry = mode.endswith("_retry")

    def handle(request):
        assert request.url.host == "api.openai.com"
        body = json.loads(request.content)
        stage = body["text"]["format"]["name"]
        assert body["reasoning"]["effort"] == {
            "astra_preparation": "medium", "native_evidence": "high", "native_judge": "xhigh",
        }[stage]
        if stage == "native_judge":
            assert body["instructions"] == (STRUCTURED_JUDGE if structured else JUDGE)
            assert ("Compare every pair" in body["instructions"]) == structured
        else:
            assert "Compare every pair" not in body["instructions"]
        if stage == "astra_preparation":
            assert body["tools"][0]["type"] == "video_read"
            assert "40 frames total" in body["input"][0]["content"][-1]["text"]
        else:
            assert "private-prep" not in request.content.decode()
            assert "unsafe_caption" not in request.content.decode()
        if request.url.path.endswith("/input_tokens"):
            assert stage == "native_judge"
            return httpx2.Response(200, json={"input_tokens": 7000})
        stages.append(stage)
        if stage == "astra_preparation":
            if stages.count(stage) == 1:
                return _reply([_read(call="private-prep")])
            selection = dict(anchor="f002", event_visible=True, reaction_visible=True, last_reaction="f004",
                             obstructed=True, unsafe_caption=mode == "unsafe", masks=[])
            return _reply(_answer(dict(selections=[selection])))
        if stage == "native_evidence":
            if stages.count(stage) == 1:
                assert len(body["input"]) == 1
                return _reply([_read()])
            return _reply(_answer(dict(findings=[dict(claim="The heel lowers.", verdict="directly_supported",
                rationale="The foot stays down.", frame_ids=["f001", "f002"])], limitations=[])))
        decision = _decision()
        if retry and stages.count(stage) == 1:
            decision["location"]["frame_ids"] = ["f999"]
        return _reply(_answer(decision))

    _install(monkeypatch, handle)
    args = _args(synthetic_video, tmp_path) + ["--a-plus", "--preparation-effort", "medium",
                                              "--judge-effort", "xhigh", "--max-frames", "4"]
    if structured:
        args.append("--structured-judge")
    if mode == "low_budget":
        args += ["--max-cost-usd", "0.90"]
    assert main(args) == (2 if mode in ("unsafe", "low_budget") else 0)
    config = json.loads((tmp_path / "run_config.json").read_text())
    assert config["judge_prompt_version"] == ("v2" if structured else "v1")
    assert config["preparation_model"] == ASTRA_MODEL
    assert config["preparation_effort"] == "medium" and config["judge_effort"] == "xhigh"
    assert config["known_estimated_cost_usd"] == pytest.approx(0.10 * len(stages))
    if mode == "low_budget":
        assert not stages
    elif mode == "unsafe":
        assert stages == ["astra_preparation"] * 2
    else:
        rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
        assert [r["effort"] for r in rows] == ["medium"] * 2 + ["high"] * 2 + ["xhigh"] * (2 if retry else 1)
        assert [r["images"] for r in rows[:4]] == [0, 4, 0, 4]


@pytest.mark.parametrize("flags", [
    ["--structured-judge"],
    ["--preparation-effort", "medium"],
    ["--muse-investigator", "--preparation-effort", "medium"],
    ["--combined", "--judge-effort", "xhigh"],
])
def test_reject_effort_without_matching_stage(tmp_path, synthetic_video, flags):
    assert main(_args(synthetic_video, tmp_path) + ["--mock", *flags]) == 2
    assert not (tmp_path / "run_config.json").exists()


def test_astra_preparation_offline(tmp_path, synthetic_video):
    args = _args(synthetic_video, tmp_path) + ["--mock", "--a-plus", "--preparation-effort", "medium",
                                              "--judge-effort", "xhigh"]
    assert main(args) == 0
    assert "STAGE: astra_preparation" in (tmp_path / "preparation/prompt-1.txt").read_text()
    assert "Judge effort xhigh" in (tmp_path / "details.md").read_text()
    assert not (tmp_path / "usage.jsonl").exists()
