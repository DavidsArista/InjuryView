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
from injury_analysis.models.native import _fixture, _parse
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


def _install(monkeypatch, handler):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return OpenAI(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))

    monkeypatch.setattr("injury_analysis.models.native.OpenAI", client)


@pytest.mark.parametrize("correct", [False, True])
def test_native_sdk_round_trip(monkeypatch, synthetic_video, tmp_path, correct):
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
        finding = dict(claim="The subject is obscured.", verdict="not_visible",
                       rationale="Camera angle.", frame_ids=["f005", "f012"])
        ranked = dict(category="insufficient_visual_evidence", name="Unclear", confidence="high",
                      support="Movement obscured.", contrary_evidence="Limited angle.", frame_ids=["f001"])
        result = dict(findings=[finding], limitations=[], final_verdict=dict(
            ranking=[ranked], rationale="No clear movement.", rejected_assumptions=[],
            unresolved_questions=[], evidence_needed=["A clear view."]))
        if correct and len(bodies) == 3:
            ranked["support"] = "Definitely obscured."
        return _reply([{"type": "message", "content": [{"type": "output_text", "text": json.dumps(result)}]}])

    _install(monkeypatch, handle)
    assert main(_args(synthetic_video, tmp_path)) == 0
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
    report = (tmp_path / "report.md").read_text()
    assert "Inconclusive verdict" in report and "(frames/f012.jpg)" in report
    assert "What limits confidence" in report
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
    assert "Offline fixture" in result and "### side" in result and "### front" in result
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
    for edit in ("skipped", "unknown", "crossed", "diagnosis"):
        changed = json.loads(json.dumps(data))
        if edit == "skipped":
            changed["findings"].pop()
        elif edit == "unknown":
            changed["final_verdict"]["ranking"][0]["frame_ids"] = ["f999"]
        elif edit == "crossed":
            changed["findings"][0]["frame_ids"] = ["f001", "f005"]
        else:
            changed["final_verdict"]["rationale"] = "A confirmed tear."
        output[0]["content"][0]["text"] = json.dumps(changed)
        with pytest.raises(RunStopped):
            _parse(output, library)


@pytest.mark.parametrize("mode", ["initial_budget", "shared_budget", "missing_usage", "transport", "turn_limit"])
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
    limit = {"initial_budget": "0.01", "shared_budget": "0.50"}.get(mode, "5")
    assert main(_args(synthetic_video, tmp_path) + ["--max-cost-usd", limit]) == 2
    assert len(calls) == {"initial_budget": 0, "turn_limit": 8}.get(mode, 1)
    assert "do-not-log-this" not in capsys.readouterr().err
    settings = json.loads((tmp_path / "run_config.json").read_text())
    assert settings["status"] == "stopped"
    assert not (tmp_path / "report.md").exists()
