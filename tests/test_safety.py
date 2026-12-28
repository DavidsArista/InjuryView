import json
import sys
from types import SimpleNamespace

import pytest

from injury_analysis.cli import main
from injury_analysis.config import RunConfig
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.muse_adapter import _json_payload
from injury_analysis.pipeline import run_pipeline
from injury_analysis.video import ffmpeg, metadata


@pytest.mark.parametrize("folder", ["frames", "contact_sheets", "second_look", "stage_sheets/candidate", "prompts"])
def test_analyze_refuses_unowned_output(tmp_path, synthetic_video, folder):
    sentinel = tmp_path / folder / "sentinel.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep me")
    args = ["analyze", "--mock", "--video", str(synthetic_video), "--output", str(tmp_path)]
    assert main(args) == 2
    assert main([*args, "--resume"]) == 2
    assert sentinel.read_text() == "keep me"
    assert not (tmp_path / "run_config.json").exists()


def test_resume_rebuild_preserves_unrelated_files(tmp_path, synthetic_video):
    args = ["analyze", "--mock", "--video", str(synthetic_video), "--output", str(tmp_path), "--second-look"]
    assert main(args) == 0
    files = [tmp_path / folder / "sentinel.txt" for folder in ("contact_sheets", "second_look", "frames")]
    for path in files:
        path.write_text("keep me")
    assert main([*args, "--resume", "--frames-per-sheet", "2"]) == 0
    assert all(path.read_text() == "keep me" for path in files)


def test_missing_duration_still_enforces_limit(tmp_path, synthetic_video):
    live = tmp_path / "live.mkv"
    ffmpeg.run_command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(synthetic_video),
            "-c:v",
            "copy",
            "-an",
            "-live",
            "1",
            "-f",
            "matroska",
            str(live),
        ]
    )
    probe = metadata._ffprobe_json(
        ["ffprobe", "-v", "error", "-show_entries", "stream=duration:format=duration", "-of", "json", str(live)]
    )
    assert not probe["format"].get("duration") and not probe["streams"][0].get("duration")
    with pytest.raises(InjuryAnalysisError, match="exceeds the limit"):
        metadata.inspect_video(live, max_duration_s=1.99)
    info, frames = metadata.inspect_video(live)
    assert info.duration_s == pytest.approx(2, abs=0.002)
    assert info.duration_s > frames[-1].time_s
    out = tmp_path / "refused"
    assert (
        main(
            [
                "native-video",
                "--adaptive-finder",
                "--mock",
                "--video",
                str(live),
                "--output",
                str(out),
                "--max-duration",
                "1",
            ]
        )
        == 2
    )
    assert not (out / "report.md").exists()


@pytest.mark.parametrize("limit", ["MAX_SOURCE_FRAMES", "MAX_VIDEO_BYTES", "MAX_PIXELS"])
def test_reject_resource_overflow(synthetic_video, monkeypatch, limit):
    monkeypatch.setattr(metadata, limit, 1)
    with pytest.raises(InjuryAnalysisError, match="limit"):
        metadata.inspect_video(synthetic_video)


def test_subprocess_timeout_and_output_limit(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(ffmpeg, "COMMAND_TIMEOUT_S", 0.2)
        with pytest.raises(InjuryAnalysisError, match="timed out"):
            ffmpeg.run_command([sys.executable, "-c", "import time; time.sleep(10)"])
    monkeypatch.setattr(ffmpeg, "MAX_OUTPUT_BYTES", 100)
    with pytest.raises(InjuryAnalysisError, match="output limit"):
        ffmpeg.run_command([sys.executable, "-c", "print('x'*500000)"])


def test_adapter_failure_body_is_absent_from_both_logs(tmp_path, synthetic_video):
    class Broken:
        def complete(self, request):
            raise RuntimeError("secret-payload")

    with pytest.raises(RuntimeError):
        run_pipeline(RunConfig(video_path=synthetic_video, output_dir=tmp_path, mock=True), Broken())
    for filename in ("usage.jsonl", "invocations.jsonl"):
        recorded = (tmp_path / filename).read_text()
        assert "secret-payload" not in recorded
        assert json.loads(recorded)["error"] == "RuntimeError"


def test_provider_error_is_sanitized_at_cli(tmp_path, synthetic_video, monkeypatch, capsys):
    from openai import OpenAIError

    def fail(self, request):
        raise OpenAIError("secret-payload")

    monkeypatch.setattr("injury_analysis.pipeline.MockModelAdapter.complete", fail)
    assert main(["analyze", "--mock", "--video", str(synthetic_video), "--output", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert "OpenAIError" in captured.err and "secret-payload" not in captured.err + captured.out
    assert "secret-payload" not in (tmp_path / "usage.jsonl").read_text()


def test_malformed_response_is_not_echoed():
    choice = SimpleNamespace(message=SimpleNamespace(content="secret-payload"), finish_reason="stop")
    with pytest.raises(InjuryAnalysisError) as error:
        _json_payload(SimpleNamespace(choices=[choice]), "observer")
    assert "secret-payload" not in str(error.value)
