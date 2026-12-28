import json

import httpx2
import pytest
from openai import OpenAI
from pydantic import ValidationError

from injury_analysis.cli import main
from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.constants import ASTRA_MODEL, DEFAULT_MUSE_MODEL
from injury_analysis.errors import InjuryAnalysisError, RunStopped
from injury_analysis.evaluation import AnnotationSet, score_run
from injury_analysis.models.mock_adapter import (
    BLIND_PASS_MARKER,
    CANDIDATE_MARKER,
    SECOND_LOOK_MARKER,
    MockModelAdapter,
)
from injury_analysis.models.model_adapter import ModelRequest, complete_with_retry
from injury_analysis.models.pro import ProRouter, _cost
from injury_analysis.models.schemas import EvidenceReview, FinalVerdict, Investigation, RankedPattern
from injury_analysis.models.validation import validate_review, validate_verdict
from injury_analysis.pipeline import run_pipeline
from injury_analysis.provenance import file_sha256
from injury_analysis.video.frames import FrameManifest


def _config(video, directory, **kwargs):
    return RunConfig(video_path=video, output_dir=directory, pro=True, mock=True, **kwargs)


class Investigate(MockModelAdapter):
    def complete(self, request):
        result = super().complete(request)
        if request.stage == "evidence_judge":
            result.request = Investigation(
                anchor_frame_id="f001", reason="Earlier plant?", lower_body_box=None
            )
        if request.stage == "investigation" and "Rounds remaining: 1" in request.user_text:
            result.request = Investigation(
                anchor_frame_id="f002", reason="What changed?", lower_body_box=None
            )
        if request.stage == "final_verdict":
            result.ranking.insert(
                0,
                RankedPattern(
                    category="other_visible_pattern",
                    name="New movement",
                    confidence="low",
                    support="Fixture support",
                    contrary_evidence="Obscured",
                    frame_ids=result.ranking[0].frame_ids,
                ),
            )
        return result


def test_two_reviews_reach_verdict_and_scoring(synthetic_video, tmp_path):
    adapter = Investigate()
    run_pipeline(_config(synthetic_video, tmp_path, review_max_frames=6), adapter)
    assert [c.stage for c in adapter.calls] == [
        "observer",
        "blind_reanalysis",
        "second_look",
        "candidate",
        "evidence_judge",
        "investigation",
        "investigation",
        "final_verdict",
    ]
    _, blind, close, candidate, evidence, first, second, final = adapter.calls
    assert CANDIDATE_MARKER not in blind.user_text
    assert SECOND_LOOK_MARKER in candidate.user_text
    assert BLIND_PASS_MARKER in evidence.user_text
    assert SECOND_LOOK_MARKER in evidence.user_text
    assert all(CANDIDATE_MARKER not in c.user_text for c in (evidence, first, second))
    assert CANDIDATE_MARKER in final.user_text
    assert "Earlier plant?" in first.user_text
    assert len(first.manifest.frames) <= 6
    assert set(first.manifest.by_id()).isdisjoint(second.manifest.by_id())
    for request in [close, first, second]:
        assert set(request.manifest.by_id()) <= set(final.manifest.by_id())
        assert all(image in final.images and image.path.is_file() for image in request.images)
    assert all(i in evidence.images for i in close.images)
    assert all(i in candidate.images for i in close.images)
    assert len(evidence.images) < len(final.images)
    for request in adapter.calls:
        assert synthetic_video.name not in request.user_text
    judge = json.loads((tmp_path / "judge_report.json").read_text())
    assert judge["ranking_decision"] == "change"
    assert len(judge["claim_assessments"]) == 3
    report = (tmp_path / "report.md").read_text().split("## 8. Final verdict")[1]
    assert "1. **New movement**" in report
    assert "leading candidate in the submitted ranking" not in report
    labels = AnnotationSet.model_validate(
        {
            "events": [
                {
                    "event_id": "play",
                    "annotator": "a",
                    "mechanism": "other_visible_pattern",
                    "angles": [{"video_sha256": file_sha256(synthetic_video)}],
                }
            ]
        }
    )
    assert score_run(tmp_path, labels)[1][0].mechanism_correct


def test_judges_only_and_refuse_changed_evidence(synthetic_video, tmp_path):
    args = ["analyze", "--video", str(synthetic_video), "--output", str(tmp_path), "--mock", "--pro"]
    assert main(args) == 0
    assert main(args + ["--judges-only"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert [row["stage"] for row in rows] == ["evidence_judge", "final_verdict"]
    assert main(args + ["--judges-only", "--subject", "Other player"]) == 2
    (tmp_path / "candidate_report.json").write_text("{}")
    assert main(args + ["--judges-only"]) == 2
    assert (tmp_path / "report.md").is_file()


def test_multi_angle_check_and_investigation_cap(synthetic_video, tmp_path):
    clips = [ClipSpec(video_path=synthetic_video, label=name) for name in ["front", "back"]]
    adapter = Investigate()
    run_pipeline(_config(synthetic_video, tmp_path, clips=clips, max_investigations=1), adapter)
    assert sum(c.stage == "investigation" for c in adapter.calls) == 1
    request = adapter.calls[-2]
    assert {f.clip_id for f in request.manifest.frames} == {"front"}
    final = adapter.calls[-1]
    review = EvidenceReview.model_validate(
        json.loads((tmp_path / "evidence_reviews.json").read_text())[0]["review"]
    )
    assert validate_review(review, final.manifest, set())
    review.request = None
    review.findings[0].frame_ids = ["f001", final.manifest.frames[15].frame_id]
    assert any("more than one angle" in e for e in validate_review(review, final.manifest, set()))
    review.findings[0].frame_ids = ["r999"]
    assert validate_review(review, final.manifest, set())
    verdict = FinalVerdict.model_validate(
        json.loads((tmp_path / "judge_report.json").read_text())["final_verdict"]
    )
    verdict.ranking[0].frame_ids = ["r999"]
    assert validate_verdict(verdict, final.manifest)
    verdict.ranking[0].frame_ids = ["f001"]
    verdict.rationale = "Confirmed tear."
    assert validate_verdict(verdict, final.manifest)


def test_no_request_when_rounds_exhausted(synthetic_video, tmp_path):
    adapter = Investigate()
    with pytest.raises(InjuryAnalysisError, match="eligible anchor"):
        run_pipeline(_config(synthetic_video, tmp_path, max_investigations=0), adapter)
    assert not (tmp_path / "judge_report.json").exists()
    assert [c.stage for c in adapter.calls].count("evidence_judge") == 2
    assert not any(c.stage == "investigation" for c in adapter.calls)
    # Recovery from a failed judge must not repeat Muse stages.
    result = run_pipeline(_config(synthetic_video, tmp_path, judges_only=True))
    assert [c.stage for c in result.adapter.calls] == ["evidence_judge", "final_verdict"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_cost_usd": 0},
        {"max_cost_usd": float("nan")},
        {"max_investigations": 3},
        {"provider": "openai"},
        {"model_name": "unpriced"},
    ],
)
def test_pro_settings_reject_invalid_options(tmp_path, overrides):
    with pytest.raises(ValidationError):
        _config(tmp_path / "video", tmp_path, **overrides)


def _client(handler):
    return OpenAI(
        api_key="fixture",
        base_url="https://example.invalid/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )


@pytest.mark.parametrize("light", [False, True])
def test_offline_sdk_payloads_and_accounting(tmp_path, synthetic_video, light):
    # Build deterministic provider replies using the same fixture requests as the pipeline.
    mock = MockModelAdapter()
    run_pipeline(_config(synthetic_video, tmp_path / "mock"), mock)
    replies = iter([(c.stage, MockModelAdapter().complete(c).model_dump_json()) for c in mock.calls])
    calls = []

    def handle(req):
        body = json.loads(req.content)
        if req.url.path.endswith("/input_tokens"):
            return httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 2000})
        stage, reply = next(replies)
        calls.append(stage)
        if req.url.path.endswith("chat/completions"):
            assert body["model"] == DEFAULT_MUSE_MODEL and stage in {
                "observer",
                "blind_reanalysis",
                "candidate",
                "second_look",
            }
            return httpx2.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2000, "completion_tokens": 1000},
                },
            )
        assert req.url.path == "/v1/responses"
        assert body["model"] == ASTRA_MODEL
        expected = "xhigh" if stage == "final_verdict" else "high"
        assert body["reasoning"]["effort"] == ("low" if light else expected)
        assert body["input"][0]["content"][1]["detail"] == "high"
        assert body["store"] is False
        assert body["text"]["format"]["strict"]
        assert body["input"][0]["content"][1]["type"] == "input_image"
        assert body["input"][0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,")
        return httpx2.Response(
            200,
            json={
                "id": "r_test",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": reply, "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 2000, "output_tokens": 1000, "total_tokens": 3000},
            },
        )

    from injury_analysis.models.muse_adapter import MuseAdapter

    router = ProRouter(5, muse=MuseAdapter(DEFAULT_MUSE_MODEL, client=_client(handle)), astra=_client(handle))
    directory = tmp_path / "offline"
    run_pipeline(RunConfig(video_path=synthetic_video, output_dir=directory, pro=True, light=light), router)
    assert calls == [c.stage for c in mock.calls]
    rows = [json.loads(row) for row in (directory / "usage.jsonl").read_text().splitlines()]
    assert [row["provider"] for row in rows] == ["muse"] * 4 + ["openai"] * 2
    assert [row["effort"] for row in rows[-2:]] == (["low", "low"] if light else ["high", "xhigh"])
    assert router.spent == pytest.approx(4 * 0.00675 + 2 * 0.06)
    assert sum(row["estimated_cost_usd"] for row in rows) == pytest.approx(router.spent)
    assert _cost(ASTRA_MODEL, 300000, 1000) == pytest.approx(6.06)


def test_budget_refuses_generation_without_retry(tmp_path):
    calls = []

    def handle(req):
        calls.append(req.url.path)
        return httpx2.Response(200, json={"input_tokens": 50000})

    router = ProRouter(2, muse=None, astra=_client(handle))
    req = ModelRequest(
        "evidence_judge",
        "fixture",
        "fixture",
        [],
        EvidenceReview,
        FrameManifest(broad_fps=4, focused_fps=8, frames=[]),
    )
    with pytest.raises(RunStopped, match="budget"):
        complete_with_retry(router, req, lambda _: [])
    assert calls == ["/v1/responses/input_tokens"]
    assert router.spent == 0


def test_charged_invalid_response_consumes_retry_budget():
    calls = []

    def handle(req):
        calls.append(req.url.path)
        if req.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"input_tokens": 1000})
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "status": "incomplete",
                "output": [],
                "usage": {"input_tokens": 1000, "output_tokens": 16000, "total_tokens": 17000},
            },
        )

    router = ProRouter(2, muse=None, astra=_client(handle))
    req = ModelRequest(
        "evidence_judge",
        "fixture",
        "fixture",
        [],
        EvidenceReview,
        FrameManifest(broad_fps=4, focused_fps=8, frames=[]),
    )
    with pytest.raises(RunStopped, match="budget"):
        complete_with_retry(router, req, lambda _: [])
    assert calls == ["/v1/responses/input_tokens", "/v1/responses"]
    assert router.spent == pytest.approx(0.65)


@pytest.mark.parametrize("code", [401, 429, 503])
def test_provider_failure_stops_without_logging_body(code):
    calls = []

    def handle(req):
        calls.append(req.url.path)
        return httpx2.Response(code, json={"error": {"message": "secret-payload"}})

    router = ProRouter(5, muse=None, astra=_client(handle))
    req = ModelRequest(
        "evidence_judge",
        "fixture",
        "fixture",
        [],
        EvidenceReview,
        FrameManifest(broad_fps=4, focused_fps=8, frames=[]),
    )
    with pytest.raises(RunStopped, match=str(code)) as error:
        complete_with_retry(router, req, lambda _: [])
    assert len(calls) == 1
    assert "secret-payload" not in str(error.value)


def test_pro_missing_keys_and_budget_fail_before_inference(synthetic_video, tmp_path, monkeypatch):
    args = ["analyze", "--pro", "--video", str(synthetic_video), "--output", str(tmp_path)]
    assert main(args) == 2
    monkeypatch.setenv("OPENAI_API_KEY", "fake-astra")
    monkeypatch.setenv("MODEL_API_KEY", "fake-muse")
    assert main(args + ["--resume", "--max-cost-usd", "0.001"]) == 2
    record = json.loads((tmp_path / "invocations.jsonl").read_text().splitlines()[-1])
    assert record["usage"]["model_calls"] == 0
    assert record["usage"]["estimated_cost_usd"] == 0
    assert "fake-" not in json.dumps(record)
    assert "budget" in record["error"]


def test_no_usage_stops_instead_of_retrying():
    def handle(req):
        if req.url.path.endswith("input_tokens"):
            return httpx2.Response(200, json={"input_tokens": 1000})
        return httpx2.Response(200, json={"id": "test", "status": "completed", "output": []})

    router = ProRouter(5, muse=None, astra=_client(handle))
    req = ModelRequest(
        "evidence_judge",
        "fixture",
        "fixture",
        [],
        EvidenceReview,
        FrameManifest(broad_fps=4, focused_fps=8, frames=[]),
    )
    with pytest.raises(RunStopped, match="token counts"):
        complete_with_retry(router, req, lambda _: [])


def test_light_cli_can_upgrade_without_repeating_muse(synthetic_video, tmp_path):
    args = ["analyze", "--mock", "--video", str(synthetic_video), "--output", str(tmp_path)]
    assert main(args + ["--light"]) == 0
    config = json.loads((tmp_path / "run_config.json").read_text())
    assert config["pro"] and config["light"] and config["max_investigations"] == 0
    assert json.loads((tmp_path / "evidence_reviews.json").read_text())[0]["effort"] == "low"
    original = (tmp_path / "candidate_report.json").read_bytes()
    assert main(args + ["--pro", "--judges-only"]) == 0
    assert (tmp_path / "candidate_report.json").read_bytes() == original
    assert json.loads((tmp_path / "evidence_reviews.json").read_text())[0]["effort"] == "high"
    rows = [json.loads(row) for row in (tmp_path / "usage.jsonl").read_text().splitlines()]
    assert [row["stage"] for row in rows] == ["evidence_judge", "final_verdict"]
