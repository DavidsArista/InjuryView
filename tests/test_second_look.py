"""Full-resolution second look: window planning, crops, isolation, artifacts, and scoring."""

import json

import pytest
from PIL import Image

from injury_analysis.config import ClipSpec, RunConfig
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.evaluation import AngleLabel, AnnotationSet, score_run
from injury_analysis.models.mock_adapter import (
    BLIND_PASS_MARKER,
    CANDIDATE_MARKER,
    FIRST_PASS_MARKER,
    SECOND_LOOK_MARKER,
    MockModelAdapter,
)
from injury_analysis.models.schemas import (
    BodySide,
    Confidence,
    ContactStatus,
    LowerBodyBox,
    Observation,
    ObserverReport,
    Phase,
    ReviewWindow,
    SecondLookArtifact,
    StatementKind,
)
from injury_analysis.models.validation import validate_observer
from injury_analysis.pipeline import run_pipeline
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.isolation import assert_safe_prompt
from injury_analysis.stages.second_look import context_frames, plan_windows, select_window_frames
from injury_analysis.video.crops import build_crop_sheets, padded_box, pixel_box
from injury_analysis.video.frames import FrameManifest, FrameRecord
from injury_analysis.video.metadata import ProbedFrame, inspect_video


def _frame(frame_id, angle, time_s):
    return FrameRecord(
        frame_id=frame_id,
        source_frame_index=0,
        pts_s=time_s,
        time_s=time_s,
        path=f"frames/{frame_id}.jpg",
        width=100,
        height=50,
        sampling="broad",
        clip_id=angle,
    )


def _two_angle_manifest():
    from injury_analysis.video.frames import ClipRecord

    clips = [
        ClipRecord(clip_id=angle, duration_s=3.0, frame_rate=30.0, width=100, height=50)
        for angle in ("back", "front")
    ]
    frames = [
        _frame("f001", "back", 0.0),
        _frame("f002", "back", 1.0),
        _frame("f003", "back", 1.25),
        _frame("f004", "back", 2.9),
        _frame("f005", "front", 0.0),
        _frame("f006", "front", 0.5),
        _frame("f007", "front", 2.0),
    ]
    return FrameManifest(broad_fps=4, focused_fps=8, frames=frames, clips=clips)


def _observation(observation_id, frames, phase=Phase.ONSET, player="QB 8"):
    return Observation(
        observation_id=observation_id,
        start_time_s=0,
        end_time_s=0,
        phase=phase,
        player=player,
        body_region="legs",
        body_side=BodySide.UNCLEAR,
        visible_movement="The player lowers.",
        contact_status=ContactStatus.UNCLEAR,
        supporting_frame_ids=frames,
        confidence=Confidence.LOW,
        statement_kind=StatementKind.INFERRED,
    )


def _report(observations, windows=()):
    return ObserverReport(summary="Fixture.", observations=observations, review_windows=list(windows))


BOUNDS = {"back": (0.0, 2.95), "front": (0.0, 2.1)}


# --- crop geometry -------------------------------------------------------------------------


def test_padded_box_grows_most_toward_the_feet_and_stays_in_frame():
    # The box from the first live run: it sat on a lineman's torso and missed the feet.
    box = padded_box(LowerBodyBox(x_min=0.62, y_min=0.48, x_max=0.77, y_max=0.72))
    assert (box.x_min, box.x_max) == pytest.approx((0.545, 0.845))
    assert (box.y_min, box.y_max) == pytest.approx((0.42, 0.90))

    # A box at the corner is shifted inward, not cut off.
    corner = padded_box(LowerBodyBox(x_min=0.9, y_min=0.85, x_max=1.0, y_max=1.0))
    assert 0 <= corner.x_min < corner.x_max <= 1 and 0 <= corner.y_min < corner.y_max <= 1
    assert corner.x_max == pytest.approx(1.0) and corner.y_max == pytest.approx(1.0)
    assert corner.x_max - corner.x_min == pytest.approx(0.3)
    assert corner.y_max - corner.y_min == pytest.approx(0.45)

    # A tiny or mislocated box still yields a crop with context.
    tiny = padded_box(LowerBodyBox(x_min=0.5, y_min=0.5, x_max=0.51, y_max=0.51))
    assert tiny.x_max - tiny.x_min >= 0.3 - 1e-9 and tiny.y_max - tiny.y_min >= 0.45 - 1e-9

    # A box that is already most of the frame becomes the whole frame.
    whole = padded_box(LowerBodyBox(x_min=0.11, y_min=0.14, x_max=0.92, y_max=0.89))
    assert (whole.x_min, whole.y_min, whole.x_max, whole.y_max) == pytest.approx((0, 0, 1, 1))

    assert padded_box(None) is None


@pytest.mark.parametrize(
    "box",
    [
        None,
        LowerBodyBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
        LowerBodyBox(x_min=0.999, y_min=0.999, x_max=1.0, y_max=1.0),
        LowerBodyBox(x_min=0.1234, y_min=0.5678, x_max=0.4321, y_max=0.9999),
    ],
)
def test_pixel_box_is_inside_the_image_and_never_empty(box):
    left, top, right, bottom = pixel_box(box, 1956, 1096)
    assert 0 <= left < right <= 1956
    assert 0 <= top < bottom <= 1096


def test_box_must_be_ordered():
    with pytest.raises(ValueError):
        LowerBodyBox(x_min=0.6, y_min=0.2, x_max=0.4, y_max=0.8)


def test_crop_sheets_keep_source_pixels(tmp_path):
    (tmp_path / "frames").mkdir()
    frames = []
    for index in range(5):
        frame = _frame(f"r{index + 1:03d}", "back", index / 30)
        Image.new("RGB", (1000, 500), (index * 40, 10, 10)).save(tmp_path / frame.path)
        frames.append(frame)
    box = LowerBodyBox(x_min=0.2, y_min=0.2, x_max=0.5, y_max=0.8)
    sheets = build_crop_sheets(frames, tmp_path, box, directory="sheets", sheet_prefix="back_crop")
    assert [frame_id for sheet in sheets for frame_id in sheet.frame_ids] == [frame.frame_id for frame in frames]
    with Image.open(tmp_path / sheets[0].path) as sheet:
        # 300x300 crop tiles at source scale, three to a row.
        assert sheet.width >= 3 * 300
        assert max(sheet.size) <= 1600


# --- window planning -----------------------------------------------------------------------


def test_nominated_windows_are_padded_clamped_and_kept_per_angle():
    manifest = _two_angle_manifest()
    report = _report(
        [_observation("o1", ["f003"])],
        windows=[
            ReviewWindow(anchor_frame_id="f003", frame_ids=["f002", "f003"], reason="plant"),
            ReviewWindow(anchor_frame_id="f004", frame_ids=["f004"], reason="second choice, ignored"),
            ReviewWindow(
                anchor_frame_id="f005",
                frame_ids=["f005", "f006"],
                lower_body_box=LowerBodyBox(x_min=0.1, y_min=0.1, x_max=0.9, y_max=0.9),
                reason="push-off",
            ),
        ],
    )
    plans, skipped = plan_windows(report, manifest, BOUNDS, subject="QB 8")
    assert skipped == []
    back, front = plans
    assert (back.clip_id, back.source, back.anchor_frame_id) == ("back", "nominated", "f003")
    assert back.start_s == pytest.approx(0.4) and back.end_s == pytest.approx(1.55)
    # The front window starts at its first frame, so it is clamped at the clip start.
    assert (front.clip_id, front.anchor_frame_id) == ("front", "f005")
    assert front.start_s == pytest.approx(0.0) and front.end_s == pytest.approx(0.8)
    assert front.box is not None and back.box is None


def test_onset_fallback_reaches_back_for_the_plant_and_skips_angles_without_either():
    manifest = _two_angle_manifest()
    report = _report(
        [
            _observation("o0", ["f002"], player="Defender 66"),  # not the subject
            _observation("o1", ["f003", "f004"]),
            _observation("o2", ["f006"], phase=Phase.BEFORE),
        ]
    )
    plans, skipped = plan_windows(report, manifest, BOUNDS, subject="QB 8")
    assert len(plans) == 1
    plan = plans[0]
    assert (plan.clip_id, plan.source, plan.anchor_frame_id) == ("back", "onset_fallback", "f003")
    assert plan.start_s == pytest.approx(1.25 - 0.6)
    assert plan.end_s == pytest.approx(2.95)  # 2.9 + 0.3, clamped to the last frame
    assert skipped == ["front: no nominated window and no onset observation"]


def _probed(count, fps=30.0):
    return [ProbedFrame(index=i, pts_s=i / fps, time_s=i / fps, width=10, height=10) for i in range(count)]


def test_window_frames_are_every_source_frame_in_range():
    chosen, trimmed = select_window_frames(_probed(90), 1.0, 1.5, 1.2, max_frames=36)
    assert [frame.index for frame in chosen] == list(range(30, 46))
    assert trimmed == 0


def test_frame_cap_keeps_a_consecutive_block_mostly_before_the_anchor():
    chosen, trimmed = select_window_frames(_probed(90), 0.0, 2.9, 2.0, max_frames=12)
    indexes = [frame.index for frame in chosen]
    assert trimmed == 88 - 12  # 0.0-2.9 s holds frames 0-87
    # Anchor is frame 60: three frames after it (a quarter of the cap), eight before it.
    assert indexes == list(range(52, 64))

    # Near the window start, the block starts at the first frame and still holds the anchor.
    chosen, _ = select_window_frames(_probed(90), 0.0, 2.9, 0.1, max_frames=12)
    assert [frame.index for frame in chosen] == list(range(0, 12))
    # Near the end, the block ends at the last frame in the window.
    chosen, _ = select_window_frames(_probed(90), 0.0, 2.9, 2.9, max_frames=12)
    assert [frame.index for frame in chosen] == list(range(76, 88))


def test_empty_window_falls_back_to_the_nearest_frame():
    chosen, trimmed = select_window_frames(_probed(10, fps=2.0), 1.1, 1.2, 1.15, max_frames=5)
    assert [frame.index for frame in chosen] == [2]
    assert trimmed == 0
    with pytest.raises(InjuryAnalysisError):
        select_window_frames(_probed(10), 0, 1, 0.5, max_frames=0)


def test_context_frames_are_first_anchor_last_without_repeats():
    frames = [_frame(f"r{i:03d}", "back", i / 30) for i in range(1, 11)]
    assert [frame.frame_id for frame in context_frames(frames, 5 / 30)] == ["r001", "r005", "r010"]
    assert [frame.frame_id for frame in context_frames(frames[:1], 0)] == ["r001"]


# --- validation and isolation --------------------------------------------------------------


def test_review_windows_are_validated_against_the_manifest():
    manifest = _two_angle_manifest()
    good = _report([_observation("o1", ["f003"])], [ReviewWindow(anchor_frame_id="f003", frame_ids=["f002"], reason="plant")])
    assert validate_observer(good, manifest) == []

    unknown = _report([_observation("o1", ["f003"])], [ReviewWindow(anchor_frame_id="f099", frame_ids=["f002"], reason="plant")])
    assert any("unknown frame IDs: f099" in error for error in validate_observer(unknown, manifest))

    mixed = _report([_observation("o1", ["f003"])], [ReviewWindow(anchor_frame_id="f003", frame_ids=["f006"], reason="plant")])
    assert any("more than one angle" in error for error in validate_observer(mixed, manifest))

    diagnosis = _report(
        [_observation("o1", ["f003"])],
        [ReviewWindow(anchor_frame_id="f003", frame_ids=["f002"], reason="The tendon ruptured here")],
    )
    assert any("diagnostic language" in error for error in validate_observer(diagnosis, manifest))


def test_second_look_prompt_may_not_carry_a_report():
    with pytest.raises(InjuryAnalysisError, match="must not see"):
        assert_safe_prompt("second_look", "system", "<observer_report_json>{}</observer_report_json>", "clip.mov")


def test_playback_speed_may_be_unknown():
    label = AngleLabel(video_sha256="b" * 64, playback_speed=None)
    assert label.playback_speed is None
    with pytest.raises(ValueError):
        AngleLabel(video_sha256="b" * 64, playback_speed=0)


# --- pipeline ------------------------------------------------------------------------------


def _config(video, output, **overrides) -> RunConfig:
    payload = dict(
        video_path=video,
        output_dir=output,
        broad_fps=4,
        focused_fps=12,
        mock=True,
        max_individual_images=40,
        second_look=True,
        subjects=["QB, 18, Brown Jersey with White pants"],
    )
    payload.update(overrides)
    return RunConfig(**payload)


def test_second_look_runs_after_the_observer_and_sees_no_report(synthetic_video, tmp_path):
    output = tmp_path / "run"
    adapter = MockModelAdapter()
    run_pipeline(_config(synthetic_video, output), adapter=adapter)

    stages = [call.stage for call in adapter.calls]
    assert stages == ["observer", "second_look", "candidate", "blind_reanalysis", "judge"]
    call = adapter.calls[1]
    for marker in (FIRST_PASS_MARKER, BLIND_PASS_MARKER, CANDIDATE_MARKER, "Fixture window around the middle frame"):
        assert marker not in call.user_text
    assert "QB, 18, Brown Jersey with White pants" in call.user_text
    assert all(frame.frame_id.startswith("r") for frame in call.manifest.frames)

    artifact = SecondLookArtifact.model_validate_json((output / "second_look.json").read_text())
    (window,) = artifact.windows
    assert window.window_source == "nominated"
    assert window.crop_box is not None
    assert SECOND_LOOK_MARKER in window.report.summary

    review = FrameManifest.model_validate_json((output / "second_look" / "review_manifest.json").read_text())
    assert [frame.frame_id for frame in review.frames] == window.frame_ids
    # Review frames are consecutive source frames, and their times are the source presentation times.
    _, probed = inspect_video(synthetic_video)
    by_index = {frame.index: frame for frame in probed}
    indexes = [frame.source_frame_index for frame in review.frames]
    assert indexes == list(range(indexes[0], indexes[0] + len(indexes)))
    for frame in review.frames:
        assert frame.time_s == pytest.approx(by_index[frame.source_frame_index].time_s)
        assert (output / frame.path).is_file()
    # Context frames plus crop sheets, and no main-pass contact sheet.
    paths = [image.relative_path for image in call.images]
    assert any(path.startswith("second_look/context/") for path in paths)
    assert any(path.startswith("second_look/sheets/") for path in paths)
    assert not any(path.startswith("contact_sheets/") for path in paths)

    # The candidate ranking and judge are unchanged by the second look.
    assert "second_look" not in adapter.calls[2].user_text.lower()
    assert SECOND_LOOK_MARKER not in adapter.calls[4].user_text

    report = (output / "report.md").read_text()
    assert "## 3b. Full-resolution second look" in report
    assert "nominated by the observer" in report
    assert (output / "prompts" / "second_look_clip.txt").is_file()
    usage = [json.loads(line) for line in (output / "usage.jsonl").read_text().splitlines()]
    assert [row["stage"] for row in usage].count("second_look") == 1


def test_second_look_reviews_each_angle_on_its_own_clock(synthetic_video, tmp_path):
    output = tmp_path / "two"
    adapter = MockModelAdapter()
    clips = [
        ClipSpec(video_path=synthetic_video, label="wide", focus_start_s=0.5, focus_end_s=1.5),
        ClipSpec(video_path=synthetic_video, label="tight", focus_start_s=0.5, focus_end_s=1.5),
    ]
    run_pipeline(_config(synthetic_video, output, clips=clips), adapter=adapter)
    calls = [call for call in adapter.calls if call.stage == "second_look"]
    assert [{frame.clip_id for frame in call.manifest.frames} for call in calls] == [{"wide"}, {"tight"}]
    artifact = SecondLookArtifact.model_validate_json((output / "second_look.json").read_text())
    assert [window.clip_id for window in artifact.windows] == ["wide", "tight"]
    all_ids = [frame_id for window in artifact.windows for frame_id in window.frame_ids]
    assert len(all_ids) == len(set(all_ids))
    usage = [json.loads(line) for line in (output / "usage.jsonl").read_text().splitlines()]
    rows = [row for row in usage if row["stage"] == "second_look"]
    assert [(row["angle"], row["attempt"]) for row in rows] == [("wide", 1), ("tight", 1)]
    assert (output / "prompts" / "second_look_wide.txt").is_file()
    assert (output / "prompts" / "second_look_tight.txt").is_file()


def test_review_frame_cap_is_applied(synthetic_video, tmp_path):
    output = tmp_path / "capped"
    run_pipeline(_config(synthetic_video, output, review_max_frames=4), adapter=MockModelAdapter())
    artifact = SecondLookArtifact.model_validate_json((output / "second_look.json").read_text())
    (window,) = artifact.windows
    assert len(window.frame_ids) == 4
    assert window.trimmed_frames > 0


def test_a_run_without_the_flag_removes_a_stale_second_look(synthetic_video, tmp_path):
    output = tmp_path / "run"
    run_pipeline(_config(synthetic_video, output), adapter=MockModelAdapter())
    assert (output / "second_look.json").is_file()
    adapter = MockModelAdapter()
    run_pipeline(_config(synthetic_video, output, second_look=False, resume=True), adapter=adapter)
    assert "second_look" not in [call.stage for call in adapter.calls]
    assert not (output / "second_look.json").exists()
    assert "## 3b." not in (output / "report.md").read_text()


def test_scorer_adds_a_second_look_row_on_review_frames(synthetic_video, tmp_path):
    output = tmp_path / "scored"
    run_pipeline(_config(synthetic_video, output), adapter=MockModelAdapter())
    labels = AnnotationSet.model_validate(
        {
            "events": [
                {
                    "event_id": "event-1",
                    "annotator": "annotator-a",
                    "angles": [
                        {
                            "video_sha256": file_sha256(synthetic_video),
                            "onset_time_s": 1.0,
                            "contact_status": "unclear",
                        }
                    ],
                }
            ]
        }
    )
    angle_rows, _ = score_run(output, labels)
    second = [row for row in angle_rows if row.stage == "second_look"]
    assert len(second) == 1
    review = FrameManifest.model_validate_json((output / "second_look" / "review_manifest.json").read_text())
    window_times = [frame.time_s for frame in review.frames]
    assert second[0].onset_predicted_s is not None
    assert min(window_times) <= second[0].onset_predicted_s <= max(window_times)
    assert second[0].contact_correct is True
