"""Full-resolution second look at one short window per camera angle.

The broad observer nominates a moment on each angle (a step, plant, or push-off) and, when it can,
a box around the followed player's hips to feet. This stage extracts every original frame in a
short window around that moment, crops the box at source resolution, and asks a fresh model
conversation to describe the window frame by frame.

The request carries only the window's frames and the subject line. It never sees the broad
observer's text, so its reading is independent of the pass that chose the window. Its output is
saved and reported. Pro mode also sends this evidence to the candidate and decision stages.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from injury_analysis.constants import STAGE_SECOND_LOOK, TIMESTAMP_AUTHORITY
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.model_adapter import (
    ImagePayload,
    ModelAdapter,
    ModelRequest,
    complete_with_retry,
)
from injury_analysis.models.schemas import (
    LowerBodyBox,
    ObserverReport,
    Phase,
    SecondLookArtifact,
    SecondLookReport,
    SecondLookWindow,
)
from injury_analysis.models.validation import bind_observer, validate_observer
from injury_analysis.provenance import request_fingerprint
from injury_analysis.stages.isolation import assert_safe_prompt
from injury_analysis.stages.materials import subject_block
from injury_analysis.stages.prompts import SECOND_LOOK_SYSTEM
from injury_analysis.video.crops import build_crop_sheets, outlined_frame, padded_box
from injury_analysis.video.frames import (
    FrameManifest,
    FrameRecord,
    SelectedFrame,
    _extract_selected_jpegs,
    _source_epsilon,
)
from injury_analysis.video.metadata import ProbedFrame, inspect_video

DIRECTORY = "second_look"
# A plant or push-off comes before the first visible change, and the broad pass tends to anchor
# on the visible change itself, so a window reaches further back than it reaches forward.
LEAD_S = 0.6
TAIL_S = 0.3


@dataclass(frozen=True)
class WindowPlan:
    clip_id: str
    source: str
    anchor_frame_id: str
    anchor_time_s: float
    start_s: float
    end_s: float
    box: LowerBodyBox | None
    reason: str


@dataclass(frozen=True)
class ClipSource:
    """What the stage needs to re-read one angle: the file, its probed frames, and its frame rate."""

    video_path: Path
    probed: list[ProbedFrame]
    frame_rate: float

    @property
    def bounds(self) -> tuple[float, float]:
        return self.probed[0].time_s, self.probed[-1].time_s


def plan_windows(
    report: ObserverReport,
    manifest: FrameManifest,
    bounds: dict[str, tuple[float, float]],
    *,
    subject: str | None = None,
    lead_s: float = LEAD_S,
    tail_s: float = TAIL_S,
) -> tuple[list[WindowPlan], list[str]]:
    """One window per angle: the first nominated window, else the earliest onset observation.

    Each window runs from `lead_s` before its earliest cited frame to `tail_s` after its latest,
    clamped to the angle's first and last frame.
    """
    frames = manifest.by_id()
    angles = [clip.clip_id for clip in manifest.clips] or [""]
    plans: list[WindowPlan] = []
    skipped: list[str] = []
    for angle in angles:
        lo, hi = bounds[angle]
        nominated = [
            window
            for window in report.review_windows
            if window.anchor_frame_id in frames and frames[window.anchor_frame_id].clip_id == angle
        ]
        if nominated:
            window = nominated[0]
            cited = [frame_id for frame_id in [window.anchor_frame_id, *window.frame_ids] if frame_id in frames]
            times = [frames[frame_id].time_s for frame_id in cited]
            plan = WindowPlan(
                clip_id=angle,
                source="nominated",
                anchor_frame_id=window.anchor_frame_id,
                anchor_time_s=frames[window.anchor_frame_id].time_s,
                start_s=max(lo, min(times) - lead_s),
                end_s=min(hi, max(times) + tail_s),
                box=window.lower_body_box,
                reason=window.reason,
            )
        else:
            onset = _earliest_onset(report, frames, angle, subject)
            if onset is None:
                skipped.append(f"{angle or 'clip'}: no nominated window and no onset observation")
                continue
            cited = sorted(onset.supporting_frame_ids, key=lambda frame_id: frames[frame_id].time_s)
            times = [frames[frame_id].time_s for frame_id in cited]
            plan = WindowPlan(
                clip_id=angle,
                source="onset_fallback",
                anchor_frame_id=cited[0],
                anchor_time_s=times[0],
                start_s=max(lo, min(times) - lead_s),
                end_s=min(hi, max(times) + tail_s),
                box=None,
                reason=f"earliest onset observation {onset.observation_id}",
            )
        plans.append(plan)
    return plans, skipped


def select_window_frames(
    probed: list[ProbedFrame],
    start_s: float,
    end_s: float,
    anchor_time_s: float,
    max_frames: int,
) -> tuple[list[ProbedFrame], int]:
    """Every source frame in the window, or a consecutive block of them when over the cap.

    Over the cap, the block keeps the anchor frame, about a quarter of the cap after it, and the
    rest before it, because the step that matters comes before the visible change.
    """
    if max_frames < 1:
        raise InjuryAnalysisError("The review frame cap must be at least 1")
    inside = [frame for frame in probed if start_s - 1e-6 <= frame.time_s <= end_s + 1e-6]
    if not inside:
        inside = [min(probed, key=lambda frame: (abs(frame.time_s - anchor_time_s), frame.index))]
    trimmed = max(0, len(inside) - max_frames)
    if trimmed:
        anchor = min(range(len(inside)), key=lambda i: (abs(inside[i].time_s - anchor_time_s), i))
        after = max_frames // 4
        first = min(max(anchor - (max_frames - after - 1), 0), len(inside) - max_frames)
        inside = inside[first : first + max_frames]
    return inside, trimmed


def probe_clip_sources(manifest: FrameManifest, videos: dict[str, Path], max_duration_s: float) -> dict[str, ClipSource]:
    sources: dict[str, ClipSource] = {}
    for angle, path in videos.items():
        metadata, probed = inspect_video(path, max_duration_s=max_duration_s)
        if not probed:
            raise InjuryAnalysisError(f"No frames could be read from angle {angle or 'clip'}")
        sources[angle] = ClipSource(video_path=path, probed=probed, frame_rate=metadata.frame_rate)
    return sources


def run_second_look(
    adapter: ModelAdapter,
    manifest: FrameManifest,
    observer: ObserverReport,
    output_dir: Path,
    sources: dict[str, ClipSource],
    *,
    video_name: str,
    producer: str,
    model_name: str,
    subjects: list[str] | None = None,
    max_frames: int = 36,
    blind: ObserverReport | None = None,
) -> tuple[SecondLookArtifact, FrameManifest, list[list[ModelRequest]]]:
    shutil.rmtree(output_dir / DIRECTORY, ignore_errors=True)
    (output_dir / DIRECTORY / "frames").mkdir(parents=True, exist_ok=True)
    plans, skipped = plan_windows(
        observer,
        manifest,
        {angle: source.bounds for angle, source in sources.items()},
        subject=subjects[0] if subjects else None,
    )
    if blind is not None:
        # A missed angle in pass one should not prevent full-resolution review.
        alternate, _ = plan_windows(blind, manifest, {a: s.bounds for a, s in sources.items()},
                                    subject=subjects[0] if subjects else None)
        covered = {plan.clip_id for plan in plans}
        plans.extend(plan for plan in alternate if plan.clip_id not in covered)
        skipped = [note for note in skipped if not any(
            note.startswith(f"{p.clip_id or 'clip'}:") for p in plans
        )]
    all_frames: list[FrameRecord] = []
    windows: list[SecondLookWindow] = []
    request_logs: list[list[ModelRequest]] = []
    next_number = 1
    for plan in plans:
        source = sources[plan.clip_id]
        chosen, trimmed = select_window_frames(
            source.probed, plan.start_s, plan.end_s, plan.anchor_time_s, max_frames
        )
        records = _extract(source, chosen, output_dir, plan.clip_id, next_number)
        next_number += len(records)
        all_frames.extend(records)
        crop_box = padded_box(plan.box)
        window_manifest = _window_manifest(
            manifest, records, plan, crop_box, output_dir,
            sheet_prefix=f"review_{records[0].frame_id}" if blind is not None else None,
        )
        request = build_second_look_request(
            window_manifest,
            output_dir,
            plan,
            crop_box,
            frame_rate=source.frame_rate,
            trimmed=trimmed,
            subjects=subjects,
        )
        assert_safe_prompt(request.stage, request.system, request.user_text, video_name)
        report, requests = complete_with_retry(
            adapter,
            request,
            lambda item, scoped=window_manifest: validate_observer(item, scoped),
        )
        bound, notes = bind_observer(report, window_manifest)
        windows.append(
            SecondLookWindow(
                clip_id=plan.clip_id,
                window_source=plan.source,  # type: ignore[arg-type]
                anchor_frame_id=plan.anchor_frame_id,
                start_time_s=records[0].time_s,
                end_time_s=records[-1].time_s,
                crop_box=crop_box,
                frame_ids=[record.frame_id for record in records],
                trimmed_frames=trimmed,
                reason=plan.reason,
                report=SecondLookReport.model_validate(bound.model_dump()),
                input_fingerprint=request_fingerprint(requests[0], producer, model_name),
                timestamp_adjustments=notes,
            )
        )
        request_logs.append(requests)
    review_manifest = FrameManifest(
        broad_fps=manifest.broad_fps,
        focused_fps=manifest.focused_fps,
        frames=all_frames,
        clips=manifest.clips,
    )
    artifact = SecondLookArtifact(
        producer=producer,  # type: ignore[arg-type]
        model_name=model_name,
        timestamp_authority=TIMESTAMP_AUTHORITY,
        windows=windows,
        angles_not_reviewed=skipped,
    )
    return artifact, review_manifest, request_logs


def build_second_look_request(
    window_manifest: FrameManifest,
    output_dir: Path,
    plan: WindowPlan,
    crop_box: LowerBodyBox | None,
    *,
    frame_rate: float,
    trimmed: int,
    subjects: list[str] | None = None,
) -> ModelRequest[SecondLookReport]:
    angle = plan.clip_id or "this clip"
    frames = window_manifest.frames
    sheet_for = {
        frame_id: sheet.sheet_id for sheet in window_manifest.contact_sheets for frame_id in sheet.frame_ids
    }
    if crop_box is None:
        crop_line = "crop: none. The sheets tile whole frames."
    else:
        crop_line = (
            "crop: region around the followed player's hips to feet, as fractions of the frame "
            f"(x {crop_box.x_min:.3f}-{crop_box.x_max:.3f}, y {crop_box.y_min:.3f}-{crop_box.y_max:.3f}). "
            "It is fixed for the whole window. The player may move toward its edge."
        )
    continuity = (
        "These are consecutive original frames. No source frame between the first and last is left out."
        if trimmed == 0
        else f"{trimmed} source frames at the window edges were left out to fit the frame cap. The frames listed are consecutive."
    )
    lines = [
        f"Review window on angle {angle}. {continuity}",
        "This angle has its own clock. Use only the times listed here.",
        f"source_frame_rate: {frame_rate:.6f}",
        f"window_s: {frames[0].time_s:.6f}-{frames[-1].time_s:.6f}",
        f"frame_count: {len(frames)}",
        crop_line,
        "",
        "Frame manifest. time_s is the presentation timestamp on this angle's own file.",
        "frame_id\ttime_s\tsource_frame_index\tcrop_sheet",
        *[
            f"{frame.frame_id}\t{frame.time_s:.6f}\t{frame.source_frame_index}\t{sheet_for.get(frame.frame_id, '')}"
            for frame in frames
        ],
    ]
    user_text = (
        subject_block(subjects or [])
        + "\n".join(lines)
        + "\n\nFirst identify the followed player in the full frames. Then describe the crop sheets in "
        "frame order. Cover the phases these frames support, and list the phases you cannot see. "
        "When the view is limited, say unclear.\n"
    )
    return ModelRequest(
        stage=STAGE_SECOND_LOOK,
        system=SECOND_LOOK_SYSTEM,
        user_text=user_text,
        images=_images(window_manifest, output_dir, plan, crop_box),
        response_model=SecondLookReport,
        manifest=window_manifest,
    )


def context_frames(frames: list[FrameRecord], anchor_time_s: float) -> list[FrameRecord]:
    """First, nearest-to-anchor, and last frame of the window, without repeats."""
    anchor = min(frames, key=lambda frame: (abs(frame.time_s - anchor_time_s), frame.time_s))
    picked: list[FrameRecord] = []
    for frame in (frames[0], anchor, frames[-1]):
        if frame not in picked:
            picked.append(frame)
    return picked


def _images(
    window_manifest: FrameManifest,
    output_dir: Path,
    plan: WindowPlan,
    crop_box: LowerBodyBox | None,
) -> list[ImagePayload]:
    images: list[ImagePayload] = []
    for frame in context_frames(window_manifest.frames, plan.anchor_time_s):
        relative = outlined_frame(frame, output_dir, crop_box, directory=f"{DIRECTORY}/context")
        outline = " The outlined box is the region shown in the crop sheets." if crop_box is not None else ""
        images.append(
            ImagePayload(
                relative_path=relative,
                path=output_dir / relative,
                label=(
                    f"Full frame {frame.frame_id}"
                    + (f" on angle {frame.clip_id}" if frame.clip_id else "")
                    + f" at clip time {frame.time_s:.6f} seconds, source resolution.{outline}"
                ),
            )
        )
    for sheet in window_manifest.contact_sheets:
        images.append(
            ImagePayload(
                relative_path=sheet.path,
                path=output_dir / sheet.path,
                label=(
                    f"Crop sheet {sheet.sheet_id}. Consecutive original frames {', '.join(sheet.frame_ids)}, "
                    "cropped at source resolution. Each tile shows its frame ID and its time on this angle's clock."
                ),
            )
        )
    return images


def _extract(
    source: ClipSource,
    chosen: list[ProbedFrame],
    output_dir: Path,
    clip_id: str,
    start_number: int,
) -> list[FrameRecord]:
    frames_dir = output_dir / DIRECTORY / "frames"
    selected = [
        SelectedFrame(
            source_frame_index=frame.index,
            pts_s=frame.pts_s,
            time_s=frame.time_s,
            width=frame.width,
            height=frame.height,
            sampling="review",
        )
        for frame in chosen
    ]
    _extract_selected_jpegs(
        source.video_path,
        frames_dir,
        selected,
        epsilon=_source_epsilon(source.probed),
        start_number=start_number,
        prefix="r",
    )
    return [
        FrameRecord(
            frame_id=f"r{number:03d}",
            source_frame_index=frame.source_frame_index,
            pts_s=frame.pts_s,
            time_s=frame.time_s,
            path=f"{DIRECTORY}/frames/r{number:03d}.jpg",
            width=frame.width,
            height=frame.height,
            sampling="review",
            clip_id=clip_id,
        )
        for number, frame in enumerate(selected, start=start_number)
    ]


def _window_manifest(
    manifest: FrameManifest,
    records: list[FrameRecord],
    plan: WindowPlan,
    crop_box: LowerBodyBox | None,
    output_dir: Path,
    sheet_prefix: str | None = None,
) -> FrameManifest:
    label = _slug(plan.clip_id or "clip")
    sheets = build_crop_sheets(
        records,
        output_dir,
        crop_box,
        directory=f"{DIRECTORY}/sheets",
        sheet_prefix=sheet_prefix or f"{label}_crop",
    )
    return FrameManifest(
        broad_fps=manifest.broad_fps,
        focused_fps=manifest.focused_fps,
        frames=records,
        contact_sheets=sheets,
        clips=[clip for clip in manifest.clips if clip.clip_id == plan.clip_id],
    )


def _earliest_onset(report: ObserverReport, frames: dict[str, FrameRecord], angle: str, subject: str | None):
    wanted = None if subject is None else _normalize(subject)
    matches = [
        observation
        for observation in report.observations
        if observation.phase == Phase.ONSET
        and {frames[frame_id].clip_id for frame_id in observation.supporting_frame_ids if frame_id in frames} == {angle}
        and (wanted is None or _normalize(observation.player) in (wanted, "unclear"))
    ]
    return min(matches, key=lambda item: (item.start_time_s, item.observation_id), default=None)


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()) or "unclear"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "clip"


def investigation_window(
    anchor: FrameRecord, source: ClipSource, manifest: FrameManifest, output_dir: Path,
    box: LowerBodyBox | None, reason: str, max_frames: int, start_number: int,
) -> tuple[FrameManifest, list[ImagePayload]]:
    """Only a verified anchor determines the source file, angle and time of a follow-up."""
    start, end = source.bounds
    plan = WindowPlan(
        anchor.clip_id, "investigation", anchor.frame_id, anchor.time_s,
        max(start, anchor.time_s - LEAD_S), min(end, anchor.time_s + TAIL_S), box, reason,
    )
    chosen, _ = select_window_frames(source.probed, plan.start_s, plan.end_s, anchor.time_s, max_frames)
    records = _extract(source, chosen, output_dir, anchor.clip_id, start_number)
    crop = padded_box(box)
    window = _window_manifest(manifest, records, plan, crop, output_dir,
                              sheet_prefix=f"investigate_{anchor.frame_id}")
    return window, _images(window, output_dir, plan, crop)
