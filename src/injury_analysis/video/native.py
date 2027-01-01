"""Local, silent video references for client-executed Responses video tools."""

from __future__ import annotations

import base64
import json
import math
import shutil
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from injury_analysis.config import RunConfig
from injury_analysis.errors import RunStopped
from injury_analysis.provenance import file_sha256
from injury_analysis.video.ffmpeg import run_command
from injury_analysis.video.frames import (
    ClipRecord, FrameManifest, FrameRecord, SelectedFrame, _extract_selected_jpegs, _source_epsilon,
)
from injury_analysis.video.metadata import ProbedFrame, inspect_video


class Size(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Crop(Size):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class Sampling(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    fps: float = Field(gt=0, le=1000)
    size: Size | None = None
    crop: Crop | None = None


class Interval(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    frames: Sampling


class UnavailableRead(Exception):
    """A diagnostic that can safely be sent back to the model."""


def sample_indices(start: float, end: float, fps: float) -> range:
    """Shared half-open schedule for budgeting and extraction, before PTS deduplication."""
    # Division by duration followed by multiplication can put an integer cap
    # just above its boundary (e.g. 240.00000000000003 at 89.25 seconds).
    if end <= start:
        return range(0)
    return range(max(1, math.ceil((end - start) * fps - 1e-9)))


def _sample(probed: list[ProbedFrame], start: float, end: float, fps: float, remaining: int):
    """Nearest actual PTS for each requested instant, without duplicates or end spill."""
    candidates = [f for f in probed if start <= f.time_s < end]
    times = [f.time_s for f in candidates]
    if not times:
        raise UnavailableRead("No source frames in that interval.")
    selected: list[SelectedFrame] = []
    for i in sample_indices(start, end, fps):
        target = start + i / fps
        if target >= end:
            break
        right = bisect_left(times, target)
        frame = min(candidates[max(0, right - 1):right + 1], key=lambda f: abs(f.time_s - target))
        if not selected or frame.time_s > selected[-1].time_s:
            if len(selected) >= remaining:
                raise UnavailableRead(f"Request a shorter interval or lower fps. {remaining} frames remain.")
            selected.append(SelectedFrame(
                source_frame_index=frame.index, pts_s=frame.pts_s, time_s=frame.time_s,
                width=frame.width, height=frame.height, sampling="review",
            ))
    return selected


def _display_size(path: Path, width: int, height: int) -> tuple[int, int]:
    # FFmpeg autorotates phone recordings before filtering. Crops use display pixels.
    data = run_command(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream_side_data=rotation", "-of", "json", str(path)])
    for item in json.loads(data)["streams"][0].get("side_data_list", []):
        if abs(item.get("rotation", 0)) % 180 == 90:
            return height, width
    return width, height


class VideoLibrary:
    def __init__(self, config: RunConfig, *, reuse: VideoLibrary | None = None,
                 saved: FrameManifest | None = None):
        self.directory = config.output_dir
        self.limit = config.max_frames
        self.full_size_crops = config.full_size_crops
        self.probed: dict[str, list[ProbedFrame]] = {}
        self.sources = {}
        self.history_bytes = 0
        self.crops: dict[str, Crop] = {}
        self.calls: set[str] = set()
        if saved is not None:
            self.manifest = saved
            self.sources = {f"angle{i}": c for i, c in enumerate(saved.clips, 1)}
            self._restore_crops()
            return
        # No fixed-rate sampling stages in this mode. Each read has its own logged rate.
        self.manifest = FrameManifest(broad_fps=0, focused_fps=0, frames=[])
        for number, clip in enumerate(config.clips, 1):
            path = clip.video_path.resolve()
            video_id = f"angle{number}"
            if reuse is not None:
                source = reuse.sources[video_id]
                if source.clip_id != clip.label or source.video_path != str(path):
                    raise RunStopped("Cannot reuse video metadata for a different clip.")
                self.sources[video_id] = source
                self.probed[video_id] = reuse.probed[video_id]
                continue
            meta, frames = inspect_video(path, max_duration_s=config.max_duration_s)
            width, height = _display_size(path, meta.width, meta.height)
            self.probed[video_id] = frames
            self.sources[video_id] = ClipRecord(
                clip_id=clip.label, video_path=str(path), duration_s=meta.duration_s,
                frame_rate=meta.frame_rate, width=width, height=height, video_sha256=file_sha256(path),
            )
        self.manifest.clips = list(self.sources.values())
        (self.directory / "frames").mkdir()
        self.save()

    def save(self):
        (self.directory / "decision_manifest.json").write_text(self.manifest.model_dump_json(indent=2) + "\n")

    @property
    def remaining(self):
        return self.limit - len(self.manifest.frames)

    def respond(self, call: dict) -> dict:
        kind = call["type"]
        video_id = call.get("video_id")
        call_id = call.get("call_id")
        if (not isinstance(call_id, str) or not call_id or call_id in self.calls
                or call.get("execution") != "client" or call.get("status", "completed") != "completed"
                or not isinstance(video_id, str) or video_id not in self.sources):
            raise RunStopped("Invalid video tool call or unknown local video ID.")
        self.calls.add(call_id)
        clip = self.sources[video_id]
        reply = {"type": kind + "_output", "call_id": call_id, "execution": "client"}
        log = {"type": kind, "call_id": call_id, "video_id": video_id, "angle": clip.clip_id}
        if kind == "video_metadata_call":
            reply["output"] = dict(duration_seconds=clip.duration_s, width=clip.width, height=clip.height,
                                   source_fps=clip.frame_rate, has_audio=False)
        elif kind == "video_read_call":
            reply["status"] = "completed"
            before = len(self.manifest.frames)
            try:
                if "frames" not in (call.get("modalities") or []):
                    raise UnavailableRead("Silent video. Request frames.")
                interval = Interval.model_validate(call)
                log.update(interval.model_dump())
                reply["output"] = {"frames": self._read(video_id, clip, interval)}
            except ValidationError:
                reply["output"] = "Invalid read. Supply a time interval, fps and valid pixel dimensions."
            except UnavailableRead as exc:
                reply["output"] = str(exc)
            if isinstance(reply["output"], str):
                log["error"] = reply["output"]
            log["frame_ids"] = [f.frame_id for f in self.manifest.frames[before:]]
            self.save()
        else:
            raise RunStopped("Unexpected tool type.")
        with (self.directory / "video_reads.jsonl").open("a") as handle:
            handle.write(json.dumps(log) + "\n")
        return reply

    def _prepare(self, video_id: str, clip: ClipRecord, request: Interval, remaining: int):
        options = request.frames
        crop = options.crop or Crop(x=0, y=0, width=clip.width, height=clip.height)
        if crop.x + crop.width > clip.width or crop.y + crop.height > clip.height:
            raise UnavailableRead("Crop outside display. Request a smaller rectangle.")
        size = options.size or crop
        if self.full_size_crops and options.crop and (size.width < crop.width or size.height < crop.height):
            size = crop  # Opt-in. Never deliver a crop below source resolution.
        if max(size.width, size.height) > 4096 or size.width * size.height > 4096 * 2160:
            raise UnavailableRead("Request a smaller output resolution.")
        probed = self.probed[video_id]
        selected = _sample(probed, request.start_seconds, min(request.end_seconds, clip.duration_s),
                           options.fps, remaining)
        return selected, size, crop

    def capture_batch(self, reads: list[dict]) -> None:
        """Decode the union of requested timestamps once per angle, then crop in request order."""
        batches = []
        by_angle: dict[str, dict[int, SelectedFrame]] = {}
        remaining = self.remaining
        for read in reads:
            key, name = read["key"], read["name"]
            if key not in self.sources or name in self.calls:
                raise RunStopped("Invalid planned video read.")
            self.calls.add(name)
            clip = self.sources[key]
            try:
                interval = Interval(start_seconds=read["start"], end_seconds=read["end"],
                                    frames=Sampling(fps=read["fps"], crop=read["crop"], size=read["size"]))
                selected, size, crop = self._prepare(key, clip, interval, remaining)
            except (ValidationError, UnavailableRead) as exc:
                raise RunStopped(f"Could not capture {name}. {exc}") from exc
            remaining -= len(selected)
            by_angle.setdefault(key, {}).update((f.source_frame_index, f) for f in selected)
            batches.append((key, name, interval, selected, size, crop))

        with TemporaryDirectory(dir=self.directory) as temp:
            decoded = {}
            for key, frames in by_angle.items():
                folder = Path(temp) / key
                folder.mkdir()
                ordered = sorted(frames.values(), key=lambda f: f.pts_s)
                _extract_selected_jpegs(Path(self.sources[key].video_path), folder, ordered,
                                        epsilon=_source_epsilon(self.probed[key]))
                decoded[key] = {f.source_frame_index: folder / f"f{i:03d}.jpg"
                                for i, f in enumerate(ordered, 1)}
            with (self.directory / "video_reads.jsonl").open("a") as log:
                for key, name, interval, selected, size, crop in batches:
                    before = len(self.manifest.frames)
                    clip = self.sources[key]
                    self._record(clip, interval.frames, selected, size, crop, decoded=decoded[key])
                    ids = [f.frame_id for f in self.manifest.frames[before:]]
                    record = dict(type="video_read_call", call_id=name, video_id=key, angle=clip.clip_id,
                                  **interval.model_dump(), frame_ids=ids)
                    log.write(json.dumps(record) + "\n")
            self.save()

    def _read(self, video_id: str, clip: ClipRecord, request: Interval) -> list[dict]:
        selected, size, crop = self._prepare(video_id, clip, request, self.remaining)
        first = len(self.manifest.frames) + 1
        _extract_selected_jpegs(Path(clip.video_path), self.directory / "frames", selected,
                                epsilon=_source_epsilon(self.probed[video_id]), start_number=first)
        return self._record(clip, request.frames, selected, size, crop)

    def _record(self, clip: ClipRecord, options: Sampling, selected: list[SelectedFrame],
                size: Size, crop: Crop, *, decoded: dict[int, Path] | None = None) -> list[dict]:
        first = len(self.manifest.frames) + 1
        results = []
        for number, frame in enumerate(selected, first):
            frame_id = f"f{number:03d}"
            relative = f"frames/{frame_id}.jpg"
            path = self.directory / relative
            if decoded is not None:
                shutil.copyfile(decoded[frame.source_frame_index], path)
            with Image.open(path) as original:
                if original.size != (clip.width, clip.height):
                    raise RunStopped("Decoded dimensions differ from the video metadata.")
                if options.crop or options.size:
                    image = original.crop((crop.x, crop.y, crop.x + crop.width, crop.y + crop.height))
                    image.resize((size.width, size.height), Image.Resampling.LANCZOS).save(path, quality=95)
            if decoded is None:  # Only interactive tool calls need inline replies.
                url = "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
                self.history_bytes += len(url)
                if self.history_bytes >= 512 * 1024 * 1024:
                    raise RunStopped("Native video history reached the inline media limit.")
                results.append({"timestamp_seconds": frame.time_s, "image_url": url})
            if options.crop:
                self.crops[frame_id] = options.crop
            self.manifest.frames.append(FrameRecord(
                frame_id=frame_id, clip_id=clip.clip_id, path=relative, width=size.width, height=size.height,
                source_frame_index=frame.source_frame_index, pts_s=frame.pts_s,
                time_s=frame.time_s, sampling="review",
            ))
        return results

    def _restore_crops(self) -> None:
        for line in (self.directory / "video_reads.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.calls.add(row["call_id"])
            if row["frames"]["crop"]:
                crop = Crop.model_validate(row["frames"]["crop"])
                self.crops.update((i, crop) for i in row["frame_ids"])
