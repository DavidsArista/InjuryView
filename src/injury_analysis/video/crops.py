"""Crop sheets and outlined context frames for the full-resolution second look.

Tiles keep the source pixel scale unless a crop is larger than `max_tile`. That is the point of
the second look: the broad pass sees 360-pixel-wide thumbnails of whole frames.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.schemas import LowerBodyBox
from injury_analysis.video.contact_sheet import _font
from injury_analysis.video.frames import ContactSheetRecord, FrameRecord

OUTLINE = (255, 64, 160)


def padded_box(
    box: LowerBodyBox | None,
    *,
    side_pad: float = 0.5,
    top_pad: float = 0.25,
    bottom_pad: float = 0.75,
    min_width: float = 0.3,
    min_height: float = 0.45,
) -> LowerBodyBox | None:
    """Grow a model-proposed hips-to-feet box, then keep it in frame.

    The box comes from a model looking at 360-pixel thumbnails, so it is treated as approximate.
    In the first live run the box sat on a nearby lineman's torso and cut off the feet, so the
    padding is wide on the sides and deepest below the box, where the feet are. Pads are fractions
    of the box's own width or height. A minimum size keeps a tiny or mislocated box from producing
    a crop with no context. The result is shifted, not shrunk, when it would cross a frame edge.
    """
    if box is None:
        return None
    width = box.x_max - box.x_min
    height = box.y_max - box.y_min
    x_min = box.x_min - side_pad * width
    x_max = box.x_max + side_pad * width
    y_min = box.y_min - top_pad * height
    y_max = box.y_max + bottom_pad * height
    x_min, x_max = _fit(x_min, x_max, min_width)
    y_min, y_max = _fit(y_min, y_max, min_height)
    return LowerBodyBox(
        x_min=round(x_min, 4),
        y_min=round(y_min, 4),
        x_max=min(1.0, round(x_max, 4)),
        y_max=min(1.0, round(y_max, 4)),
    )


def _fit(low: float, high: float, minimum: float) -> tuple[float, float]:
    """Widen [low, high] about its center to `minimum`, cap it at the frame, and shift it inside."""
    size = min(1.0, max(high - low, minimum))
    center = (low + high) / 2
    start = min(max(center - size / 2, 0.0), 1.0 - size)
    return start, start + size


def pixel_box(box: LowerBodyBox | None, width: int, height: int) -> tuple[int, int, int, int]:
    """Integer crop rectangle inside a width x height image. None means the whole frame."""
    if box is None:
        return 0, 0, width, height
    left = max(0, min(width - 1, int(math.floor(box.x_min * width))))
    top = max(0, min(height - 1, int(math.floor(box.y_min * height))))
    right = max(left + 1, min(width, int(math.ceil(box.x_max * width))))
    bottom = max(top + 1, min(height, int(math.ceil(box.y_max * height))))
    return left, top, right, bottom


def build_crop_sheets(
    frames: list[FrameRecord],
    output_dir: Path,
    crop_box: LowerBodyBox | None,
    *,
    directory: str,
    sheet_prefix: str,
    max_tile: int = 720,
    max_sheet: int = 1600,
) -> list[ContactSheetRecord]:
    if not frames:
        raise InjuryAnalysisError("A crop sheet needs at least one frame")
    sheets_dir = output_dir / directory
    sheets_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[tuple[FrameRecord, Image.Image]] = []
    for frame in frames:
        path = output_dir / frame.path
        if not path.is_file():
            raise InjuryAnalysisError(f"Review frame is missing: {frame.path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            crop = rgb.crop(pixel_box(crop_box, rgb.width, rgb.height))
        scale = min(1.0, max_tile / max(crop.width, crop.height))
        if scale < 1.0:
            size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
            crop = crop.resize(size, Image.Resampling.LANCZOS)
        tiles.append((frame, crop))

    padding = 8
    label_height = 30
    header_height = 30
    tile_width = max(tile.width for _, tile in tiles)
    tile_height = max(tile.height for _, tile in tiles)
    columns = max(1, min(4, (max_sheet - padding) // (tile_width + padding)))
    rows = max(1, (max_sheet - header_height - padding) // (tile_height + label_height + padding))
    per_sheet = columns * rows

    records: list[ContactSheetRecord] = []
    for number, start in enumerate(range(0, len(tiles), per_sheet), start=1):
        chunk = tiles[start : start + per_sheet]
        sheet_id = f"{sheet_prefix}_{number:03d}"
        used_rows = math.ceil(len(chunk) / columns)
        used_columns = min(columns, len(chunk))
        canvas = Image.new(
            "RGB",
            (
                padding + used_columns * (tile_width + padding),
                header_height + padding + used_rows * (tile_height + label_height + padding),
            ),
            (20, 24, 28),
        )
        draw = ImageDraw.Draw(canvas)
        draw.text((padding, 6), f"{sheet_id} (crop at source resolution)", fill=(230, 230, 230), font=_font(16))
        font = _font(17)
        for index, (frame, tile) in enumerate(chunk):
            x = padding + (index % columns) * (tile_width + padding)
            y = header_height + padding + (index // columns) * (tile_height + label_height + padding)
            draw.rectangle((x, y, x + tile_width, y + label_height), fill=(32, 36, 42))
            label = f"{frame.frame_id}  {frame.clip_id + '  ' if frame.clip_id else ''}{frame.time_s:.3f}s"
            draw.text((x + 6, y + 6), label, fill=(245, 245, 245), font=font)
            canvas.paste(tile, (x, y + label_height))
        filename = f"{sheet_id}.jpg"
        canvas.save(sheets_dir / filename, format="JPEG", quality=92)
        records.append(
            ContactSheetRecord(
                sheet_id=sheet_id,
                path=f"{directory}/{filename}",
                frame_ids=[frame.frame_id for frame, _ in chunk],
            )
        )
    return records


def outlined_frame(
    frame: FrameRecord,
    output_dir: Path,
    crop_box: LowerBodyBox | None,
    *,
    directory: str,
) -> str:
    """A full-resolution copy of one frame with the crop region outlined. The original is unchanged."""
    source = output_dir / frame.path
    if not source.is_file():
        raise InjuryAnalysisError(f"Review frame is missing: {frame.path}")
    target_dir = output_dir / directory
    target_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
    if crop_box is not None:
        draw = ImageDraw.Draw(rgb)
        line = max(2, rgb.width // 400)
        draw.rectangle(pixel_box(crop_box, rgb.width, rgb.height), outline=OUTLINE, width=line)
    filename = f"{frame.frame_id}_context.jpg"
    rgb.save(target_dir / filename, format="JPEG", quality=92)
    return f"{directory}/{filename}"
