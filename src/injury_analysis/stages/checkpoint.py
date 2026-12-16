"""Save a verified set of Muse artifacts before the first paid decision."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from injury_analysis.config import RunConfig
from injury_analysis.errors import RunStopped
from injury_analysis.models.model_adapter import ImagePayload
from injury_analysis.provenance import file_sha256
from injury_analysis.video.frames import FrameManifest

CHECKPOINT = "pro_evidence.json"


def archive_decision(root: Path) -> None:
    """Retain the preceding decision and avoid scoring a stale verdict after a failed rerun."""
    dest = root / "prior_decisions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    files = [
        root / name
        for name in (
            "report.md",
            "judge_report.json",
            "decision_manifest.json",
            "evidence_reviews.json",
            "usage.jsonl",
        )
    ]
    for stage in ("evidence_judge", "investigation", "final_verdict"):
        files.extend((root / "prompts").glob(f"{stage}*.txt"))
    for path in files:
        if path.is_file():
            target = dest / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)


def _settings(config: RunConfig) -> dict:
    return config.model_dump(
        mode="json",
        exclude={
            "output_dir",
            "resume",
            "judges_only",
            "light",
            "max_cost_usd",
            "max_investigations",
        },
    )


def save_checkpoint(config: RunConfig, manifest: FrameManifest, images: list[ImagePayload]) -> None:
    paths = {
        "observer_report.json",
        "candidate_report.json",
        "blind_reanalysis.json",
        "second_look.json",
        "second_look/review_manifest.json",
        "frame_manifest.json",
        "metadata.json",
        *(frame.path for frame in manifest.frames),
        *(sheet.path for sheet in manifest.contact_sheets),
        *(image.relative_path for image in images),
    }
    data = {
        "settings": _settings(config),
        "files": {path: file_sha256(config.output_dir / path) for path in sorted(paths)},
        "images": [[image.relative_path, image.label] for image in images],
    }
    (config.output_dir / CHECKPOINT).write_text(json.dumps(data, indent=2) + "\n")


def load_checkpoint(config: RunConfig) -> list[ImagePayload]:
    root = config.output_dir
    try:
        data = json.loads((root / CHECKPOINT).read_text())
        if data["settings"] != _settings(config):
            raise RunStopped("Pro evidence settings differ. Repeat the original clip and sampling options.")
        for name, digest in data["files"].items():
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()) or file_sha256(path) != digest:
                raise RunStopped(f"Saved Pro evidence changed: {name}")
        images = []
        for name, label in data["images"]:
            if name not in data["files"]:
                raise RunStopped("Unverified image in Pro evidence.")
            images.append(ImagePayload(name, root / name, label))
        return images
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RunStopped("Missing or invalid Pro evidence. Run --pro before --judges-only.") from exc
