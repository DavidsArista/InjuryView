from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from injury_analysis.constants import DEFAULT_MODEL, DEFAULT_MUSE_MODEL, DEFAULT_OPENAI_MODEL
from injury_analysis.errors import InjuryAnalysisError


class ClipSpec(BaseModel):
    """One local camera angle. The label is sent to the model. The path is not."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    video_path: Path
    label: str
    focus_start_s: float | None = None
    focus_end_s: float | None = None

    @model_validator(mode="after")
    def _check_clip(self) -> "ClipSpec":
        label = self.label.strip()
        if not label or "/" in label or "\\" in label:
            raise ValueError("A clip label must be a short angle name, not a file path")
        if (self.focus_start_s is None) ^ (self.focus_end_s is None):
            raise ValueError(f"{label} needs both focus times, or neither")
        if (
            self.focus_start_s is not None
            and self.focus_end_s is not None
            and self.focus_end_s <= self.focus_start_s
        ):
            raise ValueError(f"{label} focused window end must be greater than its start")
        self.label = label
        return self


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    video_path: Path
    output_dir: Path
    broad_fps: float = 4.0
    focused_fps: float = 12.0
    focus_start_s: float | None = None
    focus_end_s: float | None = None
    source_offset_s: float | None = None
    model_name: str = DEFAULT_MODEL
    provider: str = "openai"
    mock: bool = False
    resume: bool = False
    max_duration_s: float = 120.0
    max_frames: int = 80
    max_individual_images: int = 12
    frames_per_sheet: int = 6
    sheet_columns: int = 3
    stage_images: str = "cited"
    subjects: list[str] = []
    clips: list[ClipSpec] = []
    second_look: bool = False
    review_max_frames: int = 36
    pro: bool = False
    light: bool = False
    judges_only: bool = False
    full_size_crops: bool = False
    max_cost_usd: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    max_investigations: int = Field(default=2, ge=0, le=2)

    @model_validator(mode="after")
    def _check(self) -> "RunConfig":
        if self.light:
            self.pro = True
            if "max_investigations" not in self.model_fields_set:
                self.max_investigations = 0
        if self.judges_only and not self.pro:
            raise ValueError("--judges-only requires --pro")
        if self.pro:
            if "provider" in self.model_fields_set and self.provider != "muse":
                raise ValueError("Pro uses Muse for observations and Astra for decisions")
            if "model_name" in self.model_fields_set and self.model_name != DEFAULT_MUSE_MODEL:
                raise ValueError(f"Pro requires {DEFAULT_MUSE_MODEL} for cost tracking")
            self.provider = "muse"
            self.model_name = DEFAULT_MUSE_MODEL
            self.second_look = True
            if self.judges_only:
                self.resume = True
        if self.broad_fps <= 0 or self.focused_fps <= 0:
            raise ValueError("Sampling rates must be positive")
        if (self.focus_start_s is None) ^ (self.focus_end_s is None):
            raise ValueError("Provide both --focus-start and --focus-end, or neither")
        if (
            self.focus_start_s is not None
            and self.focus_end_s is not None
            and self.focus_end_s <= self.focus_start_s
        ):
            raise ValueError("Focused window end must be greater than its start")
        if self.max_duration_s <= 0:
            raise ValueError("Max duration must be positive")
        if self.max_frames < 1 or self.max_individual_images < 1:
            raise ValueError("Frame limits must be at least 1")
        if self.review_max_frames < 1:
            raise ValueError("review_max_frames must be at least 1")
        if self.frames_per_sheet < 1 or self.sheet_columns < 1:
            raise ValueError("Contact sheet layout must be positive")
        if self.provider not in {"openai", "anthropic", "muse"}:
            raise ValueError("Provider must be openai, anthropic, or muse")
        if self.stage_images not in {"cited", "all"}:
            raise ValueError("stage_images must be cited or all")
        labels = [clip.label for clip in self.clips]
        if len(labels) != len(set(labels)):
            raise ValueError("Clip labels must be unique")
        cleaned = [item.strip() for item in self.subjects if item.strip()]
        for item in cleaned:
            _reject_subject_steering(item)
        self.subjects = cleaned
        return self


_SUBJECT_STEERING = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\btore\b",
        r"\btorn\b",
        r"\bruptures?\b",
        r"\bruptured\b",
        r"\bgrades?\s*[0-9]+\b",
        r"\bdiagnos(?:is|ed|tic|e)\b",
        r"\bconfirmed\b",
        r"\btears?\b",
        r"\bstrains?\b",
        r"\bseverity\b",
        r"\bhamstrings?\b",
        r"\bachilles\b",
        r"caleb williams",
        r"youtube\.com",
        r"publicly reported",
    )
]


def _reject_subject_steering(text: str) -> None:
    for pattern in _SUBJECT_STEERING:
        if pattern.search(text):
            raise ValueError(
                "A subject line may only identify who to watch. "
                f"Remove language matching '{pattern.pattern}'."
            )


def load_project_env() -> None:
    """Load the project .env file. Variables already set in the environment stay as they are."""
    seen: set[Path] = set()
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        load_env_file(path)


def load_env_file(path: Path) -> None:
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if not key or not value:
            continue
        if os.environ.get(key):
            continue
        os.environ[key] = value


def resolve_provider(explicit: str | None) -> str:
    if explicit:
        provider = explicit.strip().lower()
    elif os.environ.get("ANALYSIS_PROVIDER"):
        provider = os.environ["ANALYSIS_PROVIDER"].strip().lower()
    elif os.environ.get("MODEL_API_KEY") or os.environ.get("MUSE_API_KEY"):
        provider = "muse"
    elif os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        provider = "anthropic"
    else:
        provider = "openai"
    if provider not in {"openai", "anthropic", "muse"}:
        raise InjuryAnalysisError("Provider must be openai, anthropic, or muse")
    return provider


def resolve_model_name(explicit: str | None, provider: str) -> str:
    if explicit:
        return explicit
    if provider == "openai":
        return os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
    if provider == "muse":
        return os.environ.get("MUSE_MODEL") or DEFAULT_MUSE_MODEL
    return os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL


def config_error(exc: Exception) -> InjuryAnalysisError:
    return InjuryAnalysisError(str(exc))


# Restrict free text that enters adaptive review prompts. A blacklist of named
# athletes cannot separate identities from visual descriptions in new cases.
_VISUAL_WORDS = frozenset("""
a an the with and or in of on at to from by his her for near between next as
player players athlete ball carrier ballcarrier runner passer quarterback qb rb
running back tight end te receiver wide wr lineman blocker defender defensive
offensive linebacker lb safety cornerback center guard tackle dl ol db de cb
returner kicker punter opponent teammate other second first target subject
holding carrying football initially starting starts standing lined up facing
run running moving toward chasing behind ahead outside inside engaged against
top bottom left right middle lower upper far side field screen frame
wearing wears has dark light bright white black red blue navy green orange
gold yellow purple brown gray grey silver pink maroon turquoise teal tan
uniform jersey shirt pants shorts helmet sleeves sleeve stripes stripe gloves
socks shoes cleats number numbers numerals no
""".split())
_ANGLE_WORDS = frozenset("""
angle clip view front back rear side field elevated wide tight end zone endzone
sideline broadcast replay overhead high low behind baseline left right center
main play walk alternate close up slow motion full long short later exit reaction
camera cam down line top bottom zoom a b c d
""".split())


def check_adaptive_metadata(config: RunConfig) -> None:
    for kind, values, vocabulary in (
        ("subject", config.subjects, _VISUAL_WORDS),
        ("angle", [c.label for c in config.clips], _ANGLE_WORDS),
    ):
        for value in values:
            words = re.findall(r"[a-z]+|[0-9]+", value.lower())
            if (not words or not re.fullmatch(r"[a-zA-Z0-9 #,._-]+", value)
                    or any(w not in vocabulary and not (w.isdigit() and len(w) <= 2) for w in words)):
                raise InjuryAnalysisError(
                    f"Use a neutral {kind} description such as 'Player 7 in white' or 'sideline'. "
                    "Use only visual descriptors, jersey numbers and camera positions."
                )
