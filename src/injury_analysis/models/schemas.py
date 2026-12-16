from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Phase(str, Enum):
    BEFORE = "before_anomaly"
    ONSET = "onset"
    DESCENT = "descent_or_loss_of_movement"
    IMMEDIATE_REACTION = "immediate_reaction"
    POST_EVENT = "post_event"


class ContactStatus(str, Enum):
    DIRECT = "direct"
    INDIRECT = "indirect"
    NO_VISIBLE_CONTACT = "no_visible_contact"
    UNCLEAR = "unclear"


class StatementKind(str, Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"


class Confidence(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class BodySide(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDLINE = "midline"
    BILATERAL = "bilateral"
    UNCLEAR = "unclear"
    NOT_APPLICABLE = "not_applicable"


class MechanismCategory(str, Enum):
    POSTERIOR_THIGH_HAMSTRING = "posterior_thigh_hamstring_pattern"
    CALF_ACHILLES = "calf_achilles_complex_pattern"
    KNEE = "knee_related_pattern"
    ANKLE_FOOT = "ankle_foot_pattern"
    CRAMP = "cramp_or_transient_muscular_event"
    INSUFFICIENT = "insufficient_visual_evidence"
    OTHER = "other_visible_pattern"


class ClaimVerdict(str, Enum):
    DIRECTLY_SUPPORTED = "directly_supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    NOT_VISIBLE = "not_visible"
    INTERPRETATION_AS_OBSERVATION = "interpretation_presented_as_observation"


class RankingDecision(str, Enum):
    RETAIN = "retain"
    CHANGE = "change"
    INCONCLUSIVE = "inconclusive"


class Observation(APIModel):
    observation_id: str = Field(min_length=1, description="Unique ID within this report, such as o001.")
    start_time_s: float = Field(description="Clip-relative seconds. Use only a timestamp printed for a cited frame.")
    end_time_s: float = Field(description="Clip-relative seconds. Use only a timestamp printed for a cited frame.")
    phase: Phase
    player: str = Field(min_length=1, description="Who is visible, or 'unclear'.")
    body_region: str = Field(min_length=1, description="Plain-language body region. No diagnosis.")
    body_side: BodySide
    visible_movement: str = Field(min_length=1, description="Literal visible movement. No diagnosis, grade, or tissue claim.")
    contact_status: ContactStatus
    supporting_frame_ids: list[str] = Field(min_length=1)
    confidence: Confidence
    visibility_limitations: list[str] = Field(default_factory=list)
    statement_kind: StatementKind


class LowerBodyBox(APIModel):
    """Hips-to-feet region of the followed player on one frame, as fractions of the frame size."""

    x_min: float = Field(ge=0, le=1, description="Left edge. 0 is the left side of the frame.")
    y_min: float = Field(ge=0, le=1, description="Top edge. 0 is the top of the frame.")
    x_max: float = Field(ge=0, le=1, description="Right edge. 1 is the right side of the frame.")
    y_max: float = Field(ge=0, le=1, description="Bottom edge. 1 is the bottom of the frame.")

    @model_validator(mode="after")
    def _ordered(self) -> "LowerBodyBox":
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("lower_body_box needs x_max > x_min and y_max > y_min")
        return self


class ReviewWindow(APIModel):
    """A moment on one angle that deserves a closer look at full resolution."""

    anchor_frame_id: str = Field(
        min_length=1,
        description="The frame where the step, foot plant, or push-off is best seen. Its angle is the window's angle.",
    )
    frame_ids: list[str] = Field(
        min_length=1,
        description="Frames on the same angle that bracket the moment, earliest first: the frame before the change through the frame after it.",
    )
    lower_body_box: LowerBodyBox | None = Field(
        default=None,
        description="On the anchor frame, the followed player's hips to feet. Null when that region is not visible.",
    )
    reason: str = Field(
        min_length=1,
        description="The visible movement that makes this moment worth a closer look. No diagnosis.",
    )


class ObservationReportBase(APIModel):
    summary: str = Field(min_length=1)
    observations: list[Observation] = Field(min_length=1)
    phases_not_visible: list[Phase] = Field(default_factory=list)
    global_visibility_limitations: list[str] = Field(default_factory=list)


class ObserverReport(ObservationReportBase):
    review_windows: list[ReviewWindow] = Field(
        default_factory=list,
        description=(
            "Moments for a full-resolution second look, most important first. Each angle nominates "
            "its own moments from its own frames."
        ),
    )


class SecondLookReport(ObservationReportBase):
    """Observations from consecutive full-resolution frames of one review window on one angle."""


class EvidenceLink(APIModel):
    observation_id: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)
    note: str = Field(min_length=1)


class Candidate(APIModel):
    candidate_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: MechanismCategory
    mechanism_description: str = Field(
        min_length=1,
        description="A visible-mechanism hypothesis. Do not claim confirmed tissue damage, grade, or recovery time.",
    )
    supporting_evidence: list[EvidenceLink] = Field(default_factory=list)
    weakening_evidence: list[EvidenceLink] = Field(default_factory=list)
    distinguishing_evidence_needed: list[str] = Field(min_length=1)
    confidence: Confidence
    observation_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    unsupported_assumptions: list[str] = Field(default_factory=list)


class CandidateReport(APIModel):
    summary: str = Field(min_length=1)
    candidates: list[Candidate] = Field(min_length=1, description="Ordered from most plausible to least plausible.")
    notes: list[str] = Field(default_factory=list)


class ClaimAssessment(APIModel):
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    verdict: ClaimVerdict
    rationale: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)
    start_time_s: float
    end_time_s: float
    related_observation_ids: list[str] = Field(default_factory=list)


class JudgeReport(APIModel):
    claim_assessments: list[ClaimAssessment] = Field(min_length=1)
    reproduced_by_both_passes: list[str] = Field(default_factory=list)
    only_in_first_pass: list[str] = Field(default_factory=list)
    only_in_second_pass: list[str] = Field(default_factory=list)
    timestamp_disagreements: list[str] = Field(default_factory=list)
    body_side_disagreements: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_plausible_alternatives: list[str] = Field(default_factory=list)
    ranking_decision: RankingDecision
    ranking_rationale: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


Producer = Literal["mock", "anthropic", "openai", "muse"]


class ObserverArtifact(ObserverReport):
    producer: Producer
    model_name: str
    timestamp_authority: Literal["video_presentation_timestamp"]
    input_fingerprint: str | None = Field(
        default=None,
        description="Hash of the request that produced this artifact. Resume reuses an artifact only on an exact match.",
    )
    timestamp_adjustments: list[str] = Field(default_factory=list)


class CandidateArtifact(CandidateReport):
    producer: Producer
    model_name: str
    timestamp_authority: Literal["video_presentation_timestamp"]
    input_fingerprint: str | None = Field(
        default=None,
        description="Hash of the request that produced this artifact. Resume reuses an artifact only on an exact match.",
    )


class Finding(APIModel):
    claim: str = Field(min_length=1)
    verdict: ClaimVerdict
    rationale: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)


class Investigation(APIModel):
    anchor_frame_id: str = Field(description="One broad frame ID on the desired angle.")
    lower_body_box: LowerBodyBox | None
    reason: str = Field(min_length=1)


class EvidenceReview(APIModel):
    findings: list[Finding] = Field(min_length=1)
    limitations: list[str]
    request: Investigation | None


class RankedPattern(APIModel):
    category: MechanismCategory
    name: str = Field(min_length=1)
    confidence: Confidence
    support: str = Field(min_length=1)
    contrary_evidence: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)


class FinalVerdict(APIModel):
    ranking: list[RankedPattern] = Field(min_length=1)
    rationale: str = Field(min_length=1)
    rejected_assumptions: list[str]
    unresolved_questions: list[str]
    evidence_needed: list[str]


class InjuryHypothesis(APIModel):
    name: str = Field(min_length=1, description="Short injury label starting with 'Possible '. Include side if visible.")
    confidence: Confidence
    support: str = Field(min_length=1)
    contrary_evidence: str = Field(min_length=1)
    missing_evidence: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)


class NativeVerdict(APIModel):
    observed_movement: str = Field(min_length=1)
    ranking: list[InjuryHypothesis] = Field(
        description="Injury hypotheses by relative visual support. An empty list means abstention."
    )
    evidence_sufficiency: Literal["inconclusive", "suggestive", "supports_leading_hypothesis"] = Field(
        description="How well visible features separate the leading hypothesis from competing explanations."
    )
    rationale: str = Field(
        min_length=1,
        description="Compare the strongest competing explanation. Cite the key fNNN frames for any preference.",
    )
    rejected_assumptions: list[str]
    unresolved_questions: list[str]
    evidence_needed: list[str] = Field(description="Most useful missing observation first, with what it would resolve.")


class VisualAssessment(APIModel):
    value: str | None = Field(description="Short visual interpretation, or null if undetermined.")
    confidence: Confidence | None = Field(description="Confidence in this interpretation, null if undetermined.")
    rationale: str = Field(min_length=1)
    frame_ids: list[str] = Field(min_length=1)


class JudgedVerdict(NativeVerdict):
    location: VisualAssessment
    mechanism: VisualAssessment
    structure: VisualAssessment


class JudgeArtifact(JudgeReport):
    final_verdict: FinalVerdict | None = None
    producer: Producer
    model_name: str
    timestamp_authority: Literal["video_presentation_timestamp"]
    input_fingerprint: str | None = Field(
        default=None,
        description="Hash of the request that produced this artifact. Resume reuses an artifact only on an exact match.",
    )
    timestamp_adjustments: list[str] = Field(default_factory=list)


class SecondLookWindow(APIModel):
    """One review window: how it was chosen, what was sent, and what came back."""

    clip_id: str = ""
    window_source: Literal["nominated", "onset_fallback"]
    anchor_frame_id: str = Field(description="Frame in frame_manifest.json that anchored this window.")
    start_time_s: float
    end_time_s: float
    crop_box: LowerBodyBox | None = Field(
        default=None,
        description="Padded crop actually used, as fractions of the frame. Null means whole frames were tiled.",
    )
    frame_ids: list[str] = Field(description="Review frames in second_look/review_manifest.json, in time order.")
    trimmed_frames: int = Field(default=0, description="Frames in the window left out by the review frame cap.")
    reason: str = ""
    report: SecondLookReport
    input_fingerprint: str | None = None
    timestamp_adjustments: list[str] = Field(default_factory=list)


class SecondLookArtifact(APIModel):
    producer: Producer
    model_name: str
    timestamp_authority: Literal["video_presentation_timestamp"]
    windows: list[SecondLookWindow] = Field(default_factory=list)
    angles_not_reviewed: list[str] = Field(
        default_factory=list,
        description="Angles with neither a nominated window nor an onset observation, with the reason.",
    )
