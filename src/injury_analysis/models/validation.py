from __future__ import annotations

import re
from typing import TypeVar

from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.models.schemas import (
    CandidateReport,
    ClaimVerdict,
    EvidenceReview,
    JudgedVerdict,
    JudgeReport,
    MechanismCategory,
    NativeVerdict,
    ObserverReport,
    ObservationReportBase,
)
from injury_analysis.video.frames import FrameManifest


def validate_observer(report: ObserverReport, manifest: FrameManifest) -> list[str]:
    errors: list[str] = []
    ids = [item.observation_id for item in report.observations]
    if len(ids) != len(set(ids)):
        errors.append("observation_id values must be unique")
    known = set(manifest.by_id())
    for observation in report.observations:
        unknown = [frame_id for frame_id in observation.supporting_frame_ids if frame_id not in known]
        if unknown:
            errors.append(
                f"{observation.observation_id} cites unknown frame IDs: {', '.join(unknown)}"
            )
        errors.extend(_one_angle(observation.observation_id, observation.supporting_frame_ids, manifest))
        errors.extend(_lint(observation.observation_id, _strings(observation)))
    errors.extend(_lint("summary", [report.summary, *report.global_visibility_limitations]))
    for index, window in enumerate(getattr(report, "review_windows", []), start=1):
        errors.extend(_review_window_errors(f"review_windows[{index}]", window, manifest))
    return errors


def _review_window_errors(label: str, window, manifest: FrameManifest) -> list[str]:
    known = manifest.by_id()
    cited = [window.anchor_frame_id, *window.frame_ids]
    unknown = [frame_id for frame_id in cited if frame_id not in known]
    if unknown:
        return [f"{label} cites unknown frame IDs: {', '.join(dict.fromkeys(unknown))}"]
    errors = _one_angle(label, cited, manifest)
    errors.extend(_lint(label, [window.reason]))
    return errors


def validate_candidate(
    report: CandidateReport,
    manifest: FrameManifest,
    observer: ObserverReport,
) -> list[str]:
    errors: list[str] = []
    known_frames = set(manifest.by_id())
    known_observations = {item.observation_id for item in observer.observations}
    insufficient = [
        item for item in report.candidates if item.category == MechanismCategory.INSUFFICIENT
    ]
    if len(insufficient) != 1:
        errors.append("Include exactly one candidate with category insufficient_visual_evidence")
    candidate_ids = [item.candidate_id for item in report.candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        errors.append("candidate_id values must be unique")
    for candidate in report.candidates:
        if not candidate.frame_ids:
            errors.append(f"{candidate.candidate_id} must cite frame IDs")
        if candidate.category != MechanismCategory.INSUFFICIENT and not candidate.observation_ids:
            errors.append(f"{candidate.candidate_id} must cite observation IDs")
        for observation_id in candidate.observation_ids:
            if observation_id not in known_observations:
                errors.append(f"{candidate.candidate_id} cites unknown observation ID {observation_id}")
        unknown_frames = [frame_id for frame_id in candidate.frame_ids if frame_id not in known_frames]
        if unknown_frames:
            errors.append(
                f"{candidate.candidate_id} cites unknown frame IDs: {', '.join(unknown_frames)}"
            )
        for link in [*candidate.supporting_evidence, *candidate.weakening_evidence]:
            if link.observation_id not in known_observations:
                errors.append(
                    f"{candidate.candidate_id} evidence cites unknown observation ID {link.observation_id}"
                )
            missing = [frame_id for frame_id in link.frame_ids if frame_id not in known_frames]
            if missing:
                errors.append(
                    f"{candidate.candidate_id} evidence cites unknown frame IDs: {', '.join(missing)}"
                )
        errors.extend(_lint(candidate.candidate_id, _strings(candidate)))
    errors.extend(_lint("summary", [report.summary, *report.notes]))
    return errors


def validate_judge(report: JudgeReport, manifest: FrameManifest) -> list[str]:
    errors: list[str] = []
    known = set(manifest.by_id())
    claim_ids = [item.claim_id for item in report.claim_assessments]
    if len(claim_ids) != len(set(claim_ids)):
        errors.append("claim_id values must be unique")
    for claim in report.claim_assessments:
        unknown = [frame_id for frame_id in claim.frame_ids if frame_id not in known]
        if unknown:
            errors.append(f"{claim.claim_id} cites unknown frame IDs: {', '.join(unknown)}")
        errors.extend(_one_angle(claim.claim_id, claim.frame_ids, manifest))
        errors.extend(_lint(claim.claim_id, _strings(claim)))
    errors.extend(
        _lint(
            "judge",
            [
                *report.reproduced_by_both_passes,
                *report.only_in_first_pass,
                *report.only_in_second_pass,
                *report.timestamp_disagreements,
                *report.body_side_disagreements,
                *report.unsupported_claims,
                *report.missing_plausible_alternatives,
                report.ranking_rationale,
                *report.limitations,
            ],
        )
    )
    return errors


def _one_angle(label: str, frame_ids: list[str], manifest: FrameManifest) -> list[str]:
    angles = {
        manifest.frame(frame_id).clip_id
        for frame_id in frame_ids
        if frame_id in manifest.by_id() and manifest.frame(frame_id).clip_id
    }
    if len(angles) > 1:
        return [
            f"{label} cites frames from more than one angle ({', '.join(sorted(angles))}). "
            "Cite one angle per item. Each angle has its own clock."
        ]
    return []


def authoritative_span(
    proposed_start: float,
    proposed_end: float,
    frame_ids: list[str],
    manifest: FrameManifest,
) -> tuple[float, float, str | None]:
    frames = [manifest.frame(frame_id) for frame_id in frame_ids]
    angles = {frame.clip_id for frame in frames if frame.clip_id}
    if len(angles) > 1:
        # Validation rejects these before binding. Never fall back to model-generated times.
        raise InjuryAnalysisError(
            "Cannot bind one time span to frames from "
            + ", ".join(sorted(angles))
            + ". Those angles do not share a clock."
        )
    times = [frame.time_s for frame in frames]
    start = min(times)
    end = max(times)
    note = None
    if abs(proposed_start - start) > 0.05 or abs(proposed_end - end) > 0.05:
        cited = ", ".join(frame_ids)
        note = (
            f"model times {proposed_start:.3f}-{proposed_end:.3f} replaced with "
            f"presentation timestamps {start:.3f}-{end:.3f} from {cited}"
        )
    return start, end, note


_Observed = TypeVar("_Observed", bound=ObservationReportBase)


def bind_observer(report: _Observed, manifest: FrameManifest) -> tuple[_Observed, list[str]]:
    notes: list[str] = []
    updated = []
    for observation in report.observations:
        start, end, note = authoritative_span(
            observation.start_time_s,
            observation.end_time_s,
            observation.supporting_frame_ids,
            manifest,
        )
        if note:
            notes.append(f"{observation.observation_id}: {note}")
        updated.append(observation.model_copy(update={"start_time_s": start, "end_time_s": end}))
    return report.model_copy(update={"observations": updated}), notes


def bind_judge(report: JudgeReport, manifest: FrameManifest) -> tuple[JudgeReport, list[str]]:
    notes: list[str] = []
    updated = []
    for claim in report.claim_assessments:
        start, end, note = authoritative_span(
            claim.start_time_s,
            claim.end_time_s,
            claim.frame_ids,
            manifest,
        )
        if note:
            notes.append(f"{claim.claim_id}: {note}")
        updated.append(claim.model_copy(update={"start_time_s": start, "end_time_s": end}))
    return report.model_copy(update={"claim_assessments": updated}), notes


# Terms the diagnostic lint looks for. Kept in one place so the negation rules below
# cover every term the lint can flag.
_TERMS = (
    r"tore", r"torn", r"ruptures?", r"ruptured", r"grades?\s*[0-9]+", r"diagnos(?:is|ed|tic|e)",
    r"confirmed", r"tears?", r"strains?", r"severity", r"surgery", r"MRI", r"this confirms",
    r"tissue damage", r"recovery time", r"definitely",
)
_DIAGNOSTIC_PATTERNS = [re.compile(rf"\b{term}\b", re.IGNORECASE) for term in _TERMS]
_DIAGNOSTIC_TERMS = "|".join(_TERMS)
_NEGATORS = (
    r"not|no|never|without|cannot|can't|cant|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
    r"neither|nor|none|nothing|unable|lacks?|lacking|insufficient|beyond"
)
# A negation reaches at most four words and never past a comma or a conjunction, so
# "no contact and the hamstring is torn" is still flagged.
_CLAUSE_WORD = r"\s+(?!(?:and|but|while|although|though|yet|so|because|doubt|question|doubting|only)\b)[\w/-]+"
# "cannot show tissue damage", "no visible tear", "without a confirmed ..."
_NEGATED_BEFORE = re.compile(
    rf"\b(?:{_NEGATORS})\b(?:{_CLAUSE_WORD}){{0,4}}?\s+\b(?:{_DIAGNOSTIC_TERMS})\b",
    re.IGNORECASE,
)
# "tissue damage cannot be determined", "severity is not visible", "a tear was not seen".
# Requires a verb before the negation so "torn, not strained" is still flagged.
_NEGATED_AFTER = re.compile(
    rf"\b(?:{_DIAGNOSTIC_TERMS})\b\s+"
    r"(?:cannot|can't|could\s+not|is\s+not|are\s+not|was\s+not|were\s+not|isn't|aren't|"
    r"wasn't|weren't|would\s+not|will\s+not|is\s+never|remains?\s+(?:unknown|unclear|undetermined))\b",
    re.IGNORECASE,
)
# "would require MRI", "needs imaging or a diagnosis to ..." describe what video cannot do.
_REQUIRES_OUTSIDE_EVIDENCE = re.compile(
    r"\b(?:requires?|required|needs?|needed|would\s+need)\b(?:\s+[\w/-]+){0,3}?\s+"
    r"\b(?:MRI|imaging|diagnos(?:is|tic|e)|clinical)\b",
    re.IGNORECASE,
)


def strip_negated_terms(text: str) -> str:
    """Remove phrases where a diagnostic term is denied or deferred, so the lint only sees assertions.

    Models that follow the instructions write cautious sentences such as "video cannot show
    tissue damage". Those must not trigger a retry; "the hamstring is torn" must.
    """
    cleaned = _REQUIRES_OUTSIDE_EVIDENCE.sub(" ", text)
    cleaned = _NEGATED_BEFORE.sub(" ", cleaned)
    cleaned = _NEGATED_AFTER.sub(" ", cleaned)
    return re.sub(r"\bunconfirmed\b", " ", cleaned, flags=re.IGNORECASE)


def _lint(label: str, texts: list[str]) -> list[str]:
    errors: list[str] = []
    for text in texts:
        cleaned = strip_negated_terms(text)
        for pattern in _DIAGNOSTIC_PATTERNS:
            if pattern.search(cleaned):
                errors.append(
                    f"{label} contains diagnostic language matching '{pattern.pattern}'. "
                    "Describe visible movement or a mechanism pattern only."
                )
                break
    return errors


def _strings(model) -> list[str]:
    return _collect(model.model_dump(mode="json"))


def _collect(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        collected: list[str] = []
        for item in value:
            collected.extend(_collect(item))
        return collected
    if isinstance(value, dict):
        collected = []
        for item in value.values():
            collected.extend(_collect(item))
        return collected
    return []


def validate_review(review, shown: FrameManifest, anchors: set[str]) -> list[str]:
    errors = _lint("evidence review", _strings(review))
    for finding in review.findings:
        errors.extend(_one_angle("finding", finding.frame_ids, shown))
        if set(finding.frame_ids) - shown.by_id().keys():
            errors.append("A finding cites a frame outside the supplied window.")
        errors.extend(_check_text_ids([finding.claim, finding.rationale], set(finding.frame_ids)))
    if review.request and review.request.anchor_frame_id not in anchors:
        errors.append("Choose an unused eligible anchor frame or return a null request.")
    return errors


def mentioned_frame_ids(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\b[fr]\d{3,}\b", text)))


def _check_text_ids(texts: list[str], allowed: set[str]) -> list[str]:
    mentioned = set(mentioned_frame_ids(" ".join(texts)))
    return [f"Uncited frame references: {sorted(mentioned - allowed)}"] if mentioned - allowed else []


def validate_verdict(verdict, shown: FrameManifest) -> list[str]:
    errors = _lint("final verdict", _strings(verdict))
    categories = [item.category for item in verdict.ranking]
    if len(set(categories)) != len(categories) or MechanismCategory.INSUFFICIENT not in categories:
        errors.append("Use distinct categories, including insufficient_visual_evidence exactly once.")
    cited = set()
    for item in verdict.ranking:
        cited.update(item.frame_ids)
        errors.extend(_check_text_ids([item.name, item.support, item.contrary_evidence], set(item.frame_ids)))
    if cited - shown.by_id().keys():
        errors.append("Rankings cite unknown frame IDs.")
    errors.extend(_check_text_ids(_strings(verdict), cited))
    return errors


# A specific injury may be named only as a qualified hypothesis. Keep the shared
# observation and Pro checks intact, including the diagnostic language restrictions.
_HYPOTHESIS_NAME = re.compile(r"Possible [A-Za-z][A-Za-z0-9 /'’()\-]*", re.IGNORECASE)
_INJURY_TERMS = re.compile(r"\b(?:torn|tears?|ruptures?|ruptured|strains?)\b", re.IGNORECASE)
_NON_HYPOTHESIS = re.compile(
    r"\b(?:insufficient|inconclusive|unknown|unclear|indeterminate|no injury|no evidence|"
    r"fall|tackle|loss of balance|certain|definite|proven|proves?|confirms?|is|was|has|suffered)\b",
    re.IGNORECASE,
)
_NATIVE_INJURY_WORDS = re.compile(
    r"\b(?:sprain|fracture|dislocation|concussion|contusion|avulsion)s?\b|\b(?:sprained|fractured|dislocated)\b",
    re.IGNORECASE,
)


def validate_native_investigation(review: EvidenceReview, shown: FrameManifest) -> list[str]:
    errors = validate_review(review, shown, set())
    cited = {frame for finding in review.findings for frame in finding.frame_ids}
    errors.extend(_check_text_ids(review.limitations, cited))
    hints = re.compile(
        r"\b(?:injur(?:y|ies|ed)|diagnos\w*|ACL|PCL|MCL|LCL|Achilles|ligament\w*|"
        r"menisc\w*|tendon\w*|hypothes\w*|rank(?:ed|ing)?|tear\w*|torn|ruptur\w*|strain\w*)\b",
        re.IGNORECASE,
    )
    if any(hints.search(s) or _NATIVE_INJURY_WORDS.search(s) for s in _strings(review)):
        errors.append("Give only visible movement and limitations. Omit injury labels, tissues and rankings.")
    return errors


def validate_native_verdict(
    verdict: NativeVerdict, shown: FrameManifest, review: EvidenceReview
) -> list[str]:
    errors = validate_review(review, shown, set())
    findings = review.findings
    if not verdict.ranking and verdict.evidence_sufficiency != "inconclusive":
        errors.append("An empty ranking requires inconclusive evidence.")
    if verdict.evidence_sufficiency != "supports_leading_hypothesis" and not (
        verdict.evidence_needed and verdict.evidence_needed[0].strip()
    ):
        errors.append("Give the most useful missing observation and what it would resolve in evidence_needed.")

    supported = {
        frame_id for finding in findings
        if finding.verdict in (ClaimVerdict.DIRECTLY_SUPPORTED, ClaimVerdict.PARTIALLY_SUPPORTED)
        for frame_id in finding.frame_ids
    }
    if verdict.ranking and verdict.evidence_sufficiency != "inconclusive":
        key_frames = set(mentioned_frame_ids(verdict.rationale))
        if not key_frames.intersection(verdict.ranking[0].frame_ids, supported):
            errors.append(
                "Explain the visual preference with a frame ID in the rationale shared by the first hypothesis "
                "and a supported finding. If there is no distinguishing clue, use inconclusive."
            )
    known = shown.by_id().keys()
    cited = {frame_id for finding in findings for frame_id in finding.frame_ids}
    if isinstance(verdict, JudgedVerdict):
        for key in ("location", "mechanism", "structure"):
            assessment = getattr(verdict, key)
            ids = set(assessment.frame_ids)
            if ids - known:
                errors.append(f"{key} cites unknown frame IDs.")
            if (assessment.value is None) != (assessment.confidence is None) or assessment.value == "":
                errors.append(f"{key} requires both a value and confidence, or null for both.")
            if assessment.value is not None and not ids & supported:
                errors.append(f"{key} must cite a supported finding for an interpretation.")
            errors.extend(_check_text_ids(_strings(assessment), ids))
            cited.update(ids)
        if verdict.structure.value is not None and not verdict.ranking:
            errors.append("Abstention requires an undetermined structure.")
    prose = _collect(verdict.model_dump(mode="json", exclude={"ranking"}))
    evidence_text = [*prose, *_strings(review)]
    names = set()
    for index, item in enumerate(verdict.ranking, 1):
        label = f"Hypothesis {index}"
        if not _HYPOTHESIS_NAME.fullmatch(item.name) or _NON_HYPOTHESIS.search(item.name):
            errors.append(f"{label} needs a short injury label starting with 'Possible '. Omit non-injuries.")
        name = " ".join(item.name.casefold().split())
        if name in names:
            errors.append("Rank each injury hypothesis only once.")
        names.add(name)
        errors.extend(_lint(label, [_INJURY_TERMS.sub("", item.name)]))
        details = [item.support, item.contrary_evidence, item.missing_evidence]
        evidence_text.extend(details)
        errors.extend(_lint(label, details))
        ids = set(item.frame_ids)
        if ids - known:
            errors.append(f"{label} cites unknown frame IDs.")
        if not ids & supported:
            errors.append(f"{label} must cite a directly or partially supported finding's frame.")
        errors.extend(_check_text_ids(_strings(item), ids))
        cited.update(ids)
    if any(_NATIVE_INJURY_WORDS.search(text) for text in evidence_text):
        errors.append("Keep specific injury terms in qualified hypothesis names. Describe visible evidence elsewhere.")
    errors.extend(_lint("native verdict", prose))
    errors.extend(_check_text_ids([*prose, *review.limitations], cited))
    return errors
