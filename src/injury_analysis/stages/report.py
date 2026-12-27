from __future__ import annotations

from injury_analysis.constants import DISCLAIMER
from injury_analysis.models.schemas import (
    CandidateArtifact,
    Confidence,
    JudgeArtifact,
    MechanismCategory,
    ObserverArtifact,
    RankingDecision,
    SecondLookArtifact,
    StatementKind,
)
from injury_analysis.stages.compare import PassComparison, compare_observations
from injury_analysis.video.frames import FrameManifest
from injury_analysis.video.metadata import VideoMetadata


def render_report(
    metadata: VideoMetadata,
    manifest: FrameManifest,
    observer: ObserverArtifact,
    candidate: CandidateArtifact,
    blind: ObserverArtifact,
    judge: JudgeArtifact,
    subjects: list[str] | None = None,
    stage_frames: dict[str, int] | None = None,
    second_look: SecondLookArtifact | None = None,
    review_manifest: FrameManifest | None = None,
    decision_manifest: FrameManifest | None = None,
) -> str:
    subject_lines = subjects or []
    cited = decision_manifest or manifest
    pro = judge.final_verdict is not None
    comparison = compare_observations(observer, blind, manifest)
    offset = metadata.source_offset_s
    sections = [
        _header(observer),
        *_uncertainty_summary(candidate, judge),
        _metadata_section(metadata, manifest, subject_lines),
        _timeline_section(observer, manifest, offset),
        _observation_section(observer, blind, manifest, offset),
        *(
            [_second_look_section(second_look, review_manifest, manifest, offset, pro)]
            if second_look is not None and review_manifest is not None
            else []
        ),
        _candidate_section(candidate, cited, offset, pro),
        _evidence_section(candidate, cited, offset),
        _review_section(comparison, judge, cited, offset, subject_lines),
        _disputed_section(judge),
        _conclusion_section(candidate, judge, cited, offset),
        _limitations_section(metadata, manifest, observer, blind, judge, stage_frames or {}, second_look),
    ]
    return "\n\n".join(sections).rstrip() + "\n"


_PATTERN_LABELS = {
    MechanismCategory.KNEE: "Knee",
    MechanismCategory.CALF_ACHILLES: "Calf / Achilles",
    MechanismCategory.POSTERIOR_THIGH_HAMSTRING: "Hamstring",
    MechanismCategory.ANKLE_FOOT: "Ankle / foot",
    MechanismCategory.CRAMP: "Cramp or transient muscle event",
}


def _uncertainty_summary(candidate: CandidateArtifact, judge: JudgeArtifact) -> list[str]:
    """Explain a non-decision without treating the submitted ranking as the verdict."""
    verdict = judge.final_verdict
    leading = verdict.ranking[0] if verdict else candidate.candidates[0]
    if (
        judge.ranking_decision != RankingDecision.INCONCLUSIVE
        and leading.category != MechanismCategory.INSUFFICIENT
    ):
        return []

    lines = [
        "## Inconclusive verdict",
        "",
        "The footage does not establish what caused the movement change.",
        "",
        verdict.rationale if verdict else judge.ranking_rationale,
        "",
    ]
    assessed = set()
    rows = []
    if verdict:
        for item in verdict.ranking:
            assessed.add(item.category)
            if item.category == MechanismCategory.INSUFFICIENT:
                continue
            if item.category == MechanismCategory.OTHER:
                lines.extend([
                    f"**Movement pattern · {item.confidence.value} confidence** — {item.name}",
                    item.contrary_evidence,
                    "",
                ])
                continue
            label = _PATTERN_LABELS.get(item.category, item.name)
            rows.append((f"**{label}** — {item.name}", item.confidence.value, item.support, item.contrary_evidence))

    if rows:
        lines.extend([
            "### Explanations the final judge considered",
            "",
            "| Possible mechanism | Confidence | Why it came up | What limits confidence |",
            "| --- | --- | --- | --- |",
        ])
        lines.extend("| " + " | ".join(map(_cell, row)) + " |" for row in rows)
        lines.append("")

    # Older judges and some saved Pro verdicts don't discuss every proposal.
    preliminary = [
        item for item in candidate.candidates
        if item.category != MechanismCategory.INSUFFICIENT and item.category not in assessed
    ]
    if preliminary:
        lines.extend([
            "### Preliminary suggestions without a separate final assessment",
            "",
            "The confidence and reasoning below come from the preliminary analysis.",
            "",
        ])
        for proposal in preliminary:
            support = " ".join(link.note for link in proposal.supporting_evidence) or proposal.mechanism_description
            limits = [link.note for link in proposal.weakening_evidence] + proposal.unsupported_assumptions
            lines.extend([
                f"**{proposal.name}** · {proposal.confidence.value} preliminary confidence",
                "",
                f"- Why it came up — {support}",
            ])
            if limits:
                lines.append(f"- What limits confidence — {' '.join(limits)}")
            lines.extend([f"- Missing evidence — {' '.join(proposal.distinguishing_evidence_needed)}", ""])
    if not rows and not preliminary:
        lines.extend(["No specific alternative mechanism was proposed.", ""])
    lines.append("See sections 5 and 8 for the frame citations and evidence gaps.")
    return ["\n".join(lines)]


def _header(observer: ObserverArtifact) -> str:
    lines = [f"> {DISCLAIMER}"]
    if observer.producer == "mock":
        lines.append(
            "> Analysis source: mock fixture. The observations below were not produced by a "
            "vision model and are not a reading of the video."
        )
    return "\n".join(lines)


def _metadata_section(metadata: VideoMetadata, manifest: FrameManifest, subjects: list[str]) -> str:
    focus = "not configured"
    if manifest.focus_start_s is not None and manifest.focus_end_s is not None:
        focus = f"{manifest.focus_start_s:.2f}–{manifest.focus_end_s:.2f}s"
    offset = "not supplied" if metadata.source_offset_s is None else f"{metadata.source_offset_s:.3f}s"
    rows = [
        ("File", metadata.video_path),
        ("Duration", f"{metadata.duration_s:.3f}s"),
        ("Resolution", f"{metadata.width}x{metadata.height}"),
        ("Frame rate", f"{metadata.frame_rate:.6f} ({metadata.frame_rate_raw})"),
        ("Time base", metadata.time_base),
        ("Codec", metadata.codec_name),
        ("Container start", f"{metadata.container_start_s:.6f}s"),
        ("Probed frames", str(metadata.probed_frame_count)),
        ("Extracted frames", str(len(manifest.frames))),
        ("Broad sampling", f"{manifest.broad_fps:g} fps"),
        ("Focused sampling", f"{manifest.focused_fps:g} fps"),
        ("Focused window", focus),
        ("Source offset", offset),
        ("Subject to follow", _subject_label(subjects)),
        ("Timestamp authority", "presentation timestamps of the cited frames, relative to this clip"),
    ]
    lines = ["## 1. Video metadata", ""]
    if len(manifest.clips) > 1:
        lines.append("These angles were analyzed together. Each angle has its own clock.")
        lines.append("")
        for clip in manifest.clips:
            window = "not configured"
            if clip.focus_start_s is not None and clip.focus_end_s is not None:
                window = f"{clip.focus_start_s:.2f}–{clip.focus_end_s:.2f}s"
            lines.append(f"- **{clip.clip_id}:** {clip.video_path}")
            lines.append(f"  - Duration: {clip.duration_s:.3f}s")
            lines.append(f"  - Frame rate: {clip.frame_rate:.6f}")
            lines.append(f"  - Focused window: {window}")
        lines.append(f"- **Extracted frames:** {len(manifest.frames)}")
        lines.append(f"- **Broad sampling:** {manifest.broad_fps:g} fps")
        lines.append(f"- **Focused sampling:** {manifest.focused_fps:g} fps")
        lines.append("- **Timestamp authority:** presentation timestamps of the cited frames, on that angle's own clock")
        return "\n".join(lines)
    for label, value in rows:
        lines.append(f"- **{label}:** {value}")
    return "\n".join(lines)


def _timeline_section(observer: ObserverArtifact, manifest: FrameManifest, offset: float | None) -> str:
    lines = [
        "## 2. Timestamped movement timeline",
        "",
        "| Time | Phase | Label | Body side | Movement | Frames |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for observation in sorted(observer.observations, key=lambda item: (item.start_time_s, item.observation_id)):
        lines.append(
            "| {time} | {phase} | {label} | {side} | {movement} | {frames} |".format(
                time=_span(observation.start_time_s, observation.end_time_s, offset),
                phase=observation.phase.value,
                label=_kind(observation.statement_kind),
                side=observation.body_side.value,
                movement=_cell(observation.visible_movement),
                frames=_cell(", ".join(observation.supporting_frame_ids)),
            )
        )
    return "\n".join(lines)


def _observation_section(
    observer: ObserverArtifact,
    blind: ObserverArtifact,
    manifest: FrameManifest,
    offset: float | None,
) -> str:
    lines = ["## 3. Contact and movement observations", ""]
    lines.append("### First observer pass")
    lines.append("")
    lines.extend(_observation_bullets(observer, manifest, offset))
    lines.append("")
    lines.append("### Blind second observer pass")
    lines.append("")
    lines.extend(_observation_bullets(blind, manifest, offset))
    return "\n".join(lines)


def _observation_bullets(report: ObserverArtifact, manifest: FrameManifest, offset: float | None) -> list[str]:
    lines = [
        f"Producer: {report.producer} ({report.model_name}).",
        "",
        report.summary,
        "",
    ]
    for observation in report.observations:
        citations = _cite(observation.supporting_frame_ids, manifest, offset)
        limitations = "; ".join(item.rstrip(".") for item in observation.visibility_limitations) or "none recorded"
        lines.append(
            f"- `{observation.observation_id}` {_kind(observation.statement_kind)} "
            f"{_span(observation.start_time_s, observation.end_time_s, offset)} "
            f"phase `{observation.phase.value}`, {observation.player}, "
            f"{observation.body_region} ({observation.body_side.value}). "
            f"{observation.visible_movement} "
            f"Contact: `{observation.contact_status.value}`. "
            f"Confidence: {observation.confidence.value}. "
            f"Limitations: {limitations}. Frames: {citations}."
        )
    if report.phases_not_visible:
        missing = ", ".join(phase.value for phase in report.phases_not_visible)
        lines.append("")
        lines.append(f"Phases not covered by this pass: {missing}.")
    return lines


def _second_look_section(
    artifact: SecondLookArtifact,
    review_manifest: FrameManifest,
    manifest: FrameManifest,
    offset: float | None,
    pro: bool,
) -> str:
    lines = [
        "## 3b. Full-resolution second look",
        "",
        f"Producer: {artifact.producer} ({artifact.model_name}).",
        "",
        "Each window is every source frame around one moment on one angle, read in a fresh conversation "
        "that saw only those frames and the subject line, not the observer's report. "
        + ("The candidate and both Pro decision stages received the close-up observations and images."
           if pro else "These findings are not used by the candidate ranking or the judge in this version."),
        "",
    ]
    if not artifact.windows:
        lines.append("- No window was reviewed.")
    for index, window in enumerate(artifact.windows, 1):
        angle = window.clip_id or "clip"
        crop = (
            "whole frames"
            if window.crop_box is None
            else (
                f"crop x {window.crop_box.x_min:.2f}–{window.crop_box.x_max:.2f}, "
                f"y {window.crop_box.y_min:.2f}–{window.crop_box.y_max:.2f}"
            )
        )
        source = "nominated by the observer" if window.window_source == "nominated" else "fallback from the observer's onset"
        anchor = _cite([window.anchor_frame_id], manifest, offset)
        trimmed = f" {window.trimmed_frames} edge frames left out by the frame cap." if window.trimmed_frames else ""
        lines.append(f"### Angle {angle}")
        lines.append("")
        lines.append(
            f"Window {_span(window.start_time_s, window.end_time_s, offset)}, "
            f"{len(window.frame_ids)} consecutive source frames ({window.frame_ids[0]}–{window.frame_ids[-1]}), "
            f"{crop}. Window {source}, anchored at {anchor}.{trimmed}"
        )
        lines.append("")
        lines.append(window.report.summary)
        lines.append("")
        for observation in window.report.observations:
            obs_id = f"review{index}_{observation.observation_id}" if pro else observation.observation_id
            citations = _cite(observation.supporting_frame_ids, review_manifest, offset)
            limitations = "; ".join(item.rstrip(".") for item in observation.visibility_limitations) or "none recorded"
            lines.append(
                f"- `{obs_id}` {_kind(observation.statement_kind)} "
                f"{_span(observation.start_time_s, observation.end_time_s, offset)} "
                f"phase `{observation.phase.value}`, {observation.player}, "
                f"{observation.body_region} ({observation.body_side.value}). "
                f"{observation.visible_movement} "
                f"Contact: `{observation.contact_status.value}`. "
                f"Confidence: {observation.confidence.value}. "
                f"Limitations: {limitations}. Frames: {citations}."
            )
        if window.report.phases_not_visible:
            missing = ", ".join(phase.value for phase in window.report.phases_not_visible)
            lines.append("")
            lines.append(f"Phases not covered in this window: {missing}.")
        lines.append("")
    for note in artifact.angles_not_reviewed:
        lines.append(f"- Not reviewed: {note}.")
    return "\n".join(lines).rstrip()


def _candidate_section(candidate: CandidateArtifact, manifest: FrameManifest, offset: float | None, pro: bool) -> str:
    lines = [
        "## 4. Preliminary hypotheses (see section 8 for the verdict)" if pro else "## 4. Possible injury mechanisms",
        "",
        "INFERRED. These are visible-mechanism hypotheses. They are not a diagnosis.",
        "",
        f"Producer: {candidate.producer} ({candidate.model_name}).",
        "",
        candidate.summary,
        "",
    ]
    for rank, item in enumerate(candidate.candidates, start=1):
        lines.append(
            f"{rank}. **{item.name}** (`{item.category.value}`, confidence {item.confidence.value}). "
            f"{item.mechanism_description} "
            f"Observations: {_id_list(item.observation_ids)}. "
            f"Frames: {_cite(item.frame_ids, manifest, offset) or 'none cited'}."
        )
        lines.append("")
    return "\n".join(lines).rstrip()


def _evidence_section(candidate: CandidateArtifact, manifest: FrameManifest, offset: float | None) -> str:
    lines = ["## 5. Evidence supporting and weakening each possibility", ""]
    for item in candidate.candidates:
        lines.append(f"### {item.candidate_id}: {item.name}")
        lines.append("")
        lines.append("Supporting evidence:")
        lines.extend(_evidence_lines(item.supporting_evidence, manifest, offset) or ["- None recorded."])
        lines.append("")
        lines.append("Weakening or contradictory evidence:")
        lines.extend(_evidence_lines(item.weakening_evidence, manifest, offset) or ["- None recorded."])
        lines.append("")
        lines.append("Evidence that would distinguish this possibility:")
        for needed in item.distinguishing_evidence_needed:
            lines.append(f"- {needed}")
        lines.append("")
        lines.append("Unsupported assumptions:")
        if item.unsupported_assumptions:
            for assumption in item.unsupported_assumptions:
                lines.append(f"- {assumption}")
        else:
            lines.append("- None recorded.")
        lines.append("")
    return "\n".join(lines).rstrip()


def _subject_label(subjects: list[str]) -> str:
    if not subjects:
        return "not supplied"
    return "; ".join(subjects)


def _subject_note(subjects: list[str]) -> str:
    if not subjects:
        return ""
    listed = "; ".join(subjects)
    return (
        f"Subject identity was supplied so the model would follow one player: {listed}. "
        "That description is not an injury finding.\n\n"
    )


def _review_section(
    comparison: PassComparison,
    judge: JudgeArtifact,
    manifest: FrameManifest,
    offset: float | None,
    subjects: list[str],
) -> str:
    lines = [
        "## 6. Independent-review findings",
        "",
        _subject_note(subjects)
        + "EXTERNAL GROUND TRUTH: none. No external ground truth was provided to the observer, "
        "the candidate analyzer, the blind reanalysis, or the judge.",
        "",
        "### Deterministic field comparison",
        "",
        "This comparison uses the structured fields after both passes were bound to presentation timestamps. "
        "It pairs observations only within one camera angle and for the same player. "
        "It does not force the two passes to agree.",
        "",
    ]
    lines.extend(_bullets("Body-side disagreements", comparison.body_side_disagreements))
    if judge.final_verdict:
        lines.extend(_bullets("Contact differences", comparison.contact_differences))
        lines.extend(_bullets("Onset differences", comparison.onset_differences))
    lines.extend(_bullets("Only in the first pass", comparison.only_in_first))
    lines.extend(_bullets("Only in the second pass", comparison.only_in_second))
    lines.extend(_bullets("Tentative pairs (one pass did not name the player)", comparison.tentative_pairs))
    lines.append("### Judge assessment")
    lines.append("")
    lines.append(
        f"INFERRED. Producer: {judge.producer} ({judge.model_name}). "
        f"Ranking decision: `{judge.ranking_decision.value}`."
    )
    lines.append("")
    lines.append(judge.ranking_rationale)
    lines.append("")
    if judge.final_verdict:
        lines.append("The evidence reviewer assessed the images before seeing the proposed ranking.")
        lines.append("")
    else:
        lines.extend(_bullets("Reproduced by both passes, according to the judge", judge.reproduced_by_both_passes))
        lines.extend(_bullets("Judge: only in the first pass", judge.only_in_first_pass))
        lines.extend(_bullets("Judge: only in the second pass", judge.only_in_second_pass))
        lines.extend(_bullets("Timestamp disagreements", judge.timestamp_disagreements))
        lines.extend(_bullets("Body-side disagreements", judge.body_side_disagreements))
        lines.extend(_bullets("Missing plausible alternatives", judge.missing_plausible_alternatives))
    lines.append("Claim classifications:")
    lines.append("")
    for claim in judge.claim_assessments:
        lines.append(
            f"- `{claim.claim_id}` `{claim.verdict.value}` "
            f"{_span(claim.start_time_s, claim.end_time_s, offset)}. "
            f"{claim.claim_text} {claim.rationale} "
            f"Frames: {_cite(claim.frame_ids, manifest, offset)}. "
            f"Observations: {_id_list(claim.related_observation_ids)}."
        )
    return "\n".join(lines)


def _disputed_section(judge: JudgeArtifact) -> str:
    lines = ["## 7. Unsupported or disputed claims", ""]
    if not judge.unsupported_claims:
        lines.append("None recorded.")
        return "\n".join(lines)
    disputed = [
        claim
        for claim in judge.claim_assessments
        if claim.verdict.value in {"contradicted", "not_visible", "interpretation_presented_as_observation"}
    ]
    for item in judge.unsupported_claims:
        lines.append(f"- {item}")
    if disputed:
        lines.append("")
        lines.append("Claims the judge did not treat as directly supported:")
        for claim in disputed:
            lines.append(f"- `{claim.claim_id}` `{claim.verdict.value}`: {claim.claim_text}")
    return "\n".join(lines)


def _conclusion_section(candidate: CandidateArtifact, judge: JudgeArtifact, manifest: FrameManifest, offset: float | None) -> str:
    if judge.final_verdict is not None:
        verdict = judge.final_verdict
        lines = ["## 8. Final verdict", "", f"INFERRED. {judge.model_name} · {judge.ranking_decision.value}",
                 "", verdict.rationale, ""]
        for index, item in enumerate(verdict.ranking, 1):
            lines.extend([
                f"{index}. **{item.name}** (`{item.category.value}`, {item.confidence.value} confidence)",
                f"   - Support — {item.support}",
                f"   - Contrary evidence or limitations — {item.contrary_evidence}",
                f"   - Frames — {_cite(item.frame_ids, manifest, offset)}",
                "",
            ])
        lines.extend(_bullets("Unresolved questions", verdict.unresolved_questions))
        lines.extend(_bullets("What could change this conclusion", verdict.evidence_needed))
        lines.extend([DISCLAIMER, "", "EXTERNAL GROUND TRUTH: none supplied."])
        return "\n".join(lines)
    leading = candidate.candidates[0]
    decision = {
        "retain": "The judge would retain the candidate ranking.",
        "change": "The judge would change the candidate ranking.",
        "inconclusive": "The judge marked the ranking inconclusive.",
    }[judge.ranking_decision.value]
    lines = [
        "## 8. Overall conclusion",
        "",
        "INFERRED.",
        "",
        decision,
        "",
        judge.ranking_rationale,
        "",
        (
            f"The leading candidate in the submitted ranking is {leading.name} "
            f"(`{leading.category.value}`, confidence {leading.confidence.value}) "
            f"at {_cite(leading.frame_ids, manifest, offset) or 'no cited frames'}."
        ),
        "",
        DISCLAIMER,
        "",
        "EXTERNAL GROUND TRUTH: none supplied.",
    ]
    if leading.category == MechanismCategory.INSUFFICIENT or leading.confidence == Confidence.LOW:
        lines.extend(["", "Uncertainty is high enough that no single mechanism should be treated as established."])
    return "\n".join(lines)


def _limitations_section(
    metadata: VideoMetadata,
    manifest: FrameManifest,
    observer: ObserverArtifact,
    blind: ObserverArtifact,
    judge: JudgeArtifact,
    stage_frames: dict[str, int],
    second_look: SecondLookArtifact | None = None,
) -> str:
    lines = [
        "## 9. Important limitations",
        "",
        "- A single camera angle, occlusion, motion blur, and resolution can hide contact and limb position.",
        "- Timestamps in this report are clip-relative presentation timestamps of the cited frames.",
        "- The model does not choose those timestamps. If it proposes different numbers, the report replaces them.",
        "- Sampled frames can miss motion between samples.",
        "- Contact sheets are reduced copies for review. The original extracted frames are kept.",
        "- No external ground truth was supplied to any analysis stage.",
        "- Video cannot establish tissue damage, a grade, or severity.",
    ]
    if metadata.source_offset_s is not None:
        lines.append("- Source times are the clip-relative time plus the operator-supplied offset.")
    total = len(manifest.frames)
    for stage, shown in stage_frames.items():
        if shown < total:
            lines.append(
                f"- The {stage} stage saw {shown} of {total} extracted frames: the frames cited by earlier passes. "
                "It could not check frames that no earlier pass cited."
            )
    if second_look is not None:
        lines.append(
            "- The full-resolution second look covers only the window on each angle around one nominated moment. "
            "A crop box comes from the observer's reduced view and can miss part of the player."
        )
        for window in second_look.windows:
            for note in window.report.global_visibility_limitations:
                lines.append(f"- Second look ({window.clip_id or 'clip'}) limitation: {note}")
            for note in window.timestamp_adjustments:
                lines.append(f"- Timestamp binding (second look, {window.clip_id or 'clip'}): {note}")
    if observer.producer == "mock":
        lines.append("- This run used the mock fixture model. It did not look at the pixels.")
    for note in observer.global_visibility_limitations:
        lines.append(f"- First pass limitation: {note}")
    for note in blind.global_visibility_limitations:
        lines.append(f"- Blind pass limitation: {note}")
    for note in judge.limitations:
        lines.append(f"- Judge limitation: {note}")
    for note in observer.timestamp_adjustments:
        lines.append(f"- Timestamp binding (first pass): {note}")
    for note in blind.timestamp_adjustments:
        lines.append(f"- Timestamp binding (blind pass): {note}")
    for note in judge.timestamp_adjustments:
        lines.append(f"- Timestamp binding (judge): {note}")
    return "\n".join(lines)


def _evidence_lines(links, manifest: FrameManifest, offset: float | None) -> list[str]:
    return [
        f"- `{link.observation_id}`: {link.note} Frames: {_cite(link.frame_ids, manifest, offset)}."
        for link in links
    ]


def _bullets(title: str, items: list[str]) -> list[str]:
    lines = [f"{title}:", ""]
    if not items:
        lines.append("- None recorded.")
    else:
        lines.extend(f"- {item}" for item in items)
    lines.append("")
    return lines


def _kind(kind: StatementKind) -> str:
    if kind == StatementKind.OBSERVED:
        return "OBSERVED"
    return "INFERRED"


def _span(start: float, end: float, offset: float | None) -> str:
    clip = _range(start, end)
    if offset is None:
        return clip
    return f"{clip} (source {_range(start + offset, end + offset)})"


def _range(start: float, end: float) -> str:
    if abs(end - start) < 0.005:
        return f"{start:.2f}s"
    return f"{start:.2f}–{end:.2f}s"


def _cite(frame_ids: list[str], manifest: FrameManifest, offset: float | None) -> str:
    parts = []
    for frame_id in frame_ids:
        frame = manifest.frame(frame_id)
        clock = _span(frame.time_s, frame.time_s, offset)
        if frame.clip_id:
            clock = f"{frame.clip_id} {clock}"
        parts.append(f"{frame.frame_id} ({clock})")
    return ", ".join(parts)


def _id_list(values: list[str]) -> str:
    return ", ".join(values) if values else "none"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "/")
