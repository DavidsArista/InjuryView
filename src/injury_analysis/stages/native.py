"""Standalone Astra investigation. No preliminary model reports enter this run."""

import json
import math
import time

from injury_analysis.config import RunConfig
from injury_analysis.constants import ASTRA_MODEL, DEFAULT_MUSE_MODEL
from injury_analysis.errors import RunStopped
from injury_analysis.models.native import MAX_TURNS, NativeReport, NativeSession
from injury_analysis.models.native_muse import MuseSession, OVERVIEW, FOCUS, EXTRA
from injury_analysis.models.native_plus import PlusSession, OVERVIEW_LIMIT, BEFORE, AFTER
from injury_analysis.models.schemas import JudgedVerdict, NativeVerdict
from injury_analysis.models.validation import mentioned_frame_ids
from injury_analysis.video.native import VideoLibrary


def render_summary(verdict: NativeVerdict, *, mock: bool, details: str = "details.md") -> str:
    """Show the judge's first choice without turning rank order into certainty."""
    if verdict.ranking:
        lead = verdict.ranking[0]
        title, reason = lead.name, lead.support
        confidence = f"{lead.confidence.value.capitalize()} confidence in the visual match."
        if verdict.evidence_sufficiency == "inconclusive":
            confidence += " The footage does not clearly distinguish this from other explanations."
        elif verdict.evidence_sufficiency == "suggestive":
            confidence += " Other explanations remain plausible."
    else:
        title, reason = "No supported injury hypothesis", verdict.rationale
        confidence = ""
    sections = [f"# {title}", reason, confidence]
    if mock:
        sections.insert(0, "Offline fixture · No live analysis")
    sections.append(f"[Full review and supporting frames]({details})")
    return "\n\n".join(s for s in sections if s) + "\n"


def _render_details(result: NativeReport, library: VideoLibrary, session: NativeSession) -> str:
    frames = library.manifest.by_id()

    def cite(ids):
        return ", ".join(
            f"[{f.clip_id} · {f.time_s:.3f}s · {f.frame_id}]({f.path})" for f in (frames[i] for i in ids)
        )

    verdict = result.final_verdict
    source = "Offline fixture · No live analysis" if session.config.mock else f"{ASTRA_MODEL} · {session.effort}"
    if isinstance(session, PlusSession):
        source += " · A+ · Muse preparation, Astra investigator and independent judge"
    elif isinstance(session, MuseSession):
        source += f" · {DEFAULT_MUSE_MODEL} investigator and independent Astra judge"
    else:
        source += " · Combined review" if session.combined else " · Investigator and independent judge"
    lines = ["# Native video review", "", source, "",
             "> These are possibilities based on visible movement. Video alone cannot establish a diagnosis.",
             "", "## Observed movement", "", verdict.observed_movement, ""]
    if isinstance(verdict, JudgedVerdict):
        lines.extend(["## Confidence by assessment", ""])
        for label, assessment in (("Location", verdict.location), ("Mechanism", verdict.mechanism),
                                  ("Possible structure", verdict.structure)):
            value = "Undetermined"
            if assessment.confidence:
                value = f"{assessment.value} · {assessment.confidence.value} confidence"
            lines.extend([f"**{label}** — {value}", "", assessment.rationale, "", cite(assessment.frame_ids), ""])
        lines.extend(["**Severity** — Undetermined from video.", ""])
    if verdict.ranking:
        lead = verdict.ranking[0]
        comparison = {
            "supports_leading_hypothesis": "The footage favors this hypothesis over the alternatives.",
            "suggestive": "The footage leans toward this hypothesis, but the alternatives remain plausible.",
            "inconclusive": "The footage does not clearly distinguish this possibility from other explanations.",
        }[verdict.evidence_sufficiency]
        lines.extend(["## Top-ranked possibility", "", f"**{lead.name}** · {lead.confidence.value} confidence in the visual match",
                      "", "## How the explanations compare", "", f"**{comparison}**", ""])
    else:
        lines.extend(["## No supported injury hypothesis", ""])
    lines.extend([verdict.rationale, ""])
    key_frames = mentioned_frame_ids(verdict.rationale)
    if key_frames:
        lines.extend([f"**Key frames** — {cite(key_frames)}", ""])
    if verdict.evidence_needed:
        lines.extend(["## What would help most", "", verdict.evidence_needed[0], ""])
    if verdict.ranking:
        lines.extend(["## Ranked injury hypotheses", ""])
    for rank, item in enumerate(verdict.ranking, 1):
        lines.extend([f"### {rank}. {item.name} · {item.confidence.value} confidence", "",
                      f"- **Why it came up** — {item.support}",
                      f"- **What weighs against it** — {item.contrary_evidence}",
                      f"- **Missing evidence** — {item.missing_evidence}",
                      f"- **Evidence** — {cite(item.frame_ids)}", ""])
    lines.extend(["## Findings by angle", "", "Each angle has its own playback clock.", ""])
    for clip in library.manifest.clips:
        lines.extend([f"### {clip.clip_id}", ""])
        for item in result.findings:
            if frames[item.frame_ids[0]].clip_id == clip.clip_id:
                lines.extend([f"**{item.verdict.value.replace('_', ' ').capitalize()}** — {item.claim}",
                              "", item.rationale, "", cite(item.frame_ids), ""])
    for heading, notes in (("Limitations", result.limitations),
                           ("Rejected assumptions", verdict.rejected_assumptions),
                           ("Unresolved questions", verdict.unresolved_questions),
                           ("Other useful evidence", verdict.evidence_needed[1:])):
        if notes:
            lines.extend([f"## {heading}", "", *[f"- {note}" for note in notes], ""])
    lines.append(f"{len(frames)} sampled frames including repeat reads · Silent video · "
                 f"Estimated API spend USD {session.spent:.4f}\n")
    return "\n".join(lines)


def run_native_video(config: RunConfig, effort: str, *, combined: bool = False,
                     muse_investigator: bool = False, a_plus: bool = False) -> float:
    directory = config.output_dir
    if not config.clips or config.max_frames < len(config.clips) or not math.isfinite(config.max_duration_s):
        raise RunStopped("Provide a finite duration limit and at least one frame per angle.")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise RunStopped("Use a new or empty output directory for a native video run.")
    if sum((combined, muse_investigator, a_plus)) > 1:
        raise RunStopped("Choose only one native video architecture.")
    if a_plus:
        session = PlusSession(config, effort)
    elif muse_investigator:
        session = MuseSession(config, effort)
    else:
        session = NativeSession(config, effort, combined=combined)
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(mode="native_video", model=ASTRA_MODEL, mock=config.mock, effort=effort,
                    architecture="combined" if combined else "independent_judge",
                    max_judge_attempts=0 if combined else 2,
                    max_frames=config.max_frames, max_turns=MAX_TURNS, max_cost_usd=config.max_cost_usd,
                    max_duration_s=config.max_duration_s, audio=False, subjects=config.subjects,
                    status="running")
    if muse_investigator:
        settings.update(architecture="muse_investigator", investigator=DEFAULT_MUSE_MODEL,
                        max_turns=2, max_judge_attempts=3, overview_frames=OVERVIEW,
                        focus_frames=FOCUS, extra_frames=EXTRA, max_additional_looks=1)
    if a_plus:
        settings.update(architecture="a_plus", preparation_model=DEFAULT_MUSE_MODEL,
                        preparation_frames=OVERVIEW_LIMIT, pre_event_s=BEFORE, post_event_s=AFTER)
    path = directory / "run_config.json"
    path.write_text(json.dumps(settings, indent=2) + "\n")
    started = time.monotonic()
    try:
        notes = ""
        if isinstance(session, PlusSession):
            library, records = session.prepare()
            notes = "\n## [Footage quality](preparation/plan.json)\n\n"
            for (key, clip), record in zip(library.sources.items(), records, strict=True):
                status = " ".join(record["warnings"]) or "No preparation warnings."
                notes += f"- [{clip.clip_id}](preparation/{key}.mp4) · {clip.duration_s:.2f}s · {status}\n"
        else:
            library = VideoLibrary(config)
        result = session.analyze(library)
        (directory / "native_report.json").write_text(result.model_dump_json(indent=2) + "\n")
        (directory / "details.md").write_text(_render_details(result, library, session) + notes)
        (directory / "report.md").write_text(render_summary(result.final_verdict, mock=config.mock) + notes)
        settings["status"] = "completed"
        return session.spent
    finally:
        if settings["status"] != "completed":
            settings["status"] = "stopped"
        settings.update(known_estimated_cost_usd=session.spent, wall_s=round(time.monotonic() - started, 3))
        path.write_text(json.dumps(settings, indent=2) + "\n")
