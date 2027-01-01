"""Standalone Astra investigation. No preliminary model reports enter this run."""

import json
import math
import re
import time

from filelock import FileLock, Timeout

from injury_analysis import pilot
from injury_analysis.config import RunConfig
from injury_analysis.constants import ASTRA_MODEL, DEFAULT_MUSE_MODEL
from injury_analysis.errors import RunStopped
from injury_analysis.models.native import MAX_TURNS, NativeReport, NativeSession
from injury_analysis.models.native_muse import MuseSession, OVERVIEW, FOCUS, EXTRA
from injury_analysis.models.native_plus import PlusSession, OVERVIEW_LIMIT, BEFORE, AFTER, PREPARATION_TURNS
from injury_analysis.models.native_sol import AdaptiveSession, JudgePolicy
from injury_analysis.models.schemas import JudgedVerdict, NativeVerdict
from injury_analysis.models.subscription import SubscriptionPlusSession
from injury_analysis.models.validation import mentioned_frame_ids
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.adaptive_checkpoint import evidence_hashes, git_version, usage_summary, verify_resume
from injury_analysis.stages.region_report import render_region_details, render_region_summary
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


def _render_details(result: NativeReport, library: VideoLibrary, session: NativeSession | SubscriptionPlusSession) -> str:
    frames = library.manifest.by_id()

    def cite(ids):
        return ", ".join(
            f"[{f.clip_id} · {f.time_s:.3f}s · {f.frame_id}]({f.path})" for f in (frames[i] for i in ids)
        )

    verdict = result.final_verdict
    source = "Offline fixture · No live analysis" if session.config.mock else f"{ASTRA_MODEL} · {session.effort}"
    if isinstance(session, SubscriptionPlusSession):
        source += f" · Subscription A+ · Codex with ChatGPT · {session.preparation_effort} preparation"
    elif isinstance(session, PlusSession):
        prep = f"Astra {session.preparation_effort}" if session.preparation_effort else "Muse"
        source += f" · A+ · {prep} preparation, Astra investigator and independent judge"
    elif isinstance(session, MuseSession):
        source += f" · {DEFAULT_MUSE_MODEL} investigator and independent Astra judge"
    else:
        source += " · Combined review" if session.combined else " · Investigator and independent judge"
    if not session.combined:
        source += f" · Judge effort {session.judge_effort}"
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
        for finding in result.findings:
            if frames[finding.frame_ids[0]].clip_id == clip.clip_id:
                lines.extend([f"**{finding.verdict.value.replace('_', ' ').capitalize()}** — {finding.claim}",
                              "", finding.rationale, "", cite(finding.frame_ids), ""])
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
                     muse_investigator: bool = False, a_plus: bool = False,
                     preparation_effort: str | None = None, judge_effort: str | None = None,
                     structured_judge: bool = False, subscription: bool = False,
                     sol_finder: bool = False, judge_policy: JudgePolicy | None = None,
                     experiment_type: str | None = None, parent_run_id: str | None = None,
                     resume_judge: bool = False, raise_total_usd: float | None = None) -> float:
    directory = config.output_dir
    if not config.clips or config.max_frames < len(config.clips) or not math.isfinite(config.max_duration_s):
        raise RunStopped("Provide a finite duration limit and at least one frame per angle.")
    if raise_total_usd is not None and (
        not resume_judge or not math.isfinite(raise_total_usd) or raise_total_usd <= config.max_cost_usd
    ):
        raise RunStopped("--raise-total-usd requires --resume-judge and a larger, finite total budget.")
    if resume_judge and not sol_finder:
        raise RunStopped("--resume-judge requires --adaptive-finder.")
    if (experiment_type is not None or parent_run_id is not None) and not sol_finder:
        raise RunStopped("Experiment metadata requires --adaptive-finder.")
    if parent_run_id is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", parent_run_id):
        raise RunStopped("Use a neutral run ID without paths or spaces for --parent-run-id.")
    if experiment_type == "phase2-v2":
        raise RunStopped("Evaluation Protocol v2 requires the frozen b6f3bc7 checkout. See docs/phase-2.md.")
    if experiment_type not in (None, "exploratory", pilot.VERSION):
        raise RunStopped("Unknown experiment type.")
    frozen = experiment_type == pilot.VERSION
    if frozen and (parent_run_id is not None or resume_judge):
        raise RunStopped("The Phase 2 pilot excludes follow-ups and judge resumptions.")
    if not resume_judge and directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise RunStopped("Use a new or empty output directory for a native video run.")
    if sum((combined, muse_investigator, a_plus, sol_finder)) > 1:
        raise RunStopped("Choose only one native video architecture.")
    if preparation_effort and not a_plus:
        raise RunStopped("--preparation-effort requires --a-plus.")
    if structured_judge and not a_plus:
        raise RunStopped("--structured-judge requires --a-plus.")
    if judge_effort and combined:
        raise RunStopped("--combined has no independent judge. Use --effort.")
    if judge_policy is not None and not sol_finder:
        raise RunStopped("--judge-policy requires --adaptive-finder (alias --sol-finder).")
    if judge_policy == "never" and judge_effort:
        raise RunStopped("--judge-effort cannot be used with --judge-policy never.")
    session: NativeSession | SubscriptionPlusSession
    if subscription:
        if not a_plus or config.mock:
            raise RunStopped("--subscription requires --a-plus and cannot be combined with --mock.")
        preparation_effort = preparation_effort or "medium"
        session = SubscriptionPlusSession(config, effort, preparation_effort=preparation_effort,
                                          judge_effort=judge_effort, structured_judge=structured_judge)
    elif a_plus:
        session = PlusSession(config, effort, preparation_effort=preparation_effort, judge_effort=judge_effort,
                              structured_judge=structured_judge)
    elif sol_finder:
        session = AdaptiveSession(config, effort, judge_effort=judge_effort, judge_policy=judge_policy or "auto",
                                  defer_client=frozen)
    elif muse_investigator:
        session = MuseSession(config, effort, judge_effort=judge_effort)
    else:
        session = NativeSession(config, effort, combined=combined, judge_effort=judge_effort)
    settings: dict = dict(mode="native_video", model=ASTRA_MODEL, mock=config.mock, effort=effort,
                    architecture="combined" if combined else "independent_judge",
                    max_judge_attempts=0 if combined else 2, judge_effort=None if combined else session.judge_effort,
                    max_frames=config.max_frames, max_turns=MAX_TURNS, max_cost_usd=config.max_cost_usd,
                    max_duration_s=config.max_duration_s, audio=False, subjects=config.subjects,
                    full_size_crops=config.full_size_crops,
                    status="running")
    if muse_investigator:
        settings.update(architecture="muse_investigator", investigator=DEFAULT_MUSE_MODEL,
                        max_turns=2, max_judge_attempts=3, overview_frames=OVERVIEW,
                        focus_frames=FOCUS, extra_frames=EXTRA, max_additional_looks=1)
    if isinstance(session, AdaptiveSession):
        runtime = session.runtime_settings()
        finder = runtime["stages"]["find_moments"]
        settings.update(architecture="adaptive_finder", runtime=runtime, model=runtime["stages"]["region_review"]["model"],
                        experiment_type=experiment_type or "exploratory", parent_run_id=parent_run_id,
                        finder_model=finder["model"], finder_effort=finder["effort"],
                        finder_output_limit=finder["max_output_tokens"], max_preview_frames=runtime["sampling"]["preview_limit"],
                        judge_policy=session.judge_policy, max_turns=2, max_finder_attempts=2,
                        max_judge_attempts=0 if session.judge_policy == "never" else 2)
    if a_plus:
        settings.update(architecture="a_plus", preparation_model=ASTRA_MODEL if preparation_effort else DEFAULT_MUSE_MODEL,
                        judge_prompt_version="v2" if structured_judge else "v1",
                        preparation_effort=preparation_effort, max_preparation_turns=PREPARATION_TURNS if preparation_effort else 2,
                        preparation_frames=OVERVIEW_LIMIT, pre_event_s=BEFORE, post_event_s=AFTER)
    if subscription:
        settings.update(provider="codex_chatgpt", subscription=True, sampling="overview_detail_crop",
                        max_cost_usd=None, max_turns=2, max_preparation_turns=2)
    if isinstance(session, AdaptiveSession) and frozen:
        settings.update(git_version(), max_rate_limit_retries=1)
        settings.update(pilot.preflight(config, settings))
        session.locked_sources = settings["video_sha256"]
        session.connect()
    if not resume_judge:
        directory.mkdir(parents=True, exist_ok=True)
    if isinstance(session, AdaptiveSession):
        return _run_adaptive(session, settings, resume_judge, raise_total_usd)
    path = directory / "run_config.json"
    path.write_text(json.dumps(settings, indent=2) + "\n")
    started = time.monotonic()
    try:
        notes = ""
        if isinstance(session, (PlusSession, SubscriptionPlusSession)):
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
        prefix = "Subscription A+ · Codex with ChatGPT · Silent frame review\n\n" if subscription else ""
        (directory / "report.md").write_text(prefix + render_summary(result.final_verdict, mock=config.mock) + notes)
        artifacts = ["native_report.json", "decision_manifest.json"]
        if a_plus:
            artifacts.append("preparation/plan.json")
        settings["evidence_sha256"] = {name: file_sha256(directory / name) for name in artifacts}
        settings["status"] = "completed"
        return session.spent
    finally:
        if settings["status"] != "completed":
            settings["status"] = "stopped"
        settings.update(known_estimated_cost_usd=session.spent, wall_s=round(time.monotonic() - started, 3))
        path.write_text(json.dumps(settings, indent=2) + "\n")


def _run_adaptive(session: AdaptiveSession, settings: dict, resume: bool, raise_total_usd: float | None) -> float:
    directory = session.config.output_dir
    path = directory / "run_config.json"
    if resume and not path.is_file():
        raise RunStopped("No Architecture C checkpoint found.")
    lock = directory / ".adaptive-running"
    try:
        guard = FileLock(lock).acquire(timeout=0)
    except Timeout:
        raise RunStopped("This run is already in use.") from None
    with guard:
        saved = None
        if resume:
            settings, saved = verify_resume(session.config, settings, raise_total_usd)
            session.spent = settings["known_estimated_cost_usd"]
            session.judge_fingerprint = settings["judge_fingerprint"]
            cap = raise_total_usd if raise_total_usd is not None else session.config.max_cost_usd
            settings.setdefault("resumptions", []).append(dict(
                **git_version(), previous_cap_usd=settings["max_cost_usd"], max_cost_usd=cap,
                prior_spend_usd=session.spent,
            ))
            settings["max_cost_usd"] = cap
            session.config = session.config.model_copy(update={"max_cost_usd": cap})
        else:
            if any(item != lock for item in directory.iterdir()):
                raise RunStopped("Use a new or empty output directory.")
            if settings["experiment_type"] == pilot.VERSION:
                pilot.claim(directory, settings["pilot_sha256"])
            else:
                settings.update(git_version(), max_rate_limit_retries=1)
            path.write_text(json.dumps(settings, indent=2) + "\n")
        started = time.monotonic()
        recorded = False
        try:
            library, report = session.run(saved=saved)
            recorded = True
            settings.update(final_source=report.final_source, judge_reasons=report.judge_reasons,
                            judge_fingerprint=session.judge_fingerprint, judge_error=report.judge_error,
                            evidence_sha256=evidence_hashes(directory),
                            report_sha256=file_sha256(directory / "region_report.json"))
            (directory / "details.md").write_text(render_region_details(report, library, session))
            (directory / "report.md").write_text(render_region_summary(report, mock=session.config.mock))
            if report.judge_error:
                settings["status"] = "partial"
                raise RunStopped(f"{report.judge_error} First review preserved in {directory / 'report.md'}.")
            settings["status"] = "completed"
            return session.spent
        finally:
            if settings["status"] == "running":
                settings["status"] = "stopped"
            if session.video_hashes:
                settings["video_sha256"] = session.video_hashes
            usage = usage_summary(directory)
            # A failed fingerprint check must leave the original cap and checkpoint intact.
            if not resume or recorded or usage["usage_sha256"] != settings["usage_sha256"]:
                settings.update(usage)
                settings["wall_s"] = round(settings.get("wall_s", 0) + time.monotonic() - started, 3)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(settings, indent=2) + "\n")
                temporary.replace(path)
