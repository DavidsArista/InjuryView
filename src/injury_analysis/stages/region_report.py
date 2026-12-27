"""Architecture C reports keep the leading injury hypothesis separate from region shares."""

from __future__ import annotations

from injury_analysis.constants import ASTRA_MODEL
from injury_analysis.models.native_sol import FINDER_EFFORT, AdaptiveSession, RegionReport, RegionVerdict
from injury_analysis.models.region_table import ContactReview, InjuryHypothesis, LocationGuess
from injury_analysis.video.native import VideoLibrary

_NAMES = {"head_neck": "head or neck", "elbow_forearm": "elbow or forearm", "wrist_hand": "wrist or hand",
          "hip_thigh": "hip or thigh", "lower_leg": "lower leg", "ankle_foot": "ankle or foot"}


def name_of(item) -> str:
    region = _NAMES.get(item.region, item.region)
    return region if item.side == "center" else f"{item.side} {region}"


def _first(ranking: list[LocationGuess]) -> str:
    return f"{name_of(ranking[0])} ({ranking[0].share}%)" if ranking else "nothing"


def _hypothesis(item: InjuryHypothesis) -> str:
    return f"{item.injury_type} ({name_of(item)})"


def _onset(item: InjuryHypothesis) -> str:
    if item.possible_onset == "unclear":
        return "Unclear"
    return f"{item.possible_onset.title()} the main event"


def _best(answer: ContactReview | RegionVerdict) -> str:
    if not answer.injuries.ranking:
        return "No plausible location"
    return f"{_hypothesis(answer.injuries.ranking[0])} · {answer.injuries.preference}"


def render_region_summary(report: RegionReport, *, mock: bool) -> str:
    verdict = report.verdict or report.first_review
    author = "judge" if report.verdict else "reviewer"
    if verdict.ranking:
        top = verdict.ranking[0]
        guess = verdict.injuries.ranking[0]
        sections = [f"# #1 injury guess · {_best(verdict)}", verdict.injuries.rationale,
                    f"**Possible onset** · {_onset(guess)}",
                    f"**Later reaction** · {guess.reaction_evidence}",
                    f"**Possible mechanism** · {verdict.mechanism.interpretation or 'Unclear'}",
                    f"**Leading location** · {name_of(top)} ({top.share}%)",
                    top.support,
                    f"The {author} left {verdict.unresolved_share}% unresolved. Percentages apply only to "
                    "location and are not calibrated."]
    else:
        sections = ["# No supported injury area", verdict.rationale, verdict.injuries.rationale]
    first = _first(report.first_review.ranking)
    if report.judge_error:
        sections.insert(0, f"> **Partial result · first review only.** No judge verdict. {report.judge_error}")
    elif report.verdict is None:
        sections.append(f"The first review is final. No judge ran (policy {report.judge_policy}).")
    else:
        if report.same_first_choice:
            sections.append("The first review agrees on location." if verdict.ranking else "Neither review ranked a location.")
        else:
            sections.append(f"**The two reviews disagree on location.** The first review put {first} first.")
        sections.append(f"**First review's #1 guess** · {_best(report.first_review)}")
    if mock:
        sections.insert(0, "Offline fixture · No live analysis")
    sections.append("Video alone cannot establish a diagnosis. [Full review and supporting frames](details.md)")
    return "\n\n".join(sections) + "\n"


def render_region_details(report: RegionReport, library: VideoLibrary, session: AdaptiveSession) -> str:
    frames = library.manifest.by_id()

    def cite(ids: list[str]) -> str:
        return ", ".join(f"[{frames[i].clip_id} {frames[i].time_s:.2f}s {i}]({frames[i].path})" for i in ids) or "none"

    def cell(text: str) -> str:
        return " ".join(text.split()).replace("|", "/")

    def assessment(title: str, answer: ContactReview | RegionVerdict) -> list[str]:
        m = answer.mechanism
        lines = [f"## {title}", "", f"**#1 injury guess** · {_best(answer)}", "",
                 "### Movement and mechanism", "", m.observed_movement, "",
                 "| Phase | Visibility | Observation | Frames |", "|---|---|---|---|"]
        for phase, evidence in m.phases():
            lines.append(f"| {phase.title()} | {evidence.visibility.replace('_', ' ')} | "
                         f"{cell(evidence.observation)} | {cite(evidence.frame_ids)} |")
        lines += ["", f"**Possible mechanism** · {m.interpretation or 'Unclear'}", "", m.rationale,
                  "", cite(m.frame_ids), "", "### Locations · uncalibrated shares", ""]
        for number, item in enumerate(answer.ranking, 1):
            lines += [f"{number}. **{name_of(item)}, {item.share}%**",
                      f"   - For: {item.support}", f"   - Against: {item.against}", f"   - Frames: {cite(item.frame_ids)}"]
        lines += ["", f"Unresolved or another location · {answer.unresolved_share}%", "", answer.rationale,
                  "", "### Possible injury types", ""]
        for number, injury in enumerate(answer.injuries.ranking, 1):
            lines += [f"{number}. **{_hypothesis(injury)}**", f"   - Possible onset · {_onset(injury)}",
                      f"   - Supporting evidence · {injury.support}",
                      f"   - Later reaction · {injury.reaction_evidence}",
                      f"   - Contrary or missing evidence · {injury.against}", f"   - {cite(injury.frame_ids)}"]
        return [*lines, "", answer.injuries.rationale, ""]

    first, verdict = report.first_review, report.verdict
    source = f"{ASTRA_MODEL} {FINDER_EFFORT} planned the close-ups · {ASTRA_MODEL} {session.effort} filled in the table"
    if verdict:
        source += f" · {ASTRA_MODEL} {session.judge_effort} judged"
    if session.config.mock:
        source = "Offline fixture · No live analysis"
    judge_status = "failed" if report.judge_error else ("ran" if verdict else "skipped")
    lines = ["# Region review", "", source, "",
             "> These are possibilities based on visible movement. Video alone cannot establish a diagnosis.", "",
             f"Judge policy **{report.judge_policy}** · Judge {judge_status}", "",
             *[f"- {reason}" for reason in report.judge_reasons or ["No automatic triggers"]], ""]
    if report.judge_error:
        lines += [f"> **Partial result · no judge verdict.** {report.judge_error}", ""]
    lines += ["## Compare with independent reference labels", "",
              "| Assessment | Leading location | Proposed mechanism | #1 injury guess |",
              "|---|---|---|---|"]
    for role, answer in (("Reviewer", first), ("Judge", verdict)):
        if answer is not None:
            lines.append(f"| {role} | {_first(answer.ranking)} | "
                         f"{cell(answer.mechanism.interpretation or 'Unclear')} | {cell(_best(answer))} |")
    lines += ["", "Score each column separately after review. Leave any column without a reference unscored.", ""]
    if verdict:
        lines += [*assessment("Final ranking (judge)", verdict),
                  f"Most useful missing view: {verdict.most_useful_missing_view}", ""]
    title = "First ranking, hidden from the judge" if verdict else "Final ranking (first review)"
    if report.judge_error:
        title = "First review only"
    lines += [*assessment(title, first),
              "## Body region table", "",
              "| Area | Visible | Unusual load | Pattern | Contact | Alignment | Afterward | Equipment | Frames |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {name_of(r)} | {r.visibility} | {r.loaded.replace('_', ' ')} | {r.load_type.replace('_', ' ')} | {cell(r.contact)} | "
              f"{r.alignment.replace('_', ' ')} | {cell(r.afterward)} | {cell(r.equipment)} | {cite(r.frame_ids)} |"
              for r in first.rows]
    if verdict:
        lines += ["", "## Judge's corrections to the table", ""]
        lines += [f"- **{name_of(c)}**: {c.correction} ({cite(c.frame_ids)})" for c in verdict.table_corrections] or ["None."]
    lines += ["", "## Preliminary hypotheses used only to select images", ""]
    for number, hypothesis in enumerate(session.hypotheses, 1):
        lines += [f"{number}. {hypothesis.possibility}", f"   - Evidence sought · {hypothesis.missing_evidence}"]
    lines += ["", "## Moments chosen for a closer look", "",
              "| Angle | Moment | Time | Focus burst | Hypotheses | Observation |", "|---|---|---|---|---|---|"]
    for m in session.moments:
        window = m["windows"].get("focus")
        burst = f"{window[0]:.2f} to {window[1]:.2f} s" if window else "None"
        links = ", ".join(map(str, m["hypothesis_ids"]))
        lines.append(f"| {m['angle']} | {m['kind'].replace('_', ' ')} | {m['start_s']:.2f} to {m['end_s']:.2f} s "
                     f"| {burst} | {links} | {cell(m['seen'])} |")
    for title, notes in (("Limitations", first.limitations), ("Wording to check", report.wording_warnings)):
        if notes:
            lines += ["", f"## {title}", "", *[f"- {note}" for note in notes]]
    lines += ["", f"{len(frames)} frames · Silent video · Estimated API spend USD {session.spent:.4f}", ""]
    return "\n".join(lines)
