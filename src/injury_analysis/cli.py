from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pydantic import ValidationError

from injury_analysis.config import (
    ClipSpec,
    RunConfig,
    config_error,
    load_project_env,
    resolve_model_name,
    resolve_provider,
)
from injury_analysis.constants import ASTRA_MODEL, DEFAULT_MUSE_MODEL, DISCLAIMER
from injury_analysis.errors import InjuryAnalysisError
from injury_analysis.evaluation import load_annotations, score_runs, summarize, write_scores
from injury_analysis.pipeline import run_pipeline
from injury_analysis.provenance import file_sha256
from injury_analysis.stages.native import run_native_video
from injury_analysis.stages.region_replay import ARMS, Expectation, run_region_test
from injury_analysis.video.synthetic import write_synthetic_video


def _player_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Player identification (use instead of --subject)")
    group.add_argument("--player-number", choices=range(100), type=int, metavar="0-99")
    colors = "white black red blue navy green orange gold yellow purple brown gray grey silver pink maroon teal tan dark light".split()
    for item in ("jersey", "pants", "helmet"):
        group.add_argument(f"--{item}-color", choices=colors, type=str.lower)
    group.add_argument("--position", type=str.upper,
                       choices="QB RB WR TE OL DL LB DB DE CB SAFETY KICKER PUNTER DEFENDER RECEIVER".split())
    group.add_argument("--screen-position", choices=("left", "middle", "right", "top", "bottom"),
                       help="Initial position in the frame")


def _subjects(args: argparse.Namespace) -> list[str]:
    parts = [args.position or "Player"]
    if args.player_number is not None:
        parts.append(str(args.player_number))
    for item in ("jersey", "pants", "helmet"):
        if color := getattr(args, f"{item}_color"):
            parts.append(f"{color} {item}")
    if args.screen_position:
        parts.append(f"initially on screen {args.screen_position}")
    if len(parts) == 1 and not args.position:
        return args.subject or []
    if args.subject:
        raise InjuryAnalysisError("Use either structured player fields or --subject.")
    return [" ".join(parts)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="injury_analysis",
        description=DISCLAIMER,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze",
        usage="%(prog)s --video PATH --output DIR [--pro | --light] [options]",
        help="Analyze local clips with the original pipeline or Extended Evidence Review (--pro)",
        description="Use the original analysis pipeline by default. Add --pro for Extended Evidence Review.",
    )
    analyze.add_argument(
        "--video",
        required=True,
        action="append",
        type=Path,
        help="Local video file. Repeat once per camera angle.",
    )
    analyze.add_argument(
        "--label",
        action="append",
        default=None,
        help="Angle name for the matching --video, such as wide-sideline. Required when more than one video is passed.",
    )
    analyze.add_argument(
        "--clip-window",
        action="append",
        default=None,
        help="Focused window for the matching --video, as START-END in that file's own seconds.",
    )
    analyze.add_argument("--output", required=True, type=Path, help="Run directory for artifacts")
    analyze.add_argument("--broad-fps", type=float, default=4.0, help="Frames per second across the clip")
    analyze.add_argument(
        "--focused-fps",
        type=float,
        default=12.0,
        help="Frames per second inside the focused window",
    )
    analyze.add_argument("--focus-start", type=float, default=None, help="Focused window start, clip seconds")
    analyze.add_argument("--focus-end", type=float, default=None, help="Focused window end, clip seconds")
    analyze.add_argument(
        "--source-offset",
        type=float,
        default=None,
        help="Optional seconds to add when displaying an upstream source time",
    )
    analyze.add_argument(
        "--provider",
        choices=("openai", "anthropic", "muse"),
        default=None,
        help="Vision provider. Defaults from ANALYSIS_PROVIDER, or muse when MODEL_API_KEY is set",
    )
    analyze.add_argument("--model", default=None, help="Model name for the selected provider")
    analyze.add_argument("--pro", action="store_true",
                         help="Extended Evidence Review combines Muse Spark observations with Astra decisions")
    analyze.add_argument("--light", action="store_true",
                         help="Run Extended Evidence Review with low reasoning effort and no extra windows by default")
    analyze.add_argument("--judges-only", action="store_true",
                         help="Reuse verified evidence from --pro or --light in --output and rerun only Astra")
    analyze.add_argument("--max-cost-usd", type=float,
                         help="Estimated spend limit for --pro or --light (default 5 USD)")
    analyze.add_argument("--max-investigations", type=int, choices=(0, 1, 2),
                         help="Extra windows Astra can request (defaults to 2 for --pro and 0 for --light)")
    analyze.add_argument("--mock", action="store_true", help="Use the deterministic fixture model")
    analyze.add_argument("--resume", action="store_true", help="Reuse extracted frames in the output directory")
    analyze.add_argument("--max-duration", type=float, default=120.0, help="Reject clips longer than this many seconds")
    analyze.add_argument("--max-frames", type=int, default=80, help="Maximum extracted frames")
    analyze.add_argument(
        "--max-individual-images",
        type=int,
        default=12,
        help="Send individual frames at or below this count; otherwise send contact sheets",
    )
    analyze.add_argument("--frames-per-sheet", type=int, default=6)
    analyze.add_argument(
        "--stage-images",
        choices=("cited", "all"),
        default="cited",
        help=(
            "Frames sent to the candidate and judge stages. 'cited' sends only frames cited by the "
            "earlier passes; 'all' sends every extracted frame. Both observers and judges in Extended Evidence Review "
            "always receive all broad frames."
        ),
    )
    analyze.add_argument("--sheet-columns", type=int, default=3)
    analyze.add_argument(
        "--subject",
        action="append",
        default=None,
        help=(
            "Who to follow, for example: 'QB, 18, Brown Jersey with White pants'. "
            "The first line is the player to watch. Repeat the flag to name other players "
            "so they are not confused with that player. This is not an injury finding."
        ),
    )

    analyze.add_argument(
        "--second-look",
        action="store_true",
        help=(
            "After the observer, re-read one short window per angle at full resolution: every source "
            "frame around the moment the observer nominates, with a crop of the followed player's hips "
            "to feet. Saved to second_look.json and shown in the report. It does not change the "
            "candidate ranking or the judge outside Extended Evidence Review."
        ),
    )
    analyze.add_argument(
        "--review-max-frames",
        type=int,
        default=36,
        help="Most source frames in one second-look window. Frames nearest the nominated moment are kept.",
    )

    native = subparsers.add_parser(
        "native-video",
        usage="%(prog)s --video PATH --output DIR [--adaptive-finder | --a-plus | --muse-investigator | --combined] [options]",
        help="Interactive Video Analysis (default) or Adaptive Video Analysis Pipeline (--adaptive-finder)",
        description=(
            "Interactive Video Analysis is the default. Astra requests frames as it examines each clip. "
            "Use --adaptive-finder for the Adaptive Video Analysis Pipeline. "
            "The Adaptive Frame Planner selects close-ups, the Evidence Reviewer ranks explanations "
            "and the Conditional Judge can reassess the same frames. Results appear in the Timestamped Report."
        ),
    )
    native.add_argument("--raise-total-usd", type=float, help="Explicit new total cap for --resume-judge, including prior spend")
    native.add_argument("--resume-judge", action="store_true",
                        help="Resume the Conditional Judge on a partial exploratory run with the same settings and budget")
    native.add_argument("--video", required=True, action="append", type=Path)
    native.add_argument("--label", action="append", help="One name per angle, required for multiple videos")
    native.add_argument("--subject", action="append", help="Player to follow, then optional other players")
    native.add_argument("--output", required=True, type=Path, help="New or empty run directory")
    architecture = native.add_mutually_exclusive_group()
    architecture.add_argument("--a-plus", action="store_true",
                              help="Preprocessed Video Analysis prepares clips with Muse or Astra and FFmpeg before review")
    architecture.add_argument("--adaptive-finder", "--sol-finder", dest="sol_finder", action="store_true",
                              help="Run the Adaptive Video Analysis Pipeline with targeted close-ups and optional judgment")
    native.add_argument("--judge-policy", choices=("auto", "always", "never"),
                        help="With --adaptive-finder, judge uncertain reviews (auto, default), all or none")
    native.add_argument("--experiment-type", choices=("exploratory", "phase2-v2", "phase2-v3"),
                        help="Exploratory (default) or a locked Held-Out Evaluation attempt under Evaluation Protocol v3 "
                             "(phase2-v3). Evaluation Protocol v2 requires its original checkout.")
    native.add_argument("--parent-run-id", help="Neutral ID of a prior run for an exploratory follow-up")
    architecture.add_argument("--combined", action="store_true", help="Use the original single-context review")
    architecture.add_argument("--muse-investigator", action="store_true",
                              help="Send overview frames to Meta Muse and curated evidence to OpenAI Astra")
    efforts = ("low", "medium", "high", "xhigh", "max")
    native.add_argument("--effort", choices=efforts,
                        help="Reasoning effort for Astra (high by default, medium with --combined)")
    native.add_argument("--preparation-effort", choices=efforts,
                        help="Use Astra at this effort for --a-plus preparation (default: Muse)")
    native.add_argument("--judge-effort", choices=efforts,
                        help="Independent Astra judge effort (defaults to --effort, or medium with --adaptive-finder)")
    native.add_argument("--structured-judge", action="store_true",
                        help="Compare up to three hypotheses with the v2 judge prompt (requires --a-plus)")
    native.add_argument("--subscription", action="store_true",
                        help="Use ChatGPT-signed-in Codex for --a-plus. No API key or API fallback.")
    native.add_argument("--max-cost-usd", type=float, help="API spend limit across all turns (default 5)")
    native.add_argument("--max-duration", type=float, default=120, help="Maximum seconds per video")
    native.add_argument("--max-frames", type=int, default=180, help="Review frames including repeat reads. Adaptive planning separately uses up to 240 previews.")
    native.add_argument("--full-size-crops", action="store_true",
                        help="Never shrink a requested crop below source resolution (off by default)")
    native.add_argument("--mock", action="store_true", help="Exercise local reads with no API calls")

    region = subparsers.add_parser(
        "region-test",
        help="Compare crop sizes and prompts on a saved run's exact frames. No API calls without --live.",
    )
    region.add_argument("--from-run", required=True, type=Path, help="Finished native-video run to take frames from")
    region.add_argument("--angle", action="append", help="Saved angle to use. Repeat for more (default: all)")
    region.add_argument("--arm", action="append", choices=tuple(ARMS), help="Version to run (default: all four)")
    region.add_argument("--repeats", type=int, default=5, help="Reviews per version")
    region.add_argument("--output", required=True, type=Path, help="New folder, or an earlier test to continue")
    region.add_argument("--effort", choices=efforts, default="high")
    region.add_argument("--expect", metavar="SIDE:REGION", help="Scoring only, such as left:ankle_foot. Never sent")
    region.add_argument("--expect-window", metavar="START-END", help="Scoring only. Seconds a cited frame must fall in")
    region.add_argument("--live", action="store_true", help="Make the paid API calls")
    region.add_argument("--max-cost-usd", type=float, default=5.0, help="Estimated spend limit for this command")

    benchmark = subparsers.add_parser("benchmark", help="Rescore and verify the public six-case export locally")
    benchmark.add_argument("--offline", action="store_true", required=True, help="Use saved predictions only")
    benchmark.add_argument("--eval-dir", type=Path, default=Path("eval"), help="Directory of benchmark fixtures")

    frames = subparsers.add_parser("frame-benchmark", help="Compare 60/90/120/180 review frame caps offline")
    frames.add_argument("--offline", action="store_true", required=True, help="Local analysis only")
    frames.add_argument("--eval-dir", type=Path, default=Path("eval"), help="Directory of public replay metadata")
    frames.add_argument("--runs-dir", type=Path, help="Re-extract the historical clips from their saved run directories")
    frames.add_argument("--json", action="store_true", help="Include per-play metrics and reviewer-only estimates")

    ablate = subparsers.add_parser("ablate", help="Replay historical location-based judge policies on saved results")
    ablate.add_argument("--offline", action="store_true", required=True, help="Use saved predictions only")
    ablate.add_argument("--eval-dir", type=Path, default=Path("eval"), help="Directory of benchmark fixtures")
    ablate.add_argument("--json", action="store_true", help="Print per-event decisions and policy totals as JSON")

    score = subparsers.add_parser(
        "score",
        help="Score finished run directories against human labels. Makes no model calls.",
    )
    score.add_argument("--annotations", required=True, type=Path, help="Labels file, such as eval/annotations.json")
    score.add_argument("--runs", required=True, nargs="+", type=Path, help="Run directories to score")
    score.add_argument("--output", type=Path, default=None, help="Optional JSON file for every scored row")

    fingerprint = subparsers.add_parser(
        "fingerprint",
        help="Print the sha256 that labels use to identify a video",
    )
    fingerprint.add_argument("--video", required=True, action="append", type=Path)

    fixture = subparsers.add_parser("make-fixture", help="Write a synthetic MP4 for a local dry run")
    fixture.add_argument("--output", required=True, type=Path)
    fixture.add_argument("--duration", type=float, default=2.0)
    fixture.add_argument("--fps", default="30")
    fixture.add_argument("--size", default="320x240")
    _player_options(analyze)
    _player_options(native)
    return parser


def _clips_from_args(args) -> tuple[Path, list[ClipSpec]]:
    videos = list(args.video)
    labels = list(args.label or [])
    windows = list(args.clip_window or [])
    if len(videos) == 1 and not labels and not windows:
        return videos[0], []
    if args.focus_start is not None or args.focus_end is not None:
        raise InjuryAnalysisError(
            "Use --clip-window START-END for each --video when passing more than one angle."
        )
    if len(labels) != len(videos):
        raise InjuryAnalysisError("Pass one --label for each --video.")
    if len(windows) != len(videos):
        raise InjuryAnalysisError("Pass one --clip-window START-END for each --video.")
    clips = []
    for path, label, window in zip(videos, labels, windows, strict=True):
        start_text, separator, end_text = window.partition("-")
        if not separator:
            raise InjuryAnalysisError(f"Clip window {window!r} must look like 5.2-8.8")
        try:
            start_s = float(start_text)
            end_s = float(end_text)
        except ValueError as exc:
            raise InjuryAnalysisError(f"Clip window {window!r} must look like 5.2-8.8") from exc
        clips.append(
            ClipSpec(video_path=path, label=label, focus_start_s=start_s, focus_end_s=end_s)
        )
    return videos[0], clips


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "frame-benchmark":
            from injury_analysis.frame_benchmark import frame_benchmark

            print(frame_benchmark(args.eval_dir, args.runs_dir, as_json=args.json))
            return 0
        if args.command == "ablate":
            from injury_analysis.ablation import ablate

            print(ablate(args.eval_dir, as_json=args.json))
            return 0
        if args.command == "benchmark":
            from injury_analysis.benchmark import verify_benchmark

            print(verify_benchmark(args.eval_dir))
            return 0
        if args.command == "score":
            return _score(args)
        if args.command == "fingerprint":
            for path in args.video:
                if not path.is_file():
                    raise InjuryAnalysisError(f"Video file does not exist: {path}")
                print(f"{file_sha256(path)}  {path}")
            return 0
    except InjuryAnalysisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    subscription = args.command == "native-video" and args.subscription
    if args.command in ("analyze", "native-video") and not args.mock and not subscription:
        load_project_env()
    try:
        if args.command == "make-fixture":
            write_synthetic_video(
                args.output,
                duration_s=args.duration,
                fps=args.fps,
                size=args.size,
            )
            print(f"Wrote {args.output}")
            return 0
        if args.command == "region-test":
            if args.expect_window and not args.expect:
                raise InjuryAnalysisError("--expect-window requires --expect.")
            expected = Expectation.parse(args.expect, args.expect_window) if args.expect else None
            if args.live:
                load_project_env()
            print(run_region_test(
                args.from_run, args.output, angles=args.angle or [], arms=list(dict.fromkeys(args.arm or ARMS)),
                repeats=args.repeats, effort=args.effort, live=args.live, max_cost_usd=args.max_cost_usd,
                expected=expected,
            ))
            print(f"\n{args.output / 'results.md'}")
            return 0
        if args.command == "native-video":
            if subscription and args.max_cost_usd is not None:
                raise InjuryAnalysisError("--max-cost-usd cannot limit subscription usage.")
            labels = args.label or ["clip"]
            if len(labels) != len(args.video):
                raise InjuryAnalysisError("Pass one --label for each --video.")
            config = RunConfig(
                video_path=args.video[0], output_dir=args.output, provider="openai", model_name=ASTRA_MODEL,
                clips=[ClipSpec(video_path=p, label=name) for p, name in zip(args.video, labels, strict=True)],
                max_duration_s=args.max_duration, max_frames=args.max_frames,
                max_cost_usd=5.0 if args.max_cost_usd is None else args.max_cost_usd,
                subjects=_subjects(args), mock=args.mock, full_size_crops=args.full_size_crops,
            )
            effort = args.effort or ("medium" if args.combined else "high")
            spent = run_native_video(config, effort, combined=args.combined,
                                     muse_investigator=args.muse_investigator, a_plus=args.a_plus,
                                     preparation_effort=args.preparation_effort, judge_effort=args.judge_effort,
                                     structured_judge=args.structured_judge, subscription=subscription,
                                     sol_finder=args.sol_finder, judge_policy=args.judge_policy,
                                     experiment_type=args.experiment_type, parent_run_id=args.parent_run_id,
                                     resume_judge=args.resume_judge, raise_total_usd=args.raise_total_usd)
            report = config.output_dir / "report.md"
            print(report.read_text().removeprefix("# "))
            if args.resume_judge:
                print(f"Estimated API spend across invocations: ${spent:.4f}")
            elif subscription:
                print("Codex with ChatGPT · Subscription usage · No provider API calls")
            else:
                print(f"Estimated API spend for this invocation: ${spent:.4f}")
            print(report)
            return 0
        pro = args.pro or args.light
        if not pro and (args.max_cost_usd is not None or args.max_investigations is not None):
            raise InjuryAnalysisError("Spend and investigation limits require --pro")
        provider = resolve_provider(args.provider or ("muse" if pro else None))
        video_path, clips = _clips_from_args(args)
        config = RunConfig(
            video_path=video_path,
            clips=clips,
            output_dir=args.output,
            broad_fps=args.broad_fps,
            focused_fps=args.focused_fps,
            focus_start_s=args.focus_start,
            focus_end_s=args.focus_end,
            source_offset_s=args.source_offset,
            provider=provider,
            model_name=resolve_model_name(args.model or (DEFAULT_MUSE_MODEL if pro else None), provider),
            pro=pro,
            light=args.light,
            judges_only=args.judges_only,
            max_cost_usd=5.0 if args.max_cost_usd is None else args.max_cost_usd,
            **({"max_investigations": args.max_investigations} if args.max_investigations is not None else {}),
            mock=args.mock,
            resume=args.resume,
            max_duration_s=args.max_duration,
            max_frames=args.max_frames,
            max_individual_images=args.max_individual_images,
            frames_per_sheet=args.frames_per_sheet,
            sheet_columns=args.sheet_columns,
            stage_images=args.stage_images,
            subjects=_subjects(args),
            second_look=args.second_look,
            review_max_frames=args.review_max_frames,
        )
        result = run_pipeline(config)
    except ValidationError as exc:
        print(f"error: {config_error(exc)}", file=sys.stderr)
        return 2
    except InjuryAnalysisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if config.pro and not config.mock and hasattr(result.adapter, "spent"):
        print(f"Estimated API spend for this invocation: ${result.adapter.spent:.4f}")
    print(result.report_path)
    return 0


def _score(args) -> int:
    if args.output is not None:
        target = args.output.resolve()
        if target == args.annotations.resolve() or any(target.is_relative_to(run.resolve()) for run in args.runs):
            raise InjuryAnalysisError("Write scores outside the run directories, separately from the labels.")
    annotations = load_annotations(args.annotations)
    errors: list[str] = []
    angle_rows, run_rows = score_runs(list(args.runs), annotations, errors=errors)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors and not run_rows:
        return 2
    if args.output is not None:
        write_scores(args.output, angle_rows, run_rows, errors=errors)
    print(summarize(angle_rows, run_rows), end="")
    return 2 if errors else 0

