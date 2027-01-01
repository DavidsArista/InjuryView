# InjuryView

**Which part of a football play matters most?** InjuryView is a Python command-line tool that examines the lead-up, contact and aftermath of a play. It ranks possible injury mechanisms and links the evidence for and against each interpretation to timestamped frames.

![InjuryView · A football runner shown with a focus window and a replay timeline](assets/banner.svg)

[![Tests](https://github.com/DavidsArista/InjuryView/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/DavidsArista/InjuryView/actions/workflows/tests.yml)
![Python 3.11 or newer](https://img.shields.io/badge/Python-3.11%2B-1f5467)
![FFmpeg 5.1 or newer](https://img.shields.io/badge/FFmpeg-5.1%2B-146456)

[**Read a sample report**](examples/sample-report.md) · [**See all six cases**](docs/evaluation.md) · [**Try it offline**](#try-it-offline)

## One play, two interpretations

In an 18-second replay, the runner shortened his stride, slid with one leg folded underneath him and later reached behind his right thigh. Which movement mattered most?

| Stage | First choice | What influenced the ranking |
| --- | --- | --- |
| Evidence Reviewer | Right quadriceps strain | The knee bent deeply as the runner slid. |
| Conditional Judge | Right hamstring strain | The stride changed before the slide. A later reach pointed to the back of the thigh. |

Both choices were tentative. A deliberate slide and a cramp remained plausible. [Follow the evidence through the replay](examples/sample-report.md), including the gesture the judge cited at 16.9 seconds.

> **Research prototype.** Video alone cannot establish a diagnosis, injury severity or readiness to return to play. The output is for reviewing hypotheses. [Limitations and data handling](docs/limitations.md)

<a id="how-it-works"></a>

## Adaptive Video Analysis Pipeline

![Video Input → Adaptive Frame Planner → Evidence Reviewer → Conditional Judge → Timestamped Report. If the judge is skipped, the report uses the reviewer's ranking.](assets/architecture.svg)

1. **Adaptive Frame Planner** scans each camera angle and selects moments for close-ups. FFmpeg extracts the frames locally.
2. **Evidence Reviewer** checks 16 body regions and ranks explanations using evidence from before, during and after contact.
3. **Conditional Judge** reassesses the same frames when the review triggers an uncertainty check. It sees categorical observations and frame IDs. The reviewer's reasoning and rankings stay hidden. Both calls use the same model and can share errors.

The **Timestamped Report** links each hypothesis to the frames that support or challenge it. The default `auto` policy can skip the judge. The demo uses `always` to show both assessments.

[Explore the pipeline](docs/architecture.md) · [Compare earlier approaches](docs/research-history/README.md)

**[Evaluation Protocol v3](docs/phase-2-v3.md)** freezes the application, scoring rules and runtime settings for a planned [Held-Out Evaluation](docs/phase-2-v3.md#held-out-evaluation) on ten previously unused plays, including two controls.

## What happened in testing

**We have no held-out accuracy result yet.** Five of six selected replays produced judge verdicts. Three plays predate the [model’s May 18, 2026 knowledge cutoff](https://developers.openai.com/api/docs/models/gpt-6.3-astra). The other two guided the design. On those five, the reviewer matched the reported side and structure three times. The judge matched all five, changing the first choice on exactly the two design cases. The sixth judge request hit a rate limit twice.

Why the cutoff matters here is visible in the [earlier evaluation](docs/research-history/OPUS_ARCHITECTURE_REVIEW.md#7-independently-verified-performance). Across earlier workflows, the leading structure matched in **7 of 7** scored runs on older plays and **3 of 14** on later plays. The groups included repeated cases, different footage and different model settings. That gap raises a question about recognition without establishing its cause.

The five completions averaged **166 seconds** and **$1.12** in estimated API usage. All six attempts used **$6.51** in known estimated charges. The failed judge requests returned no usage figures. [See the cases, costs and scoring rules](docs/evaluation.md) or [score a saved run offline](docs/scoring.md).

### What did the judge cost?

The same five completed historical replays are used in every row. Only `always` ran on these clips. The simulations use the saved reviewer choice whenever a policy skips judgment.

| Judge policy | Basis | Judged | First-choice matches | Estimated total | Mean time |
| --- | --- | ---: | ---: | ---: | ---: |
| Always | Recorded | 5/5 | 5/5 | $5.62 | 166.3 s |
| Auto | Simulated | 3/5 | 5/5 | $4.77 | 144.4 s |
| Never | Simulated | 0/5 | 3/5 | $3.54 | 116.4 s |

On these plays, `auto` would have saved about **15%** by skipping two judge calls. These results predate both the removal of reviewer prose from the judge input and the new routing checks for specific injuries and phase evidence. They cannot establish accuracy or savings for the current prompt on unseen plays. [How the comparison works](docs/evaluation.md#judge-policy-comparison)

## Try it offline

You need Git, Python 3.11 or newer, and FFmpeg 5.1 or newer with both `ffmpeg` and `ffprobe` on your path. The following commands use a macOS or Linux shell.

```bash
git clone https://github.com/DavidsArista/InjuryView.git
cd InjuryView
python3 -m venv .venv
source .venv/bin/activate
python -m pip install uv==0.11.21
uv sync --locked --extra dev --inexact

python -m injury_analysis benchmark --offline
python -m injury_analysis ablate --offline
python -m injury_analysis frame-benchmark --offline
python -m injury_analysis make-fixture --output data/fixtures/synthetic.mp4
python -m injury_analysis native-video --adaptive-finder --judge-policy always --mock \
  --video data/fixtures/synthetic.mp4 --output runs/demo
```

**Rehearse the evaluation.** The [v3 instructions](docs/phase-2-v3.md#frozen-checkout-and-free-rehearsal) run all 30 scheduled attempts with scripted answers, check for missing or duplicate outputs and exclude mocks from performance scores. The [v2 freeze](docs/phase-2.md) remains available separately.

**Check the published numbers.** From the repository root, `python -m injury_analysis benchmark --offline` scores the [saved first choices](eval/architecture-c.json) against [retrospective labels](eval/architecture-c-labels.json). CI checks both versions against [expected metrics](eval/expected_metrics.json). Expect **5/6 completed, reviewer 3/5, judge 5/5** for the updated version. This checks scoring and accounting without footage, credentials or new inference. It cannot measure performance on unseen plays.

**Compare policies.** `python -m injury_analysis ablate --offline --json` shows each routing decision, selected result, cost and time.

**Compare frame caps.** Across five completed plays, a 90-frame cap retained **75 of 92** exact views cited for the top choices and saved an estimated **1.79%** against the 180 default. A 60-frame cap retained **17 of 92** and saved **14.14%**. The [frame benchmark](docs/evaluation.md#frame-efficiency) checks which views survive across four caps using saved metadata. It makes no model calls and cannot measure changes in accuracy.

**Run the synthetic demo.** Open `runs/demo/report.md` for the summary and `runs/demo/details.md` for the frame links. Expect **No supported injury area**. This scripted demo runs the extraction and reporting code without credentials, model calls or API charges. Use a new or empty output directory for each run. See the [CLI limits](docs/cli.md#requirements) for video size, duration checks and resume behavior.

Before using a real clip, read the [paid run instructions](docs/architecture.md#run-your-own-clip) and [privacy notes](docs/limitations.md#footage-privacy-and-costs).

## Choose a workflow

| Workflow | Command | When to use it |
| --- | --- | --- |
| [Adaptive Video Analysis Pipeline](docs/architecture.md) | `native-video --adaptive-finder` | Reproduce the demo workflow with targeted close-ups and an optional judge. |
| [Interactive Video Analysis](docs/cli.md#interactive-video-analysis) | `native-video` | Let the investigator request frames as it watches. This is the default for this command. |
| [Preprocessed Video Analysis](docs/cli.md#preprocessed-video-analysis) | `native-video --a-plus` | Prepare clips before the interactive review. |
| [Extended Evidence Review](docs/cli.md#extended-evidence-review) | `analyze --pro` | Compare Muse observations with Astra decisions and follow-up requests. |

See the [command reference](docs/cli.md#choose-a-workflow) for inputs, costs and additional modes.

## Explore the project

- [Command reference](docs/cli.md) covers all modes, cost limits and output files.
- [Architecture decisions](ARCHITECTURE_DECISIONS.md) explains why the design changed.
- [Contributing](CONTRIBUTING.md) covers testing and how to report problems without sharing footage.
