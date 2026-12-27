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
| Reviewer | Right quadriceps strain | The knee bent deeply as the runner slid. |
| Judge | Right hamstring strain | The stride changed before the slide. A later reach pointed to the back of the thigh. |

Both choices were tentative. A deliberate slide and a cramp remained plausible. [Follow the evidence through the replay](examples/sample-report.md), including the gesture the judge cited at 16.9 seconds.

> **Research prototype.** Video alone cannot establish a diagnosis, injury severity or readiness to return to play. The output is for reviewing hypotheses. [Limitations and data handling](docs/limitations.md)

## How it works

![Architecture C follows three stages. A planner selects frames, a reviewer checks 16 body regions, and a judge ranks the evidence without seeing the reviewer's picks.](assets/architecture.svg)

The current experiment, **Architecture C**, keeps an overview of every angle and adds close-ups where competing explanations might differ. FFmpeg extracts the images locally. A separate judge sees the same images, observation table and limitations. The reviewer's rankings stay hidden. Both assessments use the same model and can share errors.

[Explore Architecture C](docs/architecture.md) · [Compare earlier approaches](docs/research-history/README.md)

## What happened in testing

Of six selected development cases, five produced a judge verdict. In those five, the judge's first choice matched the publicly reported side and injured structure. The reviewer matched three. The sixth judge request hit a rate limit twice.

The five completed runs averaged **$1.12** in estimated API usage. Two cases guided the design, and the model may recognize well-known plays. These results cannot establish accuracy on new footage. [Review the case table, sources, costs and scoring rules](docs/evaluation.md).

## Try it offline

You need Git, Python 3.11 or newer, and FFmpeg 5.1 or newer with both `ffmpeg` and `ffprobe` on your path. The following commands use a macOS or Linux shell.

```bash
git clone https://github.com/DavidsArista/InjuryView.git
cd InjuryView
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m injury_analysis make-fixture --output data/fixtures/synthetic.mp4
python -m injury_analysis native-video --adaptive-finder --judge-policy always --mock \
  --video data/fixtures/synthetic.mp4 --output runs/demo
```

Open `runs/demo/report.md` for the summary and `runs/demo/details.md` for the frame links. Expect **No supported injury area**. This scripted demo runs the extraction and reporting code without credentials, model calls or API charges. Use a fresh output directory for each run.

Before using a real clip, read the [paid run instructions](docs/architecture.md#run-your-own-clip) and [privacy notes](docs/limitations.md#footage-privacy-and-costs). The plain `native-video` command defaults to Architecture A. Pass `--adaptive-finder` to select C.

## Explore the project

- [Command reference](docs/cli.md) covers all modes, cost limits and output files.
- [Architecture decisions](ARCHITECTURE_DECISIONS.md) explains why the design changed.
- [Contributing](CONTRIBUTING.md) covers testing and how to report problems without sharing footage.
