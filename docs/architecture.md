# Architecture C

[Home](../README.md) · [Sample report](../examples/sample-report.md) · [Command reference](cli.md)

A conspicuous collision can draw attention away from a change in stride a second earlier or a protective gesture much later. Architecture C spends its frame budget on several candidate moments. The local video reader keeps a sparse overview of every angle so a close-up retains context.

![Plan, review, judge and generate a report](../assets/architecture.svg)

## What each model call sees

| Stage | Inputs | Output | Hidden from this stage |
| --- | --- | --- | --- |
| Planner · Astra Medium | Labeled previews from each angle and a player description | Up to three possible explanations, missing evidence and one to three windows per angle | Public outcome and previous runs are left out of the prompt |
| Reviewer · Astra High | Overview frames, targeted crops and player description | 16 observation rows, a timeline and separate location and injury rankings | Planner explanations |
| Judge · Astra Medium | Same images and subject, reviewer observation rows and limitations | Corrections, a fresh timeline and rankings | Planner explanations, reviewer timeline, reasoning and rankings |

These are separate calls to the same model family. The planner influences what the other stages see, and observation errors can carry through to the judge. Player identity or on-screen text may still be visible.

### How frames get selected

The planner can request a close-up during the lead-up, contact, reaction or exit. Several explanations can share one window. The local reader maps those requests to source frames. A default run allows 180 review images and 22,000 image patches, with crops reduced to a maximum long side of 640 pixels. Larger windows and additional angles compete for that budget.

Each angle has its own playback clock. Frame IDs identify samples within a run. They can include multiple crops of the same instant, and their numeric order can differ from time order. Use the angle and timestamp in the manifest to reconstruct a sequence.

### What counts as evidence

The table covers the head and neck, trunk, and seven paired regions from shoulders to feet. Each row separates visibility, contact, unusual loading and later movement. Ordinary support and external contact alone do not count as unusual loading. The reviewer can record uncertainty or an obstructed view.

A ranked location requires a best injury guess even when alternatives are close. The system can leave the ranking empty when it cannot support a location. Location shares include an unresolved portion. A share of 62% for a region says nothing about the probability of a particular injury.

## Run your own clip

**Paid API example.** Start with the [offline demo](../README.md#try-it-offline). Read the [data handling notes](limitations.md) before sending any frames. Set `OPENAI_API_KEY` privately in your shell, supply footage you are authorized to process and choose a new output directory.

```bash
python -m injury_analysis native-video \
  --adaptive-finder --judge-policy always \
  --effort high --judge-effort medium \
  --video data/raw/play.mp4 --label sideline \
  --subject "Ball carrier in a dark jersey with white pants" \
  --max-cost-usd 2 --output runs/play-01
```

Repeat the `--video` and `--label` pair for each additional angle. Use a neutral player description. Keep the expected outcome out of the request. The comparison used `always` to request a judge on every review. The default `auto` calls the judge only on specified uncertainty checks. See the [judge rules](cli.md#architecture-c--adaptive-capture-and-conditional-judging).

The cost limit is an estimate for this invocation. Before starting a generation, the runner checks whether the remaining allowance can accommodate it. A low allowance can stop a run before judgment. A transport failure can leave only partial output. Check completion before interpreting any result.

## Inspect the output

| Question | Local artifact |
| --- | --- |
| Did it finish, and which stage supplied the answer? | `run_config.json` |
| What did the model favor and why? | `report.md`, `details.md` |
| What did the planner request? | `capture_plan.json`, `moments.json` |
| Where did a cited frame come from? | `decision_manifest.json`, `video_reads.jsonl`, `frames/` |
| What did each assessment rank first? | `region_report.json` → `first_review` and `verdict` → `injuries.ranking[0]` when present |
| Was the judge requested? | `judge_decision.json` |
| What usage was returned? | `usage.jsonl` |

In the structured report, `same_first_choice` compares the side and region only. The [example](../examples/sample-report.md) shows why two reviewers can agree on location and disagree on tissue.

## Inside the code

- [Planning, budget checks and judge inputs](../src/injury_analysis/models/native_sol.py)
- [Frame extraction and crop metadata](../src/injury_analysis/video/native.py)
- [Observation table and evidence validation](../src/injury_analysis/models/region_table.py)
- [Markdown reports](../src/injury_analysis/stages/region_report.py)
- [Architecture C tests](../tests/test_sol_finder.py)
