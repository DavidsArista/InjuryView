<a id="architecture-c"></a>

# Adaptive Video Analysis Pipeline

[Home](../README.md) · [Sample report](../examples/sample-report.md) · [Command reference](cli.md)

A conspicuous collision can draw attention away from a change in stride a second earlier or a protective gesture much later. The pipeline divides its frame budget among several candidate moments and keeps an overview of every angle. Select it with `native-video --adaptive-finder`. [Compare the other workflows](cli.md#choose-a-workflow).

![Video Input → Adaptive Frame Planner → Evidence Reviewer → Conditional Judge → Timestamped Report. Reviews can go directly to the report.](../assets/architecture.svg)

## What each model call sees

| Stage | Inputs | Output | Hidden from this stage |
| --- | --- | --- | --- |
| Adaptive Frame Planner · Astra Medium | Labeled previews from each angle and a player description | Up to three possible explanations, missing evidence and one to three windows per angle | Public outcome and previous runs are left out of the prompt |
| Evidence Reviewer · Astra High | Overview frames, targeted crops and player description | 16 observation rows, a timeline and separate location and injury rankings | Planner explanations |
| Conditional Judge · Astra Medium | Same images and subject, categorical observations and frame IDs in fixed region order | Corrections, a fresh timeline and rankings | Planner explanations, reviewer prose, limitations and rankings |

Under `--judge-policy auto`, uncertainty or missing evidence can trigger a second assessment. With `always`, every review goes to the judge. With `never`, the Evidence Reviewer supplies the final ranking. The application builds the **Timestamped Report** locally.

The six historical comparisons used a broader table with prose and limitations. The current judge input has changed, so those verdicts describe the earlier prompt. Checkpoints from that prompt fail the request fingerprint check and require the matching code to resume.

These are separate calls to the same model family. The planner influences what the other stages see, and observation errors can carry through to the judge. Player identity or on-screen text may still be visible.

### How frames get selected

The planner can request a close-up during the lead-up, contact, reaction or exit. Several explanations can share one window. The local reader maps those requests to source frames. A default run allows 180 review images and 22,000 image patches, with crops reduced to a maximum long side of 640 pixels. Larger windows and additional angles compete for that budget.

The local reader probes and decodes the first video stream of each file. Planning and extraction share one half-open sampling schedule. The pilot also verifies source hashes before starting. It decodes the preview timestamps in one pass per angle. Once the planner has chosen windows, it decodes their combined timestamps in a second pass per angle. Overlapping crops use separate copies of a shared source image, in the original request order.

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
  --player-number 7 --jersey-color dark --pants-color white \
  --max-cost-usd 2 --output runs/play-01
```

Repeat the `--video` and `--label` pair for each additional angle. Use [structured player details](cli.md#identify-the-player) or a neutral `--subject` such as `Player 7 in white`. All analysis modes check subjects and angle labels against a [visual vocabulary](../src/injury_analysis/config.py). For angles use terms like `wide`, `front`, `sideline` or `angle2`. This reduces text leakage. Broadcast graphics and recognizable uniforms can still reveal identity. Keep the expected outcome out of the request. The comparison used `always` to request a judge on every review. The default `auto` calls the judge only on specified uncertainty checks. See the [judge rules](cli.md#adaptive-video-analysis-pipeline).

The cost limit applies to the whole run, including any judge resumes. Before starting a generation, the runner checks whether the remaining allowance can accommodate it. A low allowance can stop a run before judgment. A transport failure can leave only partial output. Check completion before interpreting any result.

## Recover a partial judge

The runner saves the validated reviewer output before requesting judgment. On an HTTP 429 it waits and retries the rejected request once, unless the error indicates exhausted quota or a long wait. A timeout can leave the bill unknown, so it gets no automatic retry. A structural validation correction has a separate allowance. Every generation is checked against the remaining estimated budget.

If the provider returns an unreadable judge response, the runner keeps the review and blocks resumption when usage is unknown. If the requested judge fails, the CLI exits with status 2 and writes a **partial** report. The first review remains available. A skipped judge under `auto` or `never` is a completed review. Check `run_config.json` before treating either as a judged result.

For a partial checkpoint, repeat the original command with `--resume-judge` and the saved `--max-cost-usd`. Keep the same output directory, player, source clips and model settings. This can make a **paid judge request**. The runner verifies the source and evidence hashes, saved usage and judge request before generation. It reuses the frames and first review.

If the saved limit was too low, explicitly authorize a larger **total**. For example, append `--resume-judge --raise-total-usd 2` to a command that used `--max-cost-usd 1.15`. With $0.48 already spent, $1.52 remains. The runner records the previous and new limits and prior spend in `run_config.json`. If another resume is needed, use the latest saved cap as `--max-cost-usd`.

Only one process can use a run at a time. Exiting releases the lock. If a judge request was interrupted before its cost was recorded, the runner refuses to retry. Keep the run directory and any `.judge-in-flight` marker intact. Unknown or changed usage, a changed request, a completed run or an older directory without a checkpoint also prevents recovery. The earlier Richardson run is available for offline scoring only.

## Inspect the output

| Question | Local artifact |
| --- | --- |
| Did it finish, and which stage supplied the answer? | `run_config.json` |
| What survived a judge failure? | `first_review.json`, `region_report.json` and the partial Markdown reports |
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
- [Adaptive pipeline tests](../tests/test_sol_finder.py)


[Score these artifacts offline](scoring.md). New runs record source hashes, the Git revision and working tree state when available, model settings, known token totals, usage uncertainty and the cumulative estimated spend. The per-request log retains returned model IDs when supplied.
