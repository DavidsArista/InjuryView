<a id="phase-2--architecture-c-evaluation-protocol-v2"></a>

# Evaluation Protocol v2

[Home](../README.md) · [Adaptive Video Analysis Pipeline](architecture.md) · [Frozen v2 settings](../eval/phase2-v2.json) · [Scoring rules](scoring.md)

**Question.** On previously unused plays, how often does the judge correct the reviewer's first choice, and how often does it change a correct answer to an incorrect one? Track the cost of the extra call and false alarms on ordinary plays.

The protocol fixes the method before collecting predictions. The planned [Held-Out Evaluation](#held-out-evaluation) has no results yet. Exclude the [six development cases](evaluation.md), earlier exploratory plays and all alternate edits or angles of those events.

## Frozen configuration

The [v2 profile](../eval/phase2-v2.json) pins the Git objects for the application, checker and dependency files. It also fixes the sampling settings and system prompts. Run the checker and all pilot attempts at [the frozen revision `b6f3bc7`](https://github.com/DavidsArista/InjuryView/commit/b6f3bc747fe4eafa6ce5ccaca0a033458ee3deaf). Later changes to the CLI help also change the source hash, so the checker will reject newer source trees. From a full clone, create the same clean checkout that CI uses.

```bash
freeze=$(git log -1 --diff-filter=A --format=%H -- eval/phase2-v2.json)
git worktree add --detach ../InjuryView-phase2-v2 "$freeze"
cd ../InjuryView-phase2-v2
```

Record the full commit, Python version, FFmpeg and ffprobe versions, installed dependencies, and requested and returned model IDs. A provider can change a model behind a stable name.

For [v1](../eval/phase2.json), use the original checker and settings at [`d63559b`](https://github.com/DavidsArista/InjuryView/commit/d63559b54aa1d190c219ca5324d233c277086609). Keep these results separate. V2 changes timestamp expression grouping and anatomical scoring, and requires additional run metadata.

| Setting | Pilot choice |
| --- | --- |
| Model | `gpt-6.3-astra` at Medium for planning, High for review and Medium for judgment |
| Output limits | 4,000 tokens for the planner and 16,000 each for the reviewer and judge |
| Judge | `always` so each completed play has two predictions on the same frames. The CLI default stays `auto`. |
| Video | Up to 120 seconds per angle, no audio, up to 240 preview frames and 180 review frames, 22,000 patches and 640-pixel crop limit |
| Budget | Proposed $2 per attempt, including automatic retries. Thirty attempts would allow up to $60 in estimated usage. |

## Rehearse offline

Inside the frozen worktree, create a fresh environment with the [quickstart](../README.md#try-it-offline) commands from `python3 -m venv .venv` through `uv sync --locked --extra dev --inexact`. The demo uses scripted answers. It checks the settings without sending frames or using credentials.

```bash
python eval/check_phase2.py
work=$(mktemp -d)
python -m injury_analysis make-fixture --output "$work/play.mp4"
python -m injury_analysis native-video --mock --adaptive-finder --experiment-type phase2-v2 \
  --effort high --judge-effort medium --judge-policy always \
  --max-duration 120 --max-frames 180 --max-cost-usd 2 \
  --video "$work/play.mp4" --label sideline --player-number 7 \
  --jersey-color white --output "$work/demo"
python eval/check_phase2.py --mock "$work/demo"
python -m injury_analysis benchmark --offline
```

The [checker](../eval/check_phase2.py) compares Git objects, recorded settings, saved system prompts and the usage log for every request, including retries. A changed or missing returned model ID on a response requires investigation. The checker rejects exploratory runs, continuations, resumptions and, unless called with `--mock`, scripted runs. A stopped or partial attempt can have valid settings and must remain in the attempt log. These checks cannot verify installed libraries, arbitrary runtime modifications, footage eligibility or labels.

## Lock the cohort before inference

1. Select ten distinct football plays after May 18, 2026. Use two each for knee, ankle or lower leg, muscle, upper body and independently verified uninjured controls. Assign each play to one group before inference. Keep a dated screening log and use the first eligible plays in each group. Record exclusions, including unavailable rights, uncertain references and visible outcome captions.
2. Exclude every play used for development or prior testing, including alternate edits, angles and crops. Check source hashes and event identity. Record recognizable players and graphics as potential exposure. Use only footage permitted for [provider processing](limitations.md#footage-privacy-and-costs).
3. Assign neutral event IDs. Lock each event's source hashes, angle order, visible player description and clip boundaries. Give the runner only these inputs. No names, outcomes, reference labels or prior outputs go into prompts.
4. Keep a separate private [label file](scoring.md#label-a-play) and record the supporting source for each reference. Require a verified side, region and structure for the eight injury cases. A missing report alone cannot establish an uninjured control. Have a second person check labels independently, resolve conflicts before inference and keep visible mechanism observations separate from reported outcomes.
5. Record the file hashes of the cohort, labels, approved aliases and attempt order before viewing predictions. Keep private files under `runs/phase2-v2/`. Document disagreements and later corrections separately. Any change to the method starts a new version.

<a id="phase-3-analysis-plan"></a>

## Held-Out Evaluation

After separate authorization, schedule one attempt per play in each of three passes with `--experiment-type phase2-v2`. Use the same inputs and unique directories such as `runs/phase2-v2/p01-r1`. Save a ledger with one row per scheduled attempt, including missing outputs, failures and unknown charges. Keep the built-in retries. Do not replace failed attempts, manually resume them into the primary analysis or raise their caps.

**Primary comparison.** Use pass one only. For the eight injury cases, report each stage's first-choice matches over eligible outputs, availability out of eight and the paired counts of corrections, reversals and unchanged correctness. A match requires the first injury's own side, region and structure. An abstention misses a known injury. A missing verdict is unavailable. Report any ranked location on either control as a false alarm for that stage, with the number of controls assessed.

**Secondary measures.** Report location, abstentions, completion, cost and wall time separately. Use all three passes for [pairwise repeat agreement](scoring.md#compare-several-runs) within each play. Report the number of eligible pairs. The unit of analysis is the play, so thirty attempts still represent ten plays. No threshold for deployment or clinical use follows from this pilot.

Once attempts are logged, run the following offline. Reconcile each list with the ledger first. The scorer cannot count a directory that was never created.

```bash
python eval/check_phase2.py runs/phase2-v2/p??-r[123]
python -m injury_analysis score --annotations runs/phase2-v2/labels.json \
  --runs runs/phase2-v2/p??-r1 --output runs/phase2-v2/primary.json
python -m injury_analysis score --annotations runs/phase2-v2/labels.json \
  --runs runs/phase2-v2/p??-r[123] --output runs/phase2-v2/all-attempts.json
```

Preserve the original scores and publish aggregate failures alongside matches. Keep any later manual review separate. The pooled three-pass score is descriptive. Only pass one answers the primary question.
