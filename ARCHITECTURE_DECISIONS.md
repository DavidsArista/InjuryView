# InjuryView architecture decisions

A running record of what we chose, why, and what would change it. Newest entry first. Start with the [Adaptive Video Analysis Pipeline](docs/architecture.md). Earlier entries retain the names used in the original runs. The [name and command guide](docs/research-history/README.md) connects them to the current documentation.

---

## Evaluation Protocol v3 · Check inputs before inference

An 89.25-second clip exposed a rounding difference between planned and sampled frame counts. A two-track MP4 also showed that FFmpeg could decode a different track from the one probed. Both steps now use the first video stream and a shared schedule. The exploratory judge checks the leading specific injury and phase evidence as well as the leading location. Historical simulations retain their original location triggers.

[Protocol v3](docs/phase-2-v3.md) locks the environment, inputs and attempt order before inference. It keeps missing attempts visible and reports structure agreement separately from wording agreement. The original [v2 protocol](docs/phase-2.md) stays pinned to its own checkout.

<a id="phase-2-v2--verify-the-execution-settings"></a>

## Evaluation Protocol v2 · Verify the execution settings

An exploratory 131-timestamp read exceeded FFmpeg's expression depth. Balanced additions preserve the timestamp windows and decode order at both the 180-frame review limit and 240-frame preview limit. The scorer now checks leading and trailing sites against the same structure vocabulary.

The [v2 freeze](eval/phase2-v2.json) includes the hamstring aliases, both fixes and an offline checker. A clean Git checkout alone could miss a runtime change to an output cap. New adaptive runs record the effective limits, prompt hashes, sampling settings and experiment lineage. The [protocol](docs/phase-2.md) keeps v1, exploratory and v2 attempts separate. The inference model and default budgets are unchanged.

## Phase 2 v1 · Freeze Architecture C for evaluation

**Started 2026-12-31.** The [evaluation protocol](docs/phase-2.md) pins the application and dependencies to `4b112ca`, including the corrected first-choice scorer. The [offline check](eval/check_phase2.py) compares the checkout and recorded settings with the [frozen profile](eval/phase2.json). No inference defaults changed.

The pilot uses `always` to compare both stages on the same images, including plays that `auto` would skip. Use the first attempt on each of ten independent plays for primary results. Two more passes measure consistency. Keep the development clips separate and lock the new cohort and references before generating predictions. Paid testing belongs to Phase 3.

## Phase 1.5 · Evaluation readiness

**Closed 2026-12-31.** The scoring and recovery changes landed in `30cd1d8`. The follow-up work through `d8df3dd` added stricter validation, changed what the judge sees and made the historical comparisons reproducible offline.

The location and specific injury rankings answer different questions. The [offline scorecard](docs/scoring.md) grades each first pick against its own reference and shows the denominators, judge changes, repeat agreement and estimated costs. Scoring still happens after generation. The published cases remain retrospective.

[Player identification](docs/cli.md#identify-the-player) uses shared constraints across modes. A [judge resume](docs/architecture.md#recover-a-partial-judge) can explicitly raise the total cap while preserving previous spending. A process lock protects concurrent runs. An interrupted request with an unknown charge blocks another attempt.

From [PR #1](https://github.com/DavidsArista/InjuryView/pull/1), we adopted bounded checks for cautious diagnostic wording. A separate change (`16a3b4b`) now gives the [judge](docs/architecture.md#what-each-model-call-sees) the same frames as the reviewer plus categorical observations and frame IDs in a fixed order. Reviewer prose, limitations and rankings stay out of the judge input. The six historical runs used the earlier prompt.

**Keep the Architecture C defaults.** In the [offline comparison](docs/evaluation.md#judge-policy-comparison), automatic judging would have skipped two of five calls and saved about 15% on those completed plays. Cutting the [frame cap](docs/evaluation.md#frame-efficiency) from 180 to 90 saved an estimated 1.79% and retained only 3 of 17 exact cited views for Milton. Keep `auto` and 180 frames. Use `always` for paired regression checks so we can score both stages on every completed play.

**Regression check.** We selected [Williams, Milton and Purdy](docs/evaluation.md#first-ranked-explanations) because the historical judge corrected two first choices and preserved one. Replaying the saved plans and responses reproduced the frame selections, routing decisions and first-choice scores for all three.

On 2026-12-31, all three live reruns completed at an estimated $3.50 total. The judge specified a high ankle sprain for Milton, where the reviewer had picked a general ankle sprain. The planner selected different frames on each rerun, so these results cannot isolate the judge prompt's effect.

**Offline scoring correction.** The original scorer credited 2/3 first choices at each stage. It missed Purdy’s judge result because “ulnar collateral ligament sprain of the elbow” placed the location last. The [scorer](src/injury_analysis/region_scoring.py) now accepts a trailing location for compatible structures. Rescoring the same predictions against unchanged labels gave the reviewer 2/3 and the judge 3/3. Only Purdy’s judge score changed.

Replaying known cases checks for regressions. It cannot establish held-out accuracy.

## Architecture C · Recovery and offline evaluation

The six-case development comparison left one valid review without a judge verdict. New runs save the review first, report partial outcomes explicitly and support [judge-only recovery](docs/architecture.md#recover-a-partial-judge) under the original total limit. Rate-limit retries are separate from structural corrections. Unknown spending blocks a resume.

[Offline scoring](docs/scoring.md) compares first choices against separate labels and preserves missing verdicts. The [published results](docs/evaluation.md) still describe the original runs. The reader now shares source metadata and decodes the union of chosen timestamps once per angle per phase. The prompt text and selection policy are unchanged.

## Architecture C revision · Astra plans close-ups for competing explanations

The previous finder concentrated its fastest sampling on one part of the
play at a time. The most useful evidence can occur during the lead-up or
a delayed reaction. Astra Medium now considers the whole preview sequence
and links each preliminary explanation to one or more requests for footage.
Different explanations can share a window or require separate close-ups.
The local reader retains the light overview of every angle, the 640-pixel
default crop limit and the 22,000-patch review budget.

Use `--adaptive-finder` for this revision. The previous `--sol-finder` flag
remains an alias. Run metadata records `adaptive_finder` and the actual model.
The planner replaces the Sol call and has a 4,000-token output allowance.
The review and judge prompts are unchanged. Both receive the selected
images without the planner's hypotheses or observations. The raw plan
is saved in `capture_plan.json`, with windows and rates in `moments.json`.

Williams and Milton were known design cases. A comparison with the earlier
three-phase runs tests the complete selection and ranking workflow on those
clips. Differences could also reflect variation between model calls.

## Earlier Architecture C revision · Before, during and after the fall

The earlier C judges ranked the knee first in both Williams clips and the
two-angle Milton run. On the longer Williams clip the judge ranked the
reference injury second, as it did for Milton. These are development cases
with known outcomes. Reruns can show how the answers change on these clips.
They cannot establish general accuracy.

The finder now includes the lead-up to the first movement change or contact
and looks for delayed reactions. Both assessments separately reconstruct
three phases, cite available frames and identify gaps before ranking.
They compare whether an earlier problem triggered the fall, whether the
fall introduced a separate load, and how ordinary movement fits the evidence.
Each hypothesis has a possible onset and an explanation of the later reaction.
Timing can remain unclear while the model still gives a tentative first choice.

The judge receives the same images and the original observation table and
limitations. The reviewer's phase observations, interpretation and rankings
stay hidden. This revision keeps the existing model calls, judge policies,
capture budgets and price checks. The finder can select different frames
on a rerun. With the Sol finder, the judge chose the right quadriceps on
the long Williams clip and the right knee for Milton. Both missed the
reference structure at rank one.

## Earlier Architecture C revision · One leading injury hypothesis

The first judged Samuel and Kraft runs ranked the target regions first. Both
stages left every optional tissue field empty. Those results address location
only. The original runs remain unchanged.

In C the reviewer and judge now reconstruct movement and rank specific injury
hypotheses separately from locations. A ranked location requires one best injury
guess, even with weak evidence. A tentative choice must explain the uncertainty.
An empty location ranking requires an explanation and no injury guess. The
judge sees the same frames, observation rows and viewing limitations. The first
mechanism assessment and both rankings stay hidden.

This uses the existing calls, capture settings and judge policies. Compare each stage against independent
labels for side and region, mechanism and first injury type separately. A match
on location gives no credit for injury type. Leave unknown references unscored.

## Earlier Architecture C revision · Adaptive capture and optional judge

**Status at implementation.** A is still the default. The revised C is available through
`native-video --sol-finder`. The dated design
below describes the earlier proposal. Its cost estimates predate this revision.

### Why change the design

All four Milton replay versions are complete. The same 55 rear-angle frames went
to Astra High five times per version. Both current-prompt versions scored 0/5.
Both region-table versions scored 5/5. Shrunk-table averaged about $0.33 per
review and full-table about $0.59 in logged estimates. All ten table answers
marked both feet loaded, including ordinary running steps. The local results are
in `runs/region-test-milton-comparison/CODEX_REPORT.md`.

This case was known during design. It supports testing smaller crops and more
specific load descriptions. It cannot establish accuracy, validate the finder,
or measure whether a judge improves the first review.

### What changed

1. Sol Low chooses a peak preview and a focus box for any part of the body.
   An uncertain location falls back to the whole player. Each angle retains
   an overview. The capture planner protects brief peak bursts when thinning frames.
2. Default crops fit within a 640-pixel long side. Contact bursts reach 30 fps
   for up to one second. Whole-player context, reaction and exit run at lower rates.
3. Astra High still fills all 16 rows. The new C load classification separates
   ordinary support and external contact from compression, entrapment and forced
   movement. Saved replay comparisons retain the original schema and scoring.
4. Astra Medium runs conditionally. The [command reference](docs/cli.md#architecture-c--adaptive-capture-and-conditional-judging)
   lists the provisional triggers and controls. Use the always policy to measure how
   often the judge helps or hurts, including on cases the automatic policy would skip.

The first judged runs with this version cost an estimated $0.9487 for Samuel
and $0.7902 for Kraft. These are baselines for the injury comparison revision.

---

## 2026-12-26 · Original Architecture C proposal

**Status:** A is the default in the code and is unchanged. Architecture C (`--sol-finder`), the crop option and the region-table test are built and pass offline tests. The first paid test, on Milton's rear angle, passed (below). C itself has not been run live.

### In short

- **A over A+.** A+ adds a paid step that doesn't change what the model sees.
- **A is the baseline, not the final design.** It missed Milton's ankle, and nothing in it makes the model report on every body region.
- **Test next: Architecture C, three calls.** GPT-6.2 Sol finds the key moments, code cuts the crops, GPT-6.3 Astra High does the analysis, and Astra Medium judges it.
- **David chose to keep the judge, at medium effort.** Claude had suggested removing it until a test showed it helps. Each run now saves both rankings, so the runs themselves will show whether it does.
- **No design has been shown to be more accurate than another.** If C can't beat A on the same plays, keep A.

### Why A over A+

1. A+ can only help if its preparation gives the investigator better footage. In the API runs it kept every frame of all 23 clips, and nothing later used the moment it picked.
2. A and A+ therefore analyze essentially the same video, and every full run used the same judge prompt. Differences in their results come from the play, chance or judge effort.
3. When A+ Subscription did use its preparation, it picked 7.11 s on Milton's wide clip, after the tackle was over.

First-choice results on plays after the model's knowledge cutoff (May 18, 2026):

| | A | A+ (Muse and Astra, API) |
|---|---|---|
| Right region | 2 of 4 | 5 of 9 |
| Right tissue | 2 of 4 | 1 of 7 |

These are mostly different plays, so this is not a controlled comparison. The region results are close to a tie.

**What would change this:** both run on the same plays, three times each with the same judge effort, and A+ gets the right region clearly more often.

### What A's six calls do

From the Milton A run:

| Call | Frames seen | Job | Reasoning about time |
|---|---:|---|---|
| 1 | 0 | Asks for clip details | None |
| 2 | 0 | Asks for first frames | None |
| 3 | 36 | Skims, picks where to zoom | Finds when things happen |
| 4 | 132 | Looks closer, asks for more | Finds when things happen |
| 5 | 179 | Writes the observations | Full sequence |
| 6 | 179 | Judge ranks the injuries | Full sequence, done again |

- Models get still frames, not video. Movement that falls between frames is lost.
- Milton's pinned left foot is visible for about 0.33 s (rear angle, 1.20 to 1.53 s). That is 1 or 2 frames at 4 per second and about 10 at 30 per second.
- The calls before the write-up were 23% to 47% of logged cost across the 16 saved runs that have a separate judge.

### Architecture C

| Step | A today | C |
|---|---|---|
| Clip details, first frames | 2 Astra High calls | ffprobe and ffmpeg, no model |
| Find the moments, choose crops | 2 or more Astra High calls | 1 GPT-6.2 Sol call, low effort |
| Analyze | 1 Astra High call, free-form | 1 Astra High call, region table and ranking |
| Judge | 1 Astra call, High by default | 1 Astra call, Medium |

1. **Find the moments.** Sol sees about 4 previews per second. It returns one to three wide time windows per angle, with a box for the whole player and one for the legs.
2. **Capture.** Leg and foot crops keep their source resolution, at up to 30 per second during contact. When the limits are tight, everything else is thinned first. A light view of every clip is always included, so a wrong choice by Sol can't hide the play.
3. **Analyze.** Astra High fills in one row for every body region and side, including shoes and equipment, then ranks regions before tissue. "Not visible" is a valid answer.
4. **Judge.** Astra Medium checks the table on the same frames and gives the final ranking. It isn't shown the first ranking. The report says when the two disagree.
5. **Check.** Code confirms every row is filled in and every cited frame exists. Medical wording gives a warning instead of a rejection.

Estimated cost is about $1.35 for one angle and $1.75 for two, based on Milton's clips with hand-placed boxes. The judge is about $0.60 to $0.80 of that. A cost $1.97 on the same single clip.

### Why Sol for finding the moments

| Model | Price per 1M tokens (in / out) | Sports action timing | Locating objects |
|---|---|---|---|
| **GPT-6.2 Sol** | $2 / $10 | 45.3 (tested on 6.1 Sol) | 64.1 |
| GPT-6.1 Terra | $1 / $5 | Not tested | 58.6 |
| GPT-6 Luna | $0.10 / $0.50 | Not tested | 37.2 |
| Muse Spark 1.3 | $1.25 / $4.25 | 32.0 | 31.3 |

Higher scores are better. These are general benchmarks, not football injuries. Prices were checked on 2026-12-26.

- **Pick on accuracy, not price.** Sol should cost about $0.07 per clip and Luna about $0.01. If this step misses the moment, Astra never sees it.
- **Every model is weak on short events.** On actions under 2 seconds, Sol found 14.8% under a strict overlap test and Muse found 2.4%. That is why the step should return wide windows.
- **Terra is the backup.**
- **Muse accepts at most 50 images per request.** A 14 s clip at 4 per second is about 57.
- **This is not a one-line swap.** OpenAI's `video_read` tool only works with GPT-6.3 Astra, so Sol needs ffmpeg frames sent as images.

### What went wrong on Milton

- His reported injury is a left high ankle sprain. All four runs got the side right and the region wrong.
- Two runs had footage where the pinned left foot is visible. Neither mentioned it.
- In the two-angle A+ run, those crops reached the model at about half size.
- Across all runs, 47% of cropped frames were shrunk below source size.
- The investigator prompt never asks about the feet, and no prompt asks about shoes or equipment. The optional A+ judge prompt (v2) asks about foot support in general, but it has only been used once, in a judge-only rerun on Kraft.

So crop size and attention are the first suspects. Reasoning about time comes after those.

### Next steps, in order

- [x] Add an option that stops crops being shrunk: `--full-size-crops`. Off by default, so A is unchanged.
- [x] Write the region-table prompt and a test command: `region-test`. It makes no API calls without `--live`.
- [x] **Milton rear angle, full-size crops and region table: PASS, 5 of 5.** See the result below. Logged cost $2.97.
- [x] **All three Milton comparison versions completed.** See the revision above for results.
- [ ] **Samuel check, about $4.** Full-size crops and region table, three times. His injury was the right shoulder. If the ankle comes back first, the prompt is only biasing the model toward feet.
- [ ] **Moment-finding test, about $5.** Mark contact times by hand on the saved clips first. Then run Sol, Terra and Muse on the same frames, three times each.
- [ ] **Region-table test, about $45.** Six recent cases on the same saved frames, current prompt against table prompt, three times each.
- [x] Build Architecture C as an option: `native-video --sol-finder`.
- [ ] **C against A, about $65.** Same six plays, three times each. Compare the judge's ranking with the first ranking on the same runs.
- [ ] Collect new plays and save the analysis before injury reports come out. Include players who were fine.

All costs are estimates. Paid runs need David's approval.

#### Milton result, 2026-12-26

Five separate GPT-6.3 Astra High reviews of the same 55 rear-angle frames. Raw answers and one `REVIEW.md` per run are in `runs/region-test-milton/`.

| Run | Left ankle or foot | Left knee | Can't tell | Areas marked as loaded |
|---|---:|---:|---:|---:|
| 1 | 22% | 17% | 53% | 9 of 16 |
| 2 | 29% | 20% | 40% | 8 of 16 |
| 3 | 27% | 23% | 40% | 9 of 16 |
| 4 | 32% | 19% | 37% | 10 of 16 |
| 5 | 24% | 14% | 53% | 11 of 16 |

- All five described the cleat under the defender, cited the right frames and ranked the left ankle or foot first. Earlier full runs ranked the knee or wrist first.
- None named a tissue. The reported injury is a high ankle sprain, so this gets the region, not the injury.
- "Loaded" is too easy to earn. Running steps counted, and the right foot was marked in all five. The ranking separates the two feet. The loaded field doesn't.
- The subsequent four-version comparison is summarized above. We knew the answer during design.
- Four of the five calls reused about 45,000 cached input tokens. The log charges those at full price, so the real cost was probably about $1.25.

#### Commands

Run from the InjuryView folder. Without `--live` the `region-test` commands only prepare frames and print the cost. Finished reviews are saved and never repeated, so the same command can be run again after a stop.

```bash
# Milton rear angle, all four versions
.venv/bin/python -m injury_analysis region-test \
  --from-run runs/milton-20261219/a-plus-two-angles --angle field \
  --expect left:ankle_foot --expect-window 1.20-1.53 \
  --output runs/region-test-milton

# Samuel false-alarm check
.venv/bin/python -m injury_analysis region-test \
  --from-run runs/replay-BhSMJY/live --arm full-table --repeats 3 \
  --expect right:shoulder \
  --output runs/region-test-samuel
```

```bash
# Architecture C on new footage. Add --mock for a free check of the capture.
.venv/bin/python -m injury_analysis native-video --sol-finder \
  --video data/raw/play.mp4 --label play \
  --subject "Quarterback in the black number 14 jersey" \
  --output runs/c-play
```

`native-video` spends money unless `--mock` is added. For the two `region-test` commands, add `--live --max-cost-usd 12` for Milton or `--live --max-cost-usd 6` for Samuel. `--expect` is used only for scoring and is never sent to the model. Results go to `results.md` in the output folder.

The current prompt is graded by a word search, so read its excerpts before trusting that column.

### What we still don't know

- Whether C is more accurate than A.
- Whether a separate judge helps, or whether medium effort is enough for it.
- How well Sol finds moments and places boxes on football footage. It has never been run on these clips.
- How much A's answer changes when the same play is run again.
- Whether the older cases did well because the model already knew those injuries. The first choice named the right tissue in 7 of 7 runs before the cutoff and 3 of 14 after.
- Which preparation model picks better moments. Muse and Astra Medium agreed on Samuel, but were 0.9 s apart on Evans and 5.6 s apart on Stribling. Nobody has marked the true times.

### Sources

- Repo: [earlier review](docs/research-history/OPUS_ARCHITECTURE_REVIEW.md), `runs/*/usage.jsonl`, `runs/*/preparation/plan.json`
- Diagram: [InjuryView Architecture C](assets/architecture.svg) (current revision)
- OpenAI: [models and prices](https://developers.openai.com/api/docs/models), [video understanding](https://developers.openai.com/api/docs/guides/tools-video-understanding)
- Meta: [prices](https://dev.meta.ai/docs/pricing-rate-limits), [image limits](https://dev.meta.ai/docs/video-understanding)
- Action timing: [Zero-shot temporal action detection benchmark](https://arxiv.org/abs/2612.15254) (THUMOS14 average mAP, and recall on short human actions)
- Locating objects: [Roboflow Vision Evals](https://playground.roboflow.com/evals) (RF-ODv2, low effort)
