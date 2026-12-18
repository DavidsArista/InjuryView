# Injury analysis

Evidence-first prototype for a short football clip. It inspects the video, extracts timestamped frames, and writes an observer timeline, mechanism candidates, a blind second look, a judge comparison, and a Markdown report.

This is not a medical-diagnosis tool. The report describes visible movement and possible mechanisms. Video alone cannot confirm a specific injury, tissue damage, or severity.

## What the first version does

```
video -> metadata -> timestamped frames -> contact sheets
      -> observer -> candidate analysis
      -> blind observer (fresh conversation, no prior report)
      -> judge -> report.md
```

Timestamps in the report come from frame presentation timestamps (`ffprobe`), not from the language model. If a model proposes different times, the pipeline replaces them before saving the artifacts.

The reference clip is a local file. This project does not download it.

Place it at:

```
data/raw/caleb_williams_injury.mp4
```

The analyzer is not told a public injury outcome, and it is not given a preferred mechanism for that clip.

## Requirements

- Python 3.11+
- `ffmpeg` and `ffprobe` on `PATH`
- A provider API key for live analysis. Pro uses both Meta and OpenAI. Mock runs need no credentials.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run the pipeline on a synthetic clip

This checks the full artifact path without an API key:

```bash
python -m injury_analysis make-fixture --output data/fixtures/synthetic.mp4
python -m injury_analysis analyze \
  --video data/fixtures/synthetic.mp4 \
  --output runs/synthetic-mock \
  --mock
```

Mock output is labeled as a fixture. It is not a reading of the pixels.

An inconclusive report opens with the possible explanations, why each came up and what limits confidence.
Suggestions without a separate final assessment retain their preliminary label. Sections 5 and 8
include the supporting frames. A visible movement can be clear even when its cause remains unknown.

## Native video with Astra

`native-video` uses GPT-6.3 Astra High in two separate contexts by default.

1. The investigator requests time ranges, sampling rates and crops with
   [client-side video reads](https://developers.openai.com/api/docs/guides/tools-video-understanding#read-video-in-your-app).
   It records observations and limitations for each angle. Its response schema excludes rankings and verdicts.
2. A fresh judge sees the subject description, validated observations and every sampled JPEG,
   grouped by angle and ordered by time. It can challenge the observations, compare explanations
   and abstain. The tool history, investigator reasoning and earlier reports stay out of its input.
   Both stages use the same model and images, so they can share errors.

Use `--effort` to set reasoning effort for both stages. For the original single-context workflow,
use `--combined` (default effort medium). For a paired comparison, run the same clips and subjects
in separate output directories with `--effort high` on both. Compare side and region, mechanism,
structure, abstentions and high-confidence errors against independently documented outcomes when
available. Use `run_config.json` for elapsed time and spend. Each run can select different frames.

Try the synthetic clip above first. This command uses FFmpeg locally and a scripted fixture.
It makes no API calls.

```bash
python -m injury_analysis native-video --mock \
  --video data/fixtures/synthetic.mp4 --output runs/native-mock
```

For a **paid** two-angle run, set `OPENAI_API_KEY` and supply a new or empty output directory.
The example uses the defaults for reasoning effort and budget.

```bash
python -m injury_analysis native-video \
  --video data/raw/side.mp4 --label side \
  --video data/raw/front.mp4 --label front \
  --subject "Ball carrier wearing white pants and a dark helmet" \
  --effort high --max-cost-usd 5 --output runs/native-01
```

- Use one label per video when supplying multiple angles. Each clip has its own playback clock.
  No focus windows are required. Use neutral labels and player descriptions.
- The original videos and audio remain local. OpenAI receives the subject, labels, technical
  metadata and requested JPEG frames, which can reveal player identity. The app uses
  `store=false` and replays prior results within this investigation.
- The defaults allow 120 seconds per clip, 180 frames across all reads including repeats
  (`--max-frames`), and eight investigator turns including the evidence report. The independent
  judge gets a separate generation. Astra may sample only part of
  each clip. A request that exceeds the frame allowance gets a message to narrow the read.
- The estimated $5 budget covers both stages together. Each investigation turn reserves for the
  conversation, uncompressed image patches, up to 8,192 output tokens and the judge's output
  allowance. The judge resends images to OpenAI for input token counting and generation.
  Its input cost can still exceed the remaining budget. Each stage can make one validation
  correction with the same frames if turns and budget remain. The app uses returned token
  counts and the same conservative rates as Pro. If either stage fails or the budget runs out,
  the run stops without a final verdict.
- The terminal and `report.md` show the first-ranked possibility, the visible evidence behind it
  and confidence in the match. If the judge abstains, they explain why. The linked `details.md`
  retains the full ranking, counterevidence, assessment by level and frame links.
  Each angle must have a cited finding. Review `native_report.json`
  for the structured verdict, `native_evidence.json` and `judge_prompt.txt` for the independent
  judge's inputs, `video_reads.jsonl` for requests and frame IDs,
  `decision_manifest.json` for source timestamps, and `usage.jsonl` for live estimates.
  A stopped run can contain prepared frames that never reached the model. Check
  `run_config.json` for completion. The existing multi-stage `score` and `--judges-only`
  commands require the separate observer and candidate artifacts produced by `analyze`.

### Architecture A+ · Muse preparation and two Astra reviews

See the [three A+ High replay results](eval/a-plus-results.md). These runs have
no paired Architecture A baseline on the same clips.

Use `--a-plus` to prepare the footage before running Architecture A with its existing
investigator and independent judge prompts. A remains the default. Choose one of
`--a-plus`, `--muse-investigator` or `--combined` per invocation.

```bash
python -m injury_analysis native-video --a-plus --mock \
  --video data/fixtures/synthetic.mp4 --output runs/a-plus-mock
```

The mock uses a scripted midpoint and makes no API calls. For a paid run, omit
`--mock`, supply a new output directory and set `OPENAI_API_KEY` plus `MUSE_API_KEY`
or `MODEL_API_KEY`. Use neutral labels such as `play` and `later-walk` for separate
clips. Describe the player with `--subject` and leave the outcome out of the input.

1. Meta Muse receives up to 40 silent preview frames total, divided across clips.
   It selects event and reaction frames and flags obstructions and diagnostic text.
   These previews can contain the original captions. One selection correction is allowed.
2. FFmpeg keeps 10 seconds before and 20 seconds after the event where available.
   It extends through two seconds after the last identified reaction when needed.
   With no visible event the whole clip stays. Each clip keeps a separate clock.
   The local encode removes audio, subtitles and source metadata, masks flagged diagnostic
   captions and preserves the selected frames at their original timing. Names and ordinary
   scoreboard graphics stay visible. Unsafe masks stop the run. Sampling can miss brief
   captions or movements. Inspect the prepared clips before treating a test as blind.
3. Astra receives its own frame budget (`--max-frames`, default 180), subject and labels.
   The preparation selections and quality warnings stay out of both Astra prompts.
   All three stages share the estimated `--max-cost-usd` limit. The default is $5.
4. See `preparation/plan.json` for source hashes, offsets, selections and warnings,
   and `preparation/angle1.mp4` etc. for the prepared inputs. Add each clip's
   `source_start_s` to its prepared timestamps to locate frames in the original.
   The summary flags limited lead-in, missing reactions and short follow-up.

### Architecture B · Muse investigation and Astra judgment

See the [four-replay comparison](eval/native-benchmark.md) for results and limitations.
Add `--muse-investigator` to `native-video` to opt in. The default remains the two-stage
Astra workflow (A). The older `--combined` mode is mutually exclusive with B.

```bash
python -m injury_analysis native-video --muse-investigator --mock \
  --video data/fixtures/synthetic.mp4 --output runs/muse-native-mock
```

Removing `--mock` starts a **paid** run. Use a fresh output directory and set
`MODEL_API_KEY` (or `MUSE_API_KEY`) and `OPENAI_API_KEY`. Both providers receive the
subject description and angle labels. Meta receives the overview images. OpenAI receives
all selected images and validated observations. Video files and sound stay local.
Use neutral labels. Identifying details can still appear in the pixels.

1. FFmpeg samples up to 24 overview images across the angles. Muse Spark 1.3 describes
   visible events and selects one frame per angle. The app validates observations,
   coverage and frame references before continuing.
2. Python divides up to 40 additional frames across the selected moments, sampling
   1.7 seconds per angle where available. Short clips or low source rates can yield fewer.
3. Astra High gets the overview and focused images in time order per angle, along with
   the findings and limitations. Only Astra ranks injuries. It can request one closer
   look at a supplied frame and its neighbors. This adds up to 16 images spanning
   0.65 seconds, cropped to half the original width and height, and one more judge call.
4. Both stages share `--max-cost-usd` (default $5 estimated). Each stage allows at most
   one validation correction. The Astra input count includes images resent for a
   follow-up. Missing usage, transport failure or exhausted budget stops the run.

The total cannot exceed `--max-frames`. Allow at least two per angle. The overview
and focus budgets are shared equally across up to 24 angles. `--effort` applies to Astra.
The offline fixture exercises local sampling and report generation. Mock HTTP tests
exercise optional close-ups, corrections and budget handling.

Check `muse_scout.json` for the selections, `video_reads.jsonl` for the actual windows,
`closeup.json` and `judge_followup.txt` for an optional request, and `usage.jsonl`
for per-attempt estimates. The normal native report and frame links are unchanged.

### Reading the native verdict

The native report separates what the camera shows from possible injuries and how well the
footage distinguishes them. In `native_report.json`, read these fields under `final_verdict`.

| Field | Meaning |
| --- | --- |
| `observed_movement` | Summary of visible movement. The per-angle findings link to frames. |
| `location`, `mechanism`, `structure` | Independent judge only. Each includes a value, confidence, rationale and frame IDs. An unresolved level has null value and confidence. The report leaves severity undetermined. |
| `ranking` | Injury hypotheses in order of visual support. An empty list means the model abstained. |
| `evidence_sufficiency` | How well the footage distinguishes the first possibility from the strongest alternative, including ordinary movement during contact. |
| `rationale` | A comparison of the explanations and the key frames behind any visual preference. |
| `evidence_needed` | Missing observations, starting with the one most likely to resolve the uncertainty. |

The native review uses three levels of visual support.

- `supports_leading_hypothesis` means a visible feature clearly favors the first explanation.
- `suggestive` means a clue gives the first explanation an edge, but a competing explanation
  still fits or an obstruction limits the comparison.
- `inconclusive` means no clear visual preference. The report explains why the possibilities
  are hard to separate. An empty ranking explicitly indicates that none had meaningful support.

Both levels that express a preference require a frame cited in the rationale, the first hypothesis
and a directly or partially supported finding. Suggestive and inconclusive reviews also need a
specific missing observation. Rankings and confidence labels alone never determine the level.

Each hypothesis label starts with “Possible” and
includes the side when visible. Each entry explains support, counterevidence, missing evidence
and confidence in the visual match. At least one cited frame must also appear in a directly or
partially supported finding. Confidence describes the match to visible movement, not a clinical
probability. Video alone cannot establish a diagnosis.

Older native reports used a movement category on each ranked item, including an entry for
insufficient evidence. New native reports use the separate sufficiency field instead. Saved
runs and the Light and Pro formats are unchanged.

## Pro mode

Add `--pro` to `analyze` to use Muse Spark 1.3 for observation and GPT-6.3 Astra for decisions. The original single-provider workflow remains the default. Pro sends images and analysis text to both providers during a live run. It reads `MODEL_API_KEY` (or `MUSE_API_KEY`) and `OPENAI_API_KEY` from the environment or the ignored project `.env`.

### Light first run

Use `--light` in place of `--pro` for a first pass. This keeps the same Muse evidence, image detail and two Astra decisions. Both Astra calls use low reasoning effort. Optional investigations default to zero and can be enabled explicitly with `--max-investigations`. Validation retries and the estimated $5 budget still apply. Lower effort may reduce output tokens. The image and input charges still apply.

For an offline rehearsal use `--light --mock`. To compare against full Pro, repeat the command with `--pro --judges-only` in place of `--light`. Keep the same mock setting. This reuses the saved Muse evidence.

### Offline rehearsal

Run both commands from the project root. Mock mode uses deterministic responses and never makes API calls.

```bash
.venv/bin/python -m injury_analysis make-fixture --output data/fixtures/synthetic.mp4
.venv/bin/python -m injury_analysis analyze --pro --mock \
  --video data/fixtures/synthetic.mp4 --output runs/pro-demo
```

### Live analysis

This example uses two local angles and incurs API charges. Use a fresh output directory for a new analysis.

```bash
.venv/bin/python -m injury_analysis analyze --pro \
  --video data/raw/backview.mov --label back --clip-window 0-11.45 \
  --video data/raw/fornt.mov --label front --clip-window 0-2.92 \
  --broad-fps 4 --focused-fps 8 --max-frames 125 \
  --subject "Quarterback wearing number 8, white jersey and purple pants" \
  --max-cost-usd 5 --max-investigations 2 --output runs/pro-front-back
```

1. Two separate Muse conversations receive the broad frames. Neither sees the other pass. Python compares the observations within each angle.
2. Muse reviews consecutive source frames around a nomination on each angle, with the blind pass as a fallback. Muse receives close-ups and the first timeline when proposing preliminary hypotheses.
3. Astra on High sees both timelines, the comparison, all broad frames and the close-up images and findings. The preliminary ranking is withheld. Astra may request an additional window around a broad frame ID. Python looks up the source and extracts a bounded sequence on that angle. Each follow-up runs in a fresh High conversation. Set `--max-investigations` to 0, 1 or 2. The default is 2.
4. A fresh Astra call on XHigh receives the images, reviews and preliminary hypotheses. It can change the order, add alternatives or put insufficient evidence first. Section 8 and the scorer use this final ranking. Each finding is restricted to one angle. Python validates citations and binds times from frame metadata.

Pro fixes the two model versions for cost accounting. `--stage-images` affects the preliminary candidate stage in Pro. Both main Astra calls receive all sampled broad frames. `--review-max-frames` also applies to follow-ups.

### Costs and recovery

The default `--max-cost-usd 5` is an estimated limit per invocation. It cannot guarantee an invoice cap. Before a generation the router reserves for that call and the output allowances of remaining mandatory decisions. It estimates Muse input from bytes and image count. It uses the OpenAI input token count endpoint for Astra, which also receives the request images. The router uses [Meta standard prices](https://dev.meta.ai/docs/pricing-rate-limits) and conservatively charges Astra inputs at the [30-minute cache-write rate](https://developers.openai.com/api/docs/models/gpt-6.3-astra), including the long-context tier. Each paid attempt counts. Schema and evidence failures get one retry within budget. Transport failures, absent usage or insufficient budget stop the run. Check `usage.jsonl` and `invocations.jsonl` for estimates. Check provider billing for actual charges.

Once Muse finishes, `pro_evidence.json` records the settings and file hashes. To rerun just the decisions, repeat the same command with `--judges-only`. Keep the same output directory, files, subjects, sampling and mock setting. The limits can change. This starts a new invocation with a new budget and skips all Muse calls. A missing or mismatched checkpoint stops the run. Earlier Pro decision text and logs move under `prior_decisions/`. Keep a separate run directory to preserve all original media.

The review log is `evidence_reviews.json`, the combined frame index is `decision_manifest.json`, and the final structured result is `judge_report.json` under `final_verdict`. The candidate report remains available for comparison.

## Run the reference clip

Broad sampling defaults to 4 frames per second. Focused sampling defaults to 12 frames per second and is used only when you pass a window. Choose that window after you watch the clip. Do not expect the tool to know it.

Mock rehearsal:

```bash
python -m injury_analysis analyze \
  --video data/raw/caleb_williams_injury.mp4 \
  --output runs/caleb-example \
  --broad-fps 4 \
  --focused-fps 12 \
  --focus-start START \
  --focus-end END \
  --mock
```

Vision-model run:

Put the Muse Spark key in `.env` in the project root (`MODEL_API_KEY=...`). That file is not committed. The shell environment is used instead when the variable is already set. The default model is `muse-spark-1.3`. Set `MUSE_MODEL` to change it. Use `--provider openai` with `OPENAI_API_KEY`, or `--provider anthropic` with `ANTHROPIC_API_KEY`, for the other adapters.

```bash
python -m injury_analysis analyze \
  --video data/raw/caleb_williams_injury.mp4 \
  --output runs/caleb-example \
  --broad-fps 4 \
  --focused-fps 12 \
  --focus-start START \
  --focus-end END
```

`--resume` reuses frames already extracted in the output directory only when the sampling settings match and each video has the same content hash (sha256) as when the frames were extracted. A different or re-exported video is refused, not silently reused. The saved observer report is reused only when its request fingerprint matches exactly: the same frames, prompt, subject lines, provider, and model. Otherwise the observer runs again. For example, mock output is never reused in a real run. With ordinary `--resume`, the candidate, blind, and judge stages run again. Runs made before fingerprints existed cannot be resumed.

`--stage-images cited` (the default) sends the candidate and judge stages only the frames that earlier passes cited: the observer's frames for the candidate, and the frames cited by either observer pass or the candidate report for the judge. Each stage's prompt lists only the frames it sees, and a citation of any other frame is rejected. When those frames do not fit as individual images, new contact sheets are built from them in `stage_sheets/`. Both observer passes always see every frame. `--stage-images all` sends every frame to every stage, for comparison. The report's limitations section says how many frames each stage saw.

`--source-offset SECONDS` prints an upstream source time next to each clip-relative time. Analysis stages still see clip-relative times only.

`--second-look` adds a full-resolution pass after the observer. The observer nominates one moment per angle (a step, foot plant, or push-off at or just before the first movement change) and, when it can, a box around the followed player's hips to feet. For each angle the pipeline extracts every source frame from 0.6 s before to 0.3 s after the nominated frames, crops the box at source resolution (padded widely to the sides and below, toward the feet), and asks a fresh conversation to describe the window frame by frame. That conversation gets the window's frames, three outlined full frames for identity and contact context, and the subject line. It does not get the observer's text. An angle with no nominated window falls back to the observer's earliest onset. `--review-max-frames` (default 36) caps a window; over the cap it keeps a consecutive block with the nominated frame and most of the frames before it. Outside Pro mode the second look is saved and reported, but the candidate ranking and judge do not use it, so a run with the flag can be compared directly with the observer passes from the same run.

Useful flags: `--broad-fps`, `--focused-fps`, `--focus-start`, `--focus-end`, `--subject`, `--model`, `--mock`, `--resume`, `--max-duration`, `--max-frames`.

`--subject "QB, 18, Brown Jersey with White pants"` tells every pass who to watch. Repeat the flag to name other players so they are not confused with the first. The line is an identity, not an injury finding. A changed subject on `--resume` changes the observer's fingerprint, so the observer runs again.

## Artifacts

Each run writes:

```
runs/<run-id>/
  metadata.json
  frames/
  frame_manifest.json
  contact_sheets/
  stage_sheets/
  observer_report.json
  candidate_report.json
  blind_reanalysis.json
  judge_report.json
  report.md
  run_config.json
  invocations.jsonl
  usage.jsonl
  prompts/
  second_look.json           # with --second-look
  second_look/               # review frames, crop sheets, outlined context frames, review_manifest.json
```

`run_config.json` holds the latest invocation. `invocations.jsonl` adds one line per invocation with its status, which stages ran or were reused, and usage totals. `usage.jsonl` has one row per model call in the latest invocation: stage, attempt, image count, input and output tokens when the provider reports them, and latency. Each model artifact records an `input_fingerprint`, the hash of the request that produced it.

`prompts/` is an audit log of the text sent to each stage. The blind pass is a new conversation with the same frames and observer instructions. It does not receive the first report, the candidate ranking, or an external ground truth.

## Tests

```bash
pytest
```

The tests build short synthetic videos with ffmpeg. They check presentation timestamps (including files whose timestamps do not start at zero), resume fingerprints, multi-angle handling, schema validation, report sections, scoring, and that the blind pass cannot see the first report. They do not claim to analyze the reference clip.

An autouse fixture in `tests/conftest.py` keeps the tests away from real credentials. It stops the project `.env` from loading, removes provider variables, and blocks network connections. A key in `.env` cannot be used by `pytest`.

## Scoring against human labels

Scoring compares saved artifacts with labels a person wrote from the frames. It makes no model calls, and the analysis pipeline never opens the labels file. Agreement between the two observer passes is not treated as accuracy.

1. Get each video's hash. Labels identify videos by content, not by file name:

   ```bash
   python -m injury_analysis fingerprint --video data/raw/clip.mp4
   ```

2. Write labels in the shape of `eval/annotations.example.json`. Label only what the frames show, before reading any model output. Use `null` where the annotator cannot tell. Do not use public injury reports as labels.

3. Score one or more finished runs:

   ```bash
   python -m injury_analysis score \
     --annotations eval/annotations.json \
     --runs runs/clip-a runs/clip-b \
     --output eval/scores.json
   ```

When a run has `second_look.json`, the scorer adds a `second_look` row per angle, scored on the review frames. Set `playback_speed` to `null` when it is unknown, such as a replay filmed off a screen.

For each angle and each observer pass, the scorer reports onset time error in seconds and frames, contact status, and the side of the first visible change. For each run it reports whether the leading candidate matches an optional mechanism label, how many judge claims cite frames outside their own frame list, and model calls, tokens, and latency from `usage.jsonl`. The onset is the earliest `onset` observation on that angle about the first `--subject`, or about a player marked `unclear`.

## Limits

- Local clips of one play (one or more camera angles), command line only.
- No player tracking, pose estimation, or training. The second-look crop box comes from the observer's reduced view, is padded, and stays fixed for the window.
- The vision model sees individual frames when there are few of them, and labeled contact sheets when there are many. Original frames are kept either way.
- Clips longer than 120 seconds are rejected unless you raise `--max-duration`.
- A real reading of the reference clip requires the local file and `MODEL_API_KEY`. The mock path will not invent one.
