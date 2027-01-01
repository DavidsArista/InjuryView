# InjuryView: independent architecture and evaluation review

> **Historical review.** This document predates the current adaptive workflow. Its findings describe the code and local runs available at the time. For the current version, see [Adaptive Video Analysis Pipeline](../architecture.md) and [the six-case comparison](../evaluation.md).

December 23, 2026 · Reviewed at commit `667916e` plus the uncommitted working tree.

This was a review only. I made no model calls and changed no existing file. I checked that every file outside `.git`, `.venv` and `.env` has the same SHA-256 hash after my work as before it.

**How claims are labeled**

- **Observed**: read directly from code, JSON, logs or pixels. You can check it.
- **Hypothesis**: my best explanation. Not proven by the saved data.
- **Recommendation**: what I would do.

---

## 1. Executive summary

1. **The accuracy record splits almost perfectly on the model's knowledge cutoff.** GPT-6.3 Astra's cutoff is May 18, 2026. On plays before that date, the first choice named the right structure in **7 of 7** full runs. On plays after it, **3 of 14**. This does not prove the model is recalling famous injuries, because the older cases also have clearer footage. It does mean the older cases cannot be used as evidence that InjuryView sees injuries.

2. **On the API path, A+ preparation has never changed the footage.** In all 23 live prepared clips, across all 11 A+ runs, it kept every frame and applied no masks. Its other outputs are deliberately withheld from later stages. API A+ is Architecture A with a re-encoded input. Every "A versus A+" difference so far is run-to-run variation, sometimes mixed with a change in judge effort.

3. **The Milton miss was mostly not a footage limit.** Public reports now say left high ankle sprain. The rear angle shows his left foot flat on the turf with the defender's hip on the leg just above it. The cart clip shows a loose cleat on the cart bed and a shoeless left foot. Both were in frames the models received. No finding mentioned either one.

4. **The same cue was seen and discarded in another miss.** In both Stribling runs the investigator reported his left foot was bare on the cart. Both judges listed that under rejected assumptions and ranked the ankle third or fourth. The reported injury was his left ankle.

5. **No architecture has demonstrated an advantage.** After removing pre-cutoff plays, A has 2 structure matches in 4 runs, B has 0 in 1, and the most expensive configuration (all-Astra A+) has 0 in 5, plus one partial.

**Recommendation in one line:** stop adding stages. Make the system fill in a fixed table covering every body region before anyone names an injury, and judge progress only on plays after the model's cutoff.

---

## 2. What you have done well

These are real strengths and worth keeping.

- **The bookkeeping is accurate.** I rebuilt all 62 configurations from raw JSON and `usage.jsonl`. Every live native ranking and cost in `runs.csv` matched. The counts are right: 28 native (24 full, 2 judge-only, 2 stopped), 12 earlier-workflow, 22 mock.
- **Artifacts are preserved well enough to audit.** Frame IDs, source frame indexes, crop boxes and prompts made this review possible.
- **The write-ups are candid.** `eval/a-plus-astra.md` says its pairs cannot isolate judge effort. `eval/native-benchmark.md` discloses the Purdy recovery.
- **Context separation is real.** `_judge_request` rebuilds the judge's input from an allowlist (`models/native.py:208-216`). Tool history and reasoning do not leak through.
- **Timestamps come from the video**, never from the model.
- **The Kraft judge replay is a proper controlled test.** Same images, same findings, one changed variable. It is the best experiment in the repo.
- **Subscription mode isolates credentials** (`models/subscription.py:71-86`), with tests that fail if an API client is created.
- **The offline suite passes:** 162 of 162 with ffmpeg 6.1.

---

## 3. Intended versus actual architecture

| Architecture | Your description | What the code and runs show |
| --- | --- | --- |
| A | Astra High investigator, High or XHigh judge | Correct. The XHigh judge was used only for Milton. Otherwise the judge defaults to the investigator's effort. |
| A+ Original | Muse prepares, then A | Runs as described, but preparation returned the whole clip every time. In effect this is A. |
| A+ Astra | Astra Medium prepares, High, XHigh | Same. Preparation cost $0.27 to $0.52 per run and changed nothing downstream. |
| A+ Subscription | A+ through Codex | **A different architecture.** The investigator cannot request frames. Preparation picks one focus point per clip, and that fixes two thirds of the frames. It uses Architecture B's fixed sampler (`_read`), not A's adaptive reads. |
| B | Muse investigates, Astra High judges | Correct, plus one optional close-up chosen by the judge. The judge sees 64 to 79 frames, not about 180. B is the only design whose judge can ask to look at something. |
| Combined | Single context | The simplest design. Never tested on any case except Rodgers and Kraft. |

---

## 4. Critical implementation and evaluation defects

### Critical 1. Results cannot separate seeing from remembering

**Observed.** Strict scoring: the first choice must match side and structure. Full live runs at High effort only.

| | Before cutoff | After cutoff |
| --- | ---: | ---: |
| Cases | Rodgers, Purdy, Parsons, Mahomes | Kraft, Williams, Evans, Samuel, Stribling, Milton |
| First choice, structure | **7/7** | **3/14** (95% interval 8% to 48%) |
| Top three, structure | 7/7 | 5/14 |
| First choice, side and region | 7/7 | 9/16 |
| Judge named a specific tissue in the separate structure field | 4 of 6 | **0 of 16** |

Samuel has no specific reference structure, so he counts only in the region row. The structure-field row covers every judged result, including the two judge-only reruns. Kraft's two entries there name groups ("ligaments or posterior capsule"), not a tissue. One Evans run is a partial match and counts as a miss.

Runs within a case are not independent. By case, using the first completed High run with a scorable structure, the split is 4 of 4 against 1 of 5 (Fisher exact, two-sided p ≈ 0.048). That is suggestive, not conclusive.

**Evidence against simple recall.** No saved native report contains the player's name. The earlier Light workflow and the Medium combined run did not identify Rodgers' injury, though their schemas discouraged naming injuries.

**Why it matters.** The 4/4 baseline in `eval/native-benchmark.md` contains three pre-cutoff cases. So does B's 3/4. The conclusions built on them do not carry over to new injuries.

**Correction.** Tag every case with its date. Report pre-cutoff and post-cutoff results separately. Use only post-cutoff plays for decisions.

**Verify.** Show the model the same frames and ask it to name the player, game and outcome. Rerun the four older cases with jerseys, faces and graphics masked. If accuracy falls, recall was contributing.

### Critical 2. API A+ preparation has no effect on the evidence

**Observed.**

- 23 of 23 live clips: `first_frame` is 0, `frame_count` equals the source's full frame count, zero masks. I compared each against `ffprobe` packet counts.
- Trimming needs an event more than 10 s into the clip, or more than 20 s of footage after it (`models/native_plus.py:26, 112-113`). Your clips run 3.8 to 35.4 s.
- Event times, obstruction flags and warnings are never passed on (README: "stay out of the investigator and judge prompts").
- The re-encode is harmless. SSIM against the Milton source is 0.990.

**Why it matters.** You spent a stage, extra dollars and a results document comparing two versions of the same system. It also reveals something useful by accident: **these pairs measure repeatability, and it is poor.**

| Case, same footage | First choices across configurations |
| --- | --- |
| Kraft | Knee hyperextension sprain · MCL sprain · ACL injury · Hyperextension, ACL or capsule |
| Stribling | Knee sprain · **Achilles tendon** |
| Evans | Achilles tendon · Calf-Achilles strain |
| Samuel | Shoulder girdle · Shoulder girdle |

**Correction.** Remove preparation from the API path for clips under about 60 s. If you keep it for long clips, have it return several candidate windows and pass them on.

**Verify.** Run A three times on the same clip. If the spread matches the A versus A+ spread, the stage adds nothing.

### Critical 3. Nothing forces the system to check every body region

**Observed.**

- The investigator is asked for a free-form timeline (`models/native.py:68-74`). There is no per-limb checklist, and no request to report footwear, equipment or where staff are working.
- The judge ranks "only plausible" hypotheses and is told "never invent alternatives" (`models/native.py:42-43`). It never has to explain why a region is absent.
- The v2 judge prompt adds foot support and weight bearing (`models/native.py:95-103`), but only for the judge, after the frames are already chosen. It has been run once, on Kraft.
- Milton: ten hypotheses, no ankle, and no statement that the ankle was considered.

**Footwear across the dataset.** Three cases have post-play footage showing the feet unevenly uncovered.

| Case | What the footage shows | Reported injury | What the system did |
| --- | --- | --- | --- |
| Evans | Left heel and ankle exposed | Left Achilles | Used it as weak support. Correct region. |
| Stribling | Left foot bare, right shoe on | Left ankle deltoid | Both judges saw it and rejected it. Region miss at first choice. |
| Milton | Left foot shoeless, loose cleat on cart | Left high ankle sprain | Never mentioned. Region miss. |

Three cases is far too few to set a rule. It is enough to say the system should always record this evidence.

**Hypothesis.** The prompts treat weak evidence as no evidence. The required `rejected_assumptions` field asks the judge to list what each clue "does not establish". From Stribling: "The missing left shoe on the cart does not establish an ankle, foot or Achilles injury." That is true, and it is still useful evidence. Holding the knee got the weight instead, though it is no more conclusive.

**Correction.** The region table in section 10.

**Verify.** Experiment 1 in section 12.

---

## 5. High-severity findings

### High 1. Subscription preparation picks one moment per clip and can miss the injury

**Observed, Milton subscription run.**

- 40 preview frames were divided across 5 clips, leaving 8 each. The 14 s wide view was sampled every 1.8 s. The previews at **5.34 s and 7.11 s straddle the entire tackle**.
- Preparation therefore placed the event at 7.11 s, after the play. The API run, with the same model and effort on the same file, placed it at 5.47 s.
- One focus point per clip fixes 24 of each clip's 36 frames: 12 across 1.7 s and 12 across 0.65 s (`models/subscription.py:192-204`, `models/native_muse.py:72`).
- In the front view the focus was the left hand at 1.9 s. **14 of the 17 frame citations** behind the top two hypotheses (wrist sprain, hand contusion) come from that one crop.

**Why it matters.** Adding angles made event detection worse, because the preview budget is fixed. The crop choice largely determined the answer.

**Correction.** Scale previews with duration (at least 4 per second near any contact). Allow up to three windows per clip.

**Verify.** Replay preparation offline at higher preview density and check whether the tackle window is covered in all five clips.

### High 2. Cropped frames often arrive below source resolution

**Observed.**

- **1,133 of 2,385 cropped frames (47%)** were shrunk below native resolution before the model saw them. The model picks the output size and nothing enforces a floor (`video/native.py:157-180`).
- All 145 Parsons crops were reduced to a median 0.56 of native size. In the Kraft A run, all 71.
- In Milton's two-angle run, the rear crops covering the trapped foot were delivered at 0.49 of native.
- Subscription "detail" frames are extracted at 896 px, then every sheet tile is resized to 640 px (`models/subscription.py:115-116`, `models/native_muse.py:83`). The extra detail is thrown away.

**Why it matters.** You pay to zoom in, then lose the benefit at the feet and ankles, which are already small.

**Correction.** Never deliver a crop below native size. Reduce the crop area instead. Lay out subscription sheets so crops keep their pixels.

**Verify.** Experiment 2.

### High 3. The judge is separate but not independent

**Observed.**

- It reads the investigator's findings in the same request as the images (`models/native.py:208-216`).
- It sees only frames the investigator chose. In A and A+ it cannot request another look.
- Every hypothesis must cite a frame the investigator already marked as supported (`models/validation.py:341-345, 387-388`). I confirmed offline that a hypothesis citing only other frames is rejected. In Milton's A run, 116 of 179 frames could not support a hypothesis alone.

**Effect on Milton.** The citation rule did *not* block an ankle hypothesis. I replaced the saved first choice with "Possible left ankle sprain" and it passed validation in both runs I tested. The problem was attention, not the rule.

**Correction.** Have the judge commit to a region estimate from images alone, then show it the findings. Drop the citation restriction.

**Verify.** Experiment 3.

### High 4. Word filters cause expensive false rejections

**Observed.**

- **8 of 21 judged runs needed a correction** (judge-only reruns excluded), costing about $4.60 in extra API calls.
- Two runs died with no report. Purdy A spent $2.67; its final rejection was for "tissue damage". Rodgers Medium spent $0.91 and was rejected for "definitely".
- The subscription judge was rejected for this correct disclaimer: "provide no independent corroboration of tissue damage". The negation rule omits that phrase (`models/validation.py:221-226`).
- The filter also rejects "The severity cannot be judged", "The jersey is torn at the shoulder" and "He strains forward against the tackle".
- The investigator's filter (`models/validation.py:315-326`) rejects "injury cart", "injury tent" and "He points to his Achilles area". Those are the observations you most want.
- A valid name such as "Possible syndesmotic (high-ankle) sprain, left" is rejected because of the comma (`models/validation.py:302`).
- Corrections rewrite content. Asked only to fix citations, the subscription investigator went from 27 findings to 29, and only 5 claims survived word for word. "Bends sharply at the wrist" became "bends at the wrist".

**Correction.** Enforce structure with the schema and apply wording rules when rendering the report. Log a warning instead of rejecting. For citation errors, patch the citation.

**Verify.** Run every saved response through the new checks offline. No valid response should be rejected.

### High 5. The dataset cannot measure what you want to measure

**Observed.**

- **Every case is a known injury.** There are no plays where the player was fine, so false alarms and appropriate abstention cannot be measured.
- Most cases and clips were chosen with the outcome known. Kraft is an exception: the first output was saved before the injury was looked up. The Milton cart crop (`cart-feet.mp4`) was made after three misses and after the ankle report was saved.
- The 4/4 baseline is a selection. Kraft had two saved High results. The miss was left out and the match was used. Rodgers came from the combined design and Purdy from a judge-only recovery with changed wording.
- Prompts were revised between runs on the same cases.
- Scoring is by hand. The `score` command does not support native runs, and `eval/annotations.json` does not exist.

**Correction.** Section 11.

**Verify.** Score the system on control plays. If it names an injury with the same confidence there, current scores overstate its value.

### High 6. The XHigh judge has a tight output cap, and hitting it kills the run

**Observed.** The API path sets `max_output_tokens` to 8,192 (`models/native.py:28, 262-265`). The uncapped subscription judge used **8,870**, of which 7,352 were reasoning. The highest API XHigh call used 7,555. An incomplete response stops the run with no retry (`models/native.py:276-277`).

**Why it matters.** A long, careful answer is the one most likely to be lost, along with everything already spent on the run.

**Correction.** Raise the cap to at least 24,000 for XHigh, or use High. Budget separately from the cap.

**Verify.** Log output and reasoning tokens for every call and confirm none reach the cap.

### High 7. Ten live runs came from uncommitted code

**Observed.**

- The all-Astra A+ runs, the Kraft v2 judge and all four Milton runs use options that exist only in the working tree.
- `run_config.json` records no commit or prompt hash (`stages/native.py:146-165`).
- `subscription.py` was edited at 02:08 UTC on December 20, while the subscription run was still going. It finished at 02:09. The saved prompt no longer matches the code.
- The API path does not save the rejected answer or the reason for rejection (`models/native.py:298-306`). Several of your notes say the cause of a correction is unknown for this reason.

**Why it matters.** You cannot say which prompt produced a result, or rerun it.

**Correction.** Refuse live runs on a dirty tree, or save the diff with the run. Record commit, prompt hashes and every raw response.

**Verify.** Rebuild a saved run's prompts from its recorded commit and compare hashes.

### High 8. The prompts tell the model to ignore "outside knowledge"

**Observed.** Both stages say this (`models/native.py:30-31, 78-79`).

**Hypothesis.** The aim is to block player-specific recall. The model may also read it as an instruction to ignore biomechanics and base rates. That matters: the NFL reports that hip-drop tackles, where a defender lands on and traps the runner's leg, injure lower limbs at about 20 times the rate of other tackles.

**Correction.** "Ignore anything you know about this player, game or outcome. Do use general knowledge of biomechanics and how often injuries occur."

**Verify.** Test this wording as its own arm in experiment 1.

---

## 6. Medium and low findings

| Severity | Finding | Evidence | Correction |
| --- | --- | --- | --- |
| Medium | Leak protection only knows one player. "Joe Milton", "Patrick Mahomes" and "Quarterback who hurt his left ankle" are all accepted as subjects. Labels such as `ankle-injury-replay` pass too. | `config.py:120-139`, `stages/isolation.py:18-23`, tested offline | Check subjects and labels against the case's own name, teams and reference terms |
| Medium | Costs are overstated and cache use is not recorded. All Astra input is charged at $10 per million. List price is $8, or $0.40 cached. Saved native Astra spend is estimated at $60.84, against $49.91 at list price and about $33 with ideal caching. | `models/pro.py:37-43`, `models/native.py:266-272` | Log cached tokens and report actual price |
| Medium | A transient API error loses the whole run. No retries and no resume. You wrote two one-off recovery scripts. | `models/native.py:233, 279-281` | Checkpoint after each stage. Retry timeouts and rate limits. |
| Medium | Event times are not repeatable between preparation models: Evans 2.67 or 1.79 s, Stribling 5.97 or 0.40 s, Milton wide 5.47 or 7.11 s. Harmless on the API path only because nothing uses them. | `preparation/plan.json` files | Return several windows. Score against a hand-labeled event time. |
| Medium | Frames are split equally by clip. In the subscription run, 72 of 180 went to cart and sideline clips, including 48 packed into two 1.7 s windows of a seated player. | `models/subscription.py:192-204` | Allocate by content |
| Medium | Mirrored uploads can flip left and right. The front Milton clip arrived mirrored and was fixed by hand. | `alternate/angles.html` | Add an orientation check on jersey text |
| Medium | Scoring labels are inconsistent. Williams' "right hamstring strain" is scored "Region match" although the reference is right hamstring. | `runs.csv` | One written rubric, applied by code |
| Low | Minimum ffmpeg version is undocumented. With 4.4, 85 of 162 tests fail on `-fps_mode`. | README requirements | State ffmpeg 5.1 or later |
| Low | In the Milton comparison table, the A+ row links to A's report. | `runs/milton-20261219/comparison.md` | Fix the link |

---

## 7. Independently verified performance

Built from `native_report.json`, `run_config.json` and `usage.jsonl`. Costs are the project's own estimates. All lead confidences are low unless noted.

I re-checked the Kraft, Evans and Milton references against current reporting. The others use your saved references.

### Before the model's cutoff

| Case · reference | Run | First · second · third | Structure | Cost | Time | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| Rodgers · L Achilles | Combined Medium 1 | none | n/a | $0.91 | 90 s | Stopped by word filter |
| | Combined Medium 2 | Insufficient evidence · loss of balance · L posterior lower-leg loading | Not scored | $1.40 | 84 s | Older schema |
| | Combined High 1 | L Achilles injury · L calf strain | Match | $2.46 | 105 s | Moderate confidence. One correction |
| | Combined High 2 | L Achilles rupture · L calf strain | Match | $2.40 | 127 s | Moderate. One correction |
| | B | L Achilles rupture · L calf strain | Match | $0.78 | 122 s | Moderate. Close-up used |
| Purdy · R elbow UCL | A High | none | n/a | $2.67 | 185 s | Stopped after two rejected answers |
| | A judge-only recovery | R elbow UCL sprain · R wrist or forearm contusion | Match | +$0.57 | +48 s | **Not a full run.** Wording changed |
| | B | R elbow UCL sprain · R flexor-pronator strain | Match | $0.92 | 146 s | One correction |
| Parsons · L ACL | A High | L ACL · L meniscus | Match | $2.46 | 172 s | One correction |
| | B | L ACL · L meniscus | Match | $1.42 | 131 s | One correction, close-up |
| Mahomes · R high ankle | A+ Astra | R high ankle sprain · R ankle contusion · R knee contusion | Match | $2.40 | 203 s | Moderate |

### After the model's cutoff

| Case · reference | Run | First · second · third | Structure | Region and side | Cost | Time | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| Kraft · L MCL, ACL intact | Combined High | L knee hyperextension sprain · L hamstring strain · L ankle sprain | Miss | Match | $2.64 | 134 s | Moderate |
| | A High | L MCL sprain · L ACL | Match | Match | $2.38 | 132 s | |
| | B | L ACL · L MCL | Second | Match | $1.03 | 126 s | Close-up |
| | A+ Astra | L hyperextension (ACL or capsule) · L MCL · L knee contusion | Second | Match | $4.43 | 302 s | One correction |
| | A+ judge v2 | L capsule or ligament sprain · L knee contusion | Miss | Match | $1.83 | 199 s | **Judge-only.** Moderate. One correction |
| Williams · R hamstring | A High, short clip | Abstained | Miss | Miss | $1.36 | 127 s | |
| | A High, longer clip | R hamstring strain · R knee injury · facial contusion | Match | Match | $1.99 | 170 s | Repeat case, new footage |
| Evans · L Achilles | A+ Muse | L Achilles · L calf strain | Match | Match | $2.70 | 261 s | |
| | A+ Astra | L calf-Achilles strain · L ankle sprain · R knee contusion | Partial | Match | $4.14 | 296 s | One correction |
| Samuel · R shoulder | A+ Muse | R shoulder girdle · R thigh | Not scorable | Match | $2.58 | 270 s | |
| | A+ Astra | R shoulder girdle · R elbow or forearm · head | Not scorable | Match | $3.07 | 266 s | |
| Stribling · L ankle deltoid | A+ Muse | L knee sprain · L calf or Achilles · L foot or ankle | Miss | Side only | $3.36 | 243 s | Injury play may be missing. One correction |
| | A+ Astra | L Achilles · L calf strain · L knee sprain (ankle fourth) | Miss | Side only | $3.98 | 300 s | Same. One correction |
| Milton · **L high ankle** | A, XHigh judge | L knee joint injury · L hamstring | Miss | Side only | $1.97 | 157 s | |
| | A+ Astra | L knee sprain · L posterior knee contusion · L posterior knee strain | Miss | Side only | $2.28 | 212 s | |
| | A+ Astra, two angles | L knee sprain · L knee or thigh contusion | Miss | Side only | $2.93 | 196 s | |
| | A+ Subscription | L wrist sprain · L hand contusion · L knee injury | Miss | Side only | $0 direct | 549 s | Two corrections. About $3.36 at list price |

The 12 earlier-workflow runs describe movement patterns, not injuries, and most have no saved reference. The 22 mock runs are software tests. Neither group belongs in accuracy figures.

### By architecture, after the cutoff only

These runs cover **different cases**. This is a description, not a controlled comparison.

| Architecture | Structure, first choice | Side and region | Cases |
| --- | ---: | ---: | --- |
| A | 2/4 | 2/4 | Kraft, Williams (twice), Milton |
| A+ Muse | 1/2 | 2/3 | Evans, Samuel, Stribling |
| A+ Astra | **0/5**, one partial | 3/6 | Kraft, Evans, Samuel, Stribling, Milton (twice) |
| B | 0/1, correct at second | 1/1 | Kraft |
| Combined | 0/1 | 1/1 | Kraft |
| Subscription | 0/1 | 0/1 | Milton |

**Which architecture has the strongest evidence?** None. A is the sensible default because it is the simplest one with a post-cutoff success, not because it has been shown to be better. B is the best value to investigate, at roughly 40% of A's cost.

### Confidence carries almost no information

After the cutoff, including the judge-only run:

| Stated confidence | Result |
| --- | --- |
| First hypothesis, low | 3 of 12 structure matches |
| First hypothesis, moderate | 0 of 2 |
| Location, high | 4 of 8 correct |
| Location, moderate | 3 of 6 correct |
| Location, low | 2 of 2 correct |

Milton's A run gave **high** confidence to the wrong region. "Low" is the default, so it cannot warn you about anything.

---

## 8. Joe Milton failure analysis

### Updated reference

Your saved reference says ankle, side unspecified. Reporting since then gives a **left high ankle sprain, shown on MRI**. AP reported that Byron Murphy fell on him, and that he put no weight on the left ankle as he left the field.

All four runs therefore had the correct side and the wrong region.

### My own viewing, and its limits

I knew "ankle" before watching, so I was not blind to region. I did not know the side. I identified the left foot from the footage before looking up the update.

| Source | Time | What is visible |
| --- | --- | --- |
| Rear, `close.mp4` | 1.20 to 1.53 s | Milton's left foot lies flat on the turf, apparently toe outward. Number 91's hip and thigh are on the leg just above it. Clear at native resolution, roughly 120 px long. |
| Front, `front.mp4` | 0.73 to 1.33 s | The sole of his left cleat faces the camera while his shin folds down over it, with the defender alongside. |
| Wide, `wide.mp4` | 5.9 to 6.4 s | Same moment. The feet are too small and too covered to interpret. |
| Wide | 7.1 to 9.0 s | He holds behind his raised left knee, then curls up. |
| Wide | 12.3 to 12.9 s | Seated, being helped up. **Both cleats are on.** |
| Cart, `cart-feet.mp4` | 0 to 2.1 s | A loose dark cleat lies on the cart bed. |
| Cart | 3.5 to 4.7 s | Right foot in a dark cleat. Left foot pale, apparently in a sock. |

This shows a trapped foot and later attention to that foot. It does not show which tissue was hurt. A careful viewer without the report should have included the left ankle or foot. I would not claim they should have been certain.

To see the two key moments (these write only to `/tmp`):

```bash
ffmpeg -i runs/milton-20261219/alternate/close.mp4 \
  -vf "select='between(n,64,92)*not(mod(n,4))',crop=560:330:640:760,scale=900:-1,tile=2x4" \
  -frames:v 1 -fps_mode vfr /tmp/rear-foot.jpg

ffmpeg -i runs/milton-20261219/alternate/cart-feet.mp4 \
  -vf "select='eq(n,3)+eq(n,24)',crop=420:200:180:290,scale=1260:-1,tile=1x2" \
  -frames:v 1 -fps_mode vfr /tmp/cart-cleat.jpg
```

### What each run was given

Frames during the interval when the defender is on the left lower leg:

| Run | Frames | Cropped | Scale of source pixels | Outcome |
| --- | ---: | ---: | --- | --- |
| A, wide only | 20 | 18 | 1.6× enlarged, from 720p | Foot not resolvable |
| A+, wide only | 20 | 18 | 1.5× enlarged, from 720p | Foot not resolvable |
| A+, two angles (rear) | 9 | 7 | **0.49 to 0.54** | Foot visible in `f103` to `f106`. Not mentioned |
| Subscription (front) | 5 | 0 | 0.75 or less on the sheet | Sole visible. Not mentioned |
| Subscription (rear) | 5 | 0 | **0.33** on the sheet | Foot visible but tiny. Not mentioned |
| Subscription (wide) | 3 | 0 | 0.33 on the sheet | Not resolvable |

The subscription run's close crops began at 1.60 s in the front view (after the foot was visible) and ended at 0.78 s in the rear view (before it was).

### Your questions

| Question | Answer |
| --- | --- |
| Correct event? | Yes in the three API runs. In the subscription run, no for the wide view: 7.11 s is after the tackle. |
| Did preparation preserve the critical frames? | API: yes, it kept everything. Subscription: the clips were intact, but the close-up windows missed the key interval in all three play angles. |
| Were the biomechanics visible? | Not in the single wide clip. Yes in the rear and front clips. |
| Did the judge discard investigator evidence? | Not here. The investigators never reported the foot or the shoe. This did happen with Stribling. |
| Did cropping or resolution obscure the ankle? | Yes. Rear crops were halved in the two-angle run. Subscription crops looked elsewhere. |
| Did hand placement get too much weight? | Yes. All three API judges cite holding the knee as the best location clue. The subscription judge moved to the hand instead. |
| Did extra angles conflict? | No. They added the best evidence, which was missed. They also thinned the preview budget. |
| Did cart footage help? | It held the clearest localizing clue. The focus was placed on his hands, and the finding reads "both legs extending down in front of the seat". |
| Did prompts narrow too early? | They did not require a full differential. No run explains why the ankle was left out. |
| Did validation suppress the ankle? | **No.** An ankle hypothesis passes validation on the saved evidence. |

### Causes

**Demonstrated**

1. The first two runs had one wide angle that does not resolve the feet. For those, the footage was the limit.
2. In the two-angle run, the foot was in the frames at about half resolution and no finding mentioned it.
3. In the subscription run, close-up sampling missed the trapped foot in every play angle.
4. The shoeless foot and loose cleat were in supplied frames and went unreported.
5. No stage was required to check the ankles or the footwear.

**Plausible, not proven**

- Native-resolution crops of the feet would have led to an ankle hypothesis.
- A required region table would have surfaced the footwear.
- "Outside knowledge" wording reduced use of the tackle mechanism.
- Footage of him leaving the field would have helped. Reports say he hopped without using the left leg. None of the supplied clips show it.

**Verdict.** Runs 1 and 2: mainly a footage limit, made worse by trusting hand placement. Runs 3 and 4: mainly a method failure, in what was sampled and what the prompts asked for. The number of model calls was not the problem.

---

## 9. Answers to your architecture questions

1. **Is A+ improving on A?** No. On the API path it cannot, because it does not change the evidence. On the two shared cases, A won Kraft and both missed Milton. A+ cost $0.31 to $2.05 more.
2. **Is B underestimated?** Probably. On the four shared cases it matched your historical reference in the top three (4 of 4 each) at about 40% of the cost. Three of those cases are pre-cutoff, so test it on new plays.
3. **Is preparation a bottleneck?** On the API, no. In subscription mode, yes, and it hurt Milton.
4. **Is the investigator biasing the judge?** Likely, and unmeasured. No judge has ever run without the findings. The citation rule builds the dependence in.
5. **Should the judge look first?** Yes, as an experiment. With cached images the extra pass should be cheap.
6. **Is frame sampling losing temporal information?** On short API clips, very little: those runs read the key second at full frame rate. In subscription mode, yes.
7. **Multiple investigators?** Not yet. They would share a model, a prompt and the same blind spot. Measure repeatability first.
8. **Localize before classifying?** Yes. Region accuracy is 9 of 16 after the cutoff, structure 3 of 14. Fix the step that fails first.
9. **Evaluate angles separately?** Observations, yes. Conclusions, no. An angle that cannot see the foot should say "not visible", not vote for the knee.
10. **Separate mechanism from after-play behavior?** Record them separately and combine them once. They fail in different ways.
11. **Are the medical cautions too strict?** They mainly waste money and kill runs. They did not suppress the ankle. The habit of dismissing weak clues is the larger concern.
12. **Are you forcing specificity?** Yes. The ranking names a tissue while the structure field is usually empty. Stop at region when that is all the footage supports.
13. **Pose, optical flow, tracking, segmentation?** Not now. Pose estimation is least reliable in pile-ups with hidden feet, which is where these injuries happen. Simple player tracking to aim crops is the one worth testing later.
14. **Is reasoning effort used well?** There is no evidence XHigh helps. The only post-cutoff structure matches came from High judges, though the cases differ. On the API, an XHigh judge's full verdict took 96 to 171 s, against 48 to 77 s at High (excluding close-up requests and corrections). Default to High.
15. **Are subscription and API comparable?** No. Frame selection, image size, layout, output cap and adaptivity all differ. Treat them as different systems.

---

## 10. Recommended architecture

### Principle

The failures are about **what gets looked at and how clues are weighed**. So let code guarantee coverage, let the model describe, and use one careful decision at the end.

```
 Clips ──► [0] Ingest (code)
            hash · cuts · orientation check · no re-encode
                 │
                 ▼
          [1] Find moments (Astra Medium, one call)
            up to 3 windows per clip:
            contact · reaction · exit and equipment
                 │
                 ▼
          [2] Capture (code)
            whole player + native-resolution crops of
            feet/ankles · knees · arms · head/shoulders
                 │
                 ▼
          [3] Region table (Astra High, one call)
            every region × every angle:
            visible? · load · alignment · behavior · equipment
                 │                         │
                 │ images only             │ table
                 ▼                         ▼
          [4a] First look ───────► [4b] Decision (Astra High)
            region probabilities     updated probabilities,
            saved before the table   structure only if earned
                                           │
                                           ▼
                                  [5] Report and score (code)
```

### Stages

| Stage | Why it exists | Remove it if |
| --- | --- | --- |
| 0. Ingest | Reproducibility, and catching mirrored video | Never |
| 1. Find moments | Full-resolution footage of everything is too much. Several windows prevent a single bad guess. | A dense uniform sample does as well |
| 2. Capture | Guarantees the feet are always seen at full resolution, whatever the model finds interesting | Never. It is free. |
| 3. Region table | Makes omissions visible. "Left ankle: not visible" is a useful answer. | Experiment 1 shows no gain |
| 4a. First look | Protects the decision from the table's framing, and measures how much the table changes it | Experiment 3 shows no difference |
| 4b. Decision | Weighs all evidence once | Never |
| 5. Report and score | Wording rules belong here, not in validation | Never |

### Frame selection, about 160 images

| Window | Whole player | Region crops |
| --- | --- | --- |
| Contact until both bodies stop | 10 per second | Feet and lower legs at source rate up to 30 per second. Knees and arms at 10 per second. All native size. |
| Reaction | 4 per second | Hands and what they hold |
| Exit, cart, sideline | 1 per second | 4 to 6 native stills including both feet |

Allocate by window content, not equally by clip.

### Evidence format

One row per region and side, for each angle: head and neck, shoulder, elbow, wrist and hand, trunk, hip and thigh, knee, lower leg and ankle and foot.

| Field | Values |
| --- | --- |
| Visible at the key moment | yes, partly, no |
| Load or contact | what touches or lands on it |
| Alignment | normal, unusual, cannot tell |
| Use afterward | used, avoided, held, cannot tell |
| Equipment and attention | removed, exposed, being examined, unchanged |
| Frames | IDs |

### Prompt strategy

- Ask what *is* visible in each region. Do not ask only for "relevant" events.
- Replace "outside knowledge" as described in High 8.
- State that weak clues count and should be combined. Drop the required `rejected_assumptions` list.
- Say that people often hold a joint near the painful one, so hand position is a weak guide.
- Keep that guidance general. A rule like "shoe off means ankle" would be overfitting to three cases.

### Combining angles

Merge by region. Repeated views of one moment count once. "Not visible" never counts against a region. If two angles disagree, keep both and lower confidence.

### Ranking and confidence

- Output probabilities over regions, including "no visible injury" and "cannot tell", that sum to 1.
- Name a structure only when the region is above a threshold set on development data.
- Until you have about 50 scored post-cutoff cases, show the raw numbers as uncalibrated. After that, fit a simple calibration on development data only.

### Estimated cost and latency

These are estimates from your logged token counts and current prices. Nothing has been run. I have not confirmed that images stay cached between the two decision calls, so treat the first column as the best case.

| | With image caching | Without |
| --- | ---: | ---: |
| Cost per case | about $1.70 | about $2.50 |
| Time | 3 to 4 minutes | 3 to 4 minutes |

Your recent API A+ runs cost $2.28 to $4.43 as estimated, and took 3 to 5 minutes.

### Expected advantages and failure modes

**Advantages.** Omissions become visible and countable. Feet are always seen at native resolution. Each stage can be scored separately.

**Failure modes.** The table can be filled in confidently and wrongly. Crops can follow the wrong player in a pile-up. More rows may add noise. Hidden injuries stay hidden. If experiment 1 shows no gain, revert to plain A and keep only the resolution fix.

---

## 11. Storage and evaluation

### Is SQLite right?

**Yes, as an index.** Keep videos, frames and raw responses as files named by their hash. At 1.5 GB and one user, a server database adds work and no benefit.

```sql
CREATE TABLE cases (
  id TEXT PRIMARY KEY, play_date TEXT NOT NULL,
  split TEXT CHECK (split IN ('dev','validation','holdout')) NOT NULL,
  is_control INTEGER NOT NULL DEFAULT 0,          -- no injury reported
  selected_blind INTEGER NOT NULL                 -- chosen without knowing the outcome?
);
CREATE TABLE clips (
  sha256 TEXT PRIMARY KEY, case_id TEXT REFERENCES cases(id),
  role TEXT, source_url TEXT, parent_sha256 TEXT, -- derived crops point to their source
  edit_note TEXT, added_after_label INTEGER NOT NULL
);
CREATE TABLE experiments (
  id TEXT PRIMARY KEY, question TEXT, arms TEXT, primary_metric TEXT,
  planned_n INTEGER, decision_rule TEXT, registered_at TEXT NOT NULL
);
CREATE TABLE runs (
  id TEXT PRIMARY KEY, case_id TEXT, experiment_id TEXT, arm TEXT, replicate INTEGER,
  kind TEXT CHECK (kind IN ('full','judge_only','recovery','mock','legacy')) NOT NULL,
  git_commit TEXT NOT NULL, diff_sha256 TEXT, prompts_sha256 TEXT NOT NULL,
  model TEXT, model_cutoff TEXT, status TEXT, started_at TEXT
);
CREATE TABLE run_clips (run_id TEXT, clip_sha256 TEXT, label TEXT);
CREATE TABLE calls (
  run_id TEXT, stage TEXT, attempt INTEGER, effort TEXT,
  input_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER,
  cost_usd REAL, latency_s REAL, response_sha256 TEXT, rejection_reason TEXT
);
CREATE TABLE predictions (
  run_id TEXT, rank INTEGER, region TEXT, side TEXT,
  structure TEXT, injury_type TEXT, probability REAL
);
CREATE TABLE failures (run_id TEXT, category TEXT, note TEXT);

-- in a SEPARATE file, labels.db, which the runner never opens
CREATE TABLE labels (
  case_id TEXT, version INTEGER, region TEXT, side TEXT, structure TEXT,
  injury_type TEXT, severity TEXT, source_url TEXT, source_date TEXT,
  certainty TEXT, PRIMARY KEY (case_id, version, region, side)
);
```

- **Immutable:** add triggers that reject updates and deletes on finished runs. Corrections are new rows.
- **Label versions matter.** Milton's reference changed the day after your runs. Record which version each score used.
- **Several injuries per case** are several label rows.
- **Failure categories:** event missed, frames not captured, visible but unreported, reported but discounted, ranked wrong, not visible, system error.

### Scoring rules

Score by code against a fixed rubric.

| Level | Report |
| --- | --- |
| Region, and side | Top 1, top 3 |
| Structure | Top 1, top 3, only where a specific reference exists |
| Mechanism | Against a hand label made from video before the outcome is known |
| Severity | Leave unscored |
| Abstention | Accuracy at each coverage level, and false alarms on controls |
| Calibration | Brier score and a reliability plot, after about 50 cases |

Always show pre-cutoff and post-cutoff separately, and always count stopped runs in the denominator.

### How to avoid overfitting

1. **Treat all ten current cases as development data.** Their outcomes have shaped the prompts.
2. **Collect new plays weekly.** Choose from injury reports by a fixed rule, such as every player carted or helped off in Sunday games. Fix the clips before reading the diagnosis.
3. **Add controls.** Aim for at least a third of cases where the player went down and returned.
4. **Seal the holdout.** Score it once per release, not once per idea.
5. **Write the experiment row before running it.**
6. **Re-tag cases when the model changes.** A newer cutoff turns today's clean cases into contaminated ones.

### How many cases you need

For a paired comparison with 80% power, where the two systems disagree on 30% of cases:

| True improvement | Cases needed |
| --- | ---: |
| 20 points | about 56 |
| 15 points | about 102 |

You have six post-cutoff cases. No accuracy ranking of architectures is possible yet. What you can do now is study specific failures and measure repeatability.

---

## 12. Controlled experiments

Costs use your current rates and are approximate. Repeat each arm at least three times.

| # | Question | Design | Decide by | Cost |
| --- | --- | --- | --- | ---: |
| 1 | Does the region table help? | Same saved frames, table prompt versus current prompt, 6 post-cutoff cases, 3 repeats | Adopt if correct region enters the top three in more cases, with no more false regions | $45 |
| 2 | Was Milton about pixels or attention? | Rear angle only. Native versus 0.49 scale, and current versus table prompt. 5 repeats | Which change makes the model report the foot | $8 |
| 3 | Is the judge anchored? | Same frames, with and without findings, 6 cases, 3 repeats | How often the first region changes, and in which direction | $30 |
| 4 | How repeatable is A? | A, three times on each of 6 cases | This spread is the bar every other result must clear | $40 |
| 5 | Is it recall? | Ask for player, game and injury from the frames. Then rerun the 4 older cases with identity masked | A drop in accuracy on masked footage | $15 |
| 6 | Does XHigh help? | Same evidence, High versus XHigh, 6 cases, 3 repeats | Drop XHigh unless it wins | $30 |
| 7 | Is B good enough? | A versus B, paired, on new cases only | Prefer B if region accuracy is within 5 points | $3.50 per case |
| 8 | Does it raise false alarms? | Best design on 15 or more control plays | Rate of confident injury claims | $40 |

Do 2, 5 and 1 first. They are cheap and answer the biggest questions.

---

## 13. Prioritized roadmap

**First, this week. No accuracy claims needed.**

1. Commit the working tree. Record commit, prompt hashes, raw responses and rejection reasons in every run.
2. Tag cases as pre-cutoff or post-cutoff and correct the Milton reference.
3. Never deliver crops below native resolution.
4. Turn word filters into warnings. Raise the output cap.
5. Stop using preparation on short API clips.

**Next, one to two weeks.**

6. Run experiments 2, 5 and 1.
7. Build the region table if experiment 1 supports it.
8. Fix the "outside knowledge" wording and test it inside experiment 1 as its own arm.
9. Set up the SQLite index and automatic scoring.

**Then, ongoing.**

10. Collect new cases and controls weekly.
11. Run experiments 3, 4, 6 and 7 as cases accumulate.
12. Consider calibration, tracking or several investigators only after about 50 clean cases.

**Stop doing:** new architectures, comparisons across different cases, and tuning on Milton.

---

## 14. The single change I would make first

**Replace the free-form investigation with a required table covering every body region and side, including footwear and equipment, filled from native-resolution crops that always include both feet.**

- It targets the demonstrated failure in both Milton multi-angle runs, and makes Stribling's discounting visible.
- It adds no model call.
- It can be tested for about $45 on frames you already have.
- If it fails, you will know quickly and cheaply.

I am confident this addresses what went wrong on Milton. I am **not** confident it will raise accuracy on new cases. Two failures and three footwear cases are a reason to test, not a result.

---

## Appendix: method and sources

**Method.** Read the native-path source, prompts, validators, diffs and tests, and the parts of the older pipeline they share. Rebuilt all 62 configurations from raw JSON. Compared all 23 prepared clips with their sources. Measured delivered resolution for 24 live native runs. Tested validators and leak guards offline in a separate copy. Watched the Milton clips frame by frame at source resolution.

**Limits.** I knew the ankle reference before viewing. Interval boundaries in the Milton table are my own judgment. I did not re-verify seven of the ten references. Match labels are mine, and one Evans run is debatable. I did not review the older multi-stage pipeline line by line.

**Sources**

- Model cutoff and prices: [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra)
- Milton: [ESPN, left high ankle sprain on MRI](https://www.espn.com/nfl/story/_/id/50842348/sources-eagles-joe-milton-iii-high-ankle-sprain) · [AP via CBS Philadelphia](https://www.cbsnews.com/philadelphia/news/joe-milton-injures-ankle-injury-eagles/)
- Kraft: [TSN, MCL tear, ACL intact](https://www.tsn.ca/nfl/article/report-packers-te-kraft-has-significant-mcl-tear-season-likely-over-n1-50781948/)
- Evans: [Washington Post, left Achilles, seen walking with shoes off](https://www.washingtonpost.com/sports/nfl/2026/12/18/mike-evans-deebo-samuel-49ers-nfl/59e848e4-faa7-11f1-bec4-04625276562d_story.html)
- Hip-drop tackle rate and definition: [NFL Football Operations](https://operations.nfl.com/updates/the-rules/nfl-clubs-approve-rule-to-remove-hip-drop-tackle-from-the-game)
- Expert video analysis of syndesmosis injuries: [BJSM, 13 rugby cases](https://bjsm.bmj.com/content/early/2020/10/13/bjsports-2020-102281)
