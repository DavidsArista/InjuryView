<a id="six-replays-with-architecture-c"></a>

# Six replays with the Adaptive Video Analysis Pipeline

[Home](../README.md) · [Example report](../examples/sample-report.md) · [Method](architecture.md) · [Limitations](limitations.md)

**Six attempts, five judge verdicts, one incomplete run.** On the five completed comparisons, the updated judge's first choice matched the reported side and structure in five cases. The previous judge and the updated first reviewer each matched three. All five updated verdicts were tentative.

**No completed case is a clean held-out test.** Purdy, Parsons and Rodgers predate the [model’s May 18, 2026 knowledge cutoff](https://developers.openai.com/api/docs/models/gpt-6.3-astra). Williams and Milton were known misses used to refine the design. The other three completed cases are widely reported plays that a model might recognize. The exercise cannot estimate performance on unfamiliar footage.

The [earlier review](research-history/OPUS_ARCHITECTURE_REVIEW.md#7-independently-verified-performance) reported 7/7 first-choice structure matches on pre-cutoff plays and 3/14 on later plays. Those are scored runs across earlier workflows with repeated cases and unequal footage quality. They are separate from the six pairs below. Prior exposure is a possible explanation for the gap.

## First-ranked explanations

Each player link opens the public reference used for comparison. The table shortens the model wording. The [run data](../eval/architecture-c.json) preserves the first-choice text and stage costs.

| Player | Previous judge | Updated reviewer | Updated judge | Updated cost |
| --- | --- | --- | --- | ---: |
| [Caleb Williams](https://www.chicagobears.com/news/caleb-williams-week-to-week-with-hamstring-injury) | Right quadriceps strain | Right quadriceps strain | Right hamstring strain | $1.18 |
| [Joe Milton](https://6abc.com/post/sources-eagles-joe-milton-iii-has-high-ankle-sprain-rest-season-jeopardy/20182963/) | Right knee PCL sprain | Left ankle contusion | Left high ankle sprain | $1.23 |
| [Brock Purdy](https://www.nfl.com/news/49ers-qb-brock-purdy-suffered-torn-ucl-in-throwing-elbow-in-loss-to-eagles) | Right elbow UCL sprain or tear | Right elbow UCL sprain | Right elbow UCL sprain | $1.11 |
| [Micah Parsons](https://www.latimes.com/sports/story/2025-12-15/micah-parsons-torn-acl-mri-out-for-season) | Left knee ACL injury | Left knee ACL sprain | Left knee ACL sprain | $1.02 |
| [Aaron Rodgers](https://www.nfl.com/news/jets-qb-aaron-rodgers-suffered-torn-achilles-will-miss-remainder-of-season) | Left Achilles tear | Left Achilles tear | Left Achilles tear | $1.08 |
| [Anthony Richardson](https://www.colts.com/news/colts-sticking-with-anthony-richardson-sr-as-starting-quarterback-who-aims-to-bounce-back-after-terrible-performance-in-week-16-loss-to-bengals) | Left elbow or forearm contusion | Left forearm contusion | No verdict · HTTP 429 twice | $0.90 known |

PCL and ACL refer to the posterior and anterior cruciate ligaments of the knee. UCL refers here to the ulnar collateral ligament of the elbow.

## Scoring rule

Compare the **first choice only** with the publicly reported side and anatomical structure or muscle group. A broad location alone does not count. A second-ranked match gets no credit. Score the reviewer and judge separately. Leave missing reference information unscored.

- **Williams** provides a useful disagreement. Both assessments chose the right thigh. Only the judge named the hamstring first. [Examine the timing](../examples/sample-report.md).
- **Milton** matched the reported left high ankle sprain. The images did not establish whether the cleat was pinned. Matching the injury label does not establish the exact mechanism.
- **Purdy and Parsons** matched the affected ligament and side. The public reports describe tears. The models' use of “sprain” does not establish severity.
- **Rodgers** matched the reported left Achilles tear. The footage left a calf strain plausible.
- **Richardson** had a reported hit to the left elbow and tingling. The team account does not establish a specific tissue injury. The first review localized the neighboring forearm. Both judge requests returned rate-limit errors. This case counts toward attempted runs only.

## How the comparison was made

Each pair used the same source clips, angles and subject description. The updated runs used the Astra Medium planner, High reviewer and Medium judge with `--adaptive-finder --judge-policy always --max-cost-usd 2`. The earlier runs used GPT-6.2 Sol as the Adaptive Frame Planner. The earlier versions also differed in their prompts across cases. The second Richardson judge attempt was a manual retry with the same frames and review. The current [recovery workflow](architecture.md#recover-a-partial-judge) was added afterward. The comparison does not isolate the effect of frame selection or the judge.

Each row represents one selected pair. Images can differ between the earlier and updated runs. In these runs, the judge saw the same images as its reviewer plus the observation table and limitations. The reviewer’s ranking fields were withheld. Current runs also withhold all reviewer prose. Shared inputs can lead both calls to make the same mistake.

| Estimated costs | Previous pipeline | Updated pipeline |
| --- | ---: | ---: |
| Same five completed cases | $4.84 | $5.62 |
| Mean per completed case | $0.97 | $1.12 |

The six updated attempts totaled **$6.51 in known estimated usage**, including $0.89554 for Richardson’s planner and first review. The two rejected judge requests returned no token usage. Totals use unrounded logs and can differ from the sum of displayed rows. These estimates reflect the recorded usage and may differ from provider charges.

The judge accounted for $2.08 of $5.62 in completed runs (37%). The first reviewer already matched the three older plays. The judge changed both design cases. This sample cannot establish the value of a judge on new plays. The five complete runs averaged 166 seconds.

## Judge policy comparison

Run `python -m injury_analysis ablate --offline` from the repository root. Add `--json` to inspect the per-event decisions. The five completed updated runs supply both first choices. Richardson has no judge verdict and stays outside all three paired comparisons. Its actual cost and incomplete status are shown separately. The completion count within this selected set cannot estimate a policy's success rate on new requests.

The export records each updated call's latency and the inputs to automatic routing from the saved review. These include unresolved share, the gap between the two leading locations, visibility, loading and whether the leading choice shares a citation with its table row. The offline comparison replays the historical location triggers without using reference labels. The export lacks the specific injury and phase evidence required by the [current routing policy](cli.md#adaptive-video-analysis-pipeline). Its savings estimate applies only to the historical policy.

- **Always** uses recorded judge results and wall times.
- **Auto** would keep the Williams, Milton and Parsons judge calls and skip Purdy and Rodgers.
- **Never** uses the first review for every play.

For a skipped judge, the simulation subtracts the recorded judge request latency and charges and leaves every other stage unchanged. The estimate ignores possible changes in retries, caching and other overhead. Across the five pairs, the planner averaged 15.46 seconds, the reviewer 94.97 seconds and the judge 49.85 seconds. The remaining work averaged 6.00 seconds. Request timings include token counting and generation.

## Frame efficiency

Run `python -m injury_analysis frame-benchmark --offline` from the repository root. It scores [saved frame selections](../eval/frame-efficiency.json) from the same capture plans at four review caps. The five completed plays supply 92 distinct views cited by the reviewer or judge for their respective first choices. Richardson stopped before a verdict and appears separately in `--json`.

| Cap per play | Images per pass across five plays | Exact views | Within 100 ms | Estimated total | Savings vs 180 |
|---:|---:|---:|---:|---:|---:|
| 60 | 297 | 17/92 | 61/92 | $4.8242 | 14.14% |
| 90 | 419 | 75/92 | 86/92 | $5.5181 | 1.79% |
| 120 | 438 | 65/92 | 85/92 | $5.6213 | −0.05% |
| 180 | 436 | 92/92 | 92/92 | $5.6187 | 0.00% |

**What survived?** Exact matches require the original source frame, angle, crop and output dimensions. The second count allows up to 100 ms in either direction in the same view, including exact matches. Each selected image can match at most one cited view per count. A nearby frame can miss the instant of contact. Even exact coverage cannot tell us whether the model would reach the same conclusion. At 90 frames, Milton retained just 3 of 17 exact views despite the overall 75 of 92.

**Why can a lower cap cost more?** The [sampler](../src/injury_analysis/models/native_sol.py) allocates up to a quarter of the cap to overview images and adjusts crop sampling rates to fit both the frame cap and a 22,000-patch limit. Changing the cap changes the timestamps and mix of images. Williams used 105 images at 120 and 103 at 180. The estimated difference across the five plays was less than a cent.

**How are costs estimated?** For each play, count 32 × 32 patches, rounding each image dimension up. The [existing estimator](../src/injury_analysis/stages/region_replay.py) uses 1.17 tokens per patch plus 12 per image, rounded up across the pass. Apply the change from 180 to each recorded reviewer and judge call at the repository rate of $10 per million input tokens. Hold planner, text and output costs fixed. These projections reflect historical runs with the judge always enabled. The live defaults remain unchanged.

**How can I verify the frames?** With all six original runs and videos available, add `--runs-dir runs` to replay the saved plans through FFmpeg in temporary directories. This checks the 180 selections against the original manifests and all four caps against the public snapshot. Neither mode calls a model. Add `--json` for per-play and reviewer-only costs, all citations, unique source instants, similar image pairs and extraction times. Similar pairs are adjacent images in the same view whose 32 × 32 grayscale thumbnails differ by at most 3 of 255 intensity levels on average. Times cover sampling, decoding, cropping and writing in one pass. The public snapshot reports archived timings.

## Audit trail

The initial comparison was scored manually. An offline recheck using the [retrospective reference labels](../eval/architecture-c-labels.json) reproduced the side, region and structure comparisons from the local artifacts. Those labels were written after seeing the results. [How to score future cases](scoring.md) explains how to separate labels from model input and handle uninjured controls.

The [public export](../eval/architecture-c.json) includes the source video hashes and recorded token counts. Historical commit IDs are null because the runs preceded Git version capture. A later commit cannot identify the exact uncommitted code that produced them. From the repository root, run the same regression check as CI.

```bash
python -m injury_analysis benchmark --offline
```

It joins both versions to labels by video hash, verifies per-event SHA-256 snapshots of the labels and exported records, checks stage-level token and cost totals, scores each exported first injury and compares outcomes, judge changes, completion, known costs and timing with [expected metrics](../eval/expected_metrics.json). Richardson counts toward attempts and spend in both versions. Its reference lacks a structure, so neither version has a sixth eligible injury match. The previous mean covers all six completions. The paired cost table above uses the same five cases in both versions.

The export has no independent location ranking, evidence table or frame citations. Use [score](scoring.md) with the original run directories to check those. Neither command runs inference.

## What would make this stronger?

The [Evaluation Protocol v3](phase-2-v3.md) freezes the workflow and defines how to score previously unused plays, controls, abstentions and failures. The planned [Held-Out Evaluation](phase-2-v3.md#held-out-evaluation) will report the first attempt on each play separately from repeat agreement.

The public repository includes a [scripted offline demo](../README.md#try-it-offline) and a compact data export. Source broadcasts and generated frames are excluded. The demo exercises the software but cannot reproduce these predictions.
