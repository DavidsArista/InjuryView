# Native video benchmark · December 17, 2026

## Historical reference

These are the four saved High results selected before testing the Muse investigator. They remain
the reference even if later runs change. A match requires the first ranked possibility to name
the same side and anatomical structure as the reported injury. A region alone, a lower-ranked
alternative or an empty ranking earns no match. This metric says nothing about extent of injury.
The separate structure assessment can be undetermined even when the first entry matches.

| Replay and published outcome | Saved first possibility | Confidence | Visual evidence | Time | Est. USD |
| --- | --- | --- | --- | ---: | ---: |
| [Rodgers, left Achilles](https://www.nfl.com/news/jets-qb-aaron-rodgers-suffered-torn-achilles-will-miss-remainder-of-season) | Left Achilles tendon rupture | Moderate | Suggestive | 126.9 s | 2.39734 |
| [Kraft, left MCL](https://www.nfl.com/news/nfl-news-roundup-latest-league-updates-from-monday-dec-14) | Left knee medial collateral ligament sprain | Low | Inconclusive | 132.3 s | 2.38125 |
| [Parsons, left ACL](https://www.latimes.com/sports/story/2025-12-15/micah-parsons-torn-acl-mri-out-for-season) | Left anterior cruciate ligament injury | Low | Suggestive | 171.8 s | 2.46339 |
| [Purdy, right elbow UCL](https://www.nfl.com/news/49ers-qb-brock-purdy-suffered-torn-ucl-in-throwing-elbow-in-loss-to-eagles) | Right elbow ulnar collateral ligament sprain | Low | Inconclusive | 233.4 s | 3.24620 |

**Saved first-ranked matches — 4/4.** The estimates total $10.49, averaging $2.62.
No new baseline calls were made. Only Kraft and Parsons used the standard independent Astra
investigator and judge end to end. Rodgers used the earlier combined context. Purdy's standard
run stopped after validation failures. Its saved result includes the cost and time of a separate
judge recovery with clarified wording. Only the Parsons judge explicitly favored a tissue in
the separate structure field. Kraft and Purdy left it open. Rodgers had no such field.

## Comparison protocol

The reference code was `54949c9` on `codex/astra-native-video`. Each candidate uses
`native-video --muse-investigator --effort high --max-cost-usd 5`. Match source hashes,
angle labels and neutral subject descriptions to the corresponding saved run. Keep each
output directory new. Use the first validated result, count corrections and close-ups in
the estimate, and record any stopped run. Never include the case name, reference output
or target structure in model prompts. Jersey text and recognizable plays can reveal identity.

All four examples have known injuries and were selected before this comparison. Frame
selection, model, instructions and context can all differ. These paired observations cannot
establish general accuracy or isolate the effect of changing the investigator alone.

## Architecture B results

All four live runs used Muse Spark 1.3 for the overview and Astra 6.3 High for the
decision. The input checks confirmed identical video hashes, labels and subject descriptions
for all six source files. No target terms appeared in the saved input prompts. All 128
distinct frame references across the four reports resolved within their respective manifests.

| Case | First possibility | Confidence | Visual evidence | Frames | Extra look | Correction | Time | Est. USD |
| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: |
| Rodgers | Left Achilles tendon rupture | Moderate | Suggestive | 79 | Yes | No | 122.1 s | 0.78346 |
| Kraft | Left ACL injury | Low | Inconclusive | 78 | Yes | No | 125.5 s | 1.02888 |
| Parsons | Left ACL injury | Low | Inconclusive | 79 | Yes | Yes | 131.1 s | 1.41636 |
| Purdy | Right elbow UCL sprain | Low | Inconclusive | 64 | No | Yes | 145.7 s | 0.91795 |

**First-ranked matches — 3/4.** Kraft's MCL appeared second. The separate structure field
named the Achilles in Rodgers and included the UCL in Purdy, both at low confidence.
It was undetermined in Kraft and Parsons. The judge found the evidence inconclusive for
three of the four cases, including both knees.

The four new runs cost an estimated **$4.15 total, $1.04 per run**, including all corrections.
That is 60.5% below the mixed historical reference. Mean elapsed time fell from 166 to
131 seconds. Muse accounted for $0.11 across all four runs and Astra for $4.04. The two
Astra validation corrections accounted for $0.94. These are project estimates, not invoices.

On the two cases with standard A results, A scored 2/2 at $4.84 total and B scored 1/2
at $2.45, a 49.5% cost reduction. Do not infer a population accuracy rate from these results.

### Follow-up

Keep A as the default. Test an earlier or second focus window for ambiguous events on
new clips. For Kraft, Muse centered its 1.7-second window at 3.38 seconds and the judge
requested a close-up from 0.82 to 1.47 seconds. The judge could not reliably separate
the knee alignment explanations. The difference in timing is a hypothesis to test.

The [benchmark record](native-benchmark.json) preserves the identifiers, source and report
checksums, selections and costs independently of local videos. It is evaluation data only.
