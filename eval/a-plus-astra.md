# A+ paired replay comparison · December 18, 2026

The all-Astra rerun cost **$11.18** across three cases, up **29.4%** from
$8.64. It added no first-ranked structure matches. All three new first choices
had low confidence, all three evidence assessments were inconclusive, and the
judge left its separate structure assessment undetermined in every case.

| Replay | Original first choice | New first choice | New score | Original → new estimate | Original → new time |
| --- | --- | --- | --- | ---: | ---: |
| Mike Evans | Left Achilles tendon injury | Left calf–Achilles strain | Partial | $2.70 → $4.14 | 261 → 296 s |
| Deebo Samuel Sr. | Right shoulder girdle injury | Right shoulder girdle impact injury | Region and side matched, structure unscored | $2.58 → $3.07 | 270 → 266 s |
| De’Zhaun Stribling | Left knee sprain | Left Achilles tendon injury | Miss | $3.36 → $3.98 | 243 → 300 s |

Totals use the unrounded project estimates. The [original scoring references](a-plus-results.md)
require the first choice to identify the side and specific structure. I counted Evans
as partial because the new wording includes the Achilles but leaves the calf muscle
in play. Counting any mention of the Achilles as a hit would tie the original result.
Samuel's reference lacks an exact structure. Stribling's fourth choice was a left
ankle sprain and none of the four choices named the deltoid ligament. The supplied
footage omitted the first-quarter incident. Severity was outside the scoring rule.

## What changed

| Stage | Original A+ | Rerun | Original → new estimated cost across three runs |
| --- | --- | --- | ---: |
| Preparation | Muse Spark 1.3, fixed previews | Astra Medium, adaptive reads | $0.10 → $0.86 |
| Investigation | Astra High | Astra High | $5.66 → $6.18 |
| Independent judge | Astra High | Astra Extra High | $2.88 → $4.14 |

The reruns used `native-video --a-plus --preparation-effort medium --effort high --judge-effort xhigh --max-frames 180 --max-cost-usd 5`.
Each used the original clips, angle labels and neutral subject descriptions. Both
methods allowed 40 preparation frames in addition to the investigation's 180.
Medium used four calls per case and flagged five of six clips for obstruction,
including Samuel's landing. Muse flagged none. For Stribling, Medium marked the
later exit through the cart shot at 8.53 s, compared with Muse's 4.72 s.

All six prepared videos matched the originals byte for byte by SHA-256.
The two sets of investigator prompts and judge instructions matched. The
investigator independently sampled different frames on each run. The reruns
shared 55 of 166 distinct frames with the earlier Evans investigation, 101 of
174 for Samuel, and 89 of 168 for Stribling. The judge received each new
investigation's images and findings. Evans and Stribling each needed one
judge correction using the same evidence. The estimates include those calls.

These three pairs cannot isolate the effect of judge effort or establish general
accuracy. A direct judge comparison would reuse the same frames and observations
at both effort levels. Longer recordings would better test the effect of trimming.

The [rerun data](a-plus-astra.json) includes the rankings, costs, model call
counts, prepared clip hashes and report hashes. The [original data](a-plus-results.json)
contains the source hashes and baseline scores. Model call counts exclude the
separate token-count request before each judge attempt.

## Fourth replay · Patrick Mahomes against Jacksonville

**Exact first-ranked match.** The all-Astra run ranked a possible right high ankle
sprain first with moderate confidence. The [reported MRI result](https://abcnews.com/Sports/source-chiefs-qb-patrick-mahomes-high-ankle-sprain/story?id=96596664)
identified a right high ankle sprain. The scoring rule recorded before the run
required the right side and a high ankle or syndesmotic injury. A generic ankle
sprain would receive partial credit. This case has no Muse baseline and is
excluded from the three paired comparisons above.

The [broadcast sequence](https://x.com/ABsneurosurgeon/status/1616919335162765313)
includes multiple views of the same tackle. The judge cited the right cleat on the
turf, a defender's leg crossing the ankle and the shin continuing forward
(21.55–22.45 s on the replay clock). It gave this sequence more weight than
the quarterback holding his knee. The foot becomes obscured and the initial rise
is missing. The [later sideline clip](https://x.com/wcsportsx/status/1616919909744922628)
shows him getting up from the bench and returning toward the field.

The judge called the evidence suggestive. It assigned high confidence to the
location and low confidence to the specific ligaments. The player and outcome
were known during clip selection. The prompts omitted the name and reported
injury, though the broadcast remains recognizable.

The [run record](a-plus-mahomes.json) covers 40 preparation frames, 180 distinct
investigation frames, and 11 model calls plus one token count. All 112 distinct
frame references resolved. The run took 203 seconds and cost an estimated $2.40.

## Fifth replay · Tucker Kraft against Buffalo

**First-ranked miss, correct side and joint.** A+ ranked the [reported left MCL injury](https://www.cbssports.com/fantasy/football/news/packers-tucker-kraft-coach-confirms-mcl-surgery-likely-on-tap/)
second. The [standard A run](native-benchmark.md) ranked it first. Both runs
assigned low confidence to their first choices. Severity was outside the scoring rule.

| Configuration | First choice | MCL rank | Time | Estimated USD |
| --- | --- | ---: | ---: | ---: |
| A · High investigator and High judge | Left MCL sprain | 1 | 132 s | 2.38 |
| A+ · Medium preparation, High investigator and Extra High judge | Left knee hyperextension involving the ACL or posterior capsule | 2 | 302 s | 4.43 |

The A+ judge gave more weight to the apparent straightening of the knee than
to inward movement. The single angle and changing foot position made it difficult
to distinguish the explanations. The judge did not resolve a specific tissue.

The [A+ run record](a-plus-kraft.json) uses the same source hash, label, subject,
investigator prompt and judge instructions as A. Preparation retained all 268
frames with unchanged timestamps. A+ sampled 139 distinct source frames and A
sampled 124, with 97 in common. The different evidence sets prevent attributing
the ranking change to judge effort alone. The cost includes one judge correction
on the same evidence. All 87 distinct frame references resolved. This separate
A versus A+ test is excluded from the three Muse versus Astra comparisons above.

### Kraft · A+ v1 versus v2 on the same evidence

**Both missed the first-ranked target.** The [reported left MCL injury](https://www.sportsradiobuffalo.com/2026/12/14/report-packers-te-tucker-kraft-torn-mcl-out-for-season/)
appeared second in v1. V2 returned two possibilities and never named the MCL.
The benchmark requires the side and specific tissue. Severity is excluded.

| Judge | First possibility | Second | Third | Judge time | Estimated judge cost |
| --- | --- | --- | --- | ---: | ---: |
| v1 | Left knee hyperextension involving ACL or posterior capsule, low confidence | Left MCL sprain | Left knee contusion | 203.7 s | $1.89 |
| v2 | Left knee capsule or ligament sprain, moderate confidence | Left knee contusion | — | 199.2 s | $1.83 |

Both judges favored an extension-related explanation and rated the evidence
suggestive. V1 compared apparent overextension with inward motion. V2 compared
extension with a direct blow and found the angle insufficient to distinguish
individual tissues. Its moderate confidence applies to the broader category.
Both judges assigned low confidence to the structure assessment.

Only v2 ran again. The reconstructed v1 prompt matched its saved log. The two
initial Extra High requests differed only in system instructions, with the same
179 images (139 distinct source frames, 76 crops), 12 findings, limitations,
subject and schema. Each judge used one generation and one validation correction.
Times and costs include both attempts and exclude preparation and investigation.
This single pair cannot establish a general effect. The [comparison record](a-plus-kraft-judge-v2.json)
includes input hashes, rankings, rationales and usage.
