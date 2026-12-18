# Architecture A+ replay results · December 17–18, 2026

**One exact match, one miss, and one unscored case.** No saved Architecture A run
used the same clips. The [earlier benchmark](native-benchmark.md) used different
plays, so these results cannot establish whether A+ improves on A.

Each run used Muse Spark 1.3 to prepare two clips, followed by an Astra High
investigator and an independent Astra High judge. The first-ranked hypothesis
must match both the reported side and the specific structure to score a match.
All three first choices had low confidence. The judge left its separate structure
assessment undetermined in every case. Severity was outside the scoring rule.

| Replay | First choice | Visual evidence | Score | Time | Est. USD |
| --- | --- | --- | --- | ---: | ---: |
| Mike Evans | Left Achilles tendon injury | Inconclusive | Match | 261 s | 2.70 |
| Deebo Samuel Sr. | Right shoulder girdle injury | Suggestive | Unscored | 270 s | 2.58 |
| De’Zhaun Stribling | Left knee sprain | Inconclusive | Miss | 243 s | 3.36 |

## Scoring notes

- **Evans** — The first choice matched the [reported left Achilles injury](https://heavy.com/sports/nfl/san-francisco-49ers/49ers-kyle-shanahan-reveals-concerning-new-details-on-mike-evans-injury/). The clips omit the transition from the field to the tunnel.
- **Samuel** — The [team report](https://www.49ers.com/news/brock-purdy-set-to-return-deebo-samuel-sr-out-vs-giants-practice-report-sfvsnyg) and [game coverage](https://www.49erswebzone.com/articles/205616-49ers-seahawks-injury-tracker-updates-matchup/) support the shoulder region and right side. The scoring reference leaves the specific structure open.
- **Stribling** — The ankle appeared only in third place. No candidate named the [reported left deltoid ligament](https://www.nbcsportsbayarea.com/nfl/san-francisco-49ers/dezhaun-stribling-injured-reserve-report/1963648/). The clips omit the first-quarter incident. The cost includes one judge correction.

The three runs cost an estimated **$8.64** including preparation. The
[saved results](a-plus-results.json) include source and report hashes, frame
counts, runtimes and costs. A null `match` means the reference lacks a specific
structure. A null `paired_a` means no matching baseline was available.
