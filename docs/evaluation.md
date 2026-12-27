# Six replays with Architecture C

[Home](../README.md) · [Example report](../examples/sample-report.md) · [Method](architecture.md) · [Limitations](limitations.md)

**Six attempts, five judge verdicts, one incomplete run.** On the five completed comparisons, the updated judge's first choice matched the reported side and structure in five cases. The previous judge and the updated first reviewer each matched three. All five updated verdicts were tentative.

These are selected development examples. Williams and Milton were known misses used to refine the design. The other three completed cases are widely reported plays that a model might recognize. The exercise cannot estimate performance on unfamiliar footage.

## First-ranked explanations

Each player link opens the public reference used for comparison. The table shortens the model wording. The [run data](../eval/architecture-c.json) preserves the first-choice text and stage costs.

| Player | Previous C judge | Updated C reviewer | Updated C judge | Updated cost |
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

Each pair used the same source clips, angles and subject description. The updated runs used the Astra Medium planner, High reviewer and Medium judge with `--adaptive-finder --judge-policy always --max-cost-usd 2`. The earlier runs used the Sol finder. The earlier versions also differed in their prompts across cases. The comparison does not isolate the effect of frame selection or the judge.

Each row represents one selected pair. Images can differ between the earlier and updated runs. A judge sees the same images as its reviewer plus the observation table and limitations. It does not see the reviewer's rankings. Shared inputs can lead both calls to make the same mistake.

| Estimated costs | Previous C | Updated C |
| --- | ---: | ---: |
| Same five completed cases | $4.84 | $5.62 |
| Mean per completed case | $0.97 | $1.12 |

The six updated attempts totaled **$6.51 in known estimated usage**, including $0.89554 for Richardson’s planner and first review. The two rejected judge requests returned no token usage. Totals use unrounded logs and can differ from the sum of displayed rows. These estimates reflect the recorded usage and may differ from provider charges.

## What would make this stronger?

Freeze the workflow, collect new clips before reviewing outcomes, include ordinary plays, and define how to score uncertainty and false alarms in advance. Have independent reviewers label visible mechanisms. Keep injury reports separate from those observations. Publish failures and disagreements alongside successful cases.

The public repository includes a [scripted offline demo](../README.md#try-it-offline) and a compact data export. Source broadcasts and generated frames are excluded. The demo exercises the software but cannot reproduce these predictions.
