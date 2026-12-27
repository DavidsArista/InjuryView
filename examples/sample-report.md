# Sample report · A change of stride before a slide

[Home](../README.md) · [All six cases](../docs/evaluation.md) · [How the judge works](../docs/architecture.md)

**Judge’s first choice — right hamstring muscle strain, tentative.** The judge placed the possible onset before the slide. A cramp remained a close alternative. The video could not establish whether discomfort prompted the runner to go down.

This is an edited summary of the saved Caleb Williams long-clip run. The frame IDs and times are from its manifest. The text describes what the models reported. The original footage and generated frames are omitted.

## What changed the ranking?

The reviewer and judge agreed on the right hip or thigh region. They differed on which phase best explained the later reaction.

| Phase | Selected frame IDs and clip times | Observation | Other explanation |
| --- | --- | --- | --- |
| Lead-up | `f039`–`f043` · 1.07–1.37 s | After a long step the runner shortens his stride and raises his torso. | He could be preparing to slide intentionally. |
| Descent | `f045` · 1.50 s | He goes down on bent knees. The right leg folds underneath him during the slide. | The camera angle leaves the force on the thigh unclear. |
| Reaction | `f088`, `f091`, `f094` · 16.68, 16.90, 17.12 s | He cups the outside and back of the right thigh. | The gesture is delayed and cannot distinguish a strain from a cramp. |

**Reviewer’s reasoning.** The reviewer favored a right quadriceps strain during the slide because the knee bent rapidly as the runner leaned back. It put a hamstring strain second.

**Judge’s reasoning.** The judge gave more weight to the stride change and the later hand position. It saw no unmistakable failure during the run. An earlier thigh problem, a deliberate slide and loading during the slide could all fit parts of the sequence.

## Judge’s ranking

| Rank | Hypothesis | What keeps it uncertain |
| --- | --- | --- |
| 1 | Right hamstring muscle strain | The slide could explain the change in stride. |
| 2 | Right thigh muscle cramp | Movement and hand position alone cannot separate cramp from strain. |
| 3 | Right knee meniscal injury | Knee flexion is visible, but the degree of twisting and compression is unclear. |

The judge assigned 62% of its **location** ranking to the right hip or thigh and left 18% unresolved. Neither figure measures the probability of a hamstring strain.

## Run record

One 18.25-second sideline clip at 60 frames per second. The planner saw 73 previews. The reviewer and judge each saw the same 103 images, including crops. Total elapsed time was 159 seconds.

| Call | Effort | Estimated USD |
| --- | --- | ---: |
| Plan | Medium | 0.24628 |
| Review | High | 0.51302 |
| Judge | Medium | 0.41670 |
| **Total** | | **1.17600** |

## Comparison after the run

The [Chicago Bears reported a right hamstring injury](https://www.chicagobears.com/news/caleb-williams-week-to-week-with-hamstring-injury). This matches the judge's first choice on side and muscle group. The report does not validate the model's proposed timing or establish which frame mattered. This play helped shape the design.

[Read the scoring rules and remaining cases](../docs/evaluation.md)
