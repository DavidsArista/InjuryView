# Research history

[Home](../../README.md) · [Current workflow](../architecture.md) · [Latest comparison](../evaluation.md)

How should the system choose which frames deserve a closer look? The names below connect the current documentation to the original experiment logs. Saved identifiers and CLI flags still work.

| Current name | Historical name | Command or record |
| --- | --- | --- |
| [Adaptive Video Analysis Pipeline](../architecture.md) | Architecture C | `native-video --adaptive-finder` · [Six replays](../evaluation.md) |
| [Adaptive Frame Planner](../architecture.md#how-frames-get-selected) | Sol Finder | `--sol-finder` remains an alias for `--adaptive-finder`. Both select the current Astra planner. |
| Interactive Video Analysis | Architecture A | `native-video` · [Four-replay benchmark](../../eval/native-benchmark.md) |
| Preprocessed Video Analysis | Architecture A+ | `native-video --a-plus` · [Initial runs](../../eval/a-plus-results.md) and [follow-up runs](../../eval/a-plus-astra.md) |
| Muse investigation and Astra judgment | Architecture B | `native-video --muse-investigator` · [Four-replay benchmark](../../eval/native-benchmark.md) |
| [Extended Evidence Review](../cli.md#extended-evidence-review) | Pro mode | `analyze --pro` |
| [Evaluation Protocol](../phase-2-v3.md) | Phase 2 | [Frozen v3 settings](../../eval/phase2-v3.json) · [Frozen v2 settings](../../eval/phase2-v2.json) |
| [Held-Out Evaluation](../phase-2-v3.md#held-out-evaluation) | Phase 3 | Planned pilot on previously unused plays |

The [earlier architecture review](OPUS_ARCHITECTURE_REVIEW.md) documents failure cases that motivated the redesign. It refers to local logs and footage excluded from this repository. Historical comparisons used different prompts, models and scoring rules. Read each in its original context.
