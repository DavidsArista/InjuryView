# Research history

[Home](../../README.md) · [Current workflow](../architecture.md) · [Latest comparison](../evaluation.md)

The question behind these experiments is how to choose which frames deserve a closer look.

| Experiment | Design question | Record |
| --- | --- | --- |
| Original pipeline and Pro | What changes when observers review a play separately? | [Command reference](../cli.md) |
| A and B | How does an investigator that can request frames compare with a staged review across models? | [Four-replay benchmark](../../eval/native-benchmark.md) |
| A+ | Does preparing clips before investigation help? | [Initial runs](../../eval/a-plus-results.md) and [follow-up runs](../../eval/a-plus-astra.md) |
| Region table | Can a mandatory body-region check recover a missed observation? | [Design log](../../ARCHITECTURE_DECISIONS.md) |
| C | What if several competing explanations guide close-ups? | [Current architecture](../architecture.md) and [results](../evaluation.md) |

The [earlier architecture review](OPUS_ARCHITECTURE_REVIEW.md) documents failure cases that motivated the redesign. It refers to local logs and footage excluded from this repository. Historical comparisons used different prompts, models and scoring rules. Read each in its original context.
