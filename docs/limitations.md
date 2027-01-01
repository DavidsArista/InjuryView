# What the video can and cannot tell us

[Home](../README.md) · [Evaluation](evaluation.md) · [Architecture](architecture.md)

## Interpreting a result

- **Visible movement and tissue damage are different questions.** A foot may disappear behind a defender. A player may hold a thigh after sliding. Either observation can fit multiple explanations. The camera can miss the decisive instant entirely.
- **A first choice can be weak.** If there is a plausible location, the Adaptive Video Analysis Pipeline asks for a leading hypothesis even when the alternatives are close. Review the evidence against it. Location percentages are uncalibrated and do not estimate the chance of a tear.
- **A second assessment can repeat the first assessor's errors.** Both use the same images and model family. The judge also receives the observation table. A missing view remains missing.
- **The tool has no examination, imaging or clinical history.** Do not use it for diagnosis, treatment, injury grading or return-to-play decisions.

## What the experiments measure

The [comparison](evaluation.md) describes a small set of public replays used during development. Famous plays may be recognizable. A model could recall an outcome from a jersey, broadcast graphic or familiar play. Repeating a clip after changing the design can also favor known cases.

A stronger evaluation would freeze the code and scoring rule, collect previously unused clips including ordinary plays, and record independent reference labels before reviewing outputs. Report abstentions, technical failures and false alarms alongside matches. Keep all angles and versions of a play in the same evaluation group.

## Footage, privacy and costs

The synthetic demo works offline after installation. It uses scripted replies and cannot demonstrate model quality.

For live adaptive runs, the reader processes video locally and sends selected JPEGs, labels, frame metadata and the subject description to OpenAI. Token counting also transmits request content. Audio and the original video file stay local. Frames can reveal faces, jersey numbers, graphics and other identifying details. Use footage you have permission to share with the provider. Keep sensitive recordings out of public issues and repositories.

Treat the generated run folder as private. It can contain images, prompts, raw responses, local paths and derived health-related hypotheses. The default `runs/` directory is ignored by Git except for a placeholder. A custom output folder may be tracked.

Only use live mode if you intend to spend API credits. Budget checks use estimated rates. For failed requests, missing token counts mean the cost is unknown. Use provider billing to verify charges. Other modes have different data flows and providers, described in the [command reference](cli.md).
