<a id="score-a-saved-architecture-c-run"></a>

# Score a saved run from the Adaptive Video Analysis Pipeline

[Home](../README.md) · [Development results](evaluation.md) · [Architecture](architecture.md)

The `score` command reads local artifacts only. It does not send labels to a model, extract frames or call a provider. Use separate files for human references and model output. Freeze the rules and labels before inspecting a new prediction.

## Label a play

Get the source hashes with `python -m injury_analysis fingerprint --video data/raw/play.mp4`. Use one entry per angle in the same event. Replace the placeholder hash below. The full set of hashes must match the run. If several players appear, specify the exact neutral subject description used in the run.

```json
{
  "events": [
    {
      "event_id": "play-01",
      "annotator": "reviewer-a",
      "subject": "Player 7 in white",
      "angles": [
        {
          "angle": "sideline",
          "video_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      ],
      "reference": {
        "side": "left",
        "region": "knee",
        "structure": "anterior cruciate ligament",
        "aliases": ["ACL"]
      }
    }
  ]
}
```

Use `center` for `head_neck` or `trunk`. Use `left` or `right` for `shoulder`, `elbow_forearm`, `wrist_hand`, `hip_thigh`, `knee`, `lower_leg` or `ankle_foot`. Omit uncertain labels or set them to null. A documented injury to a region may leave the specific structure unknown. Keep visual observations separate from external injury references.

For an independently verified uninjured control, replace the reference object with `{"control": true}`. A missing injury report alone is insufficient to label a control.

## Run the scorer

Save labels inside your private run area. The output path is optional. Choose an output path separate from the labels and outside all input run directories. The CLI rejects paths that overlap these inputs.

```bash
python -m injury_analysis score --annotations runs/labels.json \
  --runs runs/play-01 --output runs/scores.json
```

Labels always use the original source hashes. For Preprocessed Video Analysis, the scorer maps each prepared angle back to its original through `preparation/plan.json`. New preprocessed runs record the plan digest. Legacy `analyze` runs with a recorded status must have completed successfully, even when older reports remain after a failed resume.

## Read the output

The terminal prints each stage and the JSON `runs` array keeps each event and annotator. Two rankings can legitimately disagree. A reviewer might rank the right knee first by location and still pick a left ankle sprain as the most plausible specific injury. Its top injury must use one of the ranked locations.

- **Side and region** score the first location. **Structure** checks the first injury name. **Injury match** (`first_choice_correct`) requires the first injury’s own side, region and structure to match all three reference labels. The example above can miss both location checks and still match a left ankle reference. The JSON records both pairs and `rankings_disagree`.

- Structure matching normalizes the first injury and reference aliases to a single `structure_id`. For example, “Partial ACL tear”, “ACL (anterior cruciate ligament) tear” and “anterior cruciate ligament sprain” map to `acl`. A trailing body location is accepted for recognized structure and location pairs. “Ulnar collateral ligament sprain of the elbow” and “elbow UCL sprain” both map to `ucl`. Unlisted names require an exact normalized match. Common negations, competing structures and contradictory sides receive no credit. “Sprain or tear” can describe one structure. This conservative text check can miss unfamiliar wording and does not assess severity or mechanism.
- An empty ranking is an abstention. It misses known injury labels. On controls, any ranked location counts as a false alarm. Exclude mock runs from performance estimates.
- A skipped, failed or unavailable judge has no accuracy score. Count it separately when reporting completion. A partial run can still supply a valid reviewer score. A legacy run with only location predictions leaves structure unscored.
- The scorer checks current adaptive reports against the decision manifest, including citations and ranking constraints. It verifies saved hashes where available. Older runs can lack hashes, so these checks cannot prove their original contents.
- Check `provenance` for source hashes, model choices, reported tokens, costs and available Git metadata. Use the totals when multiple annotators score one play.

**Hamstring scoring revision.** The scorer now maps “hamstring musculotendinous strain” and “hamstring muscle–tendon strain” to `hamstring`. A generic “muscle–tendon strain” still lacks a named structure. This change postdates the [original Evaluation Protocol](../eval/phase2.json). Keep rescored results separate from the original scores.

**[Evaluation Protocol v2](../eval/phase2-v2.json)** includes that revision and checks recognized leading and trailing body sites against the same structure vocabulary. “Elbow ACL sprain” and “ACL sprain of the elbow” both miss a knee ACL reference, even if the structured location says knee. Historical reports can still be scored. Save revised scores separately. Repeat agreement now groups runs by recorded runtime settings, experiment type and parent ID as well as the inputs and revision.

For [Evaluation Protocol v3](phase-2-v3.md#reconcile-every-scheduled-attempt), use the scheduled report to include missing attempts and separate pass one from repeats.

## Compare several runs

Pass multiple directories after `--runs`. If a directory is invalid, the command reports the error and exits with status 2. It still prints and saves valid results, with the errors in JSON. The same resolved directory counts once.

The terminal summary and JSON `region_totals` cover the adaptive pipeline. Mocks remain visible in the individual rows and are excluded from totals. Matching annotations count once. Conflicting event IDs or references for a run exclude that run from performance totals and keep its cost. Resolve conflicts before drawing conclusions.

- Each metric gives the count, eligible denominator and rate. A dash or null rate means there were no eligible observations. Judge impact counts corrected, worsened and unchanged **correctness** on paired, fully labelled injury picks. Two different wrong answers count as unchanged.
- Repeat agreement compares every pair of available outputs for the same event, clips, subject, recorded revision and model settings. Both the first location and the injury’s side and region must agree. V3 reports `semantic_repeatability` using structure IDs and approved aliases, and `lexical_repeatability` using normalized wording. The legacy `repeatability` key retains lexical agreement. Two different unrecognized ambiguous names do not agree simply because both lack a structure ID. Two abstentions agree. Missing historical revision fields can hide changes between runs.
- Completion and known spend include matched attempts that stopped at planning or review after recording source hashes, plus partial judge runs. Missing usage stays unknown. The mean per run excludes runs with unknown charges. Stage means include logged stages with known costs, combining retries for that stage in each run. A recorded budget refusal can cost zero. These are estimates.

The [six-case reference file](../eval/architecture-c-labels.json) is retrospective. The public export omits the footage, underlying reviewer artifacts and raw responses.
