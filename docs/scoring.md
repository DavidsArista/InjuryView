# Score a saved Architecture C run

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

Save labels inside your private run area. The output path is optional. Use a fresh file outside the original run directory.

```bash
python -m injury_analysis score --annotations runs/labels.json \
  --runs runs/play-01 --output runs/scores.json
```

## Read the output

Each event and annotator gets a separate row in the JSON `runs` array. The terminal prints a row for each stage. Evaluate each side, region and structure against its own reference. The combined result requires all three labels. Only the first pick counts.

- Structure matching looks for the reference term or an explicit alias as a sequence of whole words, ignoring case and punctuation. This is a text check. Manually audit negation, ambiguous alternatives and uncommon terminology. It does not assess severity or mechanism.
- An empty ranking is an abstention. It misses known injury labels. On controls, any ranked location counts as a false alarm. Exclude mock runs from performance estimates.
- A skipped, failed or unavailable judge has no accuracy score. Count it separately when reporting completion. A partial run can still supply a valid reviewer score. A legacy run with only location predictions leaves structure unscored.
- Check `provenance` for source hashes, model choices, reported tokens, costs and available Git metadata. Each run's cost appears once per matching annotation. Avoid double-counting it when multiple annotators score one play.

The [six-case reference file](../eval/architecture-c-labels.json) is retrospective. The public export omits the footage, underlying reviewer artifacts and raw responses.
