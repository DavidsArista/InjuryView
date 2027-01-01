# Evaluation Protocol v3

[Home](../README.md) · [Frozen settings](../eval/phase2-v3.json) · [Offline checker](../eval/check_phase2_v3.py) · [Scoring](scoring.md) · [Archived v2](phase-2.md)

**Question.** On previously unused plays, how often does the judge correct a first choice, and how often does it reverse a correct choice? Report completion, cost, repeat agreement and control false alarms alongside matches. No held-out result has been collected for v3.

V3 uses the first video stream for both probing and extraction and a shared sampling schedule for planning and decoding. It changes how the application handles malformed responses and how it reports agreement between repeated predictions. The exploratory `auto` policy now checks the specific injury and phase evidence. The pilot retains `always` for paired predictions.

## Frozen checkout and free rehearsal

Use a full clone. The first commit adding the v3 profile is the frozen revision. Run from that clean checkout with its own environment. The profile pins source, checkers, the rehearsal, development references and dependency files. Later changes require a new version.

```bash
freeze=$(git log -1 --diff-filter=A --format=%H -- eval/phase2-v3.json)
git worktree add --detach ../InjuryView-phase2-v3 "$freeze"
cd ../InjuryView-phase2-v3
uv sync --locked --extra dev
source .venv/bin/activate
python eval/check_phase2_v3.py
python eval/rehearse_v3.py
```

Use the [quickstart](../README.md#try-it-offline) to install uv and FFmpeg. The checker verifies installed runtime dependencies against the platform-specific entries in `uv.lock`. The rehearsal generates ten synthetic clips, locks a temporary schedule, runs 30 mock attempts, reconciles every slot and excludes every mock from performance metrics. Neither command needs credentials.

Keep [v2](phase-2.md) at its own frozen revision, `b6f3bc7`. Use its original checker and reports. Never pool versions.

## Lock a private cohort

Follow the [eligibility and independent labeling rules](phase-2.md#lock-the-cohort-before-inference). Screen plays after May 18, 2026. Log exclusions, verify permission for processing and use two plays per group. Keep all edits of a play in one group. A reviewer must check event identity, eligibility, control status and reference quality. Hash checks only detect identical video files.

Use a private folder outside Git or under ignored `runs/`. Prepare a `cohort.json` with ten plays in the intended order. Use unique IDs such as `p01`, groups `knee`, `ankle_or_lower_leg`, `muscle`, `upper_body` and `uninjured_control`, and one visible subject per play. The following excerpt shows one entry. Video paths are relative to the cohort file or absolute.

```json
{
  "plays": [
    {
      "event_id": "p01",
      "event_date": "2026-10-01",
      "group": "knee",
      "subject": "Player 7",
      "angles": [{"angle": "sideline", "video": "videos/p01.mp4"}]
    }
  ]
}
```

Keep the [annotations](scoring.md#label-a-play) in a separate `labels.json`. Provide one adjudicated event per ID with matching subject, angle names, order and video hashes. Require side, region and structure for each injury and `"control": true` for each verified control. Agree on aliases before inference. Use `python -m injury_analysis fingerprint --video PATH` to obtain the hashes.

These commands prepare a **mock** cohort. They create a dedicated empty output root and check it offline.

```bash
private=runs/private-v3
root=runs/rehearsal-v3
python eval/check_phase2_v3.py --mock --root "$root" \
  --prepare "$private/cohort.json" --annotations "$private/labels.json"
python eval/check_phase2_v3.py --mock --root "$root" --annotations "$private/labels.json"
```

Archive the printed digest independently. The lock records the cohort and label file hashes, ordered source fingerprints, subjects, environment and scheduled attempts. Each attempt checks the exact Python, package, FFmpeg and ffprobe versions recorded at preparation. Only the offline checker opens reference labels. The run schedule omits outcome labels, group and event date.

## Held-Out Evaluation

Schedule three passes in the locked play order. Output names must match the scheduled IDs, from `p01-r1` through `p10-r3` for sequential IDs. The following example exercises the first mock attempt for the excerpt above.

```bash
python -m injury_analysis native-video --mock --adaptive-finder --experiment-type phase2-v3 \
  --effort high --judge-effort medium --judge-policy always --max-cost-usd 2 \
  --max-duration 120 --max-frames 180 --video "$private/videos/p01.mp4" \
  --label sideline --player-number 7 --output "$root/p01-r1"
```

The runner checks the checkout, runtime, cost cap, ordered source hashes, subject, mode and schedule before creating a provider client. It claims each attempt once, including interrupted attempts. Keep claims and failed outputs. No parent runs, manual resumptions or replacement attempts are eligible. The built-in correction and rate-limit retry allowances stay active.

**Live attempts cost money and require separate authorization.** Use a fresh dedicated root for live preparation and omit `--mock` consistently only for that approved pilot. Never reuse a rehearsal lock. The estimated cap is $2 per attempt, or $60 across 30 attempts. Missing provider usage can leave charges unknown. See [data handling](limitations.md#footage-privacy-and-costs).

## Reconcile every scheduled attempt

```bash
python eval/check_phase2_v3.py --mock --root "$root" --report \
  --annotations "$private/labels.json" > "$private/rehearsal-report.json"
```

Check the exit status and the JSON `errors` list. Missing, duplicate, misplaced or invalid attempts cause a nonzero exit. A valid partial or stopped attempt stays in the ledger. A missing output stays in the scheduled denominator. `scheduled_completion` counts all slots, while `completion` and cost aggregates use verified non-mock records only. Inspect invalid attempts and unknown charges separately before reporting spend.

Use `primary` for first-pass injury matches, availability out of eight, corrections, reversals and unchanged correctness, plus false alarms on the two controls. An abstention misses a known injury. A missing assessment is unavailable. Any ranked location on a control counts as a false alarm. Use `all_attempts` for within-play semantic and lexical repeat agreement with eligible pair counts. Thirty attempts represent ten plays. Keep any subsequent manual analysis separate.
