"""Exercise the complete frozen v3 schedule with generated clips and scripted answers."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_phase2_v3 import main as check
from injury_analysis import pilot
from injury_analysis.cli import main
from injury_analysis.provenance import file_sha256
from injury_analysis.video.synthetic import write_synthetic_video


def rehearse(work: Path) -> None:
    profile, head = pilot.frozen_profile()
    root = work / "runs"
    cohort, labels = work / "cohort.json", work / "labels.json"
    plays: list[dict] = []
    events: list[dict] = []
    # These references exercise the label format. A synthetic clip has no real outcome.
    groups = {"knee": ("knee", "ACL"), "ankle_or_lower_leg": ("ankle_foot", "Achilles"),
              "muscle": ("hip_thigh", "hamstring"), "upper_body": ("elbow_forearm", "UCL")}
    for group, count in profile["pilot"]["plays"].items():
        for _ in range(count):
            number = len(plays) + 1
            event = f"p{number:02d}"
            clip = work / f"{event}.mp4"
            write_synthetic_video(clip, duration_s=1 + number / 10, fps="30", size="160x120")
            plays.append(dict(event_id=event, group=group, event_date="2026-10-01", subject="Player 7",
                              angles=[dict(angle="sideline", video=clip.name)]))
            ref = (dict(control=True) if group == "uninjured_control"
                   else dict(side="left", region=groups[group][0], structure=groups[group][1]))
            events.append(dict(event_id=event, annotator="scripted", subject="Player 7", reference=ref,
                               angles=[dict(angle="sideline", video_sha256=file_sha256(clip))]))
    cohort.write_text(json.dumps(dict(plays=plays)))
    labels.write_text(json.dumps(dict(events=events)))
    common = ["--root", str(root), "--mock", "--annotations", str(labels)]
    if check([*common, "--prepare", str(cohort)]):
        raise SystemExit("Failed to lock rehearsal.")
    for attempt, play in pilot.schedule(plays, profile).items():
        with contextlib.redirect_stdout(io.StringIO()):
            result = main(["native-video", "--adaptive-finder", "--mock", "--experiment-type", pilot.VERSION,
                           "--effort", "high", "--judge-effort", "medium", "--judge-policy", "always",
                           "--max-cost-usd", "2", "--video", str(work / play["angles"][0]["video"]),
                           "--label", "sideline", "--player-number", "7", "--output", str(root / attempt)])
        if result:
            raise SystemExit(f"Rehearsal failed at {attempt}.")
    with contextlib.redirect_stdout(io.StringIO()) as buffer:
        result = check([*common, "--report"])
    report = json.loads(buffer.getvalue())
    totals = report["all_attempts"]
    if (result or report["primary"]["scheduled"] != 10 or totals["ledger_statuses"] != {"completed": 30}
            or totals["excluded_mocks"] != 30 or totals["runs"] != 0):
        raise SystemExit(f"Rehearsal did not reconcile: {report['errors']}")
    print(f"Frozen v3 at {head[:12]} verified 30/30 scripted attempts, all excluded from performance metrics.")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        rehearse(Path(temp))
