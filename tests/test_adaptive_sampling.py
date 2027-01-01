import json
import random

import pytest
from PIL import Image

from injury_analysis.cli import main
from injury_analysis.models.native_sol import _count
from injury_analysis.video.ffmpeg import run_command
from injury_analysis.video.metadata import ProbedFrame
from injury_analysis.video.native import _sample


def _run(path, out):
    assert main(["native-video", "--adaptive-finder", "--mock", "--video", str(path), "--output", str(out)]) == 0
    return json.loads((out / "previews/decision_manifest.json").read_text())["frames"]


def test_exact_preview_cap_at_fractional_duration(tmp_path):
    clip = tmp_path / "long.mp4"
    run_command(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x120:r=24",
                 "-frames:v", "2142", str(clip)])
    frames = _run(clip, tmp_path / "demo")
    assert len(frames) == 240
    assert frames[-1]["time_s"] == pytest.approx(239 * 89.25 / 240, abs=1/48 + 1e-6)


@pytest.mark.parametrize("second_size", ["320x240", "640x480"])
def test_extractor_uses_probed_track_even_when_another_is_default(tmp_path, second_size):
    clip = tmp_path / "two-tracks.mp4"
    run_command(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=320x240:r=30:d=2",
                 "-f", "lavfi", "-i", f"color=red:s={second_size}:r=30:d=2",
                 "-map", "0:v", "-map", "1:v", "-disposition:v:0", "0", "-disposition:v:1", "default", str(clip)])
    out = tmp_path / "demo"
    _run(clip, out)
    for directory in (out, out / "previews"):
        with Image.open(directory / "frames/f001.jpg") as frame:
            red, _, blue = frame.convert("RGB").getpixel((0, 0))
            assert blue > 240 and red < 10


def test_random_half_open_intervals_respect_budget_and_variable_pts():
    rng = random.Random(113)
    times = [0.0]
    while times[-1] < 120:
        times.append(times[-1] + rng.choice([1/24, 1/30, 1/60]))
    probed = [ProbedFrame(index=i, time_s=t, pts_s=t, width=160, height=120) for i, t in enumerate(times)]
    for _ in range(200):
        start = rng.choice(times[:100])
        end = rng.uniform(start + 0.1, 120)
        cap = rng.randint(1, 240)
        fps = cap / (end - start)
        assert _count(dict(start=start, end=end, fps=fps)) == cap
        selected = _sample(probed, start, end, fps, cap)
        pts = [f.time_s for f in selected]
        assert 1 <= len(pts) <= cap
        assert pts == sorted(set(pts))
        assert start <= pts[0] <= pts[-1] < end
