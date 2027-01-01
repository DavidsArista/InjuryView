import pytest

from injury_analysis.cli import build_parser


@pytest.mark.parametrize("command, names", [
    ([], ["Adaptive Video Analysis Pipeline", "Extended Evidence Review"]),
    (["native-video"], [
        "Interactive Video Analysis", "Preprocessed Video Analysis", "Adaptive Video Analysis Pipeline",
        "Adaptive Frame Planner", "Evidence Reviewer", "Conditional Judge", "Timestamped Report",
        "Evaluation Protocol v2", "Evaluation Protocol v3", "Held-Out Evaluation", "--adaptive-finder", "--sol-finder",
    ]),
    (["analyze"], ["Extended Evidence Review", "--pro", "--light"]),
])
def test_help_explains_workflows(command, names, capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args([*command, "--help"])
    assert exit_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for name in names:
        assert name in help_text


def test_workflow_flags_and_defaults_are_compatible():
    parser = build_parser()
    inputs = ["--video", "clip.mp4", "--output", "demo"]
    default = parser.parse_args(["native-video", *inputs])
    assert not any((default.sol_finder, default.a_plus, default.combined, default.muse_investigator))
    current = parser.parse_args(["native-video", *inputs, "--adaptive-finder"])
    legacy = parser.parse_args(["native-video", *inputs, "--sol-finder"])
    assert current.sol_finder and current == legacy
    assert parser.parse_args(["native-video", *inputs, "--a-plus"]).a_plus
    assert parser.parse_args(["analyze", *inputs, "--pro"]).pro
