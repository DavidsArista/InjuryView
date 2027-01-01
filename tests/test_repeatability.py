import pytest

from injury_analysis.region_scoring import FirstPick, Reference, RegionScore, assess_first_pick, region_totals


@pytest.mark.parametrize("first,second,aliases,expected", [
    ("ACL tear", "anterior cruciate ligament tear", [], 1),
    ("ACL tear", "PCL tear", [], 0),
    ("ACL tear", "ACL tear", [], 1),
    ("ACL tear", "anterior cruciate sprain", ["anterior cruciate"], 1),
    ("ACL or PCL tear", "ACL or MCL tear", [], 0),
])
def test_semantic_and_lexical_repeat_agreement(first, second, aliases, expected):
    ref = Reference(side="left", region="knee", structure="ACL", aliases=aliases)
    provenance = dict(video_sha256={"front": "a" * 64}, subjects=["Player 7"], architecture="adaptive_finder",
                      model="test", finder_model="test", finder_effort="medium", effort="high",
                      judge_effort="medium", judge_policy="always", max_frames=180, full_size_crops=False,
                      git_commit="a" * 40, unknown_usage=False, known_estimated_cost_usd=1, stage_costs_usd={})
    rows = []
    for i, name in enumerate((first, second)):
        pick = FirstPick(side="left", region="knee", injury_type=name)
        answer = assess_first_pick(pick, ref)
        rows.append(RegionScore(str(i), "p01", "A", "completed", False, ref.model_dump(),
                                answer, answer, "completed", "judge", provenance.copy()))
    for stage in ("reviewer", "judge"):
        result = region_totals(rows)[stage]
        assert result["semantic_repeatability"]["rate"] == expected
        assert result["lexical_repeatability"]["rate"] == int(first == second)
        assert result["repeatability"] == result["lexical_repeatability"]
    rows[1].provenance["experiment_type"] = "exploratory"
    assert region_totals(rows)["judge"]["semantic_repeatability"]["denominator"] == 0
