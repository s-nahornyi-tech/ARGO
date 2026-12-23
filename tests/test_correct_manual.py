"""The draw and the score of the hand check."""

from argo.correctness.judgings import Verdict
from argo.correctness.manual import sample, score

VERDICTS = {f"q{i:03d}": Verdict(f"q{i:03d}", i < 90, False, "", "", "") for i in range(200)}


def test_the_draw_is_fixed_by_its_seed_and_mixes_the_verdicts():
    cases = sample(VERDICTS, 7)
    assert cases == sample(VERDICTS, 7)
    assert len(set(cases)) == 20
    assert sum(VERDICTS[q].correct for q in cases) == 6


def test_the_score_counts_the_judge_and_the_causes_apart():
    person = {
        "q000": "correct",
        "q001": "incomplete",  # the judge accepted it
        "q100": "correct",  # the judge rejected it
        "q101": "incomplete",
        "q102": "contradicts_reference",
    }
    causes = {"q100": "incomplete", "q101": "incomplete", "q102": "incomplete"}
    result = score(person, VERDICTS, causes)
    assert result["judge_wrong"] == ["q001", "q100"]
    assert result["causes_compared"] == 2
    assert result["cause_wrong"] == ["q102"]
