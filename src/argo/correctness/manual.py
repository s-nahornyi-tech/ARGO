"""The hand check of 20 baseline answers: which cases, and how often the judge and the analysis
of errors disagree with the person.

The cases are drawn by a seed, 14 that the judge rejected or that got no answer and 6 that it
accepted, and shuffled, so that the person can judge without knowing the verdict.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

from argo.correctness.judgings import Verdict

WRONG, RIGHT = 14, 6


def sample(verdicts: Mapping[str, Verdict], seed: int) -> list[str]:
    draw = random.Random(seed)
    wrong = draw.sample(sorted(q for q, v in verdicts.items() if not v.correct), WRONG)
    right = draw.sample(sorted(q for q, v in verdicts.items() if v.correct), RIGHT)
    cases = wrong + right
    draw.shuffle(cases)
    return cases


def score(
    person: Mapping[str, str], verdicts: Mapping[str, Verdict], causes: Mapping[str, str | None]
) -> dict[str, Any]:
    """``person`` maps a question to ``correct`` or to one of the four causes.

    The judge is wrong where the person sees another verdict. The analysis is compared only on
    the answers that both call wrong; there it is wrong when it names another cause."""
    judge = [q for q, said in person.items() if (said == "correct") != verdicts[q].correct]
    both_wrong = [q for q, said in person.items() if said != "correct" and not verdicts[q].correct]
    return {
        "cases": len(person),
        "judge_wrong": judge,
        "causes_compared": len(both_wrong),
        "cause_wrong": [q for q in both_wrong if causes.get(q) != person[q]],
    }
