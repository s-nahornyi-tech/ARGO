"""The decision rule. Pure functions, no model, fixed before the runs.

Noise. Two runs of the baseline config with the same contexts got 98 and 89 correct answers:
25 of 200 questions changed their verdict, 22 of them single-article. When a repeat alone moves
D questions, the difference between two runs has a variance of about D, one run has D / 2, and
one run against the mean of two has 1.5 * D / 2.

- All questions: sqrt(1.5 * 25 / 2) = 4.3, so a gain of 8 is 1.8 standard deviations; noise
  alone passes it in about 4% of first runs.
- Single-article questions: sqrt(1.5 * 22 / 2) = 4.1; the allowed drop of 7 is 1.7 of them.

The noise is estimated from one pair of runs, so these shares are estimates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any


@dataclass(frozen=True)
class CorrectRule:
    """Thresholds on counts of correct answers, against the mean of the baseline's runs."""

    baseline_all: tuple[int, ...]
    baseline_single: tuple[int, ...]
    min_gain: int = 8
    max_single_drop: int = 7
    max_latency_s: float = 4.0

    def __post_init__(self) -> None:
        if not self.baseline_all or len(self.baseline_all) != len(self.baseline_single):
            raise ValueError("the rule needs at least one judged run of the baseline config")

    @property
    def needed_all(self) -> int:
        """The fewest correct answers a candidate needs."""
        return math.ceil(fmean(self.baseline_all) + self.min_gain)

    @property
    def needed_single(self) -> int:
        return math.ceil(fmean(self.baseline_single) - self.max_single_drop)

    def assess(self, runs: Sequence[Mapping[str, float]]) -> tuple[bool, list[str]]:
        """Whether the mean of a candidate's runs passes. Returns (passed, reasons it did not).

        Used for the first run alone and again for the first run with its repeat."""
        if not runs:
            return False, ["no judged run"]
        reasons = []
        correct = fmean(r["all_correct"] for r in runs)
        single = fmean(r["single_article_correct"] for r in runs)
        latency = fmean(r["latency_p50_s"] for r in runs)
        if correct < self.needed_all:
            reasons.append(f"{correct:g} correct, {self.needed_all} needed")
        if single < self.needed_single:
            reasons.append(f"{single:g} single-article correct, {self.needed_single} needed")
        if latency > self.max_latency_s:
            reasons.append(f"median latency {latency:.2f}s above {self.max_latency_s:.2f}s")
        return not reasons, reasons

    def as_record(self) -> dict[str, Any]:
        return {
            "baseline_correct": list(self.baseline_all),
            "baseline_single_article_correct": list(self.baseline_single),
            "needed_all": self.needed_all,
            "needed_single_article": self.needed_single,
            "max_latency_s": self.max_latency_s,
        }


# A held-out set is run once per config, so the difference of two single runs has a standard
# deviation of sqrt(25) = 5; a gain of 9 is 1.8 of them.
HELD_OUT_GAIN = 9


def held_out_verdict(baseline_correct: int, winner_correct: int) -> str:
    """The verdict of the one held-out comparison."""
    gain = winner_correct - baseline_correct
    if gain >= HELD_OUT_GAIN:
        return "confirmed"
    if gain > 0:
        return "same direction, not proven"
    return "not confirmed"


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact sign test on the questions whose verdict changed."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)
