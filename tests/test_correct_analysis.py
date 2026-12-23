"""The analysis of wrong answers when calls fail or the budget ends."""

from __future__ import annotations

from argo.correctness.analysis import ErrorAnalyst, Label
from argo.correctness.judgings import Verdict
from argo.records import QuestionSet, RunRecord

from test_correct_experiment import Structured

IDS = [f"q{i}" for i in range(6)]
SET = QuestionSet("golden-001", "f", tuple((q, ("a",)) for q in IDS))
RUN = RunRecord(
    "run", {}, {}, tuple({"question_id": q, "generation_list": ["a"], "answer": "x"} for q in IDS)
)
VERDICTS = {q: Verdict(q, False, False, "question", "reference", "reason") for q in IDS}


def analyse(fail_on: set[int], budget: float = 1.0):
    calls = iter(range(len(IDS)))

    def reply() -> Label:
        if next(calls) in fail_on:
            raise RuntimeError("no reply")
        return Label(cause="incomplete", note="A step is missing.")

    analyst = ErrorAnalyst(Structured(reply), "gpt-6-luna")
    return analyst.analyse(RUN, SET, VERDICTS, budget)


def test_one_failed_call_leaves_one_answer_without_a_label():
    result = analyse({1})
    assert result.counts()["incomplete"] == 5
    assert result.counts()["unlabelled"] == 1
    assert "RuntimeError" in result.problem


def test_the_analysis_stops_after_three_failed_calls():
    assert analyse({0, 1, 2}).counts()["unlabelled"] == 6


def test_no_call_is_made_past_the_budget():
    result = analyse(set(), budget=0.0)
    assert result.cost_usd == 0
    assert result.counts()["unlabelled"] == 6
    assert "budget" in result.problem
