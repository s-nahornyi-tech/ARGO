"""The decision rule, the closed list and the budget of the experiment on correct answers."""

from __future__ import annotations

import pytest

from argo.correctness.catalog import BY_ID, CATALOG, leaked_phrases, refusal
from argo.correctness.experiment import correct_settings, stage_labels
from argo.correctness.proposers import Choice, RandomProposer, choice_refusal
from argo.correctness.rule import CorrectRule, held_out_verdict, sign_test
from argo.correctness.runner import JudgingRequest, PlanApprover
from argo.correctness.simulate import BASELINE
from argo.guards import assess, can_afford_wixqa_run
from argo.state import initial_state

RULE = CorrectRule((89, 98), (78, 88))


def run(correct: float, single: float = 85, latency: float = 2.6) -> dict[str, float]:
    return {
        "all_correct": correct,
        "single_article_correct": single,
        "latency_p50_s": latency,
    }


def test_the_thresholds_come_from_the_mean_of_the_baseline_runs():
    assert (RULE.needed_all, RULE.needed_single) == (102, 76)


@pytest.mark.parametrize(("correct", "passed"), [(101, False), (102, True)])
def test_the_first_run_needs_102(correct, passed):
    assert RULE.assess([run(correct)])[0] is passed


def test_the_repeat_counts_through_the_mean():
    assert RULE.assess([run(108), run(96)])[0]
    passed, reasons = RULE.assess([run(108), run(95)])
    assert not passed
    assert reasons == ["101.5 correct, 102 needed"]


def test_single_article_questions_and_latency_are_guarded():
    assert RULE.assess([run(110, single=76)])[0]
    assert not RULE.assess([run(110, single=75)])[0]
    assert RULE.assess([run(110, latency=4.0)])[0]
    assert not RULE.assess([run(110, latency=4.01)])[0]


def test_no_run_never_passes():
    assert not RULE.assess([])[0]


def test_the_supervisor_uses_the_rule():
    settings = correct_settings(RULE, 6.0)
    evaluation = {"metrics": run(102)}
    assert assess(evaluation, run(89), "all_correct", settings) == (True, [])


@pytest.mark.parametrize(
    ("winner", "verdict"),
    [
        (99, "confirmed"),
        (98, "same direction, not proven"),
        (91, "same direction, not proven"),
        (90, "not confirmed"),
        (80, "not confirmed"),
    ],
)
def test_the_held_out_verdict(winner, verdict):
    assert held_out_verdict(90, winner) == verdict


def test_the_sign_test_of_the_recorded_repeat():
    assert sign_test(8, 17) == pytest.approx(0.108, abs=0.001)
    assert sign_test(0, 0) == 1.0


# --- the closed list ---------------------------------------------------------------------------


def test_the_list_holds_prompts_and_search_parameters():
    parameters = {o.parameter for o in CATALOG}
    assert {"prompts.instructions", "retrieval.top_k"} <= parameters
    assert len(BY_ID) == len(CATALOG)


def test_every_prompt_keeps_the_exact_refusal_sentence():
    for option in CATALOG:
        if option.parameter == "prompts.instructions":
            assert option.value.endswith("nothing else: I don't know.")


def test_an_option_off_the_list_or_tried_before_is_refused():
    assert "not on the closed list" in refusal("top-k-50", [])
    assert "already tried" in refusal("top-k-10", ["top-k-10"])
    assert refusal("top-k-10", ["top-k-15"]) is None


def choice(option_id="top-k-10", causes=("incomplete",)) -> Choice:
    return Choice(option_id=option_id, causes=list(causes), hypothesis="h", expected_effect="e")


def test_a_proposal_must_name_a_cause_that_was_found():
    counts = {"incomplete": 4, "needless_refusal": 0}
    assert choice_refusal(choice(), [], counts) is None
    assert "names no cause" in choice_refusal(choice(causes=()), [], counts)
    assert "needless_refusal" in choice_refusal(choice(causes=["needless_refusal"]), [], counts)
    assert "not on the closed list" in choice_refusal(choice("models.generation"), [], counts)


def test_a_prompt_that_repeats_the_question_set_is_found():
    question = "How do I connect a domain that I bought from another provider to my site?"
    prompt = f"Answer briefly. For example: {question}"
    assert leaked_phrases(prompt, [question])
    assert leaked_phrases("Answer briefly and in order.", [question]) == []
    assert leaked_phrases("Say: change the URL now.", ["Change the URL"])


def test_the_random_draw_is_fixed_by_its_seed_and_does_not_repeat():
    order = RandomProposer(20261223).order
    assert order == RandomProposer(20261223).order
    assert sorted(order) == sorted(BY_ID)


# --- the budget and the owner's yes ------------------------------------------------------------


@pytest.mark.parametrize(("spent", "affordable"), [(4.45, True), (4.46, False), (6.0, False)])
def test_a_run_starts_only_when_its_worst_cost_fits_the_cap(spent, affordable):
    # 1.00 for the run, 0.50 for its judging and 0.05 for the error analysis
    state = initial_state("goal", "all_correct", {})
    state["total_cost_spent"] = spent
    assert can_afford_wixqa_run(state, correct_settings(RULE, 6.0)) is affordable


def test_the_yes_covers_only_the_labels_of_the_stage_once_each():
    approver = PlanApprover(stage_labels(), launches=2)
    ask = lambda label: approver.approve(JudgingRequest(label, "run", 0.5))
    assert not ask("run:argo-something-else")
    assert ask("run:argo-top-k-10")
    assert not ask("run:argo-top-k-10")
    assert ask("run:judge-argo-top-k-10")
    assert not ask("run:argo-top-k-15")  # the third launch


def test_the_simulated_baseline_gives_the_recorded_threshold():
    rule = CorrectRule(tuple(BASELINE["correct_runs"]), tuple(BASELINE["single_correct_runs"]))
    assert rule.needed_all == 102
