import pytest

from argo.guards import assess, budget_exhausted, can_afford_next_cycle, stop_reason
from argo.settings import ArgoSettings
from argo.state import RunEvaluation, initial_state

S = ArgoSettings(cost_cap_usd=1.50, max_iterations=3, est_run_cost_usd=0.30)


def state(spent=0.0, iterations=0):
    s = initial_state("goal", "multi_article_gold_found", {"metrics": {}})
    s["total_cost_spent"] = spent
    s["iteration_count"] = iterations
    return s


def run(**metrics) -> RunEvaluation:
    return RunEvaluation(
        run_id="r", config_path="c", metrics=metrics, cost_usd=0, failed_question_ids=[]
    )


REF = {"multi_article_gold_found": 0.39, "single_article_gold_found": 0.82}


def test_budget_exhausted_at_cap():
    assert not budget_exhausted(state(1.49), S)
    assert budget_exhausted(state(1.50), S)
    assert budget_exhausted(state(2.00), S)


def test_next_cycle_must_fit_under_cap():
    assert can_afford_next_cycle(state(1.20), S)
    assert not can_afford_next_cycle(state(1.21), S)


def test_stop_reason_none_when_within_limits():
    assert stop_reason(state(0.5, 2), S) is None


@pytest.mark.parametrize(
    "spent, iterations, fragment",
    [(1.5, 0, "cost cap reached"), (1.3, 0, "would exceed"), (0.0, 3, "iteration limit")],
)
def test_stop_reason(spent, iterations, fragment):
    assert fragment in stop_reason(state(spent, iterations), S)


def test_settings_validation():
    with pytest.raises(ValueError):
        ArgoSettings(cost_cap_usd=0)
    with pytest.raises(ValueError):
        ArgoSettings(max_iterations=0)


def test_assess_accepts_clear_win():
    ok, reasons = assess(
        run(multi_article_gold_found=0.45, single_article_gold_found=0.82, latency_p50_s=2.1),
        REF,
        "multi_article_gold_found",
        S,
    )
    assert ok and reasons == []


def test_assess_rejects_small_gain():
    ok, reasons = assess(
        run(multi_article_gold_found=0.395, single_article_gold_found=0.82),
        REF,
        "multi_article_gold_found",
        S,
    )
    assert not ok and "below" in reasons[0]


def test_assess_rejects_guarded_regression():
    ok, reasons = assess(
        run(multi_article_gold_found=0.50, single_article_gold_found=0.78),
        REF,
        "multi_article_gold_found",
        S,
    )
    assert not ok and "single_article_gold_found regressed" in reasons[0]


def test_assess_rejects_slow_run():
    ok, reasons = assess(
        run(multi_article_gold_found=0.50, single_article_gold_found=0.82, latency_p50_s=3.0),
        REF,
        "multi_article_gold_found",
        S,
    )
    assert not ok and "latency" in reasons[0]


def test_assess_missing_target_metric():
    ok, reasons = assess(run(other=1.0), REF, "multi_article_gold_found", S)
    assert not ok and "missing" in reasons[0]


def test_default_models_are_the_owners_choice():
    settings = ArgoSettings()
    assert settings.optimizer_model == "gpt-6.1-terra"
    assert settings.judge_model == "gpt-6-luna"
