"""How a failed run reaches the supervisor, the budget guard, and the owner's yes."""

import io

import pytest

from argo.agents import StubJudge, StubOptimizer, Team
from argo.graph import build_graph, recursion_limit
from argo.guards import can_afford_wixqa_run
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.approval import ConsoleApprover, RunRequest

TARGET = "multi_article_gold_found"


class FailingRunner:
    """Ends every cycle with a failure, as the Runner does for a failed or refused run."""

    def __init__(self, ends_session: bool, cost: float = 0.0):
        self.ends_session = ends_session
        self.cost = cost
        self.calls = 0

    def __call__(self, state):
        self.calls += 1
        return {
            "run_failure": {"reason": "run failed: boom", "ends_session": self.ends_session},
            "total_cost_spent": state["total_cost_spent"] + self.cost,
            "last_node": "runner",
        }


def run_graph(runner, baseline, settings):
    team = Team(runner=runner, judge=StubJudge(), optimizer=StubOptimizer())
    return build_graph(team, settings).invoke(
        initial_state("Improve multi-article recall", TARGET, baseline),
        config={"recursion_limit": recursion_limit(settings)},
    )


def test_a_failed_run_ends_its_cycle_and_the_next_cycle_starts(baseline):
    runner = FailingRunner(ends_session=False)
    settings = ArgoSettings(max_iterations=3)
    final = run_graph(runner, baseline, settings)

    assert runner.calls == 3
    assert final["metrics_history"] == []  # never judged, no made-up metrics
    assert final["decision"] == "rejected"
    assert "iteration limit" in final["stop_reason"]


def test_a_failure_that_ends_the_session_stops_the_supervisor_with_its_reason(baseline):
    runner = FailingRunner(ends_session=True)
    final = run_graph(runner, baseline, ArgoSettings(max_iterations=3))

    assert runner.calls == 1
    assert final["decision"] == "rejected"
    assert final["stop_reason"] == "run failed: boom"
    assert final["metrics_history"] == []


def test_the_cost_of_a_failed_run_counts_against_the_cap(baseline):
    runner = FailingRunner(ends_session=False, cost=1.00)
    final = run_graph(runner, baseline, ArgoSettings(max_iterations=3))

    # 1.00 spent leaves room for the estimated cycle (0.30), 2.00 reaches the cap
    assert runner.calls == 2
    assert final["total_cost_spent"] == pytest.approx(2.00)
    assert final["decision"] == "rejected"
    assert "cost cap" in final["stop_reason"]


# The rest of the cap must cover WixQA-RAG's run budget (1.00) and the Judge's explanation
# reserve (0.01), issue #21.
@pytest.mark.parametrize(
    ("spent", "ok"), [(0.0, True), (0.49, True), (0.50, False), (0.51, False), (1.5, False)]
)
def test_can_afford_wixqa_run(spent, ok, baseline):
    state = initial_state("h", TARGET, baseline)
    state["total_cost_spent"] = spent
    assert can_afford_wixqa_run(state, ArgoSettings()) is ok


def test_settings_carry_wixqa_runs_budget():
    assert ArgoSettings().wixqa_run_budget_usd == pytest.approx(1.00)
    assert ArgoSettings().judge_explain_reserve_usd == pytest.approx(0.01)


REQUEST = RunRequest(
    repository="s-nahornyi-tech/WixQA-RAG",
    branch="011-argo-multi-article",
    pull=101,
    head_sha="abc123",
    label="run:argo-retrieval-top-k-20",
    config_path="evals/configs/argo-retrieval-top-k-20.json",
    baseline_config="baseline-002",
    baseline_run="20261203T154719Z-baseline-k10",
    parameter="retrieval.top_k",
    old_value=10,
    new_value=20,
    budget_usd=1.00,
    spent_usd=0.10,
    cap_usd=1.50,
)


@pytest.mark.parametrize(
    ("typed", "ok"),
    [("yes", True), (" yes\n", True), ("y", False), ("YES", True), ("", False), ("no", False)],
)
def test_console_approver_takes_only_yes(typed, ok):
    out = io.StringIO()
    approver = ConsoleApprover(read=lambda _prompt: typed, out=out)
    assert approver.approve(REQUEST) is ok
    shown = out.getvalue()
    assert "run:argo-retrieval-top-k-20" in shown
    assert "#101" in shown and "abc123" in shown
    assert "1.00" in shown and "retrieval.top_k: 10 -> 20" in shown


def test_console_approver_without_a_terminal_says_no():
    def closed(_prompt):
        raise EOFError

    assert ConsoleApprover(read=closed, out=io.StringIO()).approve(REQUEST) is False
