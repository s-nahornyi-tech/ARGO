from argo.agents import StubJudge, StubOptimizer, StubRunner, Team, stub_team
from argo.graph import build_graph, recursion_limit
from argo.settings import ArgoSettings
from argo.state import initial_state

TARGET = "multi_article_gold_found"


def run_graph(team, baseline, settings=None):
    settings = settings or ArgoSettings()
    graph = build_graph(team, settings)
    return graph.invoke(
        initial_state("Improve multi-article recall", TARGET, baseline),
        config={"recursion_limit": recursion_limit(settings)},
    )


def worse(baseline):
    return dict(baseline["metrics"])  # no gain


def better(baseline):
    return {**baseline["metrics"], TARGET: 0.47}


def test_adopts_first_winning_run(baseline):
    final = run_graph(stub_team([better(baseline)]), baseline)
    assert final["decision"] == "adopted"
    assert final["iteration_count"] == 1
    assert final["best_run"]["run_id"] == final["latest_run_id"]


def test_rejects_then_adopts_on_second_cycle(baseline):
    final = run_graph(stub_team([worse(baseline), better(baseline)]), baseline)
    assert final["decision"] == "adopted"
    assert final["iteration_count"] == 2
    assert len(final["metrics_history"]) == 2
    assert final["best_run"]["metrics"][TARGET] == 0.47


def test_stops_at_iteration_limit(baseline):
    settings = ArgoSettings(max_iterations=3, cost_cap_usd=10)
    final = run_graph(stub_team(), baseline, settings)
    assert final["decision"] == "rejected"
    assert final["iteration_count"] == 3
    assert "iteration limit" in final["stop_reason"]


def test_stops_on_cost_cap_and_reports_best(baseline):
    # each cycle costs 0.50 run + 0.05 judge; the cap allows two cycles only
    team = Team(
        runner=StubRunner(cost_per_run=0.50),
        judge=StubJudge([{**baseline["metrics"], TARGET: 0.395}, worse(baseline)]),
        optimizer=StubOptimizer(),
    )
    settings = ArgoSettings(cost_cap_usd=1.20, est_run_cost_usd=0.55, max_iterations=10)
    final = run_graph(team, baseline, settings)
    assert final["decision"] == "rejected"
    assert final["iteration_count"] == 2
    assert final["total_cost_spent"] <= settings.cost_cap_usd
    assert "cost cap" in final["stop_reason"]
    assert final["best_run"]["metrics"][TARGET] == 0.395


def test_stops_mid_cycle_if_runner_overspends(baseline):
    team = Team(runner=StubRunner(cost_per_run=5.0), judge=StubJudge(), optimizer=StubOptimizer())
    final = run_graph(team, baseline, ArgoSettings(cost_cap_usd=1.0, est_run_cost_usd=0.1))
    assert final["decision"] == "rejected"
    assert final["metrics_history"] == []  # never paid for judging
    assert "cost cap reached" in final["stop_reason"]
