"""LangGraph wiring: supervisor hub with three worker spokes."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from argo.agents.base import Team
from argo.settings import ArgoSettings
from argo.state import EvaluationState
from argo.supervisor import make_supervisor, route


def build_graph(team: Team, settings: ArgoSettings | None = None):
    settings = settings or ArgoSettings()
    g = StateGraph(EvaluationState)
    g.add_node("supervisor", make_supervisor(settings))
    g.add_node("runner", team.runner)
    g.add_node("judge", team.judge)
    g.add_node("optimizer", team.optimizer)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        route,
        {"runner": "runner", "judge": "judge", "optimizer": "optimizer", "FINISH": END},
    )
    for worker in ("runner", "judge", "optimizer"):
        g.add_edge(worker, "supervisor")
    return g.compile()


def recursion_limit(settings: ArgoSettings) -> int:
    """Graph-step ceiling as a second line of defence against loops.

    Baseline analysis takes 2 steps, each cycle 6 (3 workers + 3 supervisor
    visits), plus the final supervisor step; add a small margin.
    """
    return 2 + 6 * settings.max_iterations + 1 + 4
