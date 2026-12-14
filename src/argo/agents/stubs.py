"""Deterministic stand-ins for the real agents.

They let the graph, routing and guards run end to end with no API keys and no
WixQA-RAG checkout. Replace them one by one with real implementations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage

from argo.agents.base import Team
from argo.state import EvaluationState, RunEvaluation

DEFAULT_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"name": "k20-rerank", "retrieval": {"k": 20, "rerank_top": 10}},
    {"name": "passage-prefix", "retrieval": {"k": 10}, "passage_prefix": "title"},
    {"name": "rrf-dense-heavy", "retrieval": {"k": 10, "hybrid": {"rrf_dense_weight": 0.7}}},
)


class StubOptimizer:
    def __init__(self, candidates: Sequence[dict[str, Any]] = DEFAULT_CANDIDATES):
        self.candidates = list(candidates)

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        i = state["iteration_count"]
        candidate = self.candidates[i % len(self.candidates)]
        path = f"evals/configs/exp-{candidate['name']}.json"
        return {
            "candidate": candidate,
            "active_config_path": path,
            "iteration_count": i + 1,
            "last_node": "optimizer",
            "messages": [
                AIMessage(
                    content=f"Hypothesis {i + 1}: try {candidate['name']} "
                    f"on {len(state['failure_sample'])} failing questions.",
                    name="optimizer",
                )
            ],
        }


class StubRunner:
    def __init__(self, cost_per_run: float = 0.20):
        self.cost_per_run = cost_per_run

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        name = (state["candidate"] or {}).get("name", "candidate")
        run_id = f"run-{state['iteration_count']:02d}-{name}"
        return {
            "latest_run_id": run_id,
            "total_cost_spent": state["total_cost_spent"] + self.cost_per_run,
            "last_node": "runner",
            "messages": [AIMessage(content=f"Finished {run_id}.", name="runner")],
        }


class StubJudge:
    """Returns scripted metrics for each run, in order.

    With no script, every run scores exactly the baseline, so nothing is adopted.
    """

    def __init__(
        self,
        scripted_metrics: Sequence[dict[str, float]] = (),
        cost_per_judgement: float = 0.05,
    ):
        self.scripted = list(scripted_metrics)
        self.cost = cost_per_judgement
        self.calls = 0

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        baseline = state["current_baseline"]
        if not state["latest_run_id"]:
            sample = list(baseline.get("failed_question_ids", []))
            return {
                "failure_sample": sample,
                "last_node": "judge",
                "messages": [
                    AIMessage(
                        content=f"Baseline {state['target_metric']}="
                        f"{baseline.get('metrics', {}).get(state['target_metric'])}; "
                        f"{len(sample)} failing questions sampled.",
                        name="judge",
                    )
                ],
            }

        metrics = (
            self.scripted[self.calls]
            if self.calls < len(self.scripted)
            else dict(baseline.get("metrics", {}))
        )
        self.calls += 1
        run = RunEvaluation(
            run_id=state["latest_run_id"],
            config_path=state["active_config_path"],
            metrics=dict(metrics),
            cost_usd=self.cost,
            failed_question_ids=[],
        )
        return {
            "metrics_history": [run],
            "total_cost_spent": state["total_cost_spent"] + self.cost,
            "last_node": "judge",
            "messages": [AIMessage(content=f"Judged {run['run_id']}: {metrics}", name="judge")],
        }


def stub_team(scripted_metrics: Sequence[dict[str, float]] = ()) -> Team:
    return Team(runner=StubRunner(), judge=StubJudge(scripted_metrics), optimizer=StubOptimizer())
