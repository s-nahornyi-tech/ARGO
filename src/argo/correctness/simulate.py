"""The free check: the whole experiment without a key, a network or a WixQA-RAG checkout.

Every number it prints is drawn from a seed and is not a measurement. The graph, the closed
list, the rule, the cost cap and the record are the real ones.
"""

from __future__ import annotations

import random
from typing import Any

from langchain_core.messages import AIMessage

from argo.correctness.catalog import CATALOG
from argo.correctness.experiment import SEED, Parts
from argo.correctness.proposers import RandomProposer, proposal_update, tried_options
from argo.guards import can_afford_wixqa_run
from argo.settings import ArgoSettings
from argo.state import EvaluationState, RunEvaluation

# The recorded counts of the two baseline runs, the only real numbers here.
BASELINE = {
    "run_id": "20261217T055646Z-baseline-noselect",
    "config_path": "evals/configs/baseline-006.json",
    "repeats": ["20261217T055646Z-baseline-noselect", "20261217T052126Z-exp-noselect-large"],
    "correct_runs": [89, 98],
    "single_correct_runs": [78, 88],
    "metrics": {"all_correct": 89.0, "single_article_correct": 78.0},
}
RUN_COST = 0.48  # one run with its judging, as in the plan


class SimulatedRunner:
    def __init__(self, settings: ArgoSettings):
        self.settings = settings
        self.recorded: dict[str, str] = {}

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        name = state["candidate"]["name"]
        update: dict[str, Any] = {
            "last_node": "runner",
            "run_failure": None,
            "total_cost_spent": state["total_cost_spent"],
            "latest_run_cost_usd": RUN_COST,
            "active_config_path": f"evals/configs/{name}.json",
        }
        if name not in self.recorded:
            if not can_afford_wixqa_run(state, self.settings):
                reason = "the rest of the cost cap does not cover a run and its judging"
                return update | {"run_failure": {"reason": reason, "ends_session": True}}
            self.recorded[name] = f"simulated-{name}"
            update["total_cost_spent"] += RUN_COST
        return update | {
            "latest_run_id": self.recorded[name],
            "messages": [AIMessage(content=f"Simulated {name}.", name="runner")],
        }


class SimulatedJudge:
    def __init__(self, seed: int):
        self.seed = seed

    def measure(self, run_id: str, spent_usd: float) -> tuple[RunEvaluation, float]:
        option = run_id.removeprefix("simulated-").removesuffix("-repeat")
        effect = random.Random(f"{self.seed}-{option}").randint(-6, 16)
        noise = random.Random(f"{self.seed}-{run_id}")
        single = 83 + round(0.8 * effect + noise.gauss(0, 3))
        multi = 11 + round(0.2 * effect + noise.gauss(0, 1))
        metrics = {
            "all_correct": float(single + multi),
            "single_article_correct": float(single),
            "multi_article_correct": float(multi),
            "no_answer": 11.0,
            "latency_p50_s": 2.6,
        }
        return (
            RunEvaluation(
                run_id=run_id,
                config_path=f"evals/configs/{run_id.removeprefix('simulated-')}.json",
                metrics=metrics,
                cost_usd=RUN_COST,
                failed_question_ids=[],
            ),
            0.0,
        )

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        if not state["metrics_history"] and not state["latest_run_id"]:
            return {"current_baseline": dict(BASELINE), "last_node": "judge", "messages": []}
        run, _ = self.measure(state["latest_run_id"], 0.0)
        note = f"Simulated: {run['metrics']['all_correct']:g} correct (not a measurement)."
        return {
            "metrics_history": [run],
            "last_node": "judge",
            "messages": [AIMessage(content=note, name="judge")],
        }


class FirstUntried:
    """Stands in for the Optimizer's model: the first option of the list not tried yet."""

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        tried = tried_options(state)
        option = next(o for o in CATALOG if o.id not in tried)
        return proposal_update(state, option.id, ["incomplete"], "Scripted choice.", None, 0.0)


def simulated_parts(settings: ArgoSettings, seed: int = SEED) -> Parts:
    judge = SimulatedJudge(seed)
    return Parts(
        baseline=dict(BASELINE),
        runner=SimulatedRunner(settings),
        judge_for=lambda _: judge,
        proposers={"model": FirstUntried(), "random": RandomProposer(seed)},
        measure=judge.measure,
        simulated=True,
    )
