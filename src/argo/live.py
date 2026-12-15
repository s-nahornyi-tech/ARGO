"""The real team of a session and the record a session leaves (issue #11).

The team: the Optimizer on ``gpt-6.1-terra``; the Runner, which starts each WixQA-RAG run by its
label after a yes for that run; the Judge, which reads WixQA-RAG's records in a checkout that
follows the session's WixQA-RAG branch and explains failed questions with ``gpt-6-luna``.

``summarize`` turns the final state into the session's output: the verdict, the stop reason,
the best run, the cost, and every hypothesis with the WixQA-RAG run that judged it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from argo import records
from argo.agents.base import Agent, Team
from argo.agents.explain import ExplainingJudge, FailureExplainer, make_judge_model
from argo.agents.judge import RecordsJudge
from argo.agents.optimizer import Optimizer
from argo.agents.runner import WixQARunner
from argo.guards import assess
from argo.records import RecordsError, RunCheck
from argo.settings import ArgoSettings
from argo.state import EvaluationState
from argo.wixqa.approval import Approver
from argo.wixqa.checkout import CheckoutError, RecordsCheckout
from argo.wixqa.config import run_name
from argo.wixqa.failures import RecordsFailureSource
from argo.wixqa.github import WixQARepo


def baseline_config(root: Path) -> dict[str, Any]:
    """The pipeline config of the current baseline run, as WixQA-RAG recorded it."""
    run_id = records.current_baseline_run(root)
    run = records.read_run(root, run_id)
    name = run.run_document.get("pipeline_config")
    if not name:
        raise RecordsError(f"the baseline run {run_id} names no pipeline_config")
    path = root / "evals" / "configs" / f"{name}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RecordsError(f"the baseline config {path} cannot be read: {error}") from None


class BranchJudge:
    """Moves the checkout to the Runner's branch before a candidate run is judged."""

    def __init__(self, judge: Agent, checkout: RecordsCheckout, runner: WixQARunner):
        self.judge = judge
        self.checkout = checkout
        self.runner = runner

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        if state["latest_run_id"] and self.runner.branch:
            try:
                self.checkout.follow(self.runner.branch)
            except CheckoutError as error:
                reason = f"cannot read the records of {self.runner.branch}: {error}"
                return {
                    "stop_reason": reason,
                    "last_node": "judge",
                    "messages": [AIMessage(content=f"Cannot judge: {reason}.", name="judge")],
                }
        return self.judge(state)


@dataclass
class LiveTeam:
    team: Team
    runner: WixQARunner
    checkout: RecordsCheckout


def live_team(
    settings: ArgoSettings,
    session: str,
    root: Path,
    repo: WixQARepo,
    approver: Approver,
    *,
    optimizer_model: Any = None,
    judge_model: Any = None,
    check: RunCheck = records.wixqa_run_check,
    checkout: RecordsCheckout | None = None,
    repository: str = "s-nahornyi-tech/WixQA-RAG",
) -> LiveTeam:
    """The real team. The models default to the real ones (they read ``OPENAI_API_KEY``); tests
    pass scripted stand-ins."""
    root = Path(root)
    config = baseline_config(root)
    if optimizer_model is None:
        from langchain_openai import ChatOpenAI

        optimizer_model = ChatOpenAI(model=settings.optimizer_model)
    if judge_model is None:
        judge_model = make_judge_model(settings)
    runner = WixQARunner(repo, approver, settings, session, repository)
    checkout = checkout or RecordsCheckout(root)
    judge = ExplainingJudge(
        BranchJudge(RecordsJudge(root, check=check), checkout, runner),
        FailureExplainer.from_settings(judge_model, settings),
        RecordsFailureSource(root),
        settings,
    )
    optimizer = Optimizer(optimizer_model, settings.optimizer_model, baseline_config=config)
    return LiveTeam(Team(runner=runner, judge=judge, optimizer=optimizer), runner, checkout)


def summarize(
    final: EvaluationState,
    settings: ArgoSettings,
    session: str,
    runner: WixQARunner | None = None,
) -> dict[str, Any]:
    """The session's output: every hypothesis with its run and verdict, and how it ended."""
    reference = final["current_baseline"].get("metrics", {})
    target = final["target_metric"]
    runs = {Path(r["config_path"]).stem: r for r in final["metrics_history"]}
    hypotheses = []
    for cycle, p in enumerate(final["proposals"], start=1):
        entry: dict[str, Any] = {"cycle": cycle, "parameter": p["parameter"], "value": p["value"]}
        if p["status"] == "refused":
            entry.update(run=None, verdict="refused", reasons=[p["reason"]])
        else:
            run = runs.get(run_name(p["parameter"], p["value"]))
            if run is None:
                entry.update(run=None, verdict="not run", reasons=[])
            else:
                accepted, reasons = assess(run, reference, target, settings)
                entry.update(
                    run=run["run_id"],
                    verdict="adopted" if accepted else "rejected",
                    reasons=reasons,
                    target=run["metrics"].get(target),
                    single_article=run["metrics"].get("single_article_gold_found"),
                    latency_p50_s=run["metrics"].get("latency_p50_s"),
                    cost_usd=run["cost_usd"],
                )
        hypotheses.append(entry)
    best = final.get("best_run")
    return {
        "session": session,
        "target_metric": target,
        "baseline_run": final["current_baseline"].get("run_id"),
        "baseline_target": reference.get(target),
        "decision": final["decision"],
        "stop_reason": final["stop_reason"],
        "best_run": best["run_id"] if best else None,
        "total_cost_usd": round(final["total_cost_spent"], 6),
        "cost_cap_usd": settings.cost_cap_usd,
        "iterations": final["iteration_count"],
        "wixqa_branch": runner.branch if runner else None,
        # every label the Runner added and the run it recorded; judged or not
        "wixqa_runs": list(runner.started) if runner else [],
        "hypotheses": hypotheses,
    }
