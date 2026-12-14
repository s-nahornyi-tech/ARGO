"""Shared LangGraph state for the evaluation and optimization team."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage

NodeName = Literal["runner", "judge", "optimizer", "FINISH"]


class RunEvaluation(TypedDict):
    """One judged run, as produced by the RAG Judge agent."""

    run_id: str
    config_path: str
    metrics: dict[str, float]  # e.g. multi_article_gold_found, latency_p50_s
    cost_usd: float
    failed_question_ids: list[str]  # baseline passed, this run failed


class FailureExplanation(TypedDict):
    """Why one question failed, written by the Judge for the Optimizer."""

    question_id: str
    missed_article_ids: list[str]  # gold articles not retrieved, computed in code
    explanation: str


class ProposalRecord(TypedDict):
    """One proposal of the Optimizer and what became of it."""

    parameter: str  # dotted path in the WixQA-RAG config; "" when unreadable
    value: Any
    status: Literal["accepted", "refused"]
    reason: str  # why it was refused; "" when accepted


class EvaluationState(TypedDict):
    # --- fields from the original design ---
    messages: Annotated[list[BaseMessage], operator.add]
    target_metric: str  # e.g. "multi_article_gold_found"
    current_baseline: dict[str, Any]  # contents of evals/baseline.json
    active_config_path: str  # config under test (evals/configs/...)
    latest_run_id: str  # run id under evals/runs/
    metrics_history: Annotated[list[RunEvaluation], operator.add]
    total_cost_spent: float  # cumulative $ across runs and judge calls
    iteration_count: int  # completed optimize -> run -> judge cycles
    next_node: NodeName  # routing decision written by the supervisor

    # --- additions needed to route and stop cleanly ---
    hypothesis: str  # the developer's goal, in plain language
    candidate: dict[str, Any] | None  # optimizer's proposed config change
    last_node: str  # agent that ran last ("" before the first dispatch)
    failure_sample: list[str]  # question ids the optimizer should study
    best_run: RunEvaluation | None  # best run so far on the target metric
    decision: str  # "adopted" | "rejected" | "" while running
    stop_reason: str  # why the supervisor ended the loop
    failure_explanations: list[FailureExplanation]  # the Judge's, replaced each cycle
    proposals: Annotated[list[ProposalRecord], operator.add]  # every proposal of the session


def initial_state(
    hypothesis: str,
    target_metric: str,
    baseline: dict[str, Any],
    baseline_config_path: str = "evals/configs/baseline.json",
) -> EvaluationState:
    return EvaluationState(
        messages=[HumanMessage(content=hypothesis)],
        target_metric=target_metric,
        current_baseline=baseline,
        active_config_path=baseline_config_path,
        latest_run_id="",
        metrics_history=[],
        total_cost_spent=0.0,
        iteration_count=0,
        next_node="judge",
        hypothesis=hypothesis,
        candidate=None,
        last_node="",
        failure_sample=[],
        best_run=None,
        decision="",
        stop_reason="",
        failure_explanations=[],
        proposals=[],
    )
