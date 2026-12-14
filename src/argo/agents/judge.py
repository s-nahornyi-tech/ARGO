"""The RAG Judge on WixQA-RAG's records. No model and no cost.

First call of a session (no ``latest_run_id``): reads the current baseline, its metrics and its
failing questions of the target breakdown. Every later call: reads the candidate run, checks that
it is complete, passed its check and is on the same record of the question set as the baseline,
then records its metrics and the questions the baseline found and the candidate lost. A run that
cannot be compared ends the session: the Judge sets ``stop_reason`` and the supervisor finishes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from argo import records
from argo.records import RecordsError, RunCheck
from argo.state import EvaluationState, RunEvaluation

KINDS = ("single_article", "multi_article")


def _kind_of_target(target_metric: str) -> str | None:
    for kind in KINDS:
        if target_metric == f"{kind}_gold_found":
            return kind
    return None


def _no_check(root: Path, run_id: str) -> str | None:
    return None


def _stop(reason: str) -> dict[str, Any]:
    return {
        "stop_reason": reason,
        "last_node": "judge",
        "messages": [AIMessage(content=f"Cannot judge: {reason}.", name="judge")],
    }


class RecordsJudge:
    """``check`` runs WixQA-RAG's ``run check`` of one run (``records.wixqa_run_check``); pass
    ``None`` to skip it, for a copy of the records that the check cannot read."""

    def __init__(self, root: Path, check: RunCheck | None = records.wixqa_run_check):
        self.root = Path(root)
        self.check = check or _no_check

    def _read(self, run_id: str) -> tuple[records.RunRecord, records.QuestionSet]:
        problem = self.check(self.root, run_id)
        if problem:
            raise RecordsError(f"{run_id} is not compared: {problem}")
        run = records.read_run(self.root, run_id)
        question_set = records.read_question_set(self.root, run.question_set_version)
        if question_set.fingerprint != run.question_set_fingerprint:
            raise RecordsError(
                f"{run_id} is not compared: it was made on another record of the question set "
                f"{question_set.version} ({run.question_set_fingerprint[:12]}, "
                f"not {question_set.fingerprint[:12]})"
            )
        incomplete = records.incomplete_reason(run, question_set)
        if incomplete:
            raise RecordsError(f"{run_id} is not compared: {incomplete}")
        return run, question_set

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        try:
            if not state["latest_run_id"]:
                return self._baseline(state)
            return self._candidate(state)
        except RecordsError as error:
            return _stop(str(error))

    def _baseline(self, state: EvaluationState) -> dict[str, Any]:
        run_id = records.current_baseline_run(self.root)
        run, question_set = self._read(run_id)
        metrics = records.metrics_of(run.summary)
        kind = _kind_of_target(state["target_metric"])
        sample = records.failing_questions(question_set, run, kind)
        baseline = {
            "run_id": run_id,
            "config_path": run.config_path,
            "question_set": question_set.version,
            "question_set_fingerprint": question_set.fingerprint,
            "metrics": metrics,
            "cost_usd": metrics["cost_usd"],
            "failed_question_ids": sample,
        }
        target = metrics.get(state["target_metric"])
        return {
            "current_baseline": baseline,
            "failure_sample": sample,
            "last_node": "judge",
            "messages": [
                AIMessage(
                    content=f"Baseline {run_id} on {question_set.version}: "
                    f"{_breakdowns(metrics)}; {state['target_metric']}={_num(target)}; "
                    f"{len(sample)} failing {kind or 'all'} questions sampled.",
                    name="judge",
                )
            ],
        }

    def _candidate(self, state: EvaluationState) -> dict[str, Any]:
        baseline_id = state["current_baseline"].get("run_id")
        if not baseline_id:
            raise RecordsError("no baseline run was analysed before the candidate")
        baseline, question_set = self._read(baseline_id)
        run, candidate_set = self._read(state["latest_run_id"])
        if (candidate_set.version, candidate_set.fingerprint) != (
            question_set.version,
            question_set.fingerprint,
        ):
            raise RecordsError(
                f"{run.run_id} is not compared: it is on the question set "
                f"{candidate_set.version}, the baseline on {question_set.version}"
            )
        comparison = records.compare(question_set, baseline, run)
        metrics = records.metrics_of(run.summary)
        reference = state["current_baseline"].get("metrics", {})
        evaluation = RunEvaluation(
            run_id=run.run_id,
            config_path=run.config_path or state["active_config_path"],
            metrics=metrics,
            cost_usd=metrics["cost_usd"],
            failed_question_ids=comparison.lost,
            gained_question_ids=comparison.gained,
            compared=comparison.compared,
        )
        deltas = ", ".join(
            f"{kind} {_num(metrics[f'{kind}_gold_found'])} "
            f"({_delta(metrics[f'{kind}_gold_found'], reference.get(f'{kind}_gold_found'))})"
            for kind in records.BREAKDOWNS
        )
        return {
            "metrics_history": [evaluation],
            "last_node": "judge",
            "messages": [
                AIMessage(
                    content=f"Judged {run.run_id} against {baseline_id}: gold found {deltas}; "
                    f"latency p50 {metrics['latency_p50_s']:.3f}s, cost "
                    f"${metrics['cost_usd']:.4f}; compared {comparison.compared}, gained "
                    f"{len(comparison.gained)}, lost {len(comparison.lost)}.",
                    name="judge",
                )
            ],
        }


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _delta(value: float, reference: float | None) -> str:
    return "n/a" if reference is None else f"{value - reference:+.4f}"


def _breakdowns(metrics: dict[str, float]) -> str:
    return "gold found " + ", ".join(
        f"{kind} {metrics[f'{kind}_gold_found']:.4f}" for kind in records.BREAKDOWNS
    )
