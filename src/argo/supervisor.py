"""Supervisor: routes between agents and decides when to stop.

The routing is deterministic on purpose. The agents can use LLMs, but the
decision to spend more money or stop is plain code that is easy to test.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from argo.guards import assess, budget_exhausted, stop_reason
from argo.settings import ArgoSettings
from argo.state import EvaluationState, RunEvaluation


def _best(history: list[RunEvaluation], target: str) -> RunEvaluation | None:
    scored = [r for r in history if target in r["metrics"]]
    return max(scored, key=lambda r: r["metrics"][target], default=None)


def _finish(state: EvaluationState, decision: str, reason: str) -> dict[str, Any]:
    best = _best(state["metrics_history"], state["target_metric"])
    summary = f"FINISH ({decision}): {reason}."
    if best is not None:
        summary += f" Best run: {best['run_id']} ({best['config_path']})."
    return {
        "next_node": "FINISH",
        "decision": decision,
        "stop_reason": reason,
        "best_run": best,
        "messages": [AIMessage(content=summary, name="supervisor")],
    }


def _route(node: str, note: str) -> dict[str, Any]:
    return {"next_node": node, "messages": [AIMessage(content=note, name="supervisor")]}


def make_supervisor(settings: ArgoSettings):
    def passed(state: EvaluationState) -> list[RunEvaluation]:
        reference = state["current_baseline"].get("metrics", {})
        return [
            run
            for run in state["metrics_history"]
            if assess(run, reference, state["target_metric"], settings)[0]
        ]

    def finish(state: EvaluationState, decision: str, reason: str) -> dict[str, Any]:
        # With run_all_cycles the session goes on after a candidate passed, so the verdict
        # comes from every judged run and not only from the last one.
        if settings.run_all_cycles and (runs := passed(state)):
            reason += "; passed: " + ", ".join(run["run_id"] for run in runs)
            decision = "adopted"
        return _finish(state, decision, reason)

    def supervisor(state: EvaluationState) -> dict[str, Any]:
        last = state["last_node"]

        # Spend is checked before every dispatch, not only between cycles.
        if last and budget_exhausted(state, settings):
            return finish(state, "rejected", stop_reason(state, settings) or "cost cap reached")

        if last == "":
            return _route("judge", "Analyse the baseline and sample failing questions.")

        if last == "optimizer" and state["candidate"] is None:
            # A refused proposal is a failed cycle: nothing is run, the next cycle may start.
            reason = stop_reason(state, settings)
            if reason:
                return finish(state, "rejected", reason)
            return _route("optimizer", "Proposal refused. Propose one allowed, untried change.")

        if last == "optimizer":
            return _route("runner", f"Run candidate {state['active_config_path']}.")

        if last == "runner" and state.get("run_failure"):
            failure = state["run_failure"]
            if failure["ends_session"]:
                return finish(state, "rejected", failure["reason"])
            reason = stop_reason(state, settings)
            if reason:
                return finish(state, "rejected", reason)
            return _route(
                "optimizer", f"Cycle ended without a run: {failure['reason']}. Propose another."
            )

        if last == "runner":
            return _route("judge", f"Judge run {state['latest_run_id']} against the baseline.")

        # The Judge could not judge (an incomplete run, a failed check): end with its reason.
        if last == "judge" and state["stop_reason"]:
            return finish(state, "rejected", state["stop_reason"])

        if last == "judge" and state["latest_run_id"]:
            run = state["metrics_history"][-1]
            reference = state["current_baseline"].get("metrics", {})
            accepted, reasons = assess(run, reference, state["target_metric"], settings)
            if accepted and not settings.run_all_cycles:
                return finish(state, "adopted", f"{run['run_id']} beats the baseline")
            reason = stop_reason(state, settings)
            if reason:
                return finish(state, "rejected", reason)
            if accepted:
                return _route(
                    "optimizer", f"{run['run_id']} passed. Attempts are left: propose another."
                )
            return _route("optimizer", "Rejected: " + "; ".join(reasons) + ". Reflect and retry.")

        if last == "judge":  # baseline analysed, start the first cycle
            reason = stop_reason(state, settings)
            if reason:
                return finish(state, "rejected", reason)
            return _route("optimizer", "Propose a change for the failing questions.")

        raise ValueError(f"supervisor cannot route after unknown node {last!r}")

    return supervisor


def route(state: EvaluationState) -> str:
    """Conditional-edge function: read the supervisor's decision."""
    return state["next_node"]
