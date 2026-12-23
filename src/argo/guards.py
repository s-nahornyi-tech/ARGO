"""Cost cap, loop control and acceptance rules. Pure functions, no I/O."""

from __future__ import annotations

from typing import Any

from argo.settings import ArgoSettings
from argo.state import EvaluationState, RunEvaluation


def budget_exhausted(state: EvaluationState, settings: ArgoSettings) -> bool:
    """True once spend has reached the cap."""
    return state["total_cost_spent"] >= settings.cost_cap_usd


def can_afford_next_cycle(state: EvaluationState, settings: ArgoSettings) -> bool:
    """True if one more estimated cycle stays within the cap."""
    return state["total_cost_spent"] + settings.est_run_cost_usd <= settings.cost_cap_usd


def can_afford_wixqa_run(state: EvaluationState, settings: ArgoSettings) -> bool:
    """True if what is left of the cap covers WixQA-RAG's whole budgets of one run and of its
    judging, and the Judge's explanation reserve that follows them (issue #21)."""
    left = settings.cost_cap_usd - state["total_cost_spent"]
    needed = (
        settings.wixqa_run_budget_usd
        + settings.judging_budget_usd
        + settings.judge_explain_reserve_usd
    )
    return left + 1e-9 >= needed


def iterations_exhausted(state: EvaluationState, settings: ArgoSettings) -> bool:
    return state["iteration_count"] >= settings.max_iterations


def stop_reason(state: EvaluationState, settings: ArgoSettings) -> str | None:
    """Return why a new cycle must not start, or None if it may."""
    if budget_exhausted(state, settings):
        return (
            f"cost cap reached (${state['total_cost_spent']:.2f} of ${settings.cost_cap_usd:.2f})"
        )
    if not can_afford_next_cycle(state, settings):
        return (
            f"next cycle (~${settings.est_run_cost_usd:.2f}) would exceed the cost cap "
            f"(${state['total_cost_spent']:.2f} of ${settings.cost_cap_usd:.2f} spent)"
        )
    if iterations_exhausted(state, settings):
        return f"iteration limit reached ({state['iteration_count']} of {settings.max_iterations})"
    return None


def assess(
    run: RunEvaluation,
    reference: dict[str, Any],
    target_metric: str,
    settings: ArgoSettings,
) -> tuple[bool, list[str]]:
    """Decide whether a run beats the reference. Returns (accepted, reasons)."""
    metrics = run["metrics"]
    reasons: list[str] = []

    if target_metric not in metrics or target_metric not in reference:
        return False, [f"target metric {target_metric!r} missing from run or reference"]

    if settings.correct_rule is not None:
        return settings.correct_rule.assess([metrics])

    gain = metrics[target_metric] - reference[target_metric]
    if gain < settings.min_improvement:
        reasons.append(f"{target_metric} gain {gain:+.3f} below {settings.min_improvement:.3f}")

    for name in settings.guarded_metrics:
        if name in metrics and name in reference:
            drop = reference[name] - metrics[name]
            if drop > settings.max_regression:
                reasons.append(f"{name} regressed by {drop:.3f}")

    latency = metrics.get("latency_p50_s")
    if latency is not None and latency > settings.max_latency_s:
        reasons.append(f"latency {latency:.2f}s above {settings.max_latency_s:.2f}s")

    return not reasons, reasons
