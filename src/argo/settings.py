"""Run-wide limits and acceptance thresholds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArgoSettings:
    """Hard limits for one optimization session.

    cost_cap_usd: total spend allowed across all runs and judge calls.
    max_iterations: maximum optimize -> run -> judge cycles.
    est_run_cost_usd: expected cost of one more cycle; the supervisor will not
        start a cycle that would push spend past the cap.
    max_latency_s: latency ceiling a candidate must respect to be adopted.
    min_improvement: minimum gain on the target metric (absolute, 0..1).
    max_regression: largest allowed drop on any guarded metric (absolute, 0..1).
    guarded_metrics: metrics that must not regress, e.g. single-article recall.
    """

    cost_cap_usd: float = 1.50
    max_iterations: int = 3
    est_run_cost_usd: float = 0.30
    max_latency_s: float = 2.5
    min_improvement: float = 0.01
    max_regression: float = 0.01
    guarded_metrics: tuple[str, ...] = ("single_article_gold_found",)

    def __post_init__(self) -> None:
        if self.cost_cap_usd <= 0:
            raise ValueError("cost_cap_usd must be positive")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.est_run_cost_usd < 0:
            raise ValueError("est_run_cost_usd must be non-negative")
