"""Run-wide limits and acceptance thresholds."""

from __future__ import annotations

from dataclasses import dataclass

from argo.correctness.rule import CorrectRule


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
    optimizer_model: OpenAI model of the Optimizer, which reflects on failures and
        proposes the next change (owner's decision of 2026-12-14).
    judge_model: OpenAI model the Judge uses only to explain why questions failed;
        scoring answers is done by WixQA-RAG's own calibrated judges.
    judge_explain_max_questions: most failed questions the Judge's model explains in one
        judging, so that its cost stays bounded; the rest are listed as skipped. 5 is chosen
        as a starting point, no run.
    judge_explain_max_output_tokens: most tokens the Judge's model may write per explanation,
        so that each call's cost is bounded too. 300 is chosen as a starting point, no run.
    judge_explain_reserve_usd: most one judging may spend on explanations. The Runner starts a
        run only when the rest of the cap covers WixQA-RAG's run budget plus this reserve, and
        the Judge makes no call whose worst cost would cross it (owner's decision of
        2026-12-14, issue #21). 0.01 is chosen as a starting point, no run.
    The Supervisor and the Runner use no model.
    wixqa_run_budget_usd: WixQA-RAG's budget of one run, the most a run can spend (the value of
        its ``run make`` when no budget is given). The Runner starts a run only when the rest of
        the cap covers it. WixQA-RAG's figure, not one of ARGO's limits.
    judging_budget_usd: the most one WixQA-RAG judging may spend, when a session makes judgings
        (experiments/001-answer-correctness.md); reserved together with the run's budget. 0 in a
        session on retrieval metrics.
    correct_rule: the rule on correct answers; when set, it replaces the thresholds above.
    run_all_cycles: go on after a candidate passed, until a limit is reached, so that two
        proposers get the same number of attempts.
    """

    cost_cap_usd: float = 1.50
    max_iterations: int = 3
    est_run_cost_usd: float = 0.30
    max_latency_s: float = 2.5
    min_improvement: float = 0.01
    max_regression: float = 0.01
    guarded_metrics: tuple[str, ...] = ("single_article_gold_found",)
    optimizer_model: str = "gpt-6.1-terra"
    judge_model: str = "gpt-6-luna"
    judge_explain_max_questions: int = 5
    judge_explain_max_output_tokens: int = 300
    judge_explain_reserve_usd: float = 0.01
    wixqa_run_budget_usd: float = 1.00
    judging_budget_usd: float = 0.0
    correct_rule: CorrectRule | None = None
    run_all_cycles: bool = False

    def __post_init__(self) -> None:
        if self.cost_cap_usd <= 0:
            raise ValueError("cost_cap_usd must be positive")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.est_run_cost_usd < 0:
            raise ValueError("est_run_cost_usd must be non-negative")
        if self.judge_explain_max_questions < 0:
            raise ValueError("judge_explain_max_questions must be non-negative")
        if self.judge_explain_max_output_tokens < 1:
            raise ValueError("judge_explain_max_output_tokens must be at least 1")
        if self.judge_explain_reserve_usd < 0:
            raise ValueError("judge_explain_reserve_usd must be non-negative")
        if self.judging_budget_usd < 0:
            raise ValueError("judging_budget_usd must be non-negative")
