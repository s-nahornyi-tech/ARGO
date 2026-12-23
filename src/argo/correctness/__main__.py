"""``python -m argo.correctness``: the experiment on correct answers.

    python -m argo.correctness --dry-run
        the free check: no key, no network, simulated numbers
    python -m argo.correctness --live --wixqa-root ../WixQA-RAG --yes-to-stage --out record.json
        the real experiment; spends up to the cap

``--live`` needs OPENAI_API_KEY, ARGO_WIXQA_TOKEN and a clean clone of WixQA-RAG with its
environment installed. ``--yes-to-stage`` states that the owner said yes to the whole stage: up to
seven runs and seven judgings within the cap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from argo import records
from argo.agents.runner import WixQARunner
from argo.correctness.analysis import MAX_OUTPUT_TOKENS as LABEL_TOKENS
from argo.correctness.analysis import ErrorAnalyst
from argo.correctness.catalog import CATALOG, leaked_phrases
from argo.correctness.experiment import (
    ATTEMPTS,
    SEED,
    Parts,
    correct_settings,
    run_experiment,
    stage_labels,
)
from argo.correctness.judge import CorrectJudge, read_baseline
from argo.correctness.judgings import Judging, judged_repeats
from argo.correctness.proposers import MAX_OUTPUT_TOKENS as CHOICE_TOKENS
from argo.correctness.proposers import ModelProposer, RandomProposer
from argo.correctness.rule import CorrectRule
from argo.correctness.runner import JudgedRunner, PlanApprover
from argo.correctness.simulate import BASELINE, simulated_parts
from argo.live import BranchJudge
from argo.records import RecordsError, RunCheck
from argo.session import session_id
from argo.settings import ArgoSettings
from argo.wixqa.checkout import RecordsCheckout
from argo.wixqa.github import GitHubWixQA, WixQARepo

COST_CAP_USD = 6.00


def rule_of(baseline: dict[str, Any]) -> CorrectRule:
    return CorrectRule(tuple(baseline["correct_runs"]), tuple(baseline["single_correct_runs"]))


def check_prompts(judging: Judging) -> None:
    """Refuses the list when a prompt of it repeats a question or a reference answer."""
    texts = [t for v in judging.verdicts.values() for t in (v.question, v.gold_answer)]
    for option in CATALOG:
        if option.parameter == "prompts.instructions":
            phrases = leaked_phrases(option.value, texts)
            if phrases:
                raise RecordsError(f"the prompt {option.id} repeats the question set: {phrases}")


def live_parts(
    root: Path,
    settings: ArgoSettings,
    baseline: dict[str, Any],
    experiment_id: str,
    repo: WixQARepo,
    *,
    analysis_model: Any,
    choice_model: Any,
    seed: int = SEED,
    spent_usd: float = 0.0,
    check: RunCheck = records.wixqa_run_check,
    checkout: Any = None,
) -> Parts:
    """The real parts; the baseline's wrong answers are analysed here, once for the experiment."""
    checkout = checkout or RecordsCheckout(root)
    launches = 2 * (2 * settings.max_iterations + 1)
    runner = JudgedRunner(
        WixQARunner(
            repo, PlanApprover(stage_labels(), launches, sys.stdout), settings, experiment_id
        ),
        settings,
    )
    analyst = ErrorAnalyst(analysis_model, settings.judge_model)
    with_causes = CorrectJudge(root, baseline, settings, analyst, check)
    plain = CorrectJudge(root, baseline, settings, None, check)
    baseline["error_analysis"] = with_causes.analyse_baseline(spent_usd)

    def measure(run_id: str, spent: float):
        assert runner.branch is not None
        checkout.follow(runner.branch)
        return with_causes.measure(run_id, spent)

    return Parts(
        baseline=baseline,
        runner=runner,
        judge_for=lambda name: BranchJudge(
            with_causes if name == "model" else plain, checkout, runner
        ),
        proposers={
            "model": ModelProposer(choice_model, settings.optimizer_model, settings.cost_cap_usd),
            "random": RandomProposer(seed),
        },
        measure=measure,
        started=runner.started,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m argo.correctness",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="simulated numbers, free")
    mode.add_argument("--live", action="store_true", help="real runs, paid")
    p.add_argument("--wixqa-root", type=Path, help="a clean clone of WixQA-RAG")
    p.add_argument("--yes-to-stage", action="store_true", help="the owner's yes, see above")
    p.add_argument("--cost-cap", type=float, default=COST_CAP_USD)
    p.add_argument("--spent", type=float, default=0.0, help="spent on this experiment before")
    p.add_argument("--out", type=Path, help="write the record here, after every step")
    args = p.parse_args(argv)
    if args.cost_cap > COST_CAP_USD:
        p.error(f"the owner's cap is ${COST_CAP_USD:.2f} (PROJECT.md)")
    if args.spent < 0:
        p.error("--spent must not be negative")
    experiment_id = session_id("answer-correctness")

    if args.dry_run:
        rule = rule_of(BASELINE)
        settings = correct_settings(rule, args.cost_cap, ATTEMPTS)
        print("DRY RUN: every count below is simulated, none is a measurement.")
        run_experiment(
            simulated_parts(settings), rule, settings, experiment_id, args.out, args.spent
        )
        return 0

    if not args.yes_to_stage:
        p.error("--live needs the owner's yes to the stage: --yes-to-stage")
    if args.wixqa_root is None or not (args.wixqa_root / ".git").exists():
        p.error("--live needs --wixqa-root, a git clone of WixQA-RAG")
    from langchain_openai import ChatOpenAI

    root = args.wixqa_root
    repeats = judged_repeats(root, records.current_baseline_run(root))
    baseline = read_baseline(root, repeats, records.wixqa_run_check)
    check_prompts(baseline["judging"])
    rule = rule_of(baseline)
    settings = correct_settings(rule, args.cost_cap, ATTEMPTS)
    print(f"experiment {experiment_id}\nrule {rule.as_record()}", flush=True)
    parts = live_parts(
        root,
        settings,
        baseline,
        experiment_id,
        GitHubWixQA(),
        analysis_model=ChatOpenAI(
            model=settings.judge_model,
            max_tokens=LABEL_TOKENS,
            reasoning_effort="none",
            max_retries=6,
        ),
        choice_model=ChatOpenAI(
            model=settings.optimizer_model, max_tokens=CHOICE_TOKENS, max_retries=6
        ),
        spent_usd=args.spent,
    )
    run_experiment(parts, rule, settings, experiment_id, args.out, args.spent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
