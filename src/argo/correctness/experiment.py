"""The experiment: two proposers with the same number of attempts, then the winner's repeat.

1. The wrong answers of the baseline are analysed.
2. The Optimizer's model makes its attempts, then the random draw makes as many, each as a
   session of ARGO's graph. An option both choose is measured once and counts for both.
3. The best first run that passes the rule is run once more. It wins when the mean of its two
   runs passes the same rule. Without a winner nothing else is started, and the held-out set is
   not touched.

All of it shares one cost cap. The record is written after every step, so that a run that was
paid is never lost with the process.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from argo.agents.base import Agent, Team
from argo.correctness.catalog import BY_ID, CATALOG
from argo.correctness.rule import CorrectRule, sign_test
from argo.graph import build_graph
from argo.records import RecordsError
from argo.session import run_session
from argo.settings import ArgoSettings
from argo.state import EvaluationState, RunEvaluation, initial_state

GOAL = (
    "Raise the number of correct answers of WixQA-RAG on golden-001, with the drop on "
    "single-article questions and the median latency within the rule."
)
TARGET = "all_correct"
ATTEMPTS = 3
SEED = 20261223


class Measure(Protocol):
    def __call__(self, run_id: str, spent_usd: float) -> tuple[RunEvaluation, float]: ...


@dataclass
class Parts:
    """What the experiment runs on: the real parts, or the simulated ones of the dry run."""

    baseline: dict[str, Any]
    runner: Agent
    judge_for: Callable[[str], Agent]  # proposer name -> its judge
    proposers: dict[str, Agent]
    measure: Measure  # judges the repeat
    started: list[dict[str, Any]] = field(default_factory=list)
    simulated: bool = False


def correct_settings(
    rule: CorrectRule,
    cost_cap_usd: float,
    attempts: int = ATTEMPTS,
) -> ArgoSettings:
    """The limits of the experiment. The judging's budget of 0.50 and the reserve of 0.05 for an
    error analysis are chosen as starting points, no run."""
    return ArgoSettings(
        cost_cap_usd=cost_cap_usd,
        max_iterations=attempts,
        est_run_cost_usd=0.55,
        judging_budget_usd=0.50,
        judge_explain_reserve_usd=0.05,
        correct_rule=rule,
        run_all_cycles=True,
        max_latency_s=rule.max_latency_s,
    )


def _attempts(final: EvaluationState, rule: CorrectRule) -> list[dict[str, Any]]:
    runs = {run["config_path"]: run for run in final["metrics_history"]}
    attempts = []
    for number, p in enumerate(final["proposals"], start=1):
        option = p.get("option_id", "")
        entry: dict[str, Any] = {
            "attempt": number,
            "option": option,
            "parameter": p["parameter"],
            "causes": p.get("causes", []),
            "hypothesis": p.get("hypothesis", ""),
        }
        run = None
        if p["status"] == "accepted":
            run = runs.get(f"evals/configs/{BY_ID[option].run_name}.json")
        if p["status"] == "refused":
            entry |= {"verdict": "refused", "reasons": [p["reason"]]}
        elif run is None:
            entry |= {"verdict": "not measured", "reasons": [final["stop_reason"]]}
        else:
            passed, reasons = rule.assess([run["metrics"]])
            entry |= {"verdict": "passed" if passed else "rejected", "reasons": reasons}
            entry |= _run_record(run)
        attempts.append(entry)
    return attempts


def _run_record(run: RunEvaluation) -> dict[str, Any]:
    m = run["metrics"]
    gained, lost = run.get("gained_question_ids", []), run["failed_question_ids"]
    return {
        "run_id": run["run_id"],
        "judging_id": run.get("judging_id"),
        "correct": int(m["all_correct"]),
        "single_article_correct": int(m["single_article_correct"]),
        "multi_article_correct": int(m["multi_article_correct"]),
        "no_answer": int(m["no_answer"]),
        "latency_p50_s": m["latency_p50_s"],
        "gold_found": m.get("all_gold_found"),
        "cost_usd": run["cost_usd"],
        "gained": gained,
        "lost": lost,
        "sign_test_p": sign_test(len(gained), len(lost)),
        "causes_of_wrong_answers": run.get("causes"),
        "metrics": m,
    }


def best_passing(record: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The proposer and attempt with the most correct answers among those that passed; the
    cheaper run on a tie, then the earlier one."""
    passed = [
        (name, a)
        for name, arm in record["proposers"].items()
        for a in arm["attempts"]
        if a["verdict"] == "passed"
    ]
    return max(passed, key=lambda x: (x[1]["correct"], -x[1]["cost_usd"]), default=None)


def run_experiment(
    parts: Parts,
    rule: CorrectRule,
    settings: ArgoSettings,
    experiment_id: str,
    out: Path | None = None,
    spent_usd: float = 0.0,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Runs all three steps and returns the record. ``spent_usd`` is what was spent before."""
    analysis = parts.baseline.get("error_analysis") or {}
    spent = spent_usd + analysis.get("cost_usd", 0.0)
    record: dict[str, Any] = {
        "experiment": experiment_id,
        "simulated": parts.simulated,
        "goal": GOAL,
        "rule": rule.as_record(),
        "options": [o.id for o in CATALOG],
        "baseline": {
            "run_id": parts.baseline["run_id"],
            "repeats": parts.baseline.get("repeats"),
            "correct_runs": parts.baseline.get("correct_runs"),
            "error_analysis": analysis,
        },
        "proposers": {},
        "repeat": None,
        "winner": None,
        "cost_cap_usd": settings.cost_cap_usd,
        "spent_before_usd": spent_usd,
        "spent_usd": spent,
        "launches": parts.started,
        "finished": False,
    }

    def save() -> None:
        if out:
            out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    save()
    for name, proposer in parts.proposers.items():
        state = initial_state(GOAL, TARGET, {}, parts.baseline["config_path"])
        state["total_cost_spent"] = spent
        graph = build_graph(Team(parts.runner, parts.judge_for(name), proposer), settings)
        trace: dict[str, Any] = {}
        try:
            final = run_session(graph, state, f"{experiment_id}-{name}", settings, trace_info=trace)
        finally:
            save()  # the launches, when the session ends in an exception
        for message in final["messages"][1:]:
            say(f"[{name}: {getattr(message, 'name', '')}] {message.content}")
        spent = final["total_cost_spent"]
        record["proposers"][name] = {
            "attempts": _attempts(final, rule),
            "stop_reason": final["stop_reason"],
            "trace": trace,
        }
        record["spent_usd"] = spent
        save()

    best = best_passing(record)
    if best is None:
        record["outcome"] = "no candidate passed its first run; no repeat, no held-out run"
    else:
        spent = _repeat(parts, rule, record, best, spent, say)
        record["spent_usd"] = spent
    record["finished"] = True
    save()
    say(f"{record['outcome']}. Spent ${spent:.4f} of ${settings.cost_cap_usd:.2f}.")
    return record


def _repeat(
    parts: Parts,
    rule: CorrectRule,
    record: dict[str, Any],
    best: tuple[str, dict[str, Any]],
    spent: float,
    say: Callable[[str], None],
) -> float:
    proposer, attempt = best
    option = BY_ID[attempt["option"]]
    say(f"Repeat of {option.id} ({attempt['correct']} correct), proposed by {proposer}.")
    state = initial_state(GOAL, TARGET, {})
    state["total_cost_spent"] = spent
    state["candidate"] = {
        "parameter": option.parameter,
        "value": option.value,
        "name": f"{option.run_name}-repeat",
    }
    update = parts.runner(state)
    spent = update["total_cost_spent"]
    record["repeat"] = {"option": option.id, "proposer": proposer}
    failure = update.get("run_failure")
    if failure:
        record["outcome"] = f"{option.id} has no repeat: {failure['reason']}"
        return spent
    try:
        run, cost = parts.measure(update["latest_run_id"], spent)
    except RecordsError as error:
        record["outcome"] = f"the repeat of {option.id} cannot be judged: {error}"
        return spent
    run["cost_usd"] = update["latest_run_cost_usd"]
    passed, reasons = rule.assess([attempt["metrics"], run["metrics"]])
    record["repeat"] |= _run_record(run) | {"passed": passed, "reasons": reasons}
    counts = f"{attempt['correct']} and {int(run['metrics']['all_correct'])} correct"
    if passed:
        record["winner"] = {"option": option.id, "proposer": proposer}
        record["outcome"] = f"{option.id} wins with {counts}"
    else:
        record["outcome"] = f"{option.id} did not hold with {counts}: {'; '.join(reasons)}"
    return spent + cost


def stage_labels() -> frozenset[str]:
    """Every label the experiment may start: the run, its repeat and their judgings."""
    from argo.correctness.runner import judging_name

    labels = set()
    for option in CATALOG:
        for name in (option.run_name, f"{option.run_name}-repeat"):
            labels |= {f"run:{name}", f"run:{judging_name(name)}"}
    return frozenset(labels)
