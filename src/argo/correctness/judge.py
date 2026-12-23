"""The Judge of a session on correct answers: reads the judging of a run, compares it with the
baseline question by question, and has the wrong answers of the run analysed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from argo import records
from argo.correctness.analysis import ErrorAnalyst
from argo.correctness.judgings import Judging, correct_metrics, read_judging, same_judge
from argo.correctness.rule import sign_test
from argo.records import QuestionSet, RecordsError, RunCheck, RunRecord
from argo.settings import ArgoSettings
from argo.state import EvaluationState, RunEvaluation


class CorrectJudge:
    """``analyst`` None: the runs are scored and no model is called (the random proposer needs
    no causes)."""

    def __init__(
        self,
        root: Path,
        baseline: dict[str, Any],
        settings: ArgoSettings,
        analyst: ErrorAnalyst | None = None,
        check: RunCheck = records.wixqa_run_check,
    ):
        self.root = Path(root)
        self.baseline = baseline  # what ``read_baseline`` returned
        self.settings = settings
        self.analyst = analyst
        self.check = check

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        if not state["latest_run_id"] and not state["metrics_history"]:
            b = self.baseline
            note = f"Baseline {b['run_id']}: {b['correct_runs']} correct in its judged runs."
            if b.get("error_analysis"):
                note += f" Causes of wrong answers: {b['error_analysis']['counts']}."
            return {
                # the judging holds every question's text; it stays out of the state and its trace
                "current_baseline": {k: v for k, v in b.items() if k != "judging"},
                "last_node": "judge",
                "messages": [AIMessage(content=note, name="judge")],
            }
        spent = state["total_cost_spent"]
        try:
            evaluation, cost = self.measure(state["latest_run_id"], spent)
        except RecordsError as error:
            return {
                "stop_reason": str(error),
                "last_node": "judge",
                "messages": [AIMessage(content=f"Cannot judge: {error}.", name="judge")],
            }
        evaluation["cost_usd"] = state["latest_run_cost_usd"]
        m = evaluation["metrics"]
        gained, lost = evaluation["gained_question_ids"], evaluation["failed_question_ids"]
        note = (
            f"Judged {evaluation['run_id']}: {m['all_correct']:g} correct "
            f"({m['single_article_correct']:g} single-article, {m['multi_article_correct']:g} "
            f"multi-article), median latency {m['latency_p50_s']:.2f}s; against "
            f"{self.baseline['run_id']} gained {len(gained)}, lost {len(lost)}, sign test "
            f"p = {sign_test(len(gained), len(lost)):.3f}."
        )
        return {
            "metrics_history": [evaluation],
            "total_cost_spent": spent + cost,
            "last_node": "judge",
            "messages": [AIMessage(content=note, name="judge")],
        }

    def measure(self, run_id: str, spent_usd: float) -> tuple[RunEvaluation, float]:
        """The judged run against the baseline, and what the analysis of its errors cost."""
        run, question_set = records.read_comparable_run(self.root, run_id, self.check)
        judging = read_judging(self.root, run_id)
        reference: Judging = self.baseline["judging"]
        if judging.question_set_fingerprint != question_set.fingerprint:
            raise RecordsError(f"{judging.judging_id} is on another question set than its run")
        if reference.question_set_fingerprint != question_set.fingerprint:
            raise RecordsError(f"{run_id} is not on the baseline's question set")
        if not same_judge(judging, reference):
            raise RecordsError(f"{judging.judging_id} used another judge than the baseline")
        before = {q: v.correct for q, v in reference.verdicts.items()}
        after = {q: v.correct for q, v in judging.verdicts.items()}
        evaluation = RunEvaluation(
            run_id=run_id,
            config_path=run.config_path,
            metrics=records.metrics_of(run.summary) | correct_metrics(judging, question_set),
            cost_usd=0.0,
            failed_question_ids=[q for q in before if before[q] and not after[q]],
            gained_question_ids=[q for q in before if after[q] and not before[q]],
            compared=len(before),
            judging_id=judging.judging_id,
        )
        cost = 0.0
        if self.analyst:
            analysis = self._analyse(run, question_set, judging, spent_usd)
            evaluation["causes"] = analysis["counts"]
            cost = analysis["cost_usd"]
        return evaluation, cost

    def analyse_baseline(self, spent_usd: float) -> dict[str, Any]:
        run, question_set = records.read_comparable_run(
            self.root, self.baseline["run_id"], self.check
        )
        return self._analyse(run, question_set, self.baseline["judging"], spent_usd)

    def _analyse(
        self, run: RunRecord, question_set: QuestionSet, judging: Judging, spent_usd: float
    ) -> dict[str, Any]:
        assert self.analyst is not None
        s = self.settings
        budget = max(0.0, min(s.judge_explain_reserve_usd, s.cost_cap_usd - spent_usd))
        return self.analyst.analyse(run, question_set, judging.verdicts, budget).as_state()


def read_baseline(root: Path, repeats: list[str], check: RunCheck) -> dict[str, Any]:
    """The baseline as the state holds it, with the counts of all judged runs of its config."""
    run, question_set = records.read_comparable_run(root, repeats[0], check)
    judgings = [read_judging(root, r) for r in repeats]
    if not all(same_judge(judgings[0], j) for j in judgings):
        raise RecordsError("the judged runs of the baseline config used different judges")
    counts = [correct_metrics(j, question_set) for j in judgings]
    return {
        "run_id": run.run_id,
        "config_path": run.config_path,
        "metrics": records.metrics_of(run.summary) | counts[0],
        "repeats": repeats,
        "correct_runs": [int(c["all_correct"]) for c in counts],
        "single_correct_runs": [int(c["single_article_correct"]) for c in counts],
        "judging": judgings[0],
    }
