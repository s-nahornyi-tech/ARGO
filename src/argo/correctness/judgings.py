"""Reads WixQA-RAG's judgings: the verdict *correct* of one judge on the answers of a run.

A judging lies in ``evals/runs/<run id>/judgings/<judging id>/``: ``judging.json`` (the judge's
config, the calibration set, the spend), ``items.jsonl`` (the calibration items, each named
``<question>/correct/known-good`` or ``known-bad``), ``questions.jsonl`` (one verdict per
question) and ``summary.json`` (``complete``). ARGO only reads them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from argo import records
from argo.records import QuestionSet, RecordsError

JUDGE = "judge-002"


@dataclass(frozen=True)
class Verdict:
    question_id: str
    correct: bool
    no_answer: bool
    question: str
    gold_answer: str
    reason: str  # the judge's reason; "" when there was no answer to judge


@dataclass(frozen=True)
class Judging:
    judging_id: str
    run_id: str
    judge_config: dict[str, Any]
    calibration: dict[str, Any]
    question_set_fingerprint: str
    spent_usd: float
    true_positive_rate: float
    true_negative_rate: float
    verdicts: dict[str, Verdict]


def _lines(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise RecordsError(f"{path} cannot be read: {error}") from None


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RecordsError(f"{path} cannot be read: {error}") from None


def _rate(items: list[dict[str, Any]], kind: str, wanted: str) -> float:
    chosen = [i for i in items if i["item_id"].endswith(f"/correct/{kind}")]
    if not chosen:
        raise RecordsError(f"the judging has no calibration items {kind}")
    return sum(i.get("verdict") == wanted for i in chosen) / len(chosen)


def _verdict(entry: dict[str, Any]) -> Verdict:
    status = entry["status"]
    if status not in ("judged", "not_answered"):
        raise RecordsError(f"{entry['question_id']} ended as {status}, not judged")
    given = entry["verdicts"]["correct"] if status == "judged" else {}
    return Verdict(
        question_id=entry["question_id"],
        correct=given.get("verdict") == "accept",
        no_answer=status == "not_answered",
        question=entry.get("question") or "",
        gold_answer=entry.get("gold_answer") or "",
        reason=given.get("reason") or "",
    )


def read_judging(root: Path, run_id: str, judge: str = JUDGE) -> Judging:
    """The one complete judging of ``run_id`` by ``judge``, once the judge passed its
    calibration at WixQA-RAG's threshold (``evals/calibration/threshold.json``)."""
    base = Path(root) / "evals" / "runs" / run_id / "judgings"
    found = []
    for directory in sorted(base.iterdir()) if base.is_dir() else []:
        document = _json(directory / "judging.json")
        complete = _json(directory / "summary.json").get("complete") is True
        if document["judge_config"]["name"] == judge and complete:
            found.append((directory, document))
    if len(found) != 1:
        raise RecordsError(f"{run_id} has {len(found)} complete judgings by {judge}, not one")
    directory, document = found[0]
    try:
        items = _lines(directory / "items.jsonl")
        verdicts = [_verdict(entry) for entry in _lines(directory / "questions.jsonl")]
        judging = Judging(
            judging_id=document["judging_id"],
            run_id=document["run_id"],
            judge_config=document["judge_config"],
            calibration=document["calibration_set"],
            question_set_fingerprint=document["question_set"]["fingerprint"],
            spent_usd=float(document["spent_usd"]),
            true_positive_rate=_rate(items, "known-good", "accept"),
            true_negative_rate=_rate(items, "known-bad", "reject"),
            verdicts={v.question_id: v for v in verdicts},
        )
    except (KeyError, TypeError) as error:
        raise RecordsError(f"the judging {directory.name} lacks {error}") from None
    if judging.run_id != run_id:
        raise RecordsError(f"the judging {directory.name} is of {judging.run_id}, not {run_id}")
    threshold = _json(Path(root) / "evals" / "calibration" / "threshold.json")
    tpr, tnr = judging.true_positive_rate, judging.true_negative_rate
    if tpr < threshold["tpr"] or tnr < threshold["tnr"]:
        raise RecordsError(
            f"the judging {judging.judging_id} missed its calibration: TPR {tpr:.2f}, TNR {tnr:.2f}"
        )
    return judging


def correct_metrics(judging: Judging, question_set: QuestionSet) -> dict[str, float]:
    """Correct answers for all, single-article and multi-article questions, as counts."""
    ids = [q for q, _ in question_set.questions]
    if set(judging.verdicts) != set(ids):
        raise RecordsError(f"{judging.judging_id} does not hold one verdict per question")
    counts = dict.fromkeys(records.BREAKDOWNS, 0)
    for question, gold in question_set.questions:
        if judging.verdicts[question].correct:
            counts["all"] += 1
            counts["single_article" if len(set(gold)) == 1 else "multi_article"] += 1
    metrics = {f"{kind}_correct": float(n) for kind, n in counts.items()}
    metrics["no_answer"] = float(sum(v.no_answer for v in judging.verdicts.values()))
    return metrics


def same_judge(first: Judging, second: Judging) -> bool:
    """Both judgings used the same judge, rubric and calibration set."""
    return (first.judge_config, first.calibration) == (second.judge_config, second.calibration)


def _config_of(root: Path, name: str) -> dict[str, Any]:
    config = _json(Path(root) / "evals" / "configs" / f"{name}.json")
    return {k: v for k, v in config.items() if k != "name"}


def judged_repeats(root: Path, baseline_run: str, judge: str = JUDGE) -> list[str]:
    """Judged runs with the baseline's config (its name aside) on its question set, the baseline
    run first. Their spread is the noise of a repeat."""
    base = records.read_run(root, baseline_run)
    config = _config_of(root, base.run_document["pipeline_config"])
    runs = []
    for directory in sorted((Path(root) / "evals" / "runs").iterdir()):
        document = directory / "run.json"
        if directory.name == baseline_run or not document.is_file():
            continue
        name = _json(document).get("pipeline_config")
        path = Path(root) / "evals" / "configs" / f"{name}.json"
        if not name or not path.is_file() or _config_of(root, name) != config:
            continue
        summary = _json(directory / "summary.json")
        if summary["question_set"]["fingerprint"] != base.question_set_fingerprint:
            continue
        try:
            read_judging(root, directory.name, judge)
        except RecordsError:
            continue
        runs.append(directory.name)
    return [baseline_run, *runs]
