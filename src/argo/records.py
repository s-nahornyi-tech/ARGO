"""Read WixQA-RAG's records: the baseline, the question set and the recorded runs.

ARGO only reads them (PROJECT.md, "Context"). The layout and keys are WixQA-RAG's:

- ``evals/baseline.json``: ``{"baselines": [{"run", "accepted", "replaced"}, ...]}``; the
  current baseline is the one entry whose ``replaced`` is null.
- ``evals/golden/<version>.json``: the question set, ``questions`` as ``{"id", "article_ids"}``;
  its fingerprint is the SHA-256 of the file's bytes.
- ``evals/runs/<run id>/summary.json``: the numbers of a run, under ``breakdowns.all``,
  ``breakdowns.single_article`` and ``breakdowns.multi_article``.
- ``evals/runs/<run id>/results.jsonl``: one entry per question, with ``question_id``,
  ``status`` and ``generation_list``.

The pairwise comparison follows WixQA-RAG's ``run compare``: ``all_found`` on the generation
list, question by question.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BREAKDOWNS = ("all", "single_article", "multi_article")
NOT_ASKED = "not_asked"

# A check of one run: None when the run passed it, otherwise the reason it did not.
RunCheck = Callable[[Path, str], "str | None"]

# Keys a session holds that WixQA-RAG's check does not need; they never reach its process.
SECRET_VARS = ("OPENAI_API_KEY", "LANGSMITH_API_KEY", "ARGO_WIXQA_TOKEN")


class RecordsError(Exception):
    """A record is missing or cannot be read; the message is the reason."""


@dataclass(frozen=True)
class QuestionSet:
    version: str
    fingerprint: str
    # Pairs of a question id and its gold article ids, in the order of the set.
    questions: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    summary: dict[str, Any]
    run_document: dict[str, Any]
    entries: tuple[dict[str, Any], ...]

    @property
    def question_set_version(self) -> str:
        return self.summary["question_set"]["version"]

    @property
    def question_set_fingerprint(self) -> str:
        return self.summary["question_set"]["fingerprint"]

    @property
    def config_path(self) -> str:
        name = self.run_document.get("pipeline_config")
        return f"evals/configs/{name}.json" if name else ""


@dataclass(frozen=True)
class Comparison:
    compared: int
    left_out: list[str]
    gained: list[str]
    lost: list[str]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise RecordsError(f"{path} does not exist") from None
    except (OSError, json.JSONDecodeError) as error:
        raise RecordsError(f"{path} cannot be read: {error}") from None


def current_baseline_run(root: Path) -> str:
    """The run id of the one entry of ``evals/baseline.json`` whose ``replaced`` is null."""
    path = root / "evals" / "baseline.json"
    document = _read_json(path)
    entries = document.get("baselines") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        raise RecordsError(f"{path} has no list 'baselines'")
    current = [e["run"] for e in entries if isinstance(e, dict) and e.get("replaced") is None]
    if not current:
        raise RecordsError(f"{path} names no current baseline")
    if len(current) > 1:
        raise RecordsError(f"{path} names {len(current)} current baselines: {', '.join(current)}")
    return current[0]


def read_question_set(root: Path, version: str) -> QuestionSet:
    path = root / "evals" / "golden" / f"{version}.json"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise RecordsError(f"{path} does not exist") from None
    try:
        document = json.loads(data)
        questions = tuple(
            (item["id"], tuple(item["article_ids"])) for item in document["questions"]
        )
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise RecordsError(f"{path} cannot be read: {error}") from None
    return QuestionSet(version, hashlib.sha256(data).hexdigest(), questions)


def read_run(root: Path, run_id: str) -> RunRecord:
    directory = root / "evals" / "runs" / run_id
    if not directory.is_dir():
        raise RecordsError(f"the run {run_id} is not recorded under {directory.parent}")
    summary = _read_json(directory / "summary.json")
    run_document = _read_json(directory / "run.json")
    entries = []
    results = directory / "results.jsonl"
    try:
        for number, line in enumerate(results.read_text().splitlines(), start=1):
            if line.strip():
                entry = json.loads(line)
                if not isinstance(entry, dict) or not isinstance(entry.get("question_id"), str):
                    raise RecordsError(f"{results} line {number} is not an entry of a question")
                entries.append(entry)
    except FileNotFoundError:
        raise RecordsError(f"{results} does not exist") from None
    except json.JSONDecodeError as error:
        raise RecordsError(f"{results} line {number} cannot be read: {error}") from None
    if not isinstance(summary, dict) or not isinstance(summary.get("breakdowns"), dict):
        raise RecordsError(f"{directory / 'summary.json'} has no 'breakdowns'")
    return RunRecord(run_id, summary, run_document, tuple(entries))


def metrics_of(summary: dict[str, Any]) -> dict[str, float]:
    """The metrics ARGO decides on, for all, single-article and multi-article questions.

    ``<breakdown>_gold_found`` is ``generation_list.share_all_found``, ``<breakdown>_latency_p50_s``
    is ``latency_seconds.median`` and ``<breakdown>_cost_usd`` is ``cost_usd.total``. Latency and
    cost of all questions are also ``latency_p50_s`` and ``cost_usd``, the names the guards read.
    """
    metrics: dict[str, float] = {}
    for kind in BREAKDOWNS:
        try:
            breakdown = summary["breakdowns"][kind]
            metrics[f"{kind}_gold_found"] = float(breakdown["generation_list"]["share_all_found"])
            metrics[f"{kind}_latency_p50_s"] = float(breakdown["latency_seconds"]["median"])
            metrics[f"{kind}_cost_usd"] = float(breakdown["cost_usd"]["total"])
        except (KeyError, TypeError) as error:
            raise RecordsError(f"summary.json lacks {error} in breakdowns.{kind}") from None
    metrics["latency_p50_s"] = metrics["all_latency_p50_s"]
    metrics["cost_usd"] = metrics["all_cost_usd"]
    return metrics


def _by_question(run: RunRecord) -> dict[str, dict[str, Any]]:
    return {entry["question_id"]: entry for entry in run.entries}


def _all_found(gold: tuple[str, ...], items: list[str] | None) -> int | None:
    wanted = set(gold)
    if not wanted or items is None:
        return None
    return 1 if wanted <= set(items) else 0


def _kind(gold: tuple[str, ...]) -> str | None:
    distinct = len(set(gold))
    if distinct == 0:
        return None
    return "single_article" if distinct == 1 else "multi_article"


def incomplete_reason(run: RunRecord, question_set: QuestionSet) -> str | None:
    """Why a run cannot be compared as complete, or None: every question of the set has exactly
    one entry and was asked."""
    counts: dict[str, int] = {}
    for entry in run.entries:
        counts[entry.get("question_id")] = counts.get(entry.get("question_id"), 0) + 1
    ids = [question for question, _ in question_set.questions]
    doubled = [q for q, n in counts.items() if n > 1]
    unknown = [q for q in counts if q not in set(ids)]
    if doubled or unknown:
        return (
            f"the entries are not one per question ({len(doubled)} doubled, "
            f"{len(unknown)} not of {question_set.version})"
        )
    entries = _by_question(run)
    asked = sum(1 for q in ids if q in entries and entries[q].get("status") != NOT_ASKED)
    if asked < len(ids):
        return f"an incomplete run: {asked} of {len(ids)} questions asked"
    return None


def compare(question_set: QuestionSet, first: RunRecord, second: RunRecord) -> Comparison:
    """``run compare`` of WixQA-RAG: ``all_found`` on the generation list, question by question,
    in the order of the set. A question without a gold article or a generation list in either run
    is left out."""
    before, after = _by_question(first), _by_question(second)
    compared = 0
    left_out: list[str] = []
    gained: list[str] = []
    lost: list[str] = []
    for question, gold in question_set.questions:
        outcomes = (
            _all_found(gold, before.get(question, {}).get("generation_list")),
            _all_found(gold, after.get(question, {}).get("generation_list")),
        )
        if None in outcomes:
            left_out.append(question)
            continue
        compared += 1
        if outcomes == (0, 1):
            gained.append(question)
        elif outcomes == (1, 0):
            lost.append(question)
    return Comparison(compared, left_out, gained, lost)


def failing_questions(question_set: QuestionSet, run: RunRecord, kind: str | None) -> list[str]:
    """The questions whose gold articles are not all in the generation list, in the order of the
    set; only those of one breakdown when ``kind`` is ``single_article`` or ``multi_article``."""
    entries = _by_question(run)
    return [
        question
        for question, gold in question_set.questions
        if (kind is None or _kind(gold) == kind)
        and _all_found(gold, entries.get(question, {}).get("generation_list")) == 0
    ]


def target_breakdown(target_metric: str) -> str | None:
    """``single_article`` or ``multi_article`` when the target metric is that breakdown's
    ``<breakdown>_gold_found``, else None (all questions)."""
    for kind in BREAKDOWNS[1:]:
        if target_metric == f"{kind}_gold_found":
            return kind
    return None


def read_comparable_run(root: Path, run_id: str, check: RunCheck) -> tuple[RunRecord, QuestionSet]:
    """A run and its question set, once the run passed ``check``, was made on the record of the
    question set that is in ``root`` and asked every question of it."""
    problem = check(root, run_id)
    if problem:
        raise RecordsError(f"{run_id} is not compared: {problem}")
    run = read_run(root, run_id)
    question_set = read_question_set(root, run.question_set_version)
    if question_set.fingerprint != run.question_set_fingerprint:
        raise RecordsError(
            f"{run_id} is not compared: it was made on another record of the question set "
            f"{question_set.version} ({run.question_set_fingerprint[:12]}, "
            f"not {question_set.fingerprint[:12]})"
        )
    incomplete = incomplete_reason(run, question_set)
    if incomplete:
        raise RecordsError(f"{run_id} is not compared: {incomplete}")
    return run, question_set


def read_baseline(root: Path, target_metric: str, check: RunCheck) -> dict[str, Any]:
    """The current baseline as the state's ``current_baseline`` holds it: its run id, config,
    question set, metrics, cost and the failing questions of the target's breakdown."""
    run_id = current_baseline_run(root)
    run, question_set = read_comparable_run(root, run_id, check)
    metrics = metrics_of(run.summary)
    return {
        "run_id": run_id,
        "config_path": run.config_path,
        "question_set": question_set.version,
        "question_set_fingerprint": question_set.fingerprint,
        "metrics": metrics,
        "cost_usd": metrics["cost_usd"],
        "failed_question_ids": failing_questions(
            question_set, run, target_breakdown(target_metric)
        ),
    }


def no_check(root: Path, run_id: str) -> None:
    """A run check that passes every run. For records that WixQA-RAG's own check cannot pass,
    such as the trimmed copy under ``tests/data/wixqa``, and for the stub team, which decides
    nothing on them."""


def wixqa_run_check(root: Path, run_id: str) -> str | None:
    """WixQA-RAG's own ``run check`` of one run, in the checkout at ``root``. None when it
    passed, otherwise the reason. It reads records only and costs nothing."""
    # WixQA-RAG pins its own range of uv versions; ARGO_WIXQA_UV names a uv in that range when
    # the one on PATH is not (the workflow acceptance installs one).
    uv = os.environ.get("ARGO_WIXQA_UV") or "uv"
    command = [uv, "run", "--frozen", "python", "-m", "wixqa_rag", "run", "check"]
    try:
        done = subprocess.run(
            [*command, "--run", run_id],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
            env={k: v for k, v in os.environ.items() if k not in SECRET_VARS},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"WixQA-RAG's run check could not be started: {error}"
    lines = done.stdout.strip().splitlines()
    if done.returncode == 0 and lines and lines[-1] == "run check: passed":
        return None
    verdict = lines[-1] if lines else (done.stderr.strip().splitlines() or ["no output"])[-1]
    return f"WixQA-RAG's run check did not pass ({verdict})"
