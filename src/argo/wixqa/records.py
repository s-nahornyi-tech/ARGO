"""Reading what WixQA-RAG recorded: the current baseline and the outcome of a run.

Pure functions over the text of the files; no I/O. The files are WixQA-RAG's own
(``evals/baseline.json``, ``evals/runs/<run id>/run.json`` and ``summary.json``), and ARGO only
reads them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class RecordError(ValueError):
    """A record that does not have the form ARGO reads."""


def _load(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as e:
        raise RecordError(f"{what} is not JSON: {e}") from e


def current_baseline(baseline_json: str) -> str:
    """The run id of the one entry of ``evals/baseline.json`` whose ``replaced`` is null."""
    data = _load(baseline_json, "evals/baseline.json")
    entries = data.get("baselines") if isinstance(data, dict) else None
    current = [e for e in entries or [] if isinstance(e, dict) and e.get("replaced") is None]
    if len(current) != 1 or not isinstance(current[0].get("run"), str):
        raise RecordError("evals/baseline.json does not name exactly one current baseline")
    return current[0]["run"]


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    config: str
    cost_usd: float
    latency_median_s: float
    complete: bool
    reason: str  # why the run is not complete; "" when it is


def read_outcome(run_json: str, summary_json: str) -> RunOutcome:
    """Cost, latency and completeness of a recorded run.

    A run is incomplete when some question was not asked (status ``not_asked``, the run stopped
    at its budget); its metrics are not compared, but its cost is real.
    """
    run = _load(run_json, "run.json")
    summary = _load(summary_json, "summary.json")
    try:
        run_id = run["run_id"]
        if summary["run_id"] != run_id:
            raise RecordError(
                f"run.json and summary.json name different runs: {run_id}, {summary['run_id']}"
            )
        everything = summary["breakdowns"]["all"]
        cost = float(run["spent_usd"])
        latency = float(everything["latency_seconds"]["median"])
        not_asked = int(everything["status"].get("not_asked", 0))
        config = str(run["pipeline_config"])
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        if isinstance(e, RecordError):
            raise
        raise RecordError(f"the record lacks {e}") from e
    reason = ""
    if not_asked:
        reason = (
            f"run {run_id} is incomplete: {not_asked} of {everything['questions']} "
            "questions not asked, it stopped at its budget"
        )
    return RunOutcome(run_id, config, cost, latency, not_asked == 0, reason)
