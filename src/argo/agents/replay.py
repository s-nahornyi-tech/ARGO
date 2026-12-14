"""A Runner that starts no run: it hands the Judge runs already recorded in WixQA-RAG.

It lets a session be replayed over recorded runs, at no cost, to check the Judge and the
supervisor against WixQA-RAG's own numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage

from argo.state import EvaluationState


class RecordedRunner:
    def __init__(self, run_ids: Sequence[str]):
        if not run_ids:
            raise ValueError("RecordedRunner needs at least one recorded run id")
        self.run_ids = list(run_ids)
        self.calls = 0

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        run_id = self.run_ids[self.calls % len(self.run_ids)]
        self.calls += 1
        return {
            "latest_run_id": run_id,
            "last_node": "runner",
            "messages": [
                AIMessage(content=f"Replayed the recorded run {run_id}.", name="runner")
            ],
        }
