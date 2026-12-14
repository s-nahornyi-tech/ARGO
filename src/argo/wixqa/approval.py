"""The owner's yes to one WixQA-RAG run, asked before its label is added (decision of issue #3).

One question, one label, one run: a yes covers only the request it was given for.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TextIO


@dataclass(frozen=True)
class RunRequest:
    """Everything the owner needs to say yes or no to one paid run."""

    repository: str
    branch: str
    pull: int
    head_sha: str
    label: str
    config_path: str
    baseline_config: str
    baseline_run: str
    parameter: str
    old_value: Any
    new_value: Any
    budget_usd: float  # WixQA-RAG's budget of one run: the most it can cost
    spent_usd: float  # spent in this session so far
    cap_usd: float  # ARGO's cap of one session


class Approver(Protocol):
    def approve(self, request: RunRequest) -> bool: ...


class ConsoleApprover:
    """Asks on the terminal; only the word ``yes`` starts the run."""

    def __init__(self, read: Callable[[str], str] = input, out: TextIO | None = None):
        self.read = read
        self.out = out or sys.stdout

    def approve(self, request: RunRequest) -> bool:
        r = request
        print(
            f"\nPaid run on {r.repository}, pull request #{r.pull}, branch {r.branch}, "
            f"commit {r.head_sha}\n"
            f"  label:    {r.label}\n"
            f"  config:   {r.config_path} = {r.baseline_config} with "
            f"{r.parameter}: {r.old_value} -> {r.new_value}\n"
            f"  compared: with the baseline run {r.baseline_run}, on golden-001\n"
            f"  costs:    at most ${r.budget_usd:.2f} (WixQA-RAG's budget of a run); "
            f"session spent ${r.spent_usd:.2f} of ${r.cap_usd:.2f}",
            file=self.out,
        )
        try:
            answer = self.read(f"Add the label {r.label}? Type yes to start it: ")
        except EOFError:
            print("No answer; the run is not started.", file=self.out)
            return False
        return answer.strip().lower() == "yes"
