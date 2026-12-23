"""The owner's yes to one WixQA-RAG run, asked before its label is added (decision of issue #3).

One question, one label, one run: a yes covers only the request it was given for.
"""

from __future__ import annotations

import sys
import time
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


def shorten(value: Any, length: int = 60) -> str:
    """A config value for a message; a prompt is cut."""
    text = str(value)
    return text if len(text) <= length else text[:length].rstrip() + "..."


class Approver(Protocol):
    def approve(self, request: RunRequest) -> bool: ...


def describe(request: RunRequest) -> str:
    """The request in plain words: what the run is, what it is compared with, what it may cost."""
    r = request
    return (
        f"Paid run on {r.repository}, pull request #{r.pull}, branch {r.branch}, "
        f"commit {r.head_sha}\n"
        f"  label:    {r.label}\n"
        f"  config:   {r.config_path} = {r.baseline_config} with "
        f"{r.parameter}: {shorten(r.old_value)} -> {shorten(r.new_value)}\n"
        f"  compared: with the baseline run {r.baseline_run}, on golden-001\n"
        f"  costs:    at most ${r.budget_usd:.2f} (WixQA-RAG's budget of a run); "
        f"session spent ${r.spent_usd:.2f} of ${r.cap_usd:.2f}"
    )


class ConsoleApprover:
    """Asks on the terminal; only the word ``yes`` starts the run."""

    def __init__(self, read: Callable[[str], str] = input, out: TextIO | None = None):
        self.read = read
        self.out = out or sys.stdout

    def approve(self, request: RunRequest) -> bool:
        r = request
        print("\n" + describe(r), file=self.out)
        try:
            answer = self.read(f"Add the label {r.label}? Type yes to start it: ")
        except EOFError:
            print("No answer; the run is not started.", file=self.out)
            return False
        return answer.strip().lower() == "yes"


class LabelSource(Protocol):
    """What the label approver needs of WixQA-RAG on GitHub (argo.wixqa.github.GitHubWixQA)."""

    def ensure_label(self, label: str) -> None: ...
    def comment(self, pull: int, body: str) -> None: ...
    def pull_labels(self, pull: int) -> list[str]: ...


class LabelApprover:
    """The yes is the label itself, put on WixQA-RAG's pull request by the owner, or by an agent
    after the owner's yes to that run (owner's decisions of 2026-12-15, issue #11).

    It makes the label exist, posts the request on the pull request, and waits until the label
    is on it. No label within ``timeout_s`` is a no: nothing is started. A session run in CI can
    therefore not start a WixQA-RAG run without a person's act for that one run.
    """

    def __init__(
        self,
        repo: LabelSource,
        timeout_s: float = 40 * 60.0,
        poll_s: float = 20.0,
        sleep: Callable[[float], None] = time.sleep,
        out: TextIO | None = None,
    ):
        self.repo = repo
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.out = out or sys.stdout

    def approve(self, request: RunRequest) -> bool:
        r = request
        self.repo.ensure_label(r.label)
        minutes = round(self.timeout_s / 60)
        self.repo.comment(
            r.pull,
            f"ARGO asks for one paid run. Add the label `{r.label}` to this pull request to "
            f"start it; without it within {minutes} minutes, nothing is started.\n\n"
            f"```\n{describe(r)}\n```",
        )
        print(
            f"\n{describe(r)}\nWaiting up to {minutes} min for the label {r.label} "
            f"on {r.repository}#{r.pull}.",
            file=self.out,
            flush=True,
        )
        waited = 0.0
        while True:
            if r.label in self.repo.pull_labels(r.pull):
                print(f"The label {r.label} is on #{r.pull}: yes.", file=self.out, flush=True)
                return True
            if waited >= self.timeout_s:
                print(f"No label {r.label} on #{r.pull}: no run.", file=self.out, flush=True)
                return False
            self.sleep(self.poll_s)
            waited += self.poll_s
