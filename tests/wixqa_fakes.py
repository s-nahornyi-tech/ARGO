"""In-memory stand-ins for WixQA-RAG on GitHub and for the owner's yes.

Nothing here reaches the network: a test that uses them cannot start a real run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from argo.wixqa.github import PreparedBranch, WorkflowResult

DATA = Path(__file__).resolve().parent / "data" / "wixqa"
BASELINE_RUN = "20261203T154719Z-baseline-k10"


def main_files() -> dict[str, str]:
    """The files of WixQA-RAG's main that the Runner reads, from tests/data/wixqa.

    WixQA-RAG's last spec on main is 010, so a new spec branch is numbered 011.
    """
    files = {
        p.relative_to(DATA).as_posix(): p.read_text() for p in DATA.rglob("*.json") if p.is_file()
    }
    files["specs/010-baseline-k10-judged/spec.md"] = "# Spec 010\n"
    return files


def recorded_run(run_id: str, spent: float, latency: float, not_asked: int = 0) -> dict[str, str]:
    """The two files of a recorded run, built from the baseline record with new numbers."""
    base = DATA / "evals" / "runs" / BASELINE_RUN
    run = json.loads((base / "run.json").read_text())
    run.update(run_id=run_id, spent_usd=spent)
    summary = json.loads((base / "summary.json").read_text())
    summary["run_id"] = run_id
    summary["breakdowns"]["all"]["latency_seconds"]["median"] = latency
    if not_asked:
        summary["breakdowns"]["all"]["status"]["not_asked"] = not_asked
    return {
        f"evals/runs/{run_id}/run.json": json.dumps(run),
        f"evals/runs/{run_id}/summary.json": json.dumps(summary),
    }


@dataclass
class FakeWixQA:
    """WixQA-RAG as the Runner sees it: main, branches, pull requests, labels, workflow runs.

    ``on_label`` maps a label to what the workflow does when it is added: the files it records
    on the branch and its conclusion. A label without an entry ends as a failure and records
    nothing.
    """

    main: dict[str, str] = field(default_factory=main_files)
    branches: dict[str, dict[str, str]] = field(default_factory=dict)
    pulls: dict[str, int] = field(default_factory=dict)
    labels: list[tuple[int, str]] = field(default_factory=list)
    on_label: dict[str, tuple[dict[str, str], str]] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    # --- reading ---
    def read_file(self, ref: str, path: str) -> str | None:
        files = self.main if ref == "main" else self.branches.get(ref, {})
        return files.get(path)

    def list_dir(self, ref: str, path: str) -> list[str]:
        files = self.main if ref == "main" else self.branches.get(ref, {})
        prefix = path.rstrip("/") + "/"
        return sorted({p[len(prefix) :].split("/")[0] for p in files if p.startswith(prefix)})

    def list_branches(self) -> list[str]:
        return ["main", *self.branches]

    # --- writing ---
    def prepare(self, branch: str, files: dict[str, str], title: str) -> PreparedBranch:
        self.events.append(f"prepare {branch}")
        tree = self.branches.setdefault(branch, dict(self.main))
        tree.update(files)
        number = self.pulls.setdefault(branch, 100 + len(self.pulls))
        return PreparedBranch(branch=branch, pull=number, head_sha=f"sha-{len(self.events):04d}")

    def add_label(self, pull: int, label: str) -> None:
        self.events.append(f"label {label}")
        self.labels.append((pull, label))

    def wait_for_run(self, pull: int, head_sha: str, label: str) -> WorkflowResult:
        self.events.append(f"wait {label}")
        branch = next(b for b, n in self.pulls.items() if n == pull)
        files, conclusion = self.on_label.get(label, ({}, "failure"))
        self.branches[branch].update(files)
        return WorkflowResult(conclusion=conclusion, url=f"https://example.test/runs/{label}")


@dataclass
class FakeApprover:
    """Answers the owner's question with a fixed answer and keeps every request it saw."""

    answer: bool = True
    asked: list = field(default_factory=list)

    def approve(self, request) -> bool:
        self.asked.append(request)
        return self.answer
