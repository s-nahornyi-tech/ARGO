"""One attempt as WixQA-RAG measures it: a run on golden-001, then its judging by judge-002.

The Runner of ``argo.agents.runner`` makes the run. This one adds the judging, started in the
same way: an entry in the branch's ``runs.json`` and a label ``run:<name>``. An option that the
other proposer already had measured is not run again; its record is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, TextIO

from langchain_core.messages import AIMessage

from argo.agents.runner import WixQARunner
from argo.correctness.judgings import JUDGE
from argo.settings import ArgoSettings
from argo.state import EvaluationState
from argo.wixqa.approval import RunRequest
from argo.wixqa.config import NAME_MAX
from argo.wixqa.github import GitHubError


@dataclass(frozen=True)
class JudgingRequest:
    label: str
    run_id: str
    budget_usd: float


@dataclass
class PlanApprover:
    """The owner's yes to a stage, given before it starts (PROJECT.md, "Decided").

    It covers at most ``launches`` labels, and only labels of the options and repeats of the
    closed list; every other request is a no. The cost cap is checked by the Runner."""

    labels: frozenset[str]
    launches: int
    out: TextIO | None = None
    given: list[str] = field(default_factory=list)

    def approve(self, request: RunRequest | JudgingRequest) -> bool:
        label = request.label
        if label not in self.labels or label in self.given or len(self.given) >= self.launches:
            print(f"{label}: not covered by the owner's yes to this stage.", file=self.out)
            return False
        self.given.append(label)
        print(
            f"{label}: at most ${request.budget_usd:.2f}, launch {len(self.given)} of "
            f"{self.launches} of this stage.",
            file=self.out,
            flush=True,
        )
        return True


def judging_name(name: str) -> str:
    judging = f"judge-{name}"
    if len(judging) > NAME_MAX:
        raise ValueError(f"{judging} is longer than {NAME_MAX} characters")
    return judging


class JudgedRunner:
    def __init__(self, runner: WixQARunner, settings: ArgoSettings):
        self.runner = runner
        self.settings = settings
        self.recorded: dict[str, dict[str, Any]] = {}  # name -> the update of its judged run

    @property
    def branch(self) -> str | None:
        return self.runner.branch

    @property
    def started(self) -> list[dict[str, Any]]:
        return self.runner.started

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        name = (state["candidate"] or {}).get("name", "")
        if name in self.recorded:
            update = dict(self.recorded[name])
            run_id = update["latest_run_id"]
            return update | {
                "total_cost_spent": state["total_cost_spent"],
                "messages": [
                    AIMessage(
                        content=f"{name} is already recorded as {run_id}; no new run.",
                        name="runner",
                    )
                ],
            }
        update = self.runner(state)
        if update["run_failure"]:
            return update
        spent, failure = self._judge(name, update["latest_run_id"])
        update = update | {"total_cost_spent": update["total_cost_spent"] + spent}
        if failure:
            reason, ends_session = failure
            return update | {
                "latest_run_id": "",
                "run_failure": {"reason": reason, "ends_session": ends_session},
                "messages": [
                    *update["messages"],
                    AIMessage(content=f"Run not judged: {reason}.", name="runner"),
                ],
            }
        update["latest_run_cost_usd"] += spent
        self.recorded[name] = update
        return update

    def _judge(self, name: str, run_id: str) -> tuple[float, tuple[str, bool] | None]:
        """(spend, None) once the run is judged, or (spend, (reason, ends the session))."""
        repo, branch = self.runner.repo, self.runner.branch
        assert branch is not None  # the run was just recorded on it
        budget = self.settings.judging_budget_usd
        judging = judging_name(name)
        label = f"run:{judging}"
        path = f"specs/{branch}/runs.json"
        directory = f"evals/runs/{run_id}/judgings"
        try:
            requests = json.loads(repo.read_file(branch, path) or '{"runs": []}')
            requests["runs"].append(
                {
                    "kind": "judging",
                    "name": judging,
                    "judge_config": JUDGE,
                    "run": run_id,
                    "budget_usd": budget,
                    "other_than_baseline": True,
                }
            )
            prepared = repo.prepare(
                branch,
                {path: json.dumps(requests, indent=2) + "\n"},
                f"exp: ARGO session {self.runner.session}",
            )
        except GitHubError as error:
            return 0.0, (f"cannot prepare the judging of {run_id}: {error}", True)
        if not self.runner.approver.approve(JudgingRequest(label, run_id, budget)):
            return 0.0, (f"no yes to {label}; nothing was started", True)

        started: dict[str, Any] = {"label": label, "pull": prepared.pull, "run_id": run_id}
        self.started.append(started)
        try:
            repo.add_label(prepared.pull, label)
            result = repo.wait_for_run(prepared.pull, prepared.head_sha, label)
            started["url"] = result.url
            names = repo.list_dir(branch, directory)
            text = (
                repo.read_file(branch, f"{directory}/{names[-1]}/judging.json") if names else None
            )
            summary = (
                repo.read_file(branch, f"{directory}/{names[-1]}/summary.json") if names else None
            )
        except GitHubError as error:
            # the label may have started a judging whose spend is unknown: count its budget
            return budget, (f"lost track of {label}: {error}; counted at its budget", True)
        if result.conclusion == "timed_out":
            return budget, (f"{label} was not finished when the wait ended ({result.url})", True)
        if text is None or summary is None:
            return budget, (
                f"{label} ended {result.conclusion} with no record ({result.url})",
                False,
            )
        spent = float(json.loads(text)["spent_usd"])
        started["judging_id"] = names[-1]
        if result.conclusion != "success" or json.loads(summary).get("complete") is not True:
            return spent, (f"the judging {names[-1]} is not complete ({result.url})", False)
        return spent, None
