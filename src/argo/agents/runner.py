"""The Runner: writes the candidate config and starts its WixQA-RAG run through a label.

Owner's decision of 2026-12-14 (issue #3): runs start through WixQA-RAG's labels ``run:<name>``
on GitHub Actions. For each cycle the Runner

1. checks that the candidate is one parameter of the baseline config, and that what is left of
   the cap covers WixQA-RAG's budget of one run;
2. writes ``evals/configs/<name>.json`` (the baseline config plus the one change) and the entry
   of ``specs/<branch>/runs.json`` to the session's WixQA-RAG branch, with a draft pull request;
3. asks the owner's yes to that one label, and adds it only after the yes;
4. follows the workflow and reads the run that it recorded on the branch: run id, cost, latency.

A refused candidate, a failed run or an incomplete one ends the cycle with its reason and no
metrics. No budget for a run, or no yes, ends the session. The Runner uses no model; one Runner
serves one session, which keeps one WixQA-RAG branch.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

from argo.guards import can_afford_wixqa_run
from argo.settings import ArgoSettings
from argo.state import EvaluationState
from argo.wixqa.approval import Approver, RunRequest, shorten
from argo.wixqa.config import (
    CandidateError,
    apply_change,
    next_spec_branch,
    parse_candidate,
    run_name,
)
from argo.wixqa.github import GitHubError, WixQARepo
from argo.wixqa.records import RecordError, current_baseline, read_outcome


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


class WixQARunner:
    def __init__(
        self,
        repo: WixQARepo,
        approver: Approver,
        settings: ArgoSettings | None = None,
        session: str = "session",
        repository: str = "s-nahornyi-tech/WixQA-RAG",
    ):
        self.repo = repo
        self.approver = approver
        self.settings = settings or ArgoSettings()
        self.session = session
        self.repository = repository
        self.branch: str | None = None
        # Every label this Runner added, with the run it recorded (None when none was read),
        # so that the session's output names every WixQA-RAG run it made.
        self.started: list[dict[str, Any]] = []

    # --- results ---
    def _fail(
        self, state: EvaluationState, reason: str, ends_session: bool, cost: float = 0.0
    ) -> dict[str, Any]:
        return {
            "run_failure": {"reason": reason, "ends_session": ends_session},
            "total_cost_spent": state["total_cost_spent"] + cost,
            "last_node": "runner",
            "messages": [AIMessage(content=f"No run to judge: {reason}.", name="runner")],
        }

    # --- steps ---
    def _baseline(self) -> tuple[str, str, dict[str, Any]]:
        """(baseline run id, its config name, the config) from WixQA-RAG's main."""
        baseline_json = self.repo.read_file("main", "evals/baseline.json")
        if baseline_json is None:
            raise RecordError("evals/baseline.json is missing on main")
        run_id = current_baseline(baseline_json)
        run_json = self.repo.read_file("main", f"evals/runs/{run_id}/run.json")
        if run_json is None:
            raise RecordError(f"the baseline run {run_id} has no run.json on main")
        config_name = json.loads(run_json)["pipeline_config"]
        config_json = self.repo.read_file("main", f"evals/configs/{config_name}.json")
        if config_json is None:
            raise RecordError(f"the baseline config {config_name} is missing on main")
        return run_id, config_name, json.loads(config_json)

    def _branch(self) -> str:
        if self.branch is None:
            self.branch = next_spec_branch(
                self.repo.list_dir("main", "specs"), self.repo.list_branches(), self.session
            )
        return self.branch

    def _record(self, branch: str, name: str) -> tuple[str, str] | None:
        """run.json and summary.json of the run of ``name`` recorded on the branch, if any."""
        on_main = set(self.repo.list_dir("main", "evals/runs"))
        new = [
            d
            for d in self.repo.list_dir(branch, "evals/runs")
            if d.endswith(f"-{name}") and d not in on_main
        ]
        if len(new) != 1:
            return None
        run = self.repo.read_file(branch, f"evals/runs/{new[0]}/run.json")
        summary = self.repo.read_file(branch, f"evals/runs/{new[0]}/summary.json")
        return None if run is None or summary is None else (run, summary)

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        s = self.settings
        try:
            parameter, value = parse_candidate(state["candidate"])
        except CandidateError as e:
            return self._fail(state, f"candidate refused: {e}", ends_session=False)

        if not can_afford_wixqa_run(state, s):
            left = s.cost_cap_usd - state["total_cost_spent"]
            return self._fail(
                state,
                f"${left:.2f} left of the ${s.cost_cap_usd:.2f} cap does not cover "
                f"WixQA-RAG's run budget of ${s.wixqa_run_budget_usd:.2f}"
                + (f", its judging's ${s.judging_budget_usd:.2f}" if s.judging_budget_usd else "")
                + " plus the Judge's "
                f"explanation reserve of ${s.judge_explain_reserve_usd:.2f}",
                ends_session=True,
            )

        # A closed list names its options; a value such as a prompt makes no readable name.
        name = state["candidate"].get("name") or run_name(parameter, value)
        config_path = f"evals/configs/{name}.json"
        try:
            baseline_run, baseline_config, baseline = self._baseline()
            config = apply_change(baseline, parameter, value, name)
        except CandidateError as e:
            return self._fail(state, f"candidate refused: {e}", ends_session=False)
        except (RecordError, GitHubError, KeyError, json.JSONDecodeError) as e:
            return self._fail(state, f"cannot read WixQA-RAG's baseline: {e}", ends_session=True)

        try:
            branch = self._branch()
            runs_path = f"specs/{branch}/runs.json"
            runs_text = self.repo.read_file(branch, runs_path)
            runs = json.loads(runs_text) if runs_text else {"runs": []}
            if any(r.get("name") == name for r in runs["runs"]) or self.repo.read_file(
                "main", config_path
            ):
                return self._fail(
                    state, f"candidate refused: {name} was already tried", ends_session=False
                )
            runs["runs"].append({"name": name, "config": name, "baseline": True})
            prepared = self.repo.prepare(
                branch,
                {config_path: _dump(config), runs_path: _dump(runs)},
                f"exp: ARGO session {self.session}",
            )
        except GitHubError as e:
            return self._fail(state, f"cannot prepare the WixQA-RAG branch: {e}", True)

        label = f"run:{name}"
        old_value: Any = baseline
        for key in parameter.split("."):
            old_value = old_value[key]
        request = RunRequest(
            repository=self.repository,
            branch=prepared.branch,
            pull=prepared.pull,
            head_sha=prepared.head_sha,
            label=label,
            config_path=config_path,
            baseline_config=baseline_config,
            baseline_run=baseline_run,
            parameter=parameter,
            old_value=old_value,
            new_value=value,
            budget_usd=s.wixqa_run_budget_usd,
            spent_usd=state["total_cost_spent"],
            cap_usd=s.cost_cap_usd,
        )
        if not self.approver.approve(request):
            return self._fail(
                state, f"the owner did not say yes to {label}; nothing was started", True
            )

        started: dict[str, Any] = {"label": label, "pull": prepared.pull, "run_id": None, "url": ""}
        self.started.append(started)
        try:
            self.repo.add_label(prepared.pull, label)
            result = self.repo.wait_for_run(prepared.pull, prepared.head_sha, label)
            record = self._record(prepared.branch, name)
        except GitHubError as e:
            # the label may have started a run whose spend is unknown: count its whole budget
            return self._fail(
                state,
                f"lost track of {label}: {e}; counted at its budget",
                ends_session=True,
                cost=s.wixqa_run_budget_usd,
            )

        started["url"] = result.url
        if result.conclusion == "timed_out":
            # the run may still be going and spending: stop, and count its whole budget
            return self._fail(
                state,
                f"{label} was still not finished when the wait ended ({result.url}); "
                f"counted at its budget ${s.wixqa_run_budget_usd:.2f}",
                ends_session=True,
                cost=s.wixqa_run_budget_usd,
            )
        if record is None:
            return self._fail(
                state,
                f"{label} ended {result.conclusion} with no record ({result.url}); "
                f"its spend is unknown and counted at its budget ${s.wixqa_run_budget_usd:.2f}",
                ends_session=False,
                cost=s.wixqa_run_budget_usd,
            )
        try:
            outcome = read_outcome(*record)
            started["run_id"] = outcome.run_id
        except RecordError as e:
            return self._fail(
                state,
                f"the record of {label} cannot be read: {e}; counted at its budget",
                ends_session=False,
                cost=s.wixqa_run_budget_usd,
            )
        if not outcome.complete:
            return self._fail(state, outcome.reason, ends_session=False, cost=outcome.cost_usd)
        if result.conclusion != "success":
            return self._fail(
                state,
                f"{label} ended {result.conclusion} ({result.url}); its record is not compared",
                ends_session=False,
                cost=outcome.cost_usd,
            )

        return {
            "latest_run_id": outcome.run_id,
            "latest_run_cost_usd": outcome.cost_usd,
            "latest_run_latency_s": outcome.latency_median_s,
            "active_config_path": config_path,
            "total_cost_spent": state["total_cost_spent"] + outcome.cost_usd,
            "run_failure": None,
            "last_node": "runner",
            "messages": [
                AIMessage(
                    content=f"Finished {outcome.run_id} "
                    f"({parameter}: {shorten(old_value)} -> {shorten(value)}): "
                    f"${outcome.cost_usd:.4f}, median latency {outcome.latency_median_s:.2f}s, "
                    f"{result.url}.",
                    name="runner",
                )
            ],
        }
