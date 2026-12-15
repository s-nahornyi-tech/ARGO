"""The Runner against an in-memory WixQA-RAG: no test here reaches GitHub or starts a real run."""

import json

import pytest

from argo.agents.runner import WixQARunner
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.github import WorkflowResult

from wixqa_fakes import BASELINE_RUN, FakeApprover, FakeWixQA, recorded_run

NAME = "argo-retrieval-top-k-20"
LABEL = f"run:{NAME}"
RUN_ID = f"20261214T120000Z-{NAME}"
BRANCH = "011-argo-multi-article"


def state_with(candidate, spent=0.0, baseline=None):
    state = initial_state(
        "Improve multi-article recall", "multi_article_gold_found", baseline or {}
    )
    state["candidate"] = candidate
    state["total_cost_spent"] = spent
    state["iteration_count"] = 1
    state["last_node"] = "optimizer"
    return state


TOP_K_20 = {"parameter": "retrieval.top_k", "value": 20}


def make(repo=None, answer=True, settings=None):
    repo = repo or FakeWixQA()
    approver = FakeApprover(answer=answer)
    runner = WixQARunner(repo, approver, settings or ArgoSettings(), session="multi-article")
    return runner, repo, approver


def test_writes_the_config_and_the_runs_entry_on_a_spec_branch():
    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    runner, repo, _ = make(repo)
    runner(state_with(TOP_K_20))

    tree = repo.branches[BRANCH]
    config = json.loads(tree[f"evals/configs/{NAME}.json"])
    baseline = json.loads(repo.main["evals/configs/baseline-002.json"])
    assert config["name"] == NAME
    assert config["retrieval"]["top_k"] == 20
    assert {**config, "name": "baseline-002", "retrieval": baseline["retrieval"]} == baseline
    runs = json.loads(tree[f"specs/{BRANCH}/runs.json"])
    assert runs == {"runs": [{"name": NAME, "config": NAME, "baseline": True}]}


def test_returns_run_id_cost_and_latency_of_the_recorded_run():
    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    runner, repo, _ = make(repo)
    update = runner(state_with(TOP_K_20, spent=0.10))

    assert update["latest_run_id"] == RUN_ID
    assert update["latest_run_cost_usd"] == pytest.approx(0.07)
    assert update["latest_run_latency_s"] == pytest.approx(1.8)
    assert update["total_cost_spent"] == pytest.approx(0.17)
    assert update["active_config_path"] == f"evals/configs/{NAME}.json"
    assert update["run_failure"] is None
    assert update["last_node"] == "runner"


def test_the_label_is_added_only_after_the_owners_yes_to_that_run():
    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    runner, repo, approver = make(repo)
    runner(state_with(TOP_K_20))

    assert [r.label for r in approver.asked] == [LABEL]
    request = approver.asked[0]
    assert request.budget_usd == pytest.approx(1.00)
    assert request.parameter == "retrieval.top_k"
    assert (request.old_value, request.new_value) == (10, 20)
    assert request.pull == repo.pulls[BRANCH]
    assert repo.events == [f"prepare {BRANCH}", f"label {LABEL}", f"wait {LABEL}"]


def test_no_yes_no_label_no_cost_and_the_session_ends():
    runner, repo, _ = make(answer=False)
    update = runner(state_with(TOP_K_20, spent=0.10))

    assert repo.labels == []
    assert update["total_cost_spent"] == pytest.approx(0.10)
    assert update["run_failure"]["ends_session"] is True
    assert "did not say yes" in update["run_failure"]["reason"]
    assert "latest_run_id" not in update


def test_a_budget_that_does_not_cover_a_run_starts_nothing():
    # cap 1.50, spent 0.60: 0.90 left, less than WixQA-RAG's run budget of 1.00
    runner, repo, approver = make()
    update = runner(state_with(TOP_K_20, spent=0.60))

    assert repo.events == []
    assert approver.asked == []
    assert update["run_failure"]["ends_session"] is True
    assert "0.90" in update["run_failure"]["reason"]
    assert "1.00" in update["run_failure"]["reason"]


def test_a_budget_that_just_covers_a_run_and_the_explanation_reserve_starts_it():
    # 1.01 left: WixQA-RAG's run budget 1.00 plus the Judge's explanation reserve 0.01 (#21)
    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    runner, repo, _ = make(repo)
    update = runner(state_with(TOP_K_20, spent=0.49))
    assert update["run_failure"] is None


def test_a_budget_that_covers_the_run_but_not_the_explanation_reserve_starts_nothing():
    # 1.00 left covers the run budget, not the Judge's explanation reserve after it (#21)
    runner, repo, approver = make()
    update = runner(state_with(TOP_K_20, spent=0.50))

    assert repo.events == []
    assert approver.asked == []
    assert update["run_failure"]["ends_session"] is True
    assert "0.01" in update["run_failure"]["reason"]


def test_an_incomplete_run_ends_the_cycle_with_its_reason_and_its_real_cost():
    files = recorded_run(RUN_ID, spent=1.00, latency=1.9, not_asked=40)
    repo = FakeWixQA(on_label={LABEL: (files, "failure")})
    runner, repo, _ = make(repo)
    update = runner(state_with(TOP_K_20, spent=0.10))

    assert update["run_failure"]["ends_session"] is False
    assert "incomplete" in update["run_failure"]["reason"]
    assert update["total_cost_spent"] == pytest.approx(1.10)
    assert "latest_run_latency_s" not in update
    assert update.get("latest_run_id", "") == ""  # nothing for the Judge to compare


def test_a_failed_run_without_a_record_counts_its_whole_budget():
    repo = FakeWixQA(on_label={})  # the workflow fails and records nothing
    runner, repo, _ = make(repo)
    update = runner(state_with(TOP_K_20, spent=0.10))

    assert update["run_failure"]["ends_session"] is False
    assert "no record" in update["run_failure"]["reason"]
    assert update["total_cost_spent"] == pytest.approx(1.10)
    assert "latest_run_id" not in update


@pytest.mark.parametrize(
    "candidate",
    [
        {"name": "k20-rerank", "retrieval": {"k": 20, "rerank_top": 10}},
        {"parameter": "retrieval.unknown", "value": 3},
        {"parameter": "retrieval.top_k", "value": 10},
    ],
)
def test_a_candidate_that_is_not_one_change_is_refused_before_anything_is_written(candidate):
    runner, repo, approver = make()
    update = runner(state_with(candidate))

    assert repo.events == [] and approver.asked == []
    assert update["run_failure"]["ends_session"] is False
    assert update["run_failure"]["reason"].startswith("candidate refused")


def test_a_second_cycle_uses_the_same_branch_and_adds_its_entry():
    other = {"parameter": "retrieval.top_k", "value": 15}
    other_name = "argo-retrieval-top-k-15"
    repo = FakeWixQA(
        on_label={
            LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success"),
            f"run:{other_name}": (
                recorded_run(f"20261214T130000Z-{other_name}", 0.06, 1.7),
                "success",
            ),
        }
    )
    runner, repo, _ = make(repo)
    runner(state_with(TOP_K_20))
    update = runner(state_with(other, spent=0.07))

    assert list(repo.branches) == [BRANCH]
    runs = json.loads(repo.branches[BRANCH][f"specs/{BRANCH}/runs.json"])
    assert [r["name"] for r in runs["runs"]] == [NAME, other_name]
    assert update["latest_run_id"] == f"20261214T130000Z-{other_name}"


def test_a_run_already_on_the_branch_is_refused():
    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    runner, repo, approver = make(repo)
    runner(state_with(TOP_K_20))
    update = runner(state_with(TOP_K_20, spent=0.07))

    assert len(approver.asked) == 1
    assert "already" in update["run_failure"]["reason"]


def test_the_baseline_config_is_the_config_of_the_current_baseline_run():
    repo = FakeWixQA()
    run = json.loads(repo.main[f"evals/runs/{BASELINE_RUN}/run.json"])
    assert run["pipeline_config"] == "baseline-002"
    runner, repo, approver = make(FakeWixQA(on_label={}))
    runner(state_with(TOP_K_20))
    assert approver.asked[0].baseline_config == "baseline-002"
    assert approver.asked[0].baseline_run == BASELINE_RUN


def test_run_one_prints_the_run_and_spends_nothing_without_a_yes(capsys):
    from argo.wixqa.run_one import main

    repo = FakeWixQA(on_label={LABEL: (recorded_run(RUN_ID, spent=0.07, latency=1.8), "success")})
    args = ["--parameter", "retrieval.top_k", "--value", "20"]
    assert main(args, repo=repo, approver=FakeApprover(answer=False)) == 1
    assert repo.labels == []
    assert "did not say yes" in capsys.readouterr().out

    assert main(args, repo=repo, approver=FakeApprover(answer=True)) == 0
    assert f"run {RUN_ID}: cost $0.0700, median latency 1.80s" in capsys.readouterr().out


def test_a_run_still_going_when_the_wait_ends_stops_the_session():
    class Slow(FakeWixQA):
        def wait_for_run(self, pull, head_sha, label):
            self.events.append(f"wait {label}")
            return WorkflowResult(conclusion="timed_out", url="https://example.test/slow")

    runner, _, _ = make(Slow())
    update = runner(state_with(TOP_K_20, spent=0.10))

    assert update["run_failure"]["ends_session"] is True
    assert "still" in update["run_failure"]["reason"]
    assert update["total_cost_spent"] == pytest.approx(1.10)
