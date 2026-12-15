"""Issue #11: a full session with the real team, on stand-ins for every paid or remote part.

The models are scripted, WixQA-RAG on GitHub is the in-memory FakeWixQA, and the checkout that
follows the session's branch copies the fake branch's files. Nothing here reaches the network.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from argo import records
from argo.agents.optimizer import ParameterChange, Proposal
from argo.graph import build_graph
from argo.live import baseline_config, live_team, summarize
from argo.session import run_session
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.approval import LabelApprover, RunRequest, describe
from argo.wixqa.checkout import CheckoutError, RecordsCheckout
from argo.wixqa.failures import QUESTION_NOT_RECORDED, RecordsFailureSource, passages_of

from wixqa_fakes import BASELINE_RUN, DATA, FakeApprover, FakeWixQA

TARGET = "multi_article_gold_found"
SID = "20261215T120000Z-multi-article"
WORSE_RUN = "20261130T080441Z-exp-rerank-n50"


def usage(text: str = "{}", tokens_in: int = 20_000, tokens_out: int = 2_000) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    )


class ScriptedOptimizerModel:
    def __init__(self, changes: list[tuple[str, Any]]):
        self.changes = list(changes)

    def with_structured_output(self, schema, *, include_raw=False, **_):
        return self

    def invoke(self, messages, *_, **__):
        parameter, value = self.changes.pop(0)
        proposal = Proposal(
            changes=[ParameterChange(parameter=parameter, value=value)],
            hypothesis=f"Multi-article questions miss a gold article; try {parameter}={value}.",
            expected_effect=f"{TARGET} rises by about 0.05.",
        )
        return {"raw": usage(), "parsed": proposal, "parsing_error": None}


def judge_model(n: int = 20) -> GenericFakeChatModel:
    return GenericFakeChatModel(
        messages=iter([usage(f"Explanation {i}.", 1_000, 100) for i in range(n)])
    )


# --- records of candidate runs ----------------------------------------------------------------


def _run_files(source: str, run_id: str, config: str, improve: bool = False) -> dict[str, str]:
    """A recorded run under ``run_id``, made from the records of ``source``.

    With ``improve``, every multi-article question finds all its gold articles."""
    base = DATA / "evals" / "runs" / source
    run = json.loads((base / "run.json").read_text())
    run.update(run_id=run_id, pipeline_config=config, spent_usd=0.12)
    summary = json.loads((base / "summary.json").read_text())
    summary["run_id"] = run_id
    entries = [json.loads(x) for x in (base / "results.jsonl").read_text().splitlines() if x]
    if improve:
        golden = json.loads((DATA / "evals" / "golden" / "golden-001.json").read_text())
        gold = {q["id"]: q["article_ids"] for q in golden["questions"]}
        for e in entries:
            ids = gold[e["question_id"]]
            if len(set(ids)) > 1 and e.get("generation_list") is not None:
                e["generation_list"] = list(ids) + e["generation_list"]
        summary["breakdowns"]["multi_article"]["generation_list"]["share_all_found"] = 1.0
    prefix = f"evals/runs/{run_id}"
    return {
        f"{prefix}/run.json": json.dumps(run),
        f"{prefix}/summary.json": json.dumps(summary),
        f"{prefix}/results.jsonl": "".join(json.dumps(e) + "\n" for e in entries),
    }


class FakeCheckout:
    """Copies the files of the fake branch into the root, as ``git checkout`` would."""

    def __init__(self, fake: FakeWixQA, root: Path, fail: bool = False):
        self.fake = fake
        self.root = root
        self.fail = fail
        self.followed: list[str] = []

    def follow(self, branch: str) -> str:
        if self.fail:
            raise CheckoutError("git fetch failed")
        self.followed.append(branch)
        for path, text in self.fake.branches[branch].items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        return "sha"


@pytest.fixture
def root(tmp_path) -> Path:
    copy = tmp_path / "wixqa"
    shutil.copytree(DATA, copy)
    return copy


def session(root, fake, changes, approver=None, settings=None, checkout_fails=False):
    settings = settings or ArgoSettings()
    checkout = FakeCheckout(fake, root, fail=checkout_fails)
    live = live_team(
        settings,
        SID,
        root,
        fake,
        approver or FakeApprover(),
        optimizer_model=ScriptedOptimizerModel(changes),
        judge_model=judge_model(),
        check=records.no_check,
        checkout=checkout,
    )
    final = run_session(
        build_graph(live.team, settings),
        initial_state("Raise multi-article recall", TARGET, {}),
        SID,
        settings,
    )
    return final, summarize(final, settings, SID, live.runner), checkout


# --- the whole session ------------------------------------------------------------------------


def test_a_session_rejects_one_hypothesis_and_adopts_the_next(root):
    fake = FakeWixQA()
    fake.on_label = {
        "run:argo-reranking-enabled-ce-minilm-l6-n50": (
            _run_files(
                WORSE_RUN,
                "20261215T120500Z-argo-reranking-enabled-ce-minilm-l6-n50",
                "argo-reranking-enabled-ce-minilm-l6-n50",
            ),
            "success",
        ),
        "run:argo-retrieval-top-k-20": (
            _run_files(
                BASELINE_RUN,
                "20261215T121000Z-argo-retrieval-top-k-20",
                "argo-retrieval-top-k-20",
                improve=True,
            ),
            "success",
        ),
    }
    final, summary, checkout = session(
        root, fake, [("reranking.enabled", "ce-minilm-l6-n50"), ("retrieval.top_k", 20)]
    )

    assert summary["decision"] == "adopted"
    assert summary["best_run"] == "20261215T121000Z-argo-retrieval-top-k-20"
    assert summary["baseline_run"] == BASELINE_RUN
    assert [h["verdict"] for h in summary["hypotheses"]] == ["rejected", "adopted"]
    assert [h["run"] for h in summary["hypotheses"]] == [
        "20261215T120500Z-argo-reranking-enabled-ce-minilm-l6-n50",
        "20261215T121000Z-argo-retrieval-top-k-20",
    ]
    assert [r["run_id"] for r in summary["wixqa_runs"]] == [h["run"] for h in summary["hypotheses"]]
    assert summary["wixqa_branch"] == checkout.followed[0]
    assert summary["wixqa_branch"].startswith("011-argo-")
    assert 0 < summary["total_cost_usd"] <= summary["cost_cap_usd"]
    assert summary["stop_reason"]
    # each label was added only after a yes, one per run
    labels = [e for e in fake.events if e.startswith("label ")]
    assert labels == [
        "label run:argo-reranking-enabled-ce-minilm-l6-n50",
        "label run:argo-retrieval-top-k-20",
    ]
    # the supervisor's verdict on each hypothesis is in the messages the trace records
    notes = [m.content for m in final["messages"] if getattr(m, "name", "") == "supervisor"]
    assert any(n.startswith("Rejected: ") for n in notes)
    assert notes[-1].startswith("FINISH (adopted)")


def test_a_session_without_a_yes_ends_with_nothing_started(root):
    fake = FakeWixQA()
    _, summary, _ = session(
        root, fake, [("retrieval.top_k", 20)], approver=FakeApprover(answer=False)
    )
    assert summary["decision"] == "rejected"
    assert "did not say yes" in summary["stop_reason"]
    assert summary["wixqa_runs"] == []
    assert not [e for e in fake.events if e.startswith("label ")]
    assert summary["hypotheses"][0]["verdict"] == "not run"


def test_a_branch_that_cannot_be_read_ends_the_session_with_its_reason(root):
    fake = FakeWixQA()
    fake.on_label = {
        "run:argo-retrieval-top-k-20": (
            _run_files(
                BASELINE_RUN,
                "20261215T121000Z-argo-retrieval-top-k-20",
                "argo-retrieval-top-k-20",
                improve=True,
            ),
            "success",
        )
    }
    _, summary, _ = session(root, fake, [("retrieval.top_k", 20)], checkout_fails=True)
    assert summary["decision"] == "rejected"
    assert "cannot read the records" in summary["stop_reason"]
    # the run was made, so the output names it even though it was not judged
    assert [r["run_id"] for r in summary["wixqa_runs"]] == [
        "20261215T121000Z-argo-retrieval-top-k-20"
    ]


def test_the_session_stays_within_the_cap_and_the_iteration_limit(root):
    fake = FakeWixQA()
    changes = [("retrieval.top_k", k) for k in (12, 15, 20, 25)]
    fake.on_label = {
        f"run:argo-retrieval-top-k-{k}": (
            _run_files(
                WORSE_RUN,
                f"20261215T12{k}00Z-argo-retrieval-top-k-{k}",
                f"argo-retrieval-top-k-{k}",
            ),
            "success",
        )
        for k in (12, 15, 20, 25)
    }
    _, summary, _ = session(root, fake, changes)
    assert summary["decision"] == "rejected"
    assert summary["iterations"] == 3
    assert len(summary["wixqa_runs"]) == 3
    assert "iteration limit" in summary["stop_reason"]
    assert summary["total_cost_usd"] <= 1.50


def test_baseline_config_is_the_config_of_the_baseline_run():
    config = baseline_config(DATA)
    assert config["name"] == "baseline-002"
    assert config["retrieval"]["top_k"] == 10


# --- failed questions from the records --------------------------------------------------------


def test_passages_follow_the_context_in_the_order_retrieved():
    entry = {
        "retrieved": [{"article_id": "a1"}, {"article_id": "a2"}],
        "context": "Passages:\n\n[1] https://x/one\nOne\nfirst text\n\n[2] https://x/two\nTwo",
    }
    passages = passages_of(entry)
    assert [(p.article_id, p.title) for p in passages] == [
        ("a1", "https://x/one"),
        ("a2", "https://x/two"),
    ]
    assert passages[0].text == "One\nfirst text"
    assert passages[1].text == "Two"


def test_passages_without_a_matching_context_keep_only_the_article_ids():
    entry = {"retrieved": [{"article_id": "a1"}, {"article_id": "a2"}], "context": None}
    assert [(p.article_id, p.text) for p in passages_of(entry)] == [("a1", ""), ("a2", "")]
    entry["context"] = "Passages:\n\n[1] https://x/one\nOne"
    assert [p.text for p in passages_of(entry)] == ["", ""]


def test_failure_source_reads_gold_articles_and_skips_unknown_questions():
    source = RecordsFailureSource(DATA)
    run = records.read_run(DATA, BASELINE_RUN)
    question_set = records.read_question_set(DATA, "golden-001")
    failing = records.failing_questions(question_set, run, "multi_article")[:2]
    found = source.failed_questions(BASELINE_RUN, [*failing, "no-such-question"])
    assert [q.question_id for q in found] == failing
    gold = dict(question_set.questions)
    assert found[0].gold_article_ids == gold[failing[0]]
    assert found[0].question == QUESTION_NOT_RECORDED


# --- the checkout that follows the branch -----------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_checkout_moves_to_the_head_of_the_branch(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "f.txt").write_text("main\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "main")
    _git(origin, "checkout", "-qb", "012-argo-s")
    (origin / "run.txt").write_text("run\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "run")
    _git(origin, "checkout", "-q", "main")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", f"file://{origin}", str(clone))

    checkout = RecordsCheckout(clone)
    head = checkout.follow("012-argo-s")
    assert (clone / "run.txt").read_text() == "run\n"
    assert head == _git(origin, "rev-parse", "012-argo-s").strip()

    (clone / "f.txt").write_text("changed\n")
    with pytest.raises(CheckoutError, match="local changes"):
        checkout.follow("012-argo-s")
    with pytest.raises(CheckoutError, match="fetch"):
        RecordsCheckout(origin).follow("no-such-branch")


# --- the yes as a label -----------------------------------------------------------------------


class Labels:
    def __init__(self, appears_after: int | None):
        self.appears_after = appears_after
        self.polls = 0
        self.ensured: list[str] = []
        self.comments: list[tuple[int, str]] = []

    def ensure_label(self, label):
        self.ensured.append(label)

    def comment(self, pull, body):
        self.comments.append((pull, body))

    def pull_labels(self, pull):
        self.polls += 1
        if self.appears_after is not None and self.polls > self.appears_after:
            return ["other", "run:argo-retrieval-top-k-20"]
        return ["other"]


REQUEST = RunRequest(
    repository="s-nahornyi-tech/WixQA-RAG",
    branch="012-argo-s",
    pull=7,
    head_sha="abc",
    label="run:argo-retrieval-top-k-20",
    config_path="evals/configs/argo-retrieval-top-k-20.json",
    baseline_config="baseline-002",
    baseline_run=BASELINE_RUN,
    parameter="retrieval.top_k",
    old_value=10,
    new_value=20,
    budget_usd=1.0,
    spent_usd=0.04,
    cap_usd=1.5,
)


def test_label_approver_says_yes_once_the_label_is_on_the_pull_request(capsys):
    labels = Labels(appears_after=2)
    slept: list[float] = []
    assert LabelApprover(labels, timeout_s=600, poll_s=20, sleep=slept.append).approve(REQUEST)
    assert labels.ensured == [REQUEST.label]
    assert labels.comments[0][0] == 7
    assert describe(REQUEST) in labels.comments[0][1]
    assert slept == [20, 20]


def test_label_approver_says_no_when_no_label_comes_in_time():
    labels = Labels(appears_after=None)
    slept: list[float] = []
    assert not LabelApprover(labels, timeout_s=60, poll_s=20, sleep=slept.append).approve(REQUEST)
    assert sum(slept) == 60


# --- the command line and the trace -----------------------------------------------------------


def test_live_needs_a_git_clone_of_wixqa_rag(tmp_path, monkeypatch, capsys):
    from argo import cli

    monkeypatch.delenv("ARGO_WIXQA_ROOT", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["goal", "--live"])
    assert "--live needs --wixqa-root" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["goal", "--live", "--wixqa-root", str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main(["goal", "--live", "--replay", "x", "--wixqa-root", str(tmp_path)])


def test_the_root_run_carries_the_summary_and_the_trace_id(root, monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    fake = FakeWixQA()
    settings = ArgoSettings()
    live = live_team(
        settings,
        SID,
        root,
        fake,
        FakeApprover(answer=False),
        optimizer_model=ScriptedOptimizerModel([("retrieval.top_k", 20)]),
        judge_model=judge_model(),
        check=records.no_check,
        checkout=FakeCheckout(fake, root),
    )
    seen: list[dict] = []
    trace: dict = {}

    def extra(final):
        seen.append(summarize(final, settings, SID, live.runner))
        return {"summary": seen[-1]}

    run_session(
        build_graph(live.team, settings),
        initial_state("Raise multi-article recall", TARGET, {}),
        SID,
        settings,
        extra_outputs=extra,
        trace_info=trace,
    )
    assert seen and seen[0]["session"] == SID
    assert trace["trace_id"]
    assert "url" not in trace  # nothing is sent without tracing


def test_wixqa_run_check_gets_no_key(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_run(command, **kwargs):
        seen.update(kwargs["env"], command=command)
        return subprocess.CompletedProcess(command, 0, stdout="run check: passed\n", stderr="")

    for name in records.SECRET_VARS:
        monkeypatch.setenv(name, "secret-value")
    monkeypatch.setenv("PATH_FOR_TEST", "kept")
    monkeypatch.setattr(records.subprocess, "run", fake_run)
    assert records.wixqa_run_check(tmp_path, "r") is None
    assert not set(records.SECRET_VARS) & set(seen)
    assert seen["PATH_FOR_TEST"] == "kept"
    assert seen["command"][0] == "uv"
    monkeypatch.setenv("ARGO_WIXQA_UV", "/opt/uv-0.11/uv")
    records.wixqa_run_check(tmp_path, "r")
    assert seen["command"][0] == "/opt/uv-0.11/uv"
