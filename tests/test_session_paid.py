"""Issue #11, paid acceptance check: the first full ARGO session on multi-article questions.

Runs only with the label acceptance:session, after the owner's yes to that label. Inside it, each
WixQA-RAG run starts only when the label run:<name> is put on the session's WixQA-RAG pull
request, by the owner or by an agent after the owner's yes to that run (owner's decisions of
2026-12-15). Without that label within 40 minutes the session ends and starts nothing more.

Spends at most the session cap of 1.50 US dollars, which the supervisor enforces: up to three
WixQA-RAG runs (0.12 each for the run of retrieval.top_k 20 on 2026-12-15), the Optimizer's
calls and the Judge's explanations. Needs OPENAI_API_KEY, ARGO_WIXQA_TOKEN, LANGSMITH_API_KEY and
ARGO_WIXQA_ROOT, a clean clone of WixQA-RAG with its environment installed.
"""

import json
import os

import pytest

from argo import cli

GOAL = (
    "Raise the share of multi-article questions with all gold articles found, "
    "without median latency above 2.5 s, within the session cap."
)


@pytest.mark.paid
@pytest.mark.session
def test_first_full_session(tmp_path, capsys):
    for name in ("OPENAI_API_KEY", "ARGO_WIXQA_TOKEN", "ARGO_WIXQA_ROOT"):
        if not os.environ.get(name):
            pytest.fail(f"{name} is not set; nothing was started")
    path = tmp_path / "session.json"

    with capsys.disabled():  # the session's lines reach the log as they happen
        code = cli.main(
            [
                GOAL,
                "--live",
                "--approve",
                "label",
                "--name",
                "multi-article",
                "--summary",
                str(path),
            ]
        )
    summary = json.loads(path.read_text())

    assert code in (0, 1)
    assert summary["decision"] in ("adopted", "rejected")
    assert summary["stop_reason"]
    assert summary["total_cost_usd"] <= summary["cost_cap_usd"]
    assert summary["wixqa_branch"] is None or summary["wixqa_branch"] != "main"
    for run in summary["wixqa_runs"]:
        assert run["run_id"], f"{run['label']} recorded no run: {run['url']}"
    if summary["best_run"]:
        assert summary["best_run"] in [r["run_id"] for r in summary["wixqa_runs"]]
    assert summary["trace"].get("url"), "the session's trace has no LangSmith link"
