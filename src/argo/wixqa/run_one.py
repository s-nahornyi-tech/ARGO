"""One WixQA-RAG run of one candidate, outside a session: the Runner's acceptance check.

    python -m argo.wixqa.run_one --parameter retrieval.top_k --value 20 --session runner-check

It writes the config and the runs.json entry, asks the owner's yes on the terminal, adds the
label only after it, and prints the run id, cost and latency that WixQA-RAG recorded. Needs
``ARGO_WIXQA_TOKEN``. Spends at most WixQA-RAG's budget of one run, and only after the yes.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from argo.agents.runner import WixQARunner
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.approval import Approver, ConsoleApprover
from argo.wixqa.github import GitHubWixQA, WixQARepo


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(
    argv: list[str] | None = None,
    repo: WixQARepo | None = None,
    approver: Approver | None = None,
) -> int:
    p = argparse.ArgumentParser(prog="python -m argo.wixqa.run_one", description=__doc__)
    p.add_argument("--parameter", required=True, help="dotted path, e.g. retrieval.top_k")
    p.add_argument("--value", required=True, type=_value, help="JSON value, e.g. 20 or true")
    p.add_argument("--session", default="runner-check", help="name of the WixQA-RAG branch")
    p.add_argument("--repository", default="s-nahornyi-tech/WixQA-RAG")
    args = p.parse_args(argv)

    repo = repo or GitHubWixQA(args.repository)
    runner = WixQARunner(
        repo, approver or ConsoleApprover(), ArgoSettings(), args.session, args.repository
    )
    state = initial_state(f"one run of {args.parameter}", "multi_article_gold_found", {})
    state["candidate"] = {"parameter": args.parameter, "value": args.value}
    update = runner(state)
    for m in update.get("messages", []):
        print(m.content)
    if update["run_failure"]:
        return 1
    print(
        f"run {update['latest_run_id']}: cost ${update['latest_run_cost_usd']:.4f}, "
        f"median latency {update['latest_run_latency_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
