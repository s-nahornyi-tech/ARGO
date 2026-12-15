"""Command line entry point: ``python -m argo "your hypothesis"``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from argo import records
from argo.agents import Team, stub_team
from argo.agents.judge import RecordsJudge
from argo.agents.replay import RecordedRunner
from argo.agents.stubs import StubOptimizer
from argo.graph import build_graph
from argo.session import run_session, session_id
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.approval import Approver, ConsoleApprover, LabelApprover
from argo.wixqa.github import GitHubWixQA

# A trimmed copy of WixQA-RAG's records (tests/data/wixqa/README.md): the baseline of the stub team
# when no WixQA-RAG checkout is given.
STUB_RECORDS = Path("tests/data/wixqa")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="argo", description=__doc__)
    p.add_argument("hypothesis", help="goal in plain language")
    p.add_argument("--target-metric", default="multi_article_gold_found")
    p.add_argument("--cost-cap", type=float, default=1.50)
    p.add_argument("--max-iterations", type=int, default=3)
    p.add_argument("--max-latency", type=float, default=2.5)
    p.add_argument(
        "--wixqa-root",
        type=Path,
        default=os.environ.get("ARGO_WIXQA_ROOT") or None,
        help="WixQA-RAG checkout whose records the Judge reads (default: $ARGO_WIXQA_ROOT); "
        f"without --replay the stub team reads only its baseline, by default from {STUB_RECORDS}",
    )
    p.add_argument(
        "--replay",
        action="append",
        metavar="RUN_ID",
        help="judge this recorded WixQA-RAG run instead of starting one (repeatable)",
    )
    p.add_argument(
        "--name",
        help="short name of the session id (default: the target metric)",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="the real team: the Optimizer and the Judge call their models and the Runner starts "
        "WixQA-RAG runs, each only after a yes for it. Needs OPENAI_API_KEY, ARGO_WIXQA_TOKEN "
        "and --wixqa-root, a clean git clone of WixQA-RAG that the session moves to its branch",
    )
    p.add_argument(
        "--approve",
        choices=("console", "label"),
        default="console",
        help="how a live run gets its yes: typed on this terminal, or the label run:<name> put "
        "on WixQA-RAG's pull request by the owner or by an agent after the owner's yes",
    )
    p.add_argument(
        "--approval-timeout",
        type=float,
        default=40.0,
        metavar="MINUTES",
        help="with --approve label: how long to wait for the label before it counts as a no",
    )
    p.add_argument("--summary", type=Path, help="write the session's output as JSON here")
    args = p.parse_args(argv)

    settings = ArgoSettings(
        cost_cap_usd=args.cost_cap,
        max_iterations=args.max_iterations,
        max_latency_s=args.max_latency,
    )
    if args.live:
        if args.replay:
            p.error("--live and --replay exclude each other")
        if args.wixqa_root is None or not (Path(args.wixqa_root) / ".git").exists():
            p.error("--live needs --wixqa-root (or ARGO_WIXQA_ROOT), a git clone of WixQA-RAG")
        return _live(args, settings)
    if args.replay:
        # No Runner starts WixQA-RAG runs yet: the Judge reads recorded ones.
        if args.wixqa_root is None:
            p.error("--replay needs --wixqa-root or ARGO_WIXQA_ROOT")
        if not (args.wixqa_root / "evals").is_dir():
            p.error(f"not a WixQA-RAG checkout: {args.wixqa_root} has no evals/")
        team = Team(
            runner=RecordedRunner(args.replay),
            judge=RecordsJudge(args.wixqa_root, check=records.wixqa_run_check),
            optimizer=StubOptimizer(),
        )
        baseline: dict = {}  # the Judge reads it from evals/baseline.json
    else:
        root = args.wixqa_root or STUB_RECORDS
        if not (root / "evals").is_dir():
            p.error(f"no WixQA-RAG records at {root} (run from the repo root or pass --wixqa-root)")
        try:
            # The stub team decides nothing on these records, so no run check is needed.
            baseline = records.read_baseline(root, args.target_metric, check=records.no_check)
        except records.RecordsError as error:
            p.error(str(error))
        team = stub_team()
    sid = session_id(args.name or args.target_metric)
    print(f"session {sid}")
    graph = build_graph(team, settings)
    final = run_session(
        graph, initial_state(args.hypothesis, args.target_metric, baseline), sid, settings
    )
    for m in final["messages"]:
        print(f"[{getattr(m, 'name', None) or m.type}] {m.content}")
    print(f"\nspent ${final['total_cost_spent']:.2f}, iterations {final['iteration_count']}")
    return 0 if final["decision"] == "adopted" else 1


def _live(args: argparse.Namespace, settings: ArgoSettings) -> int:
    from argo.live import live_team, summarize

    sid = session_id(args.name or args.target_metric)
    print(f"session {sid}", flush=True)
    repo = GitHubWixQA()
    approver: Approver = (
        LabelApprover(repo, timeout_s=args.approval_timeout * 60)
        if args.approve == "label"
        else ConsoleApprover()
    )
    root = Path(args.wixqa_root)
    live = live_team(settings, sid, root, repo, approver)
    state = initial_state(args.hypothesis, args.target_metric, {})
    trace: dict = {}

    def summary_of(final):
        return summarize(final, settings, sid, live.runner)

    final = run_session(
        build_graph(live.team, settings),
        state,
        sid,
        settings,
        extra_outputs=lambda final: {"summary": summary_of(final)},
        trace_info=trace,
    )
    for m in final["messages"]:
        print(f"[{getattr(m, 'name', None) or m.type}] {m.content}")
    summary = summary_of(final) | {"trace": trace}
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(f"\nsession output:\n{text}")
    if args.summary:
        args.summary.write_text(text + "\n")
    return 0 if final["decision"] == "adopted" else 1
