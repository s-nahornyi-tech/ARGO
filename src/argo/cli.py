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
from argo.graph import build_graph, recursion_limit
from argo.settings import ArgoSettings
from argo.state import initial_state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="argo", description=__doc__)
    p.add_argument("hypothesis", help="goal in plain language")
    p.add_argument("--target-metric", default="multi_article_gold_found")
    p.add_argument("--baseline", type=Path, default=Path("examples/baseline.example.json"))
    p.add_argument("--cost-cap", type=float, default=1.50)
    p.add_argument("--max-iterations", type=int, default=3)
    p.add_argument("--max-latency", type=float, default=2.5)
    p.add_argument(
        "--wixqa-root",
        type=Path,
        default=os.environ.get("ARGO_WIXQA_ROOT") or None,
        help="WixQA-RAG checkout whose records the Judge reads (default: $ARGO_WIXQA_ROOT); "
        "without it the stub team runs on --baseline",
    )
    p.add_argument(
        "--replay",
        action="append",
        metavar="RUN_ID",
        help="judge this recorded WixQA-RAG run instead of starting one (repeatable)",
    )
    p.add_argument(
        "--no-run-check",
        action="store_true",
        help="skip WixQA-RAG's run check, for a copy of the records it cannot read",
    )
    args = p.parse_args(argv)

    settings = ArgoSettings(
        cost_cap_usd=args.cost_cap,
        max_iterations=args.max_iterations,
        max_latency_s=args.max_latency,
    )
    if args.wixqa_root is not None:
        if not (args.wixqa_root / "evals").is_dir():
            p.error(f"not a WixQA-RAG checkout: {args.wixqa_root} has no evals/")
        if not args.replay:
            p.error("--wixqa-root needs --replay: no Runner starts WixQA-RAG runs yet")
        check = None if args.no_run_check else records.wixqa_run_check
        team = Team(
            runner=RecordedRunner(args.replay),
            judge=RecordsJudge(args.wixqa_root, check=check),
            optimizer=StubOptimizer(),
        )
        baseline: dict = {}  # the Judge reads it from evals/baseline.json
    else:
        if args.replay:
            p.error("--replay needs --wixqa-root or ARGO_WIXQA_ROOT")
        if not args.baseline.is_file():
            p.error(
                f"baseline file not found: {args.baseline} "
                "(run from the repo root or pass --baseline)"
            )
        baseline = json.loads(args.baseline.read_text())
        team = stub_team()
    graph = build_graph(team, settings)
    final = graph.invoke(
        initial_state(args.hypothesis, args.target_metric, baseline),
        config={
            "recursion_limit": recursion_limit(settings),
            "run_name": "argo-optimization",
            "tags": ["argo", args.target_metric],
        },
    )
    for m in final["messages"]:
        print(f"[{getattr(m, 'name', None) or m.type}] {m.content}")
    print(f"\nspent ${final['total_cost_spent']:.2f}, iterations {final['iteration_count']}")
    return 0 if final["decision"] == "adopted" else 1
