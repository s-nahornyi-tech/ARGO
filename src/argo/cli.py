"""Command line entry point: ``python -m argo "your hypothesis"``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from argo.agents import stub_team
from argo.graph import build_graph
from argo.session import run_session, session_id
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
        "--name",
        help="short name of the session id (default: the target metric)",
    )
    args = p.parse_args(argv)

    settings = ArgoSettings(
        cost_cap_usd=args.cost_cap,
        max_iterations=args.max_iterations,
        max_latency_s=args.max_latency,
    )
    if not args.baseline.is_file():
        p.error(
            f"baseline file not found: {args.baseline} (run from the repo root or pass --baseline)"
        )
    baseline = json.loads(args.baseline.read_text())
    sid = session_id(args.name or args.target_metric)
    print(f"session {sid}")
    graph = build_graph(stub_team(), settings)
    final = run_session(
        graph, initial_state(args.hypothesis, args.target_metric, baseline), sid, settings
    )
    for m in final["messages"]:
        print(f"[{getattr(m, 'name', None) or m.type}] {m.content}")
    print(f"\nspent ${final['total_cost_spent']:.2f}, iterations {final['iteration_count']}")
    return 0 if final["decision"] == "adopted" else 1
