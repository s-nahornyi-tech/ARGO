"""Session ids and LangSmith tracing of one session.

A session id names one invocation of the graph: its start time in UTC, a hyphen and a short name,
for example ``20261219T101500Z-multi-article``. It is the form that ``Run:`` takes in a pull
request (``PROJECT.md``, "Pull requests"), so a verdict can name the session that justifies it.

The id is the name of the session's root run in LangSmith. The graph runs inside it, so the trace
shows every supervisor decision and every agent step. The root run carries the tags
``target:<metric>`` and, once the supervisor has finished, ``verdict:<decision>``
(``verdict:error`` when the session ends in an exception).

Where traces go comes from the environment, as ``.env.example`` sets it: the EU endpoint and the
LangSmith agent ``LANGSMITH_AGENT_ID`` in ``LANGSMITH_AGENT_ENVIRONMENT``.

Nothing is sent unless ``LANGSMITH_TRACING`` (or the older ``LANGCHAIN_TRACING_V2``) is ``true``.
CI sets neither.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from langsmith import Client
from langsmith.run_helpers import trace, tracing_context
from langsmith.run_trees import get_cached_client

from argo.graph import recursion_limit
from argo.settings import ArgoSettings
from argo.state import EvaluationState

LONGEST_NAME = 40
TRACING_VARS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")


def _short_name(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", name.lower())
    short = "-".join(words)[:LONGEST_NAME].strip("-")
    return short or "session"


def session_id(name: str, now: datetime | None = None) -> str:
    """The id of a session that starts at ``now`` (default: the current time)."""
    if now is None:
        now = datetime.now(UTC)
    elif now.tzinfo is None:
        raise ValueError("session_id needs a time with a time zone")
    return f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{_short_name(name)}"


def tracing_enabled() -> bool:
    """True when the environment turns LangSmith tracing on."""
    return any(os.environ.get(var, "").strip().lower() == "true" for var in TRACING_VARS)


def session_config(sid: str, target_metric: str, settings: ArgoSettings) -> dict[str, Any]:
    """The config the graph is invoked with."""
    return {
        "recursion_limit": recursion_limit(settings),
        "run_name": sid,
        "tags": ["argo", f"target:{target_metric}"],
        "metadata": {"session_id": sid},
    }


def run_session(
    graph: Any,
    state: EvaluationState,
    sid: str,
    settings: ArgoSettings,
    client: Client | None = None,
    extra_outputs: Callable[[EvaluationState], dict[str, Any]] | None = None,
    trace_info: dict[str, Any] | None = None,
) -> EvaluationState:
    """Invoke the graph as the session ``sid``, traced in LangSmith when tracing is on.

    ``client`` replaces the default LangSmith client; tests pass a mock. ``extra_outputs`` adds
    to the root run's outputs (the live session's summary). ``trace_info``, when given, receives
    the root run's ``trace_id`` and, when tracing is on and LangSmith answers, its ``url``.
    """
    config = session_config(sid, state["target_metric"], settings)
    enabled = tracing_enabled()
    try:
        with (
            tracing_context(enabled=enabled, client=client),
            trace(
                sid,
                inputs={"hypothesis": state["hypothesis"], "target_metric": state["target_metric"]},
                tags=list(config["tags"]),
                metadata=dict(config["metadata"]),
                client=client,
            ) as root,
        ):
            try:
                final = graph.invoke(state, config=config)
            except BaseException:
                root.add_tags(["verdict:error"])
                raise
            decision = final.get("decision") or "none"
            root.add_tags([f"verdict:{decision}"])
            outputs = {
                "decision": decision,
                "stop_reason": final.get("stop_reason", ""),
                "best_run": (final.get("best_run") or {}).get("run_id"),
                "total_cost_spent": final.get("total_cost_spent"),
                "iteration_count": final.get("iteration_count"),
            }
            if extra_outputs is not None:
                outputs.update(extra_outputs(final))
            root.end(outputs=outputs)
            if trace_info is not None:
                trace_info["trace_id"] = str(root.trace_id)
    finally:
        if enabled:
            # Tracing exports in the background; a short CLI process would lose the last runs.
            (client or get_cached_client()).flush()
    if enabled and trace_info is not None:
        try:
            trace_info["url"] = root.get_url()
        except Exception as error:  # noqa: BLE001 - only the link is lost; the trace is sent
            trace_info["url_error"] = str(error)
    return final
