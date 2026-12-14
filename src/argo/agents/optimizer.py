"""Optimizer: reads the Judge's failure explanations and proposes one config change.

The model (``ArgoSettings.optimizer_model``, gpt-6.1-terra) only proposes. Whether a proposal
is run is decided here, in plain code: it must change exactly one parameter on the allowed
list, to an allowed value that differs from the baseline, and must not repeat a candidate
already tried in the session (PROJECT.md, invariants 3 and 4; owner's decision on issue #5).
A refused proposal is counted as a failed cycle and is never run.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from argo.costs import call_cost_usd
from argo.settings import ArgoSettings
from argo.state import EvaluationState, ProposalRecord
from argo.wixqa.config import run_name

# The fields of a WixQA-RAG pipeline config that a candidate may change, with the values
# WixQA-RAG accepts for them today (src/wixqa_rag/pipelineconfig.py, the recipes under
# evals/rerankers/ and the indexes under evals/indexes/). Every other field of a config is
# fixed by WixQA-RAG or is not a retrieval setting.
TOP_K_RANGE = (1, 50)
METHODS = ("dense", "hybrid-rrf-v1")  # "dense" is the method of a config without the field
RERANKERS = (False, "ce-minilm-l6-n50")
INDEXES = ("wixqa-001", "wixqa-002")


def _is_top_k(value: object) -> bool:
    low, high = TOP_K_RANGE
    return type(value) is int and low <= value <= high


def _one_of(choices: tuple[Any, ...]) -> Callable[[object], bool]:
    return lambda value: any(type(value) is type(c) and value == c for c in choices)


ALLOWED_PARAMETERS: dict[str, tuple[Callable[[object], bool], str]] = {
    "retrieval.top_k": (_is_top_k, f"a whole number from {TOP_K_RANGE[0]} to {TOP_K_RANGE[1]}"),
    "retrieval.method": (_one_of(METHODS), " or ".join(json.dumps(m) for m in METHODS)),
    "reranking.enabled": (_one_of(RERANKERS), " or ".join(json.dumps(r) for r in RERANKERS)),
    "index": (_one_of(INDEXES), " or ".join(json.dumps(i) for i in INDEXES)),
}

_ABSENT = object()  # a field the baseline config does not write


class ParameterChange(BaseModel):
    parameter: str = Field(description="Dotted path of the field in the WixQA-RAG config.")
    value: int | float | bool | str = Field(description="The new value of that field.")


class Proposal(BaseModel):
    """The Optimizer's structured output: the change, and the reasoning behind it."""

    changes: list[ParameterChange] = Field(
        description="The config change. Exactly one entry: a candidate changes one parameter."
    )
    hypothesis: str = Field(description="Why this change should fix the failing questions.")
    expected_effect: str = Field(
        description="The expected effect on the target metric, with a direction and a size."
    )


def _key(value: Any) -> str:
    return json.dumps(value)


def baseline_value(config: Mapping[str, Any], parameter: str) -> Any:
    node: Any = config
    for part in parameter.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _ABSENT
        node = node[part]
    return node


def refusal_reason(
    proposal: Proposal,
    tried: Iterable[Mapping[str, Any]],
    baseline_config: Mapping[str, Any] | None = None,
) -> str | None:
    """Why a proposal may not be run, or None when it may."""
    if len(proposal.changes) != 1:
        return f"a candidate changes exactly one parameter; the proposal changes {len(proposal.changes)}"
    change = proposal.changes[0]
    if change.parameter not in ALLOWED_PARAMETERS:
        return (
            f"parameter {change.parameter!r} is not on the allowed list "
            f"({', '.join(ALLOWED_PARAMETERS)})"
        )
    valid, expected = ALLOWED_PARAMETERS[change.parameter]
    if not valid(change.value):
        return f"{change.parameter} = {_key(change.value)} is not allowed; expected {expected}"
    if baseline_config is not None:
        current = baseline_value(baseline_config, change.parameter)
        if current is _ABSENT:
            # The Runner changes only fields the baseline writes (argo.wixqa.config.apply_change).
            return f"{change.parameter} is not in the baseline config, so it cannot be changed"
        if _key(current) == _key(change.value):
            return f"{change.parameter} = {_key(change.value)} is the baseline's own value"
    for t in tried:
        if t["parameter"] == change.parameter and _key(t["value"]) == _key(change.value):
            return f"{change.parameter} = {_key(change.value)} was already tried in this session"
    return None


SYSTEM_PROMPT = """\
You improve the retrieval of WixQA-RAG, a RAG pipeline over the Wix help center, by
proposing the next experiment. An experiment changes exactly one parameter of the pipeline
config and is measured against the baseline run, on the target metric and its breakdowns.

Return exactly one change. Allowed parameters and values:
{allowed}

Never propose a change that has already been tried, or the baseline's own value.
State a hypothesis tied to the failure explanations, and the expected effect on the target
metric with a direction and an approximate size."""


def _prompt(state: EvaluationState, baseline_config: Mapping[str, Any] | None) -> list[Any]:
    allowed = []
    for parameter, (_, expected) in ALLOWED_PARAMETERS.items():
        line = f"- {parameter}: {expected}"
        if baseline_config is not None:
            current = baseline_value(baseline_config, parameter)
            if current is _ABSENT:
                continue  # the Runner could not apply it
            line += f" (baseline: {_key(current)})"
        allowed.append(line)

    target = state["target_metric"]
    metrics = state["current_baseline"].get("metrics", {})
    explanations = state.get("failure_explanations") or []
    if explanations:
        failures = "\n".join(
            f"- {e['question_id']} (missed: {', '.join(e.get('missed_article_ids', [])) or '-'}):"
            f" {e['explanation']}"
            for e in explanations
        )
    else:
        failures = "No explanations. Failing question ids: " + (
            ", ".join(state["failure_sample"]) or "none"
        )
    tried = [p for p in state.get("proposals", []) if p["status"] == "accepted"]
    tried_text = "\n".join(f"- {p['parameter']} = {_key(p['value'])}" for p in tried) or "- none"
    rejected = [m.content for m in state["messages"] if getattr(m, "name", None) == "supervisor"][
        -1:
    ]

    user = (
        f"Goal: {state['hypothesis']}\n"
        f"Target metric: {target} (baseline {metrics.get(target)})\n"
        f"Baseline metrics: {json.dumps(metrics)}\n\n"
        f"Failure explanations:\n{failures}\n\n"
        f"Already tried in this session:\n{tried_text}\n"
    )
    refused = [p for p in state.get("proposals", []) if p["status"] == "refused"]
    if refused:
        user += (
            "\nRefused earlier in this session (each cost a cycle):\n"
            + "\n".join(f"- {p['reason']}" for p in refused)
            + "\n"
        )
    if rejected:
        user += f"\nSupervisor's last note: {rejected[0]}\n"
    return [SystemMessage(SYSTEM_PROMPT.format(allowed="\n".join(allowed))), HumanMessage(user)]


class Optimizer:
    """Calls the model once per cycle and turns a valid proposal into the next candidate."""

    def __init__(
        self,
        model: Any,
        model_name: str,
        baseline_config: Mapping[str, Any] | None = None,
    ):
        self.model = model
        self.model_name = model_name
        self.baseline_config = baseline_config
        self._structured = model.with_structured_output(Proposal, include_raw=True)

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        reply = self._structured.invoke(_prompt(state, self.baseline_config))
        raw: AIMessage = reply["raw"]
        cost = call_cost_usd(self.model_name, raw)
        iteration = state["iteration_count"] + 1
        update: dict[str, Any] = {
            "iteration_count": iteration,
            "total_cost_spent": state["total_cost_spent"] + cost,
            "last_node": "optimizer",
        }

        proposal: Proposal | None = reply.get("parsed")
        if proposal is None:
            error = reply.get("parsing_error")
            reason = f"the reply could not be read as a proposal: {error}"
            return update | self._refused(state, iteration, "", None, reason, cost)

        tried = [p for p in state.get("proposals", []) if p["status"] == "accepted"]
        reason = refusal_reason(proposal, tried, self.baseline_config)
        change = proposal.changes[0] if proposal.changes else None
        if reason is not None:
            parameter = change.parameter if change and len(proposal.changes) == 1 else ""
            value = (
                change.value
                if change and len(proposal.changes) == 1
                else [c.model_dump() for c in proposal.changes]
            )
            return update | self._refused(state, iteration, parameter, value, reason, cost)

        assert change is not None
        name = run_name(change.parameter, change.value)
        candidate = {  # the shape the Runner reads (argo.wixqa.config.parse_candidate)
            "parameter": change.parameter,
            "value": change.value,
            "hypothesis": proposal.hypothesis,
            "expected_effect": proposal.expected_effect,
        }
        record = ProposalRecord(
            parameter=change.parameter, value=change.value, status="accepted", reason=""
        )
        return update | {
            "candidate": candidate,
            "active_config_path": f"evals/configs/{name}.json",
            "proposals": [record],
            "messages": [
                AIMessage(
                    content=f"Cycle {iteration}: propose {change.parameter} = "
                    f"{_key(change.value)}. Hypothesis: {proposal.hypothesis} "
                    f"Expected: {proposal.expected_effect} (${cost:.4f})",
                    name="optimizer",
                )
            ],
        }

    @staticmethod
    def _refused(
        state: EvaluationState, iteration: int, parameter: str, value: Any, reason: str, cost: float
    ) -> dict[str, Any]:
        record = ProposalRecord(parameter=parameter, value=value, status="refused", reason=reason)
        return {
            "candidate": None,
            "active_config_path": state["active_config_path"],  # nothing new to run
            "proposals": [record],
            "messages": [
                AIMessage(
                    content=f"Cycle {iteration} failed: proposal refused, {reason} (${cost:.4f}).",
                    name="optimizer",
                )
            ],
        }


def make_optimizer(
    settings: ArgoSettings, baseline_config: Mapping[str, Any] | None = None
) -> Optimizer:
    """The production Optimizer on ``settings.optimizer_model`` through langchain-openai.

    Reads OPENAI_API_KEY from the environment.
    """
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model=settings.optimizer_model)
    return Optimizer(model, model_name=settings.optimizer_model, baseline_config=baseline_config)
