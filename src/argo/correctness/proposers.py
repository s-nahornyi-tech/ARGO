"""The two proposers: the Optimizer's model and a random draw, on the same closed list."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from argo.correctness.catalog import BY_ID, CATALOG, refusal
from argo.costs import call_cost_usd, max_call_cost_usd
from argo.state import EvaluationState, ProposalRecord

MAX_OUTPUT_TOKENS = 4_000
SCHEMA_CHARS = 4_000


class Choice(BaseModel):
    """The Optimizer's structured output."""

    option_id: str = Field(description="The id of one option of the list.")
    causes: list[
        Literal["article_not_found", "needless_refusal", "incomplete", "contradicts_reference"]
    ] = Field(description="The causes of wrong answers this change is aimed at. At least one.")
    hypothesis: str = Field(description="Why this change should fix answers with these causes.")
    expected_effect: str = Field(description="Expected change in correct answers of 200.")


SYSTEM_PROMPT = """\
You raise the number of correct answers of WixQA-RAG, a RAG pipeline over the Wix help center.
You choose the next experiment from a closed list. Each option changes one parameter of the
baseline config. A repeat of the same config moves the count by up to about 9 of 200, so prefer
the option whose effect should be large.

Options:
{options}

Return the id of one option that has not been tried, the causes of wrong answers it is aimed at,
a hypothesis tied to those causes, and the expected effect."""


def tried_options(state: EvaluationState) -> list[str]:
    return [p["option_id"] for p in state["proposals"] if p["status"] == "accepted"]


def _prompt(state: EvaluationState) -> list[SystemMessage | HumanMessage]:
    baseline = state["current_baseline"]
    analysis = baseline.get("error_analysis") or {}
    lines = [
        f"Goal: {state['hypothesis']}",
        f"Baseline {baseline.get('run_id')}.",
        f"Correct answers in the judged runs of its config: {baseline.get('correct_runs')}.",
        f"Causes of its wrong answers: {analysis.get('counts')}",
        "What was wrong, one line per rejected answer:",
        *(f"- {w['cause']}: {w['note']}" for w in analysis.get("wrong", []) if w["note"]),
        "",
        "Tried in this session:",
    ]
    by_path = {run["config_path"]: run for run in state["metrics_history"]}
    for proposal in state["proposals"]:
        option = proposal.get("option_id", "")
        if proposal["status"] == "refused":
            lines.append(f"- {option}: refused, {proposal['reason']}")
            continue
        run = by_path.get(f"evals/configs/{BY_ID[option].run_name}.json")
        if run is None:
            lines.append(f"- {option}: no judged run")
            continue
        m = run["metrics"]
        lines.append(
            f"- {option}: {m['all_correct']:g} correct ({m['single_article_correct']:g} "
            f"single-article, {m['multi_article_correct']:g} multi-article), "
            f"{m['no_answer']:g} refusals, causes {run.get('causes') or 'not analysed'}"
        )
    if not state["proposals"]:
        lines.append("- nothing yet")
    options = "\n".join(f"- {o.id}: {o.summary}" for o in CATALOG)
    return [
        SystemMessage(content=SYSTEM_PROMPT.format(options=options)),
        HumanMessage(content="\n".join(lines)),
    ]


def proposal_update(
    state: EvaluationState,
    option_id: str,
    causes: list[str],
    hypothesis: str,
    reason: str | None,
    cost: float,
) -> dict[str, Any]:
    """The state after a proposal; a refused one uses up the attempt and is never run."""
    cycle = state["iteration_count"] + 1
    option = BY_ID.get(option_id)
    record = ProposalRecord(
        parameter=option.parameter if option else "",
        value=option.value if option else None,
        status="refused" if reason else "accepted",
        reason=reason or "",
        option_id=option_id,
        causes=causes,
        hypothesis=hypothesis,
    )
    update: dict[str, Any] = {
        "iteration_count": cycle,
        "total_cost_spent": state["total_cost_spent"] + cost,
        "last_node": "optimizer",
        "proposals": [record],
    }
    if reason or option is None:
        note = f"Attempt {cycle}: refused, {reason} (${cost:.4f})."
        update["candidate"] = None
    else:
        note = f"Attempt {cycle}: {option_id}, aimed at {', '.join(causes) or 'nothing'}. "
        note += f"{hypothesis} (${cost:.4f})"
        update["candidate"] = {
            "parameter": option.parameter,
            "value": option.value,
            "name": option.run_name,
        }
        update["active_config_path"] = f"evals/configs/{option.run_name}.json"
    update["messages"] = [AIMessage(content=note, name="optimizer")]
    return update


def choice_refusal(
    choice: Choice, tried: list[str], counts: Mapping[str, int] | None = None
) -> str | None:
    """Why the model's choice may not be run, or None when it may."""
    reason = refusal(choice.option_id, tried)
    if reason:
        return reason
    if not choice.causes:
        return "the proposal names no cause of wrong answers"
    absent = [c for c in choice.causes if counts is not None and not counts.get(c)]
    if absent:
        return f"no wrong answer of the baseline has the cause {', '.join(absent)}"
    return None


class ModelProposer:
    """Asks the Optimizer's model for one option per attempt; plain code checks the answer."""

    def __init__(self, model: Any, model_name: str, cost_cap_usd: float):
        self.model_name = model_name
        self.cost_cap_usd = cost_cap_usd
        self._structured = model.with_structured_output(Choice, include_raw=True)

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        prompt = _prompt(state)
        chars = sum(len(str(m.content)) for m in prompt) + SCHEMA_CHARS
        worst = max_call_cost_usd(self.model_name, chars, MAX_OUTPUT_TOKENS)
        if state["total_cost_spent"] + worst > self.cost_cap_usd:
            return proposal_update(
                state, "", [], "", "the cost cap does not cover another proposal", 0.0
            )
        reply = self._structured.invoke(prompt)
        cost = call_cost_usd(self.model_name, reply["raw"])
        choice: Choice | None = reply.get("parsed")
        if choice is None:
            return proposal_update(
                state, "", [], "", "the reply could not be read as a proposal", cost
            )
        analysis = state["current_baseline"].get("error_analysis") or {}
        reason = choice_refusal(choice, tried_options(state), analysis.get("counts"))
        return proposal_update(
            state, choice.option_id, list(choice.causes), choice.hypothesis, reason, cost
        )


class RandomProposer:
    """Draws options without repeats. The order is fixed by the seed before the first run."""

    def __init__(self, seed: int):
        ids = [option.id for option in CATALOG]
        self.order = random.Random(seed).sample(ids, len(ids))

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        option_id = self.order[state["iteration_count"]]
        return proposal_update(state, option_id, [], "Random draw.", None, 0.0)
