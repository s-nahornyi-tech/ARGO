"""Issue #8: the Optimizer proposes exactly one WixQA-RAG config change per cycle.

The model is a scripted stand-in: no test here calls a model provider.
"""

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from argo.agents import StubJudge, StubRunner, Team
from argo.agents.optimizer import (
    ALLOWED_PARAMETERS,
    Optimizer,
    ParameterChange,
    Proposal,
    make_optimizer,
    refusal_reason,
)
from argo.costs import call_cost_usd
from argo.graph import build_graph, recursion_limit
from argo.settings import ArgoSettings
from argo.state import initial_state
from argo.wixqa.config import parse_candidate, run_name

TARGET = "multi_article_gold_found"
MODEL = "gpt-6.1-terra"

BASELINE_CONFIG = {
    "name": "baseline-002",
    "index": "wixqa-001",
    "retrieval": {"similarity": "cosine", "search": "exact", "top_k": 10},
    "reranking": {"enabled": False},
}


def proposal(*changes: tuple[str, Any]) -> Proposal:
    return Proposal(
        changes=[ParameterChange(parameter=p, value=v) for p, v in changes],
        hypothesis="Multi-article questions miss their second gold article.",
        expected_effect=f"{TARGET} rises by about 0.03.",
    )


def usage(input_tokens: int = 20_000, output_tokens: int = 2_000) -> AIMessage:
    return AIMessage(
        content="{}",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


class ScriptedModel:
    """Stand-in for a LangChain chat model: returns scripted structured outputs in order."""

    def __init__(self, replies: list[Proposal | Exception]):
        self.replies = list(replies)
        self.prompts: list[Any] = []
        self.schema: Any = None

    def with_structured_output(self, schema, *, include_raw=False, **_):
        assert include_raw, "the Optimizer needs the raw message to count the cost"
        self.schema = schema
        return self

    def invoke(self, messages, *_, **__):
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            return {"raw": usage(), "parsed": None, "parsing_error": reply}
        return {"raw": usage(), "parsed": reply, "parsing_error": None}


def state(baseline, **overrides):
    s = initial_state("Improve multi-article recall", TARGET, baseline)
    s["last_node"] = "judge"
    s["failure_sample"] = ["q-017", "q-042"]
    s["failure_explanations"] = [
        {
            "question_id": "q-017",
            "missed_article_ids": ["a-2"],
            "explanation": "Only the first of two gold articles was retrieved.",
        }
    ]
    s.update(overrides)
    return s


def optimizer(replies):
    model = ScriptedModel(replies)
    return Optimizer(model, model_name=MODEL, baseline_config=BASELINE_CONFIG), model


# --- validation of proposals -------------------------------------------------------------


def test_allowed_list_is_the_config_fields_wixqa_rag_lets_vary():
    assert set(ALLOWED_PARAMETERS) == {
        "retrieval.top_k",
        "retrieval.method",
        "reranking.enabled",
        "index",
    }


@pytest.mark.parametrize(
    "change",
    [
        ("retrieval.top_k", 20),
        ("retrieval.method", "hybrid-rrf-v1"),
        ("reranking.enabled", "ce-minilm-l6-n50"),
        ("index", "wixqa-002"),
    ],
)
def test_one_allowed_change_is_accepted(change):
    # A baseline that writes every allowed field, so each of them can be changed.
    config = {**BASELINE_CONFIG, "retrieval": {**BASELINE_CONFIG["retrieval"], "method": "dense"}}
    assert refusal_reason(proposal(change), tried=[], baseline_config=config) is None


def test_field_absent_from_the_baseline_is_refused():
    # The Runner changes only fields the baseline config has (argo.wixqa.config.apply_change).
    reason = refusal_reason(
        proposal(("retrieval.method", "hybrid-rrf-v1")), tried=[], baseline_config=BASELINE_CONFIG
    )
    assert reason is not None and "not in the baseline config" in reason


def test_prompt_offers_only_fields_the_baseline_has(baseline):
    agent, model = optimizer([proposal(("index", "wixqa-002"))])
    agent(state(baseline))
    system = str(model.prompts[0][0].content)
    assert "retrieval.top_k" in system
    assert "retrieval.method" not in system


def test_two_parameter_proposal_is_refused():
    reason = refusal_reason(
        proposal(("retrieval.top_k", 20), ("index", "wixqa-002")),
        tried=[],
        baseline_config=BASELINE_CONFIG,
    )
    assert reason is not None and "exactly one" in reason


def test_empty_proposal_is_refused():
    assert refusal_reason(proposal(), tried=[], baseline_config=BASELINE_CONFIG) is not None


@pytest.mark.parametrize(
    "change",
    [
        ("generation.temperature", 0.2),  # not on the list
        ("prompts.instructions", "Answer briefly."),  # not on the list
        ("retrieval.top_k", 0),  # out of range
        ("retrieval.top_k", 51),  # out of range
        ("retrieval.top_k", "20"),  # wrong type
        ("retrieval.top_k", True),  # a bool is not a number of passages
        ("retrieval.method", "bm25"),  # unknown method
        ("reranking.enabled", "ce-unknown"),  # unknown recipe
        ("index", "wixqa-999"),  # unknown index
    ],
)
def test_parameter_or_value_outside_the_allowed_list_is_refused(change):
    reason = refusal_reason(proposal(change), tried=[], baseline_config=BASELINE_CONFIG)
    assert reason is not None


def test_repeat_of_a_tried_candidate_is_refused():
    tried = [{"parameter": "retrieval.top_k", "value": 20}]
    reason = refusal_reason(
        proposal(("retrieval.top_k", 20)), tried=tried, baseline_config=BASELINE_CONFIG
    )
    assert reason is not None and "already tried" in reason


def test_same_parameter_with_a_new_value_is_not_a_repeat():
    tried = [{"parameter": "retrieval.top_k", "value": 20}]
    assert (
        refusal_reason(
            proposal(("retrieval.top_k", 30)), tried=tried, baseline_config=BASELINE_CONFIG
        )
        is None
    )


def test_value_equal_to_the_baseline_is_refused():
    # The baseline itself has been measured: proposing its own value changes nothing.
    reason = refusal_reason(
        proposal(("retrieval.top_k", 10)), tried=[], baseline_config=BASELINE_CONFIG
    )
    assert reason is not None and "baseline" in reason


# --- the agent ---------------------------------------------------------------------------


def test_valid_proposal_becomes_the_candidate(baseline):
    agent, model = optimizer([proposal(("retrieval.top_k", 20))])
    update = agent(state(baseline))

    assert model.schema is Proposal
    cand = update["candidate"]
    assert cand["parameter"] == "retrieval.top_k"
    assert cand["value"] == 20
    assert cand["hypothesis"] and cand["expected_effect"]
    assert parse_candidate(cand) == ("retrieval.top_k", 20)  # what the Runner reads
    assert update["active_config_path"] == f"evals/configs/{run_name('retrieval.top_k', 20)}.json"
    assert update["iteration_count"] == 1
    assert update["last_node"] == "optimizer"
    assert update["proposals"] == [
        {"parameter": "retrieval.top_k", "value": 20, "status": "accepted", "reason": ""}
    ]


def test_prompt_carries_explanations_tried_candidates_and_allowed_list(baseline):
    agent, model = optimizer([proposal(("index", "wixqa-002"))])
    tried = [{"parameter": "retrieval.top_k", "value": 20, "status": "accepted", "reason": ""}]
    agent(state(baseline, proposals=tried))
    prompt = "\n".join(str(m.content) for m in model.prompts[0])
    assert "Only the first of two gold articles was retrieved." in prompt
    assert "q-017" in prompt
    assert "retrieval.top_k = 20" in prompt  # already tried
    for parameter in ("retrieval.top_k", "reranking.enabled", "index"):
        assert parameter in prompt
    assert TARGET in prompt


def test_every_call_adds_its_cost(baseline):
    agent, _ = optimizer([proposal(("retrieval.top_k", 20))])
    update = agent(state(baseline, total_cost_spent=0.40))
    assert update["total_cost_spent"] == pytest.approx(0.40 + call_cost_usd(MODEL, usage()))
    assert update["total_cost_spent"] == pytest.approx(0.40 + 0.03)


def test_refused_proposal_counts_as_a_failed_cycle_and_still_costs(baseline):
    agent, _ = optimizer([proposal(("retrieval.top_k", 20), ("index", "wixqa-002"))])
    update = agent(state(baseline, iteration_count=1, total_cost_spent=0.10))
    assert update["candidate"] is None
    assert update["iteration_count"] == 2
    assert update["total_cost_spent"] == pytest.approx(0.13)
    assert update["proposals"][0]["status"] == "refused"
    assert update["active_config_path"] == state(baseline)["active_config_path"]


def test_prompt_carries_the_reasons_of_earlier_refusals(baseline):
    refusing, _ = optimizer([proposal(("retrieval.top_k", 20), ("index", "wixqa-002"))])
    refused = refusing(state(baseline))["proposals"]
    agent, model = optimizer([proposal(("index", "wixqa-002"))])
    agent(state(baseline, proposals=refused))
    prompt = "\n".join(str(m.content) for m in model.prompts[0])
    assert refused[0]["reason"] in prompt


def test_unparseable_reply_is_a_refused_proposal(baseline):
    agent, _ = optimizer([ValueError("not JSON")])
    update = agent(state(baseline))
    assert update["candidate"] is None
    assert update["iteration_count"] == 1
    assert update["proposals"][0]["status"] == "refused"
    assert "not JSON" in update["proposals"][0]["reason"]


def test_make_optimizer_uses_the_settings_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-key")
    agent = make_optimizer(ArgoSettings(), baseline_config=BASELINE_CONFIG)
    assert agent.model_name == "gpt-6.1-terra"
    assert agent.model.model_name == "gpt-6.1-terra"


# --- the optimizer inside the graph ------------------------------------------------------


def run_graph(team, baseline, settings):
    graph = build_graph(team, settings)
    return graph.invoke(
        initial_state("Improve multi-article recall", TARGET, baseline),
        config={"recursion_limit": recursion_limit(settings)},
    )


def team_with(baseline, replies, scripted_metrics=()):
    runner = StubRunner(cost_per_run=0.10)
    agent, _ = optimizer(replies)
    return Team(runner=runner, judge=StubJudge(scripted_metrics), optimizer=agent), runner


def test_refused_proposal_is_never_run_and_the_next_cycle_starts(baseline):
    better = {**baseline["metrics"], TARGET: 0.47}
    team, _ = team_with(
        baseline,
        [
            proposal(("retrieval.top_k", 20), ("index", "wixqa-002")),
            proposal(("index", "wixqa-002")),
        ],
        [better],
    )
    final = run_graph(team, baseline, ArgoSettings(cost_cap_usd=10))
    assert final["decision"] == "adopted"
    assert final["iteration_count"] == 2
    assert len(final["metrics_history"]) == 1  # only the valid candidate was run
    assert [p["status"] for p in final["proposals"]] == ["refused", "accepted"]


def test_refused_proposals_stop_at_the_iteration_limit(baseline):
    two = proposal(("retrieval.top_k", 20), ("index", "wixqa-002"))
    team, _ = team_with(baseline, [two, two, two])
    final = run_graph(team, baseline, ArgoSettings(cost_cap_usd=10, max_iterations=3))
    assert final["decision"] == "rejected"
    assert final["iteration_count"] == 3
    assert final["metrics_history"] == []
    assert final["latest_run_id"] == ""
    assert "iteration limit" in final["stop_reason"]


def test_a_repeat_inside_a_session_is_refused(baseline):
    same = proposal(("retrieval.top_k", 20))
    team, _ = team_with(baseline, [same, same, proposal(("index", "wixqa-002"))])
    final = run_graph(team, baseline, ArgoSettings(cost_cap_usd=10, max_iterations=3))
    assert [p["status"] for p in final["proposals"]] == ["accepted", "refused", "accepted"]
    assert len(final["metrics_history"]) == 2


def test_cost_cap_stops_a_loop_of_refused_proposals(baseline):
    # Each refused call costs 0.03; the cap leaves room for two estimated cycles only.
    two = proposal(("retrieval.top_k", 20), ("index", "wixqa-002"))
    team, _ = team_with(baseline, [two] * 10)
    settings = ArgoSettings(cost_cap_usd=0.07, est_run_cost_usd=0.03, max_iterations=10)
    final = run_graph(team, baseline, settings)
    assert final["decision"] == "rejected"
    assert final["iteration_count"] == 2
    assert final["total_cost_spent"] <= settings.cost_cap_usd
    assert final["metrics_history"] == []
    assert "cost cap" in final["stop_reason"]
