"""Issue #7: the Judge explains why questions failed, with an injected model.

Every test here uses a scripted stand-in for the model, so nothing is spent.
"""

from collections.abc import Sequence

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from argo.agents import StubJudge
from argo.agents.explain import (
    MAX_PASSAGE_CHARS,
    ExplainError,
    ExplainingJudge,
    FailedQuestion,
    FailureExplainer,
    RetrievedPassage,
    make_judge_model,
)
from argo.costs import PRICES_USD_PER_MILLION, call_cost_usd
from argo.settings import ArgoSettings
from argo.state import RunEvaluation, initial_state

TARGET = "multi_article_gold_found"
MODEL = "gpt-6-luna"


def reply(text: str, tokens_in: int = 1_000, tokens_out: int = 100) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    )


class ScriptedModel:
    """A stand-in model: replies in order and keeps the prompts it was given."""

    def __init__(self, replies: Sequence[AIMessage]):
        self.model = GenericFakeChatModel(messages=iter(list(replies)))
        self.prompts: list = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return self.model.invoke(messages)


def scripted(replies: Sequence[AIMessage]) -> ScriptedModel:
    return ScriptedModel(replies)


def question(qid: str, gold: Sequence[str], retrieved: Sequence[str]) -> FailedQuestion:
    return FailedQuestion(
        question_id=qid,
        question=f"How do I do the thing of {qid}?",
        gold_article_ids=tuple(gold),
        retrieved=tuple(
            RetrievedPassage(article_id=a, title=f"Title of {a}", text=f"Text about {a}.")
            for a in retrieved
        ),
    )


class RecordingSource:
    def __init__(self):
        self.calls: list[tuple[str, list[str]]] = []

    def failed_questions(self, run_id: str, question_ids: Sequence[str]) -> list[FailedQuestion]:
        self.calls.append((run_id, list(question_ids)))
        return [
            question(q, gold=[f"{q}-a1", f"{q}-a2"], retrieved=[f"{q}-a1", "x"])
            for q in question_ids
        ]


# --- cost and settings -----------------------------------------------------------------


def test_cost_comes_from_token_usage_and_the_judge_price():
    assert PRICES_USD_PER_MILLION[MODEL] == (0.10, 0.50)
    cost = call_cost_usd(MODEL, reply("x", 20_000, 2_000))
    assert cost == pytest.approx(20_000 * 0.10 / 1e6 + 2_000 * 0.50 / 1e6)


def test_cost_of_unknown_model_or_missing_usage_is_an_error():
    with pytest.raises(ValueError):
        call_cost_usd("no-such-model", reply("x"))
    with pytest.raises(ValueError):
        call_cost_usd(MODEL, AIMessage(content="x"))


def test_settings_carry_the_judge_model_and_question_limit():
    s = ArgoSettings()
    assert s.judge_model == MODEL
    assert s.judge_explain_max_questions == 5
    assert s.judge_explain_max_output_tokens == 300


def test_real_model_bounds_the_output_of_each_call(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-key")
    s = ArgoSettings()
    model = make_judge_model(s)
    assert model.model_name == MODEL
    assert model.max_tokens == s.judge_explain_max_output_tokens


def test_settings_reject_negative_question_limit():
    with pytest.raises(ValueError):
        ArgoSettings(judge_explain_max_questions=-1)
    with pytest.raises(ValueError):
        ArgoSettings(judge_explain_max_output_tokens=0)


# --- explainer --------------------------------------------------------------------------


def test_explains_each_question_and_sums_cost():
    model = scripted(
        [
            reply("Missed a2: passages were about billing.", 1_000, 100),
            reply("Missed b2: passages were about domains.", 3_000, 200),
        ]
    )
    explainer = FailureExplainer(model, MODEL, max_questions=5)
    result = explainer.explain(
        [question("q-1", ["a1", "a2"], ["a1", "x"]), question("q-2", ["b1", "b2"], ["b1"])]
    )

    assert [e["question_id"] for e in result.explanations] == ["q-1", "q-2"]
    assert result.explanations[0]["explanation"] == "Missed a2: passages were about billing."
    assert result.input_tokens == 4_000
    assert result.output_tokens == 300
    assert result.cost_usd == pytest.approx(4_000 * 0.10 / 1e6 + 300 * 0.50 / 1e6)
    assert result.skipped_question_ids == []


def test_missed_articles_are_computed_without_the_model():
    model = scripted([reply("why")])
    result = FailureExplainer(model, MODEL, max_questions=5).explain(
        [question("q-1", ["a1", "a2", "a3"], ["a2", "z"])]
    )
    assert result.explanations[0]["missed_article_ids"] == ["a1", "a3"]


def test_prompt_names_question_gold_articles_and_retrieved_passages():
    model = scripted([reply("why")])
    FailureExplainer(model, MODEL, max_questions=5).explain([question("q-9", ["g1", "g2"], ["r1"])])
    prompt = "\n".join(str(m.content) for m in model.prompts[0])
    for needle in (
        "How do I do the thing of q-9?",
        "g1",
        "g2",
        "r1",
        "Title of r1",
        "Text about r1.",
    ):
        assert needle in prompt


def test_at_most_n_questions_are_sent_to_the_model():
    model = scripted([reply("one"), reply("two")])
    result = FailureExplainer(model, MODEL, max_questions=2).explain(
        [question(f"q-{i}", ["a"], []) for i in range(5)]
    )
    assert len(model.prompts) == 2
    assert [e["question_id"] for e in result.explanations] == ["q-0", "q-1"]
    assert result.skipped_question_ids == ["q-2", "q-3", "q-4"]


def test_limit_zero_calls_no_model_and_costs_nothing():
    model = scripted([])
    result = FailureExplainer(model, MODEL, max_questions=0).explain([question("q-1", ["a"], [])])
    assert model.prompts == []
    assert result.cost_usd == 0
    assert result.explanations == []
    assert result.skipped_question_ids == ["q-1"]


def test_a_reply_without_token_usage_is_an_error_that_keeps_earlier_spend():
    model = scripted([reply("first", 1_000, 100), AIMessage(content="no usage")])
    with pytest.raises(ExplainError) as caught:
        FailureExplainer(model, MODEL, max_questions=5).explain(
            [question("q-1", ["a"], []), question("q-2", ["b"], [])]
        )
    partial = caught.value.partial
    assert [e["question_id"] for e in partial.explanations] == ["q-1"]
    assert partial.cost_usd == pytest.approx((1_000 * 0.10 + 100 * 0.50) / 1e6)
    assert isinstance(caught.value.__cause__, ValueError)


def test_long_passages_are_cut_in_the_prompt():
    long = FailedQuestion(
        question_id="q-1",
        question="q?",
        gold_article_ids=("a",),
        retrieved=(RetrievedPassage(article_id="r", title="t", text="w" * 10_000),),
    )
    model = scripted([reply("why")])
    FailureExplainer(model, MODEL, max_questions=5).explain([long])
    prompt = "\n".join(str(m.content) for m in model.prompts[0])
    assert "w" * MAX_PASSAGE_CHARS in prompt
    assert "w" * (MAX_PASSAGE_CHARS + 1) not in prompt


# --- the Judge with explanations --------------------------------------------------------


def judge_with(replies, max_questions=5, inner=None):
    source = RecordingSource()
    model = scripted(replies)
    judge = ExplainingJudge(
        inner or StubJudge(), FailureExplainer(model, MODEL, max_questions), source, ArgoSettings()
    )
    return judge, source, model


def test_baseline_analysis_explains_the_failure_sample(baseline):
    baseline = {**baseline, "run_id": "20261203T154719Z-baseline-k10"}
    state = initial_state("Improve multi-article recall", TARGET, baseline)
    judge, source, _ = judge_with([reply("why", 1_000, 100)] * 2, max_questions=2)

    update = judge(state)

    assert source.calls == [("20261203T154719Z-baseline-k10", ["q-017", "q-042"])]
    assert [e["question_id"] for e in update["failure_explanations"]] == ["q-017", "q-042"]
    assert update["failure_sample"] == baseline["failed_question_ids"]
    assert update["total_cost_spent"] == pytest.approx(2 * (1_000 * 0.10 + 100 * 0.50) / 1e6)
    assert update["last_node"] == "judge"


def test_candidate_run_explains_its_lost_questions_and_adds_to_spend(baseline):
    class LosingJudge(StubJudge):
        def __call__(self, state):
            update = super().__call__(state)
            update["metrics_history"][0]["failed_question_ids"] = ["q-5", "q-6", "q-7"]
            return update

    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "run-01-k20",
        "total_cost_spent": 0.20,
    }
    judge, source, _ = judge_with([reply("why", 2_000, 200)] * 3, inner=LosingJudge())

    update = judge(state)

    assert source.calls == [("run-01-k20", ["q-5", "q-6", "q-7"])]
    assert len(update["failure_explanations"]) == 3
    judge_cost, explain_cost = 0.05, 3 * (2_000 * 0.10 + 200 * 0.50) / 1e6
    assert update["total_cost_spent"] == pytest.approx(0.20 + judge_cost + explain_cost)
    run: RunEvaluation = update["metrics_history"][0]
    assert run["cost_usd"] == pytest.approx(judge_cost + explain_cost)


def test_no_failed_questions_means_no_model_call(baseline):
    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "run-01-k20",
        "total_cost_spent": 0.20,
    }
    judge, source, model = judge_with([])

    update = judge(state)

    assert source.calls == []
    assert model.prompts == []
    assert update["failure_explanations"] == []
    assert update["total_cost_spent"] == pytest.approx(0.25)


def test_a_failing_call_keeps_the_spend_so_far_in_the_state(baseline):
    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "run-01-k20",
        "total_cost_spent": 0.20,
    }

    class LosingJudge(StubJudge):
        def __call__(self, state):
            update = super().__call__(state)
            update["metrics_history"][0]["failed_question_ids"] = ["q-5", "q-6"]
            return update

    judge, _, _ = judge_with(
        [reply("why", 1_000, 100), AIMessage(content="no usage")], inner=LosingJudge()
    )

    update = judge(state)

    first_call = (1_000 * 0.10 + 100 * 0.50) / 1e6
    assert update["total_cost_spent"] == pytest.approx(0.20 + 0.05 + first_call)
    assert [e["question_id"] for e in update["failure_explanations"]] == ["q-5"]
    assert "failed" in update["messages"][-1].content


def test_initial_state_has_no_explanations(baseline):
    assert initial_state("goal", TARGET, baseline)["failure_explanations"] == []


def test_baseline_run_id_comes_from_the_baseline_the_inner_judge_read(baseline):
    # A records Judge writes the baseline it read into its update; the state's copy may be empty.
    class ReadingJudge(StubJudge):
        def __call__(self, state):
            update = super().__call__(state)
            update["current_baseline"] = {**baseline, "run_id": "20261203T154719Z-baseline-k10"}
            return update

    state = initial_state("Improve multi-article recall", TARGET, baseline)
    judge, source, _ = judge_with([reply("why")] * 5, inner=ReadingJudge())

    judge(state)

    assert source.calls[0][0] == "20261203T154719Z-baseline-k10"


def test_nothing_is_explained_when_the_inner_judge_stops_the_session(baseline):
    class StoppingJudge:
        def __call__(self, state):
            return {"stop_reason": "run is incomplete", "last_node": "judge"}

    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "no-such-run",
        "total_cost_spent": 0.10,
        "failure_sample": ["q-017", "q-042"],
    }
    judge, source, model = judge_with([reply("why")] * 2, inner=StoppingJudge())

    update = judge(state)

    assert source.calls == []
    assert model.prompts == []
    assert update["stop_reason"] == "run is incomplete"
    assert update.get("total_cost_spent", state["total_cost_spent"]) == pytest.approx(0.10)


# --- the explanation reserve, issue #21 --------------------------------------------------


def test_worst_cost_of_a_call_counts_prompt_characters_and_the_output_limit():
    from argo.costs import max_call_cost_usd

    assert max_call_cost_usd(MODEL, 10_000, 300) == pytest.approx(
        (10_000 * 0.10 + 300 * 0.50) / 1e6
    )
    with pytest.raises(ValueError):
        max_call_cost_usd("no-such-model", 1, 1)


def test_explainer_stops_before_a_call_whose_worst_cost_would_cross_the_budget():
    questions = [question(f"q-{i}", ["a"], ["r"]) for i in range(3)]
    chars = prompt_chars(questions[0])
    # each reply uses its whole worst case: input tokens = prompt characters, full output
    model = scripted([reply(t, chars, 300) for t in ("one", "two", "three")])
    explainer = FailureExplainer(model, MODEL, max_questions=5, max_output_tokens=300)
    one_call = max_call_cost_usd_for(explainer, questions[0])

    result = explainer.explain(questions, budget_usd=one_call * 1.5)

    assert len(model.prompts) == 1
    assert [e["question_id"] for e in result.explanations] == ["q-0"]
    assert result.skipped_question_ids == ["q-1", "q-2"]
    assert result.cost_usd <= one_call * 1.5


def test_explainer_without_budget_for_one_call_calls_nothing():
    model = scripted([])
    explainer = FailureExplainer(model, MODEL, max_questions=5, max_output_tokens=300)
    result = explainer.explain([question("q-1", ["a"], ["r"])], budget_usd=0.0)
    assert model.prompts == []
    assert result.skipped_question_ids == ["q-1"]


def prompt_chars(q):
    from argo.agents.explain import build_prompt

    return sum(len(str(m.content)) for m in build_prompt(q))


def max_call_cost_usd_for(explainer, q):
    from argo.costs import max_call_cost_usd

    return max_call_cost_usd(MODEL, prompt_chars(q), explainer.max_output_tokens)


def test_judge_spends_at_most_the_reserve_and_what_is_left_of_the_cap(baseline):
    class LosingJudge(StubJudge):
        def __call__(self, state):
            update = super().__call__(state)
            update["metrics_history"][0]["failed_question_ids"] = ["q-5", "q-6", "q-7"]
            return update

    settings = ArgoSettings(cost_cap_usd=1.50, judge_explain_reserve_usd=0.01)
    source = RecordingSource()
    chars = prompt_chars(source_question("q-5"))
    model = scripted([reply("why", chars, 300)] * 3)
    explainer = FailureExplainer(model, MODEL, max_questions=5, max_output_tokens=300)
    judge = ExplainingJudge(LosingJudge(cost_per_judgement=0.0), explainer, source, settings)
    one_call = max_call_cost_usd_for(explainer, source_question("q-5"))

    # what is left of the cap after the inner judge covers one call only
    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "run-01-k20",
        "total_cost_spent": 1.50 - one_call * 1.5,
    }
    update = judge(state)

    assert len(model.prompts) == 1
    assert update["total_cost_spent"] <= settings.cost_cap_usd


def source_question(qid):
    return RecordingSource().failed_questions("r", [qid])[0]


def test_settings_reject_a_negative_reserve():
    with pytest.raises(ValueError):
        ArgoSettings(judge_explain_reserve_usd=-0.01)


def test_judge_spends_at_most_the_reserve_when_the_cap_leaves_more(baseline):
    class LosingJudge(StubJudge):
        def __call__(self, state):
            update = super().__call__(state)
            update["metrics_history"][0]["failed_question_ids"] = ["q-5", "q-6", "q-7"]
            return update

    chars = prompt_chars(source_question("q-5"))
    model = scripted([reply("why", chars, 300)] * 3)
    explainer = FailureExplainer(model, MODEL, max_questions=5, max_output_tokens=300)
    one_call = max_call_cost_usd_for(explainer, source_question("q-5"))
    # the reserve covers one call; the cap leaves plenty
    settings = ArgoSettings(cost_cap_usd=1.50, judge_explain_reserve_usd=one_call * 1.5)
    judge = ExplainingJudge(
        LosingJudge(cost_per_judgement=0.0), explainer, RecordingSource(), settings
    )
    state = {
        **initial_state("Improve multi-article recall", TARGET, baseline),
        "latest_run_id": "run-01-k20",
        "total_cost_spent": 0.10,
    }

    update = judge(state)

    assert len(model.prompts) == 1
    assert update["total_cost_spent"] - 0.10 <= settings.judge_explain_reserve_usd


def test_explainer_from_settings_takes_the_output_limit_of_the_real_model():
    s = ArgoSettings(judge_explain_max_questions=2, judge_explain_max_output_tokens=123)
    explainer = FailureExplainer.from_settings(scripted([]), s)
    assert explainer.model_name == s.judge_model
    assert explainer.max_questions == 2
    assert explainer.max_output_tokens == 123
