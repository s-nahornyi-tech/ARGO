"""The Judge's explanations of why questions failed (issue #7).

After a judging has found the failing questions, the Judge asks its model (``gpt-6-luna``,
``ArgoSettings.judge_model``) for a short explanation per question for the Optimizer: which gold
articles were missed, what the retrieved passages were about, and the likely cause. Scoring is
not done here; it comes from WixQA-RAG's records.

The model is injected, so tests use a scripted stand-in. Every call's cost is computed from the
token usage the API returns and added to ``total_cost_spent``. At most
``judge_explain_max_questions`` questions are explained per judging.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from argo.agents.base import Agent
from argo.costs import call_cost_usd, max_call_cost_usd
from argo.settings import ArgoSettings
from argo.state import EvaluationState, FailureExplanation

SYSTEM_PROMPT = (
    "You review failures of a retrieval-augmented question answering pipeline over a help "
    "center. For one question you get the gold articles it needs and the passages the "
    "retriever returned. In at most four sentences, say which gold articles were missed, what "
    "the retrieved passages were about instead, and the most likely cause (for example: the "
    "question asks for two topics and retrieval covered one, a near-duplicate article "
    "crowded out the gold one, the wording of the question differs from the article). "
    "Do not suggest fixes. Plain text, no lists."
)

# Each retrieved passage is cut to this many characters in the prompt, so that the input of one
# call stays bounded. Chosen as a starting point, no run.
MAX_PASSAGE_CHARS = 800


@dataclass(frozen=True)
class RetrievedPassage:
    article_id: str
    title: str
    text: str


@dataclass(frozen=True)
class FailedQuestion:
    """What the model is shown about one failed question."""

    question_id: str
    question: str
    gold_article_ids: tuple[str, ...]
    retrieved: tuple[RetrievedPassage, ...]

    def missed_article_ids(self) -> list[str]:
        found = {p.article_id for p in self.retrieved}
        return [a for a in self.gold_article_ids if a not in found]


class FailureSource(Protocol):
    """Reads what a run retrieved for its failed questions (WixQA-RAG records, issue #6)."""

    def failed_questions(
        self, run_id: str, question_ids: Sequence[str]
    ) -> list[FailedQuestion]: ...


@dataclass
class ExplainResult:
    explanations: list[FailureExplanation] = field(default_factory=list)
    skipped_question_ids: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ExplainError(RuntimeError):
    """A call of the Judge's model failed; ``partial`` holds what the earlier calls cost."""

    def __init__(self, message: str, partial: ExplainResult):
        super().__init__(message)
        self.partial = partial


def make_judge_model(settings: ArgoSettings) -> BaseChatModel:
    """The Judge's real model; reads ``OPENAI_API_KEY`` from the environment."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.judge_model, max_tokens=settings.judge_explain_max_output_tokens
    )


def build_prompt(q: FailedQuestion) -> list[SystemMessage | HumanMessage]:
    passages = (
        "\n".join(
            f"- [{p.article_id}] {p.title}: {p.text[:MAX_PASSAGE_CHARS]}" for p in q.retrieved
        )
        or "- (none)"
    )
    missed = ", ".join(q.missed_article_ids()) or "(none)"
    body = (
        f"Question {q.question_id}: {q.question}\n"
        f"Gold articles: {', '.join(q.gold_article_ids)}\n"
        f"Gold articles not retrieved: {missed}\n"
        f"Retrieved passages:\n{passages}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=body)]


class FailureExplainer:
    """Asks the model for one explanation per failed question, at most ``max_questions``."""

    def __init__(
        self,
        model: BaseChatModel,
        model_name: str,
        max_questions: int,
        max_output_tokens: int = ArgoSettings.judge_explain_max_output_tokens,
    ):
        if max_questions < 0:
            raise ValueError("max_questions must be non-negative")
        self.model = model
        self.model_name = model_name
        self.max_questions = max_questions
        self.max_output_tokens = max_output_tokens

    @classmethod
    def from_settings(cls, model: BaseChatModel, settings: ArgoSettings) -> FailureExplainer:
        """An explainer whose worst-cost bound uses the same output limit as the real model."""
        return cls(
            model,
            settings.judge_model,
            settings.judge_explain_max_questions,
            settings.judge_explain_max_output_tokens,
        )

    def explain(
        self, failures: Sequence[FailedQuestion], budget_usd: float | None = None
    ) -> ExplainResult:
        """Explain up to ``max_questions`` failures.

        With ``budget_usd``, no call is made whose worst cost (``max_call_cost_usd``) would take
        this explaining past the budget; that question and the rest are listed as skipped.
        """
        chosen = list(failures[: self.max_questions])
        result = ExplainResult(
            skipped_question_ids=[q.question_id for q in failures[self.max_questions :]]
        )
        for i, q in enumerate(chosen):
            prompt = build_prompt(q)
            if budget_usd is not None:
                chars = sum(len(str(m.content)) for m in prompt)
                worst = max_call_cost_usd(self.model_name, chars, self.max_output_tokens)
                if result.cost_usd + worst > budget_usd + 1e-12:
                    result.skipped_question_ids = [
                        x.question_id for x in chosen[i:]
                    ] + result.skipped_question_ids
                    break
            try:
                reply = self.model.invoke(prompt)
                if not isinstance(reply, AIMessage):
                    raise TypeError(f"the model returned {type(reply).__name__}, not AIMessage")
                cost = call_cost_usd(self.model_name, reply)
            except Exception as exc:
                # The earlier calls are paid: their cost goes back with the error.
                raise ExplainError(f"explaining {q.question_id} failed: {exc}", result) from exc
            result.cost_usd += cost
            usage = reply.usage_metadata or {}
            result.input_tokens += usage.get("input_tokens", 0)
            result.output_tokens += usage.get("output_tokens", 0)
            result.explanations.append(
                FailureExplanation(
                    question_id=q.question_id,
                    missed_article_ids=q.missed_article_ids(),
                    explanation=reply.text.strip(),
                )
            )
        return result


class ExplainingJudge:
    """A Judge that, after scoring, explains the failed questions for the Optimizer.

    It wraps a scoring Judge (the stub, or the records Judge of issue #6). For the baseline
    analysis it explains the baseline's failure sample; for a candidate run, the questions the
    candidate lost against the baseline. When the scoring Judge stops the session, nothing is
    explained and nothing is spent.
    """

    def __init__(
        self,
        judge: Agent,
        explainer: FailureExplainer,
        source: FailureSource,
        settings: ArgoSettings,
    ):
        self.judge = judge
        self.explainer = explainer
        self.source = source
        self.settings = settings  # the session's: its cap and reserve bound the explanations

    def __call__(self, state: EvaluationState) -> dict[str, Any]:
        update = dict(self.judge(state))
        if update.get("stop_reason"):
            return update
        history = update.get("metrics_history") or []
        if history:
            run = dict(history[-1])
            run_id, failed = run["run_id"], list(run["failed_question_ids"])
        else:
            run = None
            baseline = update.get("current_baseline") or state["current_baseline"]
            run_id = str(baseline.get("run_id", ""))
            failed = list(update.get("failure_sample", state["failure_sample"]))

        wanted = failed[: self.explainer.max_questions]
        failures = self.source.failed_questions(run_id, wanted) if wanted else []
        spent_before = update.get("total_cost_spent", state["total_cost_spent"])
        left = self.settings.cost_cap_usd - spent_before
        budget = max(0.0, min(self.settings.judge_explain_reserve_usd, left))
        error = ""
        stopped_by = "the reserve" if budget < left else "the cost cap"
        try:
            result = self.explainer.explain(failures, budget_usd=budget)
        except ExplainError as exc:
            # Spend so far still reaches the state; the session goes on without the rest.
            result, error = exc.partial, str(exc)
            done = {e["question_id"] for e in result.explanations}
            result.skipped_question_ids = [
                q.question_id for q in failures if q.question_id not in done
            ] + result.skipped_question_ids
        result.skipped_question_ids = failed[len(wanted) :] + result.skipped_question_ids

        update["total_cost_spent"] = spent_before + result.cost_usd
        if run is not None:
            run["cost_usd"] = run["cost_usd"] + result.cost_usd
            update["metrics_history"] = [*history[:-1], run]
        update["failure_explanations"] = result.explanations
        update["last_node"] = "judge"
        note = (
            f"Explained {len(result.explanations)} failed questions of {run_id or 'the baseline'}"
            f" for {result.cost_usd:.4f} USD"
        )
        if error:
            note += f"; a call failed ({error}), its cost is unknown and not counted"
        elif result.skipped_question_ids:
            note += (
                f"; {len(result.skipped_question_ids)} not explained "
                f"(question limit, or {stopped_by})"
            )
        update["messages"] = [
            *update.get("messages", []),
            AIMessage(content=note + ".", name="judge"),
        ]
        return update
