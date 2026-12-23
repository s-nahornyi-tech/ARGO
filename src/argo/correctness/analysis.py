"""Why each wrong answer is wrong: one of four causes per question.

Two causes follow from the records and need no model:

- ``article_not_found``: a gold article is missing from the passages given to generation;
- ``needless_refusal``: every gold article was there and the bot still answered "I don't know".

For the other wrong answers the Judge's model reads the question, the reference answer, the
answer and the judge's reason, and says whether the answer is ``incomplete`` or
``contradicts_reference``. It labels; it decides nothing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from argo.correctness.judgings import Verdict
from argo.costs import call_cost_usd, max_call_cost_usd
from argo.records import QuestionSet, RunRecord

ARTICLE_NOT_FOUND = "article_not_found"
NEEDLESS_REFUSAL = "needless_refusal"
INCOMPLETE = "incomplete"
CONTRADICTS = "contradicts_reference"
CAUSES = (ARTICLE_NOT_FOUND, NEEDLESS_REFUSAL, INCOMPLETE, CONTRADICTS)

MAX_OUTPUT_TOKENS = 200
# One failed call leaves one answer without a label; after this many the analysis stops.
MAX_FAILED_CALLS = 3
# The schema of the structured reply is sent with each prompt and is not among its characters.
SCHEMA_CHARS = 2_000

SYSTEM_PROMPT = """\
A judge rejected an answer of a support assistant after comparing it with a reference answer.
Name the main cause:
- contradicts_reference: the answer states something the reference answer contradicts, or
  answers for another product, page or situation;
- incomplete: what the answer says fits the reference answer, but an essential part is missing.
When both hold, choose contradicts_reference. Then say in one short sentence what is missing or
wrong. Do not suggest fixes."""


class Label(BaseModel):
    cause: Literal["incomplete", "contradicts_reference"]
    note: str = Field(description="One short sentence: what is missing or wrong.")


@dataclass(frozen=True)
class WrongAnswer:
    question_id: str
    cause: str | None  # None: the model gave no label
    note: str
    by: str  # "code" or "model"


@dataclass
class Analysis:
    run_id: str
    wrong: list[WrongAnswer] = field(default_factory=list)
    cost_usd: float = 0.0
    problem: str = ""  # why some answers have no label
    failed_calls: int = 0
    stopped: bool = False

    def counts(self) -> dict[str, int]:
        counted = Counter(w.cause for w in self.wrong)
        return {cause: counted[cause] for cause in CAUSES} | {"unlabelled": counted[None]}

    def as_state(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "counts": self.counts(),
            "wrong": [asdict(w) for w in self.wrong],
            "cost_usd": self.cost_usd,
            "problem": self.problem,
        }


def cause_from_records(
    gold: Sequence[str], entry: Mapping[str, Any], verdict: Verdict
) -> str | None:
    """The cause that the records alone settle, or None when the answer has to be read."""
    if not set(gold) <= set(entry.get("generation_list") or []):
        return ARTICLE_NOT_FOUND
    if verdict.no_answer:
        return NEEDLESS_REFUSAL
    return None


def build_prompt(verdict: Verdict, answer: str) -> list[SystemMessage | HumanMessage]:
    body = (
        f"Question:\n{verdict.question}\n\nReference answer:\n{verdict.gold_answer}\n\n"
        f"Rejected answer:\n{answer}\n\nThe judge's reason:\n{verdict.reason}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=body)]


class ErrorAnalyst:
    def __init__(self, model: Any, model_name: str):
        self.model_name = model_name
        self._structured = model.with_structured_output(Label, include_raw=True)

    def analyse(
        self,
        run: RunRecord,
        question_set: QuestionSet,
        verdicts: Mapping[str, Verdict],
        budget_usd: float,
    ) -> Analysis:
        """A cause for every wrong answer. No call is made whose worst cost would cross
        ``budget_usd``; the answers left are recorded without a label."""
        entries = {e["question_id"]: e for e in run.entries}
        result = Analysis(run.run_id)
        for question, gold in question_set.questions:
            verdict = verdicts[question]
            if verdict.correct:
                continue
            entry = entries[question]
            cause = cause_from_records(gold, entry, verdict)
            if cause is not None:
                result.wrong.append(WrongAnswer(question, cause, "", "code"))
                continue
            label = None
            if not result.stopped:
                label = self._label(verdict, entry.get("answer") or "", budget_usd, result)
            result.wrong.append(
                WrongAnswer(question, label.cause, label.note, "model")
                if label
                else WrongAnswer(question, None, "", "model")
            )
        return result

    def _label(
        self, verdict: Verdict, answer: str, budget_usd: float, result: Analysis
    ) -> Label | None:
        prompt = build_prompt(verdict, answer)
        chars = sum(len(str(m.content)) for m in prompt) + SCHEMA_CHARS
        worst = max_call_cost_usd(self.model_name, chars, MAX_OUTPUT_TOKENS)
        if result.cost_usd + worst > budget_usd:
            result.problem = f"the budget of the analysis (${budget_usd:.3f}) was reached"
            result.stopped = True
            return None
        try:
            reply = self._structured.invoke(prompt)
            result.cost_usd += call_cost_usd(self.model_name, reply["raw"])
        except Exception as error:  # noqa: BLE001 - the earlier labels are kept
            result.cost_usd += worst  # the call may have been paid
            result.failed_calls += 1
            result.stopped = result.failed_calls >= MAX_FAILED_CALLS
            result.problem = f"{result.failed_calls} failed calls, last {type(error).__name__}"
            return None
        return reply.get("parsed")
