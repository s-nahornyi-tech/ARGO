"""The closed list of changes that both proposers choose from.

Each option sets one parameter of the baseline config to one value. The list is written before
the runs and is the same for the model and for the random draw. Left out on purpose:

- ``retrieval.top_k`` 30 and 40: already measured, 97 and 92 correct;
- ``generation.reasoning_effort`` above ``low``: reasoning tokens count against the config's
  1,000 output tokens, so a longer reasoning can cut the answer off;
- another generation model or index: each needs more than one field of the config changed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_ROLE = (
    "You answer questions from users of Wix, a website builder. Use only the help-center "
    "passages given in the message. "
)
_STEPS = "When the answer is a procedure, give the steps in order. "
_ONLY = "Do not add anything that the passages do not say. "
_NO_ANSWER = (
    "If the passages do not contain what is needed to answer the question, reply with exactly "
    "this sentence and nothing else: I don't know."
)


@dataclass(frozen=True)
class Option:
    """One change: ``parameter`` of the baseline config set to ``value``."""

    id: str
    parameter: str
    value: Any
    summary: str  # what the Optimizer's model is told about it

    @property
    def run_name(self) -> str:
        return f"argo-{self.id}"


CATALOG: tuple[Option, ...] = (
    Option(
        "prompt-complete",
        "prompts.instructions",
        _ROLE
        + "When the answer is a procedure, give every step in order, from the page or panel to "
        "open to the click that saves or publishes the change. Include each condition, limit and "
        "required plan that the passages state for the user's situation. " + _ONLY + _NO_ANSWER,
        "Prompt: give every step from the first page to the final click, with the conditions, "
        "limits and required plans that the passages state.",
    ),
    Option(
        "prompt-situation",
        "prompts.instructions",
        _ROLE
        + "First decide which product, editor and situation the question is about, and answer only "
        "from the passages about that one, even when passages about a similar product come "
        "earlier. " + _STEPS + _ONLY + _NO_ANSWER,
        "Prompt: decide first which product, editor and situation is meant, and ignore passages "
        "about similar ones.",
    ),
    Option(
        "prompt-not-possible",
        "prompts.instructions",
        _ROLE
        + _STEPS
        + _ONLY
        + "If the passages show that something is not possible or not available, say so and give "
        "the alternative they describe. Only if no passage is about the topic of the question, "
        "reply with exactly this sentence and nothing else: I don't know.",
        "Prompt: say when something is not possible and give the alternative; refuse only when no "
        "passage is about the topic.",
    ),
    Option(
        "prompt-all-parts",
        "prompts.instructions",
        _ROLE
        + "Answer every part of the question, and combine passages of different articles when one "
        "article does not cover all of it. " + _STEPS + _ONLY + _NO_ANSWER,
        "Prompt: answer every part of the question and combine passages of several articles.",
    ),
    Option(
        "reasoning-low",
        "generation.reasoning_effort",
        "low",
        "Generation: reasoning effort low instead of none; slower and somewhat dearer.",
    ),
    Option("top-k-10", "retrieval.top_k", 10, "Search: 10 passages in the context."),
    Option("top-k-15", "retrieval.top_k", 15, "Search: 15 passages in the context."),
    Option("top-k-25", "retrieval.top_k", 25, "Search: 25 passages in the context."),
    Option(
        "reranking-off",
        "reranking.enabled",
        False,
        "Search: no reranker; passages in the order of vector similarity.",
    ),
)

BY_ID: dict[str, Option] = {option.id: option for option in CATALOG}


def refusal(option_id: str, tried: Iterable[str]) -> str | None:
    """Why an option may not be run, or None when it may."""
    if option_id not in BY_ID:
        return f"{option_id!r} is not on the closed list ({', '.join(BY_ID)})"
    if option_id in set(tried):
        return f"{option_id} was already tried by this proposer"
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def leaked_phrases(prompt: str, texts: Iterable[str], length: int = 8) -> list[str]:
    """Runs of ``length`` words that a generation prompt shares with a question or a gold answer.

    A text shorter than ``length`` words counts when the prompt holds all of it, from three
    words up."""
    words = _words(prompt)
    joined = f" {' '.join(words)} "
    found: list[str] = []
    for text in texts:
        other = _words(text)
        if 3 <= len(other) < length:
            pieces = [other]
        else:
            pieces = [other[i : i + length] for i in range(len(other) - length + 1)]
        for piece in pieces:
            phrase = " ".join(piece)
            if f" {phrase} " in joined and phrase not in found:
                found.append(phrase)
    return found
