"""What a recorded WixQA-RAG run retrieved for its failed questions: the Judge's FailureSource.

Read from WixQA-RAG's own records in a checkout: the gold articles of each question from
``evals/golden/<version>.json``, and the passages from the run's ``results.jsonl``. An entry
holds ``retrieved`` (one ``{"article_id", ...}`` per passage, in order) and ``context``, the text
the generator was given: the line ``Passages:`` and, for each passage in the same order, the line
``[i] <url>`` and its text, separated by empty lines (WixQA-RAG's layout
``passages-question-v1``).

The text of a question is not in the records (WixQA-RAG reads it from the published dataset), so
the model is told that it is missing. ARGO only reads these files.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from argo import records
from argo.agents.explain import FailedQuestion, RetrievedPassage

QUESTION_NOT_RECORDED = "(the text of the question is not in the run's record)"
_FIRST_LINE = "Passages:"
_BLOCK = re.compile(r"\n\n(?=\[\d+\] )")
_HEAD = re.compile(r"^\[(\d+)\] (\S+)\n?")


def passages_of(entry: dict[str, Any]) -> tuple[RetrievedPassage, ...]:
    """The passages of one entry of ``results.jsonl``, in the order the retriever gave them.

    When the context is missing or does not match ``retrieved`` passage for passage, only the
    article ids are given, with no text.
    """
    retrieved = [r.get("article_id", "") for r in entry.get("retrieved") or []]
    context = entry.get("context")
    blocks: list[tuple[str, str]] = []
    if isinstance(context, str) and context.startswith(_FIRST_LINE):
        body = context[len(_FIRST_LINE) :].lstrip("\n")
        for i, block in enumerate(_BLOCK.split(body) if body else [], start=1):
            head = _HEAD.match(block)
            if head is None or int(head.group(1)) != i:
                blocks = []
                break
            blocks.append((head.group(2), block[head.end() :]))
    if len(blocks) != len(retrieved):
        return tuple(RetrievedPassage(article_id=a, title="", text="") for a in retrieved)
    return tuple(
        RetrievedPassage(article_id=a, title=url, text=text)
        for a, (url, text) in zip(retrieved, blocks, strict=True)
    )


class RecordsFailureSource:
    """Reads failed questions from the records under ``root``.

    ``root`` is a path, or a function that returns the path at the time of the call (the
    checkout that follows the session's WixQA-RAG branch).
    """

    def __init__(self, root: Path | Callable[[], Path]):
        self._root = root if callable(root) else (lambda: Path(root))

    def failed_questions(self, run_id: str, question_ids: Sequence[str]) -> list[FailedQuestion]:
        root = self._root()
        run = records.read_run(root, run_id)
        gold = dict(records.read_question_set(root, run.question_set_version).questions)
        entries = {e["question_id"]: e for e in run.entries}
        return [
            FailedQuestion(
                question_id=q,
                question=QUESTION_NOT_RECORDED,
                gold_article_ids=tuple(gold[q]),
                retrieved=passages_of(entries[q]),
            )
            for q in question_ids
            if q in gold and q in entries  # a question the run did not record is not explained
        ]
