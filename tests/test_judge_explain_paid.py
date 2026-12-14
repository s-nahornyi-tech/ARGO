"""Issue #7, paid acceptance: one real call of the Judge's model on two questions.

Runs only for the label acceptance:paid (`uv run pytest -m paid -k judge_explain`).
The questions are written for this test; none is taken from WixQA-RAG's question sets.
"""

import os

import pytest

from argo.agents.explain import (
    FailedQuestion,
    FailureExplainer,
    RetrievedPassage,
    make_judge_model,
)
from argo.settings import ArgoSettings

pytestmark = pytest.mark.paid

QUESTIONS = [
    FailedQuestion(
        question_id="paid-1",
        question="How do I connect a custom domain and set up a mailbox for it?",
        gold_article_ids=("art-domain-connect", "art-mailbox-setup"),
        retrieved=(
            RetrievedPassage(
                article_id="art-domain-connect",
                title="Connecting a domain to your site",
                text="Go to Domains, choose Connect a domain you already own, and follow the steps.",
            ),
            RetrievedPassage(
                article_id="art-domain-buy",
                title="Buying a domain",
                text="You can buy a new domain from the Domains page during checkout.",
            ),
        ),
    ),
    FailedQuestion(
        question_id="paid-2",
        question="Can I refund a customer and also cancel their subscription plan?",
        gold_article_ids=("art-refund", "art-cancel-plan"),
        retrieved=(
            RetrievedPassage(
                article_id="art-invoice",
                title="Creating invoices",
                text="Create an invoice from the Invoices tab and send it to a customer.",
            ),
        ),
    ),
]


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not set")
def test_judge_explain_two_questions_under_one_cent(capsys):
    settings = ArgoSettings()
    explainer = FailureExplainer(make_judge_model(settings), settings.judge_model, max_questions=2)

    result = explainer.explain(QUESTIONS)

    # Printed past pytest's capture, so that the cost is in the output of a passing run too.
    with capsys.disabled():
        print(
            f"\njudge_explain: model={settings.judge_model} questions={len(result.explanations)} "
            f"input_tokens={result.input_tokens} output_tokens={result.output_tokens} "
            f"cost_usd={result.cost_usd:.6f}"
        )
        for e in result.explanations:
            print(f"{e['question_id']}: missed={e['missed_article_ids']} :: {e['explanation']}")

    assert [e["question_id"] for e in result.explanations] == ["paid-1", "paid-2"]
    assert all(e["explanation"].strip() for e in result.explanations)
    assert 0 < result.cost_usd < 0.01
