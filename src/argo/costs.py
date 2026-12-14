"""Prices of the models ARGO's agents call, and the cost of one call.

Prices on 2026-12-14 (developers.openai.com/api/docs/pricing, standard tier), in US dollars per
million tokens, as PROJECT.md records them under "Decided".
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

PRICES_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
}


def call_cost_usd(model: str, message: AIMessage) -> float:
    """Cost of one call, from the token usage the API returned with ``message``.

    Raises ValueError for a model without a price and for a reply without token usage, so that
    no call is ever counted as free.
    """
    if model not in PRICES_USD_PER_MILLION:
        raise ValueError(f"no price for model {model!r}")
    usage = message.usage_metadata
    if not usage:
        raise ValueError(f"the reply of {model!r} carries no token usage")
    price_in, price_out = PRICES_USD_PER_MILLION[model]
    return (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1_000_000
