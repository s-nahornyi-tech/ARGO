"""Cost of one model call, from the token usage the API returns.

Prices are those of PROJECT.md, "Decided" (standard tier, US dollars per million tokens,
2026-12-14): input, output.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

PRICES_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
}


def call_cost_usd(model: str, message: AIMessage) -> float:
    """US dollars of one call, from the message's usage_metadata.

    Raises ValueError for a model without a price or a message without usage, so that a
    call is never counted as free.
    """
    if model not in PRICES_USD_PER_MILLION:
        raise ValueError(f"no price for model {model!r}")
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        raise ValueError(f"the reply of {model!r} carries no usage_metadata")
    price_in, price_out = PRICES_USD_PER_MILLION[model]
    return (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6


def max_call_cost_usd(model: str, prompt_chars: int, max_output_tokens: int) -> float:
    """Upper bound of one call's cost before it is made.

    A token holds at least one character, so the prompt's characters bound its input tokens;
    the output is bounded by the call's output-token limit.
    """
    if model not in PRICES_USD_PER_MILLION:
        raise ValueError(f"no price for model {model!r}")
    price_in, price_out = PRICES_USD_PER_MILLION[model]
    return (prompt_chars * price_in + max_output_tokens * price_out) / 1e6
