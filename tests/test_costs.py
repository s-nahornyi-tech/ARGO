"""Cost of one model call, from the token usage the API returns (issues #7 and #8)."""

import pytest
from langchain_core.messages import AIMessage

from argo.costs import PRICES_USD_PER_MILLION, call_cost_usd


def message(input_tokens, output_tokens):
    return AIMessage(
        content="",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def test_prices_are_those_of_project_md():
    assert PRICES_USD_PER_MILLION["gpt-6.1-terra"] == (1.00, 5.00)
    assert PRICES_USD_PER_MILLION["gpt-6-luna"] == (0.10, 0.50)


def test_cost_from_usage():
    assert call_cost_usd("gpt-6.1-terra", message(20_000, 2_000)) == pytest.approx(0.03)
    assert call_cost_usd("gpt-6-luna", message(1_000_000, 0)) == pytest.approx(0.10)


def test_unknown_model_is_an_error():
    with pytest.raises(ValueError):
        call_cost_usd("gpt-unknown", message(1, 1))


def test_missing_usage_is_an_error():
    with pytest.raises(ValueError):
        call_cost_usd("gpt-6.1-terra", AIMessage(content=""))
