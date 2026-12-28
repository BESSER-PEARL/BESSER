"""Fable 5.2 and Mythos 5.2 bill at their own published rate, not at the gpt-4o fallback.

The vendored price table carries the 5.1 ids only, so the 5.2 ids logged "No price for
model claude-fable-5-2: using the gpt-4o fallback rate" and billed $2.50/$10 per 1M tokens.
5.2 is cheaper than 5.1 ($8/$40 against $10/$50, cache reads $0.20).
"""

import json
import logging

import pytest

from besser.llm.catalog import DEFAULT_CATALOG_PATH
from besser.llm.pricing import MODEL_PRICING, _warn_borrowed, _warn_unpriced, get_pricing

RATE_5_2 = {"input": 8.0, "output": 40.0, "cache_write": 10.0, "cache_read": 0.2}


@pytest.mark.parametrize("model", [
    "claude-fable-5-2",
    "claude-mythos-5-2",
    "us.anthropic.claude-fable-5-2-v1:0",
    "claude-mythos-5-2-20260801",
])
def test_point_release_bills_at_the_5_2_rate(model, caplog):
    _warn_unpriced.cache_clear()
    with caplog.at_level(logging.WARNING, logger="besser.llm.pricing"):
        price = get_pricing(model, billed=True)
    assert {key: price[key] for key in RATE_5_2} == RATE_5_2
    assert "No price for model" not in caplog.text


def test_the_5_1_release_keeps_its_own_rate():
    assert get_pricing("claude-fable-5-1", billed=True)["input"] == 10.0


def test_a_dated_base_release_is_not_billed_as_the_point_release():
    assert get_pricing("claude-fable-5-20260101", billed=True) != get_pricing("claude-fable-5-2", billed=True)


@pytest.mark.parametrize("model", [
    "us.anthropic.claude-sonnet-5-5-v1:0",
    "claude-sonnet-5-5-20260901",
])
def test_a_prefixed_or_dated_sonnet_5_5_id_bills_at_the_sonnet_5_5_rate(model):
    price = get_pricing(model, billed=True)
    assert (price["input"], price["output"], price["cache_read"]) == (2.0, 10.0, 0.1)


# (input, output, cached input) of ids no table lists as written.
@pytest.mark.parametrize("model, rate, priced_as", [
    ("claude-opus-5-6", (4.0, 20.0, 0.2), "claude-opus-5-5"),  # was the oldest Opus rate, $15/$75
    ("claude-sonnet-5-6", (2.0, 10.0, 0.1), "claude-sonnet-5-5"),
    ("claude-fable-5-3", (8.0, 40.0, 0.2), "claude-fable-5-2"),  # was the gpt-4o rate, a third of it
    ("gpt-6.2-sol", (2.0, 10.0, 0.1), "gpt-6.1-sol"),
])
def test_a_version_nobody_lists_yet_is_counted_as_the_version_before_it(model, rate, priced_as, caplog):
    _warn_borrowed.cache_clear()
    with caplog.at_level(logging.WARNING, logger="besser.llm.pricing"):
        price = get_pricing(model, billed=True)
    assert (price["input"], price["output"], price["cache_read"]) == rate
    assert f"No price for model {model}: counting it at the rate of {priced_as}" in caplog.text


@pytest.mark.parametrize("model, listed", [
    ("eu.anthropic.claude-haiku-5-5-v1:0", "claude-haiku-5-5"),
    ("claude-haiku-5-5-20261001", "claude-haiku-5-5"),
    ("anthropic/claude-opus-5.5", "claude-opus-5-5"),
    ("claude-fable-5-20260101", "claude-fable-5"),  # an eight-digit part is a date, not version 5.20260101
    ("claude-opus-5-20260101", "claude-opus-5"),
])
def test_a_prefix_or_a_date_does_not_change_the_rate(model, listed, caplog):
    with caplog.at_level(logging.WARNING, logger="besser.llm.pricing"):
        assert get_pricing(model, billed=True) == get_pricing(listed, billed=True)
    assert not caplog.records


def test_a_variant_does_not_borrow_the_rate_of_another_model():
    """``-pro`` costs many times its base model: only another ``-pro`` says something about it."""
    assert get_pricing("gpt-7-pro", billed=True) == get_pricing("gpt-5.5-pro", billed=True)
    assert get_pricing("gpt-7-rosalind", billed=True) == MODEL_PRICING["gpt-4o"]


def test_every_vendor_model_the_catalog_prices_has_its_cache_rates():
    """Most of a run's input is read from the cache: a price without that rate counts it at the full input
    rate, 3.5 times the cost of a run on gpt-6.1-sol."""
    raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    missing = [model["id"] for provider in raw["providers"].values() if not provider.get("base_url")
               for model in provider["models"]
               if "price" in model and not {"cache_read", "cache_write"} <= set(model["price"])]
    assert missing == []
