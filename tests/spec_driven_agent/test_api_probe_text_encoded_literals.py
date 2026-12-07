"""``expected_fields`` values a model provider sent as JSON text.

``expected_fields`` leaves its value type open, and some providers then send
every scalar in it as its JSON text: the model means ``0`` or ``false``, the
probe receives ``"0"`` or ``"false"``. A correct app must not fail on that,
and a wrong one must still fail.
"""
from __future__ import annotations

import asyncio

import pytest

from besser.spec_driven_agent.validation import api_probe

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


_ORDER = {"id": 1, "count": 0, "total": 12.5, "paid": False, "note": None, "code": "7",
          "line_ids": [3, 4], "customer": {"id": 2, "active": True}}


def _order_app():
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/order/1")
    def order():
        return _ORDER

    return app


def _check(expected_fields):
    report = asyncio.run(api_probe._run_requests(
        _order_app(), [{"method": "GET", "path": "/order/1", "expected_fields": expected_fields}]))
    return report["responses"][0]["failures"]


@pytest.mark.parametrize("expected_fields", [
    {"id": "1"},
    {"count": "0"},
    {"total": "12.5"},
    {"paid": "false"},
    {"note": "null"},
    {"line_ids": ["3", "4"]},
    {"line_ids.0": "3"},
    {"customer": {"id": "2", "active": "true"}},
    {"id": "1.0"},       # as the number 1.0 already matches 1
    {"total": "1.25e1"},  # JSON's exponent spelling of 12.5
    {"code": "7"},       # a response string is compared as text
])
def test_a_number_boolean_or_null_sent_as_its_json_text_matches(expected_fields):
    assert _check(expected_fields) == []


@pytest.mark.parametrize("path, expected", [
    ("count", "1"),       # a different number
    ("count", ""),
    ("count", "false"),   # a boolean is not a number
    ("paid", "0"),        # a number is not a boolean
    ("paid", "False"),    # not JSON
    ("paid", "true"),
    ("count", " 0"),      # not exactly the JSON text
    ("count", "00"),
    ("note", "0"),
    ("note", ""),
    ("note", "None"),
    ("code", 7),          # a response string never matches a number
    ("customer", "{}"),   # only scalars are read from text
])
def test_text_that_spells_another_value_still_fails(path, expected):
    assert _check({path: expected}) == [f"{path}: expected {expected!r}, got {api_probe._walk(_ORDER, path)!r}"]


def test_reading_back_a_record_still_compares_response_values_strictly():
    """Both sides of a read-back come from the app, never from a provider's encoding."""
    assert not api_probe._reads_back({"id": 1, "name": "Ada"}, {"id": "1", "name": "Ada"})
    assert not api_probe._reads_back({"id": 1, "paid": False}, {"id": 1, "paid": "false"})
