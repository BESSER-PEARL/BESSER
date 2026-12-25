"""The invariant check evaluates a rule only when its arithmetic is provably numeric and small.

``invariant_rules.rule_cases`` runs in the worker process and evaluates the generator's validator
expression on candidate values. The generator's screen allows ``*``, ``+`` and ``%`` on any operand,
so ``self.title * 200000000 <> 'x'`` built a string as long as a number the user chose, with no
bound, inside the shared worker. Such a rule is now left unevaluated (``rule unverified:``); rules
over numbers, string comparisons and ``matches`` give the cases they gave before.
"""
from __future__ import annotations

import tracemalloc

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, Constraint, DateType, DomainModel, FloatType, IntegerType, Property, StringType,
)
from besser.spec_driven_agent.validation import invariant_rules
from besser.spec_driven_agent.validation.invariant_rules import rule_cases, valid_values

_NOT_EVALUATED = "is not evaluated"


def _model(*bodies: str) -> DomainModel:
    book = Class(name="Book", attributes={
        Property(name="title", type=StringType), Property(name="pages", type=IntegerType),
        Property(name="price", type=FloatType), Property(name="inPrint", type=BooleanType),
        Property(name="printed", type=DateType), Property(name="sold", type=DateType)})
    model = DomainModel(name="Shop", types={book})
    model.constraints = {Constraint(name=f"rule{n}", context=book, language="OCL",
                                    expression=f"context Book inv rule{n}: {body}")
                         for n, body in enumerate(bodies)}
    return model


def _case(body: str) -> dict:
    (case,) = rule_cases(_model(body))
    return case


def test_string_repetition_is_not_evaluated_and_allocates_nothing_large():
    rule_cases(_model("self.pages > 0"))  # imports and caches are not part of the measurement
    model = _model("self.title * 1000000000 <> 'x'")
    tracemalloc.start()
    try:
        (case,) = rule_cases(model)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5 * 1024 * 1024, f"evaluating the rule allocated {peak} bytes"
    assert "values" not in case
    assert _NOT_EVALUATED in case["reason"]


@pytest.mark.parametrize("body", [
    "self.title * 3 <> 'x'",                      # str * int
    "self.pages * 'ab' <> 'x'",                   # int * str: a million candidates long
    "'ab' * self.pages * self.pages <> 'x'",
    "self.title + self.title <> 'x'",             # concatenation
    "self.title + 'abc' <> 'x'",
    "self.inPrint * 5 > 1",                       # not a number type
    "self.title * self.pages <> self.title",      # several attributes (model validator)
    "self.pages + self.title <> 'x'",
])
def test_arithmetic_on_an_operand_that_is_not_a_number_is_not_evaluated(body, monkeypatch):
    evaluated = []
    monkeypatch.setattr(invariant_rules, "_holds", lambda *args: evaluated.append(args) or True)
    case = _case(body)
    assert not evaluated
    assert "values" not in case
    assert _NOT_EVALUATED in case["reason"]


def test_the_screen_refuses_what_does_not_parse():
    assert not invariant_rules._bounded("v +", {"pages": "int"}, "pages")


@pytest.mark.parametrize("expression", [
    "v ** v > 1", "2 ** v ** v > 1", "v << v > 1", "1 << v > 1", "v >> 1 > 1",   # powers and shifts, never
    "'%1000000000d' % v != 'x'",                                               # formatting builds a string
    "v * [1] != 'x'", "v @ v > 1", "v | v > 1", "True * v > 1",
    " * ".join(["v"] * 40) + " > 1",                                           # too many operations
])
def test_the_screen_refuses_powers_shifts_and_long_arithmetic(expression):
    assert not invariant_rules._bounded(expression, {"pages": "int"}, "pages")


@pytest.mark.parametrize("body, values", [
    ("self.pages * 2 > 10", {"pages": 0}),
    ("self.price + 1 > 0", {"price": -1.0}),
    ("self.pages * self.pages > 4", {"pages": 0}),
    ("self.pages - 1 > 0", {"pages": 0}),
    ("self.pages / 2 > 1", {"pages": 0}),
    ("self.pages * 100000000000000000000 > 1", {"pages": 0}),
    ("self.pages > 0 and self.pages < 10", {"pages": 0}),
    ("self.pages + self.price > 3", {"pages": 0, "price": 0.0}),
    ("self.title <> 'x'", {"title": "x"}),
    ("self.title.matches('[A-Z]+')", {"title": ""}),
    ("self.inPrint = true", {"inPrint": False}),
    ("self.printed <= self.sold", {"printed": "2026-01-02", "sold": "2026-01-01"}),
    ("self.pages > 5 implies self.price > 2", {"pages": 1_000_000, "price": 0.0}),  # checked at commit only
])
def test_ordinary_rules_give_the_cases_they_gave_before(body, values):
    assert _case(body).get("values") == values


@pytest.mark.parametrize("body, valid", [
    ("self.price * 2 > 100", lambda v: v["price"] * 2 > 100),
    ("self.pages < 5 implies self.price > 200", lambda v: v["pages"] >= 5 or v["price"] > 200),
])
def test_a_rule_checked_at_commit_has_valid_values_too(body, valid):
    """The probe's usual sample broke such a rule, so neither the class nor the rule was tested."""
    [values] = valid_values(_model(body))["Book"]
    assert valid(values)


def test_a_rule_that_cannot_be_evaluated_here_leaves_the_valid_values_of_the_others():
    [values] = valid_values(_model("self.pages > 10", "self.title.size() > 3"))["Book"]
    assert values["pages"] > 10


_HEX = "0x" + "f" * 200


@pytest.mark.parametrize("body", [
    "self.title.matches('(?:(?:(?:x?){300}){300}){300}')",            # 27 million empty iterations, 5 GB
    "self.title.matches('(?:x?){60000}')",
    "self.title.matches('" + "(" * 30 + "x?|x??" + ")*" * 30 + "y')",  # exponential in the nesting
    "self.title.matches('" + "(?:" * 30 + "x?" + ")+" * 30 + "y')",
    "self.title.matches('(?:(?:(?:(?:x?){60000}){60000})?){60000}') and self.pages > 0",
    "self.title.matches('(?:x??|x?){30}y')",                           # two ways through, thirty times
    "self.title.matches('(?:(?:(?:$){300}){300}){300}')",              # nothing to choose, only to repeat
    "self.title.matches('" + "(?:ab|cd|ef|gh|ij|kl|mn|op|qr|st)" * 5 + "')",
    "self.title.matches('(?=(?:(?:x?){300}){300})x?')",                # inside a lookahead
    "self.title.matches('(?>(?:(?:x?){300}){300})')",                  # inside an atomic group
    "self.title.matches('(x)?(?(1)(?:(?:y?){300}){300}|z)')",          # a construct the estimate does not read
    "self.title.matches('" + "a" * 2500 + "')",                        # longer than a pattern is allowed
    "self.title.matches('(')",                                         # not a pattern
    # ``re.fullmatch`` typed into the rule, on a subject its author chose
    "re.fullmatch('(a+)+$', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!') is None and self.pages > 0",
    "re.fullmatch('(a+)+$', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!' , 0) is None and self.title <> 'a'",
    # a rule with a literal is tried on that literal, here the pattern's own text
    "self.title <> re.fullmatch('(.+)+\\n|aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', v)",
    # a literal with no digit limit: 16 of them multiplied took 20 s at 100 000 digits each
    f"self.pages * {_HEX} > 1",
    f"self.pages * self.pages * {_HEX} * {_HEX} >= self.pages * 0",
    "self.pages + 10000000000000000000000000000000000000000000000000 > 1",
])
def test_a_slow_pattern_a_typed_match_or_a_huge_literal_is_not_evaluated(body, monkeypatch):
    evaluated = []
    monkeypatch.setattr(invariant_rules, "_holds", lambda *args: evaluated.append(args) or True)
    case = _case(body)
    assert not evaluated
    assert "values" not in case
    assert _NOT_EVALUATED in case["reason"]


def test_a_slow_pattern_takes_no_time_and_no_memory():
    rule_cases(_model("self.title.matches('[A-Z]+')"))  # imports and caches are not part of the measurement
    model = _model("self.title.matches('(?:(?:(?:x?){300}){300}){300}')",
                   "self.title.matches('(?:x?){4000000000}')",
                   "self.title.matches('" + "(" * 30 + "x?|x??" + ")*" * 30 + "y')")
    tracemalloc.start()
    try:
        cases = rule_cases(model)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5 * 1024 * 1024, f"evaluating the rules allocated {peak} bytes"
    assert [_NOT_EVALUATED in case["reason"] for case in cases] == [True, True, True]


@pytest.mark.parametrize("body, values", [
    ("self.title.matches('\\\\d{4}-\\\\d{2}-\\\\d{2}')", {"title": ""}),
    ("self.title.matches('\\\\d*')", {"title": "x"}),
    ("self.title.matches('[a-z0-9._%+-]{1,64}@([a-z0-9-]{1,63}\\\\.){1,8}[a-z]{2,24}')", {"title": ""}),
    ("self.title.matches('[A-Z][a-z]+( [A-Z][a-z]+)*')", {"title": ""}),
    ("self.title.matches('(\\\\d{3}-){2}\\\\d{4}')", {"title": ""}),
    ("self.title.matches('(\\\\+\\\\d{1,3})?[ -]?(\\\\(\\\\d+\\\\))?\\\\d{3,4}[ -]?\\\\d{3,4}')", {"title": ""}),
    ("self.title.matches('https?://[a-z0-9-]+(\\\\.[a-z0-9-]+)*(:\\\\d+)?(/[^?#]*)?(\\\\?[^#]*)?(#.*)?')", {"title": ""}),
    ("self.title.matches('(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*')", {"title": ""}),
    ("self.title.matches('[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')", {"title": ""}),
    ("self.title.matches('[A-Z]{2}[0-9]{4}') and self.pages > 0", {"pages": 0, "title": ""}),
    ("self.title.matches('.{0,100000}') and self.title <> 'x'", {"title": "x"}),
    ("self.title.matches('[A-Z]{3}[0-9]{5000}[a-z]{5000}')", {"title": ""}),
    ("-self.pages * 2 < 1", {"pages": -1}),
    ("self.pages * 1000000 < 5000000000", {"pages": 1000000}),
    ("self.pages < 100000000000000000000000000000000000000000000000000", {"pages": 10 ** 50}),  # compared, not multiplied
])
def test_ordinary_patterns_and_literals_give_the_cases_they_gave_before(body, values):
    case = _case(body)
    assert case.get("values") == values
    assert _NOT_EVALUATED not in case.get("reason", "")
