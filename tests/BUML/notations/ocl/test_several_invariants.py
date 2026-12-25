"""``context C inv a: ... inv b: ...`` is one text with two invariants.

The grammar accepts it, but the visitor returned a list that ``OCLConstraint`` refused with a
``TypeError``: the editor's validation answered "An unexpected error occurred" and every
generation of the project failed with 500.
"""

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl, split_invariants


@pytest.fixture
def model():
    return DomainModel("Bank", types={Class("Account", attributes={Property("n", IntegerType)})})


def test_parse_ocl_asks_for_one_invariant(model):
    with pytest.raises(BOCLSyntaxError, match="several conditions"):
        parse_ocl("context Account inv a: self.n > 0 inv b: self.n < 100", model)


def test_split_invariants_repeats_the_header(model):
    rules = split_invariants("context Account inv a: self.n > 0 inv b: self.n < 100 inv: self.n <> 5")

    assert rules == [
        "context Account inv a: self.n > 0",
        "context Account inv b: self.n < 100",
        "context Account inv: self.n <> 5",
    ]
    for rule in rules:
        parse_ocl(rule, model)


def test_a_comment_stays_with_its_invariant():
    text = "context Account\n  inv a: self.n > 0 -- not inv empty\n  inv b: self.n < 100 -- small"

    assert split_invariants(text) == [
        "context Account\n  inv a: self.n > 0 -- not inv empty",
        "context Account inv b: self.n < 100 -- small",
    ]


@pytest.mark.parametrize("text", [
    "context Account inv a: self.n > 0",
    "context Account inv a: self.name = 'x inv y: z' -- inv",
    "context Account inv a: self.n > inv b: self.n < 100",
    "context Account::f(inv: int) pre: inv > 0",
    "",
])
def test_any_other_text_is_left_alone(text):
    assert split_invariants(text) == [text]


def test_a_comment_line_above_an_invariant_goes_with_it(model):
    """It went with the invariant before, although a rule is explained above it."""
    text = "context Account\n-- why a\ninv a: self.n > 0 -- more on a\n-- why b\n\n-- also b\n inv b: self.n < 100"

    rules = split_invariants(text)

    assert rules == [
        "context Account\n-- why a\ninv a: self.n > 0 -- more on a",
        "context Account -- why b\n\n-- also b\n inv b: self.n < 100",
    ]
    assert [parse_ocl(rule, model).expression for rule in rules] == ["self.n > 0", "self.n < 100"]


def test_a_double_minus_in_a_string_does_not_stop_the_split():
    rules = split_invariants("context Account inv a: self.name <> 'x--y' inv b: self.n < 100")

    assert rules == ["context Account inv a: self.name <> 'x--y'", "context Account inv b: self.n < 100"]
