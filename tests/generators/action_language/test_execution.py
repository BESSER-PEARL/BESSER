"""The generated Python of a method body computes what the BAL code says: each test runs it."""
import asyncio
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DomainModel, FloatType, IntegerType, Property, StringType,
)
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators.action_language.PythonGenerator import bal_to_python
from besser.generators.action_language.RESTGenerator import bal_to_rest


def _account():
    account = Class("Account", {Property("n", IntegerType), Property("active", BooleanType),
                                Property("owner", StringType), Property("rate", FloatType)})
    return DomainModel("Bank", types={account}), account


def run(body: str, returns: str = "any", **attributes):
    """The value a method of Account with this body returns, for an account with these attributes."""
    model, account = _account()
    definition = parse_bal(model, account, "def f() -> %s {\n%s\n}" % (returns, body))
    record = SimpleNamespace(**{"n": 10, "active": True, "owner": "ana", "rate": 1.5, **attributes})
    space = {"_account_object": record, "Account": SimpleNamespace, "Any": object}
    exec(bal_to_rest(definition, "Account"), space)
    value = asyncio.run(space["f"](record))
    # the plain Python generator writes the same expressions
    exec(bal_to_python(definition), space)
    assert space["f"](record) == value
    return value


@pytest.mark.parametrize("expression, value", [
    ("-this.n + 10", 0),
    ("-1 + 2", 1),
    ("5 - -1 + 2", 8),
    ("-this.n * 2 - 1", -21),
    ("-(this.n + 10)", -20),
    ("- -this.n", 10),
    ("!this.active || this.n > 5", True),
    ("!this.active && this.n > 50", False),
    ("!(this.active && this.n > 50)", True),
    ("!!this.active", True),
])
def test_a_unary_operator_applies_to_its_operand_only(expression, value):
    """``-`` and ``!`` took the whole rest of the expression: ``-n + 10`` was computed as ``-(n + 10)``."""
    assert run(f"return {expression};") == value


def test_a_cast_applies_to_its_operand_only():
    """``(Account) this == this`` cast the comparison, which made its type Account instead of bool."""
    assert run("return (Account) this == this;", "bool") is True


@pytest.mark.parametrize("expression, value", [
    ("10 * 7 % 4", 2), ("7 % 4 * 10", 30), ("20 / 5 % 3", 1), ("1 + 7 % 4", 4),
])
def test_remainder_has_the_precedence_of_multiplication(expression, value):
    """``%`` bound tighter than ``*`` and ``/``: ``10 * 7 % 4`` was computed as ``10 * (7 % 4)``."""
    assert run(f"return {expression};") == value


@pytest.mark.parametrize("body, value", [
    ("return this.owner == 'eve' || this.owner == 'ana';", True),
    ("x = 'a'; y = 'b'; return y;", "b"),
    ("x = 'a'; y = \"b\"; return x;", "a"),
    ("return '';", ""),
    (r"return 'it\'s';", "it's"),
    (r"return 'say \"hi\"';", 'say "hi"'),
    ("return 'say \"hi\"';", 'say "hi"'),
    ('return "it\'s";', "it's"),
    (r'return "say \"hi\"";', 'say "hi"'),
    (r"return 'C:\\temp';", r"C:\temp"),
    ("return 'http://a//b';", "http://a//b"),
])
def test_a_string_ends_at_its_own_quote(body, value):
    """Two single-quoted strings on one line were read as one, up to the last apostrophe of the line, and an
    apostrophe in a double-quoted string ended the generated Python string."""
    assert run(body) == value
