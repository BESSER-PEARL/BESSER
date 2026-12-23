"""The generated Python of a method body computes what the BAL code says: each test runs it."""
import asyncio
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DomainModel, FloatType, IntegerType, Multiplicity, Property, StringType,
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


@pytest.mark.parametrize("returns, body, value", [
    ("float", "return this.rate * this.n % 4;", 3.0),
    ("float", "return this.rate % 1;", 0.5),
    ("float", "return this.n % this.rate;", 1.0),
    ("float", "x: float = 7.5 / 2.0 % 2; return x;", 1.75),
    ("float", "x = this.rate * this.n % 4; return x;", 3.0),
    ("int", "return this.n * 3 % 4;", 2),
    ("int", "x = this.n % 4; return x;", 2),
])
def test_the_remainder_of_a_float_is_a_float(returns, body, value):
    """It was typed int, so ``rate * n % 4`` was refused where a float is expected."""
    assert run(body, returns) == value


def test_the_remainder_of_a_float_is_no_int():
    with pytest.raises(ValueError, match="returns float rather than int"):
        run("return this.rate % 4;", "int")


@pytest.mark.parametrize("returns, body, value", [
    ("float", "x = this.rate * 2; return x;", 3.0),
    ("float", "x = this.rate * this.n * 2; return x;", 30.0),
    ("float", "x = this.rate + 1; return x;", 2.5),
    ("float", "x = this.rate - 1; y = x + 1; return y;", 1.5),
    ("str", 'x = "a" + "b"; return x;', "ab"),
    ("str", 'return "a" + "b" + 1;', "ab1"),
])
def test_a_variable_takes_the_type_of_an_operation(returns, body, value):
    """The result of a float operation or a concatenation had the type class for its type, not an instance,
    so assigning it to a new variable or using it in a further operation was refused."""
    assert run(body, returns) == value


@pytest.mark.parametrize("expression", ['"a" - 1', '"a" + "b" - 1', '1 - "a"'])
def test_a_subtraction_with_a_string_is_reported(expression):
    """The parser returned nothing for it, so the message did not name the operation."""
    with pytest.raises(ValueError, match="side of a minus operation is not a number"):
        run(f"return {expression};")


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


@pytest.mark.parametrize("body, value", [
    ("return this.n > 5 ? 'big' : 'small';", "big"),
    ("return this.n > 50 ? 'big' : 'small';", "small"),
    ("return this.n > 50 ? 1 : this.n > 5 ? 2 : 3;", 2),
    ("x = (this.n > 50 ? 1 : 2) + 1; return x;", 3),
    ("if (this.active ? this.n > 50 : true) { return 1; } return 0;", 0),
    ("return this.n ?? 3;", 10),
    ("return (this.n ?? 3) + 1;", 11),
    ("x = this instanceof Account; return x;", True),
    ("return int[]{1..4};", [1, 2, 3, 4]),
    ("x = int[]{this.n..this.n + 2}; return x[2];", 12),
])
def test_a_documented_expression_has_its_value(body, value):
    """Ternary, ``??``, ``instanceof`` and ranges were generated with a Python list around each operand:
    ``c ? 1 : 2`` was ``['1'] if ['c'] else ['2']``, always the list of the first branch's source text."""
    assert run(body) == value


def test_null_takes_the_right_side_of_the_null_coalescing_operator():
    assert run("return this.n ?? 3;", n=None) == 3
    assert run("return this.n ?? 3;", n=0) == 0
    assert run("return (this.n ?? null) ?? 7;", n=None) == 7


def test_the_left_side_of_the_null_coalescing_operator_runs_once():
    """It was written twice, so a call with an effect had it twice."""
    model, account = _account()
    code = "def f() -> int { def g() -> int { return 1; } return g() ?? 2; }"
    assert bal_to_rest(parse_bal(model, account, code), "Account").count("await g()") == 1


@pytest.mark.parametrize("body, value", [
    ("s = 0; for (x in int[]{1, 2, 3}) { s = s + x; } return s;", 6),
    ("s = 0; for (x in int[]{1..4}) { s = s + x; } return s;", 10),
    ("s = 0; for (i in int[]{1..3}) { for (j in int[]{1..2}) { t = 0; } s = s + i; } return s;", 6),
    ("i = 0; for (x in int[]{5..7}) { i = i + 1; } return i;", 3),
    ("s = 0; for (x in int[]{1..2}) { s = s + x; } for (x in int[]{1..3}) { s = s + x; } return s;", 9),
    ("s = 0; for (x in int[]{1..3}, y in int[]{10, 20}) { s = s + x * y; } return s;", 50),
    ("s = 0; xs: any = int[]{1..3}; for (x in xs) { last = x; s = s + 1; } return s;", 3),
])
def test_a_loop_visits_its_sequences(body, value):
    """The type checker refused a loop over a sequence literal or a range and accepted one over a number.
    Every iterator read the first sequence, the loops shared an index ``i`` with the method's own variables,
    and a second loop with the same variable name crashed the generator."""
    assert run(body) == value


def test_a_loop_over_a_number_is_refused():
    with pytest.raises(ValueError, match="Iterator over a non-sequence type"):
        run("for (x in this.n) { y = x; } return 0;")


@pytest.mark.parametrize("body, reason", [
    ("for (x in this.tags) { y = x; } return 0;", "Iterator over a non-sequence type"),
    ("return this.tags.size();", "No method named size for instances of type str"),
])
def test_an_attribute_with_several_values_is_no_sequence(body, reason):
    """The backend stores one value for it, so the loop visited the characters of that text."""
    tagged = Class("Tagged", {Property("tags", StringType, multiplicity=Multiplicity(0, "*"))})
    code = "def f() -> int { %s }" % body
    with pytest.raises(ValueError, match=reason):
        bal_to_rest(parse_bal(DomainModel("M", types={tagged}), tagged, code), "Tagged")
