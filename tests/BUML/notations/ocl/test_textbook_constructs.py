"""The constructs an OCL textbook uses are read, printed back the same, or refused with what to write."""

import random

import pytest

from besser.BUML.metamodel.ocl.walk import walk
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, IntegerType, Method, Multiplicity, Parameter, Property, StringType,
)
from besser.BUML.notations.ocl.api import parse_ocl
from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError
from besser.BUML.notations.ocl.pretty_printer import pretty_print


def _shop() -> DomainModel:
    many, one, optional = Multiplicity(0, "*"), Multiplicity(1, 1), Multiplicity(0, 1)
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("PAID")})
    customer = Class("Customer", {Property("name", StringType), Property("age", IntegerType),
                                  Property("vip", BooleanType), Property("born", DateType)})
    order = Class("Order", {Property("total", FloatType), Property("note", StringType, is_optional=True),
                            Property("status", status), Property("placed", DateType)},
                  {Method("pay", parameters=[Parameter("amount", FloatType)], type=BooleanType)})
    line = Class("Line", {Property("qty", IntegerType), Property("price", FloatType)})
    product = Class("Product", {Property("code", StringType)})
    wishes = BinaryAssociation("wishes", {Property("fan", customer, multiplicity=many),
                                          Property("wanted", product, multiplicity=many)})
    wish = AssociationClass("Wish", {Property("rank", IntegerType)}, wishes)
    associations = {
        BinaryAssociation("places", {Property("customer", customer, multiplicity=one),
                                     Property("orders", order, multiplicity=many)}),
        BinaryAssociation("has", {Property("order", order, multiplicity=one), Property("lines", line, multiplicity=many)}),
        BinaryAssociation("of", {Property("product", product, multiplicity=optional),
                                 Property("sold", line, multiplicity=many)}),
        wishes,
    }
    return DomainModel("Shop", types={status, customer, order, line, product, wish}, associations=associations)


SHOP = _shop()


def _parse(context: str, rule: str):
    return parse_ocl(f"context {context} inv: {rule}", SHOP).ast


def _shape(tree) -> list:
    """The nodes of ``tree`` in post-order, each with what sets it apart: two trees with one shape are the same."""
    return [(type(node).__name__, str(getattr(node, "operation", None)), str(getattr(node, "name", None)),
             str(getattr(node, "value", None)), len(getattr(node, "arguments", None) or [])) for node in walk(tree)]


@pytest.mark.parametrize("context, rule, printed", [
    ("Order", "self.note <> null", "self.note <> null"),
    ("Order", "self.status = Status.OPEN", "self.status = Status::OPEN"),
    ("Order", "self.status = 'OPEN'", "self.status = Status::OPEN"),
    ("Order", "let t = self.total in t > 1 and t < 9", "self.total > 1 and self.total < 9"),
    ("Order", "let t : Real = self.total, d = t * 2 in d > 1", "self.total * 2 > 1"),
    ("Order", "self.lines->isUnique(l | l.product)", "self.lines->isUnique(product)"),
    ("Order", "self.lines->forAll(l : Line | l.qty > 0)", None),
    ("Order", "self.lines->forAll(a, b | a <> b implies a.product <> b.product)", None),
    ("Order", "self.lines->one(l | l.qty > 1)", None),
    ("Order", "self.lines->any(l | l.qty > 1).price > 0", None),
    ("Order", "self.lines->sortedBy(l | l.price)->first().qty > 0", None),
    ("Order", "self.lines->collect(l | l.qty * l.price)->sum() = self.total", None),
    ("Order", "self.lines->select(l | l.qty > 1)->excluding(self.lines->first())->isEmpty()", None),
    ("Customer", "Set{1, 2, 3}->includes(self.age)", "Set{1, 2, 3}->includes(self.age)"),
    ("Customer", "Sequence{1..5}->includes(self.age)", "Sequence{1..5}->includes(self.age)"),
    ("Customer", 'self.name = "Ann"', "self.name = 'Ann'"),
    ("Order", "self.total < 1.5e3", None),
    ("Wish", "self.fan.age > 3 and self.wanted.code <> 'x'", None),
])
def test_a_textbook_construct_is_read_and_printed(context, rule, printed):
    tree = _parse(context, rule)
    text = pretty_print(tree)
    if printed is not None:
        assert text == printed
    assert _shape(_parse(context, text)) == _shape(tree)


def test_or_is_read_before_xor():
    tree = _parse("Customer", "self.vip or self.age > 3 xor self.age > 5")
    assert tree.operation == "xor" and pretty_print(tree) == "self.vip or self.age > 3 xor self.age > 5"
    assert pretty_print(_parse("Customer", "self.vip or (self.age > 3 xor self.age > 5)")).endswith("(self.age > 3 xor self.age > 5)")


def test_a_letter_a_rule_cannot_have_is_named_once():
    with pytest.raises(BOCLSyntaxError) as raised:
        _parse("Customer", "self.größe > 3")
    assert str(raised.value).count("only the letters a to z") == 1 and "Unexpected" not in str(raised.value)


def test_an_ordering_is_read_before_an_equality():
    for rule in ("self.vip = self.age > 3", "self.age > 3 = self.vip"):
        tree = _parse("Customer", rule)
        assert tree.operation == "=" and pretty_print(tree) == rule
    assert pretty_print(_parse("Customer", "self.vip = (self.vip <> true)")) == "self.vip = (self.vip <> true)"


@pytest.mark.parametrize("context, rule, said", [
    ("Customer", "self.agee > 3", "Property 'agee' not found in context 'Customer'"),
    ("Customer", "self.age => 3", "Write '>='"),
    ("Customer", "self.age =< 3", "Write '<='"),
    ("Customer", "self.age == 3", "a single '='"),
    ("Customer", "self.age != 3", "Write '<>'"),
    ("Customer", "self.vip && self.age > 3", "Write 'and'"),
    ("Order", "self.total mod 2 = 0", "mod(2)"),
    ("Order", "self.lines->iterate(l; acc : Real = 0 | acc + l.price) > 0", "->sum()"),
    ("Order", "self.lines->foo(l | l.qty > 0)", "foo"),
    ("Order", "self.status = Status::OPN", "It has: OPEN, PAID"),
    ("Customer", "self.Wish->notEmpty()", "context Wish"),
])
def test_what_is_refused_says_what_to_write(context, rule, said):
    with pytest.raises(BOCLSyntaxError) as refused:
        _parse(context, rule)
    message = str(refused.value)
    assert said in message
    assert "mismatched input" not in message and "no viable alternative" not in message


def test_the_same_advice_is_given_once():
    with pytest.raises(BOCLSyntaxError) as refused:
        _parse("Order", "self.lines->iterate(l; acc : Real = 0 | acc + l.price) > 0")
    assert str(refused.value).count("is not supported") == 1


@pytest.mark.parametrize("rule, value_of", [("let a = 1 in let a = 2 in self.age > a", "2"),
                                            ("let a = 1 in self.age > a and (let a = 2 in self.age < a)", "1")])
def test_an_inner_let_hides_the_outer_one(rule, value_of):
    assert f"self.age > {value_of}" in pretty_print(_parse("Customer", rule))


def test_a_let_value_keeps_its_meaning_inside_an_iterator_with_the_same_name():
    """Written out, ``o.age`` of the outer object must not become the age of the loop variable."""
    with pytest.raises(BOCLSyntaxError):
        _parse("Order", "self.lines->forAll(l | let q = l.qty in self.lines->exists(l | l.qty > q))")


def test_pre_and_post_conditions_with_names_and_a_return_type():
    contract = parse_ocl("context Order::pay(amount : Real) : Boolean post paid: self.total = self.total@pre - amount", SHOP)
    assert "@pre" in pretty_print(contract.ast)


# ----------------------------------------------------------------------
# Random rules
# ----------------------------------------------------------------------
_NUMBERS = {"Customer": ["age"], "Order": ["total"], "Line": ["qty", "price"]}
_TEXTS = {"Customer": ["name"], "Order": ["note"], "Product": ["code"]}
_ONE = {"Order": [("customer", "Customer")], "Line": [("order", "Order"), ("product", "Product")]}
_MANY = {"Customer": [("orders", "Order")], "Order": [("lines", "Line")]}


class _RandomRule:
    """Builds valid rules; ``scope`` holds ``(text, class)`` of what a rule can navigate from."""

    def __init__(self, seed: int):
        self.random = random.Random(seed)
        self.variables = 0

    def boolean(self, scope, depth) -> str:
        pick = self.random.choice
        if depth == 0:
            return f"{self.number(scope, 0)} {pick(['=', '<>', '<', '<=', '>', '>='])} {self.number(scope, 0)}"
        shape = self.random.randrange(9)
        if shape == 0:
            return f"({self.boolean(scope, depth - 1)}) {pick(['and', 'or', 'xor', 'implies'])} ({self.boolean(scope, depth - 1)})"
        if shape == 1:
            return f"{self.boolean(scope, depth - 1)} {pick(['and', 'or'])} {self.boolean(scope, 0)}"
        if shape == 2:
            return f"not ({self.boolean(scope, depth - 1)})"
        if shape == 3:
            return (f"if {self.boolean(scope, depth - 1)} then {self.boolean(scope, depth - 1)} "
                    f"else {self.boolean(scope, depth - 1)} endif")
        if shape in (4, 5):
            many = self.collection(scope)
            if many:
                variable = self.variable()
                inner = [*scope, (variable, many[1])]
                return f"{many[0]}->{pick(['forAll', 'exists', 'one'])}({variable} | {self.boolean(inner, depth - 1)})"
        if shape == 8:  # `<` is read before `=`
            same = f"{self.number(scope, 0)} {pick(['<', '>='])} {self.number(scope, 0)}"
            return f"{same} {pick(['=', '<>'])} {pick([same, 'true', f'({self.boolean(scope, depth - 1)})'])}"
        if shape == 6:
            text = self.text(scope)
            if text:
                return pick([f"{text} <> null", f"{text}.size() > 2", f"{text}.toUpper() = 'A\\'B'", f"{text} <> 'x'"])
        return f"{self.number(scope, depth - 1)} {pick(['=', '<>', '<', '>='])} {self.number(scope, depth - 1)}"

    def variable(self) -> str:
        self.variables += 1
        return f"v{self.variables}"

    def of(self, scope, features):
        found = [(f"{base}.{name}", target) for base, cls in scope for name, target in features.get(cls, [])]
        return self.random.choice(found) if found else None

    def collection(self, scope):
        return self.of(scope, _MANY)

    def text(self, scope):
        found = [f"{base}.{name}" for base, cls in scope for name in _TEXTS.get(cls, [])]
        return self.random.choice(found) if found else None

    def number(self, scope, depth) -> str:
        pick = self.random.choice
        single = self.of(scope, _ONE)
        places = [*scope, single] if single else scope
        found = [f"{base}.{name}" for base, cls in places for name in _NUMBERS.get(cls, [])]
        simple = pick([*found, str(self.random.randrange(100)), "2.5"])
        if depth <= 0:
            return simple
        shape = self.random.randrange(6)
        if shape == 0:
            return f"({self.number(scope, depth - 1)} {pick('+-*/')} {self.number(scope, depth - 1)})"
        if shape == 1:
            return f"{self.number(scope, 0)} {pick('+-')} {self.number(scope, depth - 1)}"
        if shape == 2:
            return f"-{self.number(scope, 0)}"
        many = self.collection(scope)
        if shape in (3, 4) and many:
            variable = self.variable()
            inner = [*scope, (variable, many[1])]
            return pick([
                f"{many[0]}->size()",
                f"{many[0]}->select({variable} | {self.boolean(inner, depth - 1)})->size()",
                f"{many[0]}->collect({variable} | {self.number(inner, depth - 1)})->sum()",
            ])
        return simple


@pytest.mark.parametrize("seed", range(150))
def test_a_random_rule_survives_printing_and_reading(seed):
    maker = _RandomRule(seed)
    context = maker.random.choice(["Customer", "Order", "Line"])
    rule = maker.boolean([("self", context)], 3)
    tree = _parse(context, rule)
    text = pretty_print(tree)
    assert _shape(_parse(context, text)) == _shape(tree), f"{rule}\n{text}"
