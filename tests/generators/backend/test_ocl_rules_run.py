"""Each OCL construct a rule may use is enforced by the generated backend as OCL defines it.

``RULES`` gives, per rule, records that keep it and records that break it. The checks of the generated
``database.py`` run on them; one request per kind of rule shows that a break is refused with HTTP 422.
"""

import json
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.ocl_invariants import collect_invariants
from tests.generators.backend.conftest import _PREAMBLE

MANY = Multiplicity(0, "*")

# (context, rule, a record that keeps it, a record that breaks it), as Python over ``m``, the ORM module.
RULES = [
    # Logic, conditionals and variables
    ("Order", "if self.paid then self.total > 0 else self.total >= -1 endif", "o(paid=True, total=1)", "o(paid=True, total=0)"),
    ("Order", "let t = self.total in t > 5 and t < 9", "o(total=6)", "o(total=9)"),
    ("Order", "let big = self.lines->select(l | l.qty > 5) in big->isEmpty() or big->size() = 2",
     "o(lines=[l(9), l(8), l(1)])", "o(lines=[l(9), l(1)])"),
    # Empty values
    ("Order", "self.note <> null or self.paid", "o(note='x', paid=False)", "o(note=None, paid=False)"),
    ("Order", "self.shipped = null or self.shipped >= self.placed", "o(shipped=None, placed=d(2))",
     "o(shipped=d(1), placed=d(2))"),
    ("Order", "not self.note.oclIsUndefined()", "o(note='')", "o(note=None)"),
    ("Order", "self.note->notEmpty()", "o(note='x')", "o(note=None)"),
    # Iterators
    ("Order", "self.lines->forAll(l | l.qty > 0)", "o(lines=[l(1), l(2)])", "o(lines=[l(1), l(0)])"),
    ("Order", "self.lines->forAll(qty > 0)", "o(lines=[])", "o(lines=[l(0)])"),
    ("Order", "self.lines->forAll(a, b | a <> b implies a.qty <> b.qty)", "o(lines=[l(1), l(2)])", "o(lines=[l(2), l(2)])"),
    ("Order", "self.lines->exists(l | l.qty > 1)", "o(lines=[l(1), l(2)])", "o(lines=[l(1)])"),
    ("Order", "self.lines->one(l | l.qty > 1)", "o(lines=[l(1), l(2)])", "o(lines=[l(3), l(2)])"),
    ("Order", "self.lines->reject(l | l.qty > 1)->size() = 1", "o(lines=[l(1), l(2)])", "o(lines=[l(2)])"),
    ("Order", "self.lines->any(l | l.qty > 1).price < 5", "o(lines=[l(1, 9), l(2, 3)])", "o(lines=[l(2, 9)])"),
    ("Order", "self.lines->sortedBy(l | l.price)->first().qty = 1", "o(lines=[l(2, 9), l(1, 3)])", "o(lines=[l(1, 9), l(2, 3)])"),
    ("Order", "self.lines->isUnique(l | l.qty + 1)", "o(lines=[l(1), l(2)])", "o(lines=[l(2), l(2)])"),
    ("Order", "self.lines->isUnique(l | l.qty)", "o(lines=[l(1), l(2)])", "o(lines=[l(2), l(2)])"),
    ("Order", "self.total = self.lines->collect(l | l.qty * l.price)->sum()", "o(total=0.3, lines=[l(1, 0.1), l(2, 0.1)])",
     "o(total=5, lines=[l(1, 4)])"),
    ("Customer", "self.orders->forAll(o | o.lines->exists(l | l.price > o.total))",
     "c(orders=[o(total=1, lines=[l(1, 2)])])", "c(orders=[o(total=2, lines=[l(1, 2)])])"),
    # Collections
    ("Order", "self.lines.qty->max() < 5 and self.lines.qty->min() > 1", "o(lines=[l(2), l(4)])", "o(lines=[l(1), l(4)])"),
    ("Order", "self.lines.qty->sum() <= 5", "o(lines=[l(2), l(3)])", "o(lines=[l(2), l(4)])"),
    ("Order", "self.lines.qty->asSet()->size() = 2", "o(lines=[l(2), l(2), l(3)])", "o(lines=[l(2), l(2)])"),
    ("Order", "self.lines.qty->count(2) = 1", "o(lines=[l(2), l(3)])", "o(lines=[l(2), l(2)])"),
    ("Order", "self.lines.qty->includesAll(Set{1, 2})", "o(lines=[l(1), l(2), l(3)])", "o(lines=[l(1), l(3)])"),
    ("Order", "self.lines.qty->excludesAll(Set{1, 2})", "o(lines=[l(3)])", "o(lines=[l(1), l(3)])"),
    ("Order", "self.lines.qty->excluding(1)->size() = 1", "o(lines=[l(1), l(3)])", "o(lines=[l(3), l(3)])"),
    ("Order", "self.lines.qty->including(1)->size() = 2", "o(lines=[l(3)])", "o(lines=[l(3), l(3)])"),
    ("Order", "self.lines.qty->union(Bag{1})->intersection(Set{1, 3})->size() = 2", "o(lines=[l(3), l(4)])", "o(lines=[l(4)])"),
    ("Order", "self.lines.qty->asSequence()->at(2) = 7 and self.lines.qty->last() = 7", "o(lines=[l(3), l(7)])", "o(lines=[l(7), l(3)])"),
    ("Order", "Sequence{1..5}->includes(self.lines->size())", "o(lines=[l(1)])", "o(lines=[])"),
    # Strings and numbers
    ("Customer", "self.name.size() >= 2 and self.name.toUpper() <> 'NO'", "c(name='Ann')", "c(name='No')"),
    ("Customer", "self.name.substring(1, 1).toUpper() = self.name.at(1)", "c(name='Ann')", "c(name='ann')"),
    ("Customer", "self.name.indexOf('@') = 0 and self.name + '!' <> '!'", "c(name='Ann')", "c(name='a@b')"),
    ("Customer", "self.name.toLower() <> 'o\\'brien'", "c(name='Ann')", 'c(name="O\'Brien")'),
    ("Line", "self.qty.mod(3) = -1 and self.qty.div(3) = -2", "l(-7)", "l(7)"),
    ("Line", "(self.price / self.qty).round() = 3 and self.price.floor() = 5", "l(2, 5.4)", "l(2, 6.4)"),
    ("Line", "(-self.qty).abs().max(3) = 4", "l(4)", "l(2)"),
    # Enumerations and dates
    ("Order", "self.status <> Status::CLOSED", "o(status=m.Status.OPEN)", "o(status=m.Status.CLOSED)"),
    ("Order", "self.status = 'OPEN'", "o(status=m.Status.OPEN)", "o(status=m.Status.CLOSED)"),
    ("Order", "Set{Status::OPEN, Status::PAID}->includes(self.status)", "o(status=m.Status.PAID)", "o(status=m.Status.CLOSED)"),
    ("Order", "self.status = Status::PAID implies self.shipped <> null", "o(status=m.Status.OPEN)", "o(status=m.Status.PAID)"),
    ("Order", "self.placed >= '2026-01-02'", "o(placed=d(2))", "o(placed=d(1))"),
    ("Order", "self.placed <= Date::today().addDays(1)", "o(placed=d(2))", "o(placed=date(9000, 1, 1))"),
    ("Order", "self.shipped <= self.placed.addDays(3)", "o(placed=d(2), shipped=d(5))", "o(placed=d(2), shipped=d(6))"),
    # Types, hierarchies and association classes
    ("Order", "self.oclIsKindOf(Rush) implies self.oclAsType(Rush).fee > 0", "m.Rush(fee=1)", "m.Rush(fee=0)"),
    ("Order", "self.oclIsTypeOf(Order)", "o()", "m.Rush(fee=1)"),
    ("Customer", "self->closure(c | c.referrer)->excludes(self)", "c(referrer=c())", "loop()"),
    ("Wish", "self.fan.name <> 'x' and self.rank > 0", "m.Wish(fan=c(name='a'), rank=1)", "m.Wish(fan=c(name='x'), rank=1)"),
]


def _model(rules=RULES) -> DomainModel:
    status = Enumeration("Status", {EnumerationLiteral(name) for name in ("OPEN", "PAID", "CLOSED")})
    customer = Class("Customer", {Property("name", StringType)})
    order = Class("Order", {
        Property("total", FloatType, is_optional=True), Property("paid", BooleanType, is_optional=True),
        Property("status", status, is_optional=True), Property("placed", DateType, is_optional=True),
        Property("shipped", DateType, is_optional=True), Property("note", StringType, is_optional=True),
    })
    rush = Class("Rush", {Property("fee", FloatType)})
    line = Class("Line", {Property("qty", IntegerType), Property("price", FloatType, is_optional=True)})
    product = Class("Product", {Property("code", StringType)})
    wishes = BinaryAssociation("wishes", {Property("fan", customer, multiplicity=MANY),
                                          Property("wanted", product, multiplicity=MANY)})
    wish = AssociationClass("Wish", {Property("rank", IntegerType)}, wishes)
    optional = Multiplicity(0, 1)
    associations = {
        BinaryAssociation("places", {Property("customer", customer, multiplicity=optional),
                                     Property("orders", order, multiplicity=MANY)}),
        BinaryAssociation("has", {Property("order", order, multiplicity=optional), Property("lines", line, multiplicity=MANY)}),
        BinaryAssociation("refers", {Property("referrer", customer, multiplicity=optional),
                                     Property("referred", customer, multiplicity=MANY)}),
        wishes,
    }
    classes = {cls.name: cls for cls in (customer, order, rush, line, product, wish)}
    constraints = {Constraint(f"r{i}", classes[context], f"context {context} inv r{i}: {rule}", "OCL")
                   for i, (context, rule, _, _) in enumerate(rules)}
    return DomainModel("Shop", types={status, *classes.values()}, associations=associations,
                       generalizations={Generalization(order, rush)}, constraints=constraints)


def _run(model, folder, code):
    pytest.importorskip("httpx")
    BackendGenerator(model=model, output_dir=str(folder)).generate()
    run = subprocess.run([sys.executable, "-c", _PREAMBLE + textwrap.dedent(code)], cwd=str(folder),
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


CHECKS = """
    from datetime import date
    import database, sql_alchemy as m
    o, c, d = m.Order, m.Customer, lambda day: date(2026, 1, day)

    def l(qty, price=1.0):
        return m.Line(qty=qty, price=price)

    def loop():
        first, second = c(name="a"), c(name="b")
        first.referrer, second.referrer = second, first
        return first

    checks = {name: check for _, name, _, check in database.OCL_INVARIANTS}
    answers = {}
    for name, *records in RULES:
        answers[name] = [name in checks and checks[name](eval(record)) for record in records]
    print(json.dumps(answers))
"""


def test_every_rule_holds_and_breaks_as_ocl_defines_it(tmp_path):
    records = [(f"r{i}", keeps, breaks) for i, (_, _, keeps, breaks) in enumerate(RULES)]
    schemas_check = [name for name, *_ in records if name not in
                     {invariant["name"] for invariant in collect_invariants(_model())}]
    assert schemas_check == [], "every rule of the table is one the commit check enforces"
    answers = _run(_model(), tmp_path, f"\n    RULES = {records!r}\n" + CHECKS)
    wrong = {RULES[i][1]: answers[f"r{i}"] for i in range(len(RULES)) if answers[f"r{i}"] != [True, False]}
    assert wrong == {}


REQUESTS = """
    def send(path, **body):
        response = client.post(path, json=body)
        return response.status_code, response.json()

    order = send("/order/", total=5, status="OPEN", placed="2026-01-31")[1]["order"]["id"]
    print(json.dumps({
        "closed": send("/order/", total=5, status="CLOSED", placed="2026-01-31"),
        "early": send("/order/", total=5, status="OPEN", placed="2025-01-31"),
        "line": send("/line/", qty=1, order=order)[0],
        "empty line": send("/line/", qty=0, order=order),
    }))
"""


def test_a_request_that_breaks_a_rule_is_refused_and_told_which(tmp_path):
    rules = [("Order", "self.status = 'OPEN' and self.placed > '2026-01-01'", "", ""),
             ("Order", "self.lines->forAll(l | l.qty > 0)", "", "")]
    model = _model(rules)
    next(rule for rule in model.constraints if rule.name == "r1").description = "Every line needs a quantity"
    answers = _run(model, tmp_path, REQUESTS)
    assert answers["line"] == 200
    assert (answers["closed"][0], answers["early"][0], answers["empty line"][0]) == (422, 422, 422)
    assert "breaks the rule r0: context Order inv r0: self.status = 'OPEN'" in str(answers["closed"][1])
    assert "breaks the rule r1: Every line needs a quantity" in str(answers["empty line"][1])


def test_a_rule_with_an_enumeration_and_null_is_refused_on_every_route(tmp_path):
    rule = "self.status = Status::PAID implies self.shipped <> null"
    answers = _run(_model([("Order", rule, "", "")]), tmp_path, """
        opened, paid = {"status": "OPEN"}, {"status": "PAID"}
        sent = [client.post("/order/", json=opened), client.post("/order/", json={**paid, "shipped": "2026-01-31"}),
                client.post("/order/", json=paid), client.put("/order/1/", json=paid),
                client.post("/order/bulk/", json=[opened, paid]), client.put("/order/1/", json={**paid, "shipped": None})]
        print(json.dumps([[answer.status_code for answer in sent], sent[3].json()["detail"]]))
    """)
    assert answers == [[200, 200, 422, 422, 422, 422], f"Order 1 breaks the rule r0: context Order inv r0: {rule}"]


def test_the_helpers_are_written_only_for_the_rules_that_need_them(tmp_path):
    BackendGenerator(model=_model([("Order", "self.lines->isUnique(qty)", "", "")]), output_dir=str(tmp_path)).generate()
    database = (tmp_path / "database.py").read_text(encoding="utf-8")
    assert "def _is_unique(" in database
    assert "def _closure(" not in database and "import datetime" not in database


@pytest.mark.parametrize("rule", [
    "Order.allInstances()->size() < 100",
    "self.name.toInteger() > 0",
    "self.orders->select(o | o.total > 1)->forAll(o | o.foo() > 1)",
])
def test_a_rule_outside_the_subset_keeps_its_todo(rule):
    assert collect_invariants(_model([("Customer", rule, "", "")])) == []
