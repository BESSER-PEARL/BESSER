"""A rule ``self.x = <value>`` on a derived attribute: the generated backend computes and stores the value.

It follows every route that writes a record it reads, also through links, and old records get it when the app starts.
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
from besser.generators.backend.ocl_invariants import collect_computed, collect_invariants
from besser.generators.rule_coverage import unchecked_rules
from tests.generators.backend.conftest import _PREAMBLE

RULES = {
    "amount": ("Line", "self.amount = self.qty * self.product.price"),
    "total": ("Invoice", "self.total = self.lines.amount->sum()"),
    "state": ("Invoice", "self.state = if self.lines->isEmpty() then State::EMPTY else if self.total > 100 then "
                         "State::BIG else State::SMALL endif endif"),
    "spent": ("Customer", "self.spent = self.invoices.total->sum()"),
    "used": ("Tag", "self.used = self.invoices->size()"),
    "size": ("Person", "self.size = 1 + self.members.size->sum()"),
    "holder": ("Card", "self.holder = self.owner.name"),
}


def _link(name, one, one_type, many, many_type, near=(1, 1), far=(0, "*")):
    return BinaryAssociation(name, {Property(one, one_type, multiplicity=Multiplicity(*near)),
                                    Property(many, many_type, multiplicity=Multiplicity(*far))})


def _model(rules=None) -> DomainModel:
    def cls(class_name, /, derived=(), **types):
        return Class(class_name, {Property(name, type_, is_derived=name in derived, is_optional=name in ("price", "amount"))
                                  for name, type_ in types.items()})

    state = Enumeration("State", {EnumerationLiteral(name) for name in ("EMPTY", "SMALL", "BIG")})
    customer = cls("Customer", ["spent"], name=StringType, spent=FloatType)
    invoice = cls("Invoice", ["total", "state"], number=StringType, total=FloatType, state=state)
    line = cls("Line", ["amount"], qty=IntegerType, amount=FloatType)
    rush = cls("RushLine", fee=FloatType)
    product = cls("Product", name=StringType, price=FloatType)
    tag = cls("Tag", ["used"], name=StringType, used=IntegerType)
    person = cls("Person", ["size"], name=StringType, size=IntegerType)
    card = Class("Card", {Property("code", StringType), Property("holder", StringType, is_derived=True, is_optional=True)})
    classes = {c.name: c for c in (customer, invoice, line, rush, product, tag, person, card)}
    rules = RULES if rules is None else rules
    return DomainModel(
        "Shop", types={state, *classes.values()}, generalizations={Generalization(line, rush)},
        associations={_link("buys", "customer", customer, "invoices", invoice, (0, 1)),
                      _link("has", "invoice", invoice, "lines", line), _link("of", "product", product, "lines", line),
                      _link("tagged", "invoices", invoice, "tags", tag, (0, "*")),
                      _link("leads", "lead", person, "members", person, (0, 1)),
                      _link("holds", "owner", person, "card", card, (0, 1), (0, 1))},
        constraints={Constraint(name, classes[context], f"context {context} inv {name}: {rule}", "OCL")
                     for name, (context, rule) in rules.items()})


START = """
    def send(method, path, body=None):
        return client.request(method, path, json=body).status_code

    def column(cls, name):
        return [record[name] for record in client.get(f"/{cls}/").json()]

    for name in ("ann", "bob"):
        send("POST", "/customer/", {"name": name})
    for name, price in (("pen", 10), ("ink", 20)):
        send("POST", "/product/", {"name": name, "price": price})
    for number, customer in (("a", 1), ("b", 2)):
        send("POST", "/invoice/", {"number": number, "customer": customer})
"""


@pytest.fixture
def run(run_generated_backend):
    return lambda script, rules=None: run_generated_backend(
        _model(rules), textwrap.dedent(START) + textwrap.dedent(script), uniform_responses=True)


def test_a_value_follows_each_way_to_change_what_it_reads(run):
    found = run("""
        found = [client.post("/line/", json={"qty": 2, "invoice": 1, "product": 1}).json()["line"]["amount"]]
        def step(*request):
            found.append([send(*request), column("invoice", "total"), column("invoice", "state"),
                          column("customer", "spent")])
        step("GET", "/line/1/")
        step("POST", "/line/bulk/", [{"qty": 1, "invoice": 1, "product": 2}, {"qty": 5, "invoice": 2, "product": 1}])
        step("POST", "/rushline/", {"qty": 4, "fee": 1, "invoice": 2, "product": 2})
        step("PUT", "/line/1/", {"qty": 2, "invoice": 2, "product": 2})
        step("PUT", "/product/2/", {"name": "ink", "price": 1})
        step("PUT", "/product/2/", {"name": "ink"})
        step("PUT", "/product/2/", {"name": "ink", "price": 1})
        step("PUT", "/invoice/2/", {"number": "b", "customer": 1})
        step("DELETE", "/line/1/")
        step("DELETE", "/line/bulk/", [2, 3])
        print(json.dumps(found))
    """)

    assert found == [
        20,
        [200, [20, 0], ["SMALL", "EMPTY"], [20, 0]],
        [200, [40, 50], ["SMALL", "SMALL"], [40, 50]],
        [200, [40, 130], ["SMALL", "BIG"], [40, 130]],
        [200, [20, 170], ["SMALL", "BIG"], [20, 170]],  # the line moved: both invoices change
        [200, [1, 56], ["SMALL", "SMALL"], [1, 56]],
        [200, [0, 50], ["SMALL", "SMALL"], [0, 50]],  # a line without a price has no amount
        [200, [1, 56], ["SMALL", "SMALL"], [1, 56]],
        [200, [1, 56], ["SMALL", "SMALL"], [57, 0]],
        [200, [1, 54], ["SMALL", "SMALL"], [55, 0]],
        [200, [0, 4], ["EMPTY", "SMALL"], [4, 0]],
    ]


def test_a_value_follows_links_of_every_kind(run):
    found = run("""
        found = []
        def step(cls, name, *request):
            found.append([send(*request), column(cls, name)])
        for name in "xy":
            send("POST", "/tag/", {"name": name})
        step("tag", "used", "PUT", "/invoice/1/", {"number": "a", "tags": [1, 2]})
        step("tag", "used", "PUT", "/invoice/1/", {"number": "a", "tags": [2]})
        step("tag", "used", "POST", "/invoice/2/tags/2/")
        step("tag", "used", "DELETE", "/invoice/2/tags/2/")
        step("tag", "used", "DELETE", "/invoice/1/")
        for name, lead in (("a", None), ("b", 1), ("c", 2)):
            send("POST", "/person/", {"name": name, "lead": lead})
        step("person", "size", "GET", "/person/1/")
        step("person", "size", "DELETE", "/person/3/")
        step("person", "size", "PUT", "/person/1/", {"name": "a", "lead": 2})
        send("POST", "/card/", {"code": "1", "owner": 1})
        send("POST", "/card/", {"code": "2"})
        holder = "card" if "card_id" in client.get("/person/1/").json()["person"] else None
        if holder:
            send("PUT", "/person/1/", {"name": "a", "card": 1})
        step("card", "holder", "GET", "/card/1/")
        step("card", "holder", *(("PUT", "/person/1/", {"name": "a", "card": 2}) if holder else
                                 ("PUT", "/card/1/", {"code": "1", "owner": 2})))
        found[-1].append(bool(holder))
        print(json.dumps(found))
    """)

    assert found[:5] == [[200, [1, 1]], [200, [0, 1]], [200, [0, 2]], [200, [0, 1]], [200, [0, 0]]]
    # Two people who lead each other have no size: refused, and nothing is stored.
    assert found[5:8] == [[200, [3, 2, 1]], [200, [2, 1]], [422, [2, 1]]]
    person_holds_the_key = found[9].pop()
    assert found[8:] == [[200, ["a", None]], [200, [None, "a"] if person_holds_the_key else ["b", None]]]


def test_a_change_computes_only_what_reads_it(run):
    found = run("""
        from sqlalchemy import event
        import database
        send("POST", "/line/bulk/", [{"qty": 1, "invoice": 1, "product": 1} for _ in range(600)])
        computed = []
        for index, (cls, name, value, *rest) in enumerate(database.COMPUTED):
            def counted(obj, value=value, name=name):
                computed.append(name)
                return value(obj)
            database.COMPUTED[index] = (cls, name, counted, *rest)
        def step(*request):
            computed.clear()
            return [send(*request), {name: computed.count(name) for name in sorted(set(computed))}]
        print(json.dumps([step("POST", "/line/", {"qty": 1, "invoice": 2, "product": 1}),
                          step("PUT", "/product/1/", {"name": "pencil", "price": 10}),
                          step("PUT", "/customer/1/", {"name": "anna"})]))
    """)

    # 600 other lines have the same product. The second round sees that the values settled.
    assert found[0][0] == 200 and all(count <= 3 for count in found[0][1].values())
    assert found[1:] == [[200, {}], [200, {}]]


@pytest.fixture
def start(tmp_path):
    """Generate the app of a model over the one before, with its records, and run a script on it: what it prints,
    and the log of the start with ``log=True``."""
    def start_with(model, script, log=False):
        BackendGenerator(model, output_dir=str(tmp_path), uniform_responses=True).generate()
        done = subprocess.run([sys.executable, "-c", _PREAMBLE + textwrap.dedent(script)], cwd=str(tmp_path),
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        found = json.loads(done.stdout.strip().splitlines()[-1])
        return (found, done.stderr) if log else found
    return start_with


def test_records_from_before_the_rules_get_their_values_when_the_app_starts(start):
    lines = textwrap.dedent(START) + textwrap.dedent("""
        for index in range(30):
            send("POST", "/person/", {"name": "p", "lead": index or None})
        for lead in (None, 31):
            send("POST", "/person/", {"name": "q", "lead": lead})
        send("PUT", "/person/31/", {"name": "q", "lead": 32})
        send("POST", "/line/bulk/", [{"qty": n, "invoice": 1, "product": 1} for n in (1, 2)])
        print(json.dumps(column("invoice", "total")))
    """)
    read = 'print(json.dumps([[r[n] for r in client.get(f"/{c}/").json()] for c, n in %s]))' % (
        [("line", "amount"), ("invoice", "total"), ("customer", "spent")],)
    assert start(_model({}), lines) == [0, 0]

    # An old record that breaks another rule stops neither the start nor its values.
    assert start(_model({**RULES, "few": ("Invoice", "self.lines->size() <= 1")}), read) == [[10, 20], [30, 0], [30, 0]]
    # Another rule later: the values follow it.
    sizes = 'print(json.dumps([r["size"] for r in client.get("/person/").json()][:30]))'
    assert start(_model(), sizes) == list(range(30, 0, -1))  # the two who lead each other do not stop the start
    doubled = {**RULES, "amount": ("Line", "self.amount = 2 * self.qty * self.product.price")}
    assert start(_model(doubled), read) == [[20, 40], [60, 0], [60, 0]]


def test_the_values_of_an_association_class_and_of_an_abstract_class(run_generated_backend):
    student = Class("Student", {Property("name", StringType), Property("taken", IntegerType, is_derived=True)})
    course = Class("Course", {Property("credits", IntegerType)})
    enrolls = BinaryAssociation("enrolls", {Property("students", student, multiplicity=Multiplicity(0, "*")),
                                            Property("courses", course, multiplicity=Multiplicity(0, "*"))})
    enrollment = AssociationClass("Enrollment", {
        Property("grade", FloatType), Property("points", FloatType, is_derived=True, precision=6, scale=2)}, enrolls)
    shape = Class("Shape", {Property("side", FloatType), Property("area", FloatType, is_derived=True)}, is_abstract=True)
    square, cube = Class("Square"), Class("Cube")
    box = Class("Box", {Property("name", StringType), Property("full", FloatType, is_derived=True)})
    rules = [(student, "self.taken = self.courses->size()"), (enrollment, "self.points = self.grade * self.courses.credits / 3"),
             (shape, "self.area = self.side * self.side"), (box, "self.full = self.shapes.area->sum()")]
    model = DomainModel(
        "School", types={student, course, enrollment, shape, square, cube, box},
        associations={enrolls, _link("holds", "box", box, "shapes", shape, (0, 1))},
        generalizations={Generalization(shape, square), Generalization(shape, cube)},
        constraints={Constraint(f"r{i}", cls, f"context {cls.name} inv r{i}: {rule}", "OCL")
                     for i, (cls, rule) in enumerate(rules)})

    found = run_generated_backend(model, """
        client.post("/course/", json={"credits": 4})
        client.post("/course/", json={"credits": 2})
        client.post("/student/", json={"name": "s"})
        found = []
        def step(method, path, body, cls, name):
            status = client.request(method, path, json=body).status_code
            found.append([status, [record[name] for record in client.get(f"/{cls}/").json()]])
        courses = [{"target": 1, "grade": 7}, {"target": 2, "grade": 5}]
        step("PUT", "/student/1/", {"name": "s", "courses": courses}, "enrollment", "points")
        step("PUT", "/course/1/", {"credits": 8}, "enrollment", "points")
        step("PUT", "/student/1/", {"name": "s", "courses": courses[:1]}, "student", "taken")
        client.post("/box/", json={"name": "b"})
        step("POST", "/square/", {"side": 2, "box": 1}, "box", "full")
        step("POST", "/cube/", {"side": 3, "box": 1}, "box", "full")
        print(json.dumps(found))
    """)

    assert found == [[200, [9.33, 3.33]], [200, [18.67, 3.33]], [200, [1]], [200, [4]], [200, [13]]]


def test_a_rule_of_the_model_sees_the_computed_value(run):
    found = run("""
        line = {"qty": 9, "invoice": 1, "product": 1}
        refused = client.post("/line/", json={**line, "qty": 11})
        print(json.dumps([refused.status_code, refused.json()["detail"], send("POST", "/line/", line),
                          column("invoice", "total")]))
    """, rules={**RULES, "most": ("Invoice", "self.total <= 100 and self.customer.name <> 'eve'")})

    assert found == [422, "Invoice 1 breaks the rule most: context Invoice inv most: self.total <= 100 and "
                          "self.customer.name <> 'eve'", 200, [90, 0]]


@pytest.mark.parametrize("rule, reason", [
    ("self.ok = self.qty > 1 and self.day <> null", "write its value in brackets, self.ok = (...)"),
    ("self.double = self.double + 1", "its value reads itself"),
    ("self.double = self.day", "the value is a date and the attribute a num"),
    ("self.ok = (self.day < Date::today())", "it reads the clock"),
])
def test_a_rule_that_cannot_be_computed_is_logged_and_stays_a_rule(rule, reason, caplog):
    thing = Class("Thing", {Property("qty", IntegerType), Property("day", DateType, is_optional=True),
                            Property("ok", BooleanType, is_derived=True), Property("double", IntegerType, is_derived=True)})
    model = DomainModel("Things", types={thing}, constraints={
        Constraint("r", thing, f"context Thing inv r: {rule}", "OCL")})

    assert collect_computed(model, warn=True) == []
    assert reason in caplog.text
    assert len(collect_invariants(model)) + len(unchecked_rules(model, "backend")) == 1


def test_a_computed_rule_is_no_check_and_no_todo(tmp_path):
    model = _model()

    assert {rule["name"] for rule in collect_computed(model)} == set(RULES)
    assert collect_invariants(model) == [] and unchecked_rules(model, "backend") == {}
    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "computes a derived attribute" in schemas and "TODO" not in schemas


def test_a_derived_attribute_without_a_rule_changes_no_file(tmp_path):
    BackendGenerator(_model({}), output_dir=str(tmp_path)).generate()

    assert "COMPUTED" not in (tmp_path / "database.py").read_text(encoding="utf-8")
    assert "fill_computed_values" not in (tmp_path / "main_api.py").read_text(encoding="utf-8")


def _rentals(rule):
    rental = Class("Rental", {
        Property("days", IntegerType), Property("start", DateType), Property("factor", IntegerType, is_optional=True),
        Property("due", DateType, is_derived=True, is_optional=True),
        Property("size", IntegerType, is_derived=True, is_optional=True)})
    return DomainModel("Rentals", types={rental}, associations={_link("leads", "lead", rental, "members", rental, (0, 1))},
                       constraints={Constraint("r", rental, f"context Rental inv r: {rule}", "OCL")} if rule else set())


def test_an_old_record_whose_value_cannot_be_computed_is_logged_and_keeps_its_value(start):
    """One rental of 20260131 days ended the start of the whole app."""
    read = """
        def values(name):
            return [record[name] for record in client.get("/rental/").json()]
    """
    assert start(_rentals(None), """
        rental = {"days": 5, "start": "2026-01-01", "factor": 1}
        bodies = [{**rental, "days": 20260131, "factor": 100}, rental, {**rental, "factor": 10 ** 18}]
        found = [client.post("/rental/", json=body).status_code for body in bodies]
        found += [client.put(f"/rental/{key}/", json={**bodies[key - 1], "lead": 3}).status_code for key in (1, 2)]
        print(json.dumps(found))
    """) == [200] * 5

    found, log = start(_rentals("self.due = self.start.addDays(self.days)"), read + """
        before = values("due")
        sent = {"days": 9999999, "start": "2026-01-01"}
        refused = [client.post("/rental/", json=sent), client.put("/rental/2/", json=sent),
                   client.post("/rental/bulk/", json=[{**sent, "days": 1}, sent])]
        print(json.dumps([before, [(answer.status_code, answer.json()["detail"]) for answer in refused],
                          before == values("due")]))
    """, log=True)
    why = "The due of this Rental cannot be computed: date value out of range"
    assert found == [[None, "2026-01-06", "2026-01-06"], [[422, why]] * 3, True]
    assert f"Rental 1 keeps its due. {why}" in log

    # The value of 1 is too large. It reads that of 3, as 2 does in the same round, which gets its value.
    found, log = start(_rentals("self.size = if self.lead = null then self.factor else self.factor * self.lead.size endif"),
                       textwrap.dedent(read) + 'print(json.dumps(values("size")))', log=True)
    assert found == [None, 10 ** 18, 10 ** 18]
    assert "Rental 1 keeps its size. The size of this Rental cannot be computed: it is too large" in log


def test_a_database_record_that_cannot_be_read_does_not_stop_the_start(start):
    script = """
        import sqlite3
        found = client.post("/rental/", json={"days": 1, "start": "2026-01-01"}).status_code
        with sqlite3.connect("data/Rentals.db") as database:
            database.execute("UPDATE rental SET start = 'soon'")
        print(json.dumps(found))
    """
    assert start(_rentals(None), script) == 200

    found, log = start(_rentals("self.due = self.start.addDays(self.days)"),
                       'print(json.dumps(client.get("/").status_code))', log=True)
    assert found == 200 and "could not be stored" in log


def test_a_subclass_can_have_its_own_rule(start):
    def staff(*rules):
        employee = Class("Employee", {Property("salary", FloatType), Property("pay", FloatType, is_derived=True)})
        manager, chief = Class("Manager", {Property("bonus", FloatType)}), Class("Chief", {Property("car", StringType)})
        temp = Class("Temp", {Property("hours", FloatType)})
        firm = Class("Firm", {Property("name", StringType), Property("costs", FloatType, is_derived=True)})
        classes = {cls.name: cls for cls in (employee, manager, chief, temp, firm)}
        return DomainModel("Staff", types=set(classes.values()),
                           generalizations={Generalization(employee, manager), Generalization(manager, chief),
                                            Generalization(employee, temp)},
                           associations={_link("works", "firm", firm, "staff", employee, (0, 1))},
                           constraints={Constraint(f"r{i}", classes[cls], f"context {cls} inv r{i}: {rule}", "OCL")
                                        for i, (cls, rule) in enumerate(rules)})

    people = """
        def send(method, path, **body):
            return client.request(method, path, json=body).status_code

        def column(cls, name):
            return [record[name] for record in client.get(f"/{cls}/").json()]
    """
    start(staff(), people + """
        send("POST", "/firm/", name="f")
        send("POST", "/employee/", salary=1, firm=1)
        send("POST", "/manager/", salary=10, bonus=5, firm=1)
        print(json.dumps(send("POST", "/chief/", salary=100, bonus=50, car="x", firm=1)))
    """)
    costs = ("Firm", "self.costs = self.staff.pay->sum()")
    own = ("Manager", "self.pay = self.salary + self.bonus")
    assert start(staff(("Employee", "self.pay = self.salary"), own, costs), people + """
        found = [[column("employee", "pay"), column("firm", "costs")]]
        for request in (["POST", "/manager/"], ["PUT", "/manager/2/"]):
            found.append([send(*request, salary=20, bonus=5, firm=1), column("employee", "pay"), column("firm", "costs")])
        print(json.dumps(found))
    """) == [[[1, 15, 150], [166]], [200, [1, 15, 150, 25], [191]], [200, [1, 25, 150, 25], [201]]]

    # Without a rule of the parent: each subclass its own.
    assert start(staff(own, ("Temp", "self.pay = self.hours * 2"), costs), people + """
        status = send("POST", "/temp/", salary=9, hours=4, firm=1)
        print(json.dumps([status, column("employee", "pay"), column("firm", "costs")]))
    """) == [200, [1, 25, 150, 25, 8], [209]]


def test_old_records_in_a_long_chain_get_the_right_values_at_the_first_start(start):
    """300 records, each below another: 198 values were wrong, and the log called the links a circle."""
    chains = """
        import random
        import sql_alchemy as m
        from database import SessionLocal
        with SessionLocal() as db:
            for name, step in (("down", 1), ("up", -1), ("mixed", 0)):
                people = [m.Person(name=name, size=0) for _ in range(300)]
                db.add_all(people)
                db.flush()
                people.sort(key=lambda person: person.id * step)
                if not step:
                    random.Random(1).shuffle(people)
                for lead, person in zip(people, people[1:]):
                    person.lead = lead
            %s
            db.commit()
        print(json.dumps(None))
    """
    read = """
        found = {}
        for person in client.get("/person/").json():
            found.setdefault(person["name"], []).append(person["size"])
        print(json.dumps({name: sorted(sizes) for name, sizes in found.items()}))
    """
    circle = "pair = [m.Person(name='pair', size=0) for _ in 'ab']; db.add_all(pair); db.flush(); " \
             "pair[0].lead_id, pair[1].lead_id = pair[1].id, pair[0].id"
    right = {name: list(range(1, 301)) for name in ("down", "up", "mixed")}

    start(_model({}), chains % "")
    found, log = start(_model(), read, log=True)
    assert found == right and "circle" not in log
    # The first of them below the last: found after one time around, not after a hundred.
    assert start(_model(), 'print(json.dumps([client.put("/person/1/", json={"name": "down", "lead": lead}).status_code '
                           'for lead in (300, None)]))') == [422, 200]

    start(_model({}), chains % circle)
    found, log = start(_model(), read, log=True)
    found.pop("pair")
    assert found == {name: sorted(2 * sizes) for name, sizes in right.items()} and "lead in a circle" in log
