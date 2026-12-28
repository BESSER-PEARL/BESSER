"""Whatever multiplicities a relation has, the generated web app takes the first record of every class.

With ``1`` and ``1..*`` each of the two forms demanded a record of the other class while both lists were empty, and
the API of a circle of required links refused every record of it: nobody could enter anything. These tests fill in the
forms of the generated app as somebody does who starts with an empty database, against the generated API.
"""
import json
import subprocess
import sys

import pytest

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import Table
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.react import ReactGenerator
from besser.generators.structural_utils import get_deferred_ends, get_demanded_ends

#: Adds a record of every class through its form until no form can be saved, then opens each record again and fills in
#: the links it still misses. Prints what a person would be left with.
_FILL_IN = """
import json, sys
from fastapi.testclient import TestClient
import main_api

forms = json.loads(sys.argv[1])
client = TestClient(main_api.app, raise_server_exceptions=False)
report = {"added": [], "refused": [], "unlinked": []}

def rows(entity):
    return client.get(f"/{entity.lower()}/", params={"detailed": True}).json()

def key(record):
    return record["id"]

def fill_in(columns, record=None):
    body, missing = {}, []
    for column in columns:
        if column["column_type"] != "lookup":
            body[column["field"]] = record[column["field"]] if record else "text"
            continue
        name, many = column["path"], column["type"] == "list"
        options = [key(option) for option in rows(column["entity"])]
        if record:
            now = [key(row) for row in record[name] or []] if many else record.get(name + "_id")
            body[name] = now or (options[:1] if many else (options or [None])[0])
        elif column.get("required", False):
            body[name] = options[:1] if many else (options or [None])[0]
        else:
            body[name] = [] if many else None
        if column.get("required", False) and not body[name]:
            missing.append(name)
        link = column.get("association_class")
        if link:
            body[name] = [{"target": key, **{field["name"]: "text" for field in link["fields"]}} for key in body[name]]
    return body, missing

waiting = list(forms)
while True:
    added = []
    for entity in waiting:
        body, missing = fill_in(forms[entity])
        if not missing:
            answer = client.post(f"/{entity.lower()}/", json=body)
            if answer.status_code == 200:
                added.append(entity)
            else:
                report["refused"].append([entity, answer.status_code, answer.text])
    report["added"] += added
    waiting = [entity for entity in waiting if entity not in added]
    if not added or not waiting:
        break
paths = main_api.app.openapi()["paths"]  # a link is addressed by the keys of its two records
changed = [entity for entity in report["added"] if f"/{entity.lower()}/{{{entity.lower()}_id}}/" in paths]
for entity in changed:
    record = rows(entity)[0]
    body, _ = fill_in(forms[entity], record)
    answer = client.put(f"/{entity.lower()}/{key(record)}/", json=body)
    if answer.status_code != 200:
        report["refused"].append([entity, "PUT", answer.status_code, answer.text])
for entity in changed:
    record = rows(entity)[0]
    report["unlinked"] += [f"{entity}.{column['path']}" for column in forms[entity]
                           if column["column_type"] == "lookup"
                           and not (record.get(column["path"]) or record.get(column["path"] + "_id"))]
print(json.dumps(report))
"""


def _classes(*names):
    return [Class(name, attributes={Property("label", StringType)}) for name in names]


def _link(name, near, far):
    """``near`` and ``far`` are ``(role, class, multiplicity)``, with ``False`` added when it cannot be navigated."""
    def end(role, cls, multiplicity, navigable=True):
        low, _, high = multiplicity.rpartition("..")
        return Property(role, cls, multiplicity=Multiplicity(0 if (low or high) == "*" else int(low or high),
                                                             high if high == "*" else int(high)),
                        is_navigable=navigable)
    return BinaryAssociation(name, ends={end(*near), end(*far)})


def _model(classes, links, generalizations=()):
    return DomainModel("Shop", types=set(classes), associations=set(links), generalizations=set(generalizations))


def _tables(model, tmp_path):
    """The options of the table of every class, as its page has them."""
    classes = sorted((cls for cls in model.get_classes() if not cls.is_abstract), key=lambda cls: cls.name)
    screens = {Screen(name=cls.name, description=cls.name, is_main_page=cls is classes[0], view_elements={
        Table(name=f"{cls.name}_table", data_binding=DataBinding(domain_concept=cls), component_id=cls.name.lower())})
        for cls in classes}
    gui = GUIModel(name="G", package="", versionCode="1", versionName="1", description="",
                   modules={Module(name="M", screens=screens)})
    ReactGenerator(model=model, gui_model=gui, output_dir=str(tmp_path)).generate()
    # The page of PurchaseOrder is Purchaseorder.tsx: only a disk that ignores case finds it by the name of the class.
    pages = {file.stem.lower(): file for file in (tmp_path / "src" / "pages").iterdir()}
    tables = {}
    for cls in classes:
        page = pages[cls.name.lower()].read_text(encoding="utf-8")
        options = page[page.index("options={") + len("options={"):]
        tables[cls.name] = json.JSONDecoder().raw_decode(options)[0]
    return tables


def _forms(model, tmp_path):
    """The columns of the create form of every class."""
    return {name: options["formColumns"] for name, options in _tables(model, tmp_path).items()}


def _fill_in(model, tmp_path):
    forms = _forms(model, tmp_path / "frontend")
    BackendGenerator(model, output_dir=str(tmp_path / "backend")).generate()
    result = subprocess.run([sys.executable, "-c", _FILL_IN, json.dumps(forms)], cwd=str(tmp_path / "backend"),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return forms, json.loads(result.stdout.strip().splitlines()[-1])


def _customer_and_order(customer="1", orders="1..*", from_customer=True, from_order=True):
    """A customer has ``orders`` orders, an order ``customer`` customers."""
    one, many = _classes("Customer", "PurchaseOrder")
    return _model([one, many], [
        _link("places", ("customer", one, customer, from_order), ("orders", many, orders, from_customer))])


def _circle(near, far, both_ways=True):
    """Alpha, Beta and Gamma, each linked to the next one and the last to the first."""
    classes = _classes("Alpha", "Beta", "Gamma")
    return _model(classes, [
        _link(f"link{i}", (f"from_{i}", cls, near, both_ways), (f"to_{i}", classes[(i + 1) % 3], far))
        for i, cls in enumerate(classes)])


def _booking_through_a_parent():
    """Every room needs a manager; a manager is an employee, and every employee needs a room."""
    room, employee, manager = _classes("Room", "Employee", "Manager")
    manager.attributes = {Property("rank", StringType)}
    return _model([room, employee, manager], [
        _link("sits_in", ("staff", employee, "0..*"), ("room", room, "1")),
        _link("runs", ("rooms", room, "0..*"), ("manager", manager, "1")),
    ], [Generalization(general=employee, specific=manager)])


def _enrollment(students, courses, from_student=True):
    """A student and a course, linked through a class with a grade of its own."""
    student, course = _classes("Student", "Course")
    link = _link("enrolls", ("students", student, students), ("courses", course, courses, from_student))
    enrollment = AssociationClass("Enrollment", attributes={Property("grade", StringType)}, association=link)
    return _model([student, course, enrollment], [link])


def _graded_enrollment():
    """The class that links a student and a course needs a teacher of its own."""
    model = _enrollment("0..*", "0..*")
    teacher, = _classes("Teacher")
    grades = _link("grades", ("enrollments", model.get_class_by_name("Enrollment"), "0..*"), ("teacher", teacher, "1"))
    return _model([*model.get_classes(), teacher], [*model.associations, grades])


def _two_links():
    """At least one each, and every customer also has one order it prefers."""
    model = _customer_and_order(customer="1..*")
    customer, order = model.get_class_by_name("Customer"), model.get_class_by_name("PurchaseOrder")
    return _model([customer, order], [*model.associations,
                                      _link("prefers", ("fans", customer, "0..*"), ("favourite", order, "1"))])


NODE, = _classes("Node")
SHAPES = {
    "both need the other": _customer_and_order(),
    "both need the other, only the customer lists it": _customer_and_order(from_order=False),
    "both need the other, only the order names it": _customer_and_order(from_customer=False),
    "one each": _customer_and_order(orders="1"),
    "one each, one way": _customer_and_order(orders="1", from_order=False),
    "at least one each": _customer_and_order(customer="1..*"),
    "an order names no customer but the API asks for one": _customer_and_order(orders="0..*", from_order=False),
    "circle of one": _circle("0..*", "1"),
    "circle of one, one way": _circle("0..*", "1", both_ways=False),
    "circle of at least one": _circle("0..*", "1..*"),
    "circle of one and at least one": _circle("1", "1..*"),
    "circle of one and at least one, one way": _circle("1", "1..*", both_ways=False),
    "circle through a subclass": _booking_through_a_parent(),
    "two links to the same class": _two_links(),
    "of itself": _model([NODE], [_link("tree", ("parent", NODE, "1"), ("children", NODE, "0..*"))]),
    "one, through a class with a value to fill in": _enrollment("1", "0..*"),
    "at least one, through a class, listed by one side": _enrollment("0..*", "1..*", from_student=False),
    "one and at least one, through a class": _enrollment("1", "1..*"),
    "through a class that needs another one": _graded_enrollment(),
}


@pytest.mark.parametrize("model", SHAPES.values(), ids=SHAPES)
def test_every_class_gets_its_first_record_and_its_links(model, tmp_path):
    forms, left = _fill_in(model, tmp_path)

    # The link through a class is there already when a student or a course was saved with it.
    linked = [refusal for refusal in left["refused"] if refusal[0] == "Enrollment" and refusal[1] == 409]
    assert (left["refused"], left["unlinked"]) == (linked, [])
    assert sorted({*left["added"], *(entity for entity, *_ in linked)}) == sorted(forms)


def _required(forms):
    return {f"{entity}.{column['path']}": column.get("required", False) for entity, columns in forms.items()
            for column in columns if column["column_type"] == "lookup"}


def test_only_the_end_that_breaks_the_circle_can_wait(tmp_path):
    """A customer also needs a shop, which needs nobody: the form and the API still ask for it."""
    model = _customer_and_order()
    shop, = _classes("Shop")
    customer = model.get_class_by_name("Customer")
    model = _model([*model.get_classes(), shop], [
        *model.associations, _link("registers", ("customers", customer, "0..*"), ("shop", shop, "1"))])

    forms, left = _fill_in(model, tmp_path)

    # An order belongs to one customer, so the customer's form does not take it from there: the order names its customer.
    assert _required(forms) == {"Customer.shop": True, "PurchaseOrder.customer": True}
    assert {name: table["linksToAdd"] for name, table in _tables(model, tmp_path / "again").items() if "linksToAdd" in table} == {
        "Customer": [{"field": "orders", "entity": "PurchaseOrder"}]}
    assert left["added"] == ["Shop", "Customer", "PurchaseOrder"]


def test_a_link_is_not_offered_a_list_the_api_would_drop(tmp_path):
    """The API answers 200 for the tags of an enrollment and stores none of them."""
    model = _graded_enrollment()
    tag, = _classes("Tag")
    model = _model([*model.get_classes(), tag], [*model.associations, _link(
        "tagged", ("enrollments", model.get_class_by_name("Enrollment"), "0..*"), ("tags", tag, "0..*"))])

    assert _required({"Enrollment": _forms(model, tmp_path)["Enrollment"]}) == {
        "Enrollment.students": True, "Enrollment.courses": True, "Enrollment.teacher": True}


def test_of_two_that_need_several_of_each_other_one_can_wait(tmp_path):
    forms, left = _fill_in(_customer_and_order(customer="1..*"), tmp_path)

    assert _required(forms) == {"Customer.orders": False, "PurchaseOrder.customer": True}
    assert [column["path"] for columns in forms.values() for column in columns if column.get("deferred")] == ["orders"]
    assert left["added"] == ["Customer", "PurchaseOrder"]


def test_the_api_asks_for_every_link_it_can_get(tmp_path):
    """At least one of each: the customer is saved first, the order names it, and neither loses the other again."""
    model = _customer_and_order(customer="1..*")
    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    result = subprocess.run([sys.executable, "-c", """
import json
from fastapi.testclient import TestClient
import main_api

client = TestClient(main_api.app, raise_server_exceptions=False)
order = {"label": "bread"}
print(json.dumps([answer.status_code for answer in (
    client.post("/purchaseorder/", json=order),
    client.post("/purchaseorder/", json={**order, "customer": []}),
    client.post("/customer/", json={"label": "Ada"}),
    client.put("/customer/1/", json={"label": "Ada", "orders": []}),
    client.post("/purchaseorder/", json={**order, "customer": [1]}),
    client.put("/customer/1/", json={"label": "Ada Lovelace", "orders": [1]}),
    client.put("/customer/1/", json={"label": "Ada", "orders": []}),
    client.put("/purchaseorder/1/", json={**order, "customer": []}),
)]))
"""], cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [422, 400, 200, 200, 200, 200, 400, 400]


def test_a_link_waits_only_if_no_record_could_be_entered_otherwise():
    """An order has to come first, without a customer. The customer then names its orders as the model demands:
    letting that link wait too would store customers without an order for no reason."""
    assert get_deferred_ends(_two_links()) == {("places", "Customer", "customer")}
    assert ("places", "PurchaseOrder", "orders") in get_demanded_ends(_two_links())


def test_an_update_that_leaves_out_the_required_link_to_the_own_class_keeps_it(tmp_path):
    employee, = _classes("Employee")
    leads = _link("Leads", ("boss", employee, "1"), ("reports", employee, "*"))
    BackendGenerator(_model([employee], [leads]), output_dir=str(tmp_path)).generate()
    result = subprocess.run([sys.executable, "-c", """
import json
from fastapi.testclient import TestClient
import main_api

client = TestClient(main_api.app, raise_server_exceptions=False)
client.post("/employee/", json={"label": "Ada"})
client.put("/employee/1/", json={"label": "Ada", "boss": 1})
client.put("/employee/1/", json={"label": "Ada Lovelace"})
print(json.dumps(client.get("/employee/").json()))
"""], cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [{"id": 1, "label": "Ada Lovelace", "boss_id": 1}]
