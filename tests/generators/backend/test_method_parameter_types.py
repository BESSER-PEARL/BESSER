"""A method parameter typed by an enumeration or a duration reaches the method body.

Any parameter type other than a plain one was read as the id of a record and loaded with
``routers.<type>.get_<type>``, a module an enumeration or a duration does not have, so the
route answered 500.
"""
import copy
import json

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, EnumerationLiteral, Method, MethodImplementationType, Parameter,
    PrimitiveDataType, Property, StringType,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)

_SCRIPT = """
item = client.post("/item/", json={"label": "a"}).json()
url = f"/item/{item['id']}/methods/"
print(json.dumps({
    "bump": client.post(url + "bump/", json={"params": {"to": "HIGH"}}).json(),
    "bump_default": client.post(url + "bump/", json={"params": {}}).json(),
    "bump_unknown": client.post(url + "bump/", json={"params": {"to": "URGENT"}}).status_code,
    "wait_seconds": client.post(url + "wait/", json={"params": {"after": 90}}).json(),
    "wait_iso": client.post(url + "wait/", json={"params": {"after": "PT2M"}}).json(),
    "wait_bad": client.post(url + "wait/", json={"params": {"after": "soon"}}).status_code,
    "levels": client.post("/item/methods/levels/", json={"params": {"start": "LOW"}}).json(),
}))
"""


def _model():
    level = Enumeration(name="Level", literals={EnumerationLiteral(name="LOW"), EnumerationLiteral(name="HIGH")})
    item = Class(name="Item", attributes={Property(name="label", type=StringType)})
    item.methods = {
        Method(name="bump", parameters={Parameter(name="to", type=level, default_value="LOW")},
               code="def bump(self, to):\n    return to.name\n", implementation_type=MethodImplementationType.CODE),
        Method(name="wait", parameters={Parameter(name="after", type=PrimitiveDataType("timedelta"))},
               code="def wait(self, after):\n    return after.total_seconds()\n",
               implementation_type=MethodImplementationType.CODE),
        Method(name="levels", parameters={Parameter(name="start", type=level)},
               code="def levels(database, start):\n    return [start.name]\n",
               implementation_type=MethodImplementationType.CODE),
    }
    return DomainModel(name="Items", types={level, item})


def test_enumeration_and_duration_parameters_are_accepted_and_checked(run_generated_backend):
    served = run_generated_backend(_model(), _SCRIPT)
    assert served["bump"]["result"] == "HIGH"
    assert served["bump_default"]["result"] == "LOW"
    assert served["bump_unknown"] == 422
    assert served["wait_seconds"]["result"] == "90.0"
    assert served["wait_iso"]["result"] == "120.0"
    assert served["wait_bad"] == 422
    assert served["levels"]["result"] == ["LOW"]


_RECORD_SCRIPT = """
owner = client.post("/owner/", json={"name": "ann"}).json()
item = client.post("/item/", json={"label": "a"}).json()
url = f"/item/{item['id']}/methods/"
assigned = client.post(url + "assign/", json={"params": {"owner": owner["id"]}})
unknown = client.post(url + "assign/", json={"params": {"owner": 999}})
print(json.dumps({
    "assigned": [assigned.status_code, assigned.json().get("result")],
    "unknown": [unknown.status_code, unknown.json().get("detail")],
    "no_body": client.post(url + "assign/").status_code,
    "no_body_enum": client.post(url + "bump/").json().get("result"),
}))
"""


def test_a_class_parameter_is_the_record_and_a_missing_body_is_no_parameters(run_generated_backend):
    """A class-typed parameter is sent as the record's id and reaches the method as the record; an
    instance method with parameters called with no body gets none (the class-level route did already)."""
    model = _model()
    level = next(enumeration for enumeration in model.get_enumerations())
    owner = Class(name="Owner", attributes={Property(name="name", type=StringType)})
    item = next(cls for cls in model.get_classes() if cls.name == "Item")
    item.methods = {
        Method(name="assign", parameters={Parameter(name="owner", type=owner)},
               code="def assign(self, owner):\n    return owner.name if owner is not None else 'nobody'\n",
               implementation_type=MethodImplementationType.CODE),
        Method(name="bump", parameters={Parameter(name="to", type=level, default_value="LOW")},
               code="def bump(self, to):\n    return to.name\n", implementation_type=MethodImplementationType.CODE),
    }
    served = run_generated_backend(DomainModel(name="Items", types={level, owner, item}), _RECORD_SCRIPT)
    assert served["assigned"] == [200, "ann"]
    assert served["unknown"] == [404, "Owner not found"]
    assert served["no_body"] == 200
    assert served["no_body_enum"] == "LOW"


_CLASS_DIAGRAM = {"title": "Library", "model": {
    "version": "4.0.0", "id": "d", "title": "", "type": "ClassDiagram", "edges": [], "assessments": {},
    "nodes": [{"id": "book", "type": "class", "position": {"x": 0, "y": 0}, "width": 240, "height": 200, "data": {
        "name": "Book",
        "attributes": [{"id": "a1", "name": "title", "visibility": "public", "attributeType": "str"},
                       {"id": "a2", "name": "price", "visibility": "public", "attributeType": "int"}],
    }}],
}}
_DOCUMENTED_METHOD = {
    "id": "m1", "name": "get_expensive_books", "visibility": "public", "implementationType": "code",
    "code": "def get_expensive_books(database, min_price: int):\n"
            "    return database.query(Book).filter(Book.price > min_price).all()\n"}


@pytest.mark.parametrize("parameters", [
    [{"id": "p0", "name": "database"}, {"id": "p1", "name": "min_price", "parameterType": "int"}],
    [{"id": "p0", "name": "database", "parameterType": "any"},
     {"id": "p1", "name": "min_price", "parameterType": "int"}],
    [],
], ids=["from-the-editor", "typed", "read-from-the-code"])
def test_the_database_a_class_method_declares_is_the_session(run_generated_backend, tmp_path, parameters):
    """The documented ``def get_expensive_books(database, min_price: int)``, as the editor stores it, first gave a
    module with two arguments ``database``, which did not compile, then a method whose ``database`` was None."""
    diagram = copy.deepcopy(_CLASS_DIAGRAM)
    diagram["model"]["nodes"][0]["data"]["methods"] = [{**_DOCUMENTED_METHOD, "parameters": parameters}]
    answer = run_generated_backend(process_class_diagram(diagram), """
        for price in (10, 90):
            client.post("/book/", json={"title": f"at {price}", "price": price})
        print(json.dumps(client.post("/book/methods/get_expensive_books/", json={"params": {"min_price": 50}}).json()))
    """)
    assert [book["title"] for book in answer["result"]] == ["at 90"], answer
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    route = next(route for route in contract["routes"] if route["op"] == "get_expensive_books")
    assert [parameter["name"] for parameter in route["parameters"]] == ["min_price"]
