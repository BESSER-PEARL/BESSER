"""An attribute with several values (``tags: str [0..*]``) in the requests of a generated backend."""

import json
import sqlite3

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, Constraint, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType,
    IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted, route_failures

MANY = Multiplicity(0, "*")


@pytest.mark.parametrize("rule", ["self.sizes > 0", "self.sizes > 0 and self.sizes < 9", "self.sizes < self.most"])
def test_a_rule_that_reads_a_list_as_one_value_is_left_out(tmp_path, rule):
    """The schema compared the list with a number, and every POST failed with a 500."""
    item = Class("Item", {Property("sizes", IntegerType, multiplicity=MANY), Property("most", IntegerType)})
    model = DomainModel("Shop", types={item}, constraints={
        Constraint("positive", item, f"context Item inv positive: {rule}", "OCL")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "OCL constraint 'positive' is NOT enforced" in schemas and "'sizes' holds several values" in schemas
    with booted(tmp_path) as (client, _):
        assert client.post("/item/", json={"sizes": [1, 2], "most": 3}).status_code == 200


def test_a_rule_over_the_values_of_a_list_is_checked(tmp_path):
    item = Class("Item", {Property("sizes", IntegerType, multiplicity=MANY)})
    model = DomainModel("Shop", types={item}, constraints={
        Constraint("positive", item, "context Item inv positive: self.sizes->forAll(s | s > 0)", "OCL")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert [client.post("/item/", json={"sizes": sizes}).status_code for sizes in ([1, 2], [1, 0])] == [200, 422]


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    """Three boxes with lists, and a fourth saved while each attribute held one value."""
    folder = tmp_path_factory.mktemp("boxes")
    state = Enumeration("State", {EnumerationLiteral("IN_USE"), EnumerationLiteral("INXUSE")})
    attributes = {"tag": StringType, "size": IntegerType, "price": FloatType, "open": BooleanType, "day": DateType,
                  "at": DateTimeType, "state": state}
    box = Class("Box", {Property("name", StringType),
                        *(Property(name, of, multiplicity=MANY) for name, of in attributes.items())})
    model = DomainModel("Boxes", types={box, state})
    BackendGenerator(model, output_dir=str(folder), tests=True, list_search=True).generate()
    rows = [
        {"tag": ["red", 'a "b"'], "size": [1, 12], "price": [1.5, 2], "open": [True], "day": ["2024-01-31"],
         "at": ["2024-01-31T10:00:00"], "state": ["IN_USE"]},
        {"tag": ["Blue, red wine", "50%"], "size": [21, 2], "price": [12], "open": [False, True],
         "day": ["2024-02-01", "2024-01-31"], "at": [], "state": ["INXUSE", "IN_USE"]},
        {"tag": [], "size": [], "price": [], "open": [], "day": [], "at": [], "state": []}]
    with booted(folder) as (client, _):
        for row in rows:
            answer = client.post("/box/", json={"name": "new", **row})
            assert answer.status_code == 200, answer.text
        with sqlite3.connect(folder / "boot_gate.db") as database:
            database.execute(
                "INSERT INTO box (name, tag, size, price, open, day, at, state) VALUES "
                "('old', 'red', 1, 2.0, 1, '2024-01-31', '2024-01-31 10:00:00.000000', 'IN_USE')")
        database.close()
        yield client, json.loads((folder / "api_contract.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("query, ids", [
    ({"tag": "red"}, [1, 2, 4]), ({"tag": "BLUE"}, [2]), ({"tag": ","}, [2]), ({"tag": "["}, []), ({"tag": '"'}, [1]),
    ({"tag": "%"}, [2]), ({"search": "wine"}, [2]), ({"search": "old"}, [4]),
    ({"size": 1}, [1, 4]), ({"size": 2}, [2]), ({"price": 2}, [1, 4]), ({"price": 1.5}, [1]),
    ({"open": True}, [1, 2, 4]), ({"open": False}, [2]), ({"day": "2024-01-31"}, [1, 2, 4]),
    ({"at": "2024-01-31T10:00:00"}, [1, 4]), ({"state": "IN_USE"}, [1, 2, 4]), ({"state": "INXUSE"}, [2]),
    ({"tag": "red", "size": 12}, [1]),
])
def test_a_filter_on_a_list_finds_the_records_that_hold_the_value(boxes, query, ids):
    """The parameter was dropped, and the answer was every record."""
    client, _ = boxes
    found = client.get("/box/search/", params=query)
    page = client.get("/box/paginated/", params=query)
    assert ([box["id"] for box in found.json()], [box["id"] for box in page.json()["data"]]) == (ids, ids)


@pytest.mark.parametrize("route", ["/box/search/", "/box/paginated/"])
@pytest.mark.parametrize("name, value", [("size_from", 1), ("price_to", 2), ("day_from", "2024-01-01"), ("at_to", "x")])
def test_a_range_of_a_list_is_refused(boxes, route, name, value):
    client, _ = boxes
    answer = client.get(route, params={name: value})
    assert answer.status_code == 400 and f"Cannot filter by '{name}'" in answer.text


def test_the_contract_names_the_filters_the_routes_have(boxes):
    client, contract = boxes
    paths = client.get("/openapi.json").json()["paths"]
    for route in contract["routes"]:
        if route["op"] in ("search", "page"):
            assert {query["name"] for query in route["query"]} == {
                parameter["name"] for parameter in paths[route["path"]]["get"]["parameters"]}


def test_a_class_with_nothing_but_a_list_has_a_search_route(tmp_path):
    tag = Class("Tag", {Property("words", StringType, multiplicity=MANY)})
    BackendGenerator(DomainModel("Tags", types={tag}), output_dir=str(tmp_path), tests=True).generate()
    assert route_failures(tmp_path) == []
