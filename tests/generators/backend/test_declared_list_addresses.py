"""A list as a CSV file and as a grouped summary, declared by a method of the class (``list_queries.py``)."""
import csv
import io
import json
import logging

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, Generalization, IntegerType, Method, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_contract import build_api_contract
from besser.generators.backend.endpoints import class_answers, class_endpoints
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ONE, OPTIONAL, MANY = Multiplicity(1, 1), Multiplicity(0, 1), Multiplicity(0, "*")


def _declares(name, address, kind, /, **columns):
    shown = ", ".join(f'"{label}": self.{path}' for label, path in columns.items())
    return Method(name, code=f'def {name}(self):\n    """GET {address} as {kind}"""\n    return {{{shown}}}\n')


def _link(name, first, second):
    return BinaryAssociation(name, {Property(end, cls, multiplicity=many) for end, cls, many in (first, second)})


def _workshop(*methods):
    state = Enumeration("State", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    owner = Class("Owner", {Property("name", StringType), Property("password", StringType)})
    # Names that the generated route uses itself.
    repair = Class("Repair", {
        Property("title", StringType), Property("cost", FloatType, default_value=0), Property("state", state),
        Property("due", DateType, is_optional=True), Property("urgent", BooleanType, default_value=False),
        Property("linked", StringType, is_optional=True), Property("record", IntegerType, is_optional=True)}, set(methods))
    return DomainModel("Workshop", {state, owner, repair},
                       {_link("repairs", ("owner", owner, OPTIONAL), ("repairs", repair, MANY))})


EXPORT = _declares("export", "export/", "csv", id="id", Title="title", cost="cost", state="state", due="due",
                   urgent="urgent", owner="owner.name", secret="owner.password")
SUMMARY = _declares("summary", "summary/", "summary", state="state", cost="cost")
BY_OWNER = _declares("by_owner", "/bench/load", "summary", owner="owner.name")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("workshop")
    BackendGenerator(_workshop(EXPORT, SUMMARY, BY_OWNER), output_dir=str(folder), tests=True, list_search=True).generate()
    with booted(folder) as (client, _):
        for name in ("Zoë, Ltd", "Abel"):
            assert client.post("/owner/", json={"name": name, "password": "hunter2"}).status_code == 200
        for title, cost, state, due, urgent, owner in (
                ("Brakes", 10, "OPEN", "2026-01-05", True, 1), ('Say "hi"', 30, "OPEN", None, False, 1),
                ("Gears", 60, "DONE", "2026-02-01", False, None)):
            answer = client.post("/repair/", json={"title": title, "cost": cost, "state": state, "due": due,
                                                   "urgent": urgent, "owner": owner})
            assert answer.status_code == 200, answer.text
        yield client


def _rows(answer):
    assert answer.status_code == 200, answer.text
    return list(csv.reader(io.StringIO(answer.text)))


def test_the_list_is_a_csv_file_with_the_values_of_the_lists(client):
    answer = client.get("/repair/export/")
    assert answer.headers["content-type"] == "text/csv; charset=utf-8"
    assert answer.headers["content-disposition"] == "attachment; filename*=UTF-8''repair_export.csv"
    assert _rows(answer) == [
        ["id", "Title", "cost", "state", "due", "urgent", "owner"],
        ["1", "Brakes", "10.0", "OPEN", "2026-01-05", "true", "Zoë, Ltd"],
        ["2", 'Say "hi"', "30.0", "OPEN", "", "false", "Zoë, Ltd"],
        ["3", "Gears", "60.0", "DONE", "2026-02-01", "false", ""]]
    assert "hunter2" not in answer.text


@pytest.mark.parametrize("asked, ids", [
    ({"state": "OPEN"}, ["1", "2"]), ({"cost_from": 20}, ["2", "3"]), ({"due_to": "2026-01-31"}, ["1"]),
    ({"search": "gear"}, ["3"]), ({"title": "nothing"}, [])])
def test_a_file_takes_the_filters_of_the_lists(client, asked, ids):
    assert [row[0] for row in _rows(client.get("/repair/export/", params=asked))[1:]] == ids
    assert [str(record["id"]) for record in client.get("/repair/search/", params=asked).json()] == ids


def test_a_filter_that_is_no_value_is_refused(client):
    assert client.get("/repair/export/", params={"state": "LOST"}).status_code == 422


def test_a_summary_has_the_count_sum_average_and_share_of_each_group(client):
    assert sorted(client.get("/repair/summary/").json(), key=lambda row: row["state"]) == [
        {"state": "DONE", "count": 1, "sum": 60.0, "average": 60.0, "share": 0.6},
        {"state": "OPEN", "count": 2, "sum": 40.0, "average": 20.0, "share": 0.4}]
    assert client.get("/repair/summary/", params={"state": "DONE"}).json() == [
        {"state": "DONE", "count": 1, "sum": 60.0, "average": 60.0, "share": 1.0}]
    assert client.get("/repair/summary/", params={"title": "nothing"}).json() == []


def test_a_summary_over_a_link_at_an_address_of_its_own(client):
    answer = client.get("/bench/load").json()
    assert {(row["owner"], row["count"], round(row["share"], 2)) for row in answer} == {(None, 1, 0.33), ("Zoë, Ltd", 2, 0.67)}


def test_what_is_declared_is_no_method_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/repair/{repair_id}/methods/export/" not in paths
    assert list(paths["/repair/export/"]) == ["get"]


def test_the_contract_and_info_name_the_addresses():
    model = _workshop(EXPORT, SUMMARY)
    routes = {route["path"]: route for route in build_api_contract(model)["routes"] if route["group"] == "query"}
    assert routes["/repair/export/"]["response"] == {
        "kind": "csv", "columns": ["id", "Title", "cost", "state", "due", "urgent", "owner"]}
    assert "state" in {query["name"] for query in routes["/repair/export/"]["query"]}
    repair = model.get_class_by_name("Repair")
    assert "GET /repair/summary/" in class_endpoints(repair, model)
    assert not any("methods" in route for route in class_endpoints(repair, model))
    assert 'GET /repair/summary/: [{"state": State, "count": int, "sum": float, "average": float, "share": float}, ...]' \
        in class_answers(repair, model)
    assert not any(route["group"] == "query" for route in build_api_contract(model, ["POST"])["routes"])


@pytest.mark.parametrize("method, said", [
    (_declares("odd", "odd/", "csv", gone="gone"), "leads to no value"),
    (_declares("odd", "odd/", "csv", gone="owner.password"), "no column that may be shown"),
    (_declares("odd", "odd/", "summary", secret="owner.password"), "stored secret"),
    (_declares("odd", "odd/", "summary", title="title", state="state"), "no number"),
])
def test_what_makes_no_address_stays_a_method_and_is_said(method, said, tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(logging.root.manager, "disable", logging.NOTSET)  # ``client`` keeps the logs of its app quiet
    logging.getLogger("besser.generators.backend.list_queries")._cache.clear()
    BackendGenerator(_workshop(method), output_dir=str(tmp_path)).generate()
    assert said in caplog.text
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    assert [route["group"] for route in contract["routes"] if "odd" in route["path"]] == ["method"]


def test_an_ordinary_method_is_not_taken_for_one(tmp_path):
    """The docstring of a method that an app has already says what it does, in any words."""
    written = Method("export", code='def export(self):\n    """CSV export"""\n    return {"id": self.id}\n')
    BackendGenerator(_workshop(written), output_dir=str(tmp_path)).generate()
    assert "/methods/export/" in (tmp_path / "routers" / "repair_methods.py").read_text(encoding="utf-8")
    assert "csv" not in (tmp_path / "bal_stdlib.py").read_text(encoding="utf-8")


def test_a_backend_with_accounts_asks_for_a_session_and_lets_a_member_read(tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    BackendGenerator(_workshop(EXPORT, SUMMARY), output_dir=str(tmp_path), tests=True, accounts=True).generate()
    with booted(tmp_path) as (client, _):
        import accounts

        for path in ("/repair/export/", "/repair/summary/"):
            assert client.get(path).status_code == 401
        account = {"username": "first.account", "password": "a-long-enough-password"}
        opened = client.post("/auth/sign-up", json={**account, "setup_code": accounts.SETUP_CODE})
        assert opened.status_code < 300
        token = client.post("/auth/sign-in", json=account).json()["access_token"]
        for path in ("/repair/export/", "/repair/summary/"):
            assert client.get(path, headers={"Authorization": f"Bearer {token}"}).status_code == 200


def _shapes():
    """Every way a class can have its records: a parent with a table, one without, an association class, a key that is
    a text, a link to the class itself and attributes that the generated code has another name for."""
    tool = Class("Tool", {Property("code", StringType, is_id=True), Property("name", StringType),
                          Property("metadata", StringType, is_optional=True)},
                 {_declares("export", "export/", "csv", code="code", name="name", extra="metadata", parent="parent.code"),
                  _declares("summary", "summary/", "summary", parent="parent.name")})
    saw = Class("Saw", {Property("teeth", IntegerType)},
                {_declares("export", "export/", "csv", code="code", teeth="teeth", parent="parent.name"),
                 _declares("summary", "summary/", "summary", name="name", teeth="teeth")})
    person = Class("Person", {Property("name", StringType)}, {_declares("export", "export/", "csv", name="name"),
                                                             _declares("summary", "summary/", "summary", name="name")},
                   is_abstract=True)
    worker = Class("Worker", {Property("wage", FloatType, precision=8, scale=2)},
                   {_declares("export", "export/", "csv", id="id", name="name", wage="wage"),
                    _declares("summary", "summary/", "summary", name="name", wage="wage")})
    parts = _link("parts", ("parent", tool, OPTIONAL), ("children", tool, MANY))
    loans = _link("loans", ("tool", tool, MANY), ("worker", worker, MANY))
    loan = AssociationClass("Loan", {Property("days", IntegerType)}, loans, methods={
                                _declares("export", "export/", "csv", tool="tool.name", worker="worker.name", days="days"),
                                _declares("summary", "summary/", "summary", worker="worker.name", days="days")})
    return DomainModel("Shapes", {tool, saw, person, worker, loan}, {parts, loans},
                       {Generalization(tool, saw), Generalization(person, worker)})


def test_every_shape_of_class(tmp_path):
    BackendGenerator(_shapes(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        for path, body in (("/tool/", {"code": "a", "name": "Box", "metadata": "m"}),
                           ("/saw/", {"code": "b", "name": "Jig", "teeth": 20, "parent": "a"}),
                           ("/worker/", {"name": "Ana", "wage": 12.5}),
                           ("/loan/", {"tool": "b", "worker": 1, "days": 3})):
            answer = client.post(path, json=body)
            assert answer.status_code == 200, answer.text
        assert _rows(client.get("/tool/export/"))[1:] == [["a", "Box", "m", ""], ["b", "Jig", "", "a"]]
        assert _rows(client.get("/saw/export/"))[1:] == [["b", "20", "Box"]]
        assert _rows(client.get("/worker/export/"))[1:] == [["1", "Ana", "12.5"]]
        assert _rows(client.get("/person/export/"))[1:] == [["Ana"]]
        assert _rows(client.get("/loan/export/"))[1:] == [["Jig", "Ana", "3"]]
        assert {(row["parent"], row["count"]) for row in client.get("/tool/summary/").json()} == {(None, 1), ("Box", 1)}
        assert client.get("/saw/summary/").json() == [
            {"name": "Jig", "count": 1, "sum": 20, "average": 20.0, "share": 1.0}]
        assert client.get("/worker/summary/").json() == [
            {"name": "Ana", "count": 1, "sum": 12.5, "average": 12.5, "share": 1.0}]
        assert client.get("/person/summary/").json() == [{"name": "Ana", "count": 1, "share": 1.0}]
        assert client.get("/loan/summary/").json() == [
            {"worker": "Ana", "count": 1, "sum": 3, "average": 3.0, "share": 1.0}]


def test_an_app_gets_an_address_later_and_keeps_its_own_code(tmp_path):
    BackendGenerator(_workshop(), output_dir=str(tmp_path), tests=True).regenerate()
    for name in ("bal_stdlib.py", "routers/repair.py"):
        with open(tmp_path / name, "a", encoding="utf-8") as file:
            file.write("\n\ndef mine():\n    return 1\n")
    assert BackendGenerator(_workshop(EXPORT, SUMMARY), output_dir=str(tmp_path), tests=True).regenerate().conflicted == []
    assert (tmp_path / "bal_stdlib.py").read_text(encoding="utf-8").endswith("def mine():\n    return 1\n")
    with booted(tmp_path) as (client, _):
        assert client.get("/repair/export/").status_code == 200
        assert client.get("/repair/summary/").json() == []
