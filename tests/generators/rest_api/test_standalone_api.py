"""The standalone ``rest_api.py``, called through its routes."""
import json
import logging
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BinaryAssociation, BooleanType, Class, Constraint, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType, TimeDeltaType,
    TimeType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.rest_api import RESTAPIGenerator

MANY, OPTIONAL = Multiplicity(0, "*"), Multiplicity(0, 1)


def _run(folder, script):
    """What ``script`` prints as JSON, run beside the generated API with a ``client`` on it."""
    code = ("import json\nfrom fastapi.testclient import TestClient\nfrom rest_api import app\n"
            "client = TestClient(app, raise_server_exceptions=False)\n" + textwrap.dedent(script))
    result = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _company():
    dept = Class("Dept", attributes={Property("code", StringType, is_id=True),
                                     Property("from", StringType, is_optional=True)})
    employee = Class("Employee", attributes={Property("number", IntegerType, is_id=True),
                                             Property("rank", IntegerType, is_optional=True)})
    manager = Class("Manager", attributes={Property("since", DateType, is_optional=True)})
    project = Class("Project", attributes={Property("name", StringType), Property("start", DateType, is_optional=True)})
    return DomainModel(
        "Company", types={dept, employee, manager, project}, generalizations={Generalization(employee, manager)},
        associations={
            BinaryAssociation("works", {Property("dept", dept, multiplicity=OPTIONAL),
                                        Property("staff", employee, multiplicity=MANY)}),
            BinaryAssociation("on", {Property("members", employee, multiplicity=MANY),
                                     Property("projects", project, multiplicity=MANY)}),
        },
        constraints={Constraint("rank_max", employee, "context Employee inv rank_max: self.rank < 10", "OCL")})


@pytest.fixture
def company(tmp_path):
    RESTAPIGenerator(_company(), output_dir=str(tmp_path)).generate()
    return tmp_path


COLOR = Enumeration("Color", {EnumerationLiteral("RED"), EnumerationLiteral("BLUE")})


@pytest.mark.parametrize("name, key, first, second", [
    ("code", StringType, "D1", "D2"), ("number", IntegerType, 7, 8), ("day", DateType, "2026-01-01", "2026-01-02"),
    ("color", COLOR, "RED", "BLUE"), ("length", TimeDeltaType, "PT1M", "PT1M30S"),
    ("id", StringType, "a", "b"), (None, None, 1, 2),
])
def test_a_record_is_read_changed_and_deleted_by_its_key(tmp_path, name, key, first, second):
    """The routes by id read ``.id`` as an ``int`` whatever the key: a text key answered 422, and a key of
    another name 500, as did every second POST."""
    keyed = {Property(name, key, is_id=name != "id")} if name else set()
    model = DomainModel("Store", types={Class("Item", attributes={Property("label", StringType), *keyed})}
                        | ({COLOR} if key is COLOR else set()))
    RESTAPIGenerator(model, output_dir=str(tmp_path)).generate()
    field = name or "id"
    seen = _run(tmp_path, f"""
        made = [client.post("/item/", json={{"{field}": key, "label": "a"}}).status_code
                for key in ({first!r}, {second!r}, {first!r})]
        put = client.put("/item/{second}/", json={{"{field}": {second!r}, "label": "b"}}).status_code
        patch = client.patch("/item/{second}/label", params={{"updated_data": "c"}}).status_code
        read = client.get("/item/{second}/").json()
        deleted = client.delete("/item/{first}/").status_code
        print(json.dumps([made, put, patch, read, deleted, client.get("/item/").json()]))
    """)
    record = {field: second, "label": "c"}
    assert seen == [[200, 200, 400], 200, 200, record, 200, [record]]


@pytest.mark.parametrize("type_, value, text", [
    (StringType, "a", "b"), (IntegerType, 1, "2"), (FloatType, 1.5, "2.5"), (BooleanType, False, "true"),
    (DateType, "2026-01-01", "2026-01-02"), (DateTimeType, "2026-01-01T10:00:00", "2026-01-02T10:00:00"),
    (TimeType, "10:00:00", "11:00:00"), (TimeDeltaType, "PT1M", "PT2M"), (AnyType, {"a": 1}, "b"),
], ids=lambda value: getattr(value, "name", ""))
def test_an_attribute_of_each_primitive_type_is_served(tmp_path, type_, value, text):
    """``pydantic_classes.py`` did not import ``timedelta``, so an API with a duration did not start."""
    model = DomainModel("Shifts", types={Class("Shift", attributes={Property("v", type_)})})
    RESTAPIGenerator(model, output_dir=str(tmp_path)).generate()
    assert _run(tmp_path, f"""
        print(json.dumps([client.post("/shift/", json={{"id": 1, "v": {value!r}}}).status_code,
                          client.patch("/shift/1/v", params={{"updated_data": {text!r}}}).status_code]))
    """) == [200, 200]


def test_a_patch_is_validated_like_a_create(company):
    """PATCH stored the text it was sent: ``rank`` became ``"abc"``, and no rule was checked."""
    seen = _run(company, """
        client.post("/employee/", json={"number": 1, "rank": 2})
        client.post("/dept/", json={"code": "D1", "from": "north"})
        client.post("/project/", json={"id": 1, "name": "p"})
        def patch(path, value):
            answer = client.patch(path, params={"updated_data": value})
            return [answer.status_code, answer.json()]
        print(json.dumps([
            patch("/employee/1/rank", "abc")[0], patch("/employee/1/rank", "12")[0],
            patch("/employee/1/rank", "3")[1]["rank"], patch("/employee/1/model_dump", "x")[0],
            patch("/employee/9/rank", "3")[0], client.get("/employee/1/").json()["rank"],
            patch("/dept/D1/from", "south")[1], patch("/project/1/start", "2026-01-02")[1]["start"],
        ]))
    """)
    assert seen[:6] == [422, 422, 3, 400, 404, 3]
    assert seen[6]["from"] == "south"
    assert seen[7] == "2026-01-02"


def test_a_related_record_must_exist(company):
    """The check read ``employees_id``, a field no schema has: ``members: [99]`` was stored."""
    seen = _run(company, """
        client.post("/dept/", json={"code": "D1"})
        status = lambda method, path, **body: client.request(method, path, json=body).status_code
        print(json.dumps([
            status("POST", "/project/", id=1, name="p", members=[99]),
            status("POST", "/manager/", number=4, dept={"code": "D9"}),
            status("POST", "/manager/", number=5, dept={"code": "D1"}),
            status("POST", "/project/", id=1, name="p", members=[5]),
            status("PUT", "/project/1/", id=1, name="p", members=[5, 99]),
            client.get("/project/").json()[0]["members"],
        ]))
    """)
    assert seen == [404, 404, 200, 200, 404, [5]]


def _one_way(far, own=()):
    """Orders know their lines; a line has no way back to its order (the ``order`` end is not navigable)."""
    order = Class("Order", attributes={Property("number", IntegerType, is_id=True)})
    line = Class("Line", attributes={Property("text", StringType), *own})
    rush = Class("RushLine", attributes={Property("fee", IntegerType, is_optional=True)})
    return DomainModel("Shop", types={order, line, rush}, generalizations={Generalization(line, rush)}, associations={
        BinaryAssociation("lines", {Property("order", order, multiplicity=far, is_navigable=False),
                                    Property("lines", line, multiplicity=MANY)})})


@pytest.mark.parametrize("far, own", [
    (OPTIONAL, ()), (MANY, ()), (OPTIONAL, (Property("order", StringType, is_optional=True),)),
], ids=["one to many", "many to many", "an attribute named like the hidden end"])
def test_a_record_is_saved_when_it_cannot_reach_the_other_side_of_a_link(tmp_path, far, own):
    """The checks of related records read a field for every end; a class has one only for the ends it can reach."""
    RESTAPIGenerator(_one_way(far, own), output_dir=str(tmp_path)).generate()
    seen = _run(tmp_path, """
        answers = [client.post("/line/", json={"id": 1, "text": "a"}), client.put("/line/1/", json={"id": 1, "text": "b"}),
                   client.post("/rushline/", json={"id": 2, "text": "c"})]
        print(json.dumps([answer.status_code for answer in answers]))
    """)
    assert seen == [200, 200, 200]


def test_the_side_that_can_reach_the_other_still_has_its_records_checked(tmp_path):
    RESTAPIGenerator(_one_way(MANY), output_dir=str(tmp_path)).generate()
    seen = _run(tmp_path, """
        client.post("/line/", json={"id": 1, "text": "a"})
        print(json.dumps([client.post("/order/", json={"number": number, "lines": lines}).status_code
                          for number, lines in ((7, [1]), (8, [99]))]))
    """)
    assert seen == [200, 404]


def test_a_new_related_record_is_allowed_with_nested_creations(tmp_path):
    RESTAPIGenerator(_company(), nested_creations=True, output_dir=str(tmp_path)).generate()
    assert _run(tmp_path, """
        print(client.post("/employee/", json={"number": 1, "dept": {"code": "new"}}).status_code)
    """) == 200


def test_each_route_has_its_own_function(company):
    """The list and the single record were both ``get_dept``, which linters refuse (F811)."""
    names = [line.split("(")[0] for line in (company / "rest_api.py").read_text(encoding="utf-8").splitlines()
             if line.startswith("def ")]
    assert len(names) == len(set(names))
    assert {"def get_all_dept", "def get_dept"} <= set(names)


def test_patch_does_not_need_put(tmp_path):
    """The PATCH routes were written only when PUT was asked for as well."""
    RESTAPIGenerator(_company(), http_methods=["PATCH"], output_dir=str(tmp_path)).generate()
    routes = [line for line in (tmp_path / "rest_api.py").read_text(encoding="utf-8").splitlines()
              if line.startswith("@app.")]
    assert len(routes) == 4 and all(route.startswith("@app.patch(") for route in routes)


@pytest.mark.parametrize("generator, options, other", [
    (BackendGenerator, {}, "PATCH"),  # it refuses one that is no HTTP method of an API: tests/generators/backend
    (RESTAPIGenerator, {}, "FETCH"),
    (RESTAPIGenerator, {"backend": True}, "FETCH"),
])
def test_http_methods_in_any_case_and_a_warning_for_the_others(generator, options, other, caplog):
    """``BackendGenerator`` dropped ``"post"`` and other methods in silence."""
    with caplog.at_level(logging.WARNING):
        built = generator(_company(), http_methods=["GET", "post", other], **options)
    assert built.http_methods == ["GET", "POST"]
    assert other in caplog.text


@pytest.mark.parametrize("generator, options, methods", [
    (BackendGenerator, {}, ["FETCH"]), (BackendGenerator, {}, ["PATCH"]), (RESTAPIGenerator, {}, ["FETCH"]),
    (RESTAPIGenerator, {"backend": True}, ["PATCH"]),
])
def test_no_supported_http_method_is_an_error(generator, options, methods):
    """The API was generated without a single route."""
    with pytest.raises(ValueError, match=f"{methods[0]}.*GET, POST, PUT|GET, POST, PUT.*{methods[0]}"):
        generator(_company(), http_methods=methods, **options)


def test_a_number_with_more_digits_than_its_precision_and_scale_is_refused(tmp_path):
    item = Class("Item", attributes={Property("price", FloatType, precision=10, scale=2)})
    RESTAPIGenerator(DomainModel("Shop", types={item}), output_dir=str(tmp_path)).generate()
    assert _run(tmp_path, """
        print(json.dumps([client.post("/item/", json={"id": n, "price": price}).status_code
                          for n, price in enumerate((19.99, 19.999, 123456789))]
                         + [client.get("/item/0/").json()["price"]]))
    """) == [200, 422, 422, 19.99]
