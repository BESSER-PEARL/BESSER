"""A request cannot store a value that makes a table unreadable, nor ask for an unbounded amount of work.

``{"price": 1e999}`` is valid JSON for Python: infinity was stored, and from then on every answer that contains the
row failed, because JSON cannot hold it. A whole number of more than 64 bits, in a body, a path or a filter, answered
500. Nothing limited the length of a bulk request or of a page.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, FloatType, IntegerType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted, route_failures

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, "*")
TOO_LARGE = 2**70
JSON = {"content-type": "application/json"}


def _class(name, /, **attributes):
    return Class(name, attributes={Property(key, type_) for key, type_ in attributes.items()})


def _linked(name, first, first_end, first_multiplicity, second, second_end, second_multiplicity):
    return BinaryAssociation(name, {Property(first_end, first, multiplicity=first_multiplicity),
                                    Property(second_end, second, multiplicity=second_multiplicity)})


def _agency():
    """A trip with a float, an int and a text, and one link of each kind."""
    trip, bus, guide, guest = (_class("Trip", name=StringType, seats=IntegerType, price=FloatType),
                               _class("Bus", plate=StringType), _class("Guide", name=StringType),
                               _class("Guest", name=StringType))
    trip.add_attribute(Property("discount", FloatType, is_optional=True))
    booked = _linked("booked", trip, "trips", MANY, guest, "guests", MANY)
    booking = AssociationClass("Booking", {Property("paid", FloatType, is_optional=True)}, booked)
    return DomainModel("Agency", types={trip, bus, guide, guest, booking}, associations={
        booked, _linked("drives", trip, "journeys", MANY, bus, "bus", Multiplicity(0, 1)),
        _linked("leads", trip, "tours", MANY, guide, "guides", MANY)})


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("agency")
    BackendGenerator(_agency(), output_dir=str(folder), tests=True).generate()
    return folder


@pytest.fixture(scope="module")
def running(folder):
    with booted(folder) as (client, _):
        yield client


@pytest.fixture
def client(running):
    trips = [trip["id"] for trip in running.get("/trip/").json()]
    for start in range(0, len(trips), 500):
        assert running.request("DELETE", "/trip/bulk/", json=trips[start:start + 500]).status_code == 200
    return running


def _trip(**values):
    return {"name": "Rome", "seats": 40, "price": 9.5, **values}


def _id(answer):
    assert answer.status_code == 200, answer.text
    record = answer.json()
    return next((value for value in record.values() if isinstance(value, dict)), record)["id"]


def _refused(answer):
    """The last part of each place the answer names."""
    assert answer.status_code == 422, answer.text
    return {error["loc"][-1] for error in answer.json()["detail"]}


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", '"inf"', '"nan"'])
def test_a_number_json_cannot_hold_is_refused_and_the_list_still_answers(client, number):
    body = '{"name": "Rome", "seats": 40, "price": %s}' % number
    assert _refused(client.post("/trip/", content=body, headers=JSON)) == {"price"}
    assert _refused(client.post("/trip/bulk/", content=f"[{body}]", headers=JSON)) == {"price"}
    optional = '{"name": "Rome", "seats": 40, "price": 1, "discount": %s}' % number
    assert _refused(client.post("/trip/", content=optional, headers=JSON)) == {"discount"}
    trip = _id(client.post("/trip/", json=_trip()))
    assert _refused(client.put(f"/trip/{trip}/", content=body, headers=JSON)) == {"price"}

    answer = client.get("/trip/")
    assert answer.status_code == 200
    assert [record["price"] for record in answer.json()] == [9.5]


def test_a_link_with_such_a_number_is_refused(client):
    guest = _id(client.post("/guest/", json={"name": "Ada"}))
    link = '{"name": "Rome", "seats": 40, "price": 1, "guests": [{"target": %d, "paid": 1e999}]}' % guest
    # 400: the refusal also repeats the whole link, as something that is no id either, and JSON cannot hold that.
    assert client.post("/trip/", content=link, headers=JSON).status_code == 400
    assert client.get("/trip/").json() == []
    trip = _id(client.post("/trip/", json=_trip()))
    assert client.post(f"/trip/{trip}/guests/{guest}/", content='{"paid": 1e999}', headers=JSON).status_code == 422
    assert client.get("/booking/").json() == []


@pytest.mark.parametrize("route", ["/trip/search/", "/trip/paginated/", "/booking/search/", "/booking/paginated/"])
def test_a_float_filter_takes_a_finite_number(client, route):
    name = "price" if "trip" in route else "paid"
    for number in ("inf", "-Infinity", "NaN", "1e999"):
        assert _refused(client.get(route, params={name: number})) == {name}
    assert client.get(route, params={name: "1e3"}).status_code == 200


@pytest.mark.parametrize("number", [2**63, -2**63 - 1, TOO_LARGE])
def test_a_whole_number_of_more_than_64_bits_is_refused(client, number):
    assert _refused(client.post("/trip/", json=_trip(seats=number))) == {"seats"}
    assert _refused(client.post("/trip/", json=_trip(bus=number))) == {"bus"}
    assert _refused(client.post("/trip/", json=_trip(guides=[number]))) == {"guides"}
    assert _refused(client.get("/trip/search/", params={"seats": number})) == {"seats"}
    assert _refused(client.request("DELETE", "/trip/bulk/", json=[number])) == {0}
    assert client.get("/trip/").json() == []


@pytest.mark.parametrize("number", [2**63 - 1, -2**63])
def test_the_largest_numbers_are_stored(client, number):
    trip = _id(client.post("/trip/", json=_trip(seats=number)))
    assert client.get(f"/trip/{trip}/").json()["trip"]["seats"] == number


def test_an_id_of_more_than_64_bits_is_refused_in_every_path(client):
    trip = _id(client.post("/trip/", json=_trip()))
    calls = [("GET", f"/trip/{TOO_LARGE}/", {}), ("PUT", f"/trip/{TOO_LARGE}/", {"json": _trip()}),
             ("DELETE", f"/trip/{TOO_LARGE}/", {}), ("GET", f"/trip/{TOO_LARGE}/guides/", {}),
             ("GET", f"/bus/{TOO_LARGE}/journeys/", {}), ("GET", f"/trip/{TOO_LARGE}/guests/", {}),
             *((method, f"/trip/{trip}/{end}/{TOO_LARGE}/", {}) for end in ("guides", "guests")
               for method in ("POST", "DELETE")),
             ("GET", f"/booking/{TOO_LARGE}/{trip}/", {}), ("DELETE", f"/booking/{trip}/{TOO_LARGE}/", {})]
    assert {(method, path): client.request(method, path, **options).status_code
            for method, path, options in calls} == {(method, path): 422 for method, path, _ in calls}


@pytest.mark.parametrize("query", ["limit=-1", "limit=0", "limit=1001", "limit=100000000", "skip=-1",
                                   f"skip={TOO_LARGE}"])
def test_a_page_outside_the_limits_is_refused(client, query):
    assert _refused(client.get(f"/trip/paginated/?{query}")) == {query.partition("=")[0]}


def test_a_page_has_100_records_unless_asked_and_1000_at_most(client):
    assert client.post("/trip/bulk/", json=[_trip()] * 101).status_code == 200
    page = client.get("/trip/paginated/").json()
    assert (page["skip"], page["limit"], page["total"], len(page["data"])) == (0, 100, 101, 100)
    assert len(client.get("/trip/paginated/?limit=1000&skip=1").json()["data"]) == 100


def test_a_bulk_request_has_1000_items_at_most(client):
    answer = client.post("/trip/bulk/", json=[_trip()] * 1001)
    assert answer.status_code == 422
    assert "1000" in answer.json()["detail"]
    assert client.get("/trip/count/").json() == {"count": 0}

    created = client.post("/trip/bulk/", json=[_trip()] * 1000)
    assert created.status_code == 200
    ids = created.json()["created_ids"]
    assert len(ids) == 1000
    answer = client.request("DELETE", "/trip/bulk/", json=[*ids, 0])
    assert answer.status_code == 422
    assert "1000" in answer.json()["detail"]
    assert client.get("/trip/count/").json() == {"count": 1000}
    assert client.request("DELETE", "/trip/bulk/", json=ids).json()["deleted_count"] == 1000


def test_hand_written_code_still_calls_the_routes_without_the_query_parameters(client):
    """extensions.py may call a generated route as a function: a default must be the value, not FastAPI's Query."""
    import database
    from routers.trip import get_paginated_trip, search_trip
    with database.SessionLocal() as session:
        page = get_paginated_trip(database=session)
        assert (page["skip"], page["limit"]) == (0, 100)
        assert search_trip(database=session) == []


def test_every_route_answers_valid_requests(folder):
    # A process of its own: the app of the other tests stays loaded in this one, whose folder has a ``tests`` too.
    script = f"from tests.generators.backend.generated_app import route_failures; print(route_failures({str(folder)!r}))"
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parents[3], capture_output=True, text=True, timeout=120)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr


def test_a_model_without_numbers_has_no_check_of_them(tmp_path):
    note = Class("Note", attributes={Property("code", StringType, is_id=True), Property("text", StringType)})
    BackendGenerator(DomainModel("Notes", types={note}), output_dir=str(tmp_path)).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "_storable_numbers" not in schemas and "isfinite" not in schemas
    assert "Int64" not in (tmp_path / "routers" / "note.py").read_text(encoding="utf-8")


def test_an_id_and_a_filter_the_code_calls_by_another_name_are_limited_too(tmp_path):
    # The path parameter of Étage is {etage_id}, and ``from`` is ``from_`` in the code.
    model = DomainModel("Tower", types={_class("Étage", **{"from": IntegerType})})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert client.post("/étage/", json={"from": 3}).status_code == 200
        assert client.get("/étage/1/").status_code == 200
        assert len(client.get("/étage/search/?from=3").json()) == 1
        assert client.get("/étage/search/?from=4").json() == []
        assert _refused(client.get(f"/étage/{TOO_LARGE}/")) == {"etage_id"}
        assert _refused(client.get(f"/étage/search/?from={TOO_LARGE}")) == {"from"}
        assert _refused(client.post("/étage/", json={"from": TOO_LARGE})) == {"from"}


def test_a_link_id_is_limited_where_no_class_has_a_number_of_its_own(tmp_path):
    student, course, room, club = (_class(name, name=StringType) for name in ("Student", "Course", "Room", "Club"))
    enrolled = _linked("enrolled", student, "students", MANY, course, "courses", MANY)
    enrolment = AssociationClass("Enrolment", {Property("note", StringType, is_optional=True)}, enrolled)
    model = DomainModel("School", types={student, course, room, club, enrolment}, associations={
        enrolled, _linked("held", course, "lessons", MANY, room, "room", Multiplicity(0, 1)),
        _linked("meets", club, "clubs", MANY, room, "rooms", MANY)})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        ids = {name: _id(client.post(f"/{name}/", json={"name": "a"})) for name in ("student", "course", "room", "club")}
        links = [("course", {"room": TOO_LARGE}), ("club", {"rooms": [TOO_LARGE]}), ("student", {"courses": [TOO_LARGE]}),
                 ("student", {"courses": [{"target": TOO_LARGE}]}), ("course", {"students": [{"target": TOO_LARGE}]})]
        calls = [call for name, link in links for call in (
            ("POST", f"/{name}/", {"name": "b", **link}), ("PUT", f"/{name}/{ids[name]}/", {"name": "b", **link}))]
        calls += [("POST", "/enrolment/", {"students": ids["student"], "courses": ids["course"], end: TOO_LARGE})
                  for end in ("students", "courses")]
        assert [(call, status) for call in calls
                if (status := client.request(call[0], call[1], json=call[2]).status_code) != 422] == []


@pytest.mark.parametrize("numbered", [False, True])
def test_an_association_class_between_keys_that_are_no_numbers_starts(tmp_path, numbered):
    # "Pint" has the letters of "int".
    pint = Enumeration("Pint", literals={EnumerationLiteral("SMALL"), EnumerationLiteral("LARGE")})
    stop, line = (Class(name, attributes={Property("code", pint, is_id=True)}) for name in ("Stop", "Line"))
    calls = _linked("calls", stop, "stops", MANY, line, "lines", MANY)
    call = AssociationClass("Call", {Property("note", StringType)}, calls)
    types, associations = {stop, line, call, pint}, {calls}
    if numbered:
        depot = _class("Depot", place=StringType)
        types.add(depot)
        associations.add(_linked("kept", call, "calls", MANY, depot, "depot", Multiplicity(0, 1)))
    BackendGenerator(DomainModel("Net", types=types, associations=associations), output_dir=str(tmp_path),
                     tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert client.get("/call/").json() == []


@pytest.mark.parametrize("name", ["Int64", "Limit", "ge", "Field", "FiniteFloat", "Annotated", "Query", "ValidationError", "isfinite", "len"])
@pytest.mark.parametrize("kind", ["class", "enumeration"])
def test_a_type_of_the_model_named_like_what_the_limits_use(tmp_path, kind, name):
    trip = _class("Trip", seats=IntegerType, price=FloatType)
    if kind == "class":
        type_ = _class(name, size=IntegerType)
    else:
        type_ = Enumeration(name, literals={EnumerationLiteral("SMALL"), EnumerationLiteral("LARGE")})
        trip.add_attribute(Property("size", type_))
    BackendGenerator(DomainModel("Agency", types={trip, type_}), output_dir=str(tmp_path), tests=True).generate()
    assert route_failures(tmp_path) == []
    with booted(tmp_path) as (client, _):
        assert client.get(f"/trip/{TOO_LARGE}/").status_code == 422
        body = '{"seats": 1, "price": 1e999, "size": "SMALL"}'
        assert client.post("/trip/", content=body, headers=JSON).status_code == 422
