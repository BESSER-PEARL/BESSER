"""Lists that filter and sort on the server.

``/member/search/?status=LEFT`` answered ACTIVE members too: enumerations, dates and datetimes were no filters, and
FastAPI drops a parameter it does not know. ``sort=`` did nothing, and a page had no ORDER BY, so nothing kept two
pages of one list from sharing a row.
"""
import json
from datetime import timedelta

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType, TimeDeltaType,
    TimeType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.endpoints import class_endpoints
from tests.generators.backend.generated_app import booted, route_failures

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

MANY = Multiplicity(0, "*")
# name, status, since, active, seen
MEMBERS = [("Cleo", "LEFT", "2025-12-31", True, "2026-03-01T08:00:00"),
           ("Abel", "ACTIVE", "2026-01-01", True, "2026-03-01T18:30:00"),
           ("Ed", "LEFT", "2026-06-30", False, "2026-03-02T00:00:00"),
           ("Bea", "PAUSED", "2026-07-01", True, None),
           ("Dora", "ACTIVE", "2026-03-15", False, "2026-04-01T12:00:00"),
           ("Abel", "LEFT", "2026-02-02", True, None)]
ROUTES = ("/member/search/", "/member/paginated/")


def _enumeration(name, *literals):
    return Enumeration(name, literals={EnumerationLiteral(literal) for literal in literals})


def _association(name, first, first_end, second, second_end):
    return BinaryAssociation(name, {Property(first_end, first, multiplicity=MANY),
                                    Property(second_end, second, multiplicity=MANY)})


def _club():
    status = _enumeration("Status", "ACTIVE", "LEFT", "PAUSED")
    member = Class("Member", attributes={
        Property("name", StringType), Property("status", status), Property("since", DateType),
        Property("active", BooleanType), Property("seen", DateTimeType, is_optional=True)})
    return DomainModel("Club", types={status, member})


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("club")
    BackendGenerator(_club(), output_dir=str(folder), tests=True).generate()
    with booted(folder) as (client, _):
        for name, status, since, active, seen in MEMBERS:
            answer = client.post("/member/", json={"name": name, "status": status, "since": since, "active": active,
                                                   "seen": seen})
            assert answer.status_code == 200, answer.text
        yield client


def _records(client, route, **params):
    answer = client.get(route, params=params)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    if isinstance(body, list):
        return body
    assert body["total"] == len(body["data"])
    return body["data"]


def _ids(client, route, **params):
    return [record["id"] for record in _records(client, route, **params)]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("params, ids", [
    ({"status": "LEFT"}, [1, 3, 6]),
    ({"since": "2026-06-30"}, [3]),
    ({"since_from": "2026-01-01", "since_to": "2026-06-30"}, [2, 3, 5, 6]),
    ({"since_from": "2026-07-01"}, [4]),
    ({"since_to": "2025-12-31"}, [1]),
    ({"seen": "2026-03-02T00:00:00"}, [3]),
    ({"seen_from": "2026-03-01T18:30:00", "seen_to": "2026-03-02T00:00:00"}, [2, 3]),
    ({"name": "bE"}, [2, 4, 6]),
    ({"active": "false"}, [3, 5]),
    ({"status": "LEFT", "active": "true", "since_from": "2026-01-01"}, [6]),
])
def test_both_lists_answer_only_the_records_the_filters_leave(client, route, params, ids):
    assert _ids(client, route, **params) == ids


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name, value", [("status", "GONE"), ("status", "left"), ("since", "June"), ("since_to", "x"),
                                         ("seen_from", "x")])
def test_a_filter_value_of_the_wrong_type_is_refused(client, route, name, value):
    answer = client.get(route, params={name: value})
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["loc"] == ["query", name]


@pytest.mark.parametrize("sort, ids", [
    ("name", [2, 6, 4, 1, 5, 3]), ("-name", [3, 5, 1, 4, 2, 6]), ("name,-since", [6, 2, 4, 1, 5, 3]),
    ("-id", [6, 5, 4, 3, 2, 1]), ("-active, name", [2, 6, 4, 1, 5, 3]), ("name,-name", [2, 6, 4, 1, 5, 3]),
    ("", [1, 2, 3, 4, 5, 6]), (None, [1, 2, 3, 4, 5, 6]),
])
def test_a_page_is_sorted_and_the_key_decides_between_equals(client, sort, ids):
    assert _ids(client, "/member/paginated/", **({} if sort is None else {"sort": sort})) == ids


@pytest.mark.parametrize("sort", ["nosuch", "name,nosuch", "-", "name,", "__table__", "--name"])
def test_an_unknown_sort_field_is_refused_and_the_others_are_named(client, sort):
    answer = client.get("/member/paginated/", params={"sort": sort})
    assert answer.status_code == 422
    assert all(name in answer.json()["detail"] for name in ("id", "active", "name", "seen", "since", "status"))


@pytest.mark.parametrize("sort", [None, "name", "-status"])
def test_consecutive_pages_share_no_record(client, sort):
    params = {"limit": 2, **({"sort": sort} if sort else {})}
    pages = [client.get("/member/paginated/", params={**params, "skip": skip}).json() for skip in (0, 2, 4)]
    assert [page["total"] for page in pages] == [6] * 3
    ids = [record["id"] for page in pages for record in page["data"]]
    assert len(ids) == 6 and set(ids) == {1, 2, 3, 4, 5, 6}


def test_the_total_of_a_page_counts_what_the_filters_leave(client):
    page = client.get("/member/paginated/", params={"status": "LEFT", "limit": 1, "skip": 1}).json()
    assert (page["total"], [record["id"] for record in page["data"]]) == (3, [3])


def test_the_limits_of_a_page_stay(client):
    for query in ("limit=1001", "limit=0", "skip=-1"):
        assert client.get(f"/member/paginated/?sort=name&{query}").status_code == 422


def test_hand_written_code_calls_the_routes_as_before(client):
    import database
    from routers.member import get_paginated_member, search_member
    from sql_alchemy import Status
    with database.SessionLocal() as session:
        assert get_paginated_member(0, 2, False, session)["total"] == 6
        assert [record.id for record in search_member(name="abel", database=session)] == [2, 6]
        page = get_paginated_member(database=session, sort="-id", status=Status.LEFT)
        assert [record.id for record in page["data"]] == [6, 3, 1]


def _parameters(client, contract):
    """``{route: (parameters of the app, parameters of the contract)}`` of the list routes."""
    paths = client.get("/openapi.json").json()["paths"]
    return {route["path"]: (sorted(p["name"] for p in paths[route["path"]]["get"].get("parameters", [])),
                            sorted(query["name"] for query in route["query"]))
            for route in contract["routes"] if route["op"] in ("page", "search") and route["group"] == "crud"}


def test_list_search_finds_a_text_in_any_attribute_and_numbers_in_a_range(tmp_path):
    thing = Class("Thing", attributes={Property("title", StringType), Property("passwordHash", StringType)})
    offer = Class("Offer", attributes={
        Property("place", StringType, is_optional=True), Property("price", FloatType), Property("seats", IntegerType)})
    # Its own attribute keeps the name, and so does the end of a range
    note = Class("Note", attributes={
        Property("search", StringType), Property("body", StringType), Property("size", IntegerType),
        Property("size_from", IntegerType)})
    model = DomainModel("Offers", types={thing, offer, note}, generalizations={Generalization(thing, offer)})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True, list_search=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    with booted(tmp_path) as (client, _):
        for title, place, price, seats in [("Bus to Metz", "Arlon", 5, 40), ("Arlon tour", None, 12.5, 8), ("Boat", "Trier", 30, 8)]:
            answer = client.post("/offer/", json={
                "title": title, "passwordHash": "arlon", "place": place, "price": price, "seats": seats})
            assert answer.status_code == 200, answer.text
        for route in ("/offer/search/", "/offer/paginated/"):
            # The stored secret holds the text too, and is not searched
            assert _ids(client, route, search="ARLON") == [1, 2]
            assert _ids(client, route, search="arlon", price_from=10) == [2]
            assert _ids(client, route, price_from=5, price_to=12.5) == [1, 2]
            assert _ids(client, route, seats_to=8) == [2, 3]
        assert client.get("/offer/search/", params={"price_from": "x"}).status_code == 422
        parameters = _parameters(client, contract)
    assert all(app == described for app, described in parameters.values())
    assert parameters["/note/search/"][0] == ["body", "search", "size", "size_from", "size_from_from", "size_from_to", "size_to"]


def test_without_list_search_there_is_none(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "search" not in {parameter["name"] for route in ROUTES for parameter in paths[route]["get"]["parameters"]}


def test_names_the_route_uses_itself(tmp_path):
    """Attributes named like the page's own parameters, a variable of the route, a class, a join table or the range
    of another attribute; and two that Python or SQLAlchemy keep for themselves."""
    kind = _enumeration("Kind", "A", "B")
    entry = Class("Entry", attributes={
        *(Property(name, kind) for name in ("query", "limit", "total", "label", "Tag", "metadata", "from")),
        Property("database", DateType), Property("sort", StringType), Property("skip", IntegerType),
        Property("detailed", BooleanType), Property("order", DateTimeType), Property("keys", DateType),
        Property("at", DateType), Property("at_from", IntegerType), Property("columns", StringType)})
    tag = Class("Tag", attributes={Property("text", StringType)})
    model = DomainModel("Names", types={kind, entry, tag}, associations={_association("Label", entry, "entries", tag, "tags")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    with booted(tmp_path) as (client, _):
        tag_id = client.post("/tag/", json={"text": "x"}).json()["tag"]["id"]
        values = {name: "A" for name in ("query", "limit", "total", "label", "Tag", "metadata", "from")}
        values |= {"database": "2026-01-01", "sort": "s", "skip": 7, "detailed": True, "order": "2026-01-01T10:00:00",
                   "keys": "2026-01-01", "at": "2026-01-01", "at_from": 3, "columns": "c", "tags": [tag_id]}
        for changes in ({}, {"query": "B", "total": "B", "label": "B", "Tag": "B", "metadata": "B", "from": "B",
                             "database": "2026-02-01", "order": "2026-02-01T10:00:00", "keys": "2026-02-01", "at_from": 4}):
            answer = client.post("/entry/", json={**values, **changes})
            assert answer.status_code == 200, answer.text
        for name, value in {"query": "B", "total": "B", "label": "B", "Tag": "B", "metadata": "B", "from": "B",
                            "database": "2026-02-01", "database_from": "2026-01-02", "order_from": "2026-01-02",
                            "keys": "2026-02-01", "at_from": 4}.items():
            assert _ids(client, "/entry/search/", **{name: value}) == [2], name
            page = client.get("/entry/paginated/", params={name: value, "detailed": True, "sort": "-limit"})
            assert page.status_code == 200, page.text
            assert [item["entry"]["id"] for item in page.json()["data"]] == [2], name
            assert page.json()["data"][0]["tag_ids"] == [tag_id]
        for name in ("limit", "skip", "sort", "detailed", "from", "metadata", "database"):
            assert len(_records(client, "/entry/paginated/", sort=f"-{name}")) == 2
        # The page's own parameter keeps the name; the search still filters by the attribute.
        assert client.get("/entry/paginated/?limit=1").json()["total"] == 2
        assert _ids(client, "/entry/search/", limit="A", skip=7) == [1, 2]
        for path, (served, listed) in _parameters(client, contract).items():
            assert served == listed, path
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("kind, name", [
    *((kind, name) for kind in ("class", "enumeration", "association")
      for name in ("Sort", "sort", "order", "columns", "field", "query", "HTTPException", "Annotated")),
    # The router and sql_alchemy.py each have a variable of that name.
    ("enumeration", "router"), ("enumeration", "engine"),
    # Functions of the router before the search route.
    ("enumeration", "get_all_trip"), ("enumeration", "get_count_trip"), ("enumeration", "get_paginated_trip")])
def test_a_name_of_the_model_that_the_lists_use(tmp_path, kind, name):
    trip, stop = Class("Trip", attributes={Property("title", StringType)}), Class("Stop", attributes={Property("place", StringType)})
    types, associations = {trip, stop}, set()
    if kind == "class":
        types.add(Class(name, attributes={Property("day", DateType)}))
    elif kind == "enumeration":
        types.add(_enumeration(name, "A", "B"))
        trip.add_attribute(Property("size", next(t for t in types if t.name == name)))
        trip.add_attribute(Property("from", next(t for t in types if t.name == name)))
    else:
        associations.add(_association(name, trip, "trips", stop, "stops"))
    BackendGenerator(DomainModel("Agency", types=types, associations=associations), output_dir=str(tmp_path),
                     tests=True).generate()
    with booted(tmp_path) as (client, _):
        for title in "ab":
            assert client.post("/trip/", json={"title": title, "size": "A", "from": "A"}).status_code == 200
        page = client.get("/trip/paginated/?sort=-title&detailed=true").json()["data"]
        assert [item.get("trip", item)["title"] for item in page] == ["b", "a"]
        if kind == "enumeration":
            assert [len(_records(client, route, size=size)) for route in ("/trip/search/", "/trip/paginated/")
                    for size in "AB"] == [2, 0, 2, 0]
            assert [len(_records(client, "/trip/paginated/", **{"from": value})) for value in "AB"] == [2, 0]
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("attributes, other", [
    ({"database": DateType, "database_filter": StringType}, None),
    ({"from": DateType, "from__from": StringType}, None),
    # Beside a class of that name the route calls its own argument or variable sort_, database_, query_.
    ({"sort_": StringType}, "sort"), ({"database_": DateType}, "database"), ({"query_": StringType}, "query"),
    ({"HTTPException_": StringType}, "HTTPException")])
def test_each_filter_has_an_argument_of_its_own(tmp_path, attributes, other):
    entry = Class("Entry", attributes={Property("title", StringType), *(Property(*item) for item in attributes.items())})
    types = {entry} | ({Class(other, attributes={Property("text", StringType)})} if other else set())
    BackendGenerator(DomainModel("Names", types=types), output_dir=str(tmp_path), tests=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    values = {name: ("2026-01-01", "2026-02-01") if type_ is DateType else ("a", "b") for name, type_ in attributes.items()}
    with booted(tmp_path) as (client, _):
        for index in (0, 1):
            body = {"title": "t", **{name: pair[index] for name, pair in values.items()}}
            assert client.post("/entry/", json=body).status_code == 200
        for route in ("/entry/search/", "/entry/paginated/"):
            for name, type_ in attributes.items():
                assert _ids(client, route, **{name: values[name][1]}) == [2], (route, name)
                if type_ is DateType:
                    assert _ids(client, route, **{f"{name}_from": "2026-01-02"}) == [2]
                    assert _ids(client, route, **{f"{name}_to": "2026-01-02"}) == [1]
        assert _ids(client, "/entry/paginated/", sort="-id") == [2, 1]
        assert client.get("/entry/paginated/?sort=nosuch").status_code == 422
        for path, (served, listed) in _parameters(client, contract).items():
            assert served == listed, path
        if "database_filter" in attributes:  # hand-written code passes it under the attribute's name
            import database
            from routers.entry import search_entry
            with database.SessionLocal() as session:
                assert [record.id for record in search_entry(database_filter="b", database=session)] == [2]
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("name", ["router", "engine"])
@pytest.mark.parametrize("taken_by", ["class", "association"])
def test_the_second_name_of_an_enumeration_is_free(tmp_path, name, taken_by):
    """The router imports the enumeration ``router`` under another name, which was ``router_values`` whatever the
    model calls so."""
    kind, stop = _enumeration(name, "A", "B"), Class("Stop", attributes={Property("place", StringType)})
    entry = Class(f"{name}_values" if taken_by == "class" else "Entry", attributes={
        Property("title", StringType), Property("status", kind)})
    links = {_association(f"{name}_values", entry, "entries", stop, "stops")} if taken_by == "association" else set()
    BackendGenerator(DomainModel("Names", types={kind, stop, entry}, associations=links), output_dir=str(tmp_path),
                     tests=True).generate()
    path = f"/{entry.name.lower()}/"
    with booted(tmp_path) as (client, _):
        for status in "AB":
            assert client.post(path, json={"title": "t", "status": status}).status_code == 200
        for route in ("search/", "paginated/"):
            assert _ids(client, path + route, status="B") == [2]
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("key", ["passwordHash", "apiToken"])
@pytest.mark.parametrize("inherited", [False, True])
def test_the_order_of_a_list_does_not_follow_a_secret_key(tmp_path, key, inherited):
    """Whoever can create accounts would find a stored hash by where their own lands."""
    owner = Class("Owner", is_abstract=True, attributes={Property(key, StringType, is_id=True)}) if inherited else None
    account = Class("Account", attributes={Property("label", StringType), Property("since", DateType),
                                           *(() if inherited else [Property(key, StringType, is_id=True)])})
    model = DomainModel("Portal", types={account} | ({owner} if inherited else set()),
                        generalizations={Generalization(owner, account)} if inherited else set())
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        for secret, label, since in (("m", "b", "2026-01-01"), ("a", "c", "2026-01-02"), ("z", "a", "2026-01-03"),
                                     ("b", "a", "2026-01-04")):
            assert client.post("/account/", json={key: secret, "label": label, "since": since}).status_code == 200
        for sort in (key, f"-{key}", f"label,{key}"):
            answer = client.get("/account/paginated/", params={"sort": sort})
            assert answer.status_code == 422
            assert answer.json()["detail"].partition(": ")[2] == "label, since"
        days = {route: [record["since"][-1] for record in _records(client, route)]
                for route in ("/account/paginated/", "/account/search/")}
        assert days == dict.fromkeys(days, ["3", "4", "1", "2"])
        pages = [client.get(f"/account/paginated/?limit=1&skip={skip}&sort=-label").json()["data"][0]["since"][-1]
                 for skip in range(4)]
        assert pages == ["2", "1", "3", "4"]
        if inherited:
            assert client.get(f"/owner/paginated/?sort={key}").status_code == 422
            assert len(_records(client, "/owner/paginated/")) == 4


def test_a_class_with_only_a_secret_key_still_has_a_list(tmp_path):
    account = Class("Account", attributes={Property("passwordHash", StringType, is_id=True)})
    BackendGenerator(DomainModel("Portal", types={account}), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert client.post("/account/", json={"passwordHash": "a"}).status_code == 200
        assert client.get("/account/paginated/").json()["total"] == 1
        assert client.get("/account/paginated/?sort=passwordHash").status_code == 422


def test_secret_password_and_derived_attributes_neither_filter_nor_sort(tmp_path):
    account = Class("Account", attributes={
        Property("email", StringType), Property("passwordHash", StringType), Property("password_digest", StringType),
        Property("resetToken", StringType), Property("notes", AnyType, is_optional=True),
        Property("closed", DateType, is_derived=True), Property("state", _enumeration("State", "ON", "OFF"))})
    model = DomainModel("Portal", types={account, next(a.type for a in account.attributes if a.name == "state")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        paths = client.get("/openapi.json").json()["paths"]
        assert [p["name"] for p in paths["/account/paginated/"]["get"]["parameters"]] == [
            "skip", "limit", "detailed", "sort", "email", "state"]
        assert [p["name"] for p in paths["/account/search/"]["get"]["parameters"]] == ["email", "state"]
        for name in ("passwordHash", "password_digest", "resetToken", "closed", "notes"):
            answer = client.get(f"/account/paginated/?sort={name}")
            assert answer.status_code == 422
            assert answer.json()["detail"].partition(": ")[2] == "id, email, state"


def test_a_class_with_only_a_password_to_search_has_no_search_route(tmp_path):
    """No answer holds ``passwordOld``, so a search by a part of it would tell its value character by character."""
    account = Class("Account", attributes={Property("passwordOld", StringType), Property("since", DateType)})
    model = DomainModel("Portal", types={account})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert "/account/search/" not in client.get("/openapi.json").json()["paths"]
    assert "GET /account/search/" not in class_endpoints(account, model)


def test_times_and_durations_sort(tmp_path):
    shift = Class("Shift", attributes={Property("starts", TimeType), Property("lasts", TimeDeltaType)})
    BackendGenerator(DomainModel("Work", types={shift}), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        for starts, hours in (("08:00:00", 9), ("06:00:00", 10), ("07:00:00", 8)):
            body = {"starts": starts, "lasts": timedelta(hours=hours).total_seconds()}
            assert client.post("/shift/", json=body).status_code == 200
        assert _ids(client, "/shift/paginated/", sort="starts") == [2, 3, 1]
        assert _ids(client, "/shift/paginated/", sort="-lasts") == [2, 1, 3]


def test_a_text_key_an_inherited_attribute_and_a_link_have_an_order(tmp_path):
    level = _enumeration("Level", "LOW", "HIGH")
    person = Class("Person", attributes={Property("born", DateType), Property("level", level)})
    student, course = Class("Student", attributes={Property("name", StringType)}), Class("Course", attributes={
        Property("code", StringType, is_id=True), Property("title", StringType)})
    takes = _association("takes", student, "students", course, "courses")
    enrollment = AssociationClass("Enrollment", {Property("on", DateType), Property("level", level)}, takes)
    model = DomainModel("School", types={level, person, student, course, enrollment}, associations={takes},
                        generalizations={Generalization(person, student)})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    with booted(tmp_path) as (client, _):
        for code in ("c", "a", "b"):
            assert client.post("/course/", json={"code": code, "title": "t"}).status_code == 200
        students = [client.post("/student/", json={"name": name, "born": born, "level": level}).json()["student"]["id"]
                    for name, born, level in (("Ann", "2001-01-01", "LOW"), ("Bob", "2000-01-01", "HIGH"))]
        for student_id, code, on in ((students[1], "a", "2026-01-02"), (students[0], "b", "2026-01-01"),
                                     (students[0], "a", "2026-01-02")):
            answer = client.post("/enrollment/", json={"students": student_id, "courses": code, "on": on, "level": "LOW"})
            assert answer.status_code == 200, answer.text
        for route in ("/course/paginated/", "/course/search/"):
            assert [record["code"] for record in _records(client, route)] == ["a", "b", "c"]
        assert [record["code"] for record in _records(client, "/course/paginated/", sort="title,-code")] == ["c", "b", "a"]
        assert [record["name"] for record in _records(client, "/student/paginated/", sort="born")] == ["Bob", "Ann"]
        assert [record["name"] for record in _records(client, "/student/search/", level="LOW")] == ["Ann"]
        links = [[record["courses_id"], record["students_id"]]
                 for record in _records(client, "/enrollment/paginated/", sort="on")]
        assert links == [["b", students[0]], ["a", students[0]], ["a", students[1]]]
        for path, (served, listed) in _parameters(client, contract).items():
            assert served == listed, path
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("own_type", [False, True])
def test_records_of_an_abstract_class_with_the_same_id_have_an_order(tmp_path, own_type):
    payment = Class("Payment", is_abstract=True, attributes={Property("paid", DateType)})
    if own_type:
        payment.add_attribute(Property("type", StringType))
    card, cash = Class("Card", attributes={Property("network", StringType)}), Class("Cash")
    model = DomainModel("Pay", types={payment, card, cash},
                        generalizations={Generalization(payment, card), Generalization(payment, cash)})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    kind = "type_" if own_type else "type"
    with booted(tmp_path) as (client, _):
        for day in ("2026-01-01", "2026-01-02"):
            for name in ("cash", "card"):
                body = {"paid": day, "network": "v", "type": "t"}
                assert client.post(f"/{name}/", json=body).status_code == 200
        pages = [client.get("/payment/paginated/", params={"limit": 1, "skip": skip}).json()["data"][0]
                 for skip in range(4)]
        assert [(record["id"], record[kind]) for record in pages] == [(1, "card"), (1, "cash"), (2, "card"), (2, "cash")]
        latest = _records(client, "/payment/paginated/", sort="-paid", paid_from="2026-01-01")
        assert [(record["id"], record[kind]) for record in latest] == [(2, "card"), (2, "cash"), (1, "card"), (1, "cash")]


def test_a_class_with_nothing_the_search_filtered_by_still_has_no_search(tmp_path):
    level = _enumeration("Level", "LOW", "HIGH")
    day = Class("Day", attributes={Property("on", DateType), Property("level", level)})
    BackendGenerator(DomainModel("Days", types={day, level, Class("Empty")}), output_dir=str(tmp_path), tests=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    assert "/day/search/" not in {route["path"] for route in contract["routes"]}
    with booted(tmp_path) as (client, _):
        for on, name in (("2026-01-02", "LOW"), ("2026-01-01", "HIGH")):
            assert client.post("/day/", json={"on": on, "level": name}).status_code == 200
        assert _ids(client, "/day/paginated/", level="LOW") == [1]
        assert _ids(client, "/day/paginated/", sort="on") == [2, 1]
        assert client.get("/empty/paginated/?sort=-id").status_code == 200


def test_the_documentation_of_the_api_names_the_parameters(tmp_path):
    BackendGenerator(_club(), output_dir=str(tmp_path)).generate()
    page, search = (next(line for line in (tmp_path / "API.md").read_text(encoding="utf-8").splitlines()
                         if f"`GET {route}`" in line) for route in reversed(ROUTES))
    for line in (page, search):
        assert "`status` Status" in line and "`since_from` date" in line and "`since_to` date" in line
    assert "`sort` str" in page and "`sort`" not in search
