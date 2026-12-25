"""A detailed list reads each relation once, not once per record.

``GET /customer/?detailed=true``, which every table with a relation column uses, ran one more query per record and
relation: 5,001 statements for 5,000 customers. No foreign key had an index, so each of them read the whole table.
"""
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator

ONE, OPTIONAL, MANY = Multiplicity(1, 1), Multiplicity(0, 1), Multiplicity(0, "*")


def _linked(name, first, first_end, first_multiplicity, second, second_end, second_multiplicity):
    return BinaryAssociation(name, {Property(first_end, first, multiplicity=first_multiplicity),
                                    Property(second_end, second, multiplicity=second_multiplicity)})


def _shop():
    """A person with every kind of relation: to-one, 1:N, N:M, an association class, and both self-associations."""
    person, city, order, tag, course = (Class(name, attributes={Property("name", StringType)})
                                        for name in ("Person", "City", "Order", "Tag", "Course"))
    enrolled = _linked("enrolled", person, "students", MANY, course, "courses", MANY)
    enrolment = AssociationClass("Enrolment", {Property("grade", IntegerType, is_optional=True)}, enrolled)
    return DomainModel("Shop", types={person, city, order, tag, course, enrolment}, associations={
        enrolled,
        _linked("lives", person, "people", MANY, city, "city", OPTIONAL),
        _linked("ordered", person, "customer", ONE, order, "orders", MANY),
        _linked("tagged", person, "tagged", MANY, tag, "tags", MANY),
        _linked("reports", person, "team", MANY, person, "boss", OPTIONAL),
        _linked("marriage", person, "husband", OPTIONAL, person, "wife", OPTIONAL)})


_SCRIPT = """
from sqlalchemy import event
from database import SessionLocal

statements = []
event.listen(SessionLocal.kw["bind"], "before_cursor_execute", lambda *args: statements.append(args[2]))


def post(path, **body):
    answer = client.post(path, json=body)
    assert answer.status_code == 200, answer.text
    answer = answer.json()
    return next((value for value in answer.values() if isinstance(value, dict)), answer)["id"]


def read(path, **params):
    statements.clear()
    answer = client.get(path, params=params)
    assert answer.status_code == 200, answer.text
    return len(statements), answer.json()


city, tags = post("/city/", name="L"), [post("/tag/", name=name) for name in "ab"]
courses = [post("/course/", name=name) for name in "xy"]
people = []


def grow(size):
    while len(people) < size:
        number = len(people)
        people.append(post("/person/", name=f"p{number}", city=city, tags=tags[:number % 3],
                           boss=people[0] if people else None,
                           courses=[{"target": course, "grade": number} for course in courses[:number % 3]]))
        for name in range(number % 3):
            post("/order/", name=f"o{number}-{name}", customer=people[-1])


counts = {}
for size in (5, 50):
    grow(size)
    counts[size] = [read("/person/", detailed=True)[0], read("/person/paginated/", detailed=True)[0]]
client.put(f"/person/{people[1]}/", json={"name": "p1", "city": city, "boss": people[0], "wife": people[2]})
listed = {person["name"]: person for person in read("/person/", detailed=True)[1]}
paged = read("/person/paginated/", skip=5, limit=1, detailed=True)[1]


def names(records):
    return [record["name"] for record in records]


part = {flag: read("/person/", skip=48, limit=3, detailed=flag)[1] for flag in (True, False)}
whole = read("/person/", detailed=True)[1]
chosen = read("/person/", detailed=True, ids=[people[7], people[3], 999999])[1]
refused = [client.get("/person/", params=params).status_code for params in ({"limit": 0}, {"limit": 1001}, {"skip": -1})]


p0, p1, p2, p5 = (listed[name] for name in ("p0", "p1", "p2", "p5"))
print(json.dumps({
    "part": {str(flag): names(rows) for flag, rows in part.items()}, "refused": refused,
    "chosen": [chosen == [whole[3], whole[7]], client.get("/person/", params={"ids": "x"}).status_code],
    "same": [part[True] == whole[48:51], [person["id"] for person in whole] == sorted(people)],
    "counts": counts, "bosses": [p0["boss"], p5["boss"]["name"]], "team": names(p0["team"]),
    "married": [p1["husband"], p1["wife"], p2["husband"], p2["wife"]],
    "p5": [p5["city"]["name"], names(p5["orders"]), names(p5["tags"]), names(p5["courses"]),
           [[link["courses_id"], link["grade"]] for link in p5["courses_links"]]],
    "p0": [p0["orders"], p0["tags"], p0["courses"], p0["courses_links"]],
    "paged": {key: value for key, value in paged["data"][0].items() if key.endswith("_ids")}}))
"""


def test_a_detailed_list_runs_the_same_queries_for_any_number_of_records(run_generated_backend):
    seen = run_generated_backend(_shop(), _SCRIPT)
    assert seen["counts"]["5"] == seen["counts"]["50"]
    assert seen["bosses"] == [None, "p0"]
    assert seen["team"] == [f"p{number}" for number in range(1, 50)]
    assert sorted(person["name"] for person in seen["married"] if person) == ["p1", "p2"]
    assert seen["p5"] == ["L", ["o5-0", "o5-1"], ["a", "b"], ["x", "y"], [[1, 5], [2, 5]]]
    assert seen["p0"] == [[], [], [], []]
    assert seen["paged"] == {"tag_ids": [1, 2], "courses_ids": [1, 2], "orders_ids": [5, 6], "team_ids": []}


def test_a_list_can_be_read_in_parts(run_generated_backend):
    """A table of 50,000 records had to load them all to show the first ten."""
    seen = run_generated_backend(_shop(), _SCRIPT)
    assert seen["part"] == {"True": ["p48", "p49"], "False": ["p48", "p49"]}
    # A part has the records, with their relations, that the whole list has at that place
    assert seen["same"] == [True, True]
    assert seen["refused"] == [422, 422, 422]
    # The page of one record, and the tables on it, ask for the records they show
    assert seen["chosen"] == [True, 422]


def test_a_foreign_key_has_an_index(tmp_path):
    """Except where the database already has one: a unique column, or the first column of the key."""
    SQLAlchemyGenerator(_shop(), output_dir=str(tmp_path)).generate()
    lines = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8").splitlines()
    indexed = {line.strip().split(":")[0].split(",")[0] for line in lines if "index=True" in line}
    keys = {line.strip().split(":")[0].split(",")[0] for line in lines if "ForeignKey_(\"" in line}
    unique = {line.strip().split(":")[0] for line in lines if "unique=True" in line}
    assert indexed == {"city_id", "customer_id", "boss_id", "students_id", 'Column_("tags"'}
    assert keys - indexed - unique == {"courses_id", 'Column_("tagged"'}


def test_the_list_of_a_class_with_a_secret_key_has_no_order_and_no_offset_of_its_own(tmp_path):
    """The order would tell how the secrets compare, and SQL Server refuses an offset without an order."""
    from besser.generators.backend import BackendGenerator

    key = Class("Session", attributes={Property("access_token", StringType, is_id=True), Property("name", StringType)})
    BackendGenerator(DomainModel("Safe", types={key}), output_dir=str(tmp_path)).generate()
    router = next(tmp_path.rglob("routers/session.py")).read_text(encoding="utf-8")
    listing = router[router.index("def get_all_session("):router.index("def get_count_session(")]
    assert "order_by" not in listing and "query.offset(skip or None).limit(limit)" in listing
