"""Models and records whose requests answered 500."""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    IntegerType, Multiplicity, Property, StringType,
)

OPTIONAL, MANY = Multiplicity(0, 1), Multiplicity(0, "*")


def _abstract():
    level = Enumeration("Level", {EnumerationLiteral("LOW"), EnumerationLiteral("HIGH")})
    return Class("Record", is_abstract=True, attributes={
        Property("note", StringType), Property("size", IntegerType), Property("level", level),
        Property("tags", StringType, multiplicity=MANY)}), level


def _no_subclass():
    record, level = _abstract()
    return DomainModel("Notes", types={record, level, Class("Book", attributes={Property("title", StringType)})})


def _nothing_else():
    record, level = _abstract()
    return DomainModel("Notes", types={record, level, Class("Party", is_abstract=True)})


def _only_an_association_class():
    record, level = _abstract()
    student, course = (Class(name, attributes={Property("name", StringType)}) for name in ("Student", "Course"))
    enrols = BinaryAssociation("enrols", {Property("student", student, multiplicity=MANY),
                                          Property("course", course, multiplicity=MANY)})
    enrollment = AssociationClass("Enrollment", {Property("grade", IntegerType)}, enrols)
    return DomainModel("Notes", types={record, level, student, course, enrollment}, associations={enrols},
                       generalizations={Generalization(record, enrollment)})


@pytest.mark.parametrize("model", [_no_subclass, _nothing_else, _only_an_association_class])
def test_an_abstract_class_without_a_table_below_it_has_no_records(run_generated_backend, model):
    """A query for it failed, and /statistics of the whole app with it."""
    answers = run_generated_backend(model(), """
        def get(path):
            answer = client.get(path)
            return [answer.status_code, answer.json()]
        print(json.dumps({
            "list": get("/record/"), "filtered": get("/record/search/?note=a&size=1"),
            "page": get("/record/paginated/?sort=-note&level=LOW&tags=a"), "count": get("/record/count/"),
            "statistics": get("/statistics"), "one": client.get("/record/1/").status_code,
            "delete": client.delete("/record/1/").status_code,
        }))
    """)

    status, statistics = answers.pop("statistics")
    assert status == 200 and statistics["record_count"] == 0
    assert answers == {
        "list": [200, []], "filtered": [200, []], "count": [200, {"count": 0}],
        "page": [200, {"total": 0, "skip": 0, "limit": 100, "data": []}], "one": 404, "delete": 404}


def test_a_subclass_added_by_hand_is_read_through_the_abstract_class(run_generated_backend, tmp_path):
    """One without the mapping arguments of a concrete subclass worked before and still does."""
    (tmp_path / "extensions.py").write_text("""
from sqlalchemy.orm import Mapped, mapped_column
from database import SessionLocal
from sql_alchemy import Base, Record

class Memo(Record):
    __tablename__ = "memo"
    id: Mapped[int] = mapped_column(primary_key=True)
    __mapper_args__ = {"polymorphic_identity": "memo", "concrete": True}

Base.metadata.create_all(SessionLocal.kw["bind"])
with SessionLocal() as session:
    session.add(Memo(note="milk", size=1, level="LOW"))
    session.commit()
""", encoding="utf-8")

    assert run_generated_backend(_no_subclass(), """
        print(json.dumps([record["note"] for record in client.get("/record/").json()]))
    """) == ["milk"]


def _mentoring(whole=None, more=(), subclass=False):
    person = Class("Person", attributes={Property("name", StringType)})
    other = Class("Employee", attributes={Property("job", StringType)}) if subclass else person
    associations = {BinaryAssociation("mentoring", {
        Property("mentor", person, multiplicity=OPTIONAL, is_composite=whole == "mentor"),
        Property("mentee", other, multiplicity=OPTIONAL, is_composite=whole == "mentee")})}
    if "staff" in more:
        associations.add(BinaryAssociation("staffing", {Property("boss", person, multiplicity=OPTIONAL),
                                                        Property("staff", person, multiplicity=MANY)}))
    if "friends" in more:
        associations.add(BinaryAssociation("friendship", {Property("friends", person, multiplicity=MANY),
                                                          Property("friend_of", person, multiplicity=MANY)}))
    return DomainModel("Office", types={person, other}, associations=associations,
                       generalizations={Generalization(person, other)} if subclass else set())


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("whole", [None, "mentor", "mentee"])
def test_a_record_that_points_at_itself_can_be_changed(run_generated_backend, whole, subclass):
    """When it is its own part, no order to save the two fits."""
    kind, job = ("employee", {"job": "clerk"}) if subclass else ("person", {})
    answers = run_generated_backend(_mentoring(whole, subclass=subclass), f"""
        path, job = "/{kind}/", {job}
        ids = [client.post(path, json={{"name": name, **job}}).json()["id"] for name in ("Ann", "Ben")]
        answers = []
        for mentor, name in ((ids[0], "Ann"), (ids[0], "Anna"), (ids[1], "Anne"), (None, "Ann")):
            answer = client.put(f"{{path}}{{ids[0]}}/", json={{"name": name, "mentor": mentor, **job}})
            detailed = [client.get(f"{{listed}}?detailed=true").status_code for listed in ("/person/", path)]
            answers.append([answer.status_code, *detailed, client.get(f"{{path}}{{ids[0]}}/").json()["{kind}"]["name"]])
        print(json.dumps(answers))
    """)

    assert answers == [[200, 200, 200, name] for name in ("Ann", "Anna", "Anne", "Ann")]


@pytest.mark.parametrize("end, back", [("staff", {"boss": 1}), ("friends", {})])
def test_a_list_with_records_that_lead_back_to_themselves(run_generated_backend, end, back):
    answers = run_generated_backend(_mentoring(more=(end,)), f"""
        for name in ("Ann", "Ben"):
            client.post("/person/", json={{"name": name}})
        client.put("/person/1/", json={{"name": "Ann", "mentor": 1, "{end}": [1, 2], **{back}}})
        itself = client.get("/person/?detailed=true")
        client.put("/person/1/", json={{"name": "Ann", "mentor": 2, "{end}": [1, 2], **{back}}})
        client.put("/person/2/", json={{"name": "Ben", "mentor": 1, **{back}}})
        circle = client.get("/person/?detailed=true")
        print(json.dumps([[answer.status_code, answer.json()[0]["mentor"]["id"],
                           [person["mentor_id"] for person in answer.json()[0]["{end}"]]]
                          for answer in (itself, circle)]))
    """)

    assert answers == [[200, 1, [1, None]], [200, 2, [2, 1]]]
