"""A backend whose association class links a class to itself or to its parent, or has an abstract parent.

The generated app did not start serving for the first two (both ends wrote the same list of links), and the third had
no column for what the class inherits.
"""

import re
import runpy

import pytest
from sqlalchemy.orm import Session

from besser.BUML.metamodel.structural import (
    Association, AssociationClass, BinaryAssociation, Class, Constraint, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.json import JSONSchemaGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.python_names import UnusableModelError
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.spec_driven_agent.validation.model_conformance import model_drift
from tests.generators.backend.generated_app import booted, route_failures
from tests.generators.test_association_classes import (
    MANY, ONE, _linked, _model, _school, enrollment, link_of_a_link, related_ends, self_association,
)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

GENERATORS = [BackendGenerator, SQLAlchemyGenerator, SQLGenerator]


def abstract_parent(*attributes, own=()):
    """``Enrollment`` and ``Memo`` are records, and ``Record`` has no table."""
    student, course, link = _school(*own)
    record = Class("Record", set(attributes) or {Property("note", StringType, max_length=9)}, is_abstract=True)
    memo = Class("Memo", {Property("text", StringType)})
    return _model(student, course, link, record, memo,
                  generalizations=[Generalization(record, link), Generalization(record, memo)])


def concrete_parent():
    student, course, link = _school()
    record = Class("Record", {Property("note", StringType)})
    return _model(student, course, link, record, generalizations=[Generalization(record, link)])


def parent_with_an_association():
    student, course, link = _school()
    record, clerk = Class("Record", is_abstract=True), Class("Clerk", {Property("name", StringType)})
    signs = BinaryAssociation("Signs", {Property("records", record, multiplicity=MANY),
                                        Property("clerk", clerk, multiplicity=ONE)})
    return _model(student, course, link, record, clerk, associations=[signs],
                  generalizations=[Generalization(record, link)])


def three_ends(teacher="Teacher"):
    """An ``Attendance`` links a student, a course and a teacher, who can be a student too."""
    people = {name: Class(name, {Property("name", StringType)}) for name in ("Student", teacher)}
    course = Class("Course", {Property("title", StringType)})
    attends = Association("Attends", {Property("student", people["Student"], multiplicity=MANY),
                                      Property("teacher", people[teacher], multiplicity=MANY),
                                      Property("course", course, multiplicity=MANY)})
    return _model(*people.values(), course, AssociationClass("Attendance", {Property("hours", IntegerType)}, attends))


@pytest.fixture
def backend(tmp_path):
    def generate(model):
        BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
        return tmp_path
    return generate


@pytest.mark.parametrize("shape", [self_association, related_ends, abstract_parent], ids=lambda shape: shape.__name__)
def test_every_route_answers(backend, shape):
    folder = backend(shape())
    assert route_failures(folder) == []
    assert not any(model_drift(str(folder), shape()).values())


def test_a_link_of_a_class_to_itself(backend):
    with booted(backend(self_association())) as (client, _):
        def course(title, **links):
            answer = client.post("/course/", json={"title": title, **links})
            assert answer.status_code == 200, answer.text
            return answer.json()["course"]["id"]

        def links_of(key):
            record = client.get(f"/course/{key}/").json()
            return record["prerequisite_ids"], record["dependent_ids"]

        algebra = course("Algebra")
        calculus = course("Calculus", prerequisite=[{"target": algebra, "minimum": 5}])
        logic = course("Logic", dependent=[{"target": calculus, "minimum": 6}])
        assert [links_of(key) for key in (algebra, calculus, logic)] == [
            ([], [calculus]), ([algebra, logic], []), ([], [calculus])]

        # The link is read by the names of its two ends, and changed there.
        pair = f"/requirement/{calculus}/{algebra}/"
        assert client.get(pair).json() == {"dependent_id": calculus, "prerequisite_id": algebra, "minimum": 5}
        assert client.get(f"/requirement/{algebra}/{calculus}/").status_code == 404
        body = {"dependent": calculus, "prerequisite": algebra, "minimum": 7}
        assert client.put(pair, json=body).json()["minimum"] == 7

        # An update of one end leaves the links at the other one.
        answer = client.put(f"/course/{calculus}/", json={
            "title": "Calculus", "prerequisite": [{"target": logic, "minimum": 1}],
            "dependent": [{"target": algebra, "minimum": 2}]})
        assert (answer.json()["prerequisite_ids"], answer.json()["dependent_ids"]) == ([logic], [algebra])

        assert client.delete(f"/course/{calculus}/").status_code == 200
        assert client.get("/requirement/").json() == []
        assert client.get("/course/count/").json() == {"count": 2}


def test_a_minimum_is_kept_at_its_own_end(backend):
    """A ``Course`` needs one prerequisite: the list of the other end must not count for it. The first course is
    saved without, or there would be none to name; from then on it is not taken away again."""
    course = Class("Course", {Property("title", StringType)})
    model = _model(course, _linked(Property("prerequisite", course, multiplicity=Multiplicity(1, "*")),
                                   Property("dependent", course, multiplicity=MANY),
                                   "Requirement", Property("minimum", IntegerType)))
    with booted(backend(model)) as (client, _):
        assert client.post("/course/", json={"title": "Counting"}).status_code == 200
        link = [{"target": 1, "minimum": 1}]
        assert client.post("/course/", json={"title": "Algebra", "prerequisite": link}).status_code == 200
        assert client.post("/course/", json={
            "title": "Calculus", "prerequisite": [{"target": 2, "minimum": 1}]}).status_code == 200
        # Algebra has one prerequisite and one dependent: two links, of which one is the last of its kind.
        assert client.delete("/requirement/2/1/").status_code == 409
        assert client.delete("/course/2/prerequisite/1/").status_code == 409
        without = {"prerequisite": []}
        assert client.put("/course/2/", json={"title": "Algebra", **without}).status_code == 400
        assert client.put("/course/1/", json={"title": "Counting to ten", **without}).status_code == 200


def test_a_link_with_what_it_inherits(backend):
    with booted(backend(abstract_parent())) as (client, _):
        student = client.post("/student/", json={"name": "Ana"}).json()["student"]["id"]
        course = client.post("/course/", json={"title": "Algebra"}).json()["course"]["id"]
        body = {"student": student, "course": course, "grade": 5, "note": "first"}
        stored = {"student_id": student, "course_id": course, "grade": 5, "note": "first"}
        assert client.post("/enrollment/", json={**body, "note": "much too long"}).status_code == 422
        assert client.post("/enrollment/", json=body).json() == stored
        pair = f"/enrollment/{course}/{student}/"
        assert client.get(pair).json() == stored
        assert client.get("/enrollment/search/", params={"note": "first"}).json() == [stored]
        assert client.put(pair, json={**body, "note": "second"}).json()["note"] == "second"
        # Carried by a student as well, and no record of the abstract class.
        answer = client.put(f"/student/{student}/", json={
            "name": "Ana", "course": [{"target": course, "grade": 4, "note": "third"}]})
        assert answer.status_code == 200, answer.text
        assert client.get(pair).json()["note"] == "third"
        assert client.get("/record/").json() == []
        assert client.delete(pair).status_code == 200
        assert client.get(pair).status_code == 404


def test_a_link_as_the_only_subclass_of_two_abstract_classes(backend):
    student, course, link = _school()
    record, signed = (Class(name, {Property(attribute, StringType)}, is_abstract=True)
                      for name, attribute in (("Record", "note"), ("Signed", "by")))
    model = _model(student, course, link, record, signed,
                   generalizations=[Generalization(record, link), Generalization(signed, link)])
    with booted(backend(model)) as (client, _):
        client.post("/student/", json={"name": "Ana"})
        client.post("/course/", json={"title": "Algebra"})
        body = {"student": 1, "course": 1, "grade": 5, "note": "first", "by": "Ben"}
        assert client.post("/enrollment/", json=body).status_code == 200
        assert client.put("/enrollment/1/1/", json={**body, "by": "Cem"}).status_code == 200
        assert client.get("/enrollment/").json() == [
            {"student_id": 1, "course_id": 1, "grade": 5, "note": "first", "by": "Cem"}]
        assert client.delete("/enrollment/1/1/").status_code == 200


def test_the_schemas_without_a_backend_keep_the_hierarchy(tmp_path):
    PydanticGenerator(abstract_parent(), output_dir=str(tmp_path)).generate()
    assert "class Enrollment(Record):" in (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")


def test_the_invariants_a_link_inherits_are_checked(backend):
    model = abstract_parent()
    record = model.get_class_by_name("Record")
    model.constraints = {Constraint("short", record, "context Record inv short: self.note <> 'none'", "OCL")}
    with booted(backend(model)) as (client, _):
        client.post("/student/", json={"name": "Ana"})
        client.post("/course/", json={"title": "Algebra"})
        body = {"student": 1, "course": 1, "grade": 5, "note": "none"}
        assert client.post("/enrollment/", json=body).status_code == 422
        assert client.post("/memo/", json={"text": "a", "note": "none"}).status_code == 422
        assert client.post("/enrollment/", json={**body, "note": "some"}).status_code == 200


def test_the_identifier_a_link_inherits_is_its_key(tmp_path):
    model = abstract_parent(Property("code", StringType, is_id=True))
    SQLAlchemyGenerator(model, output_dir=str(tmp_path)).generate()
    link = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8").split("class Enrollment(")[1].split("\n\n#")[0]
    assert re.search(r"code: .*primary_key=True", link)
    assert '_UniqueConstraint("course_id", "student_id")' in link


def test_the_table_of_a_link_has_the_inherited_columns(tmp_path):
    SQLGenerator(abstract_parent(), output_dir=str(tmp_path)).generate()
    sql = next(tmp_path.glob("*.sql")).read_text(encoding="utf-8")
    assert "note VARCHAR(9) NOT NULL" in re.search(r"CREATE TABLE enrollment \((.*?)\n\)", sql, re.DOTALL)[1]


def test_the_model_is_not_changed(tmp_path):
    model = abstract_parent()
    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    link = model.get_class_by_name("Enrollment")
    assert {parent.name for parent in link.parents()} == {"Record"}
    assert {attribute.name for attribute in link.attributes} == {"grade"}


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("model, message", [
    (concrete_parent(), "Association class 'Enrollment' specializes 'Record', which has a table of its own"),
    (parent_with_an_association(), "Association class 'Enrollment' specializes 'Record', which has a table of its own"),
    (abstract_parent(Property("code", StringType, is_id=True), own=[Property("number", IntegerType, is_id=True)]),
     "Association class 'Enrollment' has more than one identifier with those of 'Record'"),
    (link_of_a_link(), "Class 'Audit' specializes the association class 'Enrollment'"),
], ids=["concrete parent", "parent with an association", "two identifiers", "association class as parent"])
def test_a_parent_the_table_of_a_link_cannot_extend_is_refused(tmp_path, generator, model, message):
    with pytest.raises(UnusableModelError, match=message) as error:
        generator(model, output_dir=str(tmp_path)).generate()
    assert str(error.value).count("\n") == 1  # one line per problem, under the title
    assert not list(tmp_path.iterdir())


def test_the_names_of_other_association_classes_stay(tmp_path):
    SQLAlchemyGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "Student.enrollments:" in code and "foreign_keys=[" not in code


@pytest.mark.parametrize("generator", [*GENERATORS, PydanticGenerator, JSONSchemaGenerator, RESTAPIGenerator])
@pytest.mark.parametrize("teacher", ["Teacher", "Student"])
def test_an_association_class_can_link_three_objects(tmp_path, generator, teacher):
    generator(three_ends(teacher), output_dir=str(tmp_path)).generate()


@pytest.mark.parametrize("teacher", ["Teacher", "Student"])
def test_a_link_of_three_objects_is_stored(tmp_path, monkeypatch, teacher):
    SQLAlchemyGenerator(three_ends(teacher), output_dir=str(tmp_path)).generate()
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    module = runpy.run_path(str(tmp_path / "sql_alchemy.py"))
    module["Base"].metadata.create_all(module["engine"])
    with Session(module["engine"]) as database:
        ana, ben, algebra = module["Student"](name="Ana"), module[teacher](name="Ben"), module["Course"](title="Algebra")
        database.add(module["Attendance"](hours=2, student=ana, teacher=ben, course=algebra))
        database.commit()
        as_student, as_teacher = (
            ("attendances_as_student", "attendances_as_teacher") if teacher == "Student" else ("attendances",) * 2)
        assert [link.hours for link in getattr(ana, as_student)] == [2]
        assert [link.student.name for link in getattr(ben, as_teacher)] == ["Ana"]
        if teacher == "Student":
            assert not ana.attendances_as_teacher and not ben.attendances_as_student
