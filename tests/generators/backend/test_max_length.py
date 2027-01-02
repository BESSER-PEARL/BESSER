"""A str attribute with a max_length makes the generated API refuse a longer value."""
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, FloatType, IntegerType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator

SCRIPT = """
    with client:
        answers = {
            "inside": client.post("/person/", json={"name": "abcde", "note": "x" * 500}).status_code,
            "outside": client.post("/person/", json={"name": "abcdef", "note": "n"}).status_code,
            "update_outside": client.put("/person/1/", json={"name": "abcdefg", "note": "n"}).status_code,
        }
    print(json.dumps(answers))
"""


def test_a_value_longer_than_max_length_is_refused(run_generated_backend):
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=5),
        Property(name="note", type=StringType),
    })
    answers = run_generated_backend(DomainModel(name="People", types={person}), SCRIPT)
    assert answers == {"inside": 200, "outside": 422, "update_outside": 422}


LINKS = """
    def student(name, grade):
        return {"name": name, "courses": [{"target": 1, "grade": grade}]}

    with client:
        client.post("/course/", json={"title": "Logic"})
        print(json.dumps({
            "inside": client.post("/student/", json=student("ann", "A+")).status_code,
            "outside": client.post("/student/", json=student("bob", "TOOLONG")).status_code,
            "update_outside": client.put("/student/1/", json=student("ann", "TOOLONG")).status_code,
            "stored": [link["grade"] for link in client.get("/enrollment/").json()],
        }))
"""


def test_an_attribute_of_an_association_class_is_refused_in_a_link_too(run_generated_backend):
    """The link payload had the bare type: 'TOOLONG' was stored in a VARCHAR(2) through POST and PUT /student/."""
    student = Class(name="Student", attributes={Property(name="name", type=StringType)})
    course = Class(name="Course", attributes={Property(name="title", type=StringType)})
    enrolment = BinaryAssociation(name="enrolment", ends={
        Property(name="students", type=student, multiplicity=Multiplicity(0, "*")),
        Property(name="courses", type=course, multiplicity=Multiplicity(0, "*"))})
    link = AssociationClass(name="Enrollment", association=enrolment,
                            attributes={Property(name="grade", type=StringType, max_length=2)})
    model = DomainModel(name="School", types={student, course, link}, associations={enrolment})
    assert run_generated_backend(model, LINKS) == {
        "inside": 200, "outside": 422, "update_outside": 422, "stored": ["A+"]}


def test_the_app_starts_with_an_enumeration_named_like_the_pydantic_function(run_generated_backend):
    """The enumeration hid pydantic's Field, so importing the app raised TypeError."""
    study = Enumeration(name="Field", literals={EnumerationLiteral(name="LAW"), EnumerationLiteral(name="ART")})
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=5), Property(name="field", type=study)})
    answers = run_generated_backend(DomainModel(name="People", types={person, study}), """
    with client:
        print(json.dumps([client.post("/person/", json={"name": name, "field": "LAW"}).status_code
                          for name in ("abcde", "abcdef")]))
    """)
    assert answers == [200, 422]


@pytest.mark.parametrize("max_length", [1, 2, 10])
def test_the_generated_tests_and_samples_send_values_that_fit(max_length, tmp_path):
    """They sent 'Person name 1' whatever the length, so the generated tests failed with 422."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")

    def text(name, **options):
        return Property(name=name, type=StringType, max_length=max_length, **options)

    person = Class(name="Person", attributes={text("code", is_id=True), text("name"), text("nick", is_optional=True)})
    badge = Class(name="Badge", attributes={text("label"), Property(name="size", type=IntegerType)})
    owner = BinaryAssociation(name="owner", ends={
        Property(name="owner", type=person, multiplicity=Multiplicity(1, 1)),
        Property(name="badges", type=badge, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel(name="People", types={person, badge}, associations={owner})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    (tmp_path / "tests" / "test_samples.py").write_text(
        "import samples\n\n\ndef test_seed(client):\n    assert samples.seed(client)[1] == {}\n", encoding="utf-8")

    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr


DECIMAL_SCRIPT = """
    with client:
        answers = {
            "inside": client.post("/item/", json={"price": 999.99, "ratio": 1e30}).status_code,
            "outside": client.post("/item/", json={"price": 1000.0, "ratio": 1.0}).status_code,
            "update_outside": client.put("/item/1/", json={"price": -1000.5, "ratio": 1.0}).status_code,
            "stored": client.get("/item/1/").json()["item"]["price"],
            "bulk": client.post("/item/bulk/", json=[{"price": 19.999, "ratio": 1.0}]).status_code,
            "infinite": client.post("/item/", content='{"price": 1e999, "ratio": 1.0}').status_code,
            "problems": [problem["msg"] for problem in
                         client.post("/item/", json={"price": 19.999, "ratio": 1.0}).json()["detail"]],
        }
    print(json.dumps(answers))
"""


def test_a_float_that_does_not_fit_the_precision_is_refused(run_generated_backend):
    item = Class(name="Item", attributes={
        Property(name="price", type=FloatType, precision=5, scale=2),
        Property(name="ratio", type=FloatType),
    })
    answers = run_generated_backend(DomainModel(name="Shop", types={item}), DECIMAL_SCRIPT)
    assert answers == {
        "inside": 200, "outside": 422, "update_outside": 422, "stored": 999.99, "bulk": 422, "infinite": 422,
        "problems": ["Value error, must have at most 3 digits before the decimal point and 2 after it"]}


def test_the_generated_tests_and_samples_send_floats_that_fit_the_precision(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    item = Class(name="Item", attributes={
        Property(name="name", type=StringType),
        Property(name="price", type=FloatType, precision=3, scale=1),
        Property(name="count", type=FloatType, precision=2),
    })
    BackendGenerator(DomainModel(name="Shop", types={item}), output_dir=str(tmp_path), tests=True).generate()
    (tmp_path / "tests" / "test_samples.py").write_text(
        "import samples\n\n\ndef test_seed(client):\n    assert samples.seed(client)[1] == {}\n", encoding="utf-8")

    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
