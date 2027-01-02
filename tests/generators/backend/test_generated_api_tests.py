"""The backend's ``tests`` option: the API tests it writes pass on the API it writes.

Each model below is generated with ``tests=True`` and pytest runs the generated ``tests/`` folder in a
subprocess, as a user would. A generated test that fails on a valid model would cost a coding agent turns
instead of saving them, so every model shape the payload builder knows is here: inheritance, enumerations
with defaults, optional attributes, every date and time type, one-to-one, many-to-many, self associations,
composition, association classes, string primary keys, required ends with lower bounds, OCL constraints.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass,
    BinaryAssociation,
    BooleanType,
    Class,
    Constraint,
    DateTimeType,
    DateType,
    DomainModel,
    Enumeration,
    EnumerationLiteral,
    FloatType,
    Generalization,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
    TimeType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.generator_interface import InvalidIdentifierError

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx") is None,
    reason="running the generated API needs fastapi and httpx",
)

_SUMMARY = re.compile(r"(\d+) (passed|skipped|failed|error)")


def _many(minimum=0):
    return Multiplicity(minimum, "*")


def _one(minimum=1):
    return Multiplicity(minimum, 1)


def _assoc(name, *ends):
    return BinaryAssociation(name=name, ends=set(ends))


def _run_generated_tests(model: DomainModel, folder: Path, **options) -> tuple[dict[str, int], str]:
    """Generate the backend of ``model`` with its tests into ``folder`` and run them; the counts and output."""
    BackendGenerator(model, output_dir=str(folder), tests=True, **options).generate()
    process = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"],
        cwd=folder, capture_output=True, text=True, timeout=300, check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    output = process.stdout + process.stderr
    counts = {kind: int(number) for number, kind in _SUMMARY.findall(output.splitlines()[-1] if output else "")}
    assert process.returncode == 0, output
    return counts, output


# ── models ──────────────────────────────────────────────────────────────────


def _inheritance_model() -> DomainModel:
    """An abstract class required through an association; its subclasses stand for it."""
    animal = Class(name="Animal", is_abstract=True, attributes={Property(name="name", type=StringType)})
    dog = Class(name="Dog", attributes={Property(name="breed", type=StringType)})
    cat = Class(name="Cat", attributes={Property(name="indoor", type=BooleanType)})
    owner = Class(name="Owner", attributes={Property(name="name", type=StringType)})
    vet = Class(name="Vet", attributes={Property(name="clinic", type=StringType)})
    return DomainModel(
        name="Pets", types={animal, dog, cat, owner, vet},
        associations={
            _assoc("owner_pets", Property(name="owner", type=owner, multiplicity=_one()),
                   Property(name="pets", type=animal, multiplicity=_many())),
            _assoc("vet_patients", Property(name="vets", type=vet, multiplicity=_many()),
                   Property(name="patients", type=animal, multiplicity=_many(1))),
        },
        generalizations={Generalization(general=animal, specific=dog), Generalization(general=animal, specific=cat)},
    )


def _attribute_types_model() -> DomainModel:
    """Every attribute type, an enumeration with a default, optional attributes."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="TODO"), EnumerationLiteral(name="DONE")})
    task = Class(name="Task", attributes={
        Property(name="title", type=StringType),
        Property(name="status", type=status, default_value="TODO"),
        Property(name="priority", type=status, is_optional=True),
        Property(name="notes", type=StringType, is_optional=True),
        Property(name="due", type=DateType),
        Property(name="starts", type=DateTimeType),
        Property(name="reminder", type=TimeType),
        Property(name="budget", type=FloatType),
        Property(name="effort", type=IntegerType, is_optional=True),
        Property(name="done", type=BooleanType),
    })
    return DomainModel(name="Tasks", types={task, status})


def _one_to_one_model() -> DomainModel:
    """1:1 with both ends required, one optional end, and a required N:1."""
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    passport = Class(name="Passport", attributes={Property(name="number", type=StringType)})
    desk = Class(name="Desk", attributes={Property(name="floor", type=IntegerType)})
    return DomainModel(
        name="Identity", types={person, passport, desk},
        associations={
            _assoc("person_passport", Property(name="holder", type=person, multiplicity=_one()),
                   Property(name="passport", type=passport, multiplicity=_one())),
            _assoc("person_desk", Property(name="user", type=person, multiplicity=_one(0)),
                   Property(name="desk", type=desk, multiplicity=_one(0))),
        },
    )


def _many_to_many_model() -> DomainModel:
    """N:M with a lower bound on one side, and a required N:1 whose other end needs at least one."""
    student = Class(name="Student", attributes={Property(name="name", type=StringType)})
    course = Class(name="Course", attributes={Property(name="title", type=StringType)})
    school = Class(name="School", attributes={Property(name="name", type=StringType)})
    return DomainModel(
        name="Campus", types={student, course, school},
        associations={
            _assoc("enrolment", Property(name="students", type=student, multiplicity=_many()),
                   Property(name="courses", type=course, multiplicity=_many(2))),
            _assoc("school_courses", Property(name="school", type=school, multiplicity=_one()),
                   Property(name="offered", type=course, multiplicity=_many(1))),
        },
    )


def _self_association_model() -> DomainModel:
    """A required self association, which the first object is saved without, and an optional one."""
    node = Class(name="Node", attributes={Property(name="label", type=StringType)})
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    return DomainModel(
        name="Graph", types={node, person},
        associations={
            _assoc("node_parent", Property(name="parent", type=node, multiplicity=_one()),
                   Property(name="children", type=node, multiplicity=_many())),
            _assoc("mentoring", Property(name="mentor", type=person, multiplicity=_one(0)),
                   Property(name="mentees", type=person, multiplicity=_many())),
        },
    )


def _composite_model() -> DomainModel:
    order = Class(name="Order", attributes={Property(name="code", type=StringType)})
    line = Class(name="OrderLine", attributes={Property(name="quantity", type=IntegerType)})
    customer = Class(name="Customer", attributes={Property(name="name", type=StringType)})
    return DomainModel(
        name="Shop", types={order, line, customer},
        associations={
            _assoc("order_lines", Property(name="order", type=order, multiplicity=_one(), is_composite=True),
                   Property(name="lines", type=line, multiplicity=_many(1))),
            _assoc("customer_orders", Property(name="customer", type=customer, multiplicity=_one()),
                   Property(name="orders", type=order, multiplicity=_many())),
        },
    )


def _ocl_model() -> DomainModel:
    """Constraints on one attribute (comparison, regex) and over two attributes."""
    player = Class(name="Player", attributes={
        Property(name="name", type=StringType),
        Property(name="age", type=IntegerType),
        Property(name="minSalary", type=FloatType),
        Property(name="maxSalary", type=FloatType),
        Property(name="code", type=StringType),
    })
    team = Class(name="Team", attributes={Property(name="name", type=StringType)})
    return DomainModel(
        name="League", types={player, team},
        associations={_assoc("team_players", Property(name="team", type=team, multiplicity=_one()),
                             Property(name="players", type=player, multiplicity=_many()))},
        constraints={
            Constraint(name="adult", context=player, expression="context Player inv: self.age >= 18", language="OCL"),
            Constraint(name="code_format", context=player, language="OCL",
                       expression="context Player inv: self.code.matches('[A-Z]{3}-[0-9]{4}')"),
            Constraint(name="salary_range", context=player, language="OCL",
                       expression="context Player inv: self.minSalary < self.maxSalary"),
        },
    )


def _association_class_model() -> DomainModel:
    student = Class(name="Student", attributes={Property(name="name", type=StringType)})
    course = Class(name="Course", attributes={Property(name="title", type=StringType)})
    enrolment = _assoc("enrolment", Property(name="students", type=student, multiplicity=_many()),
                       Property(name="courses", type=course, multiplicity=_many(1)))
    grade = AssociationClass(name="Grade", attributes={Property(name="score", type=IntegerType)},
                             association=enrolment)
    return DomainModel(name="Grades", types={student, course, grade}, associations={enrolment})


def _string_key_model() -> DomainModel:
    """Client-supplied primary keys, a string one, referenced by another class."""
    room = Class(name="Room", attributes={Property(name="number", type=StringType, is_id=True),
                                          Property(name="beds", type=IntegerType)})
    guest = Class(name="Guest", attributes={Property(name="email", type=StringType, is_external_id=True),
                                            Property(name="name", type=StringType)})
    stay = Class(name="Stay", attributes={Property(name="nights", type=IntegerType)})
    return DomainModel(
        name="Hotel", types={room, guest, stay},
        associations={
            _assoc("stay_room", Property(name="room", type=room, multiplicity=_one()),
                   Property(name="stays", type=stay, multiplicity=_many())),
            _assoc("stay_guest", Property(name="guest", type=guest, multiplicity=_one()),
                   Property(name="stays", type=stay, multiplicity=_many())),
        },
    )


def _required_cycle_model() -> DomainModel:
    """Two classes that each require the other: one of the foreign keys is deferred."""
    booking = Class(name="Booking", attributes={Property(name="ref", type=StringType)})
    guest = Class(name="Guest", attributes={Property(name="name", type=StringType)})
    return DomainModel(
        name="Bookings", types={booking, guest},
        associations={
            _assoc("booking_contact", Property(name="contact", type=guest, multiplicity=_one()),
                   Property(name="contact_for", type=booking, multiplicity=_one(0))),
            _assoc("guest_booking", Property(name="booking", type=booking, multiplicity=_one()),
                   Property(name="guest_of", type=guest, multiplicity=_one(0))),
        },
    )


def _inherited_key_model() -> DomainModel:
    """A client-supplied key inherited from a parent: the subclass's row is addressed by it."""
    party = Class(name="Party", attributes={Property(name="code", type=StringType, is_id=True),
                                            Property(name="name", type=StringType)})
    customer = Class(name="Customer", attributes={Property(name="tier", type=IntegerType)})
    return DomainModel(name="Crm", types={party, customer},
                       generalizations={Generalization(general=party, specific=customer)})


MODELS = {
    # Before: the update step changed the inherited key (code sorts before name), and the PUT answered 409.
    "inherited_key": (_inherited_key_model, {"passed": 2}),
    "inheritance": (_inheritance_model, {"passed": 4, "skipped": 1}),
    "attribute_types": (_attribute_types_model, {"passed": 1}),
    "one_to_one": (_one_to_one_model, {"passed": 3}),
    "many_to_many": (_many_to_many_model, {"passed": 3}),
    "self_association": (_self_association_model, {"passed": 2}),
    "composite": (_composite_model, {"passed": 3}),
    "ocl": (_ocl_model, {"passed": 2}),
    "association_class": (_association_class_model, {"passed": 2, "skipped": 1}),
    "string_key": (_string_key_model, {"passed": 3}),
    "required_cycle": (_required_cycle_model, {"passed": 2}),
}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_generated_tests_pass(name, tmp_path):
    build, expected = MODELS[name]
    counts, output = _run_generated_tests(build(), tmp_path)
    assert counts == expected, output


@pytest.mark.parametrize("fixture", ["library_book_author_model", "employee_self_assoc_model",
                                     "simple_library_book_model", "player_team_domain_model"])
def test_generated_tests_pass_on_the_shared_fixtures(fixture, request, tmp_path):
    counts, output = _run_generated_tests(request.getfixturevalue(fixture), tmp_path)
    assert counts.get("passed", 0) >= 1 and "failed" not in counts, output


def _unsatisfiable_model() -> DomainModel:
    """A constraint no value satisfies, on a class another class requires."""
    gauge = Class(name="Gauge", attributes={Property(name="level", type=IntegerType)})
    reading = Class(name="Reading", attributes={Property(name="value", type=FloatType)})
    return DomainModel(
        name="Gauges", types={gauge, reading},
        associations={_assoc("gauge_readings", Property(name="gauge", type=gauge, multiplicity=_one()),
                             Property(name="readings", type=reading, multiplicity=_many()))},
        constraints={Constraint(name="impossible", context=gauge, language="OCL",
                                expression="context Gauge inv: self.level > 5 and self.level < 3")},
    )


def test_a_class_without_a_valid_payload_gets_a_skipped_test_that_says_why(tmp_path):
    counts, output = _run_generated_tests(_unsatisfiable_model(), tmp_path)

    assert counts == {"skipped": 2}, output
    assert "no valid Gauge payload: no value found that satisfies the OCL constraint 'impossible' of Gauge" in output
    assert "no valid Reading payload: no value found that satisfies the OCL constraint 'impossible'" in output


def test_the_tests_use_only_the_generated_http_methods(tmp_path, library_book_author_model):
    counts, output = _run_generated_tests(library_book_author_model, tmp_path, http_methods=["GET", "POST"])

    assert counts == {"passed": 4}, output  # one of them: the other methods answer 405
    text = (tmp_path / "tests" / "test_generated_api.py").read_text(encoding="utf-8")
    assert "client.put(" not in text and "client.delete(" not in text


def test_a_model_name_cannot_end_a_string_of_the_generated_code(tmp_path):
    """The model's name goes inside strings of the generated code. Before: an editor project titled
    Library\"\"\"<newline>code<newline>\"\"\" put that code at the top of tests/test_generated_api.py, and
    `besser apply` ran it with the tests."""
    model = _ocl_model()
    model.name = 'Library"""\n__import__("pathlib").Path("PWNED").touch()\n"""'

    with pytest.raises(InvalidIdentifierError, match="quote, a backslash or a line break"):
        BackendGenerator(model, output_dir=str(tmp_path / "out"), tests=True).generate()

    assert not list(tmp_path.rglob("test_generated_api.py"))


def test_the_tests_are_the_same_bytes_for_the_same_model(tmp_path):
    for folder in ("a", "b"):
        BackendGenerator(_ocl_model(), output_dir=str(tmp_path / folder), tests=True).generate()
        BackendGenerator(_inheritance_model(), output_dir=str(tmp_path / folder / "pets"), tests=True).generate()

    for name in ("tests/conftest.py", "tests/samples.py", "tests/test_generated_api.py",
                 "pets/tests/samples.py", "pets/tests/test_generated_api.py"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_without_the_option_nothing_changes(tmp_path, library_book_author_model):
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "plain")).generate()
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "tested"), tests=True).generate()

    plain = {p.relative_to(tmp_path / "plain") for p in (tmp_path / "plain").rglob("*") if p.is_file()}
    tested = {p.relative_to(tmp_path / "tested") for p in (tmp_path / "tested").rglob("*") if p.is_file()}
    assert not (tmp_path / "plain" / "tests").exists()
    assert tested - plain == {Path("tests/conftest.py"), Path("tests/samples.py"), Path("tests/test_generated_api.py")}
    for rel in plain - {Path("README.md")}:  # the README says how to run the tests that are there
        assert (tmp_path / "plain" / rel).read_bytes() == (tmp_path / "tested" / rel).read_bytes(), rel


def _people_model(ends, subclass: bool) -> DomainModel:
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    student = Class(name="Student", attributes={Property(name="school", type=StringType)})
    classes = {"Person": person, "Student": student}
    association = _assoc("link", *(Property(name=role, type=classes[cls], multiplicity=multiplicity)
                                   for role, cls, multiplicity in ends))
    return DomainModel(name="People", types={person, student} if subclass else {person},
                       associations={association},
                       generalizations={Generalization(general=person, specific=student)} if subclass else set())


# The two foreign keys between the tables of a class and its parent, and both ends of a self-association,
# must be told apart for the generated app to run.
@pytest.mark.parametrize("ends, subclass, passed", [
    ([("friends", "Person", _many()), ("friend_of", "Person", _many())], False, 1),
    ([("mentor", "Person", _one(0)), ("mentee", "Person", _one(0))], True, 2),
    ([("tutor", "Person", _one(0)), ("pupils", "Student", _many())], True, 2),
    ([("head", "Student", _one(0)), ("members", "Person", _many())], True, 2),
], ids=["many_to_many_self", "one_to_one_self", "subclass_to_parent", "parent_to_subclass"])
def test_a_class_linked_to_itself_or_to_its_parent_is_tested(ends, subclass, passed, tmp_path):
    counts, output = _run_generated_tests(_people_model(ends, subclass), tmp_path)

    assert counts == {"passed": passed}, output


def test_deleting_an_object_linked_to_its_own_parent_class_expects_what_the_api_answers(tmp_path):
    """A many-to-many between a class and its parent: the subclass object is created with the parent end
    it requires, and no linked object needs it, so its delete succeeds (it was expected to be refused)."""
    ends = [("members", "Student", _many()), ("mentors", "Person", _many(1))]
    counts, output = _run_generated_tests(_people_model(ends, subclass=True), tmp_path)

    assert counts == {"passed": 2}, output


def _two_parents_model(first_abstract: bool, second_abstract: bool) -> DomainModel:
    first = Class(name="Person", is_abstract=first_abstract, attributes={Property(name="name", type=StringType)})
    second = Class(name="Worker", is_abstract=second_abstract, attributes={Property(name="wage", type=FloatType)})
    student = Class(name="Student", attributes={Property(name="school", type=StringType)})
    return DomainModel(name="People", types={first, second, student}, generalizations={
        Generalization(general=first, specific=student), Generalization(general=second, specific=student)})


@pytest.mark.parametrize("abstract", [False, True], ids=["two_tables", "two_abstract_bases"])
def test_a_class_with_two_parents_of_one_kind_is_refused(abstract, tmp_path):
    with pytest.raises(ValueError, match="Class 'Student' specializes 'Person' and 'Worker'.*Keep one"):
        BackendGenerator(_two_parents_model(abstract, abstract), output_dir=str(tmp_path / "out")).generate()

    assert not (tmp_path / "out").exists()


def test_a_class_below_a_table_and_an_abstract_base_is_tested(tmp_path):
    counts, output = _run_generated_tests(_two_parents_model(True, False), tmp_path)

    assert counts == {"passed": 2, "skipped": 1}, output


# ── read-only attributes ────────────────────────────────────────────────────


def test_a_password_is_posted_and_not_expected_back(tmp_path):
    # No answer carries a password and PUT ignores it. In Vault it is the only attribute, in Account the
    # first text one: the test would pick either as the value to update.
    account = Class(name="Account", attributes={Property(name="adminPassword", type=StringType),
                                                Property(name="login", type=StringType)})
    vault = Class(name="Vault", attributes={Property(name="password", type=StringType)})
    member = Class(name="Member", attributes={Property(name="nick", type=StringType)})
    model = DomainModel(name="Accounts", types={account, vault, member},
                        generalizations={Generalization(general=account, specific=member)})

    counts, output = _run_generated_tests(model, tmp_path)

    assert counts == {"passed": 3}, output
    test = (tmp_path / "tests" / "test_generated_api.py").read_text(encoding="utf-8")
    assert "payload = {'password': 'Vault password 1'}" in test
    assert "payload['login'] = 'Account login 1 updated'" in test


def _booking_model(read_only: bool) -> DomainModel:
    """A booking whose status, total, code and paid flag are the server's to set (``read_only``), or are
    plain attributes with the same defaults, which the API stores as sent."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="PENDING"),
                                                 EnumerationLiteral(name="CONFIRMED")})
    booking = Class(name="Booking", attributes={
        Property(name="guest", type=StringType),
        Property(name="nights", type=IntegerType),
        Property(name="status", type=status, default_value="PENDING", is_read_only=read_only),
        Property(name="total", type=IntegerType, default_value=0, is_read_only=read_only),
        Property(name="code", type=StringType, default_value="none", is_read_only=read_only),
        Property(name="paid", type=BooleanType, default_value=False, is_read_only=read_only),
    })
    return DomainModel(name="Hotel", types={booking, status})


# Server code that sets the read-only attributes: a total computed from another attribute, on create and on
# update, so it is never the model's default.
_COMPUTED_TOTAL = '''
from sqlalchemy import event

from sql_alchemy import Booking


@event.listens_for(Booking, "before_insert")
@event.listens_for(Booking, "before_update")
def compute(mapper, connection, booking):
    booking.total = booking.nights * 100 + 7
    booking.code = f"B-{booking.nights}"
'''


def _pytest_generated(folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"],
        cwd=folder, capture_output=True, text=True, timeout=300, check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_a_value_sent_for_a_read_only_attribute_is_checked_to_be_ignored(tmp_path):
    (tmp_path / "extensions.py").write_text(_COMPUTED_TOTAL, encoding="utf-8")

    counts, output = _run_generated_tests(_booking_model(read_only=True), tmp_path)

    # The check passes on a server that computes the attributes itself: it says nothing about their value.
    assert counts == {"passed": 1}, output
    test = (tmp_path / "tests" / "test_generated_api.py").read_text(encoding="utf-8")
    assert "read_only = {'code': [" in test and "'paid': [True, False]" in test and "'status': [" in test
    # Once on an update and once on a create.
    assert test.count("_assert_ignored(") == 3  # the helper and its two calls


@pytest.mark.parametrize("http_methods, probe", [
    (None, "update"),
    (["GET", "POST", "DELETE"], "create"),
])
def test_the_read_only_check_fails_on_an_api_that_stores_the_sent_value(http_methods, probe, tmp_path):
    from besser.generators.backend.api_tests import generate_api_tests

    # The API of the model without the flag stores what is sent; its tests are those of the model with it.
    BackendGenerator(_booking_model(read_only=False), output_dir=str(tmp_path), http_methods=http_methods).generate()
    generate_api_tests(_booking_model(read_only=True), http_methods or ["GET", "POST", "PUT", "DELETE"], str(tmp_path))

    process = _pytest_generated(tmp_path)

    assert process.returncode == 1, process.stdout + process.stderr
    assert "is read-only, but the value sent for it was stored" in process.stdout
    assert ("client.put(" in (tmp_path / "tests" / "test_generated_api.py").read_text()) == (probe == "update")


# ── sample objects for hand-written tests (tests/samples.py) ────────────────

# A hand-written test of every model: two objects of each class samples.py can make, then seed().
_EVERY_SAMPLE_TEST = '''
import samples


def test_every_class_twice(client, make):
    assert samples.ORDER, "no class can be made"
    for name in samples.ORDER:
        first, second = make(name), make(name)
        key = samples.SAMPLES[name]["id"]
        assert first[key] != second[key]


def test_seed(client):
    made, refused = samples.seed(client, per_class=2)
    assert refused == {}
    assert sorted(made) == sorted(samples.ORDER) and all(len(objects) == 2 for objects in made.values())
'''

_STAY_TEST = '''
import pytest

from samples import make as make_on


def test_make(client, make):
    first, second = make("Stay"), make("stay")
    # Each came with a Room and a Guest of its own, with fresh keys.
    assert first["room_id"] != second["room_id"] and first["guest_id"] != second["guest_id"]
    assert len(client.get("/room/").json()) == 2

    room = make("Room", beds=4)
    assert room["beds"] == 4
    # Your values win, and a required end you give is not created again.
    stay = make_on(client, "Stay", room=room["number"], nights=9)
    assert (stay["room_id"], stay["nights"]) == (room["number"], 9)
    assert len(client.get("/room/").json()) == 3

    with pytest.raises(AssertionError, match=r"POST /stay/ answered 404.*Room not found"):
        make("Stay", room="no such room")
    with pytest.raises(LookupError, match="Cabin is not a class of this API.*guest, room, stay"):
        make("Cabin")
'''


def _write_and_run(folder: Path, test: str, run_from: Path | None = None) -> str:
    (folder / "tests" / "test_handwritten.py").write_text(test, encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(folder / "tests" / "test_handwritten.py")],
        cwd=run_from or folder, capture_output=True, text=True, timeout=300, check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return process.stdout


@pytest.mark.parametrize("name", sorted(MODELS))
def test_samples_make_two_valid_objects_of_every_class(name, tmp_path):
    BackendGenerator(MODELS[name][0](), output_dir=str(tmp_path), tests=True).generate()

    assert "2 passed" in _write_and_run(tmp_path, _EVERY_SAMPLE_TEST)


def test_seed_stays_below_the_limit_of_links_of_a_parent(tmp_path):
    """More samples than a parent may have: each gets a parent of its own, and none is refused."""
    tandem = Class("Tandem", {Property("name", StringType)})
    rider = Class("Rider", {Property("name", StringType)})
    rides = _assoc("rides", Property("tandem", tandem, multiplicity=_one()),
                   Property("riders", rider, multiplicity=Multiplicity(0, 2)))
    model = DomainModel("Tandems", types={tandem, rider}, associations={rides})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()

    assert "1 passed" in _write_and_run(tmp_path, '''
import samples


def test_seed(client):
    made, refused = samples.seed(client, per_class=3)
    assert refused == {} and len(made["rider"]) == 3
''')


def test_make_creates_the_required_objects_and_takes_your_values(tmp_path):
    backend = tmp_path / "app" / "backend"
    BackendGenerator(_string_key_model(), output_dir=str(backend), tests=True).generate()

    # From the backend folder and from a folder above it.
    assert "1 passed" in _write_and_run(backend, _STAY_TEST)
    assert "1 passed" in _write_and_run(backend, _STAY_TEST, run_from=tmp_path)


def test_a_class_samples_cannot_make_says_why(tmp_path):
    BackendGenerator(_inheritance_model(), output_dir=str(tmp_path / "pets"), tests=True).generate()
    BackendGenerator(_association_class_model(), output_dir=str(tmp_path / "grades"), tests=True).generate()

    pets = (tmp_path / "pets" / "tests" / "samples.py").read_text(encoding="utf-8")
    assert "'animal': 'Animal is abstract: make one of its subclasses (Cat, Dog)'" in pets
    grades = (tmp_path / "grades" / "tests" / "samples.py").read_text(encoding="utf-8")
    assert "'grade': 'Grade is an association class:" in grades


def test_samples_keep_the_values_a_constraint_needs(tmp_path):
    BackendGenerator(_ocl_model(), output_dir=str(tmp_path), tests=True).generate()

    samples = (tmp_path / "tests" / "samples.py").read_text(encoding="utf-8")
    # An attribute no constraint reads is numbered; one a constraint reads keeps the value that satisfies it.
    assert "'name': 'Player name ' + str(n)" in samples
    values = re.search(r"'values': lambda n: (\{.*'age'.*\}),", samples).group(1)
    assert int(re.search(r"'age': (\d+),", values).group(1)) >= 18
    assert re.search(r"'code': '[A-Z]{3}-[0-9]{4}',", values)


def test_the_samples_script_fills_a_running_backend(tmp_path):
    """``python tests/samples.py <url>`` on a started backend, twice: the second run adds to the first."""
    import socket
    import time
    import urllib.request

    pytest.importorskip("uvicorn")  # main_api.py serves itself with it
    BackendGenerator(_string_key_model(), output_dir=str(tmp_path), tests=True).generate()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = (tmp_path / "server.log").open("w", encoding="utf-8")
    server = subprocess.Popen([sys.executable, "main_api.py"], cwd=tmp_path, env={**os.environ, "PORT": str(port)},
                              stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("the generated backend did not start: " + (tmp_path / "server.log").read_text())
        for expected in (3, 6):
            run = subprocess.run([sys.executable, str(tmp_path / "tests" / "samples.py"), url],
                                 capture_output=True, text=True, timeout=120, check=False)
            assert run.returncode == 0, run.stdout + run.stderr
            assert "stay: 3 created" in run.stdout
            with urllib.request.urlopen(f"{url}/stay/count/", timeout=5) as answer:
                assert f'"count":{expected}' in answer.read().decode().replace(" ", "")
    finally:
        server.terminate()
        server.wait(timeout=10)
        log.close()
