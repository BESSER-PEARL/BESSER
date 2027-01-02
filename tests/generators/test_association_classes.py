"""An association class carries the attributes of a link (the grade of an enrollment). Every generator below wrote it
without the two objects it links, so an ``Enrollment`` was a grade of nobody in no course.

The names, the required ends and the uniqueness of the pair are those of ``sql_alchemy.py``. The generated code is run.
"""

import importlib.util
import json
import re
import shutil
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.django import DjangoGenerator
from besser.generators.java_classes import JavaGenerator
from besser.generators.json import JSONSchemaGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.python_classes import PythonGenerator
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.spring import SpringBackendGenerator
from besser.generators.testgen import TestCaseGenerator
from tests.generators.regenerable_builders import library_gui

MANY, ONE, OPTIONAL = Multiplicity(0, "*"), Multiplicity(1, 1), Multiplicity(0, 1)


def _linked(first: Property, second: Property, name: str, *attributes) -> AssociationClass:
    return AssociationClass(name, set(attributes), BinaryAssociation(f"{name}_links", {first, second}))


def _model(*types, associations=(), generalizations=()) -> DomainModel:
    links = {cls.association for cls in types if isinstance(cls, AssociationClass)}
    return DomainModel("M", types=set(types), associations=links | set(associations),
                       generalizations=set(generalizations))


def _school(*attributes) -> tuple[Class, Class, AssociationClass]:
    student, course = Class("Student", {Property("name", StringType)}), Class("Course", {Property("title", StringType)})
    return student, course, _linked(Property("student", student, multiplicity=MANY),
                                    Property("course", course, multiplicity=MANY), "Enrollment",
                                    *(attributes or [Property("grade", IntegerType)]))


def enrollment() -> DomainModel:
    return _model(*_school())


def self_association() -> DomainModel:
    course = Class("Course", {Property("title", StringType)})
    return _model(course, _linked(Property("prerequisite", course, multiplicity=MANY),
                                  Property("dependent", course, multiplicity=MANY),
                                  "Requirement", Property("minimum", IntegerType)))


def in_a_hierarchy() -> DomainModel:
    student, course, link = _school()
    record, audited = Class("Record", {Property("note", StringType)}), Class("Audited", {Property("by", StringType)})
    return _model(student, course, link, record, audited,
                  generalizations=[Generalization(record, link), Generalization(link, audited)])


def related_ends() -> DomainModel:
    person, mentor = Class("Person", {Property("name", StringType)}), Class("Mentor", {Property("title", StringType)})
    link = _linked(Property("mentees", person, multiplicity=MANY), Property("mentors", mentor, multiplicity=MANY),
                   "Mentoring", Property("since", IntegerType))
    return _model(person, mentor, link, generalizations=[Generalization(person, mentor)])


def own_identifier() -> DomainModel:
    return _model(*_school(Property("code", StringType, is_id=True), Property("grade", IntegerType)))


def used_by_a_third_class() -> DomainModel:
    student, course, link = _school()
    payment = Class("Payment", {Property("amount", IntegerType)})
    pays = BinaryAssociation("Pays", {Property("payments", payment, multiplicity=MANY),
                                      Property("enrollment", link, multiplicity=ONE)})
    return _model(student, course, link, payment, associations=[pays])


def defaults_and_enumerations() -> DomainModel:
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    return _model(*_school(Property("grade", IntegerType, default_value=1),
                           Property("status", status, default_value="OPEN"),
                           Property("remark", StringType, is_optional=True)), status)


def to_one() -> DomainModel:
    person, company = Class("Person", {Property("name", StringType)}), Class("Company", {Property("title", StringType)})
    return _model(person, company, _linked(Property("employees", person, multiplicity=MANY),
                                           Property("employer", company, multiplicity=OPTIONAL),
                                           "Job", Property("salary", IntegerType)))


def attribute_named_like_an_end() -> DomainModel:
    return _model(*_school(Property("student", StringType), Property("grade", IntegerType)))


def end_named_like_the_list_of_links() -> DomainModel:
    member, book = Class("Member", {Property("name", StringType)}), Class("Book", {Property("title", StringType)})
    return _model(member, book, _linked(Property("borrowers", member, multiplicity=MANY),
                                        Property("loans", book, multiplicity=MANY), "Loan", Property("fee", IntegerType)))


def names_the_generated_code_uses() -> DomainModel:
    """Members and an end named like the methods and variables of the generated link."""
    student = Class("Student", {Property("name", StringType)})
    page = Class("Page", {Property("title", StringType)})
    return _model(student, page, _linked(
        Property("author", student, multiplicity=MANY), Property("link", page, multiplicity=MANY), "Citation",
        *(Property(name, IntegerType) for name in ("check_link", "refused", "unlink"))))


def attribute_named_link() -> DomainModel:
    return _model(*_school(Property("link", StringType), Property("grade", IntegerType)))


def attribute_named_like_a_key() -> DomainModel:
    """The attribute has the column that Django and SQLAlchemy give the foreign key ``student``."""
    return _model(*_school(Property("student_id", IntegerType), Property("grade", IntegerType)))


def list_named_like_a_keyword() -> DomainModel:
    """``Throw`` and ``Extend`` give ``throws`` and ``extends`` in Java, ``Object`` the manager ``objects`` in Django."""
    player, dice = Class("Player", {Property("name", StringType)}), Class("Dice", {Property("sides", IntegerType)})
    return _model(player, dice, *(
        _linked(Property(f"{name.lower()}_by", player, multiplicity=MANY),
                Property(f"{name.lower()}_on", dice, multiplicity=MANY), name, Property("score", IntegerType))
        for name in ("Throw", "Extend", "Object")))


def link_of_a_link() -> DomainModel:
    """``Audit`` inherits from an association class and is one: it holds four objects."""
    student, course, link = _school()
    room, teacher = Class("Room", {Property("number", IntegerType)}), Class("Teacher", {Property("name", StringType)})
    audit = _linked(Property("room", room, multiplicity=MANY), Property("teacher", teacher, multiplicity=MANY),
                    "Audit", Property("score", IntegerType))
    return _model(student, course, link, room, teacher, audit, generalizations=[Generalization(link, audit)])


def links_of_links_between_persons() -> DomainModel:
    """Loan <- Checked <- Final <- Archived: all but Final are association classes, and nothing but the name tells
    their ends and attributes apart."""
    person = Class("Person", {Property("name", StringType)})

    def level(name, ends, attribute):
        return _linked(*(Property(end, person, multiplicity=MANY) for end in ends), name, Property(attribute, IntegerType))

    loan = level("Loan", ("borrower", "lender"), "score")
    checked = level("Checked", ("reviewer", "witness"), "amount")
    final = Class("Final", {Property("year", IntegerType)})
    archived = level("Archived", ("clerk", "owner"), "box")
    return _model(person, loan, checked, final, archived, generalizations=[
        Generalization(loan, checked), Generalization(checked, final), Generalization(final, archived)])


def end_named_objects(owners: str = "owners") -> DomainModel:
    owner, thing = Class("Owner", {Property("name", StringType)}), Class("Thing", {Property("title", StringType)})
    return _model(owner, thing, _linked(Property(owners, owner, multiplicity=MANY),
                                        Property("objects", thing, multiplicity=MANY), "Holding",
                                        Property("share", IntegerType)))


SHAPES = [enrollment, self_association, in_a_hierarchy, related_ends, own_identifier, used_by_a_third_class,
          defaults_and_enumerations, to_one, attribute_named_like_an_end,
          end_named_like_the_list_of_links, names_the_generated_code_uses, attribute_named_link,
          attribute_named_like_a_key, list_named_like_a_keyword, link_of_a_link,
          links_of_links_between_persons, end_named_objects]
every_shape = pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: shape.__name__)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _link_class(model: DomainModel) -> AssociationClass:
    return min((cls for cls in model.get_classes() if isinstance(cls, AssociationClass)),
               key=lambda cls: (len(cls.all_parents()), cls.name))


# ---------------------------------------------------------------- Python

@pytest.fixture
def python(tmp_path):
    def generate(model):
        PythonGenerator(model, output_dir=str(tmp_path)).generate()
        return _load(tmp_path / "classes.py", "generated_association_classes")
    return generate


def test_python_link_holds_both_objects_and_they_list_it(python):
    code = python(enrollment())
    ana, ben, maths = code.Student("Ana"), code.Student("Ben"), code.Course("Maths")
    link = code.Enrollment(grade=5, student=ana, course=maths)
    assert (link.student, link.course, link.grade) == (ana, maths, 5)
    assert ana.enrollments == maths.enrollments == {link}
    assert (ana.course, maths.student) == ({maths}, {ana})

    link.student = ben
    assert (ana.enrollments, ana.course, ben.course, maths.student) == (set(), set(), {maths}, {ben})
    link.unlink()
    assert ben.enrollments == maths.enrollments == set()


def test_python_link_needs_both_objects_and_is_the_only_one(python):
    code = python(enrollment())
    ana, ben, maths = code.Student("Ana"), code.Student("Ben"), code.Course("Maths")
    code.Enrollment(grade=5, student=ana, course=maths)
    other = code.Enrollment(grade=4, student=ben, course=maths)
    with pytest.raises(TypeError):
        code.Enrollment(grade=5)
    with pytest.raises(ValueError, match="needs course and student"):
        code.Enrollment(grade=5, student=None, course=maths)
    with pytest.raises(ValueError, match="already linked"):
        code.Enrollment(grade=1, student=ana, course=maths)
    with pytest.raises(ValueError, match="already linked"):
        other.student = ana
    assert (other.student, len(maths.enrollments)) == (ben, 2)  # a refused change leaves the link as it was


def test_python_self_association_keeps_its_two_ends_apart(python):
    code = python(self_association())
    algebra, analysis = code.Course("Algebra"), code.Course("Analysis")
    link = code.Requirement(minimum=10, prerequisite=algebra, dependent=analysis)
    assert (algebra.requirements_as_prerequisite, analysis.requirements_as_dependent) == ({link}, {link})
    assert (algebra.requirements_as_dependent, analysis.requirements_as_prerequisite) == (set(), set())
    assert (analysis.prerequisite, algebra.dependent) == ({algebra}, {analysis})
    itself = code.Requirement(minimum=1, prerequisite=algebra, dependent=algebra)
    itself.unlink()
    assert algebra.requirements_as_prerequisite == {link}


def test_python_subclass_of_an_association_class_is_linked(python):
    code = python(in_a_hierarchy())
    ana, maths = code.Student("Ana"), code.Course("Maths")
    link = code.Audited(note="n", grade=5, by="Eve", student=ana, course=maths)
    assert (ana.enrollments, link.note, link.by) == ({link}, "n", "Eve")


def test_python_to_one_end_allows_one_link(python):
    code = python(to_one())
    ana, first, second = code.Person("Ana"), code.Company("A"), code.Company("B")
    job = code.Job(salary=1, employees=ana, employer=first)
    with pytest.raises(ValueError, match="already has another Job"):
        code.Job(salary=2, employees=ana, employer=second)
    assert (ana.employer, first.employees) == (first, {ana})
    job.employer = second
    assert (ana.employer, first.employees) == (second, set())


@every_shape
def test_python_class_of_every_shape_needs_both_objects(python, shape):
    model = shape()
    link_class = getattr(python(model), _link_class(model).name)
    with pytest.raises(TypeError, match="missing"):
        link_class(**{attribute.name: None for attribute in _link_class(model).all_attributes()})


def test_python_attribute_named_link_can_be_set(python):
    """The method that links the objects was stored under the name of the attribute: ``'str' object is not callable``."""
    code = python(attribute_named_link())
    ana, maths = code.Student("Ana"), code.Course("Maths")
    link = code.Enrollment(grade=1, link="http://x", student=ana, course=maths)
    link.course = physics = code.Course("Physics")
    assert (link.link, ana.course, maths.enrollments) == ("http://x", {physics}, set())


def test_python_end_named_like_a_variable_allows_one_link(python):
    code = python(names_the_generated_code_uses())
    values = {"check_link": 1, "refused": 2, "unlink": 3, "author": code.Student("Ana"), "link": code.Page("p")}
    first = code.Citation(**values)
    with pytest.raises(ValueError, match="already linked"):
        code.Citation(**values)
    assert (first.check_link, first.refused, first.unlink) == (1, 2, 3)
    first.linked_unlink()
    assert values["author"].citations == set()


@pytest.mark.parametrize("refused", ["own objects", "inherited objects"])
def test_python_refused_link_of_a_link_leaves_nothing_behind(python, refused):
    code = python(link_of_a_link())
    ana, ben, maths, physics = code.Student("Ana"), code.Student("Ben"), code.Course("Maths"), code.Course("Physics")
    room, lab, teacher = code.Room(1), code.Room(2), code.Teacher("T")
    code.Audit(score=1, grade=1, student=ana, course=maths, room=room, teacher=teacher)
    objects = ({"student": ben, "course": physics, "room": room} if refused == "own objects" else
               {"student": ana, "course": maths, "room": lab})
    with pytest.raises(ValueError, match="already linked by another"):
        code.Audit(score=1, grade=1, teacher=teacher, **objects)
    assert [len(links) for links in (ana.enrollments, ben.enrollments, physics.enrollments, lab.audits,
                                     teacher.audits)] == [1, 0, 0, 0, 1]


def test_python_class_with_two_association_class_parents(python):
    """Its constructor calls one parent after the other, and it can only be taken off all of its objects."""
    student, course, link = _school()
    room = Class("Room", {Property("number", IntegerType)})
    booking = _linked(Property("room", room, multiplicity=MANY), Property("booked_by", student, multiplicity=MANY),
                      "Booking", Property("hour", IntegerType))
    exam = Class("Exam", {Property("title", StringType)})
    code = python(_model(student, course, link, room, booking, exam,
                         generalizations=[Generalization(link, exam), Generalization(booking, exam)]))
    ana, maths, hall = code.Student("Ana"), code.Course("Maths"), code.Room(1)
    code.Enrollment(grade=1, student=ana, course=maths)
    with pytest.raises(ValueError, match="already linked by another Enrollment"):
        code.Exam(title="t", grade=1, hour=2, student=ana, course=maths, room=hall, booked_by=ana)
    assert hall.bookings == ana.bookings == set()
    physics = code.Course("Physics")
    exam = code.Exam(title="t", grade=1, hour=2, student=ana, course=physics, room=hall, booked_by=ana)
    exam.unlink()
    assert (len(ana.enrollments), physics.enrollments, hall.bookings, ana.bookings) == (1, set(), set(), set())


def test_generated_tests_accept_what_the_linked_classes_return(python, tmp_path):
    """``Student.course`` is read-only, so a ``frozenset``: the generated test asked for a ``set``."""
    code = python(enrollment())
    TestCaseGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    tests = (tmp_path / "test_hypothesis.py").read_text(encoding="utf-8")
    [check] = re.findall(r"def test_student_course_multiplicity.*?\n    assert (.*?)\n", tests, re.DOTALL)
    assert eval(check, {"value": code.Student("Ana").course})
    assert eval(check, {"value": set()})


@pytest.mark.parametrize("name", ["Checked", "Final", "Archived"])
def test_python_constructor_passes_each_value_to_its_own_member(python, name):
    code = python(links_of_links_between_persons())
    ends = {end for members in (_MEMBERS["Checked"][:4], ("clerk", "owner")) for end in members}
    values = {member: code.Person(member) if member in ends else number for number, member in enumerate(_MEMBERS[name])}
    made = getattr(code, name)(**values)
    assert {member: getattr(made, member) for member in values} == values


# ---------------------------------------------------------------- Pydantic and the standalone REST API

@pytest.mark.parametrize("nested", [False, True])
@every_shape
def test_pydantic_link_of_every_shape_needs_both_objects(tmp_path, shape, nested):
    model = shape()
    PydanticGenerator(model, output_dir=str(tmp_path), nested_creations=nested).generate()
    code = _load(tmp_path / "pydantic_classes.py", f"generated_pydantic_{shape.__name__}")
    link_class = _link_class(model)
    taken = {"objects", *(attribute.name for attribute in link_class.all_attributes())}
    ends = [f"linked_{end.name}" if end.name in taken else end.name for end in link_class.association.ends]
    fields = getattr(code, link_class.name).model_fields
    assert [fields[end].is_required() for end in ends] == [True, True]


def test_pydantic_link_is_validated(tmp_path):
    from pydantic import ValidationError
    PydanticGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    code = _load(tmp_path / "pydantic_classes.py", "generated_pydantic")
    link = code.Enrollment.model_validate(
        {"id": 1, "grade": 5, "student": {"id": 1, "name": "Ana"}, "course": {"id": 1, "title": "Maths"}})
    assert (link.student.name, link.course.title) == ("Ana", "Maths")
    with pytest.raises(ValidationError) as refused:
        code.Enrollment.model_validate({"id": 1, "grade": 5})
    assert {error["loc"][0] for error in refused.value.errors()} == {"student", "course"}


def test_standalone_rest_api_refuses_a_link_to_an_unknown_object(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    RESTAPIGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "pydantic_classes", _load(tmp_path / "pydantic_classes.py", "pydantic_classes"))
    client = TestClient(_load(tmp_path / "rest_api.py", "generated_rest_api").app)
    student, course = {"id": 1, "name": "Ana"}, {"id": 1, "title": "Maths"}
    link = {"id": 1, "grade": 5, "student": student, "course": course}
    assert client.post("/student/", json=student).status_code == 200
    assert client.post("/enrollment/", json=link).status_code == 404
    assert client.post("/course/", json=course).status_code == 200
    assert client.post("/enrollment/", json=link).json()["student"]["name"] == "Ana"


# ---------------------------------------------------------------- JSON Schema

def test_json_schema_link_needs_both_objects(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    JSONSchemaGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    schema = json.loads((tmp_path / "json_schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.validators.validator_for(schema)(
        {"$ref": "#/definitions/Enrollment", "definitions": schema["definitions"]})
    link = {"grade": 5, "student": {"name": "Ana"}, "course": {"title": "Maths"}}
    assert validator.is_valid(link)
    assert validator.is_valid({**link, "student": {"name": "Ana", "enrollments": [link]}})
    for end in ("student", "course"):
        assert not validator.is_valid({name: value for name, value in link.items() if name != end})
    assert not validator.is_valid({**link, "student": {"title": "Maths"}})


def test_smart_data_schema_and_example_of_a_link_refer_to_both_objects(tmp_path):
    JSONSchemaGenerator(enrollment(), output_dir=str(tmp_path), mode="smart_data").generate()
    schema = (tmp_path / "Enrollment" / "schema.json").read_text(encoding="utf-8")
    example = json.loads((tmp_path / "Enrollment" / "examples" / "example.json").read_text(encoding="utf-8"))
    assert "Reference to Student" in schema and "Reference to Course" in schema
    assert {"student", "course"} <= example.keys()


# ---------------------------------------------------------------- Django

_DJANGO = """
import json, sys
import django
from django.conf import settings
from django.core.management import call_command

settings.configure(INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth", "shop"], USE_TZ=False,
                   DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}})
django.setup()
call_command("check", stdout=sys.stderr)
call_command("makemigrations", "shop", stdout=sys.stderr)
call_command("migrate", stdout=sys.stderr)
from django.db import IntegrityError, transaction
from django.forms import modelform_factory
from shop.models import *

def refused(create):
    try:
        with transaction.atomic():
            create()
    except IntegrityError:
        return True
    return False
"""


def _django(tmp_path, model, code):
    """The JSON ``code`` prints, run with the generated models on a migrated database."""
    pytest.importorskip("django")
    app = tmp_path / "site" / "shop"
    app.mkdir(parents=True)
    (app / "__init__.py").touch()
    DjangoGenerator(model, project_name="site", app_name="shop", output_dir=str(tmp_path)).generate_models()
    done = subprocess.run([sys.executable, "-c", _DJANGO + code], cwd=app.parent, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def test_django_link_holds_both_objects(tmp_path):
    assert _django(tmp_path, enrollment(), """
ana, maths = Student.objects.create(name="Ana"), Course.objects.create(title="Maths")
Enrollment.objects.create(grade=5, student=ana, course=maths)
again = lambda: Enrollment.objects.create(grade=1, student=ana, course=maths)
alone = lambda: Enrollment.objects.create(grade=1)
form = modelform_factory(Enrollment, fields="__all__")({"grade": 1, "student": ana.pk, "course": maths.pk})
seen = [ana.enrollments.get().grade, ana.course.get().title, maths.student.get().name,
        refused(again), refused(alone), form.is_valid()]
ana.delete()
print(json.dumps(seen + [Enrollment.objects.count(), Course.objects.count()]))
""") == [5, "Maths", "Ana", True, True, False, 0, 1]


def test_django_self_association_keeps_its_two_ends_apart(tmp_path):
    assert _django(tmp_path, self_association(), """
algebra, analysis = Course.objects.create(title="Algebra"), Course.objects.create(title="Analysis")
Requirement.objects.create(minimum=10, prerequisite=algebra, dependent=analysis)
print(json.dumps([[c.title for c in found.all()] for found in
                  (analysis.prerequisite, algebra.prerequisite, algebra.dependent, analysis.dependent)]))
""") == [["Algebra"], [], ["Analysis"], []]


def test_django_to_one_end_allows_one_link(tmp_path):
    assert _django(tmp_path, to_one(), """
ana, a, b = Person.objects.create(name="Ana"), Company.objects.create(title="A"), Company.objects.create(title="B")
Job.objects.create(salary=1, employees=ana, employer=a)
second = lambda: Job.objects.create(salary=1, employees=ana, employer=b)
Job.objects.create(salary=1, employees=Person.objects.create(name="Ben"), employer=a)
print(json.dumps([refused(second), a.jobs.count()]))
""") == [True, 2]


@pytest.mark.parametrize("owners", ["owners", "keepers"], ids=["as a related name", "as a field"])
def test_django_end_named_objects_keeps_the_manager(tmp_path, owners):
    """Django refused the models: "must specify a custom Manager", for ``Holding`` and then for ``Owner``."""
    assert _django(tmp_path, end_named_objects(owners), f"""
ana, house = Owner.objects.create(name="Ana"), Thing.objects.create(title="House")
Holding.objects.create(share=1, {owners}=ana, linked_objects=house)
print(json.dumps([ana.linked_objects.get().title, house.{owners}.get().name, Holding.objects.count()]))
""") == ["House", "Ana", 1]


@pytest.mark.parametrize("navigable", [True, False])
def test_django_ends_named_like_a_keyword_are_used_without_a_warning(tmp_path, navigable):
    """``validate()`` said that Django cannot use them."""
    start, stop = Class("Start", {Property("name", StringType)}), Class("Stop", {Property("title", StringType)})
    model = _model(start, stop, _linked(Property("from", start, multiplicity=MANY),
                                        Property("import", stop, multiplicity=MANY, is_navigable=navigable), "Leg",
                                        Property("km", IntegerType)))
    assert model.validate()["warnings"] == []
    assert _django(tmp_path, model, """
lux, metz = Start.objects.create(name="Lux"), Stop.objects.create(title="Metz")
Leg.objects.create(km=60, linked_from=lux, linked_import=metz)
print(json.dumps([lux.linked_import.get().title, metz.linked_from.get().name, lux.legs.get().km]))
""") == ["Metz", "Lux", 60]


@every_shape
def test_django_models_of_every_shape_migrate(tmp_path, shape):
    model = shape()
    fields = _django(tmp_path, model, f"""
print(json.dumps(sorted(f.related_model.__name__ for f in {_link_class(model).name}._meta.fields
                        if f.many_to_one and not f.null)))
""")
    assert fields == sorted(end.type.name for end in _link_class(model).association.ends)


def test_django_attribute_named_like_a_key_keeps_its_column(tmp_path):
    """The model did not load (models.E006). The foreign key gives way: a project that has the column keeps its data."""
    assert _django(tmp_path, attribute_named_like_a_key(), """
ana, maths = Student.objects.create(name="Ana"), Course.objects.create(title="Maths")
link = Enrollment.objects.create(student_id=7, grade=1, linked_student=ana, course=maths)
print(json.dumps([link.student_id, ana.course.get().title, [f.column for f in Enrollment._meta.fields]]))
""") == [7, "Maths", ["id", "student_id", "grade", "course_id", "linked_student_id"]]


def test_django_generates_the_model_as_it_is_when_it_runs(tmp_path):
    """The generator took a copy when it was created: a class added after that was not generated."""
    model = enrollment()
    generator = DjangoGenerator(model, project_name="site", app_name="shop", output_dir=str(tmp_path))
    assert generator.model is model
    model.add_type(Class("Late", {Property("note", StringType)}))
    (tmp_path / "site" / "shop").mkdir(parents=True)
    generator.generate_models()
    code = (tmp_path / "site" / "shop" / "models.py").read_text(encoding="utf-8")
    assert "class Late(models.Model)" in code and "student = models.ForeignKey(" in code


def test_django_gui_shows_the_classes_that_are_generated(tmp_path):
    """The GUI kept the classes of the user's model beside the copy: hiding an element copied both at once, which
    ended in a RecursionError from 60 linked classes on."""
    pytest.importorskip("django")
    classes = [Class(f"K{number}", {Property("name", StringType)}) for number in range(80)]
    links = [_linked(Property(f"left{number}", left, multiplicity=MANY), Property(f"right{number}", right, multiplicity=MANY),
                     f"L{number}") for number, (left, right) in enumerate(zip(classes, classes[1:]))]
    hidden = Enumeration("Kind", {EnumerationLiteral("A"), EnumerationLiteral("...")})
    model = _model(*classes, *links, hidden)
    generator = DjangoGenerator(model, project_name="linked_site", app_name="shop", gui_model=library_gui(model),
                                output_dir=str(tmp_path))
    gui = generator.gui_model
    generator.generate()
    assert generator.model is model and generator.gui_model is gui
    forms = (tmp_path / "linked_site" / "shop" / "forms.py").read_text(encoding="utf-8")
    assert "class L7Form(forms.ModelForm)" in forms and "left7 = forms.ModelChoiceField(" in forms


# ---------------------------------------------------------------- Java

_JAVA_MAIN = """
        Student ana = new Student("Ana");
        Student ben = new Student("Ben");
        Course maths = new Course("Maths");
        Enrollment link = new Enrollment(5, maths, ana);
        boolean refused = false;
        try { new Enrollment(1, maths, ana); } catch (IllegalArgumentException e) { refused = true; }
        link.setStudent(ben);
        System.out.print(refused + " " + ana.getEnrollments().size() + " " + ben.getCourse().get(0).getTitle()
            + " " + maths.getStudent().get(0).getName());
        link.unlink();
        System.out.print(" " + ben.getEnrollments().size() + " " + maths.getEnrollments().size());
"""


def _compile(javac, folder):
    done = subprocess.run([javac, "-d", str(folder / "out"), *map(str, folder.rglob("*.java"))],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]


def _run_java(folder, javac, body, expected):
    main = f"public class Main {{ public static void main(String[] args) {{ {body} }} }}"
    (folder / "Main.java").write_text(main, encoding="utf-8")
    _compile(javac, folder)
    java = re.sub(r"javac(\.exe)?$", r"java\1", javac)
    done = subprocess.run([java, "-cp", str(folder / "out"), "Main"], capture_output=True, text=True, timeout=60)
    assert done.stdout == expected, done.stderr


@every_shape
def test_java_classes_of_every_shape_compile(tmp_path, javac, shape):
    model = shape()
    JavaGenerator(model, output_dir=str(tmp_path)).generate()
    _compile(javac, tmp_path)
    code = (tmp_path / f"{_link_class(model).name}.java").read_text(encoding="utf-8")
    for end in _link_class(model).association.ends:
        assert re.search(rf"private {end.type.name} (linked_)?{end.name};", code)


def test_java_link_holds_both_objects_and_they_list_it(tmp_path, javac):
    JavaGenerator(enrollment(), output_dir=str(tmp_path)).generate()
    _run_java(tmp_path, javac, _JAVA_MAIN, "true 0 Maths Ben 0 0")


def test_java_refused_link_of_a_link_leaves_nothing_behind(tmp_path, javac):
    JavaGenerator(link_of_a_link(), output_dir=str(tmp_path)).generate()
    _run_java(tmp_path, javac, """
        Student ana = new Student("Ana"), ben = new Student("Ben");
        Course maths = new Course("Maths"), physics = new Course("Physics");
        Room room = new Room(1);
        Teacher teacher = new Teacher("T");
        new Audit(1, 1, room, teacher, maths, ana);
        try {
            new Audit(1, 1, room, teacher, physics, ben);
        } catch (IllegalArgumentException refused) {
            System.out.print(refused.getMessage() + ": ");
        }
        System.out.print(ana.getEnrollments().size() + " " + ben.getEnrollments().size() + " "
            + physics.getEnrollments().size() + " " + teacher.getAudits().size());
    """, "These objects are already linked by another Audit: 1 0 0 1")


_MEMBERS = {"Checked": ["borrower", "lender", "reviewer", "witness", "score", "amount"]}
_MEMBERS["Final"] = [*_MEMBERS["Checked"], "year"]
_MEMBERS["Archived"] = [*_MEMBERS["Final"], "clerk", "owner", "box"]
every_level = pytest.mark.parametrize("name", _MEMBERS)


@every_level
def test_java_constructor_passes_each_value_to_its_own_member(tmp_path, javac, name):
    """Two levels up, ``super(...)`` had the ends in another order: ``getBorrower()`` returned the reviewer."""
    JavaGenerator(links_of_links_between_persons(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / f"{name}.java").read_text(encoding="utf-8")
    parameters = [parameter.split() for parameter in re.search(rf"public {name} \((.*?)\)", code)[1].split(", ")]
    assert sorted(member for _, member in parameters) == sorted(_MEMBERS[name])
    values = [str(number) if type_ == "int" else f'new Person("{member}")'
              for number, (type_, member) in enumerate(parameters)]
    getters = ["made.get{}(){}".format(member[0].upper() + member[1:], "" if type_ == "int" else ".getName()")
               for type_, member in parameters]
    _run_java(tmp_path, javac, f'{name} made = new {name}({", ".join(values)});'
              + "".join(f'System.out.print({getter} + " ");' for getter in getters),
              "".join(f"{number if type_ == 'int' else member} " for number, (type_, member) in enumerate(parameters)))


# ---------------------------------------------------------------- Spring

#: The annotations the entities use, so that they compile without the JPA and Jackson jars.
_JPA = {
    "jakarta.persistence": {
        "Entity": "", "Id": "", "UniqueConstraint": "String[] columnNames();",
        "Table": "String name(); UniqueConstraint[] uniqueConstraints() default {};",
        "GeneratedValue": "GenerationType strategy();", "Enumerated": "EnumType value();",
        "Column": "String name() default \"\"; boolean nullable() default true;",
        "JoinColumn": "String name(); boolean nullable() default true;",
        "ManyToOne": "boolean optional() default true;",
        "OneToMany": 'String mappedBy() default ""; CascadeType[] cascade() default {};',
    },
    "com.fasterxml.jackson.annotation": {"JsonIgnore": "", "JsonIgnoreProperties": "String[] value();"},
}
_JPA_ENUMS = {"GenerationType": "IDENTITY", "EnumType": "STRING", "CascadeType": "REMOVE"}


#: What the generated controller tests use of Spring, JUnit and Jackson.
_TEST_LIBRARIES = {
    "com.fasterxml.jackson.databind": """public class ObjectMapper {
        public String writeValueAsString(Object value) throws java.io.IOException { return null; }
        public <T> T readValue(String json, Class<T> type) throws java.io.IOException { return null; } }""",
    "org.junit.jupiter.api": """public class Assertions {
        public static void assertNotNull(Object value) { }
        public static void assertEquals(Object expected, Object actual) { } }""",
    "org.springframework.http": "public class MediaType { public static final MediaType APPLICATION_JSON = null; }",
    "org.springframework.test.web.servlet": """public class MockMvc {
        public Result perform(Object request) throws Exception { return null; }
        public interface Result { Result andExpect(Object matcher); Result andReturn(); Result getResponse();
            String getContentAsString() throws java.io.UnsupportedEncodingException; } }""",
    "org.springframework.test.web.servlet.request": """public class MockMvcRequestBuilders {
        public static Request get(String url, Object... values) { return null; }
        public static Request post(String url, Object... values) { return null; }
        public static Request put(String url, Object... values) { return null; }
        public static Request delete(String url, Object... values) { return null; }
        public interface Request { Request contentType(org.springframework.http.MediaType type); Request content(String text); } }""",
    "org.springframework.test.web.servlet.result": """public class MockMvcResultMatchers {
        public static MockMvcResultMatchers status() { return null; }
        public Object isOk() { return null; } public Object isNoContent() { return null; }
        public Object isNotFound() { return null; } }""",
}
_TEST_ANNOTATIONS = {
    "org.junit.jupiter.api": "Test", "org.springframework.beans.factory.annotation": "Autowired",
    "org.springframework.boot.test.autoconfigure.web.servlet": "AutoConfigureMockMvc",
    "org.springframework.boot.test.context": "SpringBootTest",
}


def _entities(tmp_path, model):
    SpringBackendGenerator(model, output_dir=str(tmp_path)).generate()
    return tmp_path / "src" / "main" / "java" / "com" / "example" / "entity"


@every_shape
def test_spring_entities_and_controller_tests_of_every_shape_compile(tmp_path, javac, shape):
    model = shape()
    entities = _entities(tmp_path, model)
    stubs = {name: f"package {package}; public @interface {name} {{ {members} }}"
             for package, annotations in _JPA.items() for name, members in annotations.items()}
    stubs.update({name: f"package {package}; public @interface {name} {{ }}"
                  for package, name in _TEST_ANNOTATIONS.items()})
    stubs.update({name: f"package jakarta.persistence; public enum {name} {{ {value} }}"
                  for name, value in _JPA_ENUMS.items()})
    stubs.update({code.split()[2]: f"package {package}; {code}" for package, code in _TEST_LIBRARIES.items()})
    (entities / "stubs").mkdir()
    for name, code in stubs.items():
        (entities / "stubs" / f"{name}.java").write_text(code, encoding="utf-8")
    shutil.copytree(next(tmp_path.rglob("*ControllerTests.java")).parent, entities / "tests")
    _compile(javac, entities)
    code = (entities / f"{_link_class(model).name}.java").read_text(encoding="utf-8")
    assert code.count("@ManyToOne(optional = false)") == 2


def test_spring_link_has_two_required_foreign_keys_and_a_unique_pair(tmp_path):
    entities = _entities(tmp_path, enrollment())
    link, student = ((entities / f"{name}.java").read_text(encoding="utf-8") for name in ("Enrollment", "Student"))
    for end in ("student", "course"):
        assert f'@ManyToOne(optional = false)\n    @JoinColumn(name = "{end}_id", nullable = false)' in link
    assert '@UniqueConstraint(columnNames = {"course_id", "student_id"})' in link
    assert '@OneToMany(mappedBy = "student", cascade = CascadeType.REMOVE)\n    @JsonIgnore' in student
    assert "@ManyToMany" not in student


def test_spring_foreign_key_gives_way_to_an_attribute_column(tmp_path):
    """The unique key names the column the end really has, not the first name tried for it."""
    link = _entities(tmp_path, _model(*_school(Property("student_id", StringType)))) / "Enrollment.java"
    code = link.read_text(encoding="utf-8")
    assert '@JoinColumn(name = "student_id_fk", nullable = false)' in code
    assert '{"course_id", "student_id_fk"}' in code


def test_spring_unique_pair_is_on_the_table_that_stores_the_link(tmp_path):
    """Hibernate refuses ``@Table`` on the subclass of an entity: the constraint goes to the root of the hierarchy."""
    entities = _entities(tmp_path, in_a_hierarchy())
    assert '{"course_id", "student_id"}' in (entities / "Record.java").read_text(encoding="utf-8")
    assert "@Table" not in (entities / "Enrollment.java").read_text(encoding="utf-8")


def test_spring_controller_test_saves_the_linked_objects_first(tmp_path):
    _entities(tmp_path, enrollment())
    code = next(tmp_path.rglob("EnrollmentControllerTests.java")).read_text(encoding="utf-8")
    assert "entity.setStudent(savedStudent());" in code and "private Student savedStudent()" in code


def test_spring_controller_test_saves_each_linked_object_under_a_key_of_its_own(tmp_path):
    """The sample is made twice: with the same text keys, the second enrollment linked the same pair and was refused."""
    student, course, reviewer = (Class(name, {Property("code", StringType, is_id=True)})
                                 for name in ("Student", "Course", "Reviewer"))
    link = _linked(Property("student", student, multiplicity=MANY), Property("course", course, multiplicity=MANY),
                   "Enrollment", Property("remark", StringType))
    review = _linked(Property("reviewer", reviewer, multiplicity=MANY), Property("reviewed", link, multiplicity=MANY),
                     "Review", Property("stars", IntegerType))
    _entities(tmp_path, _model(student, course, link, reviewer, review))
    code = next(tmp_path.rglob("ReviewControllerTests.java")).read_text(encoding="utf-8")
    assert code.count("entity.setCode(java.util.UUID.randomUUID().toString());") == 3
    assert 'entity.setRemark("sample");' in code


# ---------------------------------------------------------------- Traces and the model

#: Where a generator declares the end of a link, and whether it traces the end or only its association.
_DECLARED = [(PythonGenerator, r"def {}\(self, value\)", True), (JavaGenerator, r"private \w+ {};", True),
             (JSONSchemaGenerator, r'"{}": \{{', True), (DjangoGenerator, r"{} = models.ForeignKey\(", False),
             (SpringBackendGenerator, r"private \w+ {};", False)]


@pytest.mark.parametrize("shape", [enrollment, attribute_named_like_an_end], ids=lambda shape: shape.__name__)
@pytest.mark.parametrize("generator, declared, traces_ends", _DECLARED, ids=lambda value: getattr(value, "__name__", ""))
def test_links_are_traced_to_the_association_of_the_model(tmp_path, generator, declared, traces_ends, shape):
    """The associations a generator adds for the links are not in the user's model: a trace names the user's own."""
    model = shape()
    association = _link_class(model).association
    ends = sorted(association.ends, key=lambda end: end.name)
    expected = {element: (type(element).__name__, element.name) for element in (association, *ends)}
    for index, element in enumerate(expected):
        element.id = f"element-{index}"
    if generator is DjangoGenerator:
        generated = DjangoGenerator(model, project_name="site", app_name="shop", output_dir=str(tmp_path))
        (tmp_path / "site" / "shop").mkdir(parents=True)
        generated.generate_models()
    else:
        generated = generator(model, output_dir=str(tmp_path))
        generated.generate()
    traced = {(ref.element_id, ref.element_type, ref.element_name) for file in generated.traced_files.values()
              for region in file.regions for ref in (region, region.owner) if ref}
    for end in ends:
        role = "linked_student" if shape is attribute_named_like_an_end and end.name == "student" else end.name
        found = [{region.element_id for region in file.regions if region.start_line <= number <= region.end_line}
                 for path, file in generated.traced_files.items()
                 for number, line in enumerate((tmp_path / path).read_text(encoding="utf-8").splitlines(), 1)
                 if re.search(declared.format(role), line)]
        assert found and all(ids == {association.id, end.id} if traces_ends else ids == {association.id} for ids in found)
    assert traced <= {(element.id, *expected[element]) for element in expected}


def test_generating_leaves_the_model_as_it_was(tmp_path):
    model = enrollment()
    ends = {(cls.name, end.name) for cls in model.get_classes() for end in cls.association_ends()}
    associations = set(model.associations)
    for generator in (PythonGenerator, JavaGenerator, PydanticGenerator, JSONSchemaGenerator, SpringBackendGenerator):
        generator(model, output_dir=str(tmp_path / generator.__name__)).generate()
    (tmp_path / "site" / "shop").mkdir(parents=True)
    DjangoGenerator(model, project_name="site", app_name="shop", output_dir=str(tmp_path)).generate_models()
    assert model.associations == associations
    assert {(cls.name, end.name) for cls in model.get_classes() for end in cls.association_ends()} == ends
