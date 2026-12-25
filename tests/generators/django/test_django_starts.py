"""Class models that gave a Django project that does not start, or whose admin cannot save a record."""

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.django import DjangoGenerator

pytest.importorskip("django")


def _class(name, *attributes, **options):
    return Class(name, attributes={Property("name", StringType), *attributes}, **options)


def _end(name, type_, least, most, **options):
    return Property(name, type_, multiplicity=Multiplicity(least, most), **options)


def _model(*classes, links=(), extends=()):
    """``links`` are pairs of association ends, ``extends`` pairs of a class and its parent."""
    return DomainModel("Shop", types=set(classes),
                       associations={BinaryAssociation(f"link{i}", ends=set(ends)) for i, ends in enumerate(links)},
                       generalizations={Generalization(general=parent, specific=child) for child, parent in extends})


# ── inheritance ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("holder", ["Person", "Clerk"])
def test_an_end_called_like_a_subclass(run_site, holder):
    """Django gives a person an attribute ``manager`` for its record as a Manager: an end of that name on the parent
    or on another subclass stopped the project."""
    person = _class("Person")
    # "name" is inherited.
    manager, clerk = (Class(name, attributes={Property(f"{name.lower()}_code", StringType)})
                      for name in ("Manager", "Clerk"))
    owner = {"Person": person, "Clerk": clerk}[holder]
    model = _model(person, manager, clerk, extends=[(manager, person), (clerk, person)],
                   links=[(_end("manager", manager, 0, 1), _end("reports", owner, 0, "*"))])
    assert run_site(model, f"""
boss = Manager.objects.create(name="Ann", manager_code="m")
values = {{"name": "Bob", "manager": boss, "clerk_code": "c"}}
bob = {holder}.objects.create(**{{name: value for name, value in values.items() if hasattr({holder}, name)}})
found = [boss.reports.get().name, Person.objects.get(pk=boss.pk).name]
statuses = [client.get(f"/admin/shop/manager/{{boss.pk}}/change/").status_code,
            post(f"manager/{{boss.pk}}/delete/", post="yes"), Person.objects.filter(pk=boss.pk).count()]
print(json.dumps([found, statuses]))
""") == [["Bob", "Ann"], [200, 302, 0]]


def test_the_parent_link_is_written_only_where_its_name_is_taken(tmp_path):
    person, student, address = _class("Person"), Class("Student"), Class("Address")
    person.attributes = {*person.attributes, Property("address", StringType)}
    model = _model(person, student, address, extends=[(student, person), (address, person)])
    DjangoGenerator(model, project_name="site_", app_name="shop", output_dir=str(tmp_path)).generate_models()
    source = (tmp_path / "site_" / "shop" / "models.py").read_text(encoding="utf-8")
    assert "_ptr" not in source.split("class Student(Person)")[1].split("\nclass ")[0]  # person.student still works
    assert "person_ptr = models.OneToOneField(" in source.split("class Address(Person)")[1].split("\nclass ")[0]


@pytest.mark.parametrize("common", [True, False])
def test_a_class_with_two_parents(run_site, common):
    """Django gave both parents a key of the same name, and refused the class."""
    vehicle = _class("Vehicle")
    floating, motorized, boat = (Class(name, attributes={Property(attribute, StringType)}) for name, attribute in (
        ("Floating", "draft"), ("Motorized", "power"), ("Boat", "sails")))
    if not common:
        floating.attributes = {*floating.attributes, Property("name", StringType)}
    parents = [(floating, vehicle), (motorized, vehicle)] if common else []
    model = _model(vehicle, floating, motorized, boat, extends=[*parents, (boat, floating), (boat, motorized)])
    assert run_site(model, """
values = {"draft": "1", "power": "2", "sails": "3"}
saved = [post("boat/add/", name="Ann", **values)]
boat = Boat.objects.get()
saved.append(post(f"boat/{boat.pk}/change/", name="Bea", **values))
boat.refresh_from_db()
print(json.dumps([saved, boat.name, Floating.objects.get().boat.power, Motorized.objects.get().boat.draft,
                  Vehicle.objects.count()]))
""") == [[302, 302], "Bea", "2", "1", int(common)]


# ── compositions ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("most", ["*", 1])
def test_a_part_without_its_optional_whole(run_site, most):
    """The admin asked for the company of every car, though the model says a car may have none."""
    company, car, wheel = _class("Company"), _class("Car"), _class("Wheel")
    model = _model(company, car, wheel, links=[
        (_end("company", company, 0, 1, is_composite=True), _end("vehicles", car, 0, most)),
        (_end("car", car, 1, 1, is_composite=True), _end("wheels", wheel, 0, "*"))])
    assert run_site(model, """
acme = Company.objects.create(name="Acme")
answers = [post("car/add/", name="free"), post("car/add/", name="owned", company=acme.pk), post("wheel/add/", name="w")]
acme.delete()
print(json.dumps([answers, [car.name for car in Car.objects.all()]]))
""") == [[302, 302, {"car": ["This field is required."]}], ["free"]]


# ── a class linked to itself ──────────────────────────────────────────────


@pytest.mark.parametrize("most", [1, "*"])
@pytest.mark.parametrize("field, reverse", [("left", "right"), ("right", "left")])
def test_a_class_linked_to_itself(run_site, most, field, reverse):
    """Both ends were a field, each with the name of the other as its reverse. ``field`` demands an object."""
    person = _class("Person")
    model = _model(person, links=[(_end(field, person, 0 if most == 1 else 1, most, is_composite=most == 1),
                                   _end(reverse, person, 0, most))])
    values = f"{field}=ann.pk" if most == 1 else f"{field}=[ann.pk]"
    assert run_site(model, f"""
ann = Person.objects.create(name="Ann")
print(json.dumps([post("person/add/", name="Bob", {values}), post(f"person/{{ann.pk}}/delete/", post="yes"),
                  Person.objects.filter(name="Bob").count(),
                  [field.name for field in (*Person._meta.fields, *Person._meta.many_to_many)][2:]]))
""") == [302, 302, 0 if most == 1 else 1, [field]]


def test_the_two_ends_of_a_link_to_itself_are_each_others_reverse(run_site):
    person = _class("Person")
    model = _model(person, links=[(_end("partner", person, 0, 1), _end("partner_of", person, 0, 1)),
                                  (_end("follows", person, 0, "*"), _end("followers", person, 0, "*"))])
    assert run_site(model, """
ann = Person.objects.create(name="Ann")
bob = Person.objects.create(name="Bob", partner=ann)
bob.follows.add(ann)
print(json.dumps([ann.partner_of.name, ann.partner, ann.followers.get().name, ann.follows.count()]))
""") == ["Bob", None, "Bob", 0]
