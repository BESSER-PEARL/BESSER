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
