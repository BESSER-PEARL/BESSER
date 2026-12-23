"""Every association has columns of its own: they are named after the roles, not after the classes."""

import re

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator


def _class(name, *attributes):
    return Class(name, attributes={Property("id", IntegerType, is_id=True), *attributes})


def _association(name, first, second):
    """``first`` and ``second`` are ``(role, class, upper bound)``, with ``False`` last for a non-navigable end."""
    return BinaryAssociation(name, {
        Property(role, cls, multiplicity=Multiplicity(0, high), is_navigable=not navigable or navigable[0])
        for role, cls, high, *navigable in (first, second)})


def _columns(tmp_path, types, associations):
    """Class name -> the join columns its entity declares, in order; stable over two runs of one generator."""
    generator = SpringBackendGenerator(DomainModel("Shop", types=set(types), associations=set(associations)),
                                       output_dir=str(tmp_path))
    found = []
    for _ in range(2):
        generator.generate()
        found.append({cls.name: re.findall(r'@JoinColumn\(name = "(\w+)"\)', next(
            tmp_path.rglob(f"{cls.name}.java")).read_text(encoding="utf-8")) for cls in types})
    assert found[0] == found[1]
    return found[0]


def test_two_associations_to_one_class_use_two_columns(tmp_path):
    """The origin and the destination of a flight were both stored in ``airport_id``."""
    airport, flight = _class("Airport"), _class("Flight")
    columns = _columns(tmp_path, [airport, flight], [
        _association("Leaves", ("origin", airport, 1), ("departures", flight, "*")),
        _association("Lands", ("destination", airport, 1), ("arrivals", flight, "*"))])
    assert columns == {"Airport": [], "Flight": ["destination_id", "origin_id"]}


def test_a_many_to_many_of_one_class_uses_two_columns(tmp_path):
    """Both columns of the join table were called ``member_id``."""
    member = _class("Member")
    columns = _columns(tmp_path, [member], [
        _association("Friendship", ("friends", member, "*"), ("friendOf", member, "*"))])
    assert sorted(columns["Member"]) == ["friend_of_id", "friends_id"]


def test_one_way_collections_of_one_class_use_two_columns(tmp_path):
    """The foreign key of a one-way ``@OneToMany`` is in the table of the elements: both were ``person_id``."""
    person, address = _class("Person"), _class("Address")
    columns = _columns(tmp_path, [person, address], [
        _association("Homes", ("resident", person, 1, False), ("homes", address, "*")),
        _association("Offices", ("worker", person, 1, False), ("offices", address, "*"))])
    assert columns == {"Person": ["resident_id", "worker_id"], "Address": []}


def test_a_role_gives_way_to_an_attribute_of_the_same_column(tmp_path):
    airport, flight = _class("Airport"), _class("Flight", Property("originId", StringType))
    columns = _columns(tmp_path, [airport, flight], [
        _association("Leaves", ("origin", airport, 1), ("departures", flight, "*"))])
    assert columns["Flight"] == ["origin_id_fk"]
