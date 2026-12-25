"""The JSON of a linked record ends: a linked object leaves out the links that lead back to it.

Jackson writes every getter, so ``Customer.purchases`` and ``Purchase.customer`` were followed without end.
"""

import re

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property,
)
from besser.generators.spring import SpringBackendGenerator


def _class(name, *attributes):
    return Class(name, attributes={Property("id", IntegerType, is_id=True), *attributes})


def _link(name, first, second, one_way=False):
    """``first`` and ``second`` are ``(role, class, upper bound)``; one way: only ``first`` has a field."""
    (role, cls, high), (other_role, other, other_high) = first, second
    return BinaryAssociation(name, {
        Property(role, cls, multiplicity=Multiplicity(0, high), is_navigable=not one_way),
        Property(other_role, other, multiplicity=Multiplicity(0, other_high))})


def _hidden(tmp_path, types, associations, generalizations=()):
    """(class, getter) -> the names Jackson leaves out of the objects that getter returns."""
    SpringBackendGenerator(DomainModel("Shop", types=set(types), associations=set(associations),
                                       generalizations=set(generalizations)), output_dir=str(tmp_path)).generate()
    found = {}
    for cls in types:
        java = next(tmp_path.rglob(f"entity/{cls.name}.java")).read_text(encoding="utf-8")
        for names, getter in re.findall(r"@JsonIgnoreProperties\(\{(.*)\}\)\n    public \S+ (get\w+)\(", java):
            found[cls.name, getter] = re.findall(r'"(\w+)"', names)
        assert ("JsonIgnoreProperties;" in java) == ("@JsonIgnoreProperties" in java)
    return found


def test_a_two_way_link_is_shown_once(tmp_path):
    customer, purchase = _class("Customer"), _class("Purchase")
    assert _hidden(tmp_path, [customer, purchase], [
        _link("Buys", ("customer", customer, 1), ("purchases", purchase, "*"))]) == {
            ("Customer", "getPurchases"): ["customer"], ("Purchase", "getCustomer"): ["purchases"]}


def test_a_link_that_ends_is_shown_whole(tmp_path):
    """The address of the customer of an order, all one way, stays in the answer."""
    order, customer, address = _class("Order"), _class("Customer"), _class("Address")
    assert _hidden(tmp_path, [order, customer, address], [
        _link("Buys", ("orders", order, "*"), ("customer", customer, 1), one_way=True),
        _link("Lives", ("customers", customer, "*"), ("address", address, 1), one_way=True)]) == {}


def test_a_longer_circle_ends(tmp_path):
    """One-way links can lead back too: team -> coach -> club -> team."""
    team, coach, club = _class("Team"), _class("Coach"), _class("Club")
    assert _hidden(tmp_path, [team, coach, club], [
        _link("Trains", ("a", team, 1), ("coach", coach, 1), one_way=True),
        _link("Hires", ("b", coach, 1), ("club", club, 1), one_way=True),
        _link("Owns", ("c", club, 1), ("team", team, 1), one_way=True)]) == {
            ("Team", "getCoach"): ["club"], ("Coach", "getClub"): ["team"], ("Club", "getTeam"): ["coach"]}


def test_links_of_parents_and_subclasses_are_left_out(tmp_path):
    """The rooms of a house may be kitchens, with links of their own, and a room inherits those of a place."""
    house, room, place, kitchen, visit = map(_class, ("House", "Room", "Place", "Kitchen", "Visit"))
    room.attributes = kitchen.attributes = set()
    hidden = _hidden(tmp_path, [house, room, place, kitchen, visit], [
        _link("Has", ("house", house, 1), ("rooms", room, "*")),
        _link("Cooks", ("kitchenHouse", house, 1), ("kitchens", kitchen, "*")),
        _link("Goes", ("place", place, 1), ("visits", visit, "*"))],
        [Generalization(general=place, specific=room), Generalization(general=room, specific=kitchen)])
    assert hidden["House", "getRooms"] == ["house", "kitchenHouse", "visits"]


def test_a_class_linked_to_itself(tmp_path):
    person = _class("Person")
    assert _hidden(tmp_path, [person], [_link("Leads", ("boss", person, 1), ("team", person, "*"))]) == {
        ("Person", "getBoss"): ["boss", "team"], ("Person", "getTeam"): ["boss", "team"]}


def test_the_objects_of_an_association_class(tmp_path):
    """A link shows the student, and the student not the school that lists them again."""
    student, course, school = _class("Student"), _class("Course"), _class("School")
    takes = _link("Takes", ("students", student, "*"), ("courses", course, "*"))
    enrollment = AssociationClass("Enrollment", {Property("id", IntegerType, is_id=True)}, takes)
    hidden = _hidden(tmp_path, [student, course, school, enrollment], [
        takes, _link("Attends", ("school", school, 1), ("pupils", student, "*"))])
    assert hidden == {("Enrollment", "getStudents"): ["school"], ("School", "getPupils"): ["school"],
                      ("Student", "getSchool"): ["pupils"]}


def test_the_names_are_those_jackson_reads_from_the_getters(tmp_path):
    """``getURLs`` is ``urls`` in JSON, not ``URLs``."""
    page, link = _class("Page"), _class("Link")
    assert _hidden(tmp_path, [page, link], [
        _link("Shows", ("Page", page, 1), ("URLs", link, "*"))])["Link", "getPage"] == ["urls"]
