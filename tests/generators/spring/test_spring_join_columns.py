"""Every association has columns of its own: they are named after the roles, not after the classes."""

import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator


def _class(name, *attributes):
    return Class(name, attributes={Property("id", IntegerType, is_id=True), *attributes})


def _association(name, first, second):
    """``first`` and ``second`` are ``(role, class, upper bound)``, with ``False`` last for a non-navigable end."""
    return BinaryAssociation(name, {
        Property(role, cls, multiplicity=Multiplicity(0, high), is_navigable=not navigable or navigable[0])
        for role, cls, high, *navigable in (first, second)})


def _columns(tmp_path, types, associations, generalizations=()):
    """Class name -> the join columns its entity declares, in order; stable over two runs of one generator."""
    generator = SpringBackendGenerator(DomainModel("Shop", types=set(types), associations=set(associations),
                                                   generalizations=set(generalizations)),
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


@pytest.mark.parametrize("abstract, second", [(False, "source_id_fk"), (True, "source_id")])
def test_the_subclasses_of_an_entity_share_its_table(tmp_path, abstract, second):
    """JPA stores the subclasses of an entity in its table: the card and the account of two kinds of payment were
    one column, with a foreign key to both tables. Subclasses of an abstract class have a table each."""
    card, account = _class("Card"), _class("Account")
    payment = Class("Payment", attributes={Property("id", IntegerType, is_id=True)}, is_abstract=abstract)
    by_bank, by_card = Class("BankPayment"), Class("CardPayment")
    columns = _columns(tmp_path, [card, account, payment, by_bank, by_card], [
        _association("Bank", ("source", account, 1), ("bankPayments", by_bank, "*")),
        _association("Cards", ("source", card, 1), ("cardPayments", by_card, "*"))],
        [Generalization(general=payment, specific=by_bank), Generalization(general=payment, specific=by_card)])
    assert sorted(columns["BankPayment"] + columns["CardPayment"]) == ["source_id", second]


@pytest.mark.parametrize("owner", ["BankPayment", "CardPayment"])
def test_a_role_gives_way_to_an_attribute_of_a_subclass(tmp_path, owner):
    """The attribute ``sourceId`` of a subclass, or of a sibling, is a column of the same table."""
    account, payment = _class("Account"), _class("Payment")
    subclasses = {name: Class(name) for name in ("BankPayment", "CardPayment")}
    subclasses[owner].attributes = {Property("sourceId", StringType)}
    by_bank = subclasses["BankPayment"]
    columns = _columns(tmp_path, [account, payment, *subclasses.values()], [
        _association("Bank", ("source", account, 1), ("bankPayments", by_bank, "*")),
        _association("Any", ("target", account, 1), ("payments", payment, "*"))],
        [Generalization(general=payment, specific=cls) for cls in subclasses.values()])
    assert (columns["Payment"], columns["BankPayment"]) == (["target_id"], ["source_id_fk"])


def test_the_columns_of_an_abstract_class_are_in_every_subclass_table(tmp_path):
    account = _class("Account")
    payment = Class("Payment", attributes={Property("id", IntegerType, is_id=True)}, is_abstract=True)
    by_bank, by_card = Class("BankPayment"), Class("CardPayment", attributes={Property("sourceId", StringType)})
    columns = _columns(tmp_path, [account, payment, by_bank, by_card], [
        _association("Any", ("source", account, 1, True), ("payments", payment, "*", False))],
        [Generalization(general=payment, specific=cls) for cls in (by_bank, by_card)])
    assert columns["Payment"] == ["source_id_fk"]


def test_only_the_root_entity_names_the_table(tmp_path):
    """Hibernate 6.6, which Spring Boot 3.4 uses, stops at start-up on ``@Table`` on the subclass of an entity."""
    named, payment = Class("Named", is_abstract=True), _class("Payment")
    middle, by_card = Class("Middle", is_abstract=True), Class("CardPayment")
    line = [named, payment, middle, by_card]
    SpringBackendGenerator(DomainModel("Shop", types=set(line), generalizations={
        Generalization(general=general, specific=specific) for general, specific in zip(line, line[1:])}),
        output_dir=str(tmp_path)).generate()
    tables = {cls.name: re.findall(r"persistence\.Table;|@Table.*", next(
        tmp_path.rglob(f"{cls.name}.java")).read_text(encoding="utf-8")) for cls in line}
    assert tables == {"Named": [], "Payment": ["persistence.Table;", '@Table(name = "payments")'], "Middle": [],
                      "CardPayment": []}
