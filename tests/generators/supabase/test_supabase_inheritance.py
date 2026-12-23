"""Every class has a table of its own, with what it inherits.

    User  <|-- Admin        Person  <|-- Employee  <|-- Manager        Document (abstract)  <|-- Invoice
    User 1 -- * Person      Person * -- 1 City      Person * -- * Tag      User 1 -- * Document

The table of a subclass had its own attributes only, no ``user_id`` and no row level security. On PostgreSQL 16 a
second signed-in user read and deleted an employee of the first one.
"""
import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
    UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.supabase import SupabaseGenerator

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)


def _text(name, **options):
    return Property(name, StringType, **options)


def _association(name, first, second):
    return BinaryAssociation(name, ends={Property(end, cls, multiplicity=multiplicity)
                                         for end, cls, multiplicity in (first, second)})


def _organisation(user_key: str = "id") -> DomainModel:
    user = Class("User", attributes={_text(user_key, is_id=True), _text("nick")})
    admin = Class("Admin", attributes={_text("level")})
    person = Class("Person", attributes={_text("name")})
    employee = Class("Employee", attributes={_text("badge")})
    manager = Class("Manager", attributes={Property("bonus", IntegerType)})
    document = Class("Document", is_abstract=True, attributes={_text("title")})
    invoice = Class("Invoice", attributes={Property("amount", IntegerType)})
    city, tag, country = (Class(name, attributes={_text("label")}) for name in ("City", "Tag", "Country"))
    return DomainModel(
        "Organisation", types={user, admin, person, employee, manager, document, invoice, city, tag, country},
        associations={
            _association("knows", ("owner", user, ONE), ("people", person, MANY)),
            _association("files", ("holder", user, ONE), ("documents", document, MANY)),
            _association("lives", ("city", city, ONE), ("inhabitants", person, MANY)),
            _association("tagged", ("persons", person, MANY), ("tags", tag, MANY))},
        generalizations={Generalization(user, admin), Generalization(person, employee),
                         Generalization(employee, manager), Generalization(document, invoice)})


def _tables(model, tmp_path, **options) -> dict[str, dict[str, str]]:
    """Table -> its columns, with their definitions; ``rls`` holds the policies of a table with row level security."""
    SupabaseGenerator(model, output_dir=str(tmp_path), **options).generate()
    sql = next(tmp_path.glob("*.sql")).read_text(encoding="utf-8")
    tables = {}
    for table, body in re.findall(r'CREATE TABLE IF NOT EXISTS public\."(\w+)" \(\n(.*?)\n\);', sql, re.S):
        columns = re.findall(r'^ +"(\w+)" (.*?),?$', body, re.M)
        assert len({name for name, _ in columns}) == len(columns), f"{table} has a column twice"
        tables[table] = dict(columns)
    for table, column, definition in re.findall(
            r'ALTER TABLE public\."(\w+)"\n    ADD COLUMN IF NOT EXISTS "(\w+)" (.*);', sql):
        tables[table][column] = definition
    for table in re.findall(r'ALTER TABLE public\."(\w+)" ENABLE ROW LEVEL SECURITY', sql):
        tables[table]["rls"] = sorted(re.findall(rf'CREATE POLICY "{table}_(\w+)_own"', sql))
    return tables


def test_a_subclass_has_the_inherited_columns(tmp_path):
    tables = _tables(_organisation(), tmp_path)

    assert tables["manager"]["name"] == tables["employee"]["name"] == tables["person"]["name"] == "TEXT NOT NULL"
    assert tables["manager"]["city_id"] == tables["person"]["city_id"]
    assert "badge" in tables["manager"] and "title" in tables["invoice"]
    assert set(tables["person"]) == {"id", "name", "user_id", "city_id", "rls"}


@pytest.mark.parametrize("user_key", ["id", "user_id"])
def test_every_record_of_a_user_has_its_owner_and_policies(user_key, tmp_path):
    tables = _tables(_organisation(user_key), tmp_path)

    four = ["delete", "insert", "select", "update"]
    assert {table: columns.get("rls") for table, columns in tables.items() if table != "country"} == dict.fromkeys(
        ("user", "admin", "person", "employee", "manager", "document", "invoice", "city", "tag", "tagged"), four)
    assert "rls" not in tables["country"]
    assert all(f'REFERENCES public."user"("{user_key}")' in columns["user_id"]
               for table, columns in tables.items() if table not in ("user", "country"))


def test_what_only_the_parent_of_the_user_is_linked_to_belongs_to_the_user(tmp_path):
    """User extends Party, and Party has the addresses: they had no policies."""
    party, user, address = Class("Party", attributes={_text("name")}), Class("User"), Class("Address")
    model = DomainModel("Parties", types={party, user, address}, generalizations={Generalization(party, user)},
                        associations={_association("at", ("party", party, ONE), ("addresses", address, MANY))})

    tables = _tables(model, tmp_path)

    assert "rls" in tables["address"] and "rls" in tables["party"]
    assert tables["user"]["name"] == "TEXT"  # nullable: the trigger inserts the key alone


def test_the_same_model_gives_the_same_file(tmp_path):
    """Associations and the ends of a junction table came in the order of a set, which differs per run."""
    bodies = set()
    for index in range(8):
        model = _organisation()
        (tmp_path / str(index)).mkdir()
        SupabaseGenerator(model, output_dir=str(tmp_path / str(index))).generate()
        sql = next((tmp_path / str(index)).glob("*.sql")).read_text(encoding="utf-8")
        bodies.add(sql.split("-- Tables\n")[1])
    assert len(bodies) == 1


def test_the_key_is_the_own_identifier_or_the_inherited_one(tmp_path):
    asset = Class("Asset", attributes={_text("code", is_id=True)})
    machine, vehicle = Class("Machine"), Class("Vehicle", attributes={_text("plate", is_id=True)})
    trip = Class("Trip")
    model = DomainModel("Assets", types={asset, machine, vehicle, trip}, associations={
        _association("uses", ("machine", machine, ONE), ("trips", trip, MANY))},
        generalizations={Generalization(asset, machine), Generalization(asset, vehicle)})

    tables = _tables(model, tmp_path)

    key = "UUID PRIMARY KEY DEFAULT gen_random_uuid()"
    assert tables["machine"] == {"code": key}
    assert tables["vehicle"] == {"code": "UUID NOT NULL UNIQUE DEFAULT gen_random_uuid()", "plate": key}
    assert 'REFERENCES public."machine"("code")' in tables["trip"]["machine_id"]
