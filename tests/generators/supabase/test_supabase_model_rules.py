"""Defaults, value ranges, external ids, one-to-one links and delete rules of the class diagram are in the tables.

The browser writes to these tables directly, so no other code can refuse a row that breaks the model.
"""

import re
from datetime import timedelta

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType, TimeDeltaType,
)
from besser.generators.default_literals import InvalidDefaultValueError
from besser.generators.supabase import SupabaseGenerator

USER = 'REFERENCES public."user"("id") ON DELETE CASCADE'


def _sql(tmp_path, types, associations=(), generalizations=()):
    SupabaseGenerator(DomainModel("Shop", types=set(types), associations=set(associations),
                                  generalizations=set(generalizations)), output_dir=str(tmp_path)).generate()
    (file,) = tmp_path.glob("*.sql")
    return file.read_text(encoding="utf-8")


def _table(sql, name):
    """The lines between the brackets of ``CREATE TABLE``."""
    body = re.search(rf'CREATE TABLE IF NOT EXISTS public\."{name}" \(\n(.*?)\n\);', sql, re.S)[1]
    return [line.strip().rstrip(",") for line in body.split(",\n")]


def _link(name, first, second):
    """``first`` and ``second`` are ``(role, class, lower bound, upper bound)``, with ``True`` last for the whole."""
    return BinaryAssociation(name, {
        Property(role, cls, multiplicity=Multiplicity(low, high), is_composite=bool(whole))
        for role, cls, low, high, *whole in (first, second)})


def _added(sql):
    """``table.column`` -> what the statement that adds the foreign key says after the type."""
    return {f"{table}.{column}": re.sub(r'REFERENCES public\."(\w+)"\("id"\)', r"-> \1", rest).strip()
            for table, column, rest in re.findall(
                r'ALTER TABLE public\."(\w+)"\n    ADD COLUMN IF NOT EXISTS "(\w+)" UUID(.*);', sql)}


def test_defaults_and_ranges(tmp_path):
    stage = Enumeration("Stage", {EnumerationLiteral("fresh"), EnumerationLiteral("old")})
    review = Class("Review", {
        Property("copies", IntegerType, default_value="2"), Property("open", BooleanType, default_value="true"),
        Property("rate", FloatType, default_value=0.5, min_value=0), Property("stage", stage, default_value="Stage.old"),
        Property("text", StringType, default_value="it's\n$BESSER$"), Property("day", DateType, default_value="2024-01-31"),
        Property("at", DateTimeType, default_value="2024-01-31T08:30"),
        Property("lasts", TimeDeltaType, default_value=timedelta(days=1, minutes=5)),
        Property("stars", IntegerType, min_value=1, max_value=5, is_optional=True)})
    sql = _sql(tmp_path, [stage, review])
    assert set(_table(sql, "review")) - {'"id" UUID PRIMARY KEY DEFAULT gen_random_uuid()'} == {
        '"copies" INTEGER DEFAULT 2 NOT NULL',
        '"open" BOOLEAN DEFAULT true NOT NULL',
        '"rate" DOUBLE PRECISION DEFAULT 0.5 NOT NULL CHECK ("rate" >= 0)',
        '"stage" "stage" DEFAULT \'old\' NOT NULL',
        '"text" TEXT DEFAULT \'it\'\'s\n$BESSER$\' NOT NULL',
        '"day" DATE DEFAULT \'2024-01-31\' NOT NULL',
        '"at" TIMESTAMPTZ DEFAULT \'2024-01-31 08:30:00+00:00\' NOT NULL',
        '"lasts" INTERVAL DEFAULT \'1 days 300.000000 seconds\' NOT NULL',
        '"stars" INTEGER CHECK ("stars" >= 1 AND "stars" <= 5)'}
    assert "DO $BESSER$" not in sql  # the default would end the block


@pytest.mark.parametrize("type_, default", [(DateType, "now"), (AnyType, "x")])
def test_a_default_without_a_value_in_sql_is_left_out_with_a_warning(tmp_path, caplog, type_, default):
    sql = _sql(tmp_path, [Class("Note", {Property("made", type_, default_value=default)})])
    assert "DEFAULT" not in _table(sql, "note")[1]
    assert "Note.made" in caplog.text


@pytest.mark.parametrize("type_, default", [(IntegerType, "1; DROP TABLE x"), (FloatType, "nan"), (StringType, "\0")])
def test_a_default_of_another_type_stops_the_generation(tmp_path, type_, default):
    with pytest.raises(InvalidDefaultValueError, match="Note.made"):
        _sql(tmp_path, [Class("Note", {Property("made", type_, default_value=default)})])


def test_an_external_id_is_unique_for_each_user(tmp_path):
    """Unique over all users, a value would be blocked by a record its user cannot see."""
    user = Class("User", {Property("email", StringType, is_external_id=True)})
    note = Class("Note", {Property("ref", StringType, is_external_id=True)})
    memo = Class("Memo", {Property("year", IntegerType, is_external_id=True),
                          Property("number", IntegerType, is_external_id=True)})
    country = Class("Country", {Property("code", StringType, is_external_id=True)})
    sql = _sql(tmp_path, [user, note, memo, country], [
        _link("Writes", ("user", user, 1, 1), ("notes", note, 0, "*"))],
        [Generalization(general=note, specific=memo)])
    unique = {name: [line for line in _table(sql, name) if line.startswith("UNIQUE")]
              for name in ("user", "note", "memo", "country")}
    assert unique == {"user": ['UNIQUE ("email")'], "note": ['UNIQUE ("user_id", "ref")'],
                      "country": ['UNIQUE ("code")'],
                      "memo": ['UNIQUE ("user_id", "ref")', 'UNIQUE ("user_id", "number", "year")']}


def test_a_one_to_one_is_unique(tmp_path):
    user, folder, cover, profile = (Class(name) for name in ("User", "Folder", "Cover", "Profile"))
    sql = _sql(tmp_path, [user, folder, cover, profile], [
        _link("Has", ("user", user, 1, 1), ("folders", folder, 0, "*")),
        _link("Is", ("person", user, 1, 1), ("profile", profile, 0, 1)),
        _link("Shows", ("folder", folder, 1, 1), ("cover", cover, 0, 1))])
    assert _added(sql) == {"cover.folder_id": "NOT NULL UNIQUE -> folder"}
    assert f'"user_id" UUID NOT NULL UNIQUE {USER}' in _table(sql, "profile")
    assert f'"user_id" UUID NOT NULL {USER}' in _table(sql, "folder")
    assert f'"user_id" UUID NOT NULL {USER}' in _table(sql, "cover")
    assert "idx_cover_folder_id" not in sql  # the constraint has an index


def test_only_the_parts_of_a_whole_are_deleted_with_it(tmp_path):
    house, room, owner, kind = (Class(name) for name in ("House", "Room", "Owner", "Kind"))
    sql = _sql(tmp_path, [house, room, owner, kind], [
        _link("Has", ("house", house, 1, 1, True), ("rooms", room, 0, "*")),
        _link("Owns", ("owner", owner, 1, 1), ("houses", house, 0, "*")),
        _link("Is", ("kind", kind, 0, 1), ("houses_of_kind", house, 0, "*"))])
    assert _added(sql) == {"room.house_id": "NOT NULL -> house ON DELETE CASCADE",
                           "house.owner_id": "NOT NULL -> owner", "house.kind_id": "-> kind ON DELETE SET NULL"}
