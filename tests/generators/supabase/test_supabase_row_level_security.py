"""Every table has row level security and a policy of its own.

Only the class named "User" and what is linked to it had them. Supabase serves every table of ``public`` through its
API, so any signed-in user could read, change and delete the rows of all the others. A model without a class named
"User" (``Author`` and ``Book``) had 2 tables, 0 with row level security, and no warning.
"""
import logging
import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Multiplicity, Property, StringType,
    UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.supabase import SupabaseGenerator

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)
NO_USER_CLASS = "No class of this model is the user class (see user_root)"


def _class(name):
    return Class(name, attributes={Property("title", StringType)})


def _association(name, first, second):
    return BinaryAssociation(name, ends={Property(end, cls, multiplicity=multiplicity)
                                         for end, cls, multiplicity in (first, second)})


def _library():
    """Author * -- * Book, and no user class."""
    author, book = _class("Author"), _class("Book")
    return DomainModel("Library", types={author, book}, associations={
        _association("writes", ("authors", author, MANY), ("books", book, MANY))})


def _notes():
    """User 1 -- * Note, and a Category linked to nothing."""
    user, note, category = _class("User"), _class("Note"), _class("Category")
    return DomainModel("Notes", types={user, note, category}, associations={
        _association("has", ("owner", user, ONE), ("notes", note, MANY))})


def _sql(model, tmp_path, **options):
    SupabaseGenerator(model, output_dir=str(tmp_path), **options).generate()
    return next(tmp_path.glob("*.sql")).read_text(encoding="utf-8")


def _statements(sql):
    """Table -> the statement that creates it."""
    blocks = re.findall(r"^DO \$BESSER\$\nDECLARE\n.*?^END \$BESSER\$;", sql, re.S | re.M)
    return {re.search(r'^CREATE TABLE IF NOT EXISTS public\."(\w+)"', block, re.M).group(1): block
            for block in blocks if "CREATE TABLE" in block}


SHARED = """    CREATE POLICY "{table}_select_shared" ON public."{table}"
        AS PERMISSIVE FOR SELECT
        TO authenticated
        USING (true);
"""
OWN = """    CREATE POLICY "{table}_select_own" ON public."{table}"
        AS PERMISSIVE FOR SELECT
        TO authenticated
        USING ((SELECT auth.uid()) = "{owner}");
    DROP POLICY IF EXISTS "{table}_insert_own" ON public."{table}";
    CREATE POLICY "{table}_insert_own" ON public."{table}"
        AS PERMISSIVE FOR INSERT
        TO authenticated
        WITH CHECK ((SELECT auth.uid()) = "{owner}");
    DROP POLICY IF EXISTS "{table}_update_own" ON public."{table}";
    CREATE POLICY "{table}_update_own" ON public."{table}"
        AS PERMISSIVE FOR UPDATE
        TO authenticated
        USING ((SELECT auth.uid()) = "{owner}")
        WITH CHECK ((SELECT auth.uid()) = "{owner}");
    DROP POLICY IF EXISTS "{table}_delete_own" ON public."{table}";
    CREATE POLICY "{table}_delete_own" ON public."{table}"
        AS PERMISSIVE FOR DELETE
        TO authenticated
        USING ((SELECT auth.uid()) = "{owner}");
"""


@pytest.mark.parametrize("model, options, count", [
    (_library, {}, 3), (_notes, {}, 3), (_notes, {"user_root": None}, 3),
], ids=["no-user-class", "with-user-class", "user-root-none"])
def test_every_table_has_row_level_security(model, options, count, tmp_path):
    sql = _sql(model(), tmp_path, **options)

    created = re.findall(r'^CREATE TABLE IF NOT EXISTS public\."(\w+)"', sql, re.M)
    assert len(created) == count
    assert sorted(re.findall(r'^ALTER TABLE public\."(\w+)" ENABLE ROW LEVEL SECURITY;$', sql, re.M)) == sorted(created)


def test_without_a_user_class_every_table_is_read_only(tmp_path):
    sql = _sql(_library(), tmp_path)

    statements = _statements(sql)
    assert set(statements) == {"author", "book", "writes"}  # writes: the junction table
    assert all(SHARED.format(table=table) in statement for table, statement in statements.items())
    assert len(re.findall(r"^ *CREATE POLICY", sql, re.M)) == 3


def test_a_table_linked_to_no_user_is_read_only_and_the_others_have_the_policies_of_an_owner(tmp_path):
    sql = _sql(_notes(), tmp_path)

    statements = _statements(sql)
    assert OWN.format(table="user", owner="id") in statements["user"]
    assert OWN.format(table="note", owner="user_id") in statements["note"]
    assert SHARED.format(table="category") in statements["category"]
    assert len(re.findall(r"^ *CREATE POLICY", sql, re.M)) == 4 + 4 + 1


def test_a_table_gets_its_access_in_the_statement_that_creates_it(tmp_path):
    """The grants came for every table, also for one whose grants were revoked, and row level security at the end: a
    file that stopped before it left the new tables open. What the file does is in ``test_supabase_on_postgres.py``."""
    sql = _sql(_notes(), tmp_path)

    statements = _statements(sql)
    assert set(statements) == {"user", "note", "category"}
    for table, statement in statements.items():
        order = ["had_row_security BOOLEAN := (SELECT rowsecurity FROM pg_tables", "CREATE TABLE",
                 "IF had_row_security IS NULL THEN", f'ALTER TABLE public."{table}" ENABLE ROW LEVEL SECURITY;',
                 f'GRANT SELECT, INSERT, UPDATE, DELETE ON public."{table}" TO authenticated;', "END IF;",
                 "IF had_row_security IS NOT TRUE THEN", "DROP POLICY", "CREATE POLICY", "END IF;"]
        places = [statement.index(order[0])]
        for part in order[1:]:
            places.append(statement.index(part, places[-1]))
    assert sql.count("GRANT SELECT") == 3 and not re.search(r"^(GRANT|CREATE POLICY)", sql, re.M)


def test_a_table_that_gets_an_owner_loses_the_shared_policy(tmp_path):
    """PostgreSQL allows what any policy allows: a read policy left from an earlier file would show every row."""
    sql = _sql(_notes(), tmp_path)

    dropped = re.findall(r'^        DROP POLICY "\w+_select_shared" ON public\."(\w+)";$', sql, re.M)
    assert sorted(dropped) == ["note", "user"]


@pytest.mark.parametrize("options, expected", [
    ({}, ["('user', 'user', 'id')", "('note', 'note', 'user_id')", "('category', 'category', NULL)"]),
    ({"user_root": None}, [f"('{table}', '{table}', NULL)" for table in ("user", "note", "category")]),
], ids=["with-user-class", "user-root-none"])
def test_the_file_checks_its_tables_before_the_first_change(options, expected, tmp_path):
    sql = _sql(_notes(), tmp_path, **options)

    check = sql[:sql.index("RAISE EXCEPTION")]
    assert not re.search(r"^\s*(CREATE|ALTER|DROP|GRANT)\b", check, re.M)
    assert sorted(re.findall(r"^        (\('.*\)),?$", check, re.M)) == sorted(expected)


@pytest.mark.parametrize("length", [49, 50, 55, 62, 80])
def test_the_policies_of_a_long_name_keep_different_names(length, tmp_path):
    """PostgreSQL keeps 63 bytes of a name."""
    user, note = _class("User"), _class("Щ" * (length // 2) + "n" * (length % 2))
    sql = _sql(DomainModel("Long", types={user, note}, associations={
        _association("has", ("owner", user, ONE), ("notes", note, MANY))}), tmp_path)

    names = set(re.findall(r'POLICY (?:IF EXISTS )?"([^"]*)" ON public\."[щn]+"', sql))
    assert {name[name.index("_"):] for name in names} == {
        "_select_own", "_insert_own", "_update_own", "_delete_own", "_select_shared"}
    assert all(len(name.encode()) <= 63 for name in names)


@pytest.mark.parametrize("name, quote", [("a$$b", "$BESSER$"), ("a$BESSER$b", "$BESSER0$"),
                                         ("$BESSER$BESSER0$", "$BESSER1$")])
def test_no_name_ends_a_block(name, quote, tmp_path):
    """A file with ``$$`` in an enumeration or in the user class did not run."""
    kind = Enumeration("Kind" + name, literals={EnumerationLiteral(name)})
    user = Class("User" + name, attributes={Property(name, StringType, is_id=True), Property("kind", kind)})

    sql = _sql(DomainModel("Odd", types={user, kind}), tmp_path, user_root=user.name)

    assert name in sql and name.lower() in sql
    assert re.findall(r"(?:DO|AS|^END|NULL; END|^) ?(\$\w*\$)(?: BEGIN|;)?$", sql, re.M) == [quote] * 10
    assert sql.count(quote) == 10


@pytest.mark.parametrize("model, options", [(_library, {}), (_notes, {"user_root": None}), (_notes, {"user_root": ""})])
def test_a_model_without_a_user_class_is_reported_once_and_in_the_file(model, options, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        sql = _sql(model(), tmp_path, **options)

    (record,) = caplog.records
    assert record.getMessage().startswith(NO_USER_CLASS)
    assert f"-- {record.getMessage()}\n" in sql.split("CREATE TABLE")[0]


def test_a_model_with_a_user_class_gives_no_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        sql = _sql(_notes(), tmp_path)

    assert not caplog.records and NO_USER_CLASS not in sql


def test_a_second_table_of_the_same_name_is_left_out_and_reported(tmp_path, caplog):
    """``CREATE TABLE IF NOT EXISTS`` skipped it without a word."""
    author, book = _class("Author"), _class("Book")
    model = DomainModel("Library", types={author, book}, associations={
        _association("book", ("authors", author, MANY), ("books", book, MANY))})
    with caplog.at_level(logging.WARNING):
        sql = _sql(model, tmp_path, user_root="Author")

    assert set(_statements(sql)) == {"author", "book"} and '"authors_id"' not in sql
    (record,) = caplog.records
    assert record.getMessage() == ("'book' has no table of its own: the table of 'Book' has the same name. "
                                   "Rename one of them.")
    assert f"-- {record.getMessage()}\n" in sql.split("CREATE TABLE")[0]
