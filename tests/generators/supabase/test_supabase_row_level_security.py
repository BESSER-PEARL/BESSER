"""Every table has row level security and a policy of its own.

Only the class named "User" and what is linked to it had them. Supabase serves every table of ``public`` through its
API, so any signed-in user could read, change and delete the rows of all the others. A model without a class named
"User" (``Author`` and ``Book``) had 2 tables, 0 with row level security, and no warning.
"""
import logging
import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.supabase import SupabaseGenerator

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)
NO_USER_CLASS = "No user class in this model (see user_root)"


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


def _shared_policy(table):
    return f'''-- shared table: signed-in users can read; nobody can write through the API. Add a policy to allow it.
ALTER TABLE public."{table}" ENABLE ROW LEVEL SECURITY;

DO $SHARED$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_policies
               WHERE schemaname = 'public' AND tablename = '{table}'::name AND qual IS DISTINCT FROM 'true'
                 AND policyname IN ('{table}_select_own'::name, '{table}_insert_own'::name,
                                    '{table}_update_own'::name, '{table}_delete_own'::name)) THEN
        RAISE EXCEPTION 'The rows of table "%" belong to users in this database, but not in this file, which would let every signed-in user read them. Link the class to the user class or set user_root, or drop the four "_own" policies of the table to share it.', '{table}';
    END IF;
    DROP POLICY IF EXISTS "{table}_select_shared" ON public."{table}";
    CREATE POLICY "{table}_select_shared" ON public."{table}"
        AS PERMISSIVE FOR SELECT
        TO authenticated
        USING (true);
END $SHARED$;
'''


def _own_policies(table, column):
    """The block of a table with an owner, as version 9.0 wrote it."""
    return f'''ALTER TABLE public."{table}" ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "{table}_select_own" ON public."{table}";
CREATE POLICY "{table}_select_own" ON public."{table}"
    AS PERMISSIVE FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = "{column}");

DROP POLICY IF EXISTS "{table}_insert_own" ON public."{table}";
CREATE POLICY "{table}_insert_own" ON public."{table}"
    AS PERMISSIVE FOR INSERT
    TO authenticated
    WITH CHECK ((SELECT auth.uid()) = "{column}");

DROP POLICY IF EXISTS "{table}_update_own" ON public."{table}";
CREATE POLICY "{table}_update_own" ON public."{table}"
    AS PERMISSIVE FOR UPDATE
    TO authenticated
    USING ((SELECT auth.uid()) = "{column}")
    WITH CHECK ((SELECT auth.uid()) = "{column}");

DROP POLICY IF EXISTS "{table}_delete_own" ON public."{table}";
CREATE POLICY "{table}_delete_own" ON public."{table}"
    AS PERMISSIVE FOR DELETE
    TO authenticated
    USING ((SELECT auth.uid()) = "{column}");
'''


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

    assert all(_shared_policy(table) in sql for table in ("author", "book", "writes"))  # writes: the junction table
    assert sql.count("CREATE POLICY") == 3


def test_a_table_linked_to_no_user_is_read_only_and_the_others_keep_their_policies(tmp_path):
    sql = _sql(_notes(), tmp_path)

    assert _own_policies("user", "id") in sql and _own_policies("note", "user_id") in sql
    assert _shared_policy("category") in sql
    assert sql.count("CREATE POLICY") == 4 + 4 + 1


def test_a_table_that_gets_an_owner_loses_the_shared_policy(tmp_path):
    """PostgreSQL allows what any policy allows: a read policy left from an earlier file would show every row."""
    sql = _sql(_notes(), tmp_path)

    for table in ("user", "note"):
        drop = f'DROP POLICY IF EXISTS "{table}_select_shared" ON public."{table}";'
        assert sql.index(drop) < sql.index(f'CREATE POLICY "{table}_select_own"')


def test_the_shared_policy_is_only_created_when_the_table_has_no_owner_policies(tmp_path):
    """A database made with 9.0 has the rows of each user in "user"; without user_root the new file opened them all.

    On PostgreSQL 16 a signed-in user read 2 rows of "user" instead of 1. The policy is in the block that stops, so it
    is not created either when the client goes on after an error.
    """
    sql = _sql(_notes(), tmp_path, user_root=None)

    assert sorted(re.findall(r"RAISE EXCEPTION .*, '(\w+)';", sql)) == ["category", "note", "user"]
    for block in re.findall(r"DO \$SHARED\$ BEGIN\n(.*?)END \$SHARED\$;", sql, re.S):
        assert block.index("RAISE EXCEPTION") < block.index("CREATE POLICY")
        assert block.index("RAISE EXCEPTION") < block.index("DROP POLICY")  # a long name: this can be "_select_own"
    assert not re.search(r"^(CREATE|DROP) POLICY", sql, re.M)


def test_a_table_name_cannot_end_the_check(tmp_path):
    sql = _sql(DomainModel("Odd", types={_class("It's\"$$")}), tmp_path)

    assert "tablename = 'it''s\"$$'::name" in sql  # as stored: one double quote
    assert sql.count("$SHARED$") == 2


@pytest.mark.parametrize("model, options", [(_library, {}), (_notes, {"user_root": None})])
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
