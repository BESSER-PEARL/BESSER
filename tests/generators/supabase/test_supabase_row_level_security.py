"""Every table has row level security and a policy of its own.

Only the class named "User" and what is linked to it had them. Supabase serves every table of ``public`` through its
API, so any signed-in user could read, change and delete the rows of all the others. A model without a class named
"User" (``Author`` and ``Book``) had 2 tables, 0 with row level security, and no warning.
"""
import logging
import re
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType, UNLIMITED_MAX_MULTIPLICITY,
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


def _checks(table):
    """The conditions that stop the file before ``table``, an SQL expression, can be read by every signed-in user."""
    return f'''IF EXISTS (SELECT 1 FROM pg_policies
               WHERE schemaname = 'public' AND tablename = {table}::name AND qual IS DISTINCT FROM 'true'
                 AND policyname IN (({table} || '_select_own')::name, ({table} || '_insert_own')::name,
                                    ({table} || '_update_own')::name, ({table} || '_delete_own')::name)) THEN''', \
        f'''IF current_setting('besser.shared_tables_checked', true) IS DISTINCT FROM 'yes'
       AND EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = {table}::name AND rowsecurity)
       AND NOT EXISTS (SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = {table}::name
                         AND policyname = ({table} || '_select_shared')::name) THEN'''


def _shared_policy(table):
    return f'''    -- a read policy that was narrowed by hand stays as it is
    IF NOT EXISTS (SELECT 1 FROM pg_policies
                   WHERE schemaname = 'public' AND tablename = '{table}'::name
                     AND policyname = '{table}_select_shared'::name
                     AND (qual IS DISTINCT FROM 'true' OR NOT roles && '{{authenticated,public}}')) THEN
        DROP POLICY IF EXISTS "{table}_select_shared" ON public."{table}";
        CREATE POLICY "{table}_select_shared" ON public."{table}"
            AS PERMISSIVE FOR SELECT
            TO authenticated
            USING (true);
    END IF;
END $SHARED$;

ALTER TABLE public."{table}" ENABLE ROW LEVEL SECURITY;
'''


def _shared_blocks(sql):
    """The block of each shared table: its checks, then its policy."""
    return re.findall(r"^DO \$SHARED\$ BEGIN\n(.*?)^END \$SHARED\$;", sql, re.S | re.M)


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
    assert len(re.findall(r"^ *CREATE POLICY", sql, re.M)) == 3


def test_a_table_linked_to_no_user_is_read_only_and_the_others_keep_their_policies(tmp_path):
    sql = _sql(_notes(), tmp_path)

    assert _own_policies("user", "id") in sql and _own_policies("note", "user_id") in sql
    assert _shared_policy("category") in sql
    assert len(re.findall(r"^ *CREATE POLICY", sql, re.M)) == 4 + 4 + 1


def test_a_table_that_gets_an_owner_loses_the_shared_policy(tmp_path):
    """PostgreSQL allows what any policy allows: a read policy left from an earlier file would show every row."""
    sql = _sql(_notes(), tmp_path)

    for table in ("user", "note"):
        drop = f'DROP POLICY IF EXISTS "{table}_select_shared" ON public."{table}";'
        assert sql.index(drop) < sql.index(f'CREATE POLICY "{table}_select_own"')


@pytest.mark.parametrize("options, shared", [({}, ["category"]), ({"user_root": None}, ["category", "note", "user"])],
                         ids=["with-user-class", "user-root-none"])
def test_the_file_checks_its_shared_tables_before_the_first_change(options, shared, tmp_path):
    """The new file opened a table that was closed by hand: row level security on, and no policy for reading.

    On PostgreSQL 16 a signed-in user read 0 rows before the file and 1 after it. For a table that had an owner, a
    mandatory link to the user class stopped the file first, with 'column "owner_id" contains null values'.
    """
    sql = _sql(_notes(), tmp_path, **options)
    start, end = sql.index("SET besser.shared_tables_checked = 'no';"), sql.index("    SET besser.shared_tables_checked = 'yes';")
    check = sql[start:end]

    changes = [found.start() for found in re.finditer(r"^\s*(CREATE|ALTER|DROP|GRANT)\b", sql, re.M)]
    assert end < min(changes)
    assert sorted(re.findall(r"^        '(\w+)',?$", check, re.M)) == shared
    own, closed = (textwrap.indent(condition, "    ").lstrip() for condition in _checks("shared"))
    assert check.index(own) < check.index("RAISE EXCEPTION 'The rows of table") < check.index(closed)
    assert check.index(closed) < check.index("RAISE EXCEPTION 'Table \"%\" is closed in this database")


def test_the_shared_policy_is_only_created_after_the_same_checks(tmp_path):
    """A database made with 9.0 has the rows of each user in "user"; without user_root the new file opened them all.

    On PostgreSQL 16 a signed-in user read 2 rows of "user" instead of 1. The policy is in the block that stops, so it
    is not created either when the client goes on after an error.
    """
    sql = _sql(_notes(), tmp_path, user_root=None)

    blocks = _shared_blocks(sql)
    assert sorted(re.findall(r"RAISE EXCEPTION 'The rows .*, '(\w+)';", sql)) == ["category", "note", "user"]
    assert len(blocks) == 3
    for block in blocks:
        table = re.search(r'CREATE POLICY "(\w+)_select_shared"', block).group(1)
        assert all(condition in block for condition in _checks(f"'{table}'"))
        assert block.rindex("RAISE EXCEPTION") < block.index("CREATE POLICY")
        assert block.rindex("RAISE EXCEPTION") < block.index("DROP POLICY")  # a long name: this can be "_select_own"
        # row level security comes last: before it, every table would look closed to the check
        assert sql.index(block) < sql.index(f'ALTER TABLE public."{table}" ENABLE ROW LEVEL SECURITY;')
    assert not re.search(r"^(CREATE|DROP) POLICY", sql, re.M)


def test_a_file_without_shared_tables_has_no_check(tmp_path):
    user, note = _class("User"), _class("Note")
    model = DomainModel("Private", types={user, note}, associations={
        _association("has", ("owner", user, ONE), ("notes", note, MANY))})

    sql = _sql(model, tmp_path)

    assert "$SHARED$" not in sql and "shared_tables_checked" not in sql


def test_a_table_name_cannot_end_the_check(tmp_path):
    sql = _sql(DomainModel("Odd", types={_class("It's\"$$")}), tmp_path)

    assert "tablename = 'it''s\"$$'::name" in sql  # as stored: one double quote
    assert "        'it''s\"$$'\n    ] LOOP" in sql
    assert sql.count("$SHARED$") == 4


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
