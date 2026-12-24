"""The generated file on a real PostgreSQL: what it leaves open and closed in a database that exists.

The roles, ``auth.users`` and ``auth.uid()`` of Supabase are stand-ins. The tests need the programs of a PostgreSQL
server (``initdb``, ``postgres``, ``psql``), which the runners of CI have, and skip without them.
"""
import glob
import os
import shutil
import subprocess
import tempfile
from itertools import count

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Multiplicity, Property, StringType,
    UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.supabase import SupabaseGenerator

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)
ANN, BOB = "aaaaaaaa-0000-4000-8000-000000000001", "bbbbbbbb-0000-4000-8000-000000000002"
STOPPED = "Row level security is on for the tables below"

SUPABASE = """
CREATE ROLE anon; CREATE ROLE authenticated; CREATE ROLE service_role BYPASSRLS;
CREATE SCHEMA auth; GRANT USAGE ON SCHEMA auth TO anon, authenticated;
CREATE TABLE auth.users (id uuid PRIMARY KEY);
CREATE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql STABLE AS
    $$ SELECT nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
-- the older default privileges of Supabase: row level security alone closes a table
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO anon, authenticated, service_role;
"""
ROWS = f"""
INSERT INTO auth.users VALUES ('{ANN}'), ('{BOB}');
INSERT INTO note (title, user_id) VALUES ('ann', '{ANN}'), ('bob', '{BOB}');
INSERT INTO category (title) VALUES ('one'), ('two');
"""
# Version 9.0 had no row level security on a shared table.
AS_9_0 = "DROP POLICY category_select_shared ON category; ALTER TABLE category DISABLE ROW LEVEL SECURITY;"


def _programs():
    """The folder with the programs of a PostgreSQL server, or None. Debian has them outside of PATH."""
    found = shutil.which("initdb")
    folders = [os.path.dirname(found)] if found else sorted(glob.glob("/usr/lib/postgresql/*/bin"))
    return next((folder for folder in reversed(folders) if shutil.which("psql", path=folder)), None)


PROGRAMS = _programs()
pytestmark = pytest.mark.skipif(
    PROGRAMS is None or os.name == "nt" or os.geteuid() == 0, reason="needs a PostgreSQL server, and not to be root")


class _Database:
    def __init__(self, socket, name):
        self.command = [os.path.join(PROGRAMS, "psql"), "-X", "-q", "-A", "-t", "-h", socket, "-U", "postgres", "-d", name]

    def run(self, sql, *options):
        """The errors of ``sql``, run like ``psql -f``: each statement on its own, going on after an error."""
        done = subprocess.run([*self.command, *options, "-f", "-"], input=sql, capture_output=True, text=True,
                              encoding="utf-8", timeout=60)
        return done.stderr if "ERROR" in done.stderr else ""

    def ask(self, sql, role="postgres", user=""):
        """The rows of ``sql`` as text for ``role``, or its error."""
        done = subprocess.run([*self.command, "-c", f"SET request.jwt.claim.sub = '{user}'; SET ROLE {role}; {sql}"],
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        return done.stdout.strip() or done.stderr.strip()

    def ann(self, sql):
        return self.ask(sql, "authenticated", ANN)

    def rights(self):
        """Every grant and policy on the tables of ``public``, and whether they have row level security."""
        return self.ask("SELECT relname, relrowsecurity, relacl, (SELECT array_agg(attname || attacl::text) FROM pg_attribute "
                        "WHERE attrelid = c.oid AND attacl IS NOT NULL) FROM pg_class c WHERE relkind = 'r' AND "
                        "relnamespace = 'public'::regnamespace ORDER BY 1; "
                        "SELECT * FROM pg_policies ORDER BY tablename, policyname")


@pytest.fixture(scope="module")
def server():
    with tempfile.TemporaryDirectory() as folder:  # not tmp_path: the path of a socket has at most 103 characters
        data = os.path.join(folder, "data")
        subprocess.run([os.path.join(PROGRAMS, "initdb"), "-D", data, "-U", "postgres", "-A", "trust", "-E", "UTF8",
                        "--locale=C"], check=True, capture_output=True)
        control = [os.path.join(PROGRAMS, "pg_ctl"), "-D", data, "-w"]
        options = f"-c listen_addresses='' -c unix_socket_directories='{folder}' -c fsync=off"
        subprocess.run([*control, "-l", os.path.join(folder, "log"), "-o", options, "start"], check=True,
                       stdout=subprocess.DEVNULL)
        try:
            assert not _Database(folder, "template1").run(SUPABASE)
            yield folder
        finally:
            subprocess.run([*control, "-m", "immediate", "stop"], check=True, stdout=subprocess.DEVNULL)


_numbers = count()


@pytest.fixture
def empty(server):
    """A Supabase project without tables."""
    name = f"project{next(_numbers)}"
    assert not _Database(server, "postgres").run(f"CREATE DATABASE {name}")
    return _Database(server, name)


@pytest.fixture
def notes(empty, tmp_path):
    """The database of the notes model, with two users."""
    assert not empty.run(_file(_notes(), tmp_path) + ROWS)
    return empty


def _class(name):
    return Class(name, attributes={Property("title", StringType)})


def _association(name, first, second):
    return BinaryAssociation(name, ends={Property(end, cls, multiplicity=multiplicity)
                                         for end, cls, multiplicity in (first, second)})


def _notes(owned_category=False, others=()):
    """User 1 -- * Note, and a Category that is linked to nothing or to the user."""
    user, note, category = _class("User"), _class("Note"), _class("Category")
    associations = {_association("has", ("owner", user, ONE), ("notes", note, MANY))}
    if owned_category:
        associations.add(_association("sorts", ("sorter", user, ONE), ("categories", category, MANY)))
    return DomainModel("Notes", types={user, note, category, *map(_class, others)}, associations=associations)


def _file(model, tmp_path, **options):
    for old in tmp_path.glob("*.sql"):
        old.unlink()
    SupabaseGenerator(model, output_dir=str(tmp_path), **options).generate()
    return next(tmp_path.glob("*.sql")).read_text(encoding="utf-8")


def test_an_empty_database_gets_tables_that_work_and_the_file_runs_again(notes, tmp_path):
    before = notes.rights()

    assert not notes.run(_file(_notes(), tmp_path), "-v", "ON_ERROR_STOP=1")

    assert notes.rights() == before
    assert notes.ann("SELECT title FROM note") == "ann"
    assert notes.ann("SELECT count(*) FROM category") == "2"
    assert notes.ann(f"INSERT INTO note (title, user_id) VALUES ('new', '{ANN}') RETURNING title") == "new"
    assert "row-level security" in notes.ann(f"INSERT INTO note (title, user_id) VALUES ('new', '{BOB}')")
    assert "row-level security" in notes.ann("INSERT INTO category (title) VALUES ('new')")
    assert notes.ann("UPDATE category SET title = 'mine' RETURNING 1") == ""
    assert {notes.ask(f'SELECT count(*) FROM "{table}"', "anon") for table in ("user", "note", "category")} == {"0"}


def test_a_database_of_version_9_0_is_like_a_new_one_after_the_file(notes, tmp_path):
    new = notes.rights()
    assert not notes.run(AS_9_0)
    assert notes.ann("UPDATE category SET title = 'mine' RETURNING 1") == "1\n1"

    assert not notes.run(_file(_notes(), tmp_path))

    assert notes.rights() == new


@pytest.mark.parametrize("by_hand", [
    'REVOKE UPDATE ON "user" FROM authenticated; GRANT UPDATE (title) ON "user" TO authenticated',
    "REVOKE INSERT, UPDATE, DELETE ON note FROM authenticated",
    "REVOKE ALL ON category FROM anon, authenticated",
    "REVOKE ALL ON category FROM anon, authenticated; GRANT SELECT (id) ON category TO authenticated",
    "DROP POLICY note_delete_own ON note",
    "ALTER POLICY note_update_own ON note USING (auth.uid() = user_id AND title <> 'locked')",
    'DROP POLICY user_update_own ON "user"',
    "ALTER POLICY category_select_shared ON category USING (title = 'one')",
    "ALTER POLICY category_select_shared ON category TO service_role",
    "DROP POLICY category_select_shared ON category; "
    "CREATE POLICY category_select_shared ON category AS RESTRICTIVE FOR SELECT TO authenticated USING (true)",
])
def test_what_was_taken_away_by_hand_stays_away(by_hand, notes, tmp_path):
    """The file granted everything on every table again, and wrote the policies of a user's tables again."""
    assert not notes.run(by_hand)
    before = notes.rights()

    assert not notes.run(_file(_notes(), tmp_path))

    assert notes.rights() == before


def test_a_shared_table_of_version_9_0_closed_by_revoke_stays_closed(notes, tmp_path):
    assert not notes.run(AS_9_0 + "REVOKE ALL ON category FROM anon, authenticated;")

    assert not notes.run(_file(_notes(), tmp_path))

    assert "permission denied" in notes.ann("SELECT * FROM category")


def test_access_to_the_schema_is_only_given_to_an_empty_one(empty, tmp_path):
    """Without it no table can be reached, whatever its grants are."""
    take = "REVOKE USAGE ON SCHEMA public FROM PUBLIC, authenticated;"
    assert not empty.run(take + _file(_notes(), tmp_path))
    assert empty.ann("SELECT count(*) FROM public.category") == "0"

    assert not empty.run(take + _file(_notes(), tmp_path))
    assert "permission denied for schema" in empty.ann("SELECT count(*) FROM public.category")


def test_a_file_that_stops_leaves_no_new_table_open(notes, tmp_path):
    """Row level security came at the end of the file: after an error before it a new table had grants and nothing else.

    Category gets an owner, which stops the file: the table has no "user_id" yet. Zebra is after it.
    """
    assert not notes.run(AS_9_0)
    file = _file(_notes(owned_category=True, others=["Zebra", "Ape"]), tmp_path)

    assert 'column "user_id" does not exist' in notes.run(file, "-v", "ON_ERROR_STOP=1")
    assert notes.ask("SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND NOT rowsecurity") == "1"  # category

    assert 'column "user_id" does not exist' in notes.run(file)
    assert notes.ask("SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND NOT rowsecurity") == "0"
    assert notes.ann("SELECT count(*) FROM category") == "0"


def test_every_statement_leaves_its_tables_closed(empty, tmp_path):
    """The same for a stop after any statement, on an empty database."""
    open_table = ("SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND (NOT rowsecurity OR NOT EXISTS "
                  "(SELECT 1 FROM pg_policies WHERE pg_policies.tablename = pg_tables.tablename));")

    checked = _file(_notes(), tmp_path).replace("END $BESSER$;", f"END $BESSER$;\n{open_table}")

    done = subprocess.run([*empty.command, "-f", "-"], input=checked, capture_output=True, text=True, timeout=60)
    assert done.stdout.split() == ["0"] * 4  # the check, and three tables


@pytest.mark.parametrize("by_hand, table, sees", [
    ("DROP POLICY category_select_shared ON category", "category", "0"),
    ("DROP POLICY category_select_shared ON category; REVOKE INSERT, UPDATE, DELETE ON category FROM authenticated; "
     "CREATE POLICY mine ON category TO authenticated USING (true)", "category", "2"),
    ("DROP POLICY note_select_own ON note", "note", "0"),
], ids=["shared", "own-policy-for-all", "of-users"])
@pytest.mark.parametrize("access", ["true", "false"])
def test_the_message_for_a_closed_table_does_what_it_says(access, by_hand, table, sees, notes, tmp_path):
    """The file opened such a table for writing after "leave it as it is": it granted what had been revoked."""
    assert not notes.run(by_hand)
    before, file = notes.rights(), _file(_notes(), tmp_path)

    message = notes.run(file)
    assert STOPPED in message and message.count("CREATE POLICY") == 1
    assert notes.rights() == before

    statement = message.split("own rows: " if table == "note" else "all rows: ")[1].split(" To add no access")[0]
    if access == "false":
        statement = statement[:statement.index("USING")] + "USING (false);"
    assert not notes.run(statement)
    decided = notes.rights()
    assert not notes.run(file)

    assert notes.rights() == decided
    opened = {"category": "2", "note": "1"}[table]
    assert notes.ann(f"SELECT count(*) FROM {table}") == (opened if access == "true" else sees)
    writes = notes.ann(f"UPDATE {table} SET title = 'mine' RETURNING 1")
    assert writes != "1\n1" and (table == "note" or not writes.startswith("1"))


def test_the_message_names_every_table(notes, tmp_path):
    assert not notes.run("DROP POLICY note_select_own ON note; DROP POLICY category_select_shared ON category")

    message = notes.run(_file(_notes(), tmp_path))

    assert "note: to let each user" in message and "category: to let every signed-in user" in message


@pytest.mark.parametrize("user_root", [None, "Member"])
def test_a_table_of_users_is_not_shared(user_root, notes, tmp_path):
    """The user class was renamed, or ``user_root`` left out. The message has no statement that opens the rows."""
    before = notes.rights()

    message = notes.run(_file(_notes(), tmp_path, user_root=user_root))

    assert notes.rights() == before
    assert message.count("its rows belong to users in this database") == 2 and "CREATE POLICY" not in message


def test_a_shared_table_that_belongs_to_users_now_is_closed(notes, tmp_path):
    """Shared before, and the policy for its new owner is there: the read policy of the older file has to go."""
    assert not notes.run(
        'ALTER TABLE category ADD user_id uuid REFERENCES "user"; '
        f"UPDATE category SET user_id = CASE title WHEN 'one' THEN '{ANN}' ELSE '{BOB}' END::uuid; "
        "CREATE POLICY category_own ON category TO authenticated USING ((SELECT auth.uid()) = user_id)")

    assert not notes.run(_file(_notes(owned_category=True), tmp_path))

    assert notes.ann("SELECT title FROM category") == "one"


@pytest.mark.parametrize("name", ["K" * 54, "K" * 55, "K" * 62, "K" * 70, "Щ" * 28, "国" * 21])
def test_a_long_name_gets_all_its_policies_and_can_be_closed(name, empty, tmp_path):
    """PostgreSQL cuts a name after 63 bytes: from 55 on, a closed shared table counted as one with rows of users, and
    from 62 on the four policies of a user's table were one."""
    model = _notes(others=[name])
    owned = _class("P" + name[:-1])
    model.types = {*model.types, owned}
    model.associations = {*model.associations, _association(
        "keeps", ("keeper", model.get_class_by_name("User"), ONE), ("kept", owned, MANY))}
    file = _file(model, tmp_path)
    assert not empty.run(file)
    assert empty.ask("SELECT count(*) FROM pg_policies WHERE tablename LIKE 'p%'") == "4"

    closed = f"tablename = '{name.lower()}'::name"
    assert not empty.run(f"DO $do$ BEGIN EXECUTE (SELECT format('ALTER POLICY %I ON %I USING (false)', policyname, tablename) "
                         f"FROM pg_policies WHERE {closed}); END $do$;")
    assert not empty.run(file)

    assert empty.ask(f"SELECT qual FROM pg_policies WHERE {closed}") == "false"


@pytest.mark.parametrize("name", ["a$$b", "x$$;CREATE/**/TABLE/**/pwned();DO/**/$$BEGIN", "$BESSER$;SELECT/**/1;",
                                  "$BESSER$$BESSER0$"])
def test_no_name_ends_a_block(name, empty, tmp_path):
    """``$$`` in an enumeration, a literal or the user class ended the block, and the rest of the name was run."""
    kind = Enumeration("E" + name, literals={EnumerationLiteral(name), EnumerationLiteral("other")})
    user = Class("U" + name, attributes={Property(name, StringType, is_id=True), Property("kind", kind)})
    note = Class("N" + name, attributes={Property(name, StringType)})
    model = DomainModel("Odd", types={kind, user, note}, associations={
        _association("A" + name, ("o" + name, user, MANY), ("n" + name, note, MANY))})

    assert not empty.run(_file(model, tmp_path, user_root=user.name))

    assert empty.ask("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'") == "3"
    assert empty.ask("SELECT enumlabel FROM pg_enum WHERE enumlabel <> 'other'") == name
    assert not empty.run(f"INSERT INTO auth.users VALUES ('{ANN}')")
