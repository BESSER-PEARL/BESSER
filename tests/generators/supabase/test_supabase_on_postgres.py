"""The generated file on a real PostgreSQL: what it leaves open and closed in a database that exists.

The roles, ``auth.users`` and ``auth.uid()`` of Supabase are stand-ins. The tests need the programs of a PostgreSQL
server (``initdb``, ``postgres``, ``psql``), which the runners of CI have, and skip without them.
"""
import glob
import os
import re
import shutil
import subprocess
import tempfile
from itertools import count

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DomainModel, Enumeration,
    EnumerationLiteral, IntegerType, Multiplicity, Property, StringType, TimeDeltaType, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.supabase import SupabaseGenerator

ONE, MANY = Multiplicity(1, 1), Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)
ANN, BOB = "aaaaaaaa-0000-4000-8000-000000000001", "bbbbbbbb-0000-4000-8000-000000000002"
STOPPED = "The tables below exist and do not fit this file"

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
        """The errors and warnings of ``sql``, run like ``psql -f``: each statement on its own, going on after an error.
        A server that cannot be reached is an error too."""
        done = subprocess.run([*self.command, *options, "-f", "-"], input=sql, capture_output=True, text=True,
                              encoding="utf-8", timeout=60)
        return done.stderr if done.returncode or re.search("ERROR|WARNING", done.stderr) else ""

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


def test_a_server_that_cannot_be_reached_is_an_error(tmp_path):
    assert _Database(str(tmp_path), "postgres").run("SELECT 1")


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
    # everybody may read the notes, as in a blog: nothing to decide
    "DROP POLICY note_select_own ON note; CREATE POLICY everyone_reads ON note FOR SELECT USING (true)",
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


def test_access_to_the_schema_is_given_to_an_empty_one(empty, tmp_path):
    """Without it no table can be reached, whatever its grants are."""
    take = "REVOKE USAGE ON SCHEMA public FROM PUBLIC, authenticated;"
    assert not empty.run(take + _file(_notes(), tmp_path))
    assert empty.ann("SELECT count(*) FROM public.category") == "0"

    assert "GRANT USAGE ON SCHEMA public TO authenticated;" in empty.run(take + _file(_notes(), tmp_path))
    assert "permission denied for schema" in empty.ann("SELECT count(*) FROM public.category")


@pytest.mark.parametrize("by_hand, reached", [
    ("", True),
    ("REVOKE USAGE ON SCHEMA public FROM authenticated", False),
    ("GRANT USAGE ON SCHEMA public TO anon", False),  # like one that was revoked: the file says what to run
])
def test_access_to_a_schema_that_was_made_again(by_hand, reached, empty, tmp_path):
    """It has no privileges at all until somebody gives or revokes one. A table of one's own is in it."""
    assert not empty.run(f"DROP SCHEMA public CASCADE; CREATE SCHEMA public; CREATE TABLE mine (id int); {by_hand}")

    message = empty.run(_file(_notes(), tmp_path))

    assert "ERROR" not in message
    assert ("GRANT USAGE ON SCHEMA public TO authenticated;" in message) is not reached
    answer = empty.ann("SELECT count(*) FROM public.category")
    assert answer == "0" if reached else "permission denied for schema" in answer


def test_a_file_that_stops_leaves_no_new_table_open(notes, tmp_path):
    """Row level security came at the end of the file: after an error before it a new table had grants and nothing else.

    A view has the name of a table, which stops the file there. Ape is before it, Zebra after it.
    """
    assert not notes.run("DROP TABLE category; CREATE VIEW category AS SELECT 1 AS id")
    file = _file(_notes(others=["Zebra", "Ape"]), tmp_path)

    for options, created in ((["-v", "ON_ERROR_STOP=1"], "1"), ([], "2")):
        assert "ERROR" in notes.run(file, *options)
        assert notes.ask("SELECT count(*) FROM pg_tables WHERE tablename IN ('ape', 'zebra')") == created
        assert notes.ask("SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND NOT rowsecurity") == "0"


def test_a_table_without_its_owner_is_closed_when_the_rest_of_the_file_runs(notes, tmp_path):
    """``psql`` goes on after the message."""
    assert not notes.run(AS_9_0)

    assert STOPPED in notes.run(_file(_notes(owned_category=True), tmp_path))

    assert notes.ask("SELECT rowsecurity FROM pg_tables WHERE tablename = 'category'") == "t"
    assert notes.ann("SELECT count(*) FROM category") == "0"


def test_every_statement_leaves_its_tables_closed(empty, tmp_path):
    """The same for a stop after any statement, on an empty database."""
    open_table = ("SELECT count(*) FROM pg_tables WHERE schemaname = 'public' AND (NOT rowsecurity OR NOT EXISTS "
                  "(SELECT 1 FROM pg_policies WHERE pg_policies.tablename = pg_tables.tablename));")

    checked = _file(_notes(), tmp_path).replace("END $BESSER$;", f"END $BESSER$;\n{open_table}")

    done = subprocess.run([*empty.command, "-f", "-"], input=checked, capture_output=True, text=True, timeout=60)
    assert done.stdout.split() == ["0"] * 6  # the check, three tables, and the shared policy of two


FOUR_GONE = "".join(f"DROP POLICY note_{name}_own ON note;" for name in ("select", "insert", "update", "delete"))
SHARED_GONE = "DROP POLICY category_select_shared ON category;"


def _choices(message, table):
    """What the message prints for ``table`` to run, one line for each choice."""
    (part,) = [part for part in message.split("\n\n")[1:] if part.startswith(f"{table}: ")]
    return re.findall(r"^\w+ POLICY .*;$", part, re.M)


def _reach(database, table, user=ANN):
    """How many rows a signed-in user reads, changes and deletes. ``BEGIN`` without an end undoes it."""
    return [database.ask(f"BEGIN; WITH done AS ({command}) SELECT count(*) FROM done", "authenticated", user)
            for command in (f"SELECT 1 FROM {table}", f"UPDATE {table} SET title = title RETURNING 1",
                            f"DELETE FROM {table} RETURNING 1")]


@pytest.mark.parametrize("by_hand, table", [
    (SHARED_GONE, "category"),
    (SHARED_GONE + "REVOKE INSERT, UPDATE, DELETE ON category FROM authenticated; "
     "CREATE POLICY mine ON category TO authenticated USING (true)", "category"),
    ("DROP POLICY note_select_own ON note", "note"),
    (FOUR_GONE + "CREATE POLICY mine ON note TO authenticated USING (true)", "note"),
    (FOUR_GONE + "CREATE POLICY note_own ON note USING (true)", "note"),
    (FOUR_GONE + "CREATE POLICY mine ON note FOR UPDATE USING (auth.uid() IS NOT NULL)", "note"),
], ids=["shared", "shared-own-policy", "of-users", "of-users-open", "of-users-open-by-note_own", "of-users-open-update"])
def test_each_statement_of_the_message_does_what_it_says(by_hand, table, notes, tmp_path):
    """PostgreSQL allows what any policy allows: a policy for one's own rows limits nobody next to an open one."""
    assert not notes.run(by_hand)
    before, reach, file = notes.rights(), _reach(notes, table), _file(_notes(), tmp_path)

    message = notes.run(file)
    assert STOPPED in message
    assert notes.rights() == before
    access_of_the_file, no_access = _choices(message, table)

    assert not notes.run(no_access)
    decided = notes.rights()
    assert not notes.run(file)
    assert notes.rights() == decided and _reach(notes, table) == reach

    assert not notes.run(f"DROP POLICY {table}_select_none ON {table}; {access_of_the_file}")
    decided = notes.rights()
    assert not notes.run(file)
    assert notes.rights() == decided
    if table == "category":
        assert notes.ann("SELECT count(*) FROM category") == "2"
        assert not notes.ann("UPDATE category SET title = 'mine' RETURNING 1").startswith("1")
    else:
        assert _reach(notes, "note") == _reach(notes, "note", BOB) == ["1", "1", "1"]
        assert notes.ask("SELECT count(*) FROM note", "anon") == "0"
        assert "row-level security" in notes.ann(f"INSERT INTO note (title, user_id) VALUES ('new', '{BOB}')")
        assert notes.ann("UPDATE note SET title = 'mine'") == ""
        assert notes.ask("SELECT title FROM note ORDER BY title") == "bob\nmine"


def test_the_message_names_every_table(notes, tmp_path):
    assert not notes.run("DROP POLICY note_select_own ON note;" + SHARED_GONE)

    message = notes.run(_file(_notes(), tmp_path))

    assert "note: to let each user" in message and "category: to let every signed-in user" in message


def test_a_restrictive_policy_with_the_name_of_the_shared_one_stays(notes, tmp_path):
    assert not notes.run("CREATE POLICY note_select_shared ON note AS RESTRICTIVE FOR SELECT USING (title <> 'ann')")

    assert not notes.run(_file(_notes(), tmp_path))

    assert notes.ann("SELECT count(*) FROM note") == "0"


def test_a_restrictive_policy_is_no_policy_for_reading(notes, tmp_path):
    """It limits what others allow: here every signed-in user still reads every row."""
    assert not notes.run("DROP POLICY note_select_own ON note; CREATE POLICY everyone ON note USING (true); "
                         "CREATE POLICY titled ON note AS RESTRICTIVE USING (title <> '')")

    assert STOPPED in notes.run(_file(_notes(), tmp_path), "-v", "ON_ERROR_STOP=1")


@pytest.mark.parametrize("user_root", [None, "Member"])
def test_a_table_of_users_is_not_shared(user_root, notes, tmp_path):
    """The user class was renamed, or ``user_root`` left out. The message has no statement that opens the rows."""
    before = notes.rights()

    message = notes.run(_file(_notes(), tmp_path, user_root=user_root))

    assert notes.rights() == before
    assert message.count("the rows may belong to users") == 2
    for table, name in (("note", "note"), ("user", '"user"')):
        assert _choices(message, table) == [
            f"CREATE POLICY {table}_select_none ON public.{name} FOR SELECT TO authenticated USING (false);"]


@pytest.mark.parametrize("condition", ["auth.uid() IS NOT NULL", f"auth.uid() = '{ANN}'"],
                         ids=["signed-in", "one-user"])
def test_a_shared_table_with_a_policy_that_asks_who_is_signed_in(condition, notes, tmp_path):
    """The message said that its rows belong to users, and had nothing to go on with."""
    assert not notes.run(SHARED_GONE + f"CREATE POLICY mine ON category TO authenticated USING ({condition})")
    reach, file = _reach(notes, "category"), _file(_notes(), tmp_path)

    message = notes.run(file)
    assert "category: a policy asks who is signed in, so the rows may belong to users." in message
    (no_access,) = _choices(message, "category")
    assert not notes.run(no_access)

    assert not notes.run(file)
    assert _reach(notes, "category") == reach


OWNER = ('ALTER TABLE category ADD user_id uuid REFERENCES "user"; '
         f"UPDATE category SET user_id = CASE title WHEN 'one' THEN '{ANN}' ELSE '{BOB}' END::uuid;")


@pytest.mark.parametrize("by_hand", [
    "", AS_9_0, "CREATE POLICY category_all ON category TO authenticated USING (true)",
], ids=["shared", "version-9-0", "own-policy"])
def test_a_shared_table_that_gets_an_owner(by_hand, notes, tmp_path):
    """The statement of the message, or the file itself, failed: column "user_id" does not exist."""
    assert not notes.run(by_hand)
    before, file = notes.rights(), _file(_notes(owned_category=True), tmp_path)

    message = notes.run(file, "-v", "ON_ERROR_STOP=1")
    assert "category: in this file each row belongs to a user, and the table has no column user_id" in message
    assert not _choices(message, "category") and "does not exist" not in message
    assert notes.rights() == before

    assert not notes.run(OWNER)
    message = notes.run(file, "-v", "ON_ERROR_STOP=1")
    if by_hand == AS_9_0:  # without row level security it gets the policies of the file
        assert not message
    else:
        assert not notes.run(_choices(message, "category")[0])
        assert not notes.run(file)

    assert _reach(notes, "category") == ["1", "1", "1"]
    assert notes.ann("SELECT title FROM category") == "one"


def test_a_shared_table_that_belongs_to_users_now_is_closed(notes, tmp_path):
    """Shared before, and the policy for its new owner is there: the read policy of the older file has to go."""
    assert not notes.run(
        OWNER + "CREATE POLICY category_own ON category TO authenticated USING ((SELECT auth.uid()) = user_id)")

    assert not notes.run(_file(_notes(owned_category=True), tmp_path))

    assert notes.ann("SELECT title FROM category") == "one"


def test_a_class_and_an_association_of_one_name(empty, tmp_path):
    """The table of the class has an owner. The second run took it for the junction table, which has none."""
    model = _notes(others=["Ape", "Zebra"])
    ape, zebra = model.get_class_by_name("Ape"), model.get_class_by_name("Zebra")
    model.associations = {*model.associations, _association("note", ("apes", ape, MANY), ("zebras", zebra, MANY))}
    file = _file(model, tmp_path)

    assert not empty.run(file)
    assert not empty.run(file)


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


@pytest.mark.parametrize("name", ["a$$b", "a$BESSER$b", "$BESSER$$BESSER0$"])
def test_no_name_ends_a_block(name, empty, tmp_path):
    """A file with ``$$`` in an enumeration, a literal or the user class did not run."""
    kind = Enumeration("E" + name, literals={EnumerationLiteral(name), EnumerationLiteral("other")})
    user = Class("U" + name, attributes={Property(name, StringType, is_id=True), Property("kind", kind)})
    note = Class("N" + name, attributes={Property(name, StringType)})
    model = DomainModel("Odd", types={kind, user, note}, associations={
        _association("A" + name, ("o" + name, user, MANY), ("n" + name, note, MANY))})

    assert not empty.run(_file(model, tmp_path, user_root=user.name))

    assert empty.ask("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'") == "3"
    assert empty.ask("SELECT enumlabel FROM pg_enum WHERE enumlabel <> 'other'") == name
    assert not empty.run(f"INSERT INTO auth.users VALUES ('{ANN}')")


def _shop():
    """User 1 -- * Folder -- 0..1 Cover, a Folder of an optional Kind, a required Shelf and with Memos as its parts."""
    stage = Enumeration("Stage", {EnumerationLiteral("fresh"), EnumerationLiteral("old")})
    user, folder, cover, kind, shelf, memo = map(_class, ("User", "Folder", "Cover", "Kind", "Shelf", "Memo"))
    folder.attributes |= {
        Property("ref", StringType, is_external_id=True), Property("stage", stage, default_value="old"),
        Property("copies", IntegerType, default_value=2, min_value=1, max_value=5),
        Property("note", StringType, default_value="it's\n$BESSER$ \\"), Property("open", BooleanType, default_value=True),
        Property("due", DateTimeType, default_value="2024-01-31T08:30"),
        Property("lasts", TimeDeltaType, default_value="1 day, 2:30:00")}
    user.attributes |= {Property("level", IntegerType, default_value=3, min_value=1),
                        Property("email", StringType, is_external_id=True)}
    whole = Property("folder", folder, multiplicity=ONE, is_composite=True)
    return DomainModel("Shop", types={stage, user, folder, cover, kind, shelf, memo}, associations={
        _association("has", ("owner", user, ONE), ("folders", folder, MANY)),
        _association("shows", ("folder", folder, ONE), ("cover", cover, Multiplicity(0, 1))),
        _association("is", ("kind", kind, Multiplicity(0, 1)), ("folders", folder, MANY)),
        _association("stands", ("shelf", shelf, ONE), ("folders", folder, MANY)),
        BinaryAssociation("holds", {whole, Property("memos", memo, multiplicity=MANY)})})


@pytest.fixture
def shop(empty, tmp_path):
    """The database of ``_shop``: a folder of Ann with a cover and a memo, on her shelf and of her kind."""
    assert not empty.run(_file(_shop(), tmp_path) + f"""
        INSERT INTO auth.users VALUES ('{ANN}'), ('{BOB}');
        INSERT INTO kind (title, user_id) VALUES ('toys', '{ANN}');
        INSERT INTO shelf (title, user_id) VALUES ('top', '{ANN}'), ('low', '{BOB}');
        INSERT INTO folder (title, ref, user_id, kind_id, shelf_id)
            SELECT 'one', 'r1', '{ANN}', kind.id, shelf.id FROM kind, shelf WHERE shelf.title = 'top';
        INSERT INTO cover (title, user_id, folder_id) SELECT 'red', '{ANN}', id FROM folder;
        INSERT INTO memo (title, user_id, folder_id) SELECT 'hi', '{ANN}', id FROM folder;""")
    return empty


def test_a_row_gets_the_defaults_of_the_model(shop):
    assert shop.ask("SELECT stage, copies, open, due AT TIME ZONE 'UTC', lasts, note FROM folder") == (
        "old|2|t|2024-01-31 08:30:00|1 day 02:30:00|it's\n$BESSER$ \\")
    assert shop.ask('SELECT DISTINCT level, email IS NULL FROM "user"') == "3|t"  # the trigger inserts the key alone


def test_a_row_that_breaks_the_model_is_refused(shop):
    new = "INSERT INTO folder (title, user_id, shelf_id, ref, copies) SELECT 'new', '{0}', id, '{1}', {2} FROM shelf "
    assert "violates check constraint" in shop.ann(new.format(ANN, "r2", 6) + "WHERE title = 'top'")
    assert "violates unique constraint" in shop.ann(new.format(ANN, "r1", 1) + "WHERE title = 'top'")
    bobs = new.format(BOB, "r1", 1) + "WHERE title = 'low' RETURNING ref"
    assert shop.ask(bobs, "authenticated", BOB) == "r1"
    assert "violates unique constraint" in shop.ask(bobs, "authenticated", BOB)
    assert "violates unique constraint" in shop.ask(
        f"INSERT INTO cover (title, user_id, folder_id) SELECT 'blue', '{ANN}', id FROM folder")


def test_deleting_a_record_deletes_only_its_parts(shop):
    assert shop.ann("DELETE FROM kind; SELECT title, kind_id IS NULL FROM folder") == "one|t"
    assert "violates foreign key constraint" in shop.ann("DELETE FROM shelf")
    assert "violates foreign key constraint" in shop.ann("DELETE FROM folder")  # the cover needs it
    assert shop.ann("DELETE FROM cover; DELETE FROM folder; SELECT count(*) FROM memo") == "0"


def test_deleting_an_account_deletes_its_records(shop):
    """No record that refers to another one of the same user stands in the way."""
    assert not shop.run(f"DELETE FROM auth.users WHERE id = '{ANN}'")
    assert [shop.ask(f"SELECT count(*) FROM {table}") for table in ("kind", "shelf", "folder", "cover", "memo")] == [
        "0", "1", "0", "0", "0"]


OPTIONAL, SOME = Multiplicity(0, 1), Multiplicity(1, UNLIMITED_MAX_MULTIPLICITY)
USERS = f"INSERT INTO auth.users VALUES ('{ANN}'), ('{BOB}');"


def _columns(database, table):
    """The columns of the table, with ``!`` after each that needs a value."""
    return set(database.ask("SELECT column_name || CASE is_nullable WHEN 'NO' THEN '!' ELSE '' END "
                            f"FROM information_schema.columns WHERE table_name = '{table}' AND table_schema = 'public'"
                            ).split())


def test_a_second_link_to_the_user_has_its_column(empty, tmp_path):
    """The author was stored, and the reviewer and the manager of a user were in no column and no message."""
    user, task = _class("User"), _class("Task")
    model = DomainModel("Work", types={user, task}, associations={
        _association("writes", ("author", user, ONE), ("tasks", task, MANY)),
        _association("reviews", ("reviewer", user, OPTIONAL), ("to_review", task, MANY)),
        _association("approves", ("approver", user, ONE), ("approved", task, MANY)),
        _association("manages", ("manager", user, OPTIONAL), ("team", user, MANY))})
    assert not empty.run(_file(model, tmp_path) + USERS)

    # of two required links the first by name is the owner
    assert _columns(empty, "task") == {"id!", "title!", "user_id!", "author_id!", "reviewer_id"}
    assert _columns(empty, "user") == {"id!", "title", "manager_id"}
    assert empty.ann(f"INSERT INTO task (title, user_id, author_id, reviewer_id) VALUES ('a', '{ANN}', '{BOB}', '{BOB}') "
                     "RETURNING title") == "a"
    assert empty.ann(f"UPDATE \"user\" SET manager_id = '{BOB}' RETURNING 1") == "1"
    empty.ask(f"DELETE FROM auth.users WHERE id = '{BOB}'")
    assert empty.ask('SELECT count(*), count(manager_id) FROM "user"') == "1|0"


def _company():
    department, employee = _class("Department"), _class("Employee")
    return DomainModel("Company", types={department, employee}, associations={
        _association("works", ("department", department, ONE), ("staff", employee, SOME)),
        _association("heads", ("headed", department, OPTIONAL), ("head", employee, ONE))})


def test_two_tables_that_need_each_other_take_a_first_record(empty, tmp_path):
    """The department needed its head, who needed the department: neither could be stored."""
    for _ in range(2):  # the file runs again
        assert not empty.run(_file(_company(), tmp_path))

    needed = {column for table in ("department", "employee") for column in _columns(empty, table)
              if column in ("department_id!", "head_id!")}
    assert len(needed) == 1
    first, second, link = (("employee", "department", "head_id") if needed == {"head_id!"}
                           else ("department", "employee", "department_id"))
    key = empty.ask(f"INSERT INTO {first} (title) VALUES ('a') RETURNING id")
    assert empty.ask(f"INSERT INTO {second} (title, {link}) VALUES ('b', '{key}') RETURNING title") == "b"
    assert "null value" in empty.ask(f"INSERT INTO {second} (title) VALUES ('b')")


def test_a_link_to_an_association_class_is_reported_and_the_file_runs(empty, tmp_path, caplog):
    """The whole file stopped at a table that does not exist."""
    order, product, discount = _class("Order"), _class("Product"), _class("Discount")
    base = _association("orders_products", ("orders", order, MANY), ("products", product, MANY))
    line = AssociationClass("OrderLine", {Property("amount", IntegerType)}, base)
    model = DomainModel("Shop", types={order, product, discount, line}, associations={
        base, _association("lowers", ("line", line, ONE), ("discounts", discount, MANY)),
        _association("tags", ("lines", line, MANY), ("tags", discount, MANY))})

    assert not empty.run(_file(model, tmp_path), "-1", "-v", "ON_ERROR_STOP=1")

    assert set(empty.ask("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").split()) == {
        "discount", "order", "product", "orders_products"}
    assert "'OrderLine' has no table" in caplog.text and "links to Discount" in caplog.text


@pytest.fixture
def bills(empty, tmp_path):
    """Each user has customers and invoices; an invoice names its customer, and who else sees it."""
    user, customer, invoice = _class("User"), _class("Customer"), _class("Invoice")
    model = DomainModel("Bills", types={user, customer, invoice}, associations={
        _association("owns", ("owner", user, ONE), ("customers", customer, MANY)),
        _association("writes", ("writer", user, ONE), ("invoices", invoice, MANY)),
        _association("bills", ("customer", customer, ONE), ("bills", invoice, MANY)),
        _association("shares", ("seen_by", customer, MANY), ("seen", invoice, MANY))})
    assert not empty.run(_file(model, tmp_path) + USERS + f"""
INSERT INTO customer (id, title, user_id) VALUES ('{ANN}', 'of ann', '{ANN}'), ('{BOB}', 'of bob', '{BOB}');""")
    return empty


def test_a_record_links_only_records_its_user_can_read(bills):
    """It was stored at the customer of somebody else, who could not delete that customer any more."""
    add = "INSERT INTO invoice (title, user_id, customer_id) VALUES ('{0}', '%s', '{1}')" % ANN
    refused = "invoice.customer_id refers to a row of customer that you cannot read"

    assert refused in bills.ann(add.format("a", BOB))
    assert bills.ann(add.format("a", ANN) + " RETURNING title") == "a"
    assert refused in bills.ann(f"UPDATE invoice SET customer_id = '{BOB}'")

    link = f"INSERT INTO shares (seen_by_id, seen_id, user_id) SELECT '{{0}}', id, '{ANN}' FROM invoice RETURNING 1"
    assert "shares.seen_by_id refers to a row of customer that you cannot read" in bills.ann(link.format(BOB))
    assert bills.ann(link.format(ANN)) == "1"
    assert bills.ask("DELETE FROM customer RETURNING title", "authenticated", BOB) == "of bob"


def test_a_link_from_before_stays_when_the_record_is_changed(bills):
    """The service role stores what it wants, and the user can still edit the record."""
    assert bills.ask("INSERT INTO invoice (title, user_id, customer_id) "
                     f"VALUES ('a', '{ANN}', '{BOB}') RETURNING title", "service_role") == "a"
    assert bills.ann("UPDATE invoice SET title = 'b' RETURNING title") == "b"


def test_an_attribute_named_like_the_column_of_a_link_keeps_both(empty, tmp_path):
    """The foreign key was left out without a word."""
    customer = _class("Customer")
    invoice = Class("Invoice", {Property("customer_id", StringType), Property("customer_id_fk", StringType)})
    model = DomainModel("Bills", types={customer, invoice}, associations={
        _association("bills", ("customer", customer, ONE), ("invoices", invoice, MANY))})

    assert not empty.run(_file(model, tmp_path))

    assert _columns(empty, "invoice") == {"id!", "customer_id!", "customer_id_fk!", "customer_id_fk_fk!"}
    assert empty.ask("SELECT count(*) FROM pg_constraint WHERE contype = 'f'") == "1"


def test_a_literal_added_to_the_model_can_be_stored(empty, tmp_path):
    """The file ran without an error, and the type kept its first literals."""
    def books(*names):
        genre = Enumeration("Genre", {EnumerationLiteral(name) for name in names})
        return DomainModel("Books", types={genre, Class("Book", {Property("genre", genre)})})

    assert not empty.run(_file(books("NOVEL", "it's"), tmp_path))
    assert not empty.run(_file(books("COMIC", "NOVEL", "it's", "ZINE"), tmp_path), "-1", "-v", "ON_ERROR_STOP=1")

    for name in ("COMIC", "ZINE", "it''s"):
        assert empty.ask(f"INSERT INTO book (genre) VALUES ('{name}') RETURNING 1") == "1"
