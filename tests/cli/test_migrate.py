"""``besser migrate``: the rows of a generated backend's database survive a model change, or nothing changes."""

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, Constraint, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType,
    Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.cli import migrate_command
from besser.cli.main import main
from besser.cli.schema import COMMAND_KEYS
from besser.generators.sql_alchemy import SQLAlchemyGenerator

pytest.importorskip("alembic")

DATABASE = "backend/data/Shop.db"
REPO_ROOT = Path(__file__).resolve().parents[2]


def book(*attributes, name="Book"):
    return Class(name, attributes=set(attributes))


def text(name, **options):
    return Property(name, StringType, **options)


def number(name, **options):
    return Property(name, IntegerType, **options)


def link(name, one, many, to_one=(1, 1), to_many=(0, "*")):
    """An association of two (role, class) ends."""
    return BinaryAssociation(name, {Property(one[0], one[1], multiplicity=Multiplicity(*to_one)),
                                    Property(many[0], many[1], multiplicity=Multiplicity(*to_many))})


@pytest.fixture
def shop(tmp_path, monkeypatch, capsys):
    """A project folder: ``generate`` a model's tables, ``fill`` the database, ``migrate``, read ``rows``."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    class Shop:
        folder = tmp_path
        file = tmp_path / DATABASE

        def generate(self, *classes, associations=(), generalizations=(), enumerations=(), **options):
            model = DomainModel("Shop", types={*classes, *enumerations}, associations=set(associations),
                                generalizations=set(generalizations), constraints=options.pop("constraints", None))
            SQLAlchemyGenerator(model, output_dir=str(tmp_path / "backend")).generate(**options)

        def create(self):
            """Create the missing tables, as the application does when it starts."""
            self.file.parent.mkdir(exist_ok=True)
            with migrate_command._generated_code(tmp_path / "backend") as code:
                with migrate_command._sqlite_engine(self.file).connect() as connection:
                    code.Base.metadata.create_all(connection)
                    connection.commit()

        def fill(self, *statements):
            self.create()
            self.sql(*statements)

        def sql(self, *statements):
            with contextlib.closing(sqlite3.connect(self.file)) as connection:
                rows = [connection.execute(statement).fetchall() for statement in statements]
                connection.commit()
            return rows[-1]

        def migrate(self, *arguments):
            capsys.readouterr()
            code = main(["migrate", "backend", *arguments, "--json"])
            out, _ = capsys.readouterr()
            result = json.loads(out)
            assert result["exit_code"] == code
            return result

        def hash(self):
            return hashlib.sha256(self.file.read_bytes()).hexdigest()

        def assert_untouched(self, before):
            assert self.hash() == before
            assert [path.name for path in self.file.parent.iterdir()] == ["Shop.db"]

    return Shop()


CLIENT = textwrap.dedent("""
    import json, sys
    from fastapi.testclient import TestClient
    from main_api import app
    with TestClient(app) as client:
        for method, path, body in json.load(sys.stdin):
            answer = client.request(method, path, json=body)
            assert answer.status_code == 200, (method, path, answer.text)
            print(json.dumps(answer.json()))
""")


def test_the_next_start_keeps_the_values_after_a_rename_by_command(tmp_path, besser):
    """Without 'besser migrate': classes, attributes and the ends of links, as the command's own hints propose them."""
    pytest.importorskip("fastapi.testclient")

    def start(*wanted):
        run = subprocess.run([sys.executable, "-c", CLIENT], input=json.dumps(wanted), cwd=tmp_path / "backend",
                             capture_output=True, text=True, timeout=120, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        return [json.loads(line) for line in run.stdout.splitlines()], run.stderr

    def change(*operations):
        run = besser("model", "batch", "-", stdin="\n".join(operations) + "\n")
        assert run.returncode == 0, run.stderr
        assert besser("build").returncode == 0

    assert besser("init").returncode == 0 and besser("build").returncode == 0
    start(["POST", "/library/", {"name": "City", "address": "Main St"}],
          ["POST", "/author/", {"name": "Herbert", "email": "h@example.org"}],
          ["POST", "/book/", {"title": "Dune", "pages": 412, "release": "1965-08-01", "library": 1, "authors": [1]}])
    change("rename Author Writer", "rename Book.authors writers", "rename Book.title heading", "rename Book Volume",
           "rename Library.books volumes", "rename Volume.library house")
    model = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert '("Author", "Writer"), ("book_authors.authors", "writers"), ("Book.title", "heading"), ("Book", "Volume")' \
        in " ".join(model.split()) and '("Volume.library", "house")' in model
    [volume, writers], log = start(["GET", "/volume/1/", None], ["GET", "/writer/", None])
    assert (volume["volume"]["heading"], volume["volume"]["house_id"], volume["writers"]) == ("Dune", 1, [1])
    assert writers[0]["name"] == "Herbert" and "renamed Book to Volume" in log
    assert "database" not in start()[1]  # a second start changes nothing
    change("rename Volume.heading title")
    assert start(["GET", "/volume/1/", None])[0][0]["volume"]["title"] == "Dune"
    # Names that the database still has from a removed attribute and a removed class.
    change("remove Library.address", "rename Library.name address", "remove Writer", "rename Volume Writer")
    [library, writers], _ = start(["GET", "/library/1/", None], ["GET", "/writer/", None])
    assert library["library"]["address"] == "City" and [one["title"] for one in writers] == ["Dune"]


def test_a_backend_serves_the_rows_it_had_before_the_model_changed(tmp_path, besser, write):
    """Through the API, before and after: an enumeration, an inheritance, a many-to-many and a one-to-many."""
    pytest.importorskip("fastapi.testclient")
    def start(*wanted):
        return subprocess.run([sys.executable, "-c", CLIENT], input=json.dumps(wanted), cwd=tmp_path / "backend",
                              capture_output=True, text=True, timeout=120, check=False)

    def requests(*wanted):
        run = start(*wanted)
        assert run.returncode == 0, run.stdout + run.stderr
        return [json.loads(line) for line in run.stdout.splitlines()]

    besser("init")
    write("first.txt", """\
        set-enum Genre FICTION SCIENCE
        add-attribute Book genre:Genre isbn:str note:str?
        add-class Novel plot:str --parent Book
        """)
    assert besser("model", "batch", "first.txt").returncode == 0
    assert besser("build").returncode == 0
    dune = {"title": "Dune", "pages": 412, "release": "2024-01-08", "genre": "FICTION", "isbn": "41", "note": "old"}
    requests(["POST", "/library/", {"name": "City", "address": "Main street", "books": []}],
             ["POST", "/author/", {"name": "Ana", "email": "ana@x", "books": []}],
             ["POST", "/author/", {"name": "Ben", "email": "ben@x", "books": []}],
             ["POST", "/book/", {**dune, "library": 1, "authors": [1, 2]}],
             ["POST", "/novel/", {**dune, "title": "Emma", "genre": "SCIENCE", "library": 1, "authors": [2],
                                  "plot": "match"}])
    write("second.txt", """\
        rename Book Volume
        rename Volume.title name
        rename Genre.SCIENCE NONFICTION
        add-attribute Volume subtitle:str? copies:int
        remove Volume.note
        set-attribute Volume.isbn :int
        """)
    assert besser("model", "batch", "second.txt").returncode == 0
    built = besser("build")
    assert "'besser migrate' keeps its rows" in built.stderr, built.stderr
    refused = start()  # it makes the renames of classes and attributes, and leaves the others to 'besser migrate'
    assert refused.returncode == 1 and "Traceback" not in refused.stderr
    assert "has a value in 1 record that Genre does not have" in refused.stderr and "besser migrate ." in refused.stderr

    refused = besser("migrate")
    assert refused.returncode == 2
    assert ("besser migrate --rename Book=Volume --rename Volume.title=name --rename Volume.note=subtitle --set "
            "Volume.copies=VALUE --rename Genre.SCIENCE=LITERAL") in refused.stderr
    done = besser("migrate", "--rename", "Book=Volume", "--rename", "Volume.title=name", "--drop", "Volume.note",
                  "--set", "Volume.copies=1", "--rename", "Genre.SCIENCE=NONFICTION")
    assert done.returncode == 0, done.stderr
    assert "as it was before: backend/data/Library.backup-1.db" in done.stdout

    volume, novel, novels, added = requests(
        ["GET", "/volume/1/", None], ["GET", "/volume/2/", None], ["GET", "/novel/", None],
        ["POST", "/novel/", {"name": "New", "pages": 1, "release": "2024-02-02", "genre": "NONFICTION", "isbn": 7,
                             "copies": 2, "library": 1, "authors": [1], "plot": "q"}])
    assert volume["volume"] == {"id": 1, "name": "Dune", "pages": 412, "release": "2024-01-08", "genre": "FICTION",
                                "isbn": 41, "subtitle": None, "copies": 1, "library_id": 1, "type_spec": "volume"}
    assert volume["author_ids"] == [1, 2] and novel["author_ids"] == [2]
    assert [(row["name"], row["genre"], row["plot"], row["type_spec"]) for row in novels] == [
        ("Emma", "NONFICTION", "match", "novel")]
    assert added["novel"]["id"] == 3
    again = besser("migrate")
    assert again.returncode == 0 and "nothing to migrate" in again.stdout


def test_the_answer_matches_its_schema(shop):
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    shop.generate(book(text("title"), text("note", is_optional=True)))

    dry, done = shop.migrate("--dry-run"), shop.migrate()

    common = {"ok", "command", "exit_code", "errors", "warnings", "notes", "files"}
    assert set(dry) <= set(done) | common <= common | set(COMMAND_KEYS["migrate"])
    assert dry["changes"] == done["changes"] == ["added Book.note"]
    assert dry["files"] == [] and dry["backup"] is None
    assert done["files"] == [DATABASE, "backend/data/Shop.backup-1.db"] and done["backup"] == done["files"][1]


def test_a_dry_run_leaves_the_file_alone(shop):
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    before = shop.hash()
    shop.generate(book(text("title"), number("pages")))

    assert shop.migrate("--dry-run", "--set", "Book.pages=3")["changes"] == ["added Book.pages = 3 in 1 row"]
    shop.assert_untouched(before)


def test_a_dry_run_says_what_would_happen(shop, capsys):
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')", "CREATE INDEX by_title ON book (title)", "CREATE TABLE audit (at TEXT)")
    shop.generate(book(text("title"), text("note", is_optional=True)))
    assert main(["migrate", "backend", "--dry-run"]) == 0
    out, err = capsys.readouterr()

    assert out == ("Dry run, nothing was changed. Migrating backend/data/Shop.db would make 1 change:\n"
                   "  added Book.note\n")
    assert "audit (0 rows) is not a table of the model, and would be left as it is: --drop Audit deletes it" in err
    assert ("the index by_title of Book is not in the model, and would be dropped: create it again if you need it"
            in err)
    done = " ".join(shop.migrate()["warnings"])
    assert "was left as it is" in done and "was dropped" in done and "would" not in done


def test_the_backup_is_the_database_of_before_and_is_never_replaced(shop):
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    for number_of_backup, name in enumerate(("a", "b"), 1):
        shop.generate(book(text("title"), *(text(added, is_optional=True) for added in "ab"[:number_of_backup])))
        assert shop.migrate()["backup"] == f"backend/data/Shop.backup-{number_of_backup}.db", name

    with contextlib.closing(sqlite3.connect(shop.file.with_name("Shop.backup-1.db"))) as connection:
        assert connection.execute("SELECT * FROM book").fetchall() == [(1, "Dune")]
    assert shop.sql("SELECT * FROM book") == [(1, "Dune", None, None)]


def test_a_failure_in_the_middle_leaves_the_file_byte_for_byte(shop, monkeypatch):
    """After the tables were copied and dropped, with more rows than SQLite keeps in memory."""
    shop.generate(book(text("title")))
    shop.fill("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 20000) "
              "INSERT INTO book SELECT i, printf('%0500d', i) FROM n")
    before = shop.hash()
    shop.generate(book(text("title"), number("pages", is_optional=True)))
    seen = []

    def fails(migration, *_before):
        seen.append(migration.connection.exec_driver_sql("SELECT count(pages), count(*) FROM book").one())
        seen.append(shop.hash() != before)  # part of the change is in the file already
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patched:
        patched.setattr(migrate_command._Migration, "_verify", fails)
        assert "disk I/O error" in shop.migrate()["errors"][0]

    assert seen == [(0, 20000), True]
    shop.assert_untouched(before)
    assert shop.migrate()["ok"]


@pytest.mark.parametrize("new_type, value, said", [
    (IntegerType, "abc", "Book.code holds 'abc', which is no int"),
    (IntegerType, "3.5", "Book.code holds 3.5, which is no int"),
    (DateType, "soon", "Book.code holds 'soon', which is no date"),
])
def test_a_value_the_new_type_cannot_hold_is_refused(shop, new_type, value, said):
    """SQLite's CAST makes 0 of 'abc' and 2024 of a date."""
    shop.generate(book(text("code")))
    shop.fill(f"INSERT INTO book VALUES (1, '{value}')")
    before = shop.hash()
    shop.generate(book(Property("code", new_type)))

    result = shop.migrate()

    assert result["exit_code"] == 1 and said in result["errors"][0]
    shop.assert_untouched(before)


@pytest.mark.parametrize("old_type, new_type, value, expected", [
    (StringType, IntegerType, "'12'", 12), (StringType, DateType, "'2024-05-06'", "2024-05-06"),
    (IntegerType, StringType, "12", "12"), (FloatType, IntegerType, "3.0", 3), (IntegerType, FloatType, "3", 3.0),
])
def test_a_value_the_new_type_can_hold_is_converted(shop, old_type, new_type, value, expected):
    shop.generate(book(Property("code", old_type)))
    shop.fill(f"INSERT INTO book VALUES (1, {value})")
    shop.generate(book(Property("code", new_type)))

    assert shop.migrate()["ok"]
    assert shop.sql("SELECT code FROM book") == [(expected,)] and type(shop.sql(
        "SELECT code FROM book")[0][0]) is type(expected)


def test_values_are_never_deleted_unasked(shop):
    shop.generate(book(text("title"), text("note", is_optional=True), number("pages", is_optional=True)))
    shop.fill("INSERT INTO book (title, note) VALUES ('Dune', 'old')")
    before = shop.hash()
    shop.generate(book(text("title")))

    refused = shop.migrate()

    assert refused["exit_code"] == 2
    assert refused["errors"] == [
        "Book.note is not in the model any more, and 1 row holds a value: --drop Book.note deletes them",
        "with these answers, after you checked them: besser migrate backend --drop Book.note"]
    shop.assert_untouched(before)
    # The column nobody filled in goes without a question.
    assert shop.migrate("--drop", "Book.note")["changes"] == ["dropped Book.note (1 value)", "dropped Book.pages"]
    assert shop.sql("SELECT * FROM book") == [(1, "Dune")]


def test_a_required_attribute_takes_its_value_from_the_model_or_the_person(shop):
    genre = Enumeration("Genre", {EnumerationLiteral("FICTION"), EnumerationLiteral("SCIENCE")})
    shop.generate(book(text("title", is_optional=True)))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')", "INSERT INTO book VALUES (2, NULL)")
    shop.generate(book(text("title"), number("copies", default_value=1), Property("genre", genre),
                       Property("printed", DateType)), enumerations=[genre])

    refused = shop.migrate()
    assert [error.partition(",")[0] for error in refused["errors"][:3]] == [
        "Book.genre is new and required", "Book.printed is new and required", "Book.title is required now"]
    wrong = shop.migrate("--set", "Book.printed=soon", "--set", "Book.genre=FICTION", "--set", "Book.title=?")
    assert "--set Book.printed=soon: not a value of date" in wrong["errors"][0]

    done = shop.migrate("--set", "Book.printed=2024-01-02", "--set", "Book.genre=FICTION", "--set", "Book.title=?")
    assert "added Book.copies = 1 in 2 rows, the default of the model" in done["changes"]
    assert shop.sql("SELECT title, copies, genre, printed FROM book ORDER BY id") == [
        ("Dune", 1, "FICTION", "2024-01-02"), ("?", 1, "FICTION", "2024-01-02")]


def test_an_attribute_with_several_values_takes_a_value_or_a_list(shop):
    several = Multiplicity(1, "*")
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    shop.generate(book(text("title"), text("tags", multiplicity=several), text("notes", multiplicity=several),
                       Property("days", DateType, multiplicity=several),
                       number("sizes", multiplicity=several, default_value=3)))
    wrong = shop.migrate("--set", "Book.tags=abc", "--set", "Book.notes=a", "--set", "Book.days=soon")
    assert "--set Book.days=soon: not a value of date, nor a JSON list of them" in wrong["errors"][0]

    done = shop.migrate("--set", "Book.tags=abc", "--set", 'Book.notes=["a", "b"]', "--set", "Book.days=2024-01-02")
    assert 'added Book.tags = ["abc"] in 1 row' in done["changes"], done
    assert "added Book.sizes = [3] in 1 row, the default of the model" in done["changes"]
    assert shop.sql("SELECT tags, notes, days, sizes FROM book") == [('["abc"]', '["a", "b"]', '["2024-01-02"]', "[3]")]


def test_an_optional_attribute_gets_the_default_of_the_model(shop):
    """As it does when the application updates the database at its start."""
    many = Multiplicity(0, "*")
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')", "INSERT INTO book VALUES (2, 'Emma')")
    changed = book(text("title"), text("tags", multiplicity=many, default_value="new"),
                   number("copies", is_optional=True, default_value=0), text("notes", multiplicity=many),
                   text("isbn", is_optional=True, default_value="?"))
    shop.generate(changed, constraints={Constraint(
        "one_isbn", changed, "context Book inv one_isbn: Book.allInstances()->isUnique(b | b.isbn)", "OCL")})

    done = shop.migrate()

    assert {'added Book.tags = ["new"] in 2 rows, the default of the model', "added Book.notes", "added Book.isbn",
            "added Book.copies = 0 in 2 rows, the default of the model"} <= set(done["changes"]), done
    # The unique one would be twice there.
    assert shop.sql("SELECT tags, copies, notes, isbn FROM book") == [('["new"]', 0, None, None)] * 2


def test_the_literals_the_model_lost_are_asked_for(shop):
    """The column's length can stay the same, and then the tables do not differ."""
    def genre(*literals):
        enumeration = Enumeration("Genre", {EnumerationLiteral(name) for name in literals})
        shop.generate(book(Property("genre", enumeration)), enumerations=[enumeration])

    genre("FICTION", "SCIENCE")
    shop.fill("INSERT INTO book VALUES (1, 'SCIENCE')")
    genre("FICTION", "HISTORY")

    assert "--rename Genre.SCIENCE=LITERAL, one of FICTION, HISTORY" in shop.migrate()["errors"][0]
    assert "Genre has no literal ART" in shop.migrate("--rename", "Genre.SCIENCE=ART")["errors"][0]
    assert shop.migrate("--rename", "Genre.SCIENCE=HISTORY")["ok"]
    assert shop.sql("SELECT genre FROM book") == [("HISTORY",)]


def test_a_literal_two_classes_use_is_named_once_in_the_command(shop):
    def generate(*literals):
        genre = Enumeration("Genre", {EnumerationLiteral(name) for name in literals})
        shop.generate(book(Property("genre", genre)), book(Property("genre", genre), name="Film"), enumerations=[genre])

    generate("FICTION", "SCIENCE")
    shop.fill("INSERT INTO book VALUES (1, 'SCIENCE')")
    shop.fill("INSERT INTO film VALUES (1, 'SCIENCE')")
    generate("FICTION", "HISTORY")

    errors = shop.migrate()["errors"]
    assert len(errors) == 3 and errors[-1].count("--rename Genre.SCIENCE=LITERAL") == 1


def family(shop, *subclasses, parent="Book"):
    """Generate ``parent`` with ``subclasses``, each (name, attribute)."""
    top = book(text("title"), name=parent)
    children = [book(text(attribute), name=name) for name, attribute in subclasses]
    shop.generate(top, *children, generalizations=[Generalization(top, child) for child in children])


def test_the_first_subclass_of_a_class_with_rows(shop):
    """The generated code then reads the class of each row in a column the rows do not have."""
    family(shop)
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    family(shop, ("Novel", "plot"))

    assert shop.migrate()["changes"] == ["added Book.type_spec = 'book' in 1 row", "added Novel"]
    assert shop.sql("SELECT type_spec FROM book") == [("book",)]


def test_a_renamed_or_removed_subclass_takes_its_objects_along(shop):
    family(shop, ("Novel", "plot"), ("Poem", "verse"))
    shop.fill("INSERT INTO book VALUES (1, 'Emma', 'novel'), (2, 'If', 'poem'), (3, 'Dune', 'book')",
              "INSERT INTO novel VALUES (1, 'match')", "INSERT INTO poem VALUES (2, 'son')")
    family(shop, ("Story", "plot"))

    refused = shop.migrate("--rename", "Novel=Story")
    assert "1 row of Book is of the class Poem, which is not in the model any more" in refused["errors"][0]
    done = shop.migrate("--rename", "Novel=Story", "--drop", "Poem")

    assert "the objects of Poem are objects of Book now" in done["changes"]
    assert shop.sql("SELECT id, title, type_spec FROM book") == [(1, "Emma", "story"), (2, "If", "book"),
                                                                 (3, "Dune", "book")]
    assert shop.sql("SELECT * FROM story") == [(1, "match")]


@pytest.mark.parametrize("change, said", [
    ("parent", "Novel specialized Book and now specializes no class"),
    ("identifier", "the identifier of Book changed from id to title"),
])
def test_another_parent_or_identifier_is_refused(shop, change, said):
    family(shop, ("Novel", "plot"))
    shop.fill("INSERT INTO book VALUES (1, 'Emma', 'novel')", "INSERT INTO novel VALUES (1, 'match')")
    before = shop.hash()
    if change == "parent":
        shop.generate(book(text("title")), book(text("plot"), name="Novel"))
    else:
        top, novel = book(text("title", is_id=True)), book(text("plot"), name="Novel")
        shop.generate(top, novel, generalizations=[Generalization(top, novel)])

    result = shop.migrate()

    assert result["exit_code"] == 2 and any(said in error for error in result["errors"]), result["errors"]
    shop.assert_untouched(before)


@pytest.mark.parametrize("ids, said", [((1, 2), None), ((1, 1), "the identifier of Novel changed from code, id to id")])
def test_an_identifier_that_got_shorter(shop, ids, said):
    """BESSER 9.0 gave a class with an identifier below another the key (id, identifier), and SQLite could not check a
    link to it. The rows go along as long as the shorter key still tells them apart."""
    def generate(*attributes):
        top, novel = book(text("title")), book(text("code", is_id=True), *attributes, name="Novel")
        note = book(text("text"), name="Note")
        shop.generate(top, novel, note, generalizations=[Generalization(top, novel)],
                      associations=[link("about", ("novel", novel), ("notes", note), to_one=(0, 1))])

    generate()
    source = shop.folder / "backend" / "sql_alchemy.py"
    code = source.read_text(encoding="utf-8")
    [line] = [line for line in code.splitlines() if line.strip().startswith("code: Mapped")]
    source.write_text(code.replace(line, line.replace("unique=True", "primary_key=True")), encoding="utf-8")
    novels = [(ids[0], "a"), (ids[1], "b")]
    shop.fill("INSERT INTO book VALUES (1, 'Emma', 'novel'), (2, 'Dune', 'novel')",
              f"INSERT INTO novel (id, code) VALUES {str(novels)[1:-1]}")
    before = shop.hash()
    generate(number("pages"))  # a question that the app sends to this command

    result = shop.migrate("--set", "Novel.pages=0")

    if said:
        assert result["exit_code"] == 2 and any(said in error for error in result["errors"]), result["errors"]
        shop.assert_untouched(before)
        return
    assert result["ok"] and "Novel has a shorter identifier" in result["changes"], result
    assert shop.sql("SELECT id, code, pages FROM novel ORDER BY id") == [(1, "a", 0), (2, "b", 0)]
    assert [name for _, name, *_, key in shop.sql("PRAGMA table_info(novel)") if key] == ["id"]
    assert shop.sql("PRAGMA foreign_key_check") == []


def test_a_renamed_association_and_its_ends(shop):
    def generate(association, books, writer, writers, class_name):
        books_of, person = book(text("title")), book(text("name"), name=class_name)
        shop.generate(books_of, person, associations=[
            link(association, (books, books_of), (writers, person), (0, "*"), (0, "*")),
            link("first_book", (writer, person), ("first_of", books_of), (0, 1))])

    generate("book_authors", "books", "author", "authors", "Author")
    shop.fill("INSERT INTO author VALUES (7, 'Ana')", "INSERT INTO book VALUES (1, 'Dune', 7)",
              "INSERT INTO book_authors (books, authors) VALUES (1, 7)")
    generate("book_writers", "books", "writer", "writers", "Writer")

    refused = shop.migrate()
    command = refused["errors"][-1].partition("besser migrate backend ")[2].split()
    assert command == ["--rename", "Author=Writer", "--rename", "book_authors=book_writers",
                       "--rename", "Book.author_id=writer_id", "--rename", "book_writers.authors=writers"]
    assert shop.migrate(*command)["ok"]

    assert shop.sql("SELECT title, name FROM book JOIN writer ON writer.id = writer_id") == [("Dune", "Ana")]
    assert shop.sql("SELECT books, writers FROM book_writers") == [(1, 7)]
    assert shop.sql("PRAGMA foreign_key_check") == []


@pytest.mark.parametrize("attributes, old", [(["days"], "Loan"), ([], "loan")])
def test_a_renamed_association_class_is_asked_for(shop, attributes, old):
    """Its table has a key of two columns, as that of a plain association: the rows stayed in the old one, and the
    command that failed to see it exited with 0."""
    def generate(name):
        books, person = book(text("title")), book(text("name"), name="Member")
        loans = link("loans", ("book", books), ("member", person), (0, "*"), (0, "*"))
        shop.generate(books, person, AssociationClass(name, set(map(number, attributes)), loans), associations=[loans])

    generate("Loan")
    shop.fill("INSERT INTO member VALUES (7, 'Ana')", "INSERT INTO book VALUES (1, 'Dune')",
              f"INSERT INTO loan (member_id, book_id{', days' if attributes else ''}) VALUES (7, 1{', 14' if attributes else ''})")
    generate("Lending")
    shop.create()

    refused = shop.migrate()
    assert refused["exit_code"] == 2 and refused["errors"][-1].endswith(f"besser migrate backend --rename {old}=Lending")
    assert shop.migrate("--rename", f"{old}=Lending")["ok"]

    assert shop.sql("SELECT member_id, book_id FROM lending") == [(7, 1)]
    assert shop.sql("SELECT name FROM sqlite_master WHERE name = 'loan'") == []


def test_a_renamed_end_is_not_taken_for_one_that_refers_to_another_class(shop):
    """Both ends of an association renamed at once: the ids of books would become ids of authors."""
    def generate(books, authors):
        shop.generate(*(classes := (book(text("title")), book(text("name"), name="Author"))), associations=[
            link("book_authors", (books, classes[0]), (authors, classes[1]), (0, "*"), (0, "*"))])

    generate("books", "authors")
    shop.fill("INSERT INTO author VALUES (1, 'Ana'), (2, 'Ben')", "INSERT INTO book VALUES (1, 'Dune'), (2, 'Emma')",
              "INSERT INTO book_authors (books, authors) VALUES (1, 2)")
    generate("contents", "writers")

    command = shop.migrate()["errors"][-1]

    assert "--rename book_authors.books=contents" in command and "--rename book_authors.authors=writers" in command
    assert shop.migrate(*command.partition("besser migrate backend ")[2].split())["ok"]
    assert shop.sql("SELECT contents, writers FROM book_authors") == [(1, 2)]


def test_an_association_that_leads_to_another_class_is_refused(shop):
    """The ids are kept as they are, so a loan of book 1 would become a loan of film 1."""
    def generate(target):
        classes = {name: book(text("title"), name=name) for name in ("Book", "Film", "Loan")}
        shop.generate(*classes.values(), associations=[link("of", ("item", classes[target]), ("loans", classes["Loan"]))])

    generate("Book")
    shop.fill("INSERT INTO book VALUES (1, 'Dune')", "INSERT INTO film VALUES (1, 'Alien')",
              "INSERT INTO loan VALUES (1, 'May', 1)")
    before = shop.hash()
    generate("Film")

    result = shop.migrate()

    assert result["exit_code"] == 2
    assert "Loan.item_id referred to Book and now refers to Film" in result["errors"][0]
    shop.assert_untouched(before)


def test_a_one_to_many_that_becomes_a_many_to_many_does_not_lose_its_links_unasked(shop):
    def generate(to_one):
        books, author = book(text("title")), book(text("name"), name="Author")
        shop.generate(books, author, associations=[link("wrote", ("author", author), ("books", books), to_one)])

    generate((1, 1))
    shop.fill("INSERT INTO author VALUES (7, 'Ana')", "INSERT INTO book VALUES (1, 'Dune', 7)")
    generate((0, "*"))

    assert "Book.author_id is not in the model any more, and 1 row holds a value" in shop.migrate()["errors"][0]
    assert shop.migrate("--drop", "Book.author_id")["ok"]
    assert shop.sql("SELECT * FROM book") == [(1, "Dune")] and shop.sql("SELECT * FROM wrote") == []


def test_tables_that_are_not_of_the_model_are_kept(shop):
    """A removed class, or a table of your own: only --drop deletes it."""
    shop.generate(book(text("title")), book(text("reader"), name="LoanCard"))
    shop.fill("INSERT INTO loancard VALUES (1, 'Ana')", "CREATE TABLE audit (at TEXT)")
    shop.generate(book(text("title"), text("note", is_optional=True)))

    kept = shop.migrate()
    assert kept["ok"] and [warning.partition(" is not a table")[0] for warning in kept["warnings"]] == [
        "audit (0 rows)", "loancard (1 row)"]
    assert shop.sql("SELECT reader FROM loancard") == [("Ana",)]
    assert "dropped Loancard (1 row)" in shop.migrate("--drop", "LoanCard")["changes"]
    assert shop.sql("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name") == [("audit",), ("book",)]


def test_the_tables_of_accounts_are_never_offered_to_be_dropped(shop):
    """They are not of the model either, but without them whoever comes first becomes administrator."""
    shop.generate(book(text("title")), book(text("reader"), name="LoanCard"))
    shop.fill("INSERT INTO loancard VALUES (1, 'Ana')", "CREATE TABLE besser_account (id INTEGER PRIMARY KEY)",
              "CREATE TABLE besser_session (account_id INTEGER REFERENCES besser_account (id))",
              "CREATE INDEX ix_besser_session_account_id ON besser_session (account_id)",
              "INSERT INTO besser_account VALUES (1)")
    before = shop.hash()
    nothing = shop.migrate()
    assert nothing["ok"] and nothing["changes"] == nothing["warnings"] == []
    assert shop.migrate("--drop", "Besser_account")["errors"] == [
        "--drop Besser_account matches nothing that changed in the database"]
    shop.assert_untouched(before)

    shop.generate(book(text("title")))
    warning, = shop.migrate()["warnings"]
    assert warning.startswith("loancard (1 row) is not a table of the model") and "--drop Loancard" in warning
    assert shop.migrate("--drop", "Loancard")["changes"] == ["dropped Loancard (1 row)"]
    assert shop.sql("SELECT id FROM besser_account") == [(1,)]


def test_a_rule_that_changed_reaches_the_table(shop):
    from besser.BUML.metamodel.structural import Constraint

    def generate(limit):
        books = book(number("pages"))
        shop.generate(books, constraints={Constraint("many", books, f"context Book inv many: self.pages > {limit}",
                                                     "OCL")}, ocl_check_constraints=True)

    generate(10)
    shop.fill("INSERT INTO book VALUES (1, 12)")
    generate(0)
    assert shop.migrate()["changes"] == ["updated the constraints and indexes of Book"]
    shop.sql("INSERT INTO book VALUES (2, 3)")
    generate(5)
    for arguments in ([], ["--dry-run"]):
        refused = shop.migrate(*arguments)
        assert refused["exit_code"] == 1 and "CHECK constraint failed" in refused["errors"][0]
        assert refused["errors"][0].startswith(f"{DATABASE}: ")


def test_an_index_the_model_does_not_have_is_named_when_it_is_dropped(shop):
    def generate(name, *attributes):
        author, volume = Class("Author"), book(text("title"), *attributes, name=name)
        shop.generate(author, volume, associations=[link("writes", ("author", author), ("books", volume))])

    generate("Book", number("pages"), text("note", is_optional=True))
    shop.fill("INSERT INTO author VALUES (1)",
              "INSERT INTO book (id, title, pages, author_id) VALUES (1, 'Emma', 9, 1)",
              "CREATE UNIQUE INDEX by_title ON book (title)", "CREATE INDEX ix_book_title ON book (title)",
              "CREATE INDEX by_both ON book (title, pages)", "CREATE INDEX by_lower ON book (lower(title))",
              "CREATE INDEX long_ones ON book (author_id) WHERE pages > 500", "CREATE INDEX by_note ON book (note)")
    generate("Volume", number("pages"))

    result = shop.migrate("--rename", "Book=Volume")
    assert result["exit_code"] == 0, result
    # Not the index of author_id, which the model has, nor that of the dropped column.
    assert result["warnings"] == [
        f"the index {name} of Volume is not in the model, and was dropped: create it again if you need it"
        for name in ("by_both", "by_lower", "by_title", "ix_book_title", "long_ones")]
    assert shop.sql("SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL") == [
        ("ix_volume_author_id",)]
    assert shop.migrate()["warnings"] == []


@pytest.mark.parametrize("renamed", [False, True])
def test_the_index_besser_made_is_not_reported_as_yours(shop, renamed):
    """To one order from many: the column has a unique rule now, and needs no index of its own."""
    def generate(name, to_many):
        party, order = Class("Party"), book(text("title"), name=name)
        shop.generate(party, order, associations=[link("places", ("party", party), ("orders", order), to_many=to_many)])

    generate("Order", (0, "*"))
    shop.fill("INSERT INTO party VALUES (1)", 'INSERT INTO "order" (id, title, party_id) VALUES (1, \'Emma\', 1)',
              'CREATE INDEX my_party ON "order" (party_id)')
    assert ("ix_order_party_id",) in shop.sql("SELECT name FROM sqlite_master WHERE type = 'index'")
    generate("Purchase" if renamed else "Order", (0, 1))

    result = shop.migrate(*(["--rename", "Order=Purchase"] if renamed else []))
    assert result["exit_code"] == 0, result
    assert [warning.partition(" of ")[0] for warning in result["warnings"]] == ["the index my_party"]


def test_an_index_of_yours_is_dropped_also_when_the_model_did_not_change(shop):
    """As docs/source/cli/migrate.rst says."""
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')", "CREATE INDEX by_title ON book (title)")

    result = shop.migrate()
    assert result["changes"] == ["updated the constraints and indexes of Book"]
    assert len(result["warnings"]) == 1 and "the index by_title of Book" in result["warnings"][0]
    page = " ".join((REPO_ROOT / "docs/source/cli/migrate.rst").read_text(encoding="utf-8").split())
    assert "also when the model did not change" in page


def test_an_index_of_yours_can_stay_or_go_without_a_warning(shop):
    """So docs/source/cli/migrate.rst promises neither that each one goes nor that a warning names each."""
    def generate(*attributes):
        author, novel = Class("Author"), book(text("title"), *attributes)
        shop.generate(author, novel, associations=[link("writes", ("author", author), ("books", novel))])

    def indexes():
        return [name for name, in shop.sql("SELECT name FROM sqlite_master WHERE type = 'index' ORDER BY name")]

    generate(text("note", is_optional=True))
    shop.fill("INSERT INTO author VALUES (1)", "INSERT INTO book (id, title, author_id) VALUES (1, 'Emma', 1)",
              "CREATE INDEX by_lower ON book (lower(title))")
    assert shop.migrate()["changes"] == [] and "by_lower" in indexes()

    shop.sql("DROP INDEX by_lower")
    shop.sql("CREATE INDEX by_author ON book (author_id)", "CREATE INDEX by_note ON book (note)")
    generate()
    result = shop.migrate()
    assert result["warnings"] == [] and indexes() == ["ix_book_author_id"]

    shop.sql("CREATE UNIQUE INDEX one_each ON book (author_id)", "CREATE INDEX later ON book (author_id) WHERE author_id > 1")
    result = shop.migrate()
    assert [warning.partition(" of ")[0] for warning in result["warnings"]] == ["the index later", "the index one_each"]
    assert indexes() == ["ix_book_author_id"]
    page = " ".join((REPO_ROOT / "docs/source/cli/migrate.rst").read_text(encoding="utf-8").split())
    assert ("but not one on a removed column alone, nor a plain one (not unique, without a ``WHERE``) on the same "
            "columns as an index of BESSER's own") in page


def _tags(shop, *attributes, parent=None):
    tag = book(text("name"), *attributes, name="Tag")
    ends = [link("nesting", (parent, tag), ("children", tag), to_one=(0, 1))] if parent else []
    shop.generate(tag, associations=ends)


@pytest.mark.parametrize("path", ["Tag.parent", "tag.PARENT", "Tag.parent_id"])
def test_an_association_end_is_dropped_by_its_name(shop, path):
    _tags(shop, parent="parent")
    shop.fill("INSERT INTO tag (id, name, parent_id) VALUES (1, 'art', NULL), (2, 'film', 1)")
    _tags(shop, number("rank"))

    asked = shop.migrate("--drop", path)
    assert asked["errors"][-1].endswith(f"besser migrate backend --drop {path} --set Tag.rank=VALUE"), asked
    result = shop.migrate("--drop", path, "--set", "Tag.rank=1")
    assert result["exit_code"] == 0 and "dropped Tag.parent_id (1 value)" in result["changes"], result


def test_the_command_to_run_leaves_out_answers_that_match_nothing(shop):
    _tags(shop, parent="parent")
    shop.fill("INSERT INTO tag (id, name, parent_id) VALUES (1, 'art', NULL), (2, 'film', 1)")
    _tags(shop)

    asked = shop.migrate("--drop", "Tag.parnt", "--set", "Tag.nme=x")
    assert asked["errors"][-1] == ("with these answers, after you checked them (left out, as nothing matches: "
                                   "--drop Tag.parnt, --set Tag.nme): besser migrate backend --drop Tag.parent_id")
    assert "left out" not in shop.migrate()["errors"][-1]


def test_a_literal_no_row_has_is_left_out_of_the_command_too(shop):
    """Before: the command had --rename Genre.SCIENCE=HISTORY, and running it was refused, as it matches nothing."""
    def generate(*literals, attributes=()):
        genre = Enumeration("Genre", {EnumerationLiteral(name) for name in literals})
        shop.generate(book(Property("genre", genre), *attributes), enumerations=[genre])

    generate("FICTION", "SCIENCE")
    shop.fill("INSERT INTO book VALUES (1, 'FICTION')")
    generate("FICTION", "HISTORY", attributes=[number("pages")])

    asked = shop.migrate("--rename", "Genre.SCIENCE=HISTORY")["errors"][-1]
    assert "(left out, as nothing matches: --rename Genre.SCIENCE=HISTORY)" in asked
    assert asked.endswith(": besser migrate backend --set Book.pages=VALUE")
    assert shop.migrate("--set", "Book.pages=1")["ok"]


def test_the_name_of_an_attribute_drops_no_association_end(shop):
    """A column of that name is the attribute's: the link next to it is still asked for."""
    _tags(shop, parent="parent")
    shop.fill("ALTER TABLE tag ADD COLUMN parent TEXT",
              "INSERT INTO tag (id, name, parent, parent_id) VALUES (1, 'art', 'none', 1)")
    _tags(shop)

    asked = shop.migrate("--drop", "Tag.parent")
    assert asked["exit_code"] == 2 and "--drop Tag.parent_id deletes them" in asked["errors"][0]


@pytest.mark.parametrize("arguments, said", [
    (["--rename", "Boook=Volume"], "the database has no table of Boook"),
    (["--rename", "Book.titel=name"], "there is no column titel in the database that the model has as name"),
    (["--rename", "Book.title"], "write Book.title=name, or Book=Volume"),
    (["--drop", "Book.pages"], "--drop Book.pages matches nothing that changed in the database"),
    (["--set", "Book.title=x"], "--set Book.title matches nothing that changed in the database"),
])
def test_an_argument_that_matches_nothing_is_an_error(shop, arguments, said):
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    before = shop.hash()

    result = shop.migrate(*arguments)

    assert result["exit_code"] == 2 and said in result["errors"][0]
    shop.assert_untouched(before)


def test_the_file_the_application_reads(shop, monkeypatch):
    shop.generate(book(text("title")))
    missing = shop.migrate()
    assert missing["ok"] and missing["changes"] == []

    shop.create()
    shop.file.rename(shop.file.with_name("Library.db"))
    assert "a renamed model reads another file" in shop.migrate()["errors"][0]
    monkeypatch.setenv("DATABASE_URL", "sqlite:///data/Library.db")
    assert shop.migrate()["database"] == "backend/data/Library.db"

    shop.file.with_name("Library.db").write_text("something else, and long enough to be read " * 40)
    for arguments in ([], ["--dry-run"]):
        assert "is not a database SQLite can read" in shop.migrate(*arguments)["errors"][0]


def test_a_database_in_use_is_left_alone(shop, monkeypatch):
    monkeypatch.setattr(migrate_command, "_LOCK_SECONDS", 0)
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    shop.generate(book(text("title"), text("note", is_optional=True)))
    with contextlib.closing(sqlite3.connect(shop.file, isolation_level=None)) as application:
        application.execute("BEGIN IMMEDIATE")
        assert "is in use: stop the application first" in shop.migrate()["errors"][0]
        application.execute("ROLLBACK")
    assert shop.migrate()["ok"]


def test_a_database_server_gets_sql_and_no_secret_is_shown(shop, monkeypatch):
    """The tables are those of an SQLite file, reached as a server would be: only the address differs."""
    import sqlalchemy

    shop.generate(book(text("title"), text("note", is_optional=True)))
    shop.fill("INSERT INTO book VALUES (1, 'Dune', 'old')", "CREATE TABLE besser_account (id INTEGER)")
    before = shop.hash()
    shop.generate(book(text("title"), number("pages"), Property("printed", DateType), text("about", is_optional=True),
                       text("tags", multiplicity=Multiplicity(0, "*"), default_value="new")))
    generated = migrate_command._generated_code

    @contextlib.contextmanager
    def on_a_server(folder):
        with generated(folder) as code:
            code.engine = migrate_command._sqlite_engine(shop.file)
            code.engine.url = sqlalchemy.engine.make_url("postgresql://admin:secret@db.internal:5432/shop")
            yield code

    monkeypatch.setattr(migrate_command, "_generated_code", on_a_server)
    refused = shop.migrate()
    printed = shop.migrate("--dry-run", "--drop", "Book.note", "--set", "Book.pages=5",
                           "--set", "Book.printed=2024-01-02")

    assert "--dry-run prints the SQL for it" in refused["errors"][0] and refused["exit_code"] == 2
    assert printed["database"] == "the postgresql database shop"
    assert [" ".join(statement.split()) for statement in printed["sql"]] == [
        "ALTER TABLE book ADD COLUMN pages INTEGER;", "UPDATE book SET pages=5 WHERE book.pages IS NULL;",
        "ALTER TABLE book ALTER COLUMN pages SET NOT NULL;", "ALTER TABLE book ADD COLUMN printed DATE;",
        "UPDATE book SET printed='2024-01-02' WHERE book.printed IS NULL;",
        "ALTER TABLE book ALTER COLUMN printed SET NOT NULL;", "ALTER TABLE book ADD COLUMN about TEXT;",
        "ALTER TABLE book ADD COLUMN tags TEXT;", "UPDATE book SET tags='[\"new\"]' WHERE book.tags IS NULL;",
        "ALTER TABLE book DROP COLUMN note;"]
    assert printed["warnings"] == []  # nor are the tables of the accounts named here
    assert not any(secret in json.dumps([refused, printed]) for secret in ("secret", "admin", "db.internal", "5432"))
    asked = shop.migrate("--dry-run")["errors"]
    assert "besser migrate" not in asked[-1] and "ALTER TABLE book RENAME COLUMN" in asked[-1]
    assert "--rename is for an SQLite file" in shop.migrate("--dry-run", "--rename", "Book.note=about")["errors"][-1]
    shop.assert_untouched(before)
    shop.file.write_text("no server answers, and the driver says where it asked " * 40)
    assert shop.migrate("--dry-run")["errors"] == ["cannot read the postgresql database shop (DatabaseError)"]


@pytest.mark.parametrize("value, refused", [("19.999", True), ("123456789.0", True), (repr(0.1 + 0.2), False)])
def test_the_sql_for_a_server_does_not_round_a_stored_number(shop, monkeypatch, value, refused):
    """The printed ALTER TABLE made 20.00 of 19.999. The server is an SQLite file here."""
    import sqlalchemy

    shop.generate(book(Property("price", FloatType)))
    shop.fill(f"INSERT INTO book VALUES (1, {value})")
    shop.generate(book(Property("price", FloatType, precision=10, scale=2)))
    generated = migrate_command._generated_code

    @contextlib.contextmanager
    def on_a_server(folder):
        with generated(folder) as code:
            code.engine = migrate_command._sqlite_engine(shop.file)
            code.engine.url = sqlalchemy.engine.make_url("postgresql://db.internal/shop")
            yield code

    monkeypatch.setattr(migrate_command, "_generated_code", on_a_server)
    result = shop.migrate("--dry-run")

    if refused:
        assert result["exit_code"] == 2 and "sql" not in result
        assert f"Book.price holds {value}, which does not fit 10 digits with 2 after the point" in result["errors"][0]
    else:
        assert " ".join(result["sql"][0].split()) == "ALTER TABLE book ALTER COLUMN price TYPE DECIMAL(10, 2);"


def test_a_folder_without_tables_and_a_project_without_a_database(shop, write):
    (shop.folder / "backend").mkdir()
    assert "backend has no sql_alchemy.py" in shop.migrate()["errors"][0]
    write("besser.toml", 'model = "model.py"\n[output.web]\ngenerator = "react"\ndir = "web"\n')
    assert main(["migrate", "--json"]) == 2


def test_a_web_app_is_told_that_docker_has_another_database(shop):
    """Its file is a copy from an earlier migration, or of the app without Docker: it said 'Migrated', and no more."""
    (shop.folder / "frontend").mkdir()
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    shop.generate(book(text("title"), text("note", is_optional=True)))
    assert shop.migrate("--dry-run")["warnings"] == []
    (shop.folder / "docker-compose.yml").write_text("services: {}\n")
    warning, = shop.migrate()["warnings"]
    assert "with Docker, this app has its database in a volume, and not in this file" in warning
    assert "in this folder: docker compose cp backend/data/. backend:/app/data" in warning


@pytest.mark.parametrize("output, where", [("backend", "this folder"), ("web", "web")])
def test_without_a_file_a_web_app_is_told_how_to_reach_the_volume_of_docker(shop, capsys, output, where):
    shop.generate(book(text("title")))
    assert shop.migrate()["warnings"] == []  # a backend alone
    app = shop.folder if output == "backend" else shop.folder / "web"
    if output == "web":
        app.mkdir()
        (shop.folder / "backend").rename(app / "backend")
    (app / "frontend").mkdir()
    (app / "docker-compose.yml").write_text("services: {}\n")
    assert main(["migrate", output, "--json"]) == 0
    warning, = json.loads(capsys.readouterr().out)["warnings"]
    assert f"run in {where}:\n  docker compose create backend\n" in warning


def test_the_error_without_alembic_says_what_to_install(shop, monkeypatch):
    shop.generate(book(text("title")))
    monkeypatch.setitem(sys.modules, "alembic", None)
    result = shop.migrate()
    assert result["exit_code"] == 2 and 'pip install "besser[migrate]"' in result["errors"][0]


def test_it_is_no_tool_of_the_mcp_server():
    """It executes the generated code, which 'besser run' does not do for an agent of the server either."""
    from besser.cli.mcp_server import tool_specs

    assert "generate" in tool_specs() and "migrate" not in tool_specs()


def test_a_text_longer_than_the_new_length_is_refused(shop):
    """SQLite keeps it, and the application would answer with a value its own model refuses."""
    shop.generate(book(text("title", max_length=10)))
    shop.fill("INSERT INTO book VALUES (1, 'abcdef')")
    before = shop.hash()
    shop.generate(book(text("title", max_length=3)))

    result = shop.migrate()

    assert result["exit_code"] == 1 and "holds 'abcdef', which has more than 3 characters" in str(result)
    shop.assert_untouched(before)


@pytest.mark.parametrize("value, fits", [("19.99", True), ("12.0", True), ("19.999", False), ("12345.5", False)])
def test_a_number_gets_its_digits_when_each_value_has_no_more(shop, value, fits):
    shop.generate(book(Property("price", FloatType)))
    shop.fill(f"INSERT INTO book VALUES (1, {value})")
    before = shop.hash()
    shop.generate(book(Property("price", FloatType, precision=6, scale=2)))

    result = shop.migrate()

    if fits:
        assert result["exit_code"] == 0, result
        assert shop.sql("SELECT price FROM book") == [(float(value),)]
        shop.generate(book(Property("price", FloatType)))
        assert shop.migrate()["exit_code"] == 0 and shop.sql("SELECT price FROM book") == [(float(value),)]
    else:
        assert result["exit_code"] == 1 and f"Book.price holds {value}, which does not fit 6 digits" in str(result)
        shop.assert_untouched(before)


def test_a_sum_keeps_its_value_when_the_number_gets_its_digits(shop):
    """0.1 + 0.2 was refused, which the application takes as 0.3."""
    shop.generate(book(Property("price", FloatType)))
    shop.fill(f"INSERT INTO book VALUES (1, {0.1 + 0.2!r}), (2, 12.0), (3, 19.99)")
    shop.generate(book(Property("price", FloatType, precision=10, scale=2)))
    assert shop.migrate()["exit_code"] == 0
    assert shop.sql("SELECT price FROM book ORDER BY id") == [(0.3,), (12.0,), (19.99,)]


def test_a_value_with_more_digits_than_the_attribute_is_no_answer(shop):
    """2.345 was stored as 2.35, and 12345.6 as it is, which the application refuses on the next edit."""
    shop.generate(book(text("title")))
    shop.fill("INSERT INTO book VALUES (1, 'Dune')")
    before = shop.hash()
    shop.generate(book(text("title"), Property("price", FloatType, precision=5, scale=2)))
    for value in ("2.345", "12345.6"):
        result = shop.migrate("--set", f"Book.price={value}")
        assert result["exit_code"] == 2
        assert f"--set Book.price={value}: it does not fit 5 digits with 2 after the point" in str(result["errors"])
    shop.assert_untouched(before)

    shop.generate(book(text("title"), Property("price", FloatType, precision=5, scale=2, default_value=2.345)))
    asked = shop.migrate()
    assert asked["exit_code"] == 2 and "its default in the model is 2.345, which does not fit" in asked["errors"][0]
    shop.assert_untouched(before)
    assert shop.migrate("--set", "Book.price=2.34")["exit_code"] == 0
    assert shop.sql("SELECT price FROM book") == [(2.34,)]


def test_an_answer_longer_than_the_attribute_is_refused(shop):
    shop.generate(book(number("pages")))
    shop.fill("INSERT INTO book VALUES (1, 5)")
    before = shop.hash()
    shop.generate(book(number("pages"), text("code", max_length=2)))

    result = shop.migrate("--set", "Book.code=abc")
    assert result["exit_code"] == 2 and "--set Book.code=abc: more than 2 characters" in str(result)
    shop.assert_untouched(before)

    assert shop.migrate("--set", "Book.code=ab")["exit_code"] == 0
    assert shop.sql("SELECT code FROM book") == [("ab",)]


def test_an_answer_for_an_abstract_class_is_for_its_subclasses(shop):
    """``--rename`` took the class that has the attribute; ``--set`` and ``--drop`` asked for the subclass."""
    def generate(*attributes):
        item = Class("Item", attributes=set(attributes), is_abstract=True)
        book_, film = book(number("pages")), book(number("minutes"), name="Film")
        shop.generate(item, book_, film, generalizations={Generalization(item, book_), Generalization(item, film)})

    generate(text("name"))
    shop.fill("INSERT INTO book (id, name, pages) VALUES (1, 'Dune', 5)",
              "INSERT INTO film (id, name, minutes) VALUES (1, 'Heat', 170)")
    generate(text("name"), text("note"))
    assert shop.migrate("--set", "Item.note=new")["exit_code"] == 0
    assert shop.sql("SELECT note FROM book UNION ALL SELECT note FROM film") == [("new",), ("new",)]

    generate(text("name"))
    assert shop.migrate()["exit_code"] == 2
    assert shop.migrate("--drop", "Item.note")["exit_code"] == 0
    assert "note" not in str(shop.sql("SELECT sql FROM sqlite_master"))
