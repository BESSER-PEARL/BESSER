"""A generated backend keeps the records of its database when the model changes.

Each test does what a person does: generate the app, start it, add records, change the model, generate over the old
version, start again and look at the records. ``database_update.py`` applies what is safe, after a copy of an SQLite
file, and refuses to start when only a person can say what to do; then nothing is changed.

The tests run on SQLite, and on PostgreSQL too when BESSER_TEST_POSTGRESQL_URL names a server where databases can be
created, for example ``postgresql+psycopg2://postgres@127.0.0.1:5432/postgres``.
"""
import contextlib
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
import textwrap
import uuid
import warnings

import pytest
import sqlalchemy as sa

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType, TimeDeltaType,
    TimeType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import forget_app_modules

pytest.importorskip("alembic")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

POSTGRESQL_URL = os.environ.get("BESSER_TEST_POSTGRESQL_URL")
UPDATED = "was changed for this version of the app, and its records are kept"
REFUSED = "was created from an earlier version of the model, and its records do not fit this one"

#: Starts the app as uvicorn does, by importing it, in a process of its own, and sends the requests of standard input.
CLIENT = textwrap.dedent("""
    import json, sys
    import main_api
    from fastapi.testclient import TestClient
    with TestClient(main_api.app, raise_server_exceptions=False) as client:
        for method, path, body in json.load(sys.stdin):
            answer = client.request(method, path, json=body)
            print(json.dumps([answer.status_code, answer.json()]))
""")


def text(name, **options):
    return Property(name, StringType, **options)


def number(name, **options):
    return Property(name, IntegerType, **options)


def cls(name, *attributes):
    return Class(name, attributes=set(attributes))


def enumeration(name, *literals):
    return Enumeration(name, {EnumerationLiteral(literal) for literal in literals})


def link(name, one, many, to_one=(1, 1), to_many=(0, "*")):
    """An association of two (role, class) ends."""
    return BinaryAssociation(name, {Property(one[0], one[1], multiplicity=Multiplicity(*to_one)),
                                    Property(many[0], many[1], multiplicity=Multiplicity(*to_many))})


class App:
    """A folder with a generated backend and its database."""

    def __init__(self, folder, url):
        self.folder, self.url = folder, url
        self.is_sqlite = url is None
        self.file = folder / "data" / "Shop.db"

    def generate(self, *types, associations=(), generalizations=(), constraints=None):
        # Models share no element: a class belongs to one model.
        BackendGenerator(DomainModel("Shop", types=set(types), associations=set(associations),
                                     generalizations=set(generalizations), constraints=constraints),
                         output_dir=str(self.folder)).generate()
        return self

    def process(self):
        """The app in a process of its own."""
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("DATABASE_URL", None)
        return subprocess.Popen([sys.executable, "-c", CLIENT], cwd=self.folder,
                                env=env if self.is_sqlite else {**env, "DATABASE_URL": self.url},
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def start(self, *requests):
        """Start the app, send the requests and stop it: their JSON answers. Sets ``log``, what the app logged."""
        from fastapi.testclient import TestClient

        written = io.StringIO()
        handler = logging.StreamHandler(written)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        handler.addFilter(lambda record: record.name in ("main_api", "database", "database_update")
                          and not record.getMessage().startswith(("Incoming request", "Response status")))
        root, level = logging.getLogger(), logging.getLogger().level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        forget_app_modules()
        try:
            with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                patch.chdir(self.folder)
                patch.syspath_prepend(str(self.folder))
                patch.delenv("DATABASE_URL", raising=False)
                if not self.is_sqlite:
                    patch.setenv("DATABASE_URL", self.url)
                import main_api
                with TestClient(main_api.app, raise_server_exceptions=False) as client:
                    answers = [client.request(method, path, json=body) for method, path, body in requests]
                sys.modules["database"].SessionLocal.kw["bind"].dispose()
        finally:
            forget_app_modules()
            root.removeHandler(handler)
            root.setLevel(level)
            self.log = written.getvalue()
        assert all(answer.status_code == 200 for answer in answers), ([a.text for a in answers], self.log)
        return [answer.json() for answer in answers]

    def refused(self):
        """Start the app, which has to refuse: its message, one line per point. The database is as it was."""
        before = self.dump()
        with pytest.raises(SystemExit) as stopped:
            self.start()
        self.log = stopped.value.code
        assert REFUSED in self.log.splitlines()[0]
        assert self.dump() == before and self.copies() == self.copies_before
        return [line[4:] for line in self.log.splitlines() if line.startswith("  - ")]

    def updated(self, *requests):
        """Start the app, which has to update the database: the answers. ``said`` is its line about it."""
        copies = self.copies()
        answers = self.start(*requests)
        said = [line for line in self.log.splitlines() if UPDATED in line]
        assert len(said) == 1, self.log
        self.said = said[0]
        assert len(self.copies()) == len(copies) + self.is_sqlite
        self.copies_before = self.copies()
        assert self.quiet()
        return answers

    def quiet(self):
        """Whether another start changes nothing and says nothing."""
        before = self.dump()
        self.start()
        lines = [line for line in self.log.splitlines() if not line.startswith("INFO:main_api:")]
        assert lines == [] and self.dump() == before and self.copies() == self.copies_before, self.log
        return True

    def first(self, *requests):
        """The first start, on no database."""
        answers = self.start(*requests)
        assert UPDATED not in self.log
        self.copies_before = self.copies()
        assert self.quiet()
        return answers

    def copies(self):
        return sorted(path.name for path in self.folder.glob("data/*.backup-*.db"))

    @contextlib.contextmanager
    def connection(self):
        engine = sa.create_engine(self.url or f"sqlite:///{self.file}", poolclass=sa.NullPool)
        with engine.begin() as connection:
            yield connection

    def sql(self, statement):
        with self.connection() as connection:
            result = connection.exec_driver_sql(statement)
            return result.all() if result.returns_rows else None

    def primary_key(self, table):
        with self.connection() as connection:
            return set(sa.inspect(connection).get_pk_constraint(table)["constrained_columns"])

    def dump(self):
        """Every table with its columns, constraints and rows."""
        with self.connection() as connection:
            inspector = sa.inspect(connection)
            return {table: (
                sorted((column["name"], str(column["type"]), column["nullable"], str(column["default"]))
                       for column in inspector.get_columns(table)),
                sorted(map(str, inspector.get_foreign_keys(table))),
                sorted(str(sorted(unique["column_names"])) for unique in inspector.get_unique_constraints(table)),
                sorted(map(str, connection.execute(sa.text(f'SELECT * FROM "{table}"')).all())),
            ) for table in inspector.get_table_names()}


@pytest.fixture(params=["sqlite", "postgresql"])
def app(request, tmp_path):
    if request.param == "sqlite":
        yield App(tmp_path, None)
        return
    if not POSTGRESQL_URL:
        pytest.skip("BESSER_TEST_POSTGRESQL_URL is not set")
    server = sa.create_engine(POSTGRESQL_URL, isolation_level="AUTOCOMMIT", poolclass=sa.NullPool)
    name = f"besser_test_{uuid.uuid4().hex}"
    with server.connect() as connection:
        connection.exec_driver_sql(f"CREATE DATABASE {name}")
    try:
        yield App(tmp_path, sa.make_url(POSTGRESQL_URL).set(database=name).render_as_string(hide_password=False))
    finally:
        with server.connect() as connection:
            connection.exec_driver_sql(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def sqlite_app(tmp_path):
    return App(tmp_path, None)


BOOK = ["POST", "/book/", {"title": "Dune"}]
BOOKS = ["GET", "/book/", None]


# ── what is safe is applied, and the records stay ───────────────────────────

def test_an_optional_attribute_and_one_with_a_default(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), text("note", is_optional=True), number("pages", default_value=100),
                     Property("sold", BooleanType, default_value=False)))
    listed, created = app.updated(BOOKS, ["POST", "/book/", {"title": "Emma", "note": "new", "pages": 7}])
    assert listed == [{"id": 1, "title": "Dune", "note": None, "pages": 100, "sold": False}]
    assert (created["id"], created["pages"], created["note"]) == (2, 7, "new")
    assert "added Book.note" in app.said and "added Book.pages (100 in 1 record)" in app.said


def test_twice_in_a_row(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), text("note", is_optional=True))).updated(
        ["PUT", "/book/1/", {"title": "Dune", "note": "first"}])
    app.generate(cls("Book", text("title"), text("note", is_optional=True), number("pages", is_optional=True)))
    [listed] = app.updated(BOOKS)
    assert listed == [{"id": 1, "title": "Dune", "note": "first", "pages": None}]
    if app.is_sqlite:
        assert app.copies() == ["Shop.backup-1.db", "Shop.backup-2.db"]
        with contextlib.closing(sqlite3.connect(app.folder / "data" / "Shop.backup-1.db")) as copy:
            assert copy.execute("SELECT id, title FROM book").fetchall() == [(1, "Dune")]


def test_a_new_class_with_an_optional_link_and_a_link_table(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    book, author, shop = cls("Book", text("title")), cls("Author", text("name")), cls("Shop", text("city"))
    app.generate(book, author, shop, associations=[
        link("writes", ("author", author), ("books", book), to_one=(0, 1)),
        link("sells", ("shops", shop), ("offers", book), to_one=(0, "*"))])
    app.updated()
    author, book, shop, loaded = app.start(
        ["POST", "/author/", {"name": "Herbert"}], ["PUT", "/book/1/", {"title": "Dune", "author": 1}],
        ["POST", "/shop/", {"city": "Esch", "offers": [1]}], ["GET", "/book/1/", None])
    assert loaded["book"]["title"] == "Dune" and loaded["book"]["author_id"] == 1
    assert app.sql("SELECT * FROM sells") == [(1, 1)]
    # The new link is a real one: the author cannot leave a book that names nobody.
    with pytest.raises(sa.exc.IntegrityError):
        with app.connection() as connection:
            if app.is_sqlite:
                connection.exec_driver_sql("PRAGMA foreign_keys = ON")
            connection.exec_driver_sql("DELETE FROM author")


def test_a_longer_text_and_an_attribute_that_becomes_optional_or_required(app):
    app.generate(cls("Book", text("title", max_length=5), text("note"), number("pages", is_optional=True))).first(
        ["POST", "/book/", {"title": "Dune", "note": "n", "pages": 3}])
    app.generate(cls("Book", text("title", max_length=50), text("note", is_optional=True), number("pages")))
    listed, _ = app.updated(BOOKS, ["POST", "/book/", {"title": "A much longer title", "pages": 1}])
    assert listed == [{"id": 1, "title": "Dune", "note": "n", "pages": 3}]
    app.generate(cls("Book", text("title"), text("note", is_optional=True), number("pages")))
    assert len(app.updated(BOOKS)[0]) == 2


def test_a_new_enumeration_value(app):
    app.generate(genre := enumeration("Genre", "NOVEL", "ESSAY"), cls("Book", text("title"), Property("genre", genre))
                 ).first(["POST", "/book/", {"title": "Dune", "genre": "NOVEL"}])
    genre = enumeration("Genre", "NOVEL", "ESSAY", "SCIENCE_FICTION")
    app.generate(genre, cls("Book", text("title"), Property("genre", genre),
                            Property("second", genre, default_value="SCIENCE_FICTION")))
    listed, created = app.updated(BOOKS, ["POST", "/book/", {"title": "Emma", "genre": "SCIENCE_FICTION"}])
    assert [book["genre"] for book in listed] == ["NOVEL"]
    assert listed[0]["second"] == created["genre"] == "SCIENCE_FICTION"


def test_a_class_that_gets_a_subclass(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    book, comic = cls("Book", text("title")), cls("Comic", text("artist"))
    app.generate(book, comic, generalizations=[Generalization(book, comic)])
    app.updated()
    app.start(["POST", "/comic/", {"title": "Tintin", "artist": "Herge"}])
    assert app.sql("SELECT title, type_spec FROM book ORDER BY id") == [("Dune", "book"), ("Tintin", "comic")]
    assert [book["title"] for book in app.start(BOOKS)[0]] == ["Dune", "Tintin"]


def test_a_class_without_records_takes_any_change(app):
    app.generate(cls("Book", text("title"), number("pages")), cls("Tag", text("name"))).first(
        ["POST", "/tag/", {"name": "old"}])
    app.generate(cls("Book", number("title"), text("isbn", is_id=True), Property("published", DateType)),
                 cls("Tag", text("name")))
    app.updated(["POST", "/book/", {"title": 1, "isbn": "x", "published": "2026-01-02"}])
    assert app.start(["GET", "/tag/", None]) == [[{"id": 1, "name": "old"}]]


def test_a_type_changes_where_no_record_has_a_value(app):
    app.generate(cls("Book", text("title"), text("pages", is_optional=True))).first(BOOK)
    app.generate(cls("Book", text("title"), number("pages", is_optional=True)))
    _, listed = app.updated(["POST", "/book/", {"title": "Emma", "pages": 3}], BOOKS)
    assert [book["pages"] for book in listed] == [None, 3]


def test_an_attribute_that_becomes_unique(app):
    app.generate(cls("Book", text("isbn"))).first(["POST", "/book/", {"isbn": "a"}], ["POST", "/book/", {"isbn": "b"}])
    unique = Constraint("one_isbn", None, "context Book inv one_isbn: Book.allInstances()->isUnique(isbn)", "OCL")
    book = cls("Book", text("isbn"))
    unique.context = book
    app.generate(book, constraints={unique})
    app.updated()
    with pytest.raises(sa.exc.IntegrityError):
        app.sql("UPDATE book SET isbn = 'a'")


# ── what is left over stays, and stands in nobody's way ─────────────────────

def test_a_removed_attribute_keeps_its_values_and_does_not_stop_new_records(app):
    app.generate(cls("Book", text("title"), number("pages"), text("note", is_optional=True))).first(
        ["POST", "/book/", {"title": "Dune", "pages": 600}])
    app.generate(cls("Book", text("title")))
    _, listed = app.updated(["POST", "/book/", {"title": "Emma"}], BOOKS)
    assert [book["title"] for book in listed] == ["Dune", "Emma"]
    assert "Book.pages is not in the model any more, and the database keeps its values (1 record)" in app.said
    assert app.sql("SELECT pages FROM book ORDER BY id") == [(600,), (None,)]
    assert "INFO:main_api:Book.pages is not in the model any more" in app.log

    # An attribute added later is not taken for the new name of the one removed before.
    app.generate(cls("Book", text("title"), number("weight", is_optional=True)))
    assert app.updated(BOOKS)[0][0] == {"id": 1, "title": "Dune", "weight": None}
    # The earlier version still works with the database, and a model that has the attribute again gets the values back.
    app.generate(cls("Book", text("title"), number("pages", is_optional=True)))
    assert app.updated(BOOKS)[0][0] == {"id": 1, "title": "Dune", "pages": 600}


def test_a_removed_link_does_not_hold_the_records_it_named(app):
    book, author = cls("Book", text("title")), cls("Author", text("name"))
    app.generate(book, author, associations=[link("writes", ("author", author), ("books", book))]).first(
        ["POST", "/author/", {"name": "Herbert"}], ["POST", "/book/", {"title": "Dune", "author": 1}])
    app.generate(cls("Book", text("title")), cls("Author", text("name")))
    app.updated(["DELETE", "/author/1/", None], ["POST", "/book/", {"title": "Emma"}])
    assert "Book.author is not in the model any more" in app.said
    assert app.sql("SELECT author_id FROM book ORDER BY id") == [(1,), (None,)]


def test_a_removed_class_stays_in_the_database(app):
    app.generate(cls("Book", text("title")), cls("Loan", text("reader"), number("days"))).first(
        ["POST", "/loan/", {"reader": "Ana", "days": 3}])
    app.generate(cls("Book", text("title")))
    app.start()
    assert "INFO:main_api:The database has the table loan, which the app does not use. Its records stay." in app.log
    assert UPDATED not in app.log and app.sql("SELECT reader FROM loan") == [("Ana",)]


def test_a_unique_rule_that_records_break_is_said_until_they_are_corrected(app):
    def book():
        return cls("Book", text("isbn"))

    app.generate(book()).first(["POST", "/book/", {"isbn": "a"}], ["POST", "/book/", {"isbn": "a"}])
    changed = book()
    rule = Constraint("one_isbn", changed, "context Book inv one_isbn: Book.allInstances()->isUnique(isbn)", "OCL")
    app.generate(changed, constraints={rule})
    for _ in range(2):
        app.start(BOOKS)
        assert "Book.isbn is unique in the model now, and 2 records share a value with another" in app.log
    assert UPDATED not in app.log
    app.copies_before = app.copies()
    app.sql("UPDATE book SET isbn = 'b' WHERE id = 2")
    app.updated(BOOKS)


# ── what needs a person: nothing is changed, and the app does not start ─────

def with_book(app, *attributes, record, types=()):
    app.generate(cls("Book", *attributes), *types).first(["POST", "/book/", record])


def test_a_required_attribute_without_a_default(app):
    with_book(app, text("title"), record={"title": "Dune"})
    app.generate(cls("Book", text("title"), number("pages")), cls("Shelf", text("room")))
    assert app.refused() == ["Book.pages is new and required, and 1 record has no value for it: give it a default "
                             "value, or make it optional."]
    # The way out that the message names.
    app.generate(cls("Book", text("title"), number("pages", default_value=0)), cls("Shelf", text("room")))
    assert app.updated(BOOKS) == [[{"id": 1, "title": "Dune", "pages": 0}]]


def test_a_required_link(app):
    with_book(app, text("title"), record={"title": "Dune"})
    book, author = cls("Book", text("title")), cls("Author", text("name"))
    app.generate(book, author, associations=[link("writes", ("author", author), ("books", book))])
    assert app.refused() == ["Book.author is new and required, and 1 record has no value for it: make the link "
                             "optional."]


def test_a_link_that_becomes_required(app):
    def model(app, lower):
        book, author = cls("Book", text("title")), cls("Author", text("name"))
        return app.generate(book, author, associations=[
            link("writes", ("author", author), ("books", book), to_one=(lower, 1))])

    model(app, 0).first(["POST", "/author/", {"name": "Herbert"}], BOOK)
    [problem] = model(app, 1).refused()
    assert problem.startswith("Book.author is required now, and 1 record has no value for it: enter it with the "
                              "previous version")
    model(app, 0).start(["PUT", "/book/1/", {"title": "Dune", "author": 1}])
    model(app, 1).updated(BOOKS)


def test_a_renamed_attribute(app):
    with_book(app, text("title"), number("pages"), record={"title": "Dune", "pages": 600})
    app.generate(cls("Book", text("name"), number("pages")))
    [problem] = app.refused()
    assert problem.startswith("Book.title is not in the model any more, with a value in 1 record, and Book.name is new.")
    assert "besser migrate ." in app.log and "previous version of the app still works" in app.log


def test_a_renamed_class(app):
    with_book(app, text("title"), number("pages"), record={"title": "Dune", "pages": 600})
    app.generate(cls("Volume", text("title"), number("pages")))
    [problem] = app.refused()
    assert problem.startswith("The table book (1 record) is not in the model any more, and Volume is new")


def test_another_type(app):
    with_book(app, text("title"), text("pages"), record={"title": "Dune", "pages": "many"})
    app.generate(cls("Book", text("title"), number("pages")))
    [problem] = app.refused()
    assert problem.startswith("Book.pages has another type now (TEXT before, INTEGER now), and 1 record has a value")


def test_a_shorter_text(app):
    with_book(app, text("title", max_length=50), record={"title": "Foundation"})
    app.generate(cls("Book", text("title", max_length=5)))
    assert app.refused()[0].startswith("Book.title has another type now")
    app.generate(cls("Book", text("title", max_length=10))).updated(BOOKS)


def test_a_removed_enumeration_value_in_use(app):
    genre = enumeration("Genre", "NOVEL", "ESSAY")
    with_book(app, text("title"), Property("genre", genre), types=[genre], record={"title": "Dune", "genre": "NOVEL"})
    genre = enumeration("Genre", "ESSAY", "POEM")
    app.generate(genre, cls("Book", text("title"), Property("genre", genre)))
    assert app.refused() == ["Book.genre has a value in 1 record that Genre does not have any more: give the "
                             "enumeration its old value back."]


def test_a_removed_subclass_in_use(app):
    def model(*names):
        book = cls("Book", text("title"))
        parts = [cls(name, text(name.lower() + "_note", is_optional=True)) for name in names]
        app.generate(book, *parts, generalizations=[Generalization(book, part) for part in parts])

    model("Comic", "Novel")
    app.first(["POST", "/comic/", {"title": "Tintin"}])
    model("Novel")
    assert app.refused() == ["1 record of Book is of the class comic, which is not in the model any more: give the "
                             "model that class back."]


def test_another_identifier_parent_or_link_target(app):
    book, author, shop = cls("Book", text("title")), cls("Author", text("name")), cls("Shop", text("name"))
    app.generate(book, author, shop, associations=[link("by", ("source", author), ("books", book))]).first(
        ["POST", "/author/", {"name": "Herbert"}], ["POST", "/book/", {"title": "Dune", "source": 1}])

    app.generate(cls("Book", text("title"), number("source_id")), cls("Author", text("name", is_id=True)),
                 cls("Shop", text("name")))
    assert app.refused() == ["Author has another identifier or another parent class in the model now, and 1 record "
                             "with the old one."]
    book, author, shop = cls("Book", text("title")), cls("Author", text("name")), cls("Shop", text("name"))
    app.generate(book, author, shop, associations=[link("by", ("source", shop), ("books", book))])
    assert app.refused() == ["Book.source refers to Shop by its id now, and 1 record to Author by its id: give the link "
                             "a new name."]
    item, book = cls("Item", text("code", is_optional=True)), cls("Book", text("title"))
    author, shop = cls("Author", text("name")), cls("Shop", text("name"))
    app.generate(item, book, author, shop, generalizations=[Generalization(item, book)],
                 associations=[link("by", ("source", author), ("books", book))])
    assert app.refused()[0].startswith("Book has another identifier or another parent class")


def test_an_identifier_that_got_shorter(app):
    """Up to 9.0 a class with its own identifier, below a class with a table, had the primary key (id, identifier)."""
    person, employee = cls("Person", text("name")), cls("Employee", text("badge", is_id=True))
    app.generate(person, employee, generalizations=[Generalization(person, employee)])
    source = app.folder / "sql_alchemy.py"
    code = source.read_text(encoding="utf-8")
    [line] = [line for line in code.splitlines() if line.strip().startswith("badge: Mapped")]
    source.write_text(code.replace(line, line.replace("unique=True", "primary_key=True")), encoding="utf-8")
    ben = {"badge": "b1", "name": "Ben", "type_spec": "employee", "id": 1}
    app.first(["POST", "/employee/", {"name": "Ben", "badge": "b1"}])
    assert app.primary_key("employee") == {"id", "badge"}

    source.write_text(code, encoding="utf-8")
    assert app.updated(["GET", "/employee/", None]) == [[ben]]
    assert "Employee has a shorter identifier; Employee.badge is unique now" in app.said
    assert app.primary_key("employee") == {"id"}
    app.quiet()


def test_an_attribute_that_moved_to_the_parent_class(app):
    def model(app, up):
        note = text("note", is_optional=True)
        item, book = cls("Item", text("code"), *([note] if up else [])), cls("Book", *([] if up else [note]))
        return app.generate(item, book, generalizations=[Generalization(item, book)])

    model(app, False).first(["POST", "/book/", {"code": "a", "note": "mine"}])
    [problem] = model(app, True).refused()
    assert problem.startswith("Book.note is not in the model any more, with a value in 1 record, and Item.note is new")


# ── more than one process, failures, and other databases ────────────────────

def test_processes_that_start_together(app):
    """On no database, and on one to update: one process makes the changes, the others wait and find them made."""
    def start_together(count=4):
        processes = [app.process() for _ in range(count)]
        logs = [process.communicate("[]", timeout=120)[1] for process in processes]
        assert [process.returncode for process in processes] == [0] * count, logs
        return sum(UPDATED in log for log in logs)

    app.generate(cls("Book", text("title")), cls("Tag", text("name")))
    assert start_together() == 0
    app.start(BOOK)
    app.generate(cls("Book", text("title"), number("pages", default_value=1)), cls("Tag", text("name")),
                 cls("Shelf", text("room")))
    assert start_together() == 1
    assert app.copies() == (["Shop.backup-1.db"] if app.is_sqlite else [])
    assert app.start(BOOKS) == [[{"id": 1, "title": "Dune", "pages": 1}]]


def test_a_failure_halfway_leaves_the_database_as_it_was(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    before = app.dump()
    app.generate(cls("Book", text("title"), number("pages", default_value=1)), cls("Shelf", text("room")))
    source = app.folder / "database_update.py"
    code = source.read_text(encoding="utf-8")
    source.write_text(code.replace("        again = Comparison(self.connection, self.base)\n",
                                   "        raise CannotChange('no space left')\n"), encoding="utf-8")
    with app.process() as process:
        _, log = process.communicate("[]", timeout=120)
    assert process.returncode == 1 and "could not be changed: no space left" in log and "Traceback" not in log
    assert app.dump() == before and app.copies() == []
    source.write_text(code, encoding="utf-8")
    app.updated(BOOKS)


def test_what_someone_added_to_a_table_stays(sqlite_app):
    app = sqlite_app
    app.generate(cls("Book", text("title")), cls("Note", text("words"))).first(BOOK)
    app.sql("CREATE INDEX my_titles ON book (title)")
    app.sql("CREATE TRIGGER my_log AFTER INSERT ON book BEGIN INSERT INTO note (words) VALUES (new.title); END")
    app.sql("CREATE VIEW my_books AS SELECT title FROM book")
    app.generate(cls("Book", text("title"), number("pages", is_optional=True)), cls("Note", text("words")))
    app.updated(["POST", "/book/", {"title": "Emma"}])
    assert app.sql("SELECT words FROM note") == [("Emma",)]
    assert app.sql("SELECT * FROM my_books ORDER BY title") == [("Dune",), ("Emma",)]
    assert "my_titles" in [row[0] for row in app.sql("SELECT name FROM sqlite_master WHERE type = 'index'")]


def test_a_program_that_writes_to_the_file(sqlite_app):
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), number("pages", default_value=1)))
    source = app.folder / "database_update.py"
    source.write_text(source.read_text(encoding="utf-8").replace("WAIT_SECONDS = 60", "WAIT_SECONDS = 1"),
                      encoding="utf-8")
    with contextlib.closing(sqlite3.connect(app.file, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with app.process() as process:
            _, log = process.communicate("[]", timeout=120)
        other.execute("ROLLBACK")
    assert process.returncode == 1 and "database is locked" in log and "If another program uses the database" in log
    app.updated(BOOKS)


def test_every_type_and_kind_of_link_is_stable(app):
    """A model that does not change: the second start changes nothing, whatever the tables hold."""
    genre = enumeration("Genre", "NOVEL", "ESSAY")
    media, book, comic, person, order = (
        cls("Media", text("name")), cls("Book", *(
            Property(f"{name}{suffix}", kind, **options) for name, kind in {
                "text": StringType, "number": IntegerType, "price": FloatType, "sold": BooleanType, "day": DateType,
                "moment": DateTimeType, "hour": TimeType, "span": TimeDeltaType, "genre": genre}.items()
            for suffix, options in {"_a": {}, "_b": {"is_optional": True}}.items()),
            text("isbn", is_external_id=True), text("short", max_length=8, default_value="it's"),
            Property("made", DateTimeType, default_value="2026-01-02T03:04:05"),
            Property("kind", genre, default_value="ESSAY")),
        cls("Comic", text("artist")), cls("Person", text("email", is_id=True)), cls("Order", text("select")))
    line = AssociationClass("Line", {number("amount")}, link("lines", ("order", order), ("items", book),
                                                             to_one=(0, "*")))
    media.is_abstract = True
    app.generate(genre, media, book, comic, person, order, line, generalizations=[
        Generalization(media, book), Generalization(book, comic)], associations=[
        link("owns", ("owner", person), ("owned", book)), link("reads", ("readers", person), ("read", book), (0, "*")),
        link("follows", ("previous", book), ("next", book), (0, 1), (0, 1)),
        link("chief", ("leader", person), ("team", person), (1, 1)), line.association])
    app.first()


def test_a_database_that_is_never_altered_says_what_differs(tmp_path):
    """MySQL and the others are compared by the names of their columns, and never changed. The line that API clients
    get names the database only."""
    App(tmp_path, None).generate(cls("Book", text("title"), number("pages")))
    script = textwrap.dedent("""
        import sqlite3, sqlalchemy, database_update, sql_alchemy
        sqlite3.connect("old.db").execute("CREATE TABLE book (id INTEGER PRIMARY KEY, title TEXT, isbn TEXT NOT NULL)")
        engine = sqlalchemy.create_engine("sqlite:///old.db")
        # The same tables, reached as a server would be.
        engine.url = sqlalchemy.engine.make_url("mysql+pymysql://admin:secret@db.internal:3306/shop")
        engine.dialect.driver = "pymysql"
        print(database_update.fit_database(engine, sql_alchemy.Base))
        print(sqlalchemy.inspect(sqlalchemy.create_engine("sqlite:///old.db")).get_columns("book")[-1]["name"])
    """)
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    line, last_column = run.stdout.splitlines()
    assert line.startswith("The mysql database shop was created from an earlier version of the model: table book lacks "
                           "column pages; table book still requires column isbn. Existing tables are never altered")
    assert "besser migrate --dry-run" in line and "drop those tables" in line and last_column == "isbn"
    assert not any(secret in line for secret in ("secret", "admin", "db.internal", "3306"))


def test_without_alembic_the_app_says_what_to_install(sqlite_app):
    """An app generated again over an installation of an earlier version, whose packages were not updated."""
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    (app.folder / "alembic.py").write_text("raise ImportError('not installed')", encoding="utf-8")
    app.start(BOOKS)
    assert "pip install" not in app.log  # nothing differs
    app.generate(cls("Book", text("title"), number("pages", default_value=1)))
    with app.process() as process:
        out, log = process.communicate(json.dumps([BOOKS]), timeout=120)
    [[status, answer]] = map(json.loads, out.splitlines())
    said = [line for line in log.splitlines() if "earlier version of the model" in line]
    assert len(said) == 1 and "table book lacks column pages" in said[0] and "install -r requirements.txt" in said[0]
    assert status == 500 and answer["detail"] == said[0]
    (app.folder / "alembic.py").unlink()
    assert app.updated(BOOKS) == [[{"id": 1, "title": "Dune", "pages": 1}]]
