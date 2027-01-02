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
import re
import sqlite3
import subprocess
import sys
import textwrap
import time
import uuid
import warnings
from pathlib import Path

import pytest
import sqlalchemy as sa

from besser.BUML.metamodel.structural import (
    AnyType, AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateTimeType, DateType, DomainModel,
    Enumeration, EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType,
    TimeDeltaType, TimeType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import forget_app_modules

if not os.environ.get("CI"):  # on GitHub a missing Alembic is an error, not a reason to test nothing
    pytest.importorskip("alembic")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

REPO_ROOT = Path(__file__).resolve().parents[3]
POSTGRESQL_URL = os.environ.get("BESSER_TEST_POSTGRESQL_URL")
UPDATED = "was changed for this version of the app, and its records are kept"
KEEP_BOTH = "To keep the old links, give the old one back and add the new one under another name"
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

    def generate(self, *types, associations=(), generalizations=(), constraints=None, renames=()):
        # Models share no element: a class belongs to one model.
        model = DomainModel("Shop", types=set(types), associations=set(associations),
                            generalizations=set(generalizations), constraints=constraints)
        if renames:  # as 'besser model rename' writes them into the model file
            model.renames = list(renames)
        BackendGenerator(model, output_dir=str(self.folder)).generate()
        return self

    def old_records(self, code):
        (self.folder / "old_records.py").write_text(textwrap.dedent(code), encoding="utf-8")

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
                # As process() does. Python takes a .pyc for the source while its size and second of change are the same,
                # and two versions of the model can be generated in one second: the app would start with the earlier one.
                patch.setattr(sys, "dont_write_bytecode", True)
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

    def migrate(self, *arguments):
        """The answer of 'besser migrate'. A server gets the SQL that it prints."""
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))}
        env.pop("DATABASE_URL", None)
        if not self.is_sqlite:
            env["DATABASE_URL"], arguments = self.url, (*arguments, "--dry-run")
        run = subprocess.run([sys.executable, "-m", "besser", "migrate", ".", *arguments, "--json"], cwd=self.folder,
                             env=env, capture_output=True, text=True, timeout=120, check=False)
        answer = json.loads(run.stdout)
        for statement in answer.get("sql") or ():
            self.sql(statement)
        self.copies_before = self.copies()
        return answer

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
            if not self.is_sqlite:  # a lock that the app left behind fails the test, which would wait for ever
                connection.exec_driver_sql("SET LOCAL lock_timeout = '30s'")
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
                sorted(str([bytes(value) if isinstance(value, memoryview) else value for value in row])  # PostgreSQL
                       for row in connection.execute(sa.text(f'SELECT * FROM "{table}"'))),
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


def test_back_to_the_previous_version_and_forward_again(app):
    """The records added by the previous version have no value for what it does not know, and the new one starts."""
    def old():
        return app.generate(cls("Book", text("title")))

    old().first(BOOK)
    new = [text("title"), number("stock", default_value=5), text("code", is_optional=True)]
    app.generate(cls("Book", *new)).updated(["PUT", "/book/1/", {"title": "Dune", "stock": 7}])
    old().updated(["POST", "/book/", {"title": "Emma"}])
    app.generate(cls("Book", *new))
    assert [book["stock"] for book in app.updated(BOOKS)[0]] == [7, 5]

    # Without a default in the database: the model gives one now, or the message does not send back to a version
    # that does not have the attribute.
    old().updated()
    app.sql("UPDATE book SET code = 'x' WHERE id = 1")
    app.generate(cls("Book", text("title"), text("code")))
    assert app.refused() == ["Book.code is required now, and 1 record has no value for it: give it a default value, or "
                             "make it optional."]
    app.generate(cls("Book", text("title"), text("code", default_value="none")))
    assert [book["code"] for book in app.updated(BOOKS)[0]] == ["x", "none"]


def test_back_to_the_version_without_subclasses_and_forward_again(app):
    def model(*parts):
        book = cls("Book", text("title"))
        app.generate(book, *parts, generalizations=[Generalization(book, part) for part in parts])

    model()
    app.first(BOOK)
    model(cls("Comic", text("artist")))
    app.updated()
    model()
    app.updated(["POST", "/book/", {"title": "Emma"}])
    model(cls("Comic", text("artist")))
    assert [book["type_spec"] for book in app.updated(BOOKS)[0]] == ["book", "book"]


def test_a_column_that_someone_added_keeps_its_default(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.sql("ALTER TABLE book ADD COLUMN shelf TEXT DEFAULT 'A:1' NOT NULL")
    app.updated(["POST", "/book/", {"title": "Emma"}])
    app.generate(cls("Book", text("title"), number("pages", is_optional=True))).updated(
        ["POST", "/book/", {"title": "Ulysses"}])
    assert app.sql("SELECT shelf FROM book") == [("A:1",)] * 3
    with pytest.raises(sa.exc.IntegrityError):
        app.sql("UPDATE book SET shelf = NULL")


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

    # A class added later is not taken for the new name of the one removed before.
    app.generate(cls("Book", text("title")), cls("Rental", text("reader"), number("days")))
    app.updated(["POST", "/rental/", {"reader": "Ben", "days": 1}])
    # The class comes back with its records, and removed again it can be the old name of another one.
    app.generate(cls("Book", text("title")), cls("Loan", text("reader"), number("days")))
    assert app.start(["GET", "/loan/", None]) == [[{"id": 1, "reader": "Ana", "days": 3}]]
    app.generate(cls("Book", text("title")), cls("Lease", text("reader"), number("days")))
    app.copies_before = app.copies()
    assert app.refused()[0].startswith("The table loan (1 record) is not in the model any more, and Lease is new")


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
    # It was no rename: the way that the message names keeps the old values.
    assert "start the app once without Book.name, then add it: the old values stay" in problem
    app.generate(cls("Book", number("pages"))).updated()
    app.generate(cls("Book", text("name", is_optional=True), number("pages")))
    assert app.updated(BOOKS) == [[{"id": 1, "name": None, "pages": 600}]]
    assert app.sql("SELECT title FROM book") == [("Dune",)]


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


def test_a_whole_lock_number_that_becomes_a_decimal_one(app):
    with_book(app, number("price"), record={"price": 12})
    app.generate(cls("Book", Property("price", FloatType)))
    _, listed = app.updated(["POST", "/book/", {"price": 1.5}], BOOKS)
    assert [book["price"] for book in listed] == [12.0, 1.5]
    # A decimal number may lose its decimals.
    app.generate(cls("Book", number("price")))
    assert app.refused()[0].startswith("Book.price has another type now")


def test_a_number_that_gets_its_digits(app):
    """A price that gets a precision and a scale once there are records."""
    def price(*digits):
        return cls("Book", Property("price", FloatType, **dict(zip(("precision", "scale"), digits))))

    with_book(app, Property("price", FloatType), record={"price": 19.99})
    app.generate(price(10, 2))
    _, listed = app.updated(["POST", "/book/", {"price": 0.1 + 0.2}], BOOKS)
    assert [book["price"] for book in listed] == [19.99, 0.3]
    app.generate(price(12, 3)).updated()
    for digits in ((12, 1), (3, 2)):  # 19.99 has more digits after the point, or before it
        app.generate(price(*digits))
        assert app.refused()[0].startswith("Book.price has another type now")
        assert "besser migrate" in app.log


@pytest.mark.parametrize("digits, prices", [
    ((10, 2), [19.99, 12, -0.01, 0, 99999999.99, None]), ((20, 2), [123456789012345680, 1234567890123.45]),
    ((17, 16), [0.1234567890123456, 0.1])])
def test_a_number_that_loses_its_digits_again(app, digits, prices):
    """The app did not start, although a number without a precision and a scale holds each of these."""
    def books(**options):
        return cls("Book", text("title"), Property("price", FloatType, is_optional=True, **options))

    records = [{"title": str(number), "price": price} for number, price in enumerate(prices)]
    app.generate(books(precision=digits[0], scale=digits[1])).start(*(["POST", "/book/", book] for book in records))
    _, listed = app.generate(books()).updated(["POST", "/book/", {"title": "new", "price": 1.23456789}], BOOKS)
    assert {book["title"]: book["price"] for book in listed} == {
        **{book["title"]: book["price"] for book in records}, "new": 1.23456789}
    app.start()  # nothing is left to change
    assert UPDATED not in app.log


@pytest.mark.parametrize("value", ["9007199254740993", "-9007199254740993", "0.12345678901234567891", "1e350"])
def test_a_number_that_a_float_does_not_hold_stops_the_start(app, value):
    """Entered with another program: the app itself writes only numbers that a float holds."""
    with_book(app, Property("price", FloatType, precision=400, scale=20), record={"price": 1.5})
    app.sql(f"UPDATE book SET price = {value}")
    app.generate(cls("Book", Property("price", FloatType)))
    if app.is_sqlite and not value.lstrip("-").isdigit():  # it made a float of the number when it was entered
        app.updated()
    else:
        [problem] = app.refused()
        assert problem.startswith("Book.price has another type now (") and "1 record has a value that may not" in problem


def test_a_sum_that_gets_its_digits(app):
    """The app takes 0.1 + 0.2 as 0.3, and did not start when it was stored before the digits."""
    def price(**digits):
        return cls("Book", Property("price", FloatType, **digits))

    with_book(app, Property("price", FloatType), record={"price": 0.1 + 0.2})
    app.generate(price(precision=10, scale=2))
    [[book]] = app.updated(BOOKS)
    assert book["price"] == 0.3


@pytest.mark.parametrize("value", [19.999, 123456789.0])
def test_a_number_with_more_digits_than_it_gets_is_kept(app, value):
    with_book(app, Property("price", FloatType), record={"price": value})
    app.generate(cls("Book", Property("price", FloatType, precision=10, scale=2)))
    assert app.refused()[0].startswith("Book.price has another type now")


@pytest.mark.parametrize("default", [2.345, 12345.6])
def test_a_default_with_more_digits_than_its_attribute_fills_no_record(app, default):
    """SQLite stored 2.35, and 12345.6 as it is."""
    with_book(app, text("title"), record={"title": "Dune"})
    price = Property("price", FloatType, precision=5, scale=2, default_value=default)
    app.generate(cls("Book", text("title"), price))
    [problem] = app.refused()
    assert problem.startswith(f"Book.price is new, and its default in the model is {default}, which has more digits than")
    price = Property("price", FloatType, precision=5, scale=2, default_value=2.5)
    [[book]] = app.generate(cls("Book", text("title"), price)).updated(BOOKS)
    assert book["price"] == 2.5


def test_one_value_that_becomes_a_list(app):
    genre, many = enumeration("Genre", "NOVEL", "ESSAY"), Multiplicity(0, "*")
    values = {"note": (StringType, "red"), "pages": (IntegerType, 600), "price": (FloatType, 0.1 + 0.2),
              "sold": (BooleanType, True), "day": (DateType, "2024-01-31"), "at": (TimeType, "10:20:30"),
              "seen": (DateTimeType, "2024-01-31T10:20:30"), "genre": (genre, "NOVEL")}
    record = {name: value for name, (_, value) in values.items()}
    with_book(app, *(Property(name, type_) for name, (type_, _) in values.items()), types=[genre], record=record)
    app.generate(genre, cls("Book", *(Property(name, type_, multiplicity=many) for name, (type_, _) in values.items())))
    [[book]] = app.updated(BOOKS)
    assert {name: book[name] for name in values} == {name: [value] for name, value in record.items()}


def test_a_decimal_lock_number_in_a_list_keeps_its_digits(sqlite_app):
    """SQLite before 3.53 makes a text of 15 digits of a decimal number: the list is written with all of them."""
    with_book(sqlite_app, Property("price", FloatType), record={"price": 0.1 + 0.2})
    sqlite_app.generate(cls("Book", Property("price", FloatType, multiplicity=Multiplicity(0, "*")))).updated()
    assert sqlite_app.sql("SELECT price FROM book") == [("[0.30000000000000004]",)]


@pytest.mark.parametrize("before, value, now", [
    (IntegerType, 7, BooleanType), (FloatType, 3.7, IntegerType), (IntegerType, 20240131, DateType),
    # A value of any type is stored as bytes, and a list of texts or of any type reads whatever text they become.
    (AnyType, "x", AnyType), (AnyType, 7, StringType), (AnyType, 7, IntegerType),
    (FloatType, 1.5, StringType), (BooleanType, True, StringType), (BooleanType, True, AnyType)])
def test_one_value_that_a_list_of_another_type_does_not_read(app, before, value, now):
    with_book(app, Property("mark", before), record={"mark": value})
    app.generate(cls("Book", Property("mark", now, multiplicity=Multiplicity(0, "*"))))
    [problem] = app.refused()
    assert problem.startswith("Book.mark has another type now")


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
    assert app.refused() == ["Book.genre has a value in 1 record that Genre does not have: give the enumeration that "
                             "value, or, if Book.genre was no Genre before, its old type back."]


MANY = Multiplicity(0, "*")


def test_a_removed_enumeration_value_in_a_list(app):
    """The app started, and every read of the records failed."""
    def genres(*literals):
        genre = enumeration("Genre", *literals)
        return app.generate(genre, cls("Book", Property("genres", genre, multiplicity=MANY)))

    genres("NOVEL", "ESSAY").first(["POST", "/book/", {"genres": ["NOVEL", "ESSAY"]}], ["POST", "/book/", {"genres": []}])
    assert genres("FICTION", "ESSAY").refused() == [
        "Book.genres has a value in 1 record that Genre does not have: give the enumeration that value, or, if "
        "Book.genres was no Genre before, its old type back."]
    assert ("besser migrate" in app.log) == app.is_sqlite  # the SQL for a server renames no literal
    if app.is_sqlite:
        assert "--rename Genre.NOVEL=LITERAL, one of FICTION, ESSAY" in app.migrate()["errors"][0]
        assert app.migrate("--rename", "Genre.NOVEL=FICTION")["changes"] == ["renamed Genre.NOVEL to FICTION in 1 row"]
        assert [book["genres"] for book in app.start(BOOKS)[0]] == [["FICTION", "ESSAY"], []]
    else:
        genres("FICTION", "ESSAY", "NOVEL").start(BOOKS)


@pytest.mark.parametrize("before, value, now", [
    (StringType, "abc", DateType), (StringType, "abc", IntegerType), (IntegerType, 7, StringType),
    (IntegerType, 10 ** 16, TimeDeltaType)])
def test_several_values_of_another_type(app, before, value, now):
    """A list is a text in the database, whatever it holds: nothing said that the type differs."""
    with_book(app, Property("marks", before, multiplicity=MANY), record={"marks": [value]})
    app.generate(cls("Book", Property("marks", now, multiplicity=MANY)))
    assert app.refused() == ["Book.marks has values of another type now, and 1 record has one that does not fit: give it "
                             "its old type back."]
    if app.is_sqlite:
        assert "Book.marks holds" in app.migrate()["errors"][0]


def test_several_values_that_the_new_type_reads(app):
    with_book(app, Property("days", DateType, multiplicity=MANY), record={"days": ["2024-01-31"]})
    app.generate(cls("Book", Property("days", DateTimeType, multiplicity=MANY)))
    assert app.start(BOOKS)[0][0]["days"] == ["2024-01-31T00:00:00"]


@pytest.mark.parametrize("now", [text("tags"), text("tags", max_length=50), number("tags")])
def test_a_list_that_becomes_one_value(app, now):
    """The app showed the list as a text: '["red", "blue"]'."""
    with_book(app, text("tags", multiplicity=MANY), record={"tags": ["red", "blue"]})
    app.generate(cls("Book", Property("tags", now.type, max_length=now.max_length)))
    assert app.refused() == ["Book.tags has one value now, and 1 record has a list from before: let it have several values "
                             "again, or give the attribute with one value a new name."]
    [error] = app.migrate()["errors"]
    assert error.startswith("Book.tags has one value now, and 1 row has a list from before, which 'besser migrate' does")
    # Removed for a while, it is a list still.
    app.generate(cls("Book", number("pages", is_optional=True))).updated()
    app.generate(cls("Book", text("tags", is_optional=True)))
    assert "a list from before" in app.refused()[0]
    app.generate(cls("Book", text("tags", multiplicity=MANY)))
    assert app.updated(BOOKS)[0][0]["tags"] == ["red", "blue"]


def test_a_text_that_looks_like_a_list_is_none(app):
    with_book(app, text("points"), record={"points": '["a", "b"]'})
    app.generate(cls("Book", text("points"), text("tags", multiplicity=MANY)))
    assert app.updated(BOOKS)[0][0]["points"] == '["a", "b"]'
    app.sql("DELETE FROM book")
    app.generate(cls("Book", text("points"), text("tags", is_optional=True)))  # no list is left
    app.start(["POST", "/book/", {"points": "p", "tags": "[x]"}])
    assert app.quiet()


def test_an_enumeration_with_another_name(app):
    """PostgreSQL makes no value of one enumeration from that of another."""
    def book(name, *literals):
        kind = enumeration(name, *literals)
        return app.generate(kind, cls("Book", Property("genre", kind)))

    book("Genre", "NOVEL", "ESSAY").first(["POST", "/book/", {"genre": "NOVEL"}])
    book("Category", "NOVEL", "ESSAY", "POEM").start(["POST", "/book/", {"genre": "POEM"}])
    # PostgreSQL still has the first one, without the new value.
    [_, listed] = book("Genre", "NOVEL", "ESSAY", "POEM").start(["POST", "/book/", {"genre": "POEM"}], BOOKS)
    assert [book["genre"] for book in listed] == ["NOVEL", "POEM", "POEM"]


def test_an_enumeration_that_nothing_used_for_a_while(app):
    genre = enumeration("Genre", "NOVEL")
    app.generate(genre, cls("Book", text("title"), Property("genre", genre, is_optional=True))).first(BOOK)
    app.generate(cls("Book", text("title"))).updated()
    genre = enumeration("Genre", "POEM")
    app.generate(genre, cls("Book", text("title")), cls("Film", Property("genre", genre)))
    assert app.updated(["POST", "/film/", {"genre": "POEM"}])[0]["genre"] == "POEM"


def authors(app, *key, has_parent=False, upper=1, books="Book"):
    """Authors that ``books`` refer to, with another identifier or a parent class."""
    book, author, person = cls(books, text("title")), cls("Author", text("name"), *key), cls("Person", text("email"))
    return app.generate(book, author, *([person] if has_parent else []), associations=[
        link("writes", ("author", author), ("books", book), to_one=(0, upper))],
        generalizations=[Generalization(person, author)] if has_parent else [])


@pytest.mark.parametrize("upper", [1, "*"])
@pytest.mark.parametrize("before, now, author, key", [
    (None, text("isbn", is_id=True), {"isbn": "x"}, "x"),
    (None, "parent", {"email": "h@x"}, 1),
    # The column keeps its name, and gets another type.
    (number("code", is_id=True), text("code", is_id=True), {"code": "x"}, "x"),
    (None, text("id", is_id=True), {"id": "x"}, "x"),
    (text("id", is_id=True), None, {}, 1),
], ids=["identifier", "parent", "type", "own id", "no own id"])
def test_a_class_without_records_that_others_refer_to(app, before, now, author, key, upper):
    """PostgreSQL: 'cannot drop table author because other objects depend on it', or 'foreign key constraint cannot be
    implemented', at every start."""
    def attribute(own):  # models share no element
        return [Property(own.name, own.type, is_id=True)] if isinstance(own, Property) else []

    authors(app, *attribute(before), upper=upper).first(BOOK)
    authors(app, *attribute(now), has_parent=now == "parent", upper=upper).updated()
    author = {"name": "Herbert", **author}
    app.start(["POST", "/author/", author], ["PUT", "/book/1/", {"title": "Dune", "author": key if upper == 1 else [key]}])
    table, column = ("book", "author_id") if upper == 1 else ("writes", "author")
    assert app.sql(f"SELECT {column} FROM {table}") == [(key,)]
    # The link is a real one again.
    with app.connection() as connection:
        assert any(link["referred_table"] == "author" for link in sa.inspect(connection).get_foreign_keys(table))


def test_a_removed_class_that_refers_to_one_without_records(app):
    """In SQLite, the link to a column that is gone would also stop every deletion of an author."""
    authors(app, books="Loan").first(["POST", "/loan/", {"title": "Dune"}])
    app.generate(cls("Author", text("name"), text("isbn", is_id=True)))
    app.updated(["POST", "/author/", {"name": "Herbert", "isbn": "x"}], ["DELETE", "/author/x/", None])
    assert "author_id in the table loan is no link to a record any more" in app.said
    assert app.sql("SELECT title FROM loan") == [("Dune",)]


def test_an_identifier_with_records_whose_enumeration_has_another_name(app):
    """PostgreSQL: 'foreign key constraint cannot be implemented', at every start. Every kind of link to the class: of a
    subclass, of a class to itself, to many, of a removed class, and of one that is new."""
    def shelves(name, other):
        kind = enumeration(name, "NOVEL", "ESSAY")
        shelf, big, book, last = cls("Shelf", Property("kind", kind, is_id=True)), cls("BigShelf", text("size")), cls(
            "Book", text("title")), cls(other, text(other.lower()))
        return app.generate(kind, shelf, big, book, last, generalizations=[Generalization(shelf, big)], associations=[
            link("inside", ("outer", shelf), ("inner", shelf), to_one=(0, 1)),
            link("holds", ("shelves", shelf), ("books", book), to_one=(0, "*")),
            link("lends", ("shelf", shelf), ("lent", last), to_one=(0, 1))])

    shelves("Genre", "Loan").first(
        ["POST", "/shelf/", {"kind": "NOVEL"}], ["POST", "/bigshelf/", {"kind": "ESSAY", "size": "L", "outer": "NOVEL"}],
        ["POST", "/book/", {"title": "Dune", "shelves": ["NOVEL", "ESSAY"]}],
        ["POST", "/loan/", {"loan": "Ana", "shelf": "NOVEL"}])
    [_, big] = shelves("Category", "Sale").updated(
        ["POST", "/sale/", {"sale": "Ben", "shelf": "ESSAY"}], ["GET", "/bigshelf/", None])
    assert [shelf["outer_id"] for shelf in big] == ["NOVEL"]
    assert sorted(app.sql("SELECT shelves FROM holds")) == [("ESSAY",), ("NOVEL",)]
    with app.connection() as connection:
        inspector = sa.inspect(connection)
        linked = {table for table in inspector.get_table_names()
                  if any(key["referred_table"] == "shelf" for key in inspector.get_foreign_keys(table))}
    assert linked == {"shelf", "bigshelf", "holds", "sale"} | ({"loan"} if app.is_sqlite else set())
    assert ("shelf_id in the table loan is no link to a record any more" in app.said) != app.is_sqlite
    assert app.sql("SELECT loan, shelf_id FROM loan") == [("Ana", "NOVEL")]


@pytest.mark.parametrize("before, value, now, shown", [
    (StringType, "NOVEL", "Genre", "NOVEL"), ("Genre", "NOVEL", StringType, "NOVEL"), (IntegerType, 3, FloatType, 3.0)])
def test_an_identifier_of_another_type_that_keeps_its_values(app, before, value, now, shown):
    def model(type_):
        types = [enumeration(type_, "NOVEL")] if isinstance(type_, str) else []
        book, shelf = cls("Book", text("title")), cls("Shelf", Property("code", types[0] if types else type_, is_id=True))
        return app.generate(*types, book, shelf, associations=[link("holds", ("shelf", shelf), ("books", book))])

    model(before).first(["POST", "/shelf/", {"code": value}], ["POST", "/book/", {"title": "Dune", "shelf": value}])
    assert [book["shelf_id"] for book in model(now).updated(BOOKS)[0]] == [shown]


def test_a_new_attribute_with_several_values_gets_its_default(app):
    with_book(app, text("title"), record={"title": "Dune"})
    genre = enumeration("Genre", "NOVEL", "ESSAY")
    app.generate(genre, cls("Book", text("title"), text("tags", multiplicity=Multiplicity(1, "*"), default_value="new"),
                            Property("genres", genre, multiplicity=MANY, default_value="NOVEL")))
    [[book]] = app.updated(BOOKS)
    assert (book["tags"], book["genres"]) == (["new"], ["NOVEL"])
    assert 'added Book.genres (["NOVEL"] in 1 record)' in app.said and 'added Book.tags (["new"] in 1 record)' in app.said


def test_migrate_keeps_what_the_app_left_over(app):
    """It went on only with --drop, or took an attribute that was removed long ago for the old name of a new one."""
    app.generate(cls("Book", text("title"), text("note", default_value="a:b")), cls("Loan", text("reader"))).first(
        ["POST", "/book/", {"title": "Dune", "note": "mine"}], ["POST", "/loan/", {"reader": "Ana"}])
    app.generate(cls("Book", text("title"))).updated()
    app.generate(cls("Book", text("title"), number("pages"), text("isbn")), cls("Rental", text("reader")))
    assert app.refused()
    assert sorted(error.partition(",")[0] for error in app.migrate()["errors"][:-1]) == [
        "Book.isbn is new and required", "Book.pages is new and required"]
    done = app.migrate("--set", "Book.pages=1", "--set", "Book.isbn=x")
    assert done["ok"] and any(warning.startswith("Book.note (1 value) is not in the model, and was left as it is: --drop "
                                                 "Book.note deletes it") for warning in done["warnings"]), done
    assert any(warning.startswith("loan ") and "not a table of the model" in warning for warning in done["warnings"])
    app.start(["POST", "/book/", {"title": "Emma", "pages": 2, "isbn": "y"}])
    assert "INFO:main_api:Book.note is not in the model any more" in app.log
    assert app.sql("SELECT note FROM book ORDER BY id") == [("mine",), ("a:b",)]
    assert app.sql("SELECT reader FROM loan") == [("Ana",)]
    assert app.migrate()["changes"] == []
    # A person can still delete them.
    assert app.migrate("--drop", "Book.note")["changes"] == ["dropped Book.note (2 values)"]
    assert [book["title"] for book in app.start(BOOKS)[0]] == ["Dune", "Emma"]


def test_migrate_keeps_a_link_that_the_app_left_over(app):
    library(app, ("writes", "author", 1)).first(HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}])
    library(app).updated()
    app.generate(cls("Book", text("title"), number("pages")), cls("Author", text("name")))
    assert app.migrate("--set", "Book.pages=1")["changes"] == ["added Book.pages = 1 in 1 row"]
    assert app.sql("SELECT author_id FROM book") == [(1,)] and app.migrate()["changes"] == []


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
                             "with the old one: give it the old one back. To go on with the new one, add it as a class "
                             "with another name beside the old one, start the app, enter the records there, and remove "
                             "the old class later."]
    assert "besser migrate" not in app.log  # it has no answer to this
    book, author, shop = cls("Book", text("title")), cls("Author", text("name")), cls("Shop", text("name"))
    app.generate(book, author, shop, associations=[link("by", ("source", shop), ("books", book))])
    assert app.refused() == ["Book.source refers to Shop by its id now, and 1 record to Author by its id: give the link "
                             "a new name."]
    item, book = cls("Item", text("code", is_optional=True)), cls("Book", text("title"))
    author, shop = cls("Author", text("name")), cls("Shop", text("name"))
    app.generate(item, book, author, shop, generalizations=[Generalization(item, book)],
                 associations=[link("by", ("source", author), ("books", book))])
    assert app.refused()[0].startswith("Book has another identifier or another parent class")


def library(app, *links):
    """Books and authors joined by ``links``: (name, end at the author, upper bound there)."""
    book, author = cls("Book", text("title")), cls("Author", text("name"))
    return app.generate(book, author, associations=[
        link(name, (one, author), (f"{name}_books", book), to_one=(0, upper)) for name, one, upper in links])


HERBERT = ["POST", "/author/", {"name": "Herbert"}]


def test_a_link_to_one_that_becomes_a_link_to_many(app):
    """The app started, and showed an author without books: the links stayed in a column that it does not read."""
    library(app, ("writes", "author", 1)).first(HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}])
    [problem] = library(app, ("writes", "author", "*")).refused()
    assert problem.startswith("Book.author is not in the model any more, with a value in 1 record, and the table writes "
                              f"links the same classes now: the app would not show the old links. {KEEP_BOTH}")
    assert "besser migrate" not in app.log  # it would delete them
    # The way to keep the links ...
    library(app, ("writes", "author", 1), ("signs", "authors", "*")).updated(
        ["PUT", "/book/1/", {"title": "Dune", "author": 1, "authors": [1]}])
    library(app, ("signs", "authors", "*")).updated()
    assert app.start(["GET", "/book/1/", None])[0]["author_ids"] == [1]


def test_a_link_to_many_that_becomes_a_link_to_one(app):
    library(app, ("writes", "author", "*")).first(HERBERT, ["POST", "/book/", {"title": "Dune", "author": [1]}])
    [problem] = library(app, ("writes", "author", 1)).refused()
    assert problem.startswith("The table writes (1 record), which links Author and Book, is not in the model any more, "
                              f"and Book.author links them now: the app would not show the old links. {KEEP_BOTH}")
    # ... and the way to go on without them.
    assert "To go on without them, start the app once with neither, then add the new one." in problem
    library(app).start()
    library(app, ("writes", "author", 1)).updated(["PUT", "/book/1/", {"title": "Dune", "author": 1}])
    assert app.sql("SELECT count(*) FROM writes") == [(1,)]


def test_a_link_that_becomes_a_class(app):
    library(app, ("writes", "author", 1)).first(HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}])
    book, author, contract = cls("Book", text("title")), cls("Author", text("name")), cls("Contract", number("fee"))
    app.generate(book, author, contract, associations=[
        link("of_book", ("book", book), ("contracts", contract)), link("of_author", ("by", author), ("deals", contract))])
    assert "and Contract links the same classes now" in app.refused()[0]
    # A new link to another class says nothing about the old one.
    book, author, shop = cls("Book", text("title")), cls("Author", text("name")), cls("Shop", text("city"))
    app.generate(book, author, shop, associations=[link("sells", ("shop", shop), ("offers", book), to_one=(0, 1))])
    app.updated()


def test_a_link_that_is_in_the_model_again(app):
    """'besser migrate' takes the links back. The message named only the way that shows the books without them."""
    library(app, ("writes", "author", 1)).first(HERBERT, HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}],
                                                ["POST", "/book/", {"title": "Emma", "author": 2}])
    library(app).updated()
    [problem] = library(app, ("writes", "author", 1)).refused()
    assert problem.startswith("Book.author is in the model again, and 2 records still have the link from before. If it "
                              "is the same link, the database has to be told. Check these links then")
    assert "a new one can have its id. Else give the link a new name" in problem and "besser migrate ." in app.log
    # It cannot take back a link to a deleted record.
    library(app).start(["DELETE", "/author/2/", None])
    [problem] = library(app, ("writes", "author", 1)).refused()
    assert "1 of them to a record of Author that was deleted since: give the link a new name" in problem
    assert "besser migrate" not in app.log
    library(app, ("writes", "writer", 1)).updated()


def test_both_ends_of_a_link_table_renamed(app):
    def model(book_end, other_end, other="Tag", name="tagged"):
        classes = {name: cls(name, text("name")) for name in ("Book", "Tag", "Label")}
        app.generate(*classes.values(), associations=[
            link(name, (other_end, classes[other]), (book_end, classes["Book"]), to_one=(0, "*"))])

    model("items", "tags")
    app.first(["POST", "/tag/", {"name": "sf"}], ["POST", "/book/", {"name": "Dune", "tags": [1]}])
    model("things", "labels")
    assert app.refused() == ["The link in the table tagged (1 record) has the end labels and things now, and items and "
                             "tags before. If that was renamed, the database has to be told, or give it its old name "
                             "back."]
    assert "besser migrate ." in app.log
    model("things", "labels", other="Label")
    assert app.refused() == ["The link in the table tagged (1 record) joins other classes now: give it a new name."]
    assert "besser migrate" not in app.log
    model("things", "labels", other="Label", name="marked")
    app.updated()


def test_a_parent_class_that_becomes_abstract(app):
    def model(is_abstract):
        person, student = Class("Person", attributes={text("name")}, is_abstract=is_abstract), cls("Student", text("school"))
        return app.generate(person, student, generalizations=[Generalization(person, student)])

    model(False).first(["POST", "/student/", {"name": "Ana", "school": "Uni"}])
    # In a process of its own: in this one, SQLAlchemy would map the abstract class with those of the next test.
    message = stopped(model(True))
    assert ("  - Person is abstract in the model now, and 1 record of Student has a part in its table, which nothing can "
            "move yet: make Person a class that is not abstract.\n") in message
    assert "besser migrate" not in message
    model(False).start()


def test_an_identifier_that_got_shorter(app):
    """Up to 9.0 a class with its own identifier, below a class with a table, had the primary key (id, identifier)."""
    person, employee = cls("Person", text("name")), cls("Employee", text("badge", is_id=True))
    app.generate(person, employee, generalizations=[Generalization(person, employee)])
    code = as_9_0_made_it(app)
    ben = {"badge": "b1", "name": "Ben", "type_spec": "employee", "id": 1}
    app.first(["POST", "/employee/", {"name": "Ben", "badge": "b1"}])
    assert app.primary_key("employee") == {"id", "badge"}

    (app.folder / "sql_alchemy.py").write_text(code, encoding="utf-8")
    assert app.updated(["GET", "/employee/", None]) == [[ben]]
    assert "Employee has a shorter identifier; Employee.badge is unique now" in app.said
    assert app.primary_key("employee") == {"id"}
    app.quiet()


def staff(app):
    """Employee, with its own identifier below Person, and two classes that link to it."""
    person, employee = cls("Person", text("name")), cls("Employee", text("badge", is_id=True))
    task, project = cls("Task", text("title")), cls("Project", text("code"))
    return app.generate(person, employee, task, project, generalizations=[Generalization(person, employee)], associations=[
        link("does", ("worker", employee), ("tasks", task), to_one=(0, 1)),
        link("staffs", ("members", employee), ("projects", project), to_one=(0, "*"))])


def as_9_0_made_it(app):
    """The code of ``app`` with the primary key (id, identifier). Returns the code of this version."""
    source = app.folder / "sql_alchemy.py"
    code = source.read_text(encoding="utf-8")
    [line] = [line for line in code.splitlines() if line.strip().startswith("badge: Mapped")]
    source.write_text(code.replace(line, line.replace("unique=True", "primary_key=True")), encoding="utf-8")
    return code


def test_a_link_to_a_class_whose_identifier_got_shorter(sqlite_app):
    """SQLite cannot check such a link of version 9.0, to a column that was not unique by itself. PostgreSQL did not
    even create the table."""
    app = staff(sqlite_app)
    code = as_9_0_made_it(app)
    app.first(["POST", "/employee/", {"name": "Ben", "badge": "b1"}], ["POST", "/project/", {"code": "garden"}])

    def records():
        return [app.sql(f"SELECT * FROM {table}") for table in ("person", "employee", "project")]
    before = records()
    with pytest.raises(sa.exc.OperationalError, match="foreign key mismatch"):
        app.sql("PRAGMA foreign_key_check")

    (app.folder / "sql_alchemy.py").write_text(code, encoding="utf-8")
    app.updated(["POST", "/task/", {"title": "Dig", "worker": "b1"}])
    assert records() == before
    assert app.sql("SELECT title, worker_id FROM task") == [("Dig", "b1")]
    assert app.sql("PRAGMA foreign_key_check") == []


def test_a_link_to_nobody_in_a_table_that_could_not_be_checked(sqlite_app):
    """Another program can have written what the app could not: a link to a missing record is no reason to go on."""
    app = staff(sqlite_app)
    code = as_9_0_made_it(app)
    app.start(["POST", "/employee/", {"name": "Ben", "badge": "b1"}])
    app.sql("INSERT INTO task (title, worker_id) VALUES ('Dig', 'nobody')")
    before = app.dump()
    (app.folder / "sql_alchemy.py").write_text(code, encoding="utf-8")
    assert "could not be changed: its tables would still differ from the model: records refer to missing ones" in stopped(app)
    assert app.dump() == before and app.copies() == []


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

    app.generate(cls("Book", text("title"), text("tags", multiplicity=MANY)), cls("Tag", text("name")))
    assert start_together() == 0
    app.start(BOOK)
    app.generate(cls("Book", text("title"), text("tags", multiplicity=MANY), text("notes", multiplicity=MANY),
                     number("pages", default_value=1)), cls("Tag", text("name")), cls("Shelf", text("room")))
    assert start_together() == 1
    assert app.copies() == (["Shop.backup-1.db"] if app.is_sqlite else [])
    assert app.start(BOOKS) == [[{"id": 1, "title": "Dune", "tags": [], "notes": [], "pages": 1}]]


@pytest.mark.skipif(not POSTGRESQL_URL, reason="BESSER_TEST_POSTGRESQL_URL is not set")
@pytest.mark.parametrize("app", ["postgresql"], indirect=True)
def test_a_start_while_another_process_changes_the_tables(app):
    """It read the note of the attributes with several values, then waited for a table with the note in its hands, which
    the other process has to make again: 'deadlock detected'."""
    app.generate(cls("Book", text("title"), text("tags", multiplicity=MANY))).first(BOOK)
    lock_number = re.search(r"^LOCK_NUMBER = (\d+)$", (app.folder / "database_update.py").read_text(encoding="utf-8"), re.M)[1]
    with app.process() as process:
        with app.connection() as other:
            other.exec_driver_sql(f"SELECT pg_advisory_xact_lock({lock_number})")
            other.exec_driver_sql("LOCK TABLE book IN ACCESS EXCLUSIVE MODE")
            process.stdin.write("[]")
            process.stdin.close()
            process.stdin = None  # communicate would close it again
            until = time.monotonic() + 60
            while not other.exec_driver_sql("SELECT 1 FROM pg_locks WHERE NOT granted").first():
                assert time.monotonic() < until and process.poll() is None
                time.sleep(0.1)
            other.exec_driver_sql("SET LOCAL lock_timeout = '2s'")
            other.exec_driver_sql("DROP VIEW besser_lists")
        _, log = process.communicate(timeout=120)
    assert process.returncode == 0, log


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


def test_starts_that_are_cut_off_leave_one_copy(sqlite_app):
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), number("pages", default_value=1)))
    source = app.folder / "database_update.py"
    code = source.read_text(encoding="utf-8")
    source.write_text(code.replace("        again = Comparison(self.connection, self.base)\n", "        os._exit(9)\n"),
                      encoding="utf-8")
    for _ in range(2):
        with app.process() as process:
            process.communicate("[]", timeout=120)
        assert process.returncode == 9 and app.copies() == ["Shop.backup-1.db"]
    # A failure does not take the copy of an earlier start with it.
    source.write_text(code.replace("        again = Comparison(self.connection, self.base)\n",
                                   "        raise CannotChange('no space left')\n"), encoding="utf-8")
    with pytest.raises(SystemExit, match="no space left"):
        app.start()
    assert app.copies() == ["Shop.backup-1.db"]
    source.write_text(code, encoding="utf-8")
    assert app.start(BOOKS) == [[{"id": 1, "title": "Dune", "pages": 1}]]
    assert app.copies() == ["Shop.backup-1.db"] and "Shop.backup-1.db" in app.log


def test_a_file_that_can_only_be_read(sqlite_app):
    """Noting that a class was removed is no reason to refuse."""
    app = sqlite_app
    app.generate(cls("Book", text("title")), cls("Tag", text("name"))).first(["POST", "/tag/", {"name": "old"}])
    app.generate(cls("Book", text("title")))
    app.file.chmod(0o400)
    app.start(BOOKS)
    assert "The database has the table tag" in app.log


def test_an_app_that_was_started_from_the_folder_above(sqlite_app):
    """Version 9.0 said to start it as ``python library_api/main_api.py``. The README says where the records are."""
    app = sqlite_app
    app.folder = app.folder / "api"
    app.file = app.folder / "data" / "Shop.db"
    app.generate(cls("Book", text("title")))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(app.folder)}
    env.pop("DATABASE_URL", None)
    subprocess.run([sys.executable, "-c", CLIENT], cwd=app.folder.parent, env=env, input=json.dumps([BOOK]), text=True,
                   check=True, capture_output=True, timeout=120)

    readme = " ".join((app.folder / "README.md").read_text(encoding="utf-8").split())
    assert ("If you started the app from another folder before, your records are in the folder `data` there: move it "
            "here, or start the app from there again.") in readme
    (app.folder.parent / "data").rename(app.folder / "data")
    assert app.start(BOOKS) == [[{"id": 1, "title": "Dune"}]]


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


@pytest.mark.skipif(not POSTGRESQL_URL, reason="BESSER_TEST_POSTGRESQL_URL is not set")
def test_a_table_of_another_owner_holds_nothing_up(tmp_path):
    """PostgreSQL lets only its owner mark a table."""
    server = sa.create_engine(POSTGRESQL_URL, isolation_level="AUTOCOMMIT", poolclass=sa.NullPool)
    name = f"besser_test_{uuid.uuid4().hex}"
    url = sa.make_url(POSTGRESQL_URL).set(database=name)
    with server.connect() as connection:
        connection.exec_driver_sql(f"CREATE ROLE {name} LOGIN PASSWORD '{name}'")
        connection.exec_driver_sql(f"CREATE DATABASE {name} OWNER {name}")
    try:
        app = App(tmp_path, url.set(username=name, password=name).render_as_string(hide_password=False))
        app.generate(cls("Book", text("title"))).first(BOOK)
        with sa.create_engine(url, poolclass=sa.NullPool).begin() as connection:
            connection.exec_driver_sql("CREATE TABLE log AS SELECT 1 AS id")
            connection.exec_driver_sql(f"GRANT SELECT ON log TO {name}")
        app.generate(cls("Book", text("title"), number("pages", default_value=1)))
        assert app.start(BOOKS) == [[{"id": 1, "title": "Dune", "pages": 1}]]
        assert UPDATED in app.log and "log could not be marked" in app.log
    finally:
        with server.connect() as connection:
            connection.exec_driver_sql(f"DROP DATABASE {name} WITH (FORCE)")
            connection.exec_driver_sql(f"DROP ROLE {name}")


def test_the_tables_of_the_accounts_are_not_said_to_be_unused(sqlite_app):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    app = sqlite_app
    for note in ([], [text("note", is_optional=True)], []):
        BackendGenerator(DomainModel("Shop", types={cls("Book", text("title"), *note)}), output_dir=str(app.folder),
                         accounts=True).generate()
        app.start()
        app.sql("INSERT OR IGNORE INTO besser_account VALUES (1, 'ana', 'x', 'admin', '2026-01-02 03:04:05')")
        app.start()
        assert "besser_" not in app.log
    assert app.sql("SELECT username FROM besser_account") == [("ana",)]


def test_numbers_that_are_not_given_again(sqlite_app):
    """AUTOINCREMENT, in a table that someone made."""
    app = sqlite_app
    app.generate(cls("Book", text("title")))
    app.file.parent.mkdir()
    app.sql("CREATE TABLE book (id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL)")
    app.sql("INSERT INTO book (id, title) VALUES (1, 'Dune'), (7, 'Emma')")
    app.sql("DELETE FROM book WHERE id = 7")
    app.generate(cls("Book", text("title"), number("pages", is_optional=True)))
    assert app.updated(BOOK)[0]["id"] == 8


@pytest.mark.parametrize("lock", ["IMMEDIATE", "EXCLUSIVE"])
def test_a_program_that_writes_to_the_file(sqlite_app, lock):
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), number("pages", default_value=1)))
    source = app.folder / "database_update.py"
    source.write_text(source.read_text(encoding="utf-8").replace("WAIT_SECONDS = 60", "WAIT_SECONDS = 1"),
                      encoding="utf-8")
    with contextlib.closing(sqlite3.connect(app.file, isolation_level=None)) as other:
        other.execute(f"BEGIN {lock}")
        with app.process() as process:
            _, log = process.communicate("[]", timeout=120)
        other.execute("ROLLBACK")
    assert process.returncode == 1 and "database is locked" in log and "If another program uses the database" in log
    assert "Traceback" not in log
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


def stopped(app):
    """Start the app in a process of its own. It has to stop: its message. The database is as it was."""
    before = app.dump()
    with app.process() as process:
        _, message = process.communicate("[]", timeout=120)
    assert process.returncode == 1 and "Traceback" not in message, message
    assert app.dump() == before
    return message


def stopped_without_alembic(app):
    (app.folder / "alembic.py").write_text("raise ImportError('not installed')", encoding="utf-8")
    message = stopped(app)
    (app.folder / "alembic.py").unlink()
    assert "install -r requirements.txt" in message
    return message


def test_without_alembic_a_renamed_class_does_not_start_empty(app):
    """/volume/ answered 200 [], and the first new volume took the place of the first book."""
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Volume", text("title")))
    message = stopped_without_alembic(app)
    assert "it has no table volume; its table book has records and is not in the model" in message
    assert app.refused()[0].startswith("The table book (1 record) is not in the model any more, and Volume is new")


def test_without_alembic_links_are_not_hidden(app):
    """The start made the new link table, so with Alembic installed nothing said later that the links were gone."""
    library(app, ("writes", "author", 1)).first(HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}])
    library(app, ("writes", "author", "*"))
    assert "the link author_id of its table book has values and is not in the model" in stopped_without_alembic(app)
    assert KEEP_BOTH in app.refused()[0]
    library(app)
    assert "the link author_id of its table book" in stopped_without_alembic(app)


def test_without_alembic_a_link_to_another_class_is_not_followed(app):
    """The person of number 1 got the books of the author of number 1."""
    def generate(to, *key):
        author, person, book = cls("Author", text("name", is_id="author" in key)), cls("Person", text("name")), cls("Book", text("title"))
        app.generate(author, person, book, associations=[
            link("writes", ("author", person if to == "Person" else author), ("books", book))])

    generate("Author")
    app.first(HERBERT, ["POST", "/person/", {"name": "Paul"}], ["POST", "/book/", {"title": "Dune", "author": 1}])
    generate("Person")
    said = "the link author_id of its table book has values and refers to author.id, which it does not in the model"
    assert said in stopped_without_alembic(app)
    generate("Author", "author")  # the name is the identifier now
    assert said in stopped_without_alembic(app)
    generate("Author")
    (app.folder / "alembic.py").write_text("raise ImportError('not installed')", encoding="utf-8")
    assert app.start(BOOKS)[0][0]["author_id"] == 1  # the model it was made from still starts


def test_without_alembic_a_new_database_and_a_known_one_start(app):
    (app.folder / "alembic.py").write_text("raise ImportError('not installed')", encoding="utf-8")

    def answers(*requests):
        with app.process() as process:
            out, log = process.communicate(json.dumps(requests), timeout=120)
        assert process.returncode == 0, log
        return [json.loads(line)[1] for line in out.splitlines()]

    library(app, ("writes", "author", 1))
    assert answers(HERBERT, ["POST", "/book/", {"title": "Dune", "author": 1}], BOOKS)[-1][0]["author_id"] == 1
    (app.folder / "alembic.py").unlink()
    app.generate(cls("Book", text("title"))).start()  # says that the class and the link are left over
    (app.folder / "alembic.py").write_text("raise ImportError('not installed')", encoding="utf-8")
    assert answers(BOOKS) == [[{"id": 1, "title": "Dune"}]]


def test_a_model_with_another_name(sqlite_app):
    """The file has the name of the model: the app made a new one, and answered []."""
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    app.generate(cls("Book", text("title"), number("pages", is_optional=True))).updated()
    data = app.folder / "data"

    def named(name):
        BackendGenerator(DomainModel(name, types={cls("Book", text("title"), number("pages", is_optional=True))}),
                         output_dir=str(app.folder)).generate()

    named("Bookshop")
    with pytest.raises(SystemExit) as stopped:
        app.start()
    message = stopped.value.code
    assert "There is no database Bookshop.db in the folder data, which has Shop.db, with records." in message
    assert "rename its file to Bookshop.db" in message and "set DATABASE_URL" in message
    assert sorted(file.name for file in data.iterdir()) == ["Shop.backup-1.db", "Shop.db"]
    # Another app in the same folder: an empty file, or a file of its own choice.
    (data / "Bookshop.db").touch()
    assert app.start(BOOKS) == [[]]
    (data / "Bookshop.db").unlink()
    app.is_sqlite, app.url = False, "sqlite:///./data/mine.db"
    assert app.start(BOOKS) == [[]]
    (data / "mine.db").unlink()
    app.is_sqlite, app.url = True, None
    # The same app.
    (data / "Shop.db").rename(data / "Bookshop.db")
    assert [book["title"] for [book] in app.start(BOOKS)] == ["Dune"]
    # What a refusal says about starting with an empty database holds: a copy or a file put aside is no other database.
    (data / "Bookshop.db").rename(data / "Bookshop.db.old")
    (data / "notes.db").write_text("no database", encoding="utf-8")
    assert app.start(BOOKS) == [[]]


# ── old_records.py, and the renames that the model notes ────────────────────

SPLIT = """
    import sqlalchemy as sa

    def update(connection):
        for column in ("first", "last"):
            connection.execute(sa.text(f"ALTER TABLE person ADD COLUMN {column} VARCHAR"))
        for id, name in connection.execute(sa.text("SELECT id, name FROM person")).all():
            first, _, last = name.partition(" ")
            connection.execute(sa.text("UPDATE person SET first = :first, last = :last WHERE id = :id"),
                               {"id": id, "first": first, "last": last})
"""
PERSON = ["POST", "/person/", {"name": "Ada Lovelace"}]
PERSONS = ["GET", "/person/", None]


def split(app):
    app.generate(cls("Person", text("name"))).first(PERSON, ["POST", "/person/", {"name": "Alan Turing"}])
    return app.generate(cls("Person", text("first"), text("last")))


def test_own_code_splits_a_field_once(app):
    split(app).refused()  # both are required, and nothing tells their values
    assert "update(connection) in old_records.py" in app.log
    app.old_records(SPLIT)
    [listed] = app.updated(PERSONS)
    assert [(one["first"], one["last"]) for one in listed] == [("Ada", "Lovelace"), ("Alan", "Turing")]
    assert "ran old_records.py" in app.said
    if app.is_sqlite:
        with contextlib.closing(sqlite3.connect(app.folder / "data" / "Shop.backup-1.db")) as copy:
            assert [name for _, name in copy.execute("SELECT id, name FROM person")] == ["Ada Lovelace", "Alan Turing"]
    # What is entered since is not split again, also not by a later change of the model.
    app.start(["PUT", "/person/1/", {"first": "Augusta", "last": "King"}])
    app.generate(cls("Person", text("first"), text("last"), text("note", is_optional=True)))
    [listed] = app.updated(PERSONS)
    assert listed[0]["first"] == "Augusta" and "old_records" not in app.said


def test_a_new_database_starts_without_the_own_code(app):
    app.old_records("def update(connection): raise ValueError('not for a new database')")
    app.generate(cls("Person", text("first"))).first(["POST", "/person/", {"first": "Ada"}])
    app.generate(cls("Person", text("first"), text("note", is_optional=True))).updated()


@pytest.mark.parametrize("code, says", [
    (SPLIT + "        connection.execute(sa.text('UPDATE person SET nope = 1'))", "in line 11: "),
    (SPLIT + "        raise KeyError('last')", "old_records.py failed in line 11: KeyError: 'last'"),
    (SPLIT + "        connection.commit()", "must not commit or roll back"),
    ("def other(connection): pass", "it has no function update(connection)"),
    ("def update(connection) pass", "SyntaxError"),
    ("import no_such_module", "ModuleNotFoundError: No module named 'no_such_module'"),
    # It ran, and the records still have no value.
    ("def update(connection): pass", "Person.last is new and required, and 2 records have no value for it"),
    ("import sys\ndef update(connection): sys.exit('stop here')", "stop here"),
])
def test_when_the_own_code_fails_the_records_are_as_before(app, code, says):
    split(app).old_records(code)
    before = app.dump()
    with pytest.raises(SystemExit) as stopped:
        app.start()
    assert says in stopped.value.code and app.dump() == before and app.copies() == []
    assert "its content changed" not in stopped.value.code  # its first content
    app.old_records(SPLIT)
    assert app.updated(PERSONS)[0][1]["last"] == "Turing"


SCRIPT = """
    def update(connection):
        connection.connection.executescript(
            "ALTER TABLE person ADD COLUMN first VARCHAR; ALTER TABLE person ADD COLUMN last VARCHAR;"
            "UPDATE person SET first = name, last = name, name = '';{more}")
"""


@pytest.mark.parametrize("code, says", [
    (SCRIPT.format(more="UPDATE person SET nope = 1;"), "old_records.py failed in line 3: OperationalError: no such column: nope"),
    (SCRIPT.format(more="") + "        raise ValueError('late')", "old_records.py failed in line 6: ValueError: late"),
    (SCRIPT.format(more="") + "        raise SystemExit('stop here')", "stop here"),
    (SCRIPT.format(more="UPDATE person SET last = NULL;"), "Person.last is required now, and 2 records have no value for it"),
    (SPLIT + "        connection.execute(sa.text('COMMIT'))\n        raise ValueError('late')", "ValueError: late"),
])
def test_when_the_own_code_commits_and_fails_the_copy_stays(sqlite_app, code, says):
    """Before: the copy was deleted, and the message said that nothing was changed."""
    split(sqlite_app).old_records(code)
    before = sqlite_app.dump()
    with pytest.raises(SystemExit) as stopped:
        sqlite_app.start()
    copy = sqlite_app.folder / "data" / "Shop.backup-1.db"
    assert says in stopped.value.code and f"As it was before: {copy}" in stopped.value.code
    assert "Nothing was changed" not in stopped.value.code and "still works" not in stopped.value.code
    half, saved = sqlite_app.dump(), copy.read_bytes()
    assert half != before

    # The next start takes neither the changed records nor another copy, also with code that would run now.
    for again in (code, "def update(connection): pass"):
        sqlite_app.old_records(again)
        with pytest.raises(SystemExit) as stopped:
            sqlite_app.start()
        assert f"As it was before: {copy}" in stopped.value.code and "Nothing was changed" not in stopped.value.code
        assert sqlite_app.dump() == half and sqlite_app.copies() == [copy.name] and copy.read_bytes() == saved

    copy.replace(sqlite_app.file)
    assert sqlite_app.dump() == before
    sqlite_app.old_records(SPLIT)
    assert sqlite_app.updated(PERSONS)[0][1]["last"] == "Turing"


def test_when_the_own_code_commits_nothing_and_fails_all_is_as_before(sqlite_app):
    split(sqlite_app).old_records("def update(connection): connection.connection.executescript('nonsense;')")
    before = sqlite_app.dump()
    for _ in range(2):
        with pytest.raises(SystemExit) as stopped:
            sqlite_app.start()
        assert "Nothing was changed" in stopped.value.code and "still works with this database" in stopped.value.code
        assert sqlite_app.dump() == before and sqlite_app.copies() == []


@pytest.mark.skipif(not POSTGRESQL_URL, reason="BESSER_TEST_POSTGRESQL_URL is not set")
@pytest.mark.parametrize("app", ["postgresql"], indirect=True)
def test_own_code_that_changes_an_enumeration_that_also_gets_a_value(app):
    """The value is added on a second connection, which waited for ever for the transaction of its own process."""
    def book(*literals):
        genre = enumeration("Genre", *literals)
        return app.generate(genre, cls("Book", text("title"), Property("genre", genre)))

    book("NOVEL", "ESSAY").first(["POST", "/book/", {"title": "Dune", "genre": "NOVEL"}])
    before = app.dump()
    book("STORY", "ESSAY", "POEM")
    app.old_records("""
        def update(connection):
            connection.exec_driver_sql("ALTER TYPE genre RENAME VALUE 'NOVEL' TO 'STORY'")
    """)
    source = app.folder / "database_update.py"
    code = source.read_text(encoding="utf-8")
    source.write_text(code.replace("WAIT_SECONDS = 60\n", "WAIT_SECONDS = 1\n"), encoding="utf-8")
    with app.process() as process:
        try:
            _, log = process.communicate("[]", timeout=60)
        finally:
            process.kill()
    assert process.returncode == 1 and "lock timeout" in log, log
    assert "start the app once without the new value in the model, then add it" in log
    assert app.dump() == before
    # One after the other, both are made.
    book("STORY", "ESSAY")
    assert app.updated(BOOKS)[0][0]["genre"] == "STORY"
    book("STORY", "ESSAY", "POEM")
    app.updated(["POST", "/book/", {"title": "Emma", "genre": "POEM"}])


def test_own_code_that_leaves_a_link_to_nothing_is_refused(sqlite_app):
    def shop(*more):
        author = cls("Author", text("name"))
        book = cls("Book", text("title"), *more)
        return {"types": (author, book), "links": [link("writes", ("author", author), ("books", book))]}

    def generate(*more):
        made = shop(*more)
        sqlite_app.generate(*made["types"], associations=made["links"])

    generate()
    sqlite_app.first(["POST", "/author/", {"name": "Herbert"}], ["POST", "/book/", {"title": "Dune", "author": 1}])
    generate(text("note", is_optional=True))
    sqlite_app.old_records("def update(connection): connection.exec_driver_sql('DELETE FROM author')")
    before = sqlite_app.dump()
    with pytest.raises(SystemExit, match="after old_records.py, records refer to missing ones"):
        sqlite_app.start()
    assert sqlite_app.dump() == before and sqlite_app.copies() == []


def test_own_code_for_a_database_that_fits_waits_for_the_change_and_says_so(app):
    app.generate(cls("Person", text("name"))).first(PERSON)
    app.old_records(SPLIT)
    before = app.dump()
    for _ in range(2):  # each start says it, and changes nothing
        assert app.start(PERSONS) == [[{"id": 1, "name": "Ada Lovelace"}]]
        assert "old_records.py did not run, as the" in app.log and app.dump() == before and app.copies() == []
    app.generate(cls("Person", text("first"), text("last")))
    assert app.updated(PERSONS) == [[{"id": 1, "first": "Ada", "last": "Lovelace"}]]


def test_own_code_that_waits_is_not_noted_with_a_rename(app):
    app.generate(cls("Book", text("title"), text("note"))).first(["POST", "/book/", {"title": "Dune", "note": "old"}])
    renames = [("Book.title", "x"), ("Book.note", "title"), ("Book.x", "note")]
    app.old_records("def update(connection): connection.exec_driver_sql(\"UPDATE book SET title = 'ran'\")")
    app.generate(cls("Book", text("title"), text("note")), renames=renames)
    assert app.start(BOOKS) == [[{"id": 1, "title": "old", "note": "Dune"}]] and "old_records.py did not run" in app.log
    app.generate(cls("Book", text("title"), text("note"), text("more", is_optional=True)), renames=renames)
    assert app.updated(BOOKS)[0][0]["title"] == "ran"


def test_a_refusal_says_that_own_code_runs_once(app):
    """It was there when the database was made, so it is of an earlier change."""
    app.old_records(SPLIT)
    split(app).refused()
    assert "It runs once for each content, and then all of it: replace what was for an earlier change." in app.log
    app.old_records(SPLIT + "    # again")
    assert app.updated(PERSONS)[0][0]["first"] == "Ada"


def test_own_code_that_ran_and_was_changed_says_why_it_runs_again(app):
    """As after a rename of a column that it made, when the name is changed in it too."""
    split(app).old_records(SPLIT)
    app.updated()
    app.generate(cls("Person", text("given"), text("last")), renames=[("Person.first", "given")])
    app.old_records(SPLIT.replace("first", "given"))
    before = app.dump()
    with pytest.raises(SystemExit) as stopped:
        app.start()
    assert "It ran because its content changed: if it is for an earlier change of the model, remove the file" in stopped.value.code
    assert app.dump() == before
    (app.folder / "old_records.py").unlink()
    assert [one["given"] for one in app.updated(PERSONS)[0]] == ["Ada", "Alan"]


def test_renames_keep_the_records_and_their_links(app):
    """A parent class, its subclass, attributes of both, a link to one and a link to many."""
    def generate(parent, child, title, pages, author, writers, **options):
        person = cls("Author", text("name"))
        book, comic = cls(parent, text(title)), cls(child, number(pages))
        app.generate(person, book, comic, generalizations=[Generalization(book, comic)], associations=[
            link("writes", (author, person), ("books", book)),
            link("liked", (writers, person), ("likes", book), to_one=(0, "*"))], **options)

    generate("Book", "Comic", "title", "pages", "author", "fans")
    app.first(["POST", "/author/", {"name": "Herge"}],
              ["POST", "/comic/", {"title": "Tintin", "pages": 62, "author": 1, "fans": [1]}])
    generate("Volume", "Strip", "name", "length", "writer", "followers", renames=[
        ("Book", "Volume"), ("Volume.title", "label"), ("Comic", "Strip"), ("Volume.label", "name"),
        ("Strip.pages", "length"), ("Volume.author", "writer"), ("liked.fans", "followers")])
    loaded, listed = app.updated(["GET", "/strip/1/", None], ["GET", "/volume/", None])
    assert (loaded["strip"]["name"], loaded["strip"]["length"], loaded["strip"]["writer_id"]) == ("Tintin", 62, 1)
    assert listed[0]["type_spec"] == "strip" and app.sql("SELECT likes, followers FROM liked") == [(1, 1)]
    assert "renamed Book to Volume; renamed Comic to Strip; renamed Volume.title to label" in app.said
    assert "not in the model" not in app.said and "added" not in app.said


def test_a_name_that_is_free_again_is_not_taken_for_the_old_one(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    renames = [("Book.title", "name"), ("Book", "Volume")]
    app.generate(cls("Volume", text("name")), renames=renames).updated()
    app.generate(cls("Volume", text("name"), text("title", is_optional=True)), cls("Book", text("title")),
                 renames=renames)
    app.updated(["POST", "/book/", {"title": "Emma"}])
    # Two names that change places, and a class that takes a name given up before.
    renames += [("Volume.name", "old"), ("Volume.title", "name"), ("Volume.old", "title"), ("Volume", "Work"),
                ("Book", "Volume")]
    app.generate(cls("Work", text("title"), text("name", is_optional=True)), cls("Volume", text("title")),
                 renames=renames)
    works, volumes = app.updated(["GET", "/work/", None], ["GET", "/volume/", None])
    assert works == [{"id": 1, "title": "Dune", "name": None}] and volumes == [{"id": 1, "title": "Emma"}]


def test_two_names_that_change_places_when_nothing_else_differs(app):
    app.generate(cls("Book", text("title"), text("note"))).first(["POST", "/book/", {"title": "Dune", "note": "old"}])
    renames = [("Book.title", "x"), ("Book.note", "title"), ("Book.x", "note")]
    app.generate(cls("Book", text("title"), text("note")), renames=renames)
    assert app.updated(BOOKS) == [[{"id": 1, "title": "old", "note": "Dune"}]]
    # A rename that the database has nothing for changes nothing, and leaves no copy.
    app.generate(cls("Book", text("title"), text("note")), renames=[*renames, ("Book.gone", "title")])
    assert app.quiet()


def test_a_rename_of_an_abstract_class_and_of_an_attribute_with_several_values(app):
    def generate(parent, tags, **options):
        item = Class(parent, attributes={text(tags, multiplicity=Multiplicity(0, "*"))}, is_abstract=True)
        book = cls("Book", text("title"))
        app.generate(item, book, generalizations=[Generalization(item, book)], **options)

    generate("Item", "tags")
    app.first(["POST", "/book/", {"title": "Dune", "tags": ["a", "b"]}])
    generate("Thing", "words", renames=[("Item.tags", "words"), ("Item", "Thing")])
    assert app.updated(BOOKS)[0][0]["words"] == ["a", "b"]


def test_a_rename_before_own_code_and_one_that_fails_with_it(app):
    app.generate(cls("Human", text("name"))).first(["POST", "/human/", {"name": "Ada Lovelace"}])
    app.generate(cls("Person", text("first"), text("last")), renames=[("Human", "Person")])
    app.old_records(SPLIT + "        raise ValueError(name)")
    before = app.dump()
    with pytest.raises(SystemExit, match="ValueError: Ada Lovelace"):
        app.start()
    assert app.dump() == before
    app.old_records(SPLIT)
    assert app.updated(PERSONS)[0][0]["first"] == "Ada"


def test_a_rename_that_besser_migrate_made_is_not_made_again(sqlite_app):
    sqlite_app.generate(cls("Book", text("title"))).first(BOOK)
    sqlite_app.generate(cls("Book", text("name")), renames=[("Book.title", "name")])
    assert sqlite_app.migrate("--rename", "Book.title=name")["ok"]
    assert sqlite_app.start(BOOKS) == [[{"id": 1, "name": "Dune"}]] and sqlite_app.quiet()


def test_an_app_without_either_has_nothing_noted(app):
    app.generate(cls("Book", text("title"))).first(BOOK)
    with app.connection() as connection:
        assert sa.inspect(connection).get_view_names() == []


@pytest.mark.parametrize("starts_between", [False, True])
def test_a_rename_to_the_name_of_a_removed_attribute(app, starts_between):
    app.generate(cls("Book", text("title"), text("name", is_optional=True)))
    app.first(["POST", "/book/", {"title": "Dune", "name": "NICK"}])
    if starts_between:
        app.generate(cls("Book", text("title"))).updated()
    app.generate(cls("Book", text("name")), renames=[("Book.title", "name")])
    assert app.updated(BOOKS) == [[{"id": 1, "name": "Dune"}]]
    assert "kept the values of book.name of before as name_old; renamed Book.title to name" in app.said
    assert app.sql("SELECT name, name_old FROM book") == [("Dune", "NICK")]
    # Once more, with another attribute.
    app.generate(cls("Book", text("name"), text("label", is_optional=True)), renames=[("Book.title", "name")]).updated()
    app.start(["PUT", "/book/1/", {"name": "Dune", "label": "L"}])
    app.generate(cls("Book", text("name")), renames=[("Book.title", "name"), ("Book.label", "name")])
    app.updated()
    assert app.sql("SELECT name, name_old, name_old1 FROM book") == [("L", "NICK", "Dune")]


def test_a_rename_to_the_name_of_the_field_that_was_split(app):
    split(app).old_records(SPLIT)
    app.updated()
    app.start(["PUT", "/person/1/", {"first": "Augusta", "last": "King"}])
    app.generate(cls("Person", text("name"), text("last")), renames=[("Person.first", "name")])
    assert [one["name"] for one in app.updated(PERSONS)[0]] == ["Augusta", "Alan"]


@pytest.mark.parametrize("starts_between", [False, True])
def test_a_rename_to_the_name_of_a_removed_class(app, starts_between):
    """With a link to each, whose column has the name of the other one too."""
    def generate(types, links, **options):
        made = {name: cls(name, text("title")) for name in types}
        made["Review"] = cls("Review", text("stars"))
        app.generate(*made.values(), associations=[
            link(f"of_{end}", (end, made[name]), (f"{end}_reviews", made["Review"]), to_one=(0, 1))
            for end, name in links.items()], **options)

    generate(["Book", "Volume"], {"book": "Book", "volume": "Volume"})
    app.first(["POST", "/book/", {"title": "Dune"}], ["POST", "/volume/", {"title": "OLD"}],
              ["POST", "/volume/", {"title": "OLDER"}], ["POST", "/review/", {"stars": "5", "book": 1, "volume": 2}])
    if starts_between:
        generate(["Book"], {"book": "Book"})
        app.updated()
    generate(["Volume"], {"volume": "Volume"}, renames=[("Book", "Volume"), ("Review.book", "volume")])
    volumes, review = app.updated(["GET", "/volume/", None], ["GET", "/review/1/", None])
    assert volumes == [{"id": 1, "title": "Dune"}] and review["review"]["volume_id"] == 1
    assert "kept the table volume of before as volume_old; renamed Book to Volume" in app.said
    assert app.sql("SELECT title FROM volume_old ORDER BY id") == [("OLD",), ("OLDER",)]
    assert app.sql("SELECT volume_id_old FROM review") == [(2,)]


def test_a_removed_class_that_was_known_stays_known_under_its_new_name(app):
    """Else the app would ask whether a class like it is its new name."""
    app.generate(cls("Book", number("pages")), cls("Volume", text("title"))).first(
        ["POST", "/book/", {"pages": 412}], ["POST", "/volume/", {"title": "OLD"}])
    app.generate(cls("Book", number("pages"))).start()  # notes that Volume is left over
    app.generate(cls("Volume", number("pages")), cls("Work", text("title")), renames=[("Book", "Volume")])
    assert app.updated(["GET", "/volume/", None], ["GET", "/work/", None]) == [[{"id": 1, "pages": 412}], []]


def test_a_rename_of_an_attribute_of_a_removed_class_is_not_one_of_the_class_that_has_its_name(app):
    app.generate(cls("Book", text("title")), cls("Volume", text("title"))).first(
        BOOK, ["POST", "/volume/", {"title": "Emma"}])
    app.generate(cls("Book", text("title")), renames=[("Book.title", "name"), ("Volume", "Book")])
    assert app.updated(BOOKS) == [[{"id": 1, "title": "Emma"}]]


def test_a_rename_of_a_subclass_to_the_name_of_a_removed_one_keeps_them_apart(app):
    def generate(*children, **options):
        item, made = cls("Item", text("title")), [cls(name) for name in children]
        app.generate(item, *made, generalizations=[Generalization(item, one) for one in made], **options)

    generate("Book", "Volume")
    app.first(["POST", "/book/", {"title": "Dune"}], ["POST", "/volume/", {"title": "OLD"}])
    generate("Volume", renames=[("Book", "Volume")])
    [problem] = app.refused()
    assert problem.startswith("1 record of Item is of the class volume_old, which is not in the model any more")
    assert "taken back: kept the table volume of before as volume_old; renamed Book to Volume." in app.log


def test_a_rename_when_the_model_has_both_names_again_is_not_guessed(app):
    """Either 'name' was removed before the rename, or the database has had it and 'title' is a new one."""
    title, name = text("title"), text("name", is_optional=True)
    app.generate(cls("Book", title, name)).first(["POST", "/book/", {"title": "Dune", "name": "NICK"}])
    renames, before = [("Book.title", "name")], app.dump()
    app.generate(cls("Book", text("title", is_optional=True), text("name", is_optional=True)), renames=renames)
    with pytest.raises(SystemExit, match="book.title was renamed to name, and the database and the model have both"):
        app.start()
    assert app.dump() == before and app.copies() == []
    app.generate(cls("Book", text("name", is_optional=True)), renames=renames).updated()
    app.generate(cls("Book", text("title", is_optional=True), text("name", is_optional=True)), renames=renames)
    assert app.updated(BOOKS) == [[{"id": 1, "title": None, "name": "Dune"}]]


def test_a_rename_that_the_database_has_had_can_be_taken_out_of_the_model(sqlite_app):
    """The other way out of that question."""
    app = sqlite_app
    app.generate(cls("Book", text("title"))).first(BOOK)
    renames = [("Book.title", "name")]
    app.generate(cls("Book", text("name")), renames=renames)
    assert app.migrate("--rename", "Book.title=name")["ok"]
    app.generate(cls("Book", text("name"), text("title", is_optional=True)), renames=renames)
    assert app.migrate()["ok"]
    with pytest.raises(SystemExit, match="take it out of the renames in the model file"):
        app.start()
    app.generate(cls("Book", text("name"), text("title", is_optional=True)))
    assert app.start(BOOKS) == [[{"id": 1, "name": "Dune", "title": None}]] and app.quiet()


def test_a_rename_of_a_link_that_was_an_attribute(app):
    def generate(end, *attributes, **options):
        author = cls("Author", text("name"))
        book = cls("Book", text("title"), *attributes)
        app.generate(author, book, associations=[link("writes", (end, author), ("books", book))] if end else (), **options)

    generate(None, text("author", is_optional=True))
    app.first(["POST", "/author/", {"name": "Herbert"}])
    generate("author")
    app.updated(["POST", "/book/", {"title": "Dune", "author": 1}])
    generate("writer", renames=[("Book.author", "writer")])
    assert app.updated(BOOKS)[0][0]["writer_id"] == 1


def test_a_rename_to_a_removed_name_in_another_case(sqlite_app):
    sqlite_app.generate(cls("Book", text("title"), text("Name", is_optional=True)))
    sqlite_app.first(["POST", "/book/", {"title": "Dune", "Name": "NICK"}])
    sqlite_app.generate(cls("Book", text("name")), renames=[("Book.title", "name")])
    assert sqlite_app.updated(BOOKS) == [[{"id": 1, "name": "Dune"}]]


def test_without_alembic_a_renamed_attribute_is_not_hidden(app):
    app.generate(cls("Book", text("title", is_optional=True), text("name", is_optional=True)))
    app.first(["POST", "/book/", {"title": "Dune", "name": "NICK"}])
    app.generate(cls("Book", text("name", is_optional=True)), renames=[("Book.title", "name")])
    assert "the attribute title of its table book has values and another name in the model" in stopped_without_alembic(app)
    assert app.updated(BOOKS) == [[{"id": 1, "name": "Dune"}]]
