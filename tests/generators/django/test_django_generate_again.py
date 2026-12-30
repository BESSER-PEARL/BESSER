"""``generate()`` on a project that exists: the database, the migrations and the user's own files stay."""

import contextlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, Class, DateType, DomainModel, FloatType, Generalization, IntegerType, Multiplicity, Property,
    StringType,
)
from besser.generators.django import DjangoGenerator
from besser.generators.regeneration import RECORD_FILENAME, preview_regeneration
from besser.utilities.subprocess_env import safe_subprocess_env
from tests.generators.regenerable_builders import library_gui

pytestmark = pytest.mark.skipif(importlib.util.find_spec("django") is None, reason="needs Django")

# Two packages are not in the test environment.
_SETTINGS = """
from shopsite.settings import *
INSTALLED_APPS = [app for app in INSTALLED_APPS if app != "jazzmin"]
MIDDLEWARE = [name for name in MIDDLEWARE if not name.startswith("whitenoise")]
"""


def _generate(folder, *attributes, **options):
    """A project for ``Book`` with a title and these optional numbers."""
    numbers = {Property(name=name, type=IntegerType, multiplicity=Multiplicity(0, 1)) for name in attributes}
    book = Class(name="Book", attributes={Property(name="title", type=StringType), *numbers})
    options = {"project_name": "shopsite", "app_name": "shop", **options}
    DjangoGenerator(DomainModel(name="Shop", types={book}), output_dir=str(folder), **options).generate()
    return folder / options["project_name"]


def _manage(project, *command):
    done = subprocess.run([sys.executable, "manage.py", *command, "--settings", "own_settings"], cwd=project,
                          capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                          env=safe_subprocess_env())
    assert done.returncode == 0, done.stderr[-3000:]


def _files(folder):
    """The content of each file, without the key that ``startproject`` draws in each run."""
    return {path.relative_to(folder).as_posix(): re.sub(rb"django-insecure-[^'\"]+", b"", path.read_bytes())
            for path in folder.rglob("*") if path.is_file()}


def test_records_migrations_and_own_files_stay_and_the_database_migrates(tmp_path):
    project = _generate(tmp_path)
    (project / "own_settings.py").write_text(_SETTINGS, encoding="utf-8")
    (project / "shop" / "services.py").write_text("# mine\n", encoding="utf-8")
    _manage(project, "makemigrations")
    _manage(project, "migrate")
    with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database, database:
        database.execute("INSERT INTO shop_book (title) VALUES ('Dune')")
    first_migration = (project / "shop" / "migrations" / "0001_initial.py").read_bytes()

    _generate(tmp_path, "pages")

    assert "pages" in (project / "shop" / "models.py").read_text(encoding="utf-8")
    assert (project / "shop" / "services.py").read_text(encoding="utf-8") == "# mine\n"
    assert (project / "shop" / "migrations" / "0001_initial.py").read_bytes() == first_migration
    _manage(project, "makemigrations")
    _manage(project, "migrate")
    with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database:
        assert database.execute("SELECT title, pages FROM shop_book").fetchall() == [("Dune", None)]


def test_one_value_becomes_a_list_with_that_value(tmp_path):
    """BESSER 9.0 gave an attribute with several values the column of one. ``migrate`` stopped at the first record."""
    def generate(most):
        def several(name, type_):
            return Property(name=name, type=type_, multiplicity=Multiplicity(0, most))
        item = Class(name="Item", attributes={several("tags", StringType)})
        book = Class(name="Book", attributes={several("sizes", IntegerType), several("days", DateType)})
        DjangoGenerator(DomainModel(name="Shop", types={item, book}, generalizations={Generalization(item, book)}),
                        output_dir=str(tmp_path), project_name="shopsite", app_name="shop").generate()
        return tmp_path / "shopsite"

    project = generate(1)
    (project / "own_settings.py").write_text(_SETTINGS, encoding="utf-8")
    _manage(project, "makemigrations")
    _manage(project, "migrate")
    texts = ["red", '["a", "b"]', "123", "x" * 255, "", None]
    with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database, database:
        database.executemany("INSERT INTO shop_item (id, tags) VALUES (?, ?)", enumerate(texts, 1))
        database.execute("INSERT INTO shop_book (item_ptr_id, sizes, days) VALUES (1, 5, '2024-01-31')")

    generate(UNLIMITED_MAX_MULTIPLICITY)
    _manage(project, "makemigrations")
    _manage(project, "migrate")

    def lists(select):
        with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database:
            return [tuple(map(json.loads, row)) for row in database.execute(select)]
    of_items = [(["red"],), (['["a", "b"]'],), (["123"],), (["x" * 255],), ([],), ([],)]
    assert lists("SELECT tags FROM shop_item ORDER BY id") == of_items
    assert lists("SELECT sizes, days FROM shop_book") == [([5], ["2024-01-31"])]

    generate(3)  # a list before: it stays as it is
    _manage(project, "makemigrations")
    _manage(project, "migrate")
    assert lists("SELECT tags FROM shop_item ORDER BY id") == of_items


def test_the_database_folder_of_the_containers_stays(tmp_path):
    database = _generate(tmp_path, containerization=True) / "data" / "db"
    database.mkdir(parents=True)
    (database / "PG_VERSION").write_text("17", encoding="utf-8")
    database.chmod(0)  # as PostgreSQL leaves it on Linux: another user's, closed to this one
    try:
        project = _generate(tmp_path, "pages", containerization=True)
    finally:
        database.chmod(0o700)
    assert (database / "PG_VERSION").read_text(encoding="utf-8") == "17"
    assert "pages" in (project / "shop" / "models.py").read_text(encoding="utf-8")


def test_without_django_the_project_is_unchanged(tmp_path, monkeypatch):
    before = _files(_generate(tmp_path))
    monkeypatch.setitem(sys.modules, "django", None)
    with pytest.raises(RuntimeError, match=r"besser\[django\]"):
        _generate(tmp_path, "pages")
    assert _files(tmp_path / "shopsite") == before


def test_a_second_run_writes_the_files_of_a_first_one(tmp_path):
    first = _files(_generate(tmp_path / "once", "pages"))
    _generate(tmp_path / "twice")
    assert _files(_generate(tmp_path / "twice", "pages")) == first


@pytest.fixture
def ignores_case(tmp_path, monkeypatch):
    """A disk that finds a file under its name in any case, as on macOS and Windows; other disks are made to."""
    (tmp_path / "probe").touch()
    if (tmp_path / "PROBE").exists():
        return

    def on_disk(path):
        parent, name = os.path.split(os.fspath(path))
        if not name or lexists(path):
            return path
        parent = on_disk(parent)
        names = listdir(parent) if isdir(parent) else []
        return os.path.join(parent, next((found for found in names if found.casefold() == name.casefold()), name))

    lexists, isdir, listdir = os.path.lexists, os.path.isdir, os.listdir
    monkeypatch.setattr(os, "listdir", lambda path=".": listdir(on_disk(path)))
    for check in ("lexists", "exists", "isdir", "isfile"):
        monkeypatch.setattr(os.path, check, lambda path, real=getattr(os.path, check): real(on_disk(path)))


@pytest.mark.parametrize("old", [{"project_name": "ShopSite"}, {"app_name": "Shop"}])
def test_a_project_or_app_name_that_differs_in_case_only_is_refused(tmp_path, ignores_case, old):
    """The files went into the folder of the old name, where Python does not find them under the new one."""
    project = _generate(tmp_path, **old)
    before = _files(project)
    with pytest.raises(ValueError, match=f"Generate with the name '{next(iter(old.values()))}'"):
        _generate(tmp_path)
    assert _files(project) == before


def _generate_with_pages(folder, class_name):
    model = DomainModel(name="Shop", types={
        Class(name=name, attributes={Property(name="title", type=StringType)}) for name in ("Book", class_name)})
    DjangoGenerator(model, project_name="shopsite", app_name="shop", gui_model=library_gui(model),
                    output_dir=str(folder)).generate()
    return folder / "shopsite"


def test_the_pages_of_a_class_renamed_in_case_only_get_the_new_name(tmp_path, ignores_case):
    project = _generate_with_pages(tmp_path / "again", "Orderline")
    (project / "db.sqlite3").write_bytes(b"the records")
    (project / "README.md").rename(project / "readme.md")

    _generate_with_pages(tmp_path / "again", "OrderLine")

    assert (project / "db.sqlite3").read_bytes() == b"the records"
    (project / "db.sqlite3").unlink()
    # The names as the disk lists them: the project may be started on one that tells case apart.
    assert _files(project) == _files(_generate_with_pages(tmp_path / "once", "OrderLine"))


def test_a_project_recorded_before_there_was_a_dockerignore_keeps_that_of_the_user(tmp_path):
    """BESSER 9.0.3 wrote none, so regenerate() wrote conflict markers into the user's own."""
    model = DomainModel(name="Shop", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})

    def generator():
        return DjangoGenerator(model, project_name="shopsite", app_name="shop", containerization=True,
                               output_dir=str(tmp_path))

    generator().regenerate()
    rel = "shopsite/.dockerignore"
    file, record = tmp_path / rel, tmp_path / RECORD_FILENAME
    generated = file.read_bytes().splitlines()
    data = json.loads(record.read_text(encoding="utf-8"))
    del data["files"][rel]
    record.write_text(json.dumps(data), encoding="utf-8")
    file.write_bytes(b"secrets/\n.env\n!data/\n")

    preview = preview_regeneration(generator())
    report = generator().regenerate()

    assert preview == report
    assert (report.merged, report.conflicted, report.not_merged) == ([rel], [], [])
    assert file.read_bytes().splitlines() == [line for line in generated if line != b".env"] + [
        b"secrets/", b".env", b"!data/"]
    before = _files(tmp_path)
    report = generator().regenerate()
    assert not (report.merged or report.conflicted or report.written)
    assert _files(tmp_path) == before


def _with(folder, *attributes):
    """A project for ``Book`` with a title and ``attributes``, its database migrated; the output of ``migrate``."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType), *attributes})
    DjangoGenerator(DomainModel(name="Shop", types={book}), output_dir=str(folder), project_name="shopsite",
                    app_name="shop").generate()
    project = folder / "shopsite"
    (project / "own_settings.py").write_text(_SETTINGS, encoding="utf-8")
    _manage(project, "makemigrations")
    return project


def _price(*digits):
    return Property(name="price", type=FloatType, is_optional=True, **dict(zip(("precision", "scale"), digits)))


def _tags(**options):
    return Property(name="tags", type=StringType, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY), **options)


@pytest.mark.parametrize("attribute", [_price(10, 2), _tags(), _tags(default_value=["new"])],
                         ids=["precision", "list", "list with a default"])
def test_a_project_migrates_after_its_last_attribute_of_a_kind_is_gone(tmp_path, attribute):
    """The migrations of before named a class of models.py that it did not have any more."""
    project = _with(tmp_path, attribute)
    _manage(project, "migrate")
    _with(tmp_path, attribute)
    _manage(project, "makemigrations", "--check", "--dry-run")  # the same model is no change
    _with(tmp_path)
    _manage(project, "migrate")
    (project / "db.sqlite3").unlink()
    _manage(project, "migrate")  # and from the start


def test_a_number_that_gets_its_digits_keeps_its_value_or_stops_the_migration(tmp_path):
    """SQLite kept 12345.5 in a column of 6 digits, and Django could then read no book; 19.999 was read as 20.00."""
    project = _with(tmp_path, _price())
    _manage(project, "migrate")

    def books(*statement):
        with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database, database:
            return database.execute(*statement).fetchall()

    books("INSERT INTO shop_book (title, price) VALUES ('a', 19.99), ('b', ?), ('c', NULL)", (0.1 + 0.2,))
    for value in (19.999, 12345.5):
        books("INSERT INTO shop_book (title, price) VALUES ('d', ?)", (value,))
        _with(tmp_path, _price(6, 2))
        with pytest.raises(AssertionError, match=f"CommandError: Book.price holds {value}, which does not fit 6 digits with 2 "
                                                 "after the point"):
            _manage(project, "migrate")
        books("DELETE FROM shop_book WHERE title = 'd'")
    _manage(project, "migrate")
    assert [round(price, 2) if price else None for price, in books("SELECT price FROM shop_book ORDER BY id")] == [
        19.99, 0.3, None]


def test_a_number_with_digits_becomes_a_list_of_numbers(tmp_path):
    project = _with(tmp_path, _price(6, 2))
    _manage(project, "migrate")
    with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database, database:
        database.execute("INSERT INTO shop_book (title, price) VALUES ('Dune', 19.99)")
    _with(tmp_path, Property(name="price", type=FloatType, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)))
    _manage(project, "migrate")
    with contextlib.closing(sqlite3.connect(project / "db.sqlite3")) as database:
        assert database.execute("SELECT price FROM shop_book").fetchall() == [("[19.99]",)]
