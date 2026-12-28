"""Without DATABASE_URL the app has one SQLite file, ``data/<model name>.db`` in its own folder.

It was the folder the app is started from: started from another one, the app made a new database there and the
records seemed gone.
"""
import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator

# Starts the app of the folder argv[1], posts a book for each other argument and prints the titles of all books.
START = """
import json, sys
sys.path.insert(0, sys.argv[1])
import main_api
from fastapi.testclient import TestClient
client = TestClient(main_api.app)
for title in sys.argv[2:]:
    assert client.post("/book/", json={"title": title}).status_code == 200
print(json.dumps([book["title"] for book in client.get("/book/").json()]))
"""


class App:
    """A backend in the folder ``api`` of ``root``."""

    def __init__(self, root, model_name="Library", folder="api", attributes=("title",)):
        self.root, self.folder = root, root / folder
        self.own, self.above = (folder / "data" / f"{model_name}.db" for folder in (self.folder, root))
        BackendGenerator(DomainModel(model_name, types={Class("Book", attributes={
            Property(name, StringType) for name in attributes})}),
                         output_dir=str(self.folder)).generate()

    def run(self, started_from, *titles, code=START, url=None):
        env = {name: value for name, value in os.environ.items() if name != "DATABASE_URL"}
        return subprocess.run([sys.executable, "-c", code, str(self.folder), *titles], cwd=started_from, timeout=120,
                              env={**env, "DATABASE_URL": url} if url else env, capture_output=True, text=True)

    def books(self, started_from, *titles, **options):
        """The titles after a start from that folder; ``log`` is what the app said."""
        done = self.run(started_from, *titles, **options)
        assert done.returncode == 0, done.stderr
        self.log = done.stderr
        return json.loads(done.stdout.splitlines()[-1])

    def by_an_earlier_version(self, started_from, *titles):
        """Posts these books to the database of an earlier version, which was in the folder it was started from."""
        self.books(started_from, *titles, url=f"sqlite:///./data/{self.own.name}")


@pytest.fixture
def app(tmp_path):
    # A folder with characters that mean something in a URL
    root = tmp_path / "my #1 app %20"
    root.mkdir()
    return App(root)


def test_the_same_records_wherever_it_is_started_from(app, tmp_path):
    assert app.books(app.folder, "Dune") == ["Dune"]
    assert app.books(app.root, "Emma") == ["Dune", "Emma"]
    assert app.books(tmp_path) == ["Dune", "Emma"]
    assert list(tmp_path.rglob("*.db")) == [app.own]


def test_records_that_an_earlier_version_kept_in_the_folder_above(app):
    app.by_an_earlier_version(app.root, "Dune")

    assert app.books(app.folder) == ["Dune"]
    assert f"uses the database {app.above}" in app.log and f"move the file to {app.own}" in app.log
    assert app.books(app.root, "Emma") == ["Dune", "Emma"]
    assert not app.own.exists()
    # A start of the earlier version from its own folder made an empty database there.
    app.by_an_earlier_version(app.folder)
    assert app.own.exists()
    assert app.books(app.folder) == app.books(app.root) == ["Dune", "Emma"]
    # What the message says to do.
    shutil.move(app.above, app.own)
    assert app.books(app.folder) == app.books(app.root) == ["Dune", "Emma"]
    assert "uses the database" not in app.log


def test_records_in_the_folder_it_is_started_from(app, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    app.by_an_earlier_version(elsewhere, "Dune")

    assert app.books(elsewhere) == ["Dune"]


def test_an_earlier_version_with_records_in_both_folders(app):
    """Each start shows what it showed before, and the log names the other file."""
    app.by_an_earlier_version(app.root, "Dune", "Emma")
    app.by_an_earlier_version(app.folder, "test")

    assert app.books(app.root) == ["Dune", "Emma"]
    assert app.books(app.folder) == ["test"]
    assert f"The records in {app.above} are not shown." in app.log


@pytest.mark.parametrize("other_folder", [".", "v1", "v1/backend"])
@pytest.mark.parametrize("attributes", [("title",), ("title", "isbn")])
def test_the_records_of_another_app_in_the_folder_above(tmp_path, other_folder, attributes):
    """An earlier version of the app, or another app whose model has the same name, is kept beside this one."""
    other = App(tmp_path, folder=other_folder)
    file = tmp_path / "data" / "Library.db"
    other.by_an_earlier_version(tmp_path, "Dune")
    before = file.read_bytes()
    app = App(tmp_path, folder="v2", attributes=attributes)

    assert app.books(app.folder) == []
    assert f"The records in {file} are not shown." in app.log
    with contextlib.closing(sqlite3.connect(app.own)) as own, own:
        own.execute("INSERT INTO book ({}) VALUES ({})".format(
            ", ".join(attributes), ", ".join("'Emma'" for _ in attributes)))
    assert app.books(app.folder) == app.books(app.root) == ["Emma"]
    assert file.read_bytes() == before and other.books(tmp_path) == ["Dune"]


def test_the_last_record_is_deleted(app):
    """The list stays empty, whatever is in the folder above."""
    app.books(app.folder, "Dune")
    with contextlib.closing(sqlite3.connect(app.own)) as own, own:
        own.execute("DELETE FROM book")
    app.above.parent.mkdir()
    shutil.copy(app.own, app.above)
    with contextlib.closing(sqlite3.connect(app.above)) as above, above:
        above.execute("INSERT INTO book (title) VALUES ('Old')")

    assert app.books(app.folder) == []


def test_a_renamed_model_does_not_start_empty_from_another_folder(app):
    app.by_an_earlier_version(app.root, "Dune")
    renamed = App(app.root, "Bookshop")

    refused = renamed.run(app.root)
    assert refused.returncode == 1 and "which has Library.db, with records" in refused.stderr
    assert f"make an empty file {renamed.own}" in refused.stderr
    app.above.rename(renamed.above)
    assert renamed.books(app.root) == ["Dune"]


def test_database_url_wins(app, tmp_path):
    assert app.books(app.folder, "Dune") == ["Dune"]
    # What docker-compose.yml sets: under the folder it is started from, as before
    assert app.books(app.root, "Emma", url="sqlite:///./data/Library.db") == ["Emma"]
    assert app.above.exists()
    assert app.books(app.root, "Ivanhoe", url=f"sqlite:///{(tmp_path / 'mine.db').as_posix()}") == ["Ivanhoe"]


def test_the_engine_of_sql_alchemy_has_the_same_database(app):
    """extensions.py can take it from there."""
    (app.folder / "extensions.py").write_text(
        "from sqlalchemy import make_url\nfrom sql_alchemy import DATABASE_URL, engine\n\n\ndef setup(app):\n"
        "    print(engine.url.database)\n    print(make_url(DATABASE_URL).database)\n",
        encoding="utf-8")

    assert app.run(app.root).stdout.splitlines()[:2] == [str(app.own)] * 2
