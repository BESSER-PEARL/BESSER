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

    def __init__(self, root, model_name="Library"):
        self.root, self.folder = root, root / "api"
        self.own, self.above = (folder / "data" / f"{model_name}.db" for folder in (self.folder, root))
        BackendGenerator(DomainModel(model_name, types={Class("Book", attributes={Property("title", StringType)})}),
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

    def move_up(self):
        """The database where an earlier version made it when it was started from the folder above."""
        self.above.parent.mkdir()
        shutil.move(self.own, self.above)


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
    app.books(app.folder, "Dune")
    app.move_up()

    assert app.books(app.folder) == ["Dune"]
    assert f"uses the database {app.above}" in app.log and f"move the file to {app.own}" in app.log
    assert app.books(app.root, "Emma") == ["Dune", "Emma"]
    assert not app.own.exists()
    # A start from its own folder made an empty database there.
    with contextlib.closing(sqlite3.connect(app.own)) as empty:
        empty.execute("CREATE TABLE book (id INTEGER PRIMARY KEY, title TEXT NOT NULL)")
    assert app.books(app.folder) == app.books(app.root) == ["Dune", "Emma"]
    # What the message says to do.
    shutil.move(app.above, app.own)
    assert app.books(app.folder) == app.books(app.root) == ["Dune", "Emma"]
    assert "uses the database" not in app.log


def test_records_in_the_folder_it_is_started_from(app, tmp_path):
    app.books(app.folder, "Dune")
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "data").mkdir(parents=True)
    shutil.move(app.own, elsewhere / "data" / "Library.db")

    assert app.books(elsewhere) == ["Dune"]


def test_its_own_records_come_first(app):
    app.books(app.folder, "Dune")
    app.move_up()
    shutil.copy(app.above, app.own)
    app.books(app.folder)
    with contextlib.closing(sqlite3.connect(app.own)) as own, own:
        own.execute("UPDATE book SET title = 'Emma'")

    assert app.books(app.root) == app.books(app.folder) == ["Emma"]
    assert f"The records in {app.above} are not shown." in app.log


def test_a_renamed_model_does_not_start_empty_from_another_folder(app):
    app.books(app.folder, "Dune")
    app.move_up()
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
