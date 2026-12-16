"""A database made from an earlier version of the model is reported, not left to answer 500.

``database.py`` only creates missing tables. After an attribute is added and the backend is generated
again, the SQLite file of the earlier run lacks the column and every request on that table fails with
"An internal database error occurred". The app now says at startup, in one line, what differs and what to
do, and repeats it in those 500 answers. It never changes or deletes the database itself.
"""
import json
import sqlite3
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
from besser.generators.backend import BackendGenerator

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

CLIENT_SCRIPT = textwrap.dedent("""
    import json
    import sys
    import main_api
    from fastapi.testclient import TestClient

    with TestClient(main_api.app, raise_server_exceptions=False) as client:
        created = client.post("/book/", json=json.loads(sys.argv[1]))
        listed = client.get("/book/")
        print(json.dumps({"create": [created.status_code, created.json()],
                          "list": [listed.status_code, listed.json()]}))
""")


def _model(*, pages: bool) -> DomainModel:
    attributes = {Property(name="title", type=StringType)}
    if pages:
        attributes.add(Property(name="pages", type=IntegerType))
    return DomainModel(name="Shelf", types={Class(name="Book", attributes=attributes)})


def _generate_and_run(folder, payload: dict, *, pages: bool) -> tuple[dict, list[str]]:
    """Generate the backend into ``folder`` (its ``data/Shelf.db`` is kept) and create and list a book:
    the answers, and the schema lines of the log."""
    BackendGenerator(model=_model(pages=pages), output_dir=str(folder)).generate()
    run = subprocess.run([sys.executable, "-c", CLIENT_SCRIPT, json.dumps(payload)], cwd=str(folder),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    answers = json.loads(run.stdout.strip().splitlines()[-1])
    return answers, [line for line in run.stderr.splitlines() if "earlier version of the model" in line]


def _titles(folder) -> list[str]:
    with sqlite3.connect(folder / "data" / "Shelf.db") as connection:
        return [row[0] for row in connection.execute("SELECT title FROM book ORDER BY id")]


def test_an_added_attribute_is_reported_with_what_to_do(tmp_path):
    answers, reported = _generate_and_run(tmp_path, {"title": "Dune"}, pages=False)
    assert answers["create"][0] == 200 and reported == []

    answers, reported = _generate_and_run(tmp_path, {"title": "Emma", "pages": 320}, pages=True)

    # One line at startup: the database, the table and column, and what to do.
    assert len(reported) == 1, reported
    line = reported[0]
    assert line.startswith("The database ./data/Shelf.db was created from an earlier version of the model")
    assert "table book lacks column pages" in line
    assert "delete" in line.lower() and "DATABASE_URL" in line
    # The failing requests say the same instead of "An internal database error occurred".
    for status, body in (answers["create"], answers["list"]):
        assert status == 500
        assert "table book lacks column pages" in body["detail"] and "delete" in body["detail"].lower()
    # Nothing was deleted or altered: the earlier row is still there.
    assert _titles(tmp_path) == ["Dune"]


def test_a_removed_required_attribute_is_reported(tmp_path):
    _generate_and_run(tmp_path, {"title": "Dune", "pages": 600}, pages=True)

    _, reported = _generate_and_run(tmp_path, {"title": "Emma"}, pages=False)

    assert len(reported) == 1, reported
    assert "table book still requires column pages" in reported[0]
    assert _titles(tmp_path) == ["Dune"]


def test_an_unchanged_model_and_a_new_database_are_silent(tmp_path):
    answers, reported = _generate_and_run(tmp_path, {"title": "Dune", "pages": 600}, pages=True)
    assert answers["create"][0] == 200 and reported == []

    answers, reported = _generate_and_run(tmp_path, {"title": "Emma", "pages": 320}, pages=True)

    assert reported == []
    assert answers["list"][0] == 200 and len(answers["list"][1]) == 2


def test_the_line_never_carries_the_host_or_the_credentials_of_the_database(tmp_path):
    """The line is repeated to API clients: for a database server it names the database only."""
    BackendGenerator(model=_model(pages=True), output_dir=str(tmp_path)).generate()
    script = textwrap.dedent("""
        import sqlite3
        import sqlalchemy
        import database

        sqlite3.connect("old.db").execute("CREATE TABLE book (id INTEGER PRIMARY KEY, title TEXT)")
        engine = sqlalchemy.create_engine("sqlite:///old.db")
        # The same tables, reached as a server would be: only the URL the message reads differs.
        engine.url = sqlalchemy.engine.make_url("postgresql://admin:secret@db.internal:5432/shop")
        print(database.schema_mismatch(engine))
    """)
    run = subprocess.run([sys.executable, "-c", script], cwd=str(tmp_path), capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0, run.stderr
    line = run.stdout.strip().splitlines()[-1]
    assert line.startswith("The postgresql database shop was created from an earlier version of the model")
    assert "table book lacks column pages" in line and "drop those tables" in line
    assert not any(secret in line for secret in ("secret", "admin", "db.internal", "5432"))
