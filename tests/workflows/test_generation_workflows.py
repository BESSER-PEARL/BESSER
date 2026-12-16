"""Workflow (full-pipeline, output-verifying) tests for the two demo scenarios:

  * "only a database"    -> SQL + SQLAlchemy generators
  * "database + backend" -> FastAPI backend generator

Unlike the UNIT tests (which mock isolated functions, e.g. tests/spec_driven_agent/
test_openai_provider.py), these run the REAL generator on a domain model
end-to-end and assert the *produced code* has the expected structure — the
regression net for "does generation actually work and stay complete".

This is the OFFLINE layer: deterministic, no network / no LLM — runs in CI.
The LIVE layer (the same two scenarios driven over the deployed HTTP endpoint)
lives in tests/live/test_generation_workflows_live.py.

The ``library_book_author_model`` fixture (tests/conftest.py) provides Library,
Book and Author with a 1..*/0..* association and an N:M association.
"""
import ast
from contextlib import closing
import importlib.util
import sqlite3
import sys

import pytest

from besser.generators.backend import BackendGenerator
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator

pytestmark = pytest.mark.e2e


def _load_module(path, name):
    """Import a generated .py file as a module (side-effect free — table
    creation in the generated SQLAlchemy file is guarded by ``__main__``)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ======================================================================
# Scenario: "only a database"
# ======================================================================

class TestOnlyDatabaseWorkflow:
    """User says "generate a database" -> a SQL schema / SQLAlchemy models for
    the domain model, one table per class."""

    def test_sql_schema_has_a_table_per_class(self, library_book_author_model, tmp_path):
        out = tmp_path / "sql"
        out.mkdir()
        SQLGenerator(
            model=library_book_author_model,
            output_dir=str(out), sql_dialect="sqlite",
        ).generate()

        sql_file = out / "tables_sqlite.sql"
        assert sql_file.is_file(), "SQL generator did not write tables_sqlite.sql"
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(sql_file.read_text(encoding="utf-8"))
            tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            assert {"library", "book", "author", "book_author"} <= tables
            targets = {row[2] for row in db.execute("PRAGMA foreign_key_list(book_author)")}
            assert targets == {"book", "author"}

    def test_sqlalchemy_models_import_and_build_their_tables(self, library_book_author_model, tmp_path):
        out = tmp_path / "sa"
        out.mkdir()
        SQLAlchemyGenerator(
            model=library_book_author_model, output_dir=str(out),
        ).generate(dbms="sqlite")

        sa_file = out / "sql_alchemy.py"
        assert sa_file.is_file(), "SQLAlchemy generator did not write sql_alchemy.py"
        code = sa_file.read_text(encoding="utf-8")
        assert "class Base(DeclarativeBase):" in code
        for cls in ("Library", "Book", "Author"):
            assert f"class {cls}(Base):" in code, f"missing ORM class {cls}"

        # The generated module must import cleanly AND actually create its
        # tables against a real (in-memory) engine — proves it's runnable code,
        # not just plausible-looking text.
        module = _load_module(sa_file, "wf_sql_alchemy")
        from sqlalchemy import create_engine, inspect
        engine = create_engine("sqlite:///:memory:")
        module.Base.metadata.create_all(engine)
        tables = set(inspect(engine).get_table_names())
        assert {"library", "book", "author"} <= tables, f"tables built: {tables}"


# ======================================================================
# Scenario: "database + backend" (FastAPI)
# ======================================================================

def _router_endpoints(path):
    """Read actual module-level route declarations without importing FastAPI."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call) and decorator.args and isinstance(decorator.func, ast.Attribute):
                receiver = decorator.func.value
                route = decorator.args[0]
                if isinstance(receiver, ast.Name) and receiver.id == "router" and isinstance(route, ast.Constant):
                    yield decorator.func.attr, route.value


class TestDatabaseAndBackendWorkflow:
    """User says "generate the backend" -> a runnable FastAPI app with
    persistence and CRUD routes per class."""

    def test_fastapi_backend_has_app_and_crud_per_class(self, library_book_author_model, tmp_path):
        out = tmp_path / "backend"
        out.mkdir()
        BackendGenerator(model=library_book_author_model, output_dir=str(out)).generate()

        for source in out.rglob("*.py"):
            compile(source.read_bytes(), str(source), "exec")

        # Core files of a FastAPI backend.
        for fname in ("main_api.py", "database.py", "pydantic_classes.py",
                      "sql_alchemy.py", "requirements.txt"):
            assert (out / fname).is_file(), f"backend missing {fname}"

        main_api = (out / "main_api.py").read_text(encoding="utf-8")
        assert "FastAPI(" in main_api, "main_api.py is not a FastAPI app"
        assert "def get_db(" in (out / "database.py").read_text(encoding="utf-8")

        # One CRUD router per class, wired into the app, exposing GET-all.
        for cls in ("library", "book", "author"):
            router = out / "routers" / f"{cls}.py"
            assert router.is_file(), f"missing router module for {cls}"
            collection = f"/{cls}/"
            item = f"/{cls}/{{{cls}_id}}/"
            expected = {("get", collection), ("post", collection), ("get", item), ("put", item), ("delete", item)}
            assert expected <= set(_router_endpoints(router)), cls
            assert f"from routers import {cls} as {cls}_router" in main_api, \
                f"{cls} router not imported in main_api.py"
            assert f"app.include_router({cls}_router.router)" in main_api, \
                f"{cls} router not wired into the app"

        # A Pydantic create-schema per class.
        pyd = (out / "pydantic_classes.py").read_text(encoding="utf-8")
        for cls in ("Library", "Book", "Author"):
            assert f"class {cls}Create(BaseModel):" in pyd, f"missing {cls}Create schema"
