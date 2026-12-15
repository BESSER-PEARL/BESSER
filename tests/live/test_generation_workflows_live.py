"""LIVE workflow tests: the two demo scenarios ("only a database",
"database + backend") driven over the DEPLOYED backend HTTP endpoint
(POST /besser_api/generate-output), asserting the REAL produced code — the
deploy-gate companion to the offline tests/workflows/test_generation_workflows.py.

Also covers code-gen robustness edge cases (empty model / malformed payload must
return valid code for an empty model and a client error for malformed input).

Skipped unless RUN_LIVE_BACKEND_TESTS and BACKEND_URL are set (also needs the
``requests`` package)::

    RUN_LIVE_BACKEND_TESTS=1 BACKEND_URL=http://localhost:9000/besser_api python -m pytest tests/live/test_generation_workflows_live.py
"""
import io
import os
import zipfile

import pytest

BACKEND_URL = os.environ.get("BACKEND_URL", "").rstrip("/")

pytestmark = pytest.mark.skipif(
    not (os.environ.get("RUN_LIVE_BACKEND_TESTS") and BACKEND_URL),
    reason="live backend test — set RUN_LIVE_BACKEND_TESTS=1 and BACKEND_URL to run",
)

# Author 1..* --- 0..* Book (frontend JSON shape, per test_api_integration.py).
_MODEL = {
    "version": "4.0.0",
    "type": "ClassDiagram",
    "nodes": [
        {
            "id": node_id, "type": "class", "position": {"x": x, "y": 0},
            "width": 160, "height": 100,
            "data": {
                "name": name, "methods": [],
                "attributes": [{"id": attr_id, "name": field, "attributeType": "str", "visibility": "public"}],
            },
        }
        for node_id, name, attr_id, field, x in (
            ("class-1", "Author", "attr-1", "name", 0),
            ("class-2", "Book", "attr-2", "title", 300),
        )
    ],
    "edges": [{
        "id": "rel-1", "type": "ClassBidirectional", "source": "class-1", "target": "class-2",
        "sourceHandle": "Right", "targetHandle": "Left",
        "data": {
            "name": "writes", "sourceRole": "authors", "sourceMultiplicity": "1..*",
            "targetRole": "books", "targetMultiplicity": "0..*", "points": [],
        },
    }],
}


def _post(payload, timeout=120):
    requests = pytest.importorskip("requests")
    return requests.post(f"{BACKEND_URL}/generate-output", json=payload, timeout=timeout)


def _generate(generator, config=None, model=None):
    payload = {"title": "LibraryModel", "model": model or _MODEL, "generator": generator}
    if config:
        payload["config"] = config
    return _post(payload)


# ======================================================================
# Scenario: "only a database"
# ======================================================================

class TestOnlyDatabaseLive:

    def test_sql(self):
        r = _generate("sql", {"dialect": "sqlite"})
        assert r.status_code == 200, r.text[:300]
        assert "tables.sql" in r.headers.get("content-disposition", "")
        low = r.text.lower()
        assert "create table" in low
        assert "author" in low and "book" in low

    def test_sqlalchemy(self):
        r = _generate("sqlalchemy", {"dbms": "sqlite"})
        assert r.status_code == 200, r.text[:300]
        assert "sql_alchemy.py" in r.headers.get("content-disposition", "")
        assert "class Author(Base):" in r.text and "class Book(Base):" in r.text


# ======================================================================
# Scenario: "database + backend" (FastAPI)
# ======================================================================

class TestDatabaseAndBackendLive:

    def test_fastapi_backend_zip(self):
        r = _generate("backend")
        assert r.status_code == 200, r.text[:300]
        assert "application/zip" in r.headers.get("content-type", "")
        with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
            assert {"main_api.py", "database.py", "routers/author.py", "routers/book.py"} <= set(archive.namelist())
            main_api = archive.read("main_api.py").decode("utf-8")
        assert "FastAPI(" in main_api


# ======================================================================
# Robustness: bad input must degrade gracefully (never a 500 / crash / hang)
# ======================================================================

class TestGenerationRobustnessLive:

    def test_empty_model_generates_valid_python(self):
        empty = {"version": "4.0.0", "type": "ClassDiagram", "nodes": [], "edges": []}
        r = _generate("python", model=empty)
        assert r.status_code == 200, r.text[:200]
        assert "classes.py" in r.headers.get("content-disposition", "")
        compile(r.content, "classes.py", "exec")

    def test_malformed_payload_returns_4xx(self):
        # Missing the required 'model' field.
        r = _post({"title": "X", "generator": "python"}, timeout=60)
        assert r.status_code in (400, 422), \
            f"expected 4xx for malformed payload, got {r.status_code}: {r.text[:200]}"

    def test_invalid_sql_dialect_is_rejected(self):
        r = _generate("sql", {"dialect": "totally-not-a-dialect"})
        assert r.status_code == 400, r.text[:200]
        assert "sql_dialect" in r.json()["detail"]
