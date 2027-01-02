"""
Integration tests for the BESSER backend API endpoints.

Tests the FastAPI application endpoints using httpx AsyncClient with minimal
but valid diagram JSON payloads that mirror the frontend editor's data format.

Uses anyio (via pytest-anyio) for async test execution. The httpx AsyncClient
with ASGITransport is used because the installed starlette/httpx versions
do not support the legacy TestClient(app=...) pattern.
"""

import copy
import io
import json
import os
import asyncio
import zipfile
from typing import Any, Dict

import pytest

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

# HTTP calls go through the ``client`` fixture from conftest.py.


def _run(coro):
    """Run an async coroutine synchronously for plain pytest tests."""
    return asyncio.run(coro)


def _v4_node(node_id: str, node_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0},
            "width": 160, "height": 100, "data": data}


# ---------------------------------------------------------------------------
# Fixtures -- minimal valid diagram payloads
# ---------------------------------------------------------------------------

@pytest.fixture
def class_diagram_model():
    """Minimal v4 class diagram model with two classes and an association."""
    return {
        "version": "4.0.0",
        "type": "ClassDiagram",
        "nodes": [
            {
                "id": "class-1", "type": "class",
                "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {
                    "name": "Author", "stereotype": None,
                    "attributes": [
                        {"id": "attr-1", "name": "name", "attributeType": "str", "visibility": "public"},
                    ],
                    "methods": [],
                },
            },
            {
                "id": "class-2", "type": "class",
                "position": {"x": 300, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {
                    "name": "Book", "stereotype": None,
                    "attributes": [
                        {"id": "attr-2", "name": "title", "attributeType": "str", "visibility": "public"},
                    ],
                    "methods": [],
                },
            },
        ],
        "edges": [
            {
                "id": "rel-1",
                "source": "class-1", "target": "class-2",
                "type": "ClassBidirectional",
                "sourceHandle": "Right", "targetHandle": "Left",
                "data": {
                    "name": "writes",
                    "sourceRole": "authors", "sourceMultiplicity": "1..*",
                    "targetRole": "books", "targetMultiplicity": "0..*",
                    "points": [],
                },
            },
        ],
    }


@pytest.fixture
def spring_class_diagram_input(class_diagram_model):
    """``class_diagram_input`` with identifiers, which JPA entities require."""
    model = copy.deepcopy(class_diagram_model)
    nodes_by_id = {node["id"]: node for node in model["nodes"]}
    for class_key, attribute_key in (("class-1", "id-1"), ("class-2", "id-2")):
        nodes_by_id[class_key]["data"]["attributes"].append({
            "id": attribute_key,
            "name": "id",
            "visibility": "public",
            "attributeType": "int",
            "isId": True,
        })
    return {
        "title": "LibraryModel",
        "model": model,
        "generator": "spring",
    }


@pytest.fixture
def class_diagram_input(class_diagram_model):
    """DiagramInput payload for a class diagram."""
    return {
        "title": "LibraryModel",
        "model": class_diagram_model,
        "generator": "python",
    }


@pytest.fixture
def single_class_model():
    """Simplest possible v4 class diagram: one class with one attribute."""
    return {
        "version": "4.0.0",
        "type": "ClassDiagram",
        "nodes": [
            {
                "id": "class-1", "type": "class",
                "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {
                    "name": "Person", "stereotype": None,
                    "attributes": [
                        {"id": "attr-1", "name": "name", "attributeType": "str", "visibility": "public"},
                    ],
                    "methods": [],
                },
            },
        ],
        "edges": [],
    }


@pytest.fixture
def single_class_input(single_class_model):
    """DiagramInput with only one class."""
    return {
        "title": "SimpleModel",
        "model": single_class_model,
        "generator": "python",
    }


@pytest.fixture
def state_machine_model():
    """Minimal v4 state machine diagram model.

    A StateInitialNode with a StateTransition into the first real state
    establishes the initial state.
    """
    return {
        "version": "4.0.0",
        "type": "StateMachineDiagram",
        "nodes": [
            {
                "id": "init-node", "type": "StateInitialNode",
                "position": {"x": 0, "y": 0}, "width": 45, "height": 45,
                "measured": {"width": 45, "height": 45},
                "data": {"name": ""},
            },
            {
                "id": "state-1", "type": "State",
                "position": {"x": 100, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {"name": "Idle", "bodies": [], "fallbackBodies": []},
            },
            {
                "id": "state-2", "type": "State",
                "position": {"x": 400, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {"name": "Active", "bodies": [], "fallbackBodies": []},
            },
        ],
        "edges": [
            {
                "id": "trans-init",
                "source": "init-node", "target": "state-1",
                "type": "StateTransition",
                "sourceHandle": "Right", "targetHandle": "Left",
                "data": {"name": "", "points": []},
            },
            {
                "id": "trans-1",
                "source": "state-1", "target": "state-2",
                "type": "StateTransition",
                "sourceHandle": "Right", "targetHandle": "Left",
                "data": {"name": "", "points": []},
            },
        ],
    }


@pytest.fixture
def state_machine_input(state_machine_model):
    """DiagramInput for a state machine diagram."""
    return {
        "title": "MyStateMachine",
        "model": state_machine_model,
    }


@pytest.fixture
def enumeration_model():
    """V4 class diagram with an enumeration type (stereotype='enumeration')."""
    return {
        "version": "4.0.0",
        "type": "ClassDiagram",
        "nodes": [
            {
                "id": "enum-1", "type": "class",
                "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                "measured": {"width": 160, "height": 100},
                "data": {
                    "name": "Color", "stereotype": "enumeration",
                    "attributes": [
                        {"id": "lit-1", "name": "RED", "attributeType": "str", "visibility": "public"},
                        {"id": "lit-2", "name": "GREEN", "attributeType": "str", "visibility": "public"},
                        {"id": "lit-3", "name": "BLUE", "attributeType": "str", "visibility": "public"},
                    ],
                    "methods": [],
                },
            },
        ],
        "edges": [],
    }


# ---------------------------------------------------------------------------
# Health & Info Endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    """Tests for health check and API info endpoints."""

    def test_health_check(self, client):
        """GET /health returns 200 with ok status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_api_root(self, client):
        """GET /besser_api/ returns API metadata and supported generators list."""
        response = client.get("/besser_api/")
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "BESSER Backend API"
        assert "version" in data
        assert "supported_generators" in data
        assert isinstance(data["supported_generators"], list)
        assert len(data["supported_generators"]) > 0
        # Verify some known generators are listed
        assert "python" in data["supported_generators"]
        assert "django" in data["supported_generators"]
        assert "sql" in data["supported_generators"]
        assert "endpoints" in data
        assert isinstance(data["endpoints"], dict)


# ---------------------------------------------------------------------------
# Code Generation Endpoint -- POST /besser_api/generate-output
# ---------------------------------------------------------------------------

class TestGenerateOutput:
    """Tests for the /generate-output code generation endpoint."""

    def test_generate_python_from_class_diagram(self, client, class_diagram_input):
        """Generate Python classes from a valid class diagram."""
        response = client.post("/besser_api/generate-output", json=class_diagram_input)
        assert response.status_code == 200
        assert "text/plain" in response.headers.get("content-type", "")
        content_disp = response.headers.get("content-disposition", "")
        assert "classes.py" in content_disp
        body = response.text
        # The generated Python should contain the class names
        assert "Author" in body
        assert "Book" in body

    @pytest.mark.parametrize("generator, missing", [
        ("web_app", "GUINoCodeDiagram"),
        ("react", "GUINoCodeDiagram"),
        ("flutter", "GUINoCodeDiagram"),
        ("terraform", "deployment model"),
    ])
    def test_generators_needing_a_second_model_answer_400(self, client, class_diagram_input, generator, missing):
        """A class diagram alone crashed these generators' constructors: a bare 500."""
        response = client.post("/besser_api/generate-output", json={**class_diagram_input, "generator": generator})
        assert response.status_code == 400, response.text
        assert missing in response.json()["detail"]

    def test_generator_subprocess_timeout_answers_504(self, client, class_diagram_input, monkeypatch):
        """A generator child process that runs past its limit is a 504 naming the limit, not a hung request."""
        import subprocess
        from unittest import mock

        def _timeout(cmd, *args, timeout=None, **kwargs):
            raise subprocess.TimeoutExpired(cmd, timeout)

        monkeypatch.setenv("BESSER_GENERATOR_SUBPROCESS_TIMEOUT", "3")
        with mock.patch("besser.generators.sql.sql_generator.subprocess.run", side_effect=_timeout):
            response = client.post("/besser_api/generate-output", json={**class_diagram_input, "generator": "sql"})
        assert response.status_code == 504, response.text
        detail = response.json()["detail"]
        assert "timed out" in detail and "3 seconds" in detail
        assert "python" not in detail.lower()

    def test_generate_python_single_class(self, client, single_class_input):
        """Generate Python from a single-class diagram."""
        response = client.post("/besser_api/generate-output", json=single_class_input)
        assert response.status_code == 200
        body = response.text
        assert "Person" in body

    def test_generate_sql_from_class_diagram(self, client, class_diagram_input):
        """Generate SQL from a class diagram."""
        payload = {
            **class_diagram_input,
            "generator": "sql",
            "config": {"dialect": "sqlite"},
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        content_disp = response.headers.get("content-disposition", "")
        assert "tables.sql" in content_disp
        body = response.text
        assert "CREATE TABLE" in body.upper() or "create table" in body.lower()

    def test_generate_pydantic_from_class_diagram(self, client, class_diagram_input):
        """Generate Pydantic models from a class diagram."""
        payload = {**class_diagram_input, "generator": "pydantic"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        content_disp = response.headers.get("content-disposition", "")
        assert "pydantic_classes.py" in content_disp
        body = response.text
        assert "Author" in body
        assert "Book" in body

    def test_generate_sqlalchemy_from_class_diagram(self, client, class_diagram_input):
        """Generate SQLAlchemy models from a class diagram."""
        payload = {**class_diagram_input, "generator": "sqlalchemy"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        content_disp = response.headers.get("content-disposition", "")
        assert "sql_alchemy.py" in content_disp

    def test_generate_jsonschema_from_class_diagram(self, client, class_diagram_input):
        """Generate JSON Schema from a class diagram."""
        payload = {**class_diagram_input, "generator": "jsonschema"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        content_disp = response.headers.get("content-disposition", "")
        assert "json_schema.json" in content_disp
        # Should be valid JSON
        json.loads(response.text)

    def test_generate_alloy_from_class_diagram(self, client, class_diagram_input):
        """Generate the Alloy specification of a class diagram, with the modules it opens."""
        payload = {**class_diagram_input, "generator": "alloy"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        assert "alloy_specification.zip" in response.headers.get("content-disposition", "")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
        assert "model.als" in names
        assert "strings.als" in names

    def test_generate_alloy_rejects_an_untranslatable_class_diagram(self, client, class_diagram_input):
        """An attribute type without an Alloy translation is a client error."""
        payload = copy.deepcopy({**class_diagram_input, "generator": "alloy"})
        rows = [row for node in payload["model"]["nodes"] for row in node["data"].get("attributes", [])]
        next(row for row in rows if row["id"] == "attr-1")["attributeType"] = "time"
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 400
        assert "Attributes of type 'time' are not supported" in response.json()["detail"]

    def test_generate_with_unsupported_generator(self, client, class_diagram_input):
        """Request with an unsupported generator returns 400."""
        payload = {**class_diagram_input, "generator": "nonexistent_generator"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "nonexistent_generator" in data["detail"]

    def test_generate_with_missing_generator(self, client):
        """Request with no generator field defaults to None and returns 400."""
        payload = {
            "title": "Test",
            "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [], "edges": []},
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 400

    def test_generate_with_empty_model(self, client):
        """An empty class diagram model should still work (produces empty output)."""
        payload = {
            "title": "EmptyModel",
            "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [], "edges": []},
            "generator": "python",
        }
        response = client.post("/besser_api/generate-output", json=payload)
        # Should succeed -- empty model generates an empty/stub file
        assert response.status_code == 200

    @pytest.mark.parametrize("generator", ["sql", "python", "backend"])
    def test_a_class_generator_refuses_another_diagram(self, client, state_machine_input, generator):
        """Read as a class diagram it has no classes, and the download was empty."""
        response = client.post("/besser_api/generate-output", json={**state_machine_input, "generator": generator})
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "reads a ClassDiagram" in detail and "is a StateMachineDiagram" in detail

    def test_a_class_generator_reads_a_diagram_without_a_type(self, client, class_diagram_input):
        model = {key: value for key, value in class_diagram_input["model"].items() if key != "type"}
        typed = client.post("/besser_api/generate-output", json={**class_diagram_input, "generator": "sql"})
        untyped = client.post("/besser_api/generate-output", json={**class_diagram_input, "model": model, "generator": "sql"})
        assert typed.status_code == untyped.status_code == 200
        assert typed.content == untyped.content

    def test_a_class_generator_reads_the_class_diagram_of_a_project(
        self, client, class_diagram_input, state_machine_input,
    ):
        """Whatever diagram is open in it."""
        project = {
            "id": "p", "type": "Project", "name": "Shop", "createdAt": "2026-01-01T00:00:00Z",
            "diagrams": {"ClassDiagram": [{"id": "c", **class_diagram_input}],
                         "StateMachineDiagram": [{"id": "s", **state_machine_input}]},
            "settings": {"generator": "sql", "config": {}},
        }
        of_class, of_states = (
            client.post("/besser_api/generate-output-from-project", json={**project, "currentDiagramType": current})
            for current in ("ClassDiagram", "StateMachineDiagram"))
        assert of_class.status_code == of_states.status_code == 200
        assert b"CREATE TABLE" in of_states.content
        assert of_states.content == of_class.content

    def test_generate_with_sql_dialect_config(self, client, class_diagram_input):
        """SQL generation respects dialect config."""
        payload = {
            **class_diagram_input,
            "generator": "sql",
            "config": {"dialect": "postgresql"},
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200

    def test_generate_django_returns_zip(self, client, class_diagram_input):
        """The generated ZIP must contain a usable project and app layout."""
        pytest.importorskip("django")
        payload = {
            **class_diagram_input,
            "generator": "django",
            "config": {
                "project_name": "testproject",
                "app_name": "testapp",
                "containerization": False,
            },
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200, response.text[:300]
        assert "application/zip" in response.headers.get("content-type", "")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert {"manage.py", "testproject/settings.py", "testapp/models.py"} <= set(archive.namelist())
            compile(archive.read("testapp/models.py"), "models.py", "exec")

    def test_generate_backend_returns_zip(self, client, class_diagram_input):
        """Backend (FastAPI) generator returns a ZIP archive."""
        payload = {**class_diagram_input, "generator": "backend"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        assert "application/zip" in response.headers.get("content-type", "")

    def test_generate_java_returns_zip(self, client, class_diagram_input):
        """Java generator returns a ZIP archive."""
        payload = {**class_diagram_input, "generator": "java"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        assert "application/zip" in response.headers.get("content-type", "")

    def test_generate_spring_applies_the_submitted_config(self, client, spring_class_diagram_input):
        """The Spring dialog's fields must reach the generator, not be dropped."""
        payload = {
            **spring_class_diagram_input,
            "generator": "spring",
            "config": {
                "project_name": "mylibrary",
                "app_name": "LibraryApplication",
                "spring_boot_version": "3.4.4",
                "java_version": "21",
                "package_name": "com.acme.library",
            },
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        assert "application/zip" in response.headers.get("content-type", "")

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            assert "pom.xml" in names
            assert "mvnw" in names
            assert ".mvn/wrapper/maven-wrapper.properties" in names
            # app_name and package_name are what the config asked for.
            assert "src/main/java/com/acme/library/LibraryApplication.java" in names
            assert "src/main/java/com/acme/library/entity/Book.java" in names
            pom = archive.read("pom.xml").decode("utf-8")
            assert "<version>3.4.4</version>" in pom
            assert "<java.version>21</java.version>" in pom

    def test_generate_spring_without_config_uses_defaults(self, client, spring_class_diagram_input):
        """No config at all must still produce a project (the registry default path)."""
        payload = {**spring_class_diagram_input, "generator": "spring"}
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            assert "src/main/java/com/example/Application.java" in names

    def test_generate_spring_rejects_a_traversing_project_name(self, client, spring_class_diagram_input):
        """``project_name`` is a directory name; it must not escape the temp dir."""
        payload = {
            **spring_class_diagram_input,
            "generator": "spring",
            "config": {"project_name": "../../evil"},
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert "pom.xml" in archive.namelist()

    def test_generate_spring_rejects_an_invalid_package_name(self, client, spring_class_diagram_input):
        payload = {
            **spring_class_diagram_input,
            "generator": "spring",
            "config": {"package_name": "../../etc"},
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Validation Endpoint -- POST /besser_api/validate-diagram
# ---------------------------------------------------------------------------

class TestValidateDiagram:
    """Tests for the /validate-diagram endpoint."""

    def test_validate_valid_class_diagram(self, client, class_diagram_input):
        """A well-formed class diagram validates successfully."""
        response = client.post("/besser_api/validate-diagram", json=class_diagram_input)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True
        assert isinstance(data["errors"], list)
        assert len(data["errors"]) == 0

    def test_validate_single_class(self, client, single_class_input):
        """A single-class diagram validates successfully."""
        response = client.post("/besser_api/validate-diagram", json=single_class_input)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True

    def test_validate_class_diagram_with_enum(self, client, enumeration_model):
        """A class diagram with enumerations validates successfully."""
        payload = {
            "title": "EnumModel",
            "model": enumeration_model,
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True

    def test_validate_invalid_class_name_with_spaces(self, client):
        """A class name containing spaces triggers a validation error."""
        payload = {
            "title": "BadModel",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "class-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {"name": "Bad Class Name", "stereotype": None,
                                 "attributes": [], "methods": []},
                    },
                ],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert len(data["errors"]) > 0

    def test_validate_empty_class_name(self, client):
        """An empty class name triggers a validation error."""
        payload = {
            "title": "BadModel",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "class-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {"name": "", "stereotype": None,
                                 "attributes": [], "methods": []},
                    },
                ],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert len(data["errors"]) > 0

    @pytest.mark.parametrize("reference_title", ["", "   ", None])
    def test_validate_object_diagram_with_untitled_reference(self, client, reference_title):
        """Migrated projects carry an empty reference ``title``; validation must
        fall back to a default name instead of failing "Name cannot be empty"."""
        fixture_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "fixtures", "v4", "object_diagram_basic.json",
        )
        with open(fixture_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        reference = payload["model"]["referenceDiagramData"]
        if reference_title is None:
            reference.pop("title", None)
        else:
            reference["title"] = reference_title
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["errors"] == []
        assert data["isValid"] is True

    def test_validate_unsupported_diagram_type(self, client):
        """Unsupported diagram type returns isValid=False."""
        payload = {
            "title": "Unknown",
            "model": {"version": "4.0.0", "type": "UnknownDiagramType", "nodes": [], "edges": []},
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert any("Unsupported" in err for err in data["errors"])

    def test_validate_state_machine_valid(self, client, state_machine_input):
        """A valid state machine with an initial state passes validation."""
        response = client.post("/besser_api/validate-diagram", json=state_machine_input)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True

    def test_validate_state_machine_no_initial_state(self, client):
        """State machine without an initial state (no StateInitialNode) fails validation."""
        payload = {
            "title": "NoInitialSM",
            "model": {
                "version": "4.0.0",
                "type": "StateMachineDiagram",
                "nodes": [
                    {
                        "id": "state-1", "type": "State",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {"name": "StateA", "bodies": [], "fallbackBodies": []},
                    },
                ],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        # The first state must be initial; without StateInitialNode it fails
        assert len(data["errors"]) > 0

    def test_validate_state_machine_no_states(self, client):
        """State machine with no states fails validation."""
        payload = {
            "title": "EmptySM",
            "model": {
                "version": "4.0.0",
                "type": "StateMachineDiagram",
                "nodes": [],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert any("no states" in err.lower() for err in data["errors"])

    def test_validate_state_machine_duplicate_names(self, client):
        """State machine with duplicate state names fails validation."""
        payload = {
            "title": "DupSM",
            "model": {
                "version": "4.0.0",
                "type": "StateMachineDiagram",
                "nodes": [
                    {
                        "id": "init-node", "type": "StateInitialNode",
                        "position": {"x": 0, "y": 0}, "width": 45, "height": 45,
                        "measured": {"width": 45, "height": 45},
                        "data": {"name": ""},
                    },
                    {
                        "id": "state-1", "type": "State",
                        "position": {"x": 100, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {"name": "Alpha", "bodies": [], "fallbackBodies": []},
                    },
                    {
                        "id": "state-2", "type": "State",
                        "position": {"x": 400, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {"name": "Alpha", "bodies": [], "fallbackBodies": []},
                    },
                ],
                "edges": [
                    {
                        "id": "trans-init",
                        "source": "init-node", "target": "state-1",
                        "type": "StateTransition",
                        "sourceHandle": "Right", "targetHandle": "Left",
                        "data": {"name": "", "points": []},
                    },
                ],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert any("Alpha" in err for err in data["errors"])

    def test_validate_gui_diagram_always_valid(self, client):
        """GUINoCodeDiagram always returns valid (no metamodel validation)."""
        payload = {
            "title": "TestGUI",
            "model": {"type": "GUINoCodeDiagram"},
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True

    def test_validate_returns_warnings_list(self, client, class_diagram_input):
        """Validation response always includes a warnings list."""
        response = client.post("/besser_api/validate-diagram", json=class_diagram_input)
        assert response.status_code == 200
        data = response.json()
        assert "warnings" in data
        assert isinstance(data["warnings"], list)

    def test_design_check_warnings_leave_an_older_model_valid_and_generating(self, client, single_class_model):
        """A model saved before the #756 design checks, which trips only their warnings, still generates."""
        model = copy.deepcopy(single_class_model)
        # 'id' not the identifier
        model["nodes"][0]["data"]["attributes"].append(
            {"id": "attr-2", "name": "id", "attributeType": "int", "visibility": "public"}
        )
        model["nodes"].append({  # isolated
            "id": "class-2", "type": "class", "position": {"x": 300, "y": 0}, "width": 160, "height": 100,
            "data": {"name": "Note", "attributes": [], "methods": []},
        })
        payload = {"title": "SavedBefore756", "model": model, "generator": "python"}

        validation = client.post("/besser_api/validate-diagram", json=payload).json()
        assert validation["isValid"] is True
        assert validation["errors"] == []
        assert any("is not the identifier" in w for w in validation["warnings"])
        assert any("Isolated class" in w for w in validation["warnings"])

        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        assert "class Person" in response.text

    def test_validate_missing_model_field(self, client):
        """Request with empty model dict should handle gracefully."""
        payload = {"title": "NoModel", "model": {}}
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        # No type -> unsupported
        assert data["isValid"] is False

    def test_validate_object_diagram_missing_reference(self, client):
        """Object diagram without reference class data returns error."""
        payload = {
            "title": "ObjTest",
            "model": {
                "version": "4.0.0",
                "type": "ObjectDiagram",
                "nodes": [],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert any("reference" in err.lower() for err in data["errors"])

    def test_validate_user_diagram_has_no_reference_model_warnings(self, client, monkeypatch):
        """A user diagram is not warned about BESSER's own user reference model.

        The editor asks before generating a model with warnings (WME #752); the
        user cannot edit the reference model, so its warnings were a question
        on every JSON Object generation from a user diagram.
        """
        from besser.utilities.web_modeling_editor.backend.routers import validation_router as vr

        monkeypatch.setattr(vr.user_reference_domain_model, "validate", lambda raise_exception=True: {
            "success": True, "errors": [], "warnings": ["a warning on the reference model"]})
        payload = {"title": "UserProfile", "model": {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []}}

        data = client.post("/besser_api/validate-diagram", json=payload).json()

        assert data["isValid"] is True
        assert data["warnings"] == []

    def test_validate_user_diagram_runs_ocl_check(self, client, monkeypatch, route_settings):
        """With evaluation enabled, UserDiagram validation evaluates OCL against the object model."""
        route_settings.ocl_evaluation_enabled = True
        from besser.utilities.web_modeling_editor.backend.routers import validation_router as vr

        class _DummyObjectModel:
            objects = []

            @staticmethod
            def validate(*args, **kwargs):
                return {"success": True, "errors": [], "warnings": []}

        observed = {"called": False, "with_object_model": False}

        def _fake_process_object_diagram(_input_data, _domain_model):
            return _DummyObjectModel()

        def _fake_check_ocl_constraint(_domain_model, object_model=None, evaluate=True):
            observed["called"] = True
            observed["with_object_model"] = object_model is not None and evaluate
            return {
                "success": True,
                "message": "OCL executed",
                "valid_constraints": ["dummy"],
                "invalid_constraints": [],
            }

        monkeypatch.setattr(vr, "process_object_diagram", _fake_process_object_diagram)
        monkeypatch.setattr(vr, "check_ocl_constraint", _fake_check_ocl_constraint)

        payload = {
            "title": "UserProfile",
            "model": {
                "version": "4.0.0",
                "type": "UserDiagram",
                "nodes": [],
                "edges": [],
            },
        }

        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert observed["called"] is True
        assert observed["with_object_model"] is True
        assert data.get("valid_constraints") == ["dummy"]
        assert data.get("invalid_constraints") == []

    # -- BESSER-PEARL/BESSER#400: DateTime overlap invariant -----------------

    _OVERLAP_OCL = (
        "context Session\n"
        "inv NoRoomTimeOverlap:\n"
        "  Session.allInstances()->forAll(s1, s2 |\n"
        "    s1 <> s2 implies\n"
        "      s1.room <> s2.room or\n"
        "      s1.scheduleSlot.endTime <= s2.scheduleSlot.startTime or\n"
        "      s1.scheduleSlot.startTime >= s2.scheduleSlot.endTime\n"
        "  )"
    )

    @classmethod
    def _conference_payload(cls, slot_role: str) -> Dict[str, Any]:
        """Event / Session / Room / ScheduleSlot (DateTime start/end) + the issue's invariant."""
        nodes = []
        for cid, name, attrs in [
            ("c-event", "Event", [("title", "str")]),
            ("c-session", "Session", [("title", "str")]),
            ("c-room", "Room", [("name", "str")]),
            ("c-slot", "ScheduleSlot", [("startTime", "datetime"), ("endTime", "datetime")]),
        ]:
            nodes.append(_v4_node(cid, "class", {
                "name": name, "methods": [],
                "attributes": [
                    {"id": f"{cid}-{attr}", "name": attr, "attributeType": attr_type,
                     "visibility": "public"}
                    for attr, attr_type in attrs
                ],
            }))
        nodes.append(_v4_node("ocl-1", "ClassOCLConstraint", {"expression": cls._OVERLAP_OCL}))

        def _rel(rid, target, role):
            return {
                "id": rid, "type": "ClassBidirectional", "source": "c-session", "target": target,
                "data": {"name": rid, "sourceRole": "", "sourceMultiplicity": "0..*",
                         "targetRole": role, "targetMultiplicity": "1", "points": []},
            }

        return {
            "title": "Conference",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": nodes,
                "edges": [
                    _rel("SessionRoom", "c-room", ""),
                    _rel("SessionSlot", "c-slot", slot_role),
                    _rel("SessionEvent", "c-event", ""),
                ],
            },
        }

    def test_validate_datetime_overlap_invariant(self, client):
        """The issue's invariant is read once the role names it navigates exist; no generator can check it."""
        response = client.post(
            "/besser_api/validate-diagram", json=self._conference_payload("scheduleSlot")
        )
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is True
        assert data["valid_constraints"] == data["invalid_constraints"] == []
        [warning] = data["warnings"]
        assert "NoRoomTimeOverlap] is not checked by a FastAPI backend" in warning

    def test_validate_datetime_overlap_invariant_unnamed_role_hint(self, client):
        """An unnamed end defaults to the lower-cased class name ('scheduleslot'),
        so 's1.scheduleSlot' fails; the warning now says which name exists."""
        response = client.post("/besser_api/validate-diagram", json=self._conference_payload(""))
        assert response.status_code == 200
        data = response.json()
        [warning] = data["warnings"]
        assert "Property 'scheduleSlot' not found in context 'Session'" in warning
        assert "did you mean 'scheduleslot'?" in warning

    def test_validate_forwards_ocl_checker_warnings(self, client, monkeypatch):
        """Constraints the checker could not evaluate surface as diagram warnings."""
        from besser.utilities.web_modeling_editor.backend.routers import validation_router as vr

        def _fake_check_ocl_constraint(_domain_model, object_model=None, left_out=None):
            return {
                "success": True,
                "message": "",
                "valid_constraints": ["ok"],
                "invalid_constraints": [],
                "warnings": ["OCL [Session inv x] not evaluated against the object diagram: reason"],
            }

        monkeypatch.setattr(vr, "check_ocl_constraint", _fake_check_ocl_constraint)
        response = client.post(
            "/besser_api/validate-diagram", json=self._conference_payload("scheduleSlot")
        )
        assert response.status_code == 200
        assert response.json()["warnings"] == [
            "OCL [Session inv x] not evaluated against the object diagram: reason"
        ]


# ---------------------------------------------------------------------------
# Export BUML Endpoint -- POST /besser_api/export-buml
# ---------------------------------------------------------------------------

class TestExportBuml:
    """Tests for the /export-buml endpoint."""

    def test_export_class_diagram_as_buml(self, client, class_diagram_input):
        """Export a class diagram as executable BUML Python code."""
        response = client.post("/besser_api/export-buml", json=class_diagram_input)
        assert response.status_code == 200
        assert "text/plain" in response.headers.get("content-type", "")
        content_disp = response.headers.get("content-disposition", "")
        assert "domain_model.py" in content_disp
        body = response.text
        # The exported BUML code should reference the class names
        assert "Author" in body
        assert "Book" in body
        # Should contain BUML metamodel imports
        assert "DomainModel" in body or "domain_model" in body.lower()

    def test_export_single_class_as_buml(self, client, single_class_input):
        """Export a single-class diagram as BUML."""
        response = client.post("/besser_api/export-buml", json=single_class_input)
        assert response.status_code == 200
        body = response.text
        assert "Person" in body

    def test_export_state_machine_as_buml(self, client, state_machine_input):
        """Export a state machine diagram as BUML Python code."""
        response = client.post("/besser_api/export-buml", json=state_machine_input)
        assert response.status_code == 200
        content_disp = response.headers.get("content-disposition", "")
        assert "state_machine.py" in content_disp
        body = response.text
        assert "Idle" in body
        assert "Active" in body

    def test_export_unsupported_diagram_type(self, client):
        """Exporting an unsupported diagram type returns 400."""
        payload = {
            "title": "Unknown",
            "model": {"version": "4.0.0", "type": "UnknownType", "nodes": [], "edges": []},
        }
        response = client.post("/besser_api/export-buml", json=payload)
        assert response.status_code == 400
        data = response.json()
        assert "detail" in data

    def test_export_missing_diagram_type(self, client):
        """Exporting without a diagram type returns 400."""
        payload = {
            "title": "NoType",
            "model": {"version": "4.0.0", "nodes": [], "edges": []},
        }
        response = client.post("/besser_api/export-buml", json=payload)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Reverse Conversion -- POST /besser_api/get-json-model
# ---------------------------------------------------------------------------

class TestGetJsonModel:
    """Tests for the /get-json-model endpoint (BUML file upload to JSON)."""

    def _upload_buml_content(self, client, content: str, filename: str = "model.py"):
        """Helper to upload BUML content as a file."""
        file_bytes = content.encode("utf-8")
        files = {"buml_file": (filename, file_bytes, "text/plain")}
        return client.post("/besser_api/get-json-model", files=files)

    def test_upload_class_diagram_buml(self, client):
        """Upload a BUML domain model file and get back JSON.

        The parse_buml_content function execs the file in a sandbox and
        discovers Class/Enumeration instances. The code must use the
        metamodel constructors directly (no method calls like create_class).
        """
        buml_code = (
            "from besser.BUML.metamodel.structural import "
            "DomainModel, Class, Property, PrimitiveDataType\n\n"
            "str_type = PrimitiveDataType('str')\n"
            "person = Class(name='Person', attributes={Property(name='name', type=str_type)})\n"
            "domain_model = DomainModel('TestModel', types={person})\n"
        )
        response = self._upload_buml_content(client, buml_code, "domain_model.py")
        assert response.status_code == 200
        data = response.json()
        assert data["diagramType"] == "ClassDiagram"
        assert "model" in data
        assert data["model"]["type"] == "ClassDiagram"

    def test_upload_invalid_content(self, client):
        """Upload non-BUML content returns 400 (invalid Python syntax)."""
        response = self._upload_buml_content(client, "this is not valid python code }{}{", "bad.py")
        assert response.status_code == 400

    def test_upload_empty_file(self, client):
        """Upload an empty file returns 400."""
        response = self._upload_buml_content(client, "", "empty.py")
        assert response.status_code == 400

    def test_component_buml_with_relationships_round_trips(self, client):
        from besser.BUML.metamodel.uml_component import (
            Component, ComponentDependency, ComponentModel, Interface, InterfaceProvided,
        )
        from besser.utilities.buml_code_builder.component_model_builder import (
            component_model_to_code,
        )

        frontend, backend, api = Component("Frontend"), Component("Backend"), Interface("Api")
        model = ComponentModel("Shop", components={frontend, backend}, interfaces={api},
                               relationships={ComponentDependency(frontend, backend),
                                              InterfaceProvided(backend, api)})
        response = self._upload_buml_content(client, component_model_to_code(model), "shop.py")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["diagramType"] == "ComponentDiagram"
        assert {e["type"] for e in data["model"]["edges"]} == {
            "ComponentDependency", "ComponentProvidedInterface"}

    def test_deployment_buml_with_relationships_round_trips(self, client):
        from besser.BUML.metamodel.uml_deployment import (
            Artifact, CommunicationPath, DeploymentDependency, DeploymentModel, Node,
        )
        from besser.utilities.buml_code_builder.deployment_model_builder import (
            deployment_model_to_code,
        )

        web, db = Node("Web"), Node("Db")
        app, lib = Artifact("App", manifests=["c1"]), Artifact("Lib")
        web.add_artifact(app)
        model = DeploymentModel("Infra", nodes={web, db}, artifacts={lib},
                                relationships={CommunicationPath(web, db),
                                               DeploymentDependency(app, lib)})
        response = self._upload_buml_content(client, deployment_model_to_code(model), "infra.py")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["diagramType"] == "DeploymentDiagram"
        assert {e["type"] for e in data["model"]["edges"]} == {
            "DeploymentAssociation", "DeploymentDependency"}


# ---------------------------------------------------------------------------
# Middleware & Request Validation
# ---------------------------------------------------------------------------

class TestMiddlewareAndRequestValidation:
    """Tests for middleware behavior and request validation."""

    def test_security_headers_present(self, client):
        """Security headers are set on responses."""
        response = client.get("/health")
        assert response.headers.get("x-content-type-options") == "nosniff"
        assert response.headers.get("x-frame-options") == "DENY"
        assert response.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

    def test_invalid_json_body(self, client):
        """Sending malformed JSON returns 422 (Pydantic validation error)."""
        response = client.post(
            "/besser_api/generate-output",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_missing_required_fields(self, client):
        """Missing required fields (title, model) returns 422."""
        response = client.post("/besser_api/generate-output", json={})
        assert response.status_code == 422

    def test_request_too_large(self, client):
        """Requests exceeding MAX_REQUEST_SIZE (50MB) are rejected with 413."""
        # Simulate with content-length header (the middleware checks the header
        # before reading the body).
        large_size = 60 * 1024 * 1024  # 60 MB
        response = client.post(
            "/besser_api/generate-output",
            json={"title": "x", "model": {}},
            headers={"Content-Length": str(large_size)},
        )
        assert response.status_code == 413

    def test_nonexistent_endpoint_returns_404(self, client):
        """Request to non-existent path returns 404."""
        response = client.get("/besser_api/does-not-exist")
        assert response.status_code in (404, 405)


# ---------------------------------------------------------------------------
# Enumeration & Edge Cases in Generation
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for edge cases and special diagram features."""

    def test_generate_class_diagram_with_enumeration(self, client, enumeration_model):
        """Generating Python code from a diagram with enumerations."""
        payload = {
            "title": "EnumDiagram",
            "model": enumeration_model,
            "generator": "python",
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        body = response.text
        assert "Color" in body

    def test_generate_class_with_methods(self, client):
        """Generate code for a class that has methods."""
        payload = {
            "title": "MethodModel",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "class-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Calculator", "stereotype": None,
                            "attributes": [],
                            "methods": [
                                {"id": "method-1", "name": "+ add(a: int, b: int): int"},
                            ],
                        },
                    },
                ],
                "edges": [],
            },
            "generator": "python",
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        body = response.text
        assert "Calculator" in body

    def test_generate_with_inheritance(self, client):
        """Generate code for classes with inheritance relationship."""
        payload = {
            "title": "InheritModel",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "class-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Animal", "stereotype": None,
                            "attributes": [
                                {"id": "attr-1", "name": "species", "attributeType": "str", "visibility": "public"},
                            ],
                            "methods": [],
                        },
                    },
                    {
                        "id": "class-2", "type": "class",
                        "position": {"x": 0, "y": 200}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Dog", "stereotype": None,
                            "attributes": [], "methods": [],
                        },
                    },
                ],
                "edges": [
                    {
                        "id": "rel-1",
                        "source": "class-2", "target": "class-1",
                        "type": "ClassInheritance",
                        "sourceHandle": "Top", "targetHandle": "Bottom",
                        "data": {"points": []},
                    },
                ],
            },
            "generator": "python",
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        body = response.text
        assert "Animal" in body
        assert "Dog" in body

    def test_generate_abstract_class(self, client):
        """Generate code for an abstract class."""
        payload = {
            "title": "AbstractModel",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "class-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Shape", "stereotype": "abstract",
                            "attributes": [], "methods": [],
                        },
                    },
                ],
                "edges": [],
            },
            "generator": "python",
        }
        response = client.post("/besser_api/generate-output", json=payload)
        assert response.status_code == 200
        body = response.text
        assert "Shape" in body

    def test_validate_duplicate_enumeration_literal(self, client):
        """Duplicate enumeration literals cause a validation error.

        The ConversionError raised by the processor is caught by the
        validation endpoint's generic exception handler, which appends
        a generic error message to the errors list.
        """
        payload = {
            "title": "DupLiterals",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "enum-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Status", "stereotype": "enumeration",
                            "attributes": [
                                {"id": "lit-1", "name": "ACTIVE", "attributeType": "str", "visibility": "public"},
                                {"id": "lit-2", "name": "ACTIVE", "attributeType": "str", "visibility": "public"},
                            ],
                            "methods": [],
                        },
                    },
                ],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False
        assert len(data["errors"]) > 0

    def test_validate_empty_enumeration_literal_name(self, client):
        """Empty enumeration literal name causes a validation error."""
        payload = {
            "title": "EmptyLit",
            "model": {
                "version": "4.0.0",
                "type": "ClassDiagram",
                "nodes": [
                    {
                        "id": "enum-1", "type": "class",
                        "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                        "measured": {"width": 160, "height": 100},
                        "data": {
                            "name": "Status", "stereotype": "enumeration",
                            "attributes": [
                                {"id": "lit-1", "name": "", "attributeType": "str", "visibility": "public"},
                            ],
                            "methods": [],
                        },
                    },
                ],
                "edges": [],
            },
        }
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["isValid"] is False


# ---------------------------------------------------------------------------
# Deprecated Endpoint -- POST /besser_api/check-ocl
# ---------------------------------------------------------------------------

class TestDeprecatedEndpoints:
    """Tests for backwards-compatible deprecated endpoints."""

    def test_check_ocl_redirects_to_validate(self, client, class_diagram_input):
        """/check-ocl delegates to /validate-diagram and returns same structure."""
        response = client.post("/besser_api/check-ocl", json=class_diagram_input)
        assert response.status_code == 200
        data = response.json()
        assert "isValid" in data
        assert "errors" in data
        assert "warnings" in data


# ---------------------------------------------------------------------------
# Project Generation -- POST /besser_api/generate-output-from-project
# ---------------------------------------------------------------------------

class TestProjectGeneration:
    """Tests for the /generate-output-from-project endpoint."""

    def test_project_generation_missing_generator(self, client):
        """Project generation without generator in settings returns 400."""
        payload = {
            "id": "proj-1",
            "type": "Project",
            "name": "TestProject",
            "createdAt": "2025-01-01T00:00:00Z",
            "diagrams": {
                "ClassDiagram": [
                    {
                        "title": "Main",
                        "model": {
                            "version": "4.0.0",
                            "type": "ClassDiagram",
                            "nodes": [],
                            "edges": [],
                        },
                    }
                ],
            },
            "settings": {},
        }
        response = client.post("/besser_api/generate-output-from-project", json=payload)
        assert response.status_code == 400

    def test_project_generation_unsupported_generator(self, client):
        """Project generation with unsupported generator returns 400."""
        payload = {
            "id": "proj-1",
            "type": "Project",
            "name": "TestProject",
            "createdAt": "2025-01-01T00:00:00Z",
            "diagrams": {
                "ClassDiagram": [
                    {
                        "title": "Main",
                        "model": {
                            "version": "4.0.0",
                            "type": "ClassDiagram",
                            "nodes": [],
                            "edges": [],
                        },
                    }
                ],
            },
            "settings": {"generator": "nonexistent"},
        }
        response = client.post("/besser_api/generate-output-from-project", json=payload)
        assert response.status_code == 400

    def test_project_generation_python_from_class_diagram(self, client, class_diagram_model):
        """Generate Python code from a project with a class diagram."""
        payload = {
            "id": "proj-1",
            "type": "Project",
            "name": "TestProject",
            "createdAt": "2025-01-01T00:00:00Z",
            "currentDiagramType": "ClassDiagram",
            "currentDiagramIndices": {"ClassDiagram": 0},
            "diagrams": {
                "ClassDiagram": [
                    {
                        "title": "LibraryModel",
                        "model": class_diagram_model,
                    }
                ],
            },
            "settings": {"generator": "python"},
        }
        response = client.post("/besser_api/generate-output-from-project", json=payload)
        assert response.status_code == 200
        body = response.text
        assert "Author" in body
        assert "Book" in body

    def test_project_backend_generation_runs_nn_implemented_method(self, client):
        """A method implemented by a project NNDiagram becomes an endpoint running that network."""
        fixture = os.path.join(
            os.path.dirname(__file__), os.pardir, "converters", "nn", "fixtures", "tutorial_example.json"
        )
        with open(fixture, encoding="utf-8") as f:
            nn_model = json.load(f)

        class_model = {
            "version": "4.0.0",
            "type": "ClassDiagram",
            "nodes": [
                {
                    "id": "cls-classifier", "type": "class",
                    "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                    "data": {
                        "name": "Classifier", "stereotype": None, "attributes": [],
                        "methods": [
                            {
                                "id": "meth-predict", "name": "predict", "visibility": "public",
                                "parameters": [{"id": "p-pixels", "name": "pixels", "parameterType": "any"}],
                                "returnType": "any", "attributeType": "any",
                                "implementationType": "neural_network", "neuralNetworkId": "nn-diagram-1",
                            },
                        ],
                    },
                },
            ],
            "edges": [],
        }
        payload = {
            "id": "proj-nn",
            "type": "Project",
            "name": "NNProject",
            "createdAt": "2025-01-01T00:00:00Z",
            "currentDiagramType": "ClassDiagram",
            "currentDiagramIndices": {"ClassDiagram": 0, "NNDiagram": 0},
            "diagrams": {
                "ClassDiagram": [{"id": "class-diagram-1", "title": "Domain", "model": class_model}],
                "NNDiagram": [{"id": "nn-diagram-1", "title": "Tutorial", "model": nn_model}],
            },
            "settings": {"generator": "backend"},
        }
        response = client.post("/besser_api/generate-output-from-project", json=payload)
        assert response.status_code == 200, response.text

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = set(archive.namelist())
            router = archive.read("routers/classifier_methods.py").decode("utf-8")
            requirements = archive.read("requirements.txt").decode("utf-8")

        assert "nn_runtime.py" in names
        assert "neural_networks/__init__.py" in names
        assert "neural_networks/weights/README.md" in names
        network_modules = [n for n in names if n.startswith("neural_networks/") and n.count("/") == 1
                           and n.endswith(".py") and not n.endswith("__init__.py")]
        assert len(network_modules) == 1
        module_name = network_modules[0].split("/")[1][:-3]
        assert f'run_network("{module_name}", [pixels])' in router
        assert "has no implementation" not in router
        assert "torch" in requirements


# ---------------------------------------------------------------------------
# Recommendation Endpoints
# ---------------------------------------------------------------------------

class TestDockerComposeRouting:
    @staticmethod
    def _project_input(generator, diagram_type, model):
        from besser.utilities.web_modeling_editor.backend.models import ProjectInput

        return ProjectInput(
            id="routing-project",
            type="Project",
            name="Routing Project",
            createdAt="2026-08-05T00:00:00Z",
            currentDiagramType=diagram_type,
            currentDiagramIndices={diagram_type: 0},
            diagrams={
                diagram_type: [{
                    "id": "diagram-1",
                    "title": diagram_type,
                    "model": model,
                    "lastUpdate": "2026-08-05T00:00:00Z",
                }],
            },
            settings={"generator": generator},
        )

    def test_single_docker_compose_uses_deploymentuml_handler(self, monkeypatch):
        from besser.utilities.web_modeling_editor.backend.models import DiagramInput
        from besser.utilities.web_modeling_editor.backend.services.generation import dispatch

        async def fake_deployment_handler(*_args, **_kwargs):
            return "docker-compose-handler"

        async def fake_class_handler(*_args, **_kwargs):
            pytest.fail("Docker Compose must not use the core class-diagram handler")

        monkeypatch.setattr(
            dispatch, "_handle_deployment_diagram_generation", fake_deployment_handler
        )
        monkeypatch.setattr(
            dispatch, "_handle_class_diagram_generation", fake_class_handler
        )

        result = _run(dispatch.generate_from_diagram(DiagramInput(
            title="Deployment",
            model={
                "version": "4.0.0",
                "type": "DeploymentDiagram",
                "nodes": [],
                "edges": [],
            },
            generator="docker_compose",
        )))

        assert result == "docker-compose-handler"

    def test_single_terraform_bypasses_deploymentuml_handler(
        self, monkeypatch, class_diagram_model
    ):
        from besser.utilities.web_modeling_editor.backend.models import DiagramInput
        from besser.utilities.web_modeling_editor.backend.services.generation import dispatch

        from besser.utilities.web_modeling_editor.backend.services.exceptions import ValidationError

        async def fake_deployment_handler(*_args, **_kwargs):
            pytest.fail("Terraform must not enter the DeploymentUML handler")

        monkeypatch.setattr(
            dispatch, "_handle_deployment_diagram_generation", fake_deployment_handler
        )

        # No diagram carries its deployment model: refused up front (it reached
        # the class-diagram handler and crashed there).
        with pytest.raises(ValidationError, match="deployment model"):
            _run(dispatch.generate_from_diagram(DiagramInput(
                title="Core deployment",
                model=class_diagram_model,
                generator="terraform",
            )))

    def test_project_docker_compose_uses_project_handler(self, monkeypatch):
        from besser.utilities.web_modeling_editor.backend.services.generation import dispatch

        async def fake_project_handler(*_args, **_kwargs):
            return "docker-compose-project-handler"

        monkeypatch.setattr(
            dispatch, "_handle_deployment_project_generation", fake_project_handler
        )

        project = self._project_input(
            "docker_compose",
            "DeploymentDiagram",
            {
                "version": "4.0.0",
                "type": "DeploymentDiagram",
                "nodes": [],
                "edges": [],
            },
        )

        result = _run(dispatch.generate_from_project(project))

        assert result == "docker-compose-project-handler"

    def test_project_docker_compose_maps_governance_dsl_validation_to_422(self, monkeypatch):
        from fastapi import HTTPException
        from besser.utilities.web_modeling_editor.backend.routers import generation_router
        from besser.utilities.web_modeling_editor.backend.services.generation import dispatch
        from besser.utilities.web_modeling_editor.backend.services.exceptions import (
            GovernanceDslValidationError,
        )

        async def fake_project_handler(*_args, **_kwargs):
            raise GovernanceDslValidationError(
                "Invalid Governance DSL on merging gateway 'gw1': "
                "Governance DSL syntax error: line 1:8 mismatched input"
            )

        monkeypatch.setattr(
            dispatch,
            "_handle_deployment_project_generation",
            fake_project_handler,
        )

        project = self._project_input(
            "docker_compose",
            "DeploymentDiagram",
            {
                "version": "4.0.0",
                "type": "DeploymentDiagram",
                "nodes": [],
                "edges": [],
            },
        )

        with pytest.raises(HTTPException) as exc_info:
            _run(generation_router.generate_code_output_from_project(project))

        assert exc_info.value.status_code == 422
        assert "merging gateway 'gw1'" in exc_info.value.detail
        assert "syntax error" in exc_info.value.detail

    def test_project_terraform_bypasses_project_handler(
        self, monkeypatch, class_diagram_model
    ):
        from besser.utilities.web_modeling_editor.backend.services.generation import dispatch

        async def fake_project_handler(*_args, **_kwargs):
            pytest.fail("Terraform must not enter the Docker Compose project handler")

        async def fake_generate(diagram_input):
            assert diagram_input.generator == "terraform"
            return "master-fallback"

        monkeypatch.setattr(
            dispatch, "_handle_deployment_project_generation", fake_project_handler
        )
        monkeypatch.setattr(dispatch, "generate_from_diagram", fake_generate)

        project = self._project_input(
            "terraform",
            "ClassDiagram",
            class_diagram_model,
        )

        result = _run(dispatch.generate_from_project(project))

        assert result == "master-fallback"

    _DEPLOYMENT = {
        "version": "4.0.0",
        "type": "DeploymentDiagram",
        "nodes": [
            {"id": "host", "type": "deploymentNode", "position": {"x": 0, "y": 0},
             "width": 300, "height": 200,
             "data": {"name": "Host", "stereotype": "node", "isComponentHeaderShown": True}},
            {"id": "app", "type": "deploymentArtifact", "parentId": "host",
             "position": {"x": 10, "y": 40}, "width": 160, "height": 40,
             "data": {"name": "App", "manifests": []}},
        ],
        "edges": [],
    }

    # The same deployment in the legacy v3 editor shape, rejected with HTTP 400.
    _DEPLOYMENT_V3 = {
        "version": "3.0.0",
        "type": "DeploymentDiagram",
        "elements": {
            "host": {"id": "host", "name": "Host", "type": "DeploymentNode", "owner": None,
                     "bounds": {"x": 0, "y": 0, "width": 300, "height": 200},
                     "stereotype": "node", "displayStereotype": True},
            "app": {"id": "app", "name": "App", "type": "DeploymentArtifact", "owner": "host",
                    "bounds": {"x": 10, "y": 40, "width": 160, "height": 40},
                    "manifests": []},
        },
        "relationships": {},
    }

    @staticmethod
    def _zip_names(response):
        assert response.status_code == 200, response.text
        assert "application/zip" in response.headers.get("content-type", "")
        assert "docker_compose.zip" in response.headers.get("content-disposition", "")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            return set(archive.namelist())

    def test_single_docker_compose_returns_the_registered_zip(self, client):
        response = client.post("/besser_api/generate-output", json={
            "title": "Deployment", "model": self._DEPLOYMENT, "generator": "docker_compose",
        })
        assert self._zip_names(response) == {"docker-compose.yml", "BESSER_GENERATION.md"}

    def test_project_docker_compose_returns_zip_with_provenance(self, client):
        project = self._project_input("docker_compose", "DeploymentDiagram", self._DEPLOYMENT)
        response = client.post("/besser_api/generate-output-from-project",
                               json=project.model_dump(mode="json"))
        assert self._zip_names(response) == {"docker-compose.yml", "BESSER_GENERATION.md"}

    def test_project_docker_compose_reports_an_invalid_deployment_as_400(self, client):
        model = copy.deepcopy(self._DEPLOYMENT)
        model["edges"].append({
            "id": "bad", "type": "DeploymentAssociation", "source": "host", "target": "app",
            "sourceHandle": "right", "targetHandle": "left", "data": {"points": []},
        })
        project = self._project_input("docker_compose", "DeploymentDiagram", model)
        response = client.post("/besser_api/generate-output-from-project",
                               json=project.model_dump(mode="json"))
        assert response.status_code == 400
        assert "bad" in response.json()["detail"]

    def test_single_docker_compose_rejects_a_legacy_v3_deployment(self, client):
        response = client.post("/besser_api/generate-output", json={
            "title": "Deployment", "model": self._DEPLOYMENT_V3, "generator": "docker_compose",
        })
        assert response.status_code == 400
        assert "legacy v3 editor format" in response.json()["detail"]

    def test_project_docker_compose_rejects_a_legacy_v3_deployment(self, client):
        project = self._project_input("docker_compose", "DeploymentDiagram", self._DEPLOYMENT)
        payload = project.model_dump(mode="json")
        payload["diagrams"]["DeploymentDiagram"][0]["model"] = self._DEPLOYMENT_V3
        response = client.post("/besser_api/generate-output-from-project", json=payload)
        assert response.status_code == 400
        assert "legacy v3 editor format" in response.json()["detail"]

    @pytest.mark.parametrize("diagram_type, element_type", [
        ("ComponentDiagram", "Component"),
        ("DeploymentDiagram", "DeploymentNode"),
    ])
    def test_validate_rejects_legacy_v3_component_and_deployment(self, client, diagram_type, element_type):
        response = client.post("/besser_api/validate-diagram", json={
            "title": "Legacy",
            "model": {
                "version": "3.0.0", "type": diagram_type,
                "elements": {"x": {"id": "x", "name": "X", "type": element_type, "owner": None,
                                   "bounds": {"x": 0, "y": 0, "width": 160, "height": 100}}},
                "relationships": {},
            },
        })
        assert response.status_code == 400
        assert "legacy v3 editor format" in response.json()["detail"]

    def test_validate_reads_a_v4_deployment(self, client):
        response = client.post("/besser_api/validate-diagram", json={
            "title": "Deployment", "model": self._DEPLOYMENT,
        })
        assert response.status_code == 200, response.text
        assert response.json()["isValid"] is True, response.json()

    def test_configuration_error_maps_to_500_with_its_message(self):
        from fastapi import HTTPException
        from besser.utilities.web_modeling_editor.backend.routers.error_handler import (
            handle_endpoint_errors,
        )
        from besser.utilities.web_modeling_editor.backend.services.exceptions import (
            ConfigurationError,
        )

        @handle_endpoint_errors("missing_dependency")
        async def endpoint():
            raise ConfigurationError("install governancedsl==0.1.1")

        with pytest.raises(HTTPException) as exc_info:
            _run(endpoint())
        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "install governancedsl==0.1.1"


class TestRecommendationEndpoints:
    """Tests for recommendation-related endpoints."""

    _AUTH_HEADERS = {"X-GitHub-Session": "test-session"}

    @pytest.fixture(autouse=True)
    def _bypass_github_auth(self, monkeypatch):
        """Neutralize the GitHub OAuth gate so the test can drive real logic."""
        from besser.utilities.web_modeling_editor.backend.routers import generation_router as gr
        monkeypatch.setattr(gr, "get_user_token", lambda _sessions, _session: "fake-token")

    def test_recommend_agent_config_llm_success_normalizes_output(self, client, monkeypatch):
        """LLM recommendation endpoint returns normalized config payload."""
        from besser.utilities.web_modeling_editor.backend.routers import generation_router as gr

        def _fake_profile_document(_model):
            return {"profile": {"age": 34, "notes": "test"}}

        def _fake_call_openai_chat(*_args, **_kwargs):
            return json.dumps(
                {
                    "presentation": {
                        "agentLanguage": "klingon",
                        "interfaceStyle": {
                            "size": 200,
                            "lineSpacing": 0,
                            "alignment": "diagonal",
                        },
                    },
                    "modality": {"inputModalities": ["speech"]},
                    "content": {"adaptContentToUserProfile": True},
                    "system": {
                        "agentPlatform": "desktop_app",
                        "llm": {"provider": "openai", "model": "gpt-5-mini"},
                    },
                }
            )

        monkeypatch.setattr(gr, "_generate_user_profile_document", _fake_profile_document)
        monkeypatch.setattr(gr, "call_openai_chat", _fake_call_openai_chat)

        payload = {
            "userProfileModel": {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []},
            "userProfileName": "Alice",
            "model": "gpt-5-mini",
            "currentConfig": {},
        }

        response = client.post(
            "/besser_api/recommend-agent-config-llm",
            json=payload,
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 200
        data = response.json()

        assert data["source"] == "openai"
        assert data["model"] == "gpt-5-mini"
        assert "generatedAt" in data
        assert data["config"]["content"]["userProfileName"] == "Alice"
        # Clamped and sanitized by normalize_recommended_agent_config
        assert data["config"]["presentation"]["interfaceStyle"]["size"] == 32
        assert data["config"]["presentation"]["interfaceStyle"]["lineSpacing"] == 1
        assert data["config"]["presentation"]["agentLanguage"] == "original"
        assert data["config"]["system"]["agentPlatform"] == "streamlit"
        assert data["config"]["modality"]["inputModalities"] == ["text", "speech"]

    def test_recommend_agent_config_llm_invalid_payload_returns_400(self, client):
        """LLM recommendation requires a userProfileModel object."""
        response = client.post(
            "/besser_api/recommend-agent-config-llm",
            json={"userProfileName": "Alice"},
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 400
        assert "userProfileModel" in response.json().get("detail", "")

    def test_recommend_agent_config_llm_parse_error_returns_500(self, client, monkeypatch):
        """Invalid LLM text should surface as a parse failure mapped to 500."""
        from besser.utilities.web_modeling_editor.backend.routers import generation_router as gr

        monkeypatch.setattr(gr, "_generate_user_profile_document", lambda _m: {"profile": {}})
        monkeypatch.setattr(gr, "call_openai_chat", lambda *_args, **_kwargs: "not-json")

        payload = {
            "userProfileModel": {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []},
            "userProfileName": "Alice",
        }
        response = client.post(
            "/besser_api/recommend-agent-config-llm",
            json=payload,
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 500
        assert "Failed to parse LLM recommendation response" in response.json().get("detail", "")

    def test_recommend_agent_config_llm_runtime_error_returns_400(self, client, monkeypatch):
        """Runtime errors from the LLM client should map to HTTP 400."""
        from besser.utilities.web_modeling_editor.backend.routers import generation_router as gr

        def _raise_runtime_error(*_args, **_kwargs):
            raise RuntimeError("Missing OpenAI API key")

        monkeypatch.setattr(gr, "_generate_user_profile_document", lambda _m: {"profile": {}})
        monkeypatch.setattr(gr, "call_openai_chat", _raise_runtime_error)

        payload = {
            "userProfileModel": {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []},
        }
        response = client.post(
            "/besser_api/recommend-agent-config-llm",
            json=payload,
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 400
        assert "Missing OpenAI API key" in response.json().get("detail", "")

    def test_agent_config_manual_mapping_success(self, client):
        """Manual mapping endpoint returns mapping metadata."""
        response = client.get(
            "/besser_api/agent-config-manual-mapping",
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "manual_mapping"
        assert "generatedAt" in data
        assert "mapping" in data
        assert "rules" in data["mapping"]
        assert isinstance(data["mapping"]["rules"], list)

    def test_recommend_agent_config_mapping_success(self, client, monkeypatch):
        """Manual recommendation endpoint returns config and matching metadata."""
        from besser.utilities.web_modeling_editor.backend.routers import generation_router as gr

        monkeypatch.setattr(gr, "_generate_user_profile_document", lambda _m: {"profile": {"age": 70}})

        def _fake_manual_mapping(*_args, **_kwargs):
            return {
                "config": {"behavior": {"responseTiming": "instant"}},
                "matchedRules": [{"id": "older_adults_readability"}],
                "signals": {"age": 70},
            }

        monkeypatch.setattr(gr, "build_manual_mapping_recommendation", _fake_manual_mapping)

        payload = {
            "userProfileModel": {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []},
            "userProfileName": "Bob",
            "currentConfig": {},
        }

        response = client.post(
            "/besser_api/recommend-agent-config-mapping",
            json=payload,
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "manual_mapping"
        assert data["config"]["behavior"]["responseTiming"] == "instant"
        assert data["matchedRules"][0]["id"] == "older_adults_readability"
        assert data["signals"]["age"] == 70

    def test_recommend_agent_config_mapping_invalid_payload_returns_400(self, client):
        """Manual recommendation endpoint validates userProfileModel presence/type."""
        response = client.post(
            "/besser_api/recommend-agent-config-mapping",
            json={"userProfileName": "Bob"},
            headers=self._AUTH_HEADERS,
        )
        assert response.status_code == 400
        assert "userProfileModel" in response.json().get("detail", "")

    # -----------------------------------------------------------------------
    # Behavioral integration tests — exercise the real helpers (only mock the
    # OpenAI HTTP call and the PyGithub wrapper). These complement the plumbing
    # tests above by validating that the recommendation pipeline + chatbot
    # deploy path produce the expected end-to-end behavior.
    # -----------------------------------------------------------------------

    @staticmethod
    def _build_user_profile_diagram_payload(age: int) -> Dict[str, Any]:
        """Return a real v4 UserDiagram with a User root and a Personal_Information
        child object holding ``age``. The reference user_buml_model.User class
        looks up children via the ``Personal_Information_end`` association, so
        the User class needs an instance with that attribute populating the
        ``age`` slot to drive the manual mapping rules deterministically.
        """
        return {
            "version": "4.0.0",
            "type": "UserDiagram",
            "nodes": [
                {
                    "id": "user-1", "type": "UserModelName",
                    "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                    "measured": {"width": 200, "height": 100},
                    "data": {
                        "name": "alice",
                        "className": "User",
                        "attributes": [],
                    },
                },
                {
                    "id": "pi-1", "type": "UserModelName",
                    "position": {"x": 300, "y": 0}, "width": 200, "height": 100,
                    "measured": {"width": 200, "height": 100},
                    "data": {
                        "name": "alice_personal_info",
                        "className": "Personal_Information",
                        "attributes": [
                            {
                                "id": "pi-1-age",
                                "name": "age",
                                "attributeOperator": "==",
                                "attributeValue": str(age),
                            },
                        ],
                    },
                },
            ],
            "edges": [
                {
                    "id": "link-pi",
                    "source": "user-1", "target": "pi-1",
                    "type": "ObjectLink",
                    "sourceHandle": "Right", "targetHandle": "Left",
                    "data": {"name": "Personal_Information_end", "points": []},
                },
            ],
        }

    def test_recommend_agent_config_mapping_end_to_end_no_llm(self, client, monkeypatch):
        """End-to-end: real ``_generate_user_profile_document`` + real
        ``build_manual_mapping_recommendation``. A profile with age >= 60 must
        trigger the ``older_adults_readability`` rule, which sets
        ``presentation.interfaceStyle.size = 20`` (>= 18 per the rule).
        """
        from besser.utilities.web_modeling_editor.backend.routers import (
            generation_router as gr,
        )
        # The mapping endpoint does not require GitHub auth, but neutralize the
        # gate proactively in case item #1 adds it: our header is fake.
        monkeypatch.setattr(gr, "get_user_token", lambda _sessions, _session: "fake-token")

        payload = {
            "userProfileModel": self._build_user_profile_diagram_payload(age=72),
            "userProfileName": "GrandmaAlice",
            "currentConfig": {},
        }

        response = client.post(
            "/besser_api/recommend-agent-config-mapping",
            json=payload,
            headers={"X-GitHub-Session": "fake-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "manual_mapping"

        config = data["config"]
        # Top-level structural keys must be present.
        for top_key in ("presentation", "modality", "behavior", "content", "system"):
            assert top_key in config, f"missing top-level key: {top_key}"

        # Older-adults rule fired → font size at least 18 (rule sets 20, normalize
        # caps at 32). The signal must surface in matchedRules + signals.
        assert config["presentation"]["interfaceStyle"]["size"] >= 18
        assert config["presentation"]["interfaceStyle"]["size"] <= 32
        assert config["content"]["userProfileName"] == "GrandmaAlice"
        assert config["content"]["adaptContentToUserProfile"] is True

        matched_ids = {rule.get("id") for rule in data.get("matchedRules", [])}
        assert "older_adults_readability" in matched_ids
        # The age signal must be detected from the Personal_Information.age slot.
        assert data.get("signals", {}).get("age") == 72

    def test_recommend_agent_config_llm_real_normalization_clamps_out_of_range(self, client, monkeypatch):
        """End-to-end LLM path: real ``_generate_user_profile_document`` and real
        ``normalize_recommended_agent_config`` — only the OpenAI HTTP call
        (``call_openai_chat``) is mocked. Out-of-range LLM values (size=999,
        speed=5.0, agentLanguage=klingon) must be clamped/whitelisted by the
        real normalizer.
        """
        from besser.utilities.web_modeling_editor.backend.routers import (
            generation_router as gr,
        )
        monkeypatch.setattr(gr, "get_user_token", lambda _sessions, _session: "fake-token")

        canned_llm_response = {
            "presentation": {
                "agentLanguage": "klingon",  # not in allow-list → fallback to default
                "interfaceStyle": {
                    "size": 999,             # clamped to <= 32
                    "lineSpacing": 12,       # clamped to <= 3
                },
                "voiceStyle": {
                    "speed": 5.0,            # clamped to <= 2.0
                },
            },
            "modality": {"inputModalities": ["text"]},
            "system": {"agentPlatform": "desktop_app"},  # not allowed → default
        }

        def _fake_call_openai_chat(*_args, **_kwargs):
            return json.dumps(canned_llm_response)

        # Only the OpenAI HTTP call is mocked.
        monkeypatch.setattr(gr, "call_openai_chat", _fake_call_openai_chat)

        payload = {
            "userProfileModel": self._build_user_profile_diagram_payload(age=42),
            "userProfileName": "Bob",
            "model": "gpt-5-mini",
            "currentConfig": {},
        }

        response = client.post(
            "/besser_api/recommend-agent-config-llm",
            json=payload,
            headers={"X-GitHub-Session": "fake-session"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "openai"
        config = data["config"]

        # size clamped to allowed [10, 32].
        assert config["presentation"]["interfaceStyle"]["size"] <= 32
        assert config["presentation"]["interfaceStyle"]["size"] >= 10
        # lineSpacing clamped to allowed [1, 3].
        assert config["presentation"]["interfaceStyle"]["lineSpacing"] <= 3
        # voiceStyle.speed clamped to allowed [0.5, 2.0].
        assert config["presentation"]["voiceStyle"]["speed"] <= 2.0
        assert config["presentation"]["voiceStyle"]["speed"] >= 0.5
        # agentLanguage falls back to a whitelist value (default "original").
        assert config["presentation"]["agentLanguage"] in (
            "original", "english", "french", "german", "spanish",
            "luxembourgish", "portuguese",
        )
        # agentPlatform falls back to a whitelist value (default "streamlit").
        assert config["system"]["agentPlatform"] in (
            "websocket", "streamlit", "telegram",
        )
        assert config["content"]["userProfileName"] == "Bob"


class TestRecommendationEndpointsAuth:
    """Auth-gate tests for the GitHub-session-protected recommendation endpoints.

    This class deliberately does NOT define the ``_bypass_github_auth`` autouse
    fixture used by ``TestRecommendationEndpoints`` so that ``_require_github_session``
    runs for real and rejects requests missing the ``X-GitHub-Session`` header
    with HTTP 401. /recommend-agent-config-llm is in ``test_server_ai_key.py``.
    """

    def test_agent_config_manual_mapping_requires_session(self, client):
        response = client.get("/besser_api/agent-config-manual-mapping")
        assert response.status_code == 401
        detail = response.json().get("detail", "")
        assert "GitHub" in detail

    def test_recommend_agent_config_mapping_requires_session(self, client):
        response = client.post(
            "/besser_api/recommend-agent-config-mapping",
            json={"userProfileModel": {}},
        )
        assert response.status_code == 401
        detail = response.json().get("detail", "")
        assert "GitHub" in detail


# ---------------------------------------------------------------------------
# Standalone Chatbot Deployment -- POST /besser_api/github/deploy-webapp
# ---------------------------------------------------------------------------

class TestStandaloneChatbotDeploy:
    """Behavioral test for the chatbot deploy path with mocked PyGithub."""

    @staticmethod
    def _minimal_agent_diagram() -> Dict[str, Any]:
        """Return a minimal valid v4 AgentDiagram (StateInitialNode + AgentState
        connected by AgentStateTransitionInit).
        """
        return {
            "version": "4.0.0",
            "type": "AgentDiagram",
            "nodes": [
                {
                    "id": "init-node", "type": "StateInitialNode",
                    "position": {"x": 0, "y": 0}, "width": 45, "height": 45,
                    "measured": {"width": 45, "height": 45},
                    "data": {"name": ""},
                },
                {
                    "id": "state-1", "type": "AgentState",
                    "position": {"x": 100, "y": 0}, "width": 160, "height": 100,
                    "measured": {"width": 160, "height": 100},
                    "data": {"name": "Greet", "bodies": [], "fallbackBodies": []},
                },
            ],
            "edges": [
                {
                    "id": "trans-init",
                    "source": "init-node", "target": "state-1",
                    "type": "AgentStateTransitionInit",
                    "sourceHandle": "Right", "targetHandle": "Left",
                    "data": {"name": "", "points": []},
                },
            ],
        }

    def test_deploy_target_agent_invokes_chatbot_path(self, client, monkeypatch):
        """``deploy_target='agent'`` should drive the standalone-chatbot
        deployment branch: response.deployment_type == 'chatbot' and the
        mocked PyGithub helper must be called with a render.yaml that
        contains ``python -u "<slug>.py"`` (the chatbot startCommand).
        """
        from besser.utilities.web_modeling_editor.backend.routers import (
            github_deploy_api as deploy_mod,
        )
        from besser.utilities.web_modeling_editor.backend.routers import (
            generation_router as gr,
        )

        # Auth gate: pass through to the chatbot path with a fake token.
        monkeypatch.setattr(deploy_mod, "get_user_token", lambda _sessions, _session: "fake-token")
        monkeypatch.setattr(gr, "get_user_token", lambda _sessions, _session: "fake-token")

        captured: Dict[str, Any] = {
            "create_calls": 0,
            "push_calls": [],
            "render_yaml_content": None,
            "deployment_type_in_readme": None,
        }

        # Build an async stub for the GithubService that records calls and
        # snapshots the render.yaml content during push_directory_to_repo
        # (before the temp dir is cleaned up).
        class _FakeGithubService:
            def __init__(self):
                pass

            async def get_authenticated_user(self):
                return {"login": "octocat"}

            async def get_file_content(self, *_args, **_kwargs):
                # No prior render.yaml exists → first deploy.
                return None

            async def get_branches(self, *_args, **_kwargs):
                return ["main"]

            async def get_default_branch(self, *_args, **_kwargs):
                return "main"

            async def create_repository(self, *_args, **kwargs):
                captured["create_calls"] += 1
                return {"default_branch": "main"}

            async def update_repository(self, *_args, **_kwargs):
                return {}

            async def push_directory_to_repo(
                self,
                owner: str,
                repo_name: str,
                directory_path: str,
                commit_message: str = "",
                branch: str = "main",
                preserve_existing_files: bool = False,
            ):
                # Snapshot render.yaml *before* the caller's tempdir cleanup.
                render_path = os.path.join(directory_path, "render.yaml")
                if os.path.isfile(render_path):
                    with open(render_path, "r", encoding="utf-8") as handle:
                        captured["render_yaml_content"] = handle.read()
                captured["push_calls"].append({
                    "owner": owner,
                    "repo_name": repo_name,
                    "branch": branch,
                    "commit_message": commit_message,
                })
                return {"total_files": 7, "commit_sha": "deadbeef", "own_commit_sha": "deadbeef",
                        "status": "pushed", "conflict_branch": None, "warnings": []}

            def get_deployment_urls(self, owner: str, repo_name: str):
                # The two links GitHubService.get_deployment_urls always returns.
                return {
                    "github": f"https://github.com/{owner}/{repo_name}",
                    "render": "https://render.com/deploy",
                    "render_dashboard": "https://dashboard.render.com/blueprints",
                }

            def generate_readme_content(self, name, deploy_instructions=False,
                                        owner="", repo_name="", deployment_type="webapp", description="",
                                        baf_package=""):
                captured["deployment_type_in_readme"] = deployment_type
                captured["baf_package_in_readme"] = baf_package
                captured["description_in_readme"] = description
                return f"# {name}\n"

        fake_service = _FakeGithubService()
        monkeypatch.setattr(
            deploy_mod, "create_github_service", lambda _token: fake_service,
        )

        # Replace the BAFGenerator with a no-op stub so we don't need to set
        # up a fully-resolvable agent runtime — that's tested elsewhere. The
        # contract under test is the chatbot deploy *plumbing*, not the BAF
        # output. The stub just needs to populate temp_dir so the render.yaml
        # writer has somewhere to live.
        class _FakeBAFGenerator:
            def __init__(self, agent_model, output_dir, config=None,
                         config_yaml=None, openai_api_key=None,
                         generation_mode=None):
                self.output_dir = output_dir

            def generate(self):
                os.makedirs(self.output_dir, exist_ok=True)
                # Emit a placeholder file so push_directory_to_repo has at
                # least one file to walk.
                with open(os.path.join(self.output_dir, "agent.py"), "w",
                          encoding="utf-8") as f:
                    f.write("# generated agent stub\n")

        from types import SimpleNamespace as _NS
        monkeypatch.setattr(
            deploy_mod, "get_generator_info",
            lambda _name: _NS(generator_class=_FakeBAFGenerator),
        )

        # Required by the chatbot path's render.yaml writer to derive a slug.
        # Use the project-shaped Body that the deploy_webapp_to_github reads.
        body = {
            "id": "proj-1",
            "name": "ChatProj",
            "description": "Answers library questions.",
            "type": "Project",
            "diagrams": {
                "AgentDiagram": [
                    {
                        "title": "MyChatbot",
                        "model": self._minimal_agent_diagram(),
                    }
                ],
            },
            "currentDiagramIndices": {"AgentDiagram": 0},
            "deploy_config": {
                "target": "agent",
                "repo_name": "my-chatbot",
                "is_private": False,
                "use_existing": False,
            },
        }

        response = client.post(
            "/besser_api/github/deploy-webapp",
            json=body,
            headers={"X-GitHub-Session": "fake-session"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        # Endpoint reports the chatbot flavor.
        assert data["deployment_type"] == "chatbot"
        assert data["success"] is True
        # The README was rendered with deployment_type='chatbot'.
        assert captured["deployment_type_in_readme"] == "chatbot"
        # ...and with the project's description (#750).
        assert captured["description_in_readme"] == "Answers library questions."

        # PyGithub helper saw exactly one create + one push call.
        assert captured["create_calls"] == 1
        assert len(captured["push_calls"]) == 1
        push_call = captured["push_calls"][0]
        assert push_call["owner"] == "octocat"
        assert push_call["repo_name"] == "my-chatbot"

        # The chatbot render.yaml startCommand contains `python -u "<slug>.py"`.
        render_yaml = captured["render_yaml_content"] or ""
        assert "python -u" in render_yaml, render_yaml
        # The README installs what the service does.
        assert captured["baf_package_in_readme"] == "besser-agentic-framework[llms]"
        assert f'{captured["baf_package_in_readme"]}==' in render_yaml
        assert ".py" in render_yaml
        # Sanity: it's a chatbot service, not a webapp blueprint.
        assert "chatbot" in render_yaml


# ---------------------------------------------------------------------------
# Feedback Endpoint -- POST /besser_api/feedback
# ---------------------------------------------------------------------------

class TestFeedbackEndpoint:
    """Tests for the feedback submission endpoint."""

    def test_submit_valid_feedback(self, client, monkeypatch, tmp_path):
        """With email disabled, feedback must be stored exactly once locally."""
        monkeypatch.setenv("FEEDBACK_EMAIL", "")
        monkeypatch.setenv("SMTP_PASSWORD", "")
        payload = {
            "satisfaction": "happy",
            "category": "usability",
            "feedback": "Great tool!",
            "email": "user@example.com",
            "timestamp": "2025-01-01T00:00:00Z",
            "user_agent": "pytest-test-client",
        }
        response = client.post("/besser_api/feedback", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "success"
        [backup] = (tmp_path / "feedback_data").glob("*.jsonl")
        [line] = backup.read_text(encoding="utf-8").splitlines()
        assert json.loads(line) == payload

    def test_feedback_is_sent_off_the_event_loop(self, monkeypatch):
        """Sending the mail on the event loop froze every other request of the server
        until the mail server answered."""
        import asyncio
        import threading

        from besser.utilities.web_modeling_editor.backend.models import FeedbackSubmission
        from besser.utilities.web_modeling_editor.backend.routers import deployment_router

        threads = []

        def record(feedback):
            threads.append(threading.get_ident())
            return {"status": "success", "message": "ok"}

        monkeypatch.setattr(deployment_router, "submit_feedback", record)
        asyncio.run(deployment_router.feedback_endpoint(FeedbackSubmission(
            satisfaction="happy", feedback="x", timestamp="2025-01-01T00:00:00Z", user_agent="pytest")))
        assert threads and threading.get_ident() not in threads

    def test_submit_feedback_invalid_satisfaction(self, client):
        """Invalid satisfaction value returns 422."""
        payload = {
            "satisfaction": "invalid_value",
            "feedback": "test",
            "timestamp": "2025-01-01T00:00:00Z",
            "user_agent": "pytest",
        }
        response = client.post("/besser_api/feedback", json=payload)
        assert response.status_code == 422

    def test_submit_feedback_missing_required(self, client):
        """Missing required fields returns 422."""
        response = client.post("/besser_api/feedback", json={})
        assert response.status_code == 422


def test_validation_does_not_return_internal_error_text(client, monkeypatch):
    """A bug in conversion must not describe our internals to the caller.

    The validation errors a diagram earns are meant to be read by the person who
    drew it. An unexpected exception is a different thing: its message carries a
    repr, a key, a path, and returning it verbatim hands that to anyone who can
    post a diagram.
    """
    from besser.utilities.web_modeling_editor.backend.routers import validation_router

    def explode(*args, **kwargs):
        raise RuntimeError("/srv/besser/internal.py line 42: secret_token='abc123'")

    monkeypatch.setattr(validation_router, "process_class_diagram", explode)

    response = client.post("/besser_api/validate-diagram", json={
        "title": "Diagram",
        "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [], "edges": []},
    })

    assert response.status_code == 200
    body = response.json()
    assert body["isValid"] is False
    assert body["errors"] == ["An unexpected error occurred during validation."]
    assert "secret_token" not in response.text
    assert "internal.py" not in response.text
