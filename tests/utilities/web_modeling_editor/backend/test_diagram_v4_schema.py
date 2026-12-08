"""The v4 diagram models (``models/diagram_v4.py``) and their exported JSON Schema.

They must describe what really travels: every committed v4 fixture validates, and so does what
``buml_to_json`` writes for them after a JSON -> B-UML -> JSON round trip through the project export.
Each check runs twice, against the Pydantic models and against the committed schema file, so the
exported schema is shown to say the same as the models.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.models.diagram_v4 import (
    DIAGRAM_SCHEMA_VERSION,
    DiagramModelV4,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_FILE = REPO_ROOT / "schemas" / "diagram-v4.schema.json"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "v4"
UML_TYPES = {"ClassDiagram", "ObjectDiagram", "StateMachineDiagram", "AgentDiagram", "UserDiagram", "NNDiagram",
             "BPMNDiagram", "BPMN", "ComponentDiagram", "DeploymentDiagram"}
# Single-diagram fixtures with the project bucket each goes in (BPMN's bucket is not its model type).
DIAGRAM_FIXTURES = {
    "class_diagram_basic": "ClassDiagram",
    "object_diagram_basic": "ObjectDiagram",
    "state_machine_basic": "StateMachineDiagram",
    "agent_diagram_basic": "AgentDiagram",
    "nn_diagram_basic": "NNDiagram",
    "bpmn_diagram_basic": "BPMN",
    "component_diagram_basic": "ComponentDiagram",
    "deployment_diagram_basic": "DeploymentDiagram",
    "user_diagram_basic": "UserDiagram",
}


def _uml_models(document: dict) -> list[dict]:
    """Every v4 UML model in a fixture: a bare model, a ``{title, model}`` diagram or a project."""
    if isinstance(document.get("nodes"), list):
        return [document] if document.get("type") in UML_TYPES else []
    if isinstance(document.get("model"), dict):
        return _uml_models(document["model"])
    models = []
    for diagrams in (document.get("diagrams") or {}).values():
        for diagram in diagrams if isinstance(diagrams, list) else [diagrams]:
            models += _uml_models(diagram)
    if isinstance(document.get("project"), dict):
        models += _uml_models(document["project"])
    return models


def _fixture_models() -> list[tuple[str, dict]]:
    files = sorted(FIXTURES.glob("*.json")) + [
        REPO_ROOT / "tests/generators/fixtures/library_template_class_diagram.json",
        REPO_ROOT / "tests/generators/fixtures/library_template_agent_diagram.json",
        REPO_ROOT / "tests/generators/pydantic/fixtures/hotel_class_diagram.json",
        *sorted((REPO_ROOT / "tests/utilities/web_modeling_editor/converters/nn/fixtures").glob("*.json")),
    ]
    found = []
    for path in files:
        for index, model in enumerate(_uml_models(json.loads(path.read_text(encoding="utf-8")))):
            found.append((f"{path.relative_to(REPO_ROOT).as_posix()}#{index}", model))
    return found


FIXTURE_MODELS = _fixture_models()


@pytest.fixture(scope="module")
def schema_validator():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _assert_valid(model: dict, validator) -> None:
    DiagramModelV4.model_validate_json(json.dumps(model))
    errors = sorted(validator.iter_errors(model), key=lambda error: list(error.absolute_path))
    assert not errors, [f"{list(e.absolute_path)}: {e.message[:200]}" for e in errors]


def test_the_committed_schema_is_current():
    from scripts.export_diagram_schema import (
        render,  # noqa: PLC0415 - the script is not a package module
    )

    assert SCHEMA_FILE.read_text(encoding="utf-8") == render(), (
        "schemas/diagram-v4.schema.json is stale: run `python scripts/export_diagram_schema.py`")


def test_the_schema_names_its_version():
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    assert schema["diagramSchemaVersion"] == DIAGRAM_SCHEMA_VERSION
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_every_uml_diagram_type_has_a_fixture():
    assert {model["type"] for _, model in FIXTURE_MODELS} >= UML_TYPES - {"BPMN"}


@pytest.mark.parametrize("model", [m for _, m in FIXTURE_MODELS], ids=[name for name, _ in FIXTURE_MODELS])
def test_a_committed_fixture_is_valid(model, schema_validator):
    _assert_valid(model, schema_validator)


def _project() -> dict:
    diagrams: dict[str, list] = {}
    for name, bucket in DIAGRAM_FIXTURES.items():
        diagram = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
        diagrams.setdefault(bucket, []).append({"id": f"{name}-id", **diagram})
    return {"id": "p", "type": "Project", "name": "schema_round_trip", "createdAt": "2026-01-01T00:00:00Z",
            "currentDiagramType": "ClassDiagram", "currentDiagramIndices": {}, "diagrams": diagrams,
            "settings": {}}


def test_what_buml_to_json_writes_is_valid(client, schema_validator):
    response = client.post("/besser_api/export-project-as-buml", json=_project())
    assert response.status_code == 200, response.text
    written = _uml_models(project_to_json(response.text))
    assert {model["type"] for model in written} == UML_TYPES - {"BPMN"}
    for model in written:
        _assert_valid(model, schema_validator)


@pytest.mark.parametrize(("path", "value"), [
    (("version",), "3.0.0"),
    (("nodes", 0, "type"), "notANodeType"),
    (("nodes", 0, "id"), 7),
    (("nodes", 0, "data", "attributes"), "x"),
    (("edges", 0, "data", "sourceNavigable"), "false"),
    (("locked",), "yes"),
    (("nodes", 0, "locked"), 1),
    (("edges", 0, "locked"), "true"),
])
def test_a_malformed_model_is_refused_by_both(path, value, schema_validator):
    from pydantic import ValidationError

    model = copy.deepcopy(json.loads((FIXTURES / "class_diagram_basic.json").read_text(encoding="utf-8"))["model"])
    target = model
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        DiagramModelV4.model_validate_json(json.dumps(model))
    assert not schema_validator.is_valid(model)


def test_the_editor_s_locks_are_valid(schema_validator):
    """``locked: true`` on the model, a node and an edge (editor state; the backend ignores it)."""
    model = copy.deepcopy(json.loads((FIXTURES / "class_diagram_basic.json").read_text(encoding="utf-8"))["model"])
    model["locked"] = True
    model["nodes"][0]["locked"] = True
    model["edges"][0]["locked"] = True
    _assert_valid(model, schema_validator)
