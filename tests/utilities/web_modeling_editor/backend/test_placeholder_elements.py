"""The editor's quality check and code generation ignore classes and enumeration literals named "...".

They mark elements hidden from the diagram: ``/validate-diagram`` reported them as invalid identifiers
(and a second one as a duplicate name), so no code was generated for such a diagram.
"""
import io
import zipfile

import pytest

from besser.BUML.metamodel.structural import PLACEHOLDER_NAME
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram
from tests.utilities.web_modeling_editor.backend.services.converters.placeholder_diagram import (
    association, class_diagram, class_node, edge, placeholder_diagram,
)


def _visible_diagram() -> dict:
    """The diagram of ``placeholder_diagram`` without its "..." classes and literals."""
    diagram = placeholder_diagram()
    model = diagram["model"]
    hidden = {node["id"] for node in model["nodes"] if node["data"]["name"] == PLACEHOLDER_NAME}
    model["nodes"] = [node for node in model["nodes"] if node["id"] not in hidden]
    for node in model["nodes"]:
        node["data"]["attributes"] = [row for row in node["data"]["attributes"] if row["name"] != PLACEHOLDER_NAME]
    model["edges"] = [e for e in model["edges"] if not ({e["source"], e["target"]} & hidden)]
    return diagram


def _text(response) -> str:
    if "zip" in response.headers.get("content-type", ""):
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            return "\n".join(f"# {name}\n{archive.read(name).decode(errors='replace')}"
                             for name in sorted(archive.namelist()) if not name.endswith((".png", ".ico")))
    return response.text


@pytest.fixture
def post(client):
    def send(url, diagram, **extra):
        return client.post(f"/besser_api/{url}", json={**diagram, **extra})
    return send


def test_the_quality_check_accepts_placeholders(post):
    response = post("validate-diagram", placeholder_diagram())

    assert response.status_code == 200
    data = response.json()
    assert data["errors"] == []
    assert data["isValid"] is True
    assert not [warning for warning in data["warnings"] if PLACEHOLDER_NAME in warning]


def test_the_quality_check_still_reports_a_real_invalid_name(post):
    diagram = placeholder_diagram()
    next(node for node in diagram["model"]["nodes"] if node["id"] == "dog")["data"]["name"] = "2nd"

    data = post("validate-diagram", diagram).json()

    assert data["isValid"] is False
    assert len(data["errors"]) == 1
    assert "'2nd'" in data["errors"][0]


@pytest.mark.parametrize("generator", ["python", "pydantic", "sqlalchemy", "jsonschema", "rdf", "backend", "java"])
def test_generation_ignores_placeholders(post, generator):
    generated = post("generate-output", placeholder_diagram(), generator=generator)
    reference = post("generate-output", _visible_diagram(), generator=generator)

    assert generated.status_code == 200, generated.text
    assert reference.status_code == 200, reference.text
    text = _text(generated)
    assert "RED" in text and "GREEN" in text
    # The literal and the classes are not generated: the output is that of the visible diagram.
    assert text == _text(reference)


def test_generation_keeps_the_real_literals_of_an_enumeration_with_a_placeholder(post):
    response = post("generate-output", placeholder_diagram(), generator="python")

    assert response.status_code == 200
    assert "class Kind(Enum)" in response.text
    assert "RED" in response.text and "GREEN" in response.text
    assert "class ..." not in response.text


_EXPORT_CASES = {
    "generalization": class_diagram([class_node("animal", "Animal"), class_node("h1", PLACEHOLDER_NAME)],
                                    [edge("g1", "ClassInheritance", "h1", "animal")]),
    "two": class_diagram([class_node("animal", "Animal"), class_node("dog", "Dog"),
                          class_node("h1", PLACEHOLDER_NAME), class_node("h2", PLACEHOLDER_NAME)],
                         [edge("g1", "ClassInheritance", "h1", "animal"), edge("g2", "ClassInheritance", "h2", "dog")]),
    "association": class_diagram([class_node("owner", "Owner"), class_node("h1", PLACEHOLDER_NAME)],
                                 [association("a1", "owner", "h1", "owner", "hidden")]),
    "all": placeholder_diagram(),
}


def _shape(model):
    return (
        sorted((cls.name, sorted(attr.name for attr in cls.attributes)) for cls in model.get_classes()),
        sorted((enum.name, sorted(literal.name for literal in enum.literals)) for enum in model.get_enumerations()),
        sorted((g.specific.name, g.general.name) for g in model.generalizations),
        sorted(sorted((end.name, end.type.name, end.multiplicity.max) for end in a.ends) for a in model.associations),
    )


@pytest.mark.parametrize("case", sorted(_EXPORT_CASES))
def test_an_exported_diagram_with_placeholders_imports_back(client, case):
    # The import refused the exported file: a "..." class had the variable "____6eae3a".
    diagram = _EXPORT_CASES[case]
    exported = client.post("/besser_api/export-buml", json=diagram)
    assert exported.status_code == 200, exported.text

    imported = client.post("/besser_api/get-json-model",
                           files={"buml_file": ("domain_model.py", exported.content, "text/plain")})

    assert imported.status_code == 200, imported.text
    again = process_class_diagram({"title": "Zoo", "model": imported.json()["model"]})
    assert _shape(again) == _shape(process_class_diagram(diagram))
