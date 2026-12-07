"""The editor's quality check and code generation ignore classes and enumeration literals named "...".

They mark elements hidden from the diagram: ``/validate-diagram`` reported them as invalid identifiers
(and a second one as a duplicate name), so no code was generated for such a diagram.
"""
import io
import zipfile

import pytest

from besser.BUML.metamodel.structural import PLACEHOLDER_NAME
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram
from tests.utilities.web_modeling_editor.backend.services.converters.placeholder_diagram import placeholder_diagram


def _visible_diagram() -> dict:
    """The diagram of ``placeholder_diagram`` without its "..." classes and literals."""
    diagram = placeholder_diagram()
    elements = diagram["model"]["elements"]
    hidden = {key for key, element in elements.items()
              if element.get("name") == PLACEHOLDER_NAME and element["type"] in ("Class", "EnumerationLiteral")}
    diagram["model"]["elements"] = {key: element for key, element in elements.items() if key not in hidden}
    diagram["model"]["elements"]["kind"]["attributes"].remove("hidden-lit")
    diagram["model"]["relationships"] = {
        key: rel for key, rel in diagram["model"]["relationships"].items()
        if not ({rel["source"]["element"], rel["target"]["element"]} & hidden)}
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
    diagram["model"]["elements"]["dog"]["name"] = "2nd"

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


def _class(name):
    return {"type": "Class", "name": name, "attributes": [], "methods": [],
            "bounds": {"x": 0, "y": 0, "width": 160, "height": 100}}


def _inheritance(specific, general):
    return {"type": "ClassInheritance", "source": {"element": specific}, "target": {"element": general}}


def _diagram(elements, relationships=None):
    return {"title": "Zoo", "model": {"type": "ClassDiagram", "elements": elements,
                                      "relationships": relationships or {}}}


_EXPORT_CASES = {
    "generalization": _diagram({"animal": _class("Animal"), "h1": _class(PLACEHOLDER_NAME)},
                               {"g1": _inheritance("h1", "animal")}),
    "two": _diagram({"animal": _class("Animal"), "dog": _class("Dog"),
                     "h1": _class(PLACEHOLDER_NAME), "h2": _class(PLACEHOLDER_NAME)},
                    {"g1": _inheritance("h1", "animal"), "g2": _inheritance("h2", "dog")}),
    "association": _diagram({"owner": _class("Owner"), "h1": _class(PLACEHOLDER_NAME)}, {"a1": {
        "type": "ClassBidirectional",
        "source": {"element": "owner", "multiplicity": "1", "role": "owner"},
        "target": {"element": "h1", "multiplicity": "0..*", "role": "hidden"}}}),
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
