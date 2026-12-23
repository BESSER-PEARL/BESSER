"""The editor says that the BAL code of a method has an error, instead of generating another method.

``/validate-diagram`` did not read BAL at all and ``/generate-output`` repaired what it could, so a method that
started with the comment the editor seeds validated, generated with 200, and did nothing.
"""
import io
import zipfile

import pytest


def _diagram(code, generator):
    method = {"id": "m1", "name": "add", "visibility": "public", "implementationType": "bal", "code": code}
    attribute = {"id": "a1", "name": "n", "attributeType": "int", "visibility": "public"}
    return {"title": "Bank", "generator": generator, "model": {
        "version": "4.0.0", "type": "ClassDiagram", "edges": [],
        "nodes": [{"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                   "data": {"name": "Account", "methods": [method], "attributes": [attribute]}}]}}


def _post(client, endpoint, code, generator="backend"):
    return client.post(f"/besser_api/{endpoint}", json=_diagram(code, generator))


def test_code_under_the_seeded_comment_is_generated(client):
    code = "def add() -> nothing {\n    // Add your implementation here\n    this.n = this.n + 10;\n}\n"
    validation = _post(client, "validate-diagram", code).json()
    assert (validation["isValid"], validation["warnings"]) == (True, [])

    generated = _post(client, "generate-output", code)
    assert generated.status_code == 200, generated.text
    archive = zipfile.ZipFile(io.BytesIO(generated.content))
    [methods] = [name for name in archive.namelist() if name.endswith("account_methods.py")]
    assert "n = (_account_object.n + 10)" in archive.read(methods).decode()


@pytest.mark.parametrize("code, reason", [
    ("def add() -> nothing {\n    this.n = = 3;\n}", "line 2, column 14: unexpected '='"),
    ("def add() -> nothing { this.n = 'three'; }", "A value of type str cannot be assigned"),
    ("def add() -> nothing { x = missing(1) + 1; }", '"missing" is not a function'),
    ("def add() { return 1; }", "returning an invalid type"),
], ids=["syntax", "type", "unknown function", "no return type"])
def test_an_error_in_the_code_is_a_warning_and_refuses_generation(client, code, reason):
    validation = _post(client, "validate-diagram", code).json()
    # Generators that do not run BAL still work, so the diagram is valid.
    assert (validation["isValid"], validation["failure"]) == (True, None)
    [warning] = [finding for finding in validation["findings"] if finding["severity"] == "warning"]
    assert "Method Account.add" in warning["message"] and reason in warning["message"]
    assert warning["elementIds"] == ["m1", "c1"]

    generated = _post(client, "generate-output", code)
    assert generated.status_code == 400, generated.text
    assert "Method Account.add" in generated.text and reason in generated.json()["detail"]


def test_the_warning_names_only_generators_that_refuse(client):
    """It named the REST API generator, which does not read BAL and generates the diagram."""
    code = "def add() -> nothing { this.n = = 3; }"
    [warning] = _post(client, "validate-diagram", code).json()["warnings"]
    assert warning.startswith("The Backend and Web Application generators refuse this diagram.")
    assert _post(client, "generate-output", code).status_code == 400
    assert _post(client, "generate-output", code, "rest_api").status_code == 200
