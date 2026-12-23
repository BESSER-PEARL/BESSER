"""A B-UML file the backend exports is read back by both import endpoints as what it was."""

import pytest

IMPORTS = ["get-json-model", "get-project-json-model"]


def _node(node_id, node_type, **data):
    return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
            "data": data}


def _class(node_id, name, attributes=(), methods=()):
    return _node(node_id, "class", name=name, attributes=list(attributes), methods=list(methods))


def _model(diagram_type, nodes, edges=()):
    return {"version": "4.0.0", "type": diagram_type, "nodes": list(nodes), "edges": list(edges)}


def _project(**diagrams):
    return {
        "id": "p", "type": "Project", "name": "Demo", "createdAt": "2026-01-01T00:00:00Z",
        "diagrams": {
            key: [{"id": f"{key}-{i}", "title": f"{key} {i}", "model": model} for i, model in enumerate(models)]
            for key, models in diagrams.items()
        },
    }


def _export(client, model, endpoint="export-buml", **fields):
    body = model if endpoint == "export-project-as-buml" else {"title": "Demo", "model": model, **fields}
    response = client.post(f"/besser_api/{endpoint}", json=body)
    assert response.status_code == 200, response.text
    return response.text


def _import(client, endpoint, source):
    """``({diagram type: [model with content, ...]}, warnings)`` of an import."""
    response = client.post(f"/besser_api/{endpoint}", files={"buml_file": ("demo.py", source.encode(), "text/plain")})
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "get-json-model":
        return {body["diagramType"]: [body["model"]]}, body["warnings"]
    found = {}
    for entries in body["project"]["diagrams"].values():
        for model in (entry["model"] for entry in entries):
            if model.get("nodes") or model.get("pages"):
                found.setdefault(model["type"], []).append(model)
    return found, body["warnings"]


def _size(model):
    return len(model["nodes"]), len(model.get("edges") or [])


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("as_project", [False, True], ids=["diagram file", "project file"])
def test_a_large_class_diagram_can_be_imported_again(client, endpoint, as_project):
    """200 classes with 8 attributes each were exported without a word and refused on import
    ("BUML AST too complex (27247 nodes > 20000)"), so the file was useless as a backup."""
    model = _model("ClassDiagram", [
        _class(f"c{i}", f"Class{i}", [
            {"id": f"c{i}a{k}", "name": f"attribute{k}", "attributeType": "str", "visibility": "public"}
            for k in range(8)
        ]) for i in range(220)
    ])
    source = (_export(client, _project(ClassDiagram=[model]), "export-project-as-buml") if as_project
              else _export(client, model))
    found, _ = _import(client, endpoint, source)
    [imported] = found["ClassDiagram"]
    assert len(imported["nodes"]) == 220
    assert all(len(node["data"]["attributes"]) == 8 for node in imported["nodes"])
