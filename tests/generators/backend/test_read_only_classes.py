"""A class that is read-only in the model has no delete route, and its records can be deleted with others."""
import json

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator

from .generated_app import booted, route_failures


def _classes():
    return (Class("Invoice", attributes={Property("number", StringType)}),
            Class("Line", attributes={Property("title", StringType)}, is_read_only=True))


def _subclass() -> DomainModel:
    invoice, line = _classes()
    return DomainModel("Billing", types={invoice, line}, generalizations={Generalization(invoice, line)})


def _part(*, below: bool = False) -> DomainModel:
    """Lines are parts of an invoice; ``below``: and notes, read-only too, are parts of a line."""
    invoice, line = _classes()
    links = [("lines", line, "invoice", invoice)]
    if below:
        note = Class("Note", attributes={Property("text", StringType)}, is_read_only=True)
        links.append(("notes", note, "line", line))
    return DomainModel("Billing", types={cls for link in links for cls in (link[1], link[3])}, associations={
        BinaryAssociation(f"has_{parts}", {
            Property(parts, part, multiplicity=Multiplicity(0, "*")),
            Property(end, whole, multiplicity=Multiplicity(1, 1), is_composite=True)})
        for parts, part, end, whole in links})


def _generate(model, folder, **options):
    BackendGenerator(model, output_dir=str(folder), tests=True, **options).generate()
    return folder


@pytest.mark.parametrize("path, body", [("/invoice/1/", None), ("/invoice/bulk/", [1])])
@pytest.mark.parametrize("model", [_subclass(), _part(), _part(below=True)], ids=["subclass", "part", "part of a part"])
def test_its_records_are_deleted_with_others(tmp_path, model, path, body):
    names = {cls.name for cls in model.get_classes()}
    with booted(_generate(model, tmp_path)) as (client, _):
        if model.generalizations:
            assert client.post("/line/", json={"number": "1", "title": "a"}).status_code == 200
        else:
            assert client.post("/invoice/", json={"number": "1"}).status_code == 200
            assert client.post("/line/", json={"title": "a", "invoice": 1}).status_code == 200
        if "Note" in names:
            assert client.post("/note/", json={"text": "a", "line": 1}).status_code == 200
        assert client.request("DELETE", path, json=body).status_code == 200
        assert [client.get(f"/{name.lower()}/").json() for name in names] == [[]] * len(names)


@pytest.mark.parametrize("options", [{}, {"extra_routes": "none"}, {"extra_routes": ["bulk"]}])
def test_no_route_deletes_only_them(tmp_path, options):
    country = Class("Country", attributes={Property("name", StringType)}, is_read_only=True)
    _generate(DomainModel("World", types={country}), tmp_path, **options)

    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))["routes"]
    assert "DELETE" not in {route["method"] for route in contract}
    assert "DELETE" not in (tmp_path / "API.md").read_text(encoding="utf-8")
    assert "delete" not in (tmp_path / "routers" / "country.py").read_text(encoding="utf-8")
    with booted(tmp_path) as (client, _):
        assert client.post("/country/", json={"name": "Peru"}).status_code == 200
        assert client.request("DELETE", "/country/bulk/", json=[1]).status_code == 405
        assert len(client.get("/country/").json()) == 1
        assert not [path for path, methods in client.get("/openapi.json").json()["paths"].items() if "delete" in methods]
    assert route_failures(tmp_path) == []
