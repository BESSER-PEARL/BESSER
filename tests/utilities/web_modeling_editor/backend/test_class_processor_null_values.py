"""Null / wrongly typed values in a class diagram are a 400 (or read as empty), never a 500."""

import asyncio

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.BUML.metamodel.structural import Generalization
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError


def _model(nodes, edges=()):
    return {"version": "4.0.0", "type": "ClassDiagram", "nodes": list(nodes), "edges": list(edges)}


def _cls(node_id, name="A", **data):
    return {"id": node_id, "type": "class", "data": {"name": name, **data}}


def _post(url, **kwargs):
    async def _go():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
            return await ac.post(url, **kwargs)
    return asyncio.run(_go())


def _convert(model):
    return process_class_diagram({"title": "T", "model": model})


def test_comment_linked_to_a_nameless_class_does_not_crash():
    model = _model(
        [_cls("a", name=None), {"id": "c", "type": "Comments", "data": {"name": "note"}}],
        [{"id": "l", "type": "Link", "source": "c", "target": "a", "data": {}}],
    )
    # A nameless class is dropped or rejected, but the comment link must not raise AttributeError.
    try:
        _convert(model)
    except (ConversionError, ValueError):
        pass


def test_comment_linked_to_a_nameless_interface_does_not_crash():
    nameless = {"id": "i", "type": "class", "data": {"name": None, "stereotype": "Interface"}}
    model = _model(
        [_cls("a"), nameless, {"id": "c", "type": "Comments", "data": {"name": None}}],
        [{"id": "l", "type": "Link", "source": "c", "target": "i", "data": {}}],
    )
    try:
        _convert(model)
    except (ConversionError, ValueError):
        pass


_BAD_ROWS = {
    "method_name_null": {"methods": [{"id": "m", "name": None}]},
    "method_name_number": {"methods": [{"id": "m", "name": 5}]},
    "attribute_name_number_untyped": {"attributes": [{"id": "x", "name": 5}]},
    "attribute_type_list": {"attributes": [{"id": "x", "name": "n", "attributeType": ["str"]}]},
    "attribute_type_dict": {"attributes": [{"id": "x", "name": "n", "attributeType": {"a": 1}}]},
    "parameter_type_list": {"methods": [{"id": "m", "name": "f", "parameters": [
        {"id": "p", "name": "x", "parameterType": ["int"]}]}]},
    "parameter_type_dict": {"methods": [{"id": "m", "name": "f", "parameters": [
        {"id": "p", "name": "x", "parameterType": {"a": 1}}]}]},
    "ocl_expression_number": {"oclConstraints": [{"id": "o", "expression": 5}]},
    "ocl_expression_list": {"oclConstraints": [{"id": "o", "expression": ["context A inv: true"]}]},
}


@pytest.mark.parametrize("case", sorted(_BAD_ROWS))
def test_bad_row_values_are_a_conversion_error_or_empty(case):
    model = _model([_cls("a", **_BAD_ROWS[case])])
    try:
        _convert(model)
    except (ConversionError, ValueError):
        pass  # reported as a 400 by the endpoints


@pytest.mark.parametrize("case", sorted(_BAD_ROWS))
def test_bad_row_values_never_500_on_export_buml(case):
    response = _post("/besser_api/export-buml", json={"title": "T", "model": _model([_cls("a", **_BAD_ROWS[case])])})
    assert response.status_code in (200, 400), (response.status_code, response.text[:300])


def test_null_method_name_is_treated_as_empty_not_a_crash():
    try:
        _convert(_model([_cls("a", methods=[{"id": "m", "name": None}])]))
    except (ConversionError, ValueError):
        pass


def test_unhashable_attribute_type_is_a_conversion_error():
    with pytest.raises(ConversionError):
        _convert(_model([_cls("a", attributes=[{"id": "x", "name": "n", "attributeType": ["str"]}])]))


def test_unhashable_parameter_type_is_a_conversion_error():
    with pytest.raises(ConversionError):
        _convert(_model([_cls("a", methods=[{"id": "m", "name": "f", "parameters": [
            {"id": "p", "name": "x", "parameterType": {"a": 1}}]}])]))


def test_non_string_ocl_expression_is_a_conversion_error():
    with pytest.raises(ConversionError):
        _convert(_model([_cls("a", oclConstraints=[{"id": "o", "expression": 5}])]))


def test_duplicate_inheritance_edges_make_one_generalization():
    model = _model(
        [_cls("a", name="Child"), _cls("b", name="Parent")],
        [
            {"id": "e1", "type": "ClassInheritance", "source": "a", "target": "b", "data": {}},
            {"id": "e2", "type": "ClassInheritance", "source": "a", "target": "b", "data": {}},
        ],
    )
    domain = _convert(model)
    assert len([g for g in domain.generalizations if isinstance(g, Generalization)]) == 1


def test_export_converts_in_a_worker(monkeypatch):
    import threading
    from besser.utilities.web_modeling_editor.backend.routers import conversion_router

    request_thread = threading.get_ident()
    convert = conversion_router.process_class_diagram
    workers = []

    def record_thread(*args, **kwargs):
        workers.append(threading.get_ident())
        return convert(*args, **kwargs)

    monkeypatch.setattr(conversion_router, "process_class_diagram", record_thread)
    response = _post("/besser_api/export-buml", json={"title": "T", "model": _model([_cls("a")])})
    assert response.status_code == 200
    assert workers and request_thread not in workers
