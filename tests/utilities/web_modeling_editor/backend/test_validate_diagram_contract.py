"""``/validate-diagram`` reports the warnings the Spec-Driven Agent turns into blockers, and says when it could not check.

Two gaps between the editor's modeling turn and code generation (STEP-UP-PLAN S32):

* A mandatory creation cycle and names that differ only in case are legal UML, so
  ``DomainModel.validate`` only warns about them, and the editor's auto-fix sends the
  modeling agent errors only. The Spec-Driven Agent then promotes the same warnings to
  blockers no code edit can repair (``LLMOrchestrator._MODEL_CONTRACT_WARNING_PREFIXES``).
  ``contract_warnings`` carries them again, each with a stable ``code``.
* A check that could not run to the end (out of time, busy, an internal error) was
  reported in ``errors``, ``warnings`` or ``ocl_message`` as if it were about the diagram. ``failure``
  names why, so a client never repairs a defect that does not exist.
"""

from __future__ import annotations

import typing

import pytest

from besser.BUML.notations.kg_to_buml.consistency import ConsistencyCheckTimeout
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.models.responses import ContractWarningCode
from besser.utilities.web_modeling_editor.backend.routers import validation_router
from besser.utilities.web_modeling_editor.backend.services.kg import validation as kg_validation
from besser.utilities.web_modeling_editor.backend.services.validators import ocl_checker
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (
    MODEL_CONTRACT_WARNING_CODES,
    OCL_CHECK_FAILED_MESSAGE,
)

_URL = "/besser_api/validate-diagram"


def _cls(name, attributes=()):
    return {"name": name, "attributes": list(attributes)}


def _attr(name):
    return name


def _diagram(elements, relationships=None):
    """A class diagram in the editor's v4 format: ``elements`` maps a node id to a class (``_cls``)
    whose attributes name entries of ``elements`` made by ``_attr``."""
    nodes = [
        {"id": node_id, "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
         "data": {"name": element["name"], "methods": [],
                  "attributes": [{"id": attr_id, "name": elements[attr_id], "attributeType": "str",
                                  "visibility": "public"} for attr_id in element["attributes"]]}}
        for node_id, element in elements.items() if isinstance(element, dict)
    ]
    edges = [{"id": edge_id, "type": "ClassBidirectional", "sourceHandle": "Right", "targetHandle": "Left",
              **edge} for edge_id, edge in (relationships or {}).items()]
    return {"title": "Shop", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes,
                                       "edges": edges}}


def _many_to_many(source, target):
    return {"source": source, "target": target,
            "data": {"sourceMultiplicity": "1..*", "sourceRole": "booking",
                     "targetMultiplicity": "1..*", "targetRole": "room", "points": []}}


def _validate(client, payload) -> dict:
    response = client.post(_URL, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


CYCLE = _diagram(
    {"c1": _cls("Booking"), "c2": _cls("Room")},
    {"r1": _many_to_many("c1", "c2")},
)
CASE_CLASSES = _diagram({"c1": _cls("Order"), "c2": _cls("order")})
CASE_ATTRIBUTES = _diagram({"c1": _cls("Person", ["a1", "a2"]), "a1": _attr("Name"), "a2": _attr("name")})
CLEAN = _diagram({"c1": _cls("Book", ["a1"]), "a1": _attr("title")})


@pytest.mark.parametrize("payload, code, starts", [
    (CYCLE, "mandatory_creation_cycle", "Mandatory creation cycle: "),
    (CASE_CLASSES, "class_names_differ_in_case", "Class names differ only in case: "),
    (CASE_ATTRIBUTES, "attribute_names_differ_in_case", "Attribute names differ only in case: "),
])
def test_a_warning_core_promotes_is_returned_with_its_code(client, payload, code, starts):
    result = _validate(client, payload)

    assert result["isValid"] is True
    [warning] = [w for w in result["contract_warnings"] if w["code"] == code]
    assert warning["message"].startswith(starts)
    # The same text as in ``warnings``, so a client can tell which of those are these.
    assert warning["message"] in result["warnings"]
    assert result["failure"] is None


def test_a_clean_class_diagram_has_no_contract_warning_and_no_failure(client):
    result = _validate(client, CLEAN)

    assert result["isValid"] is True
    assert result["contract_warnings"] == []
    assert result["failure"] is None


def test_the_codes_cover_exactly_the_warnings_core_promotes():
    """A prefix added to the orchestrator without a code here would never reach the modeling turn."""
    assert set(MODEL_CONTRACT_WARNING_CODES) == set(LLMOrchestrator._MODEL_CONTRACT_WARNING_PREFIXES)
    assert sorted(MODEL_CONTRACT_WARNING_CODES.values()) == sorted(typing.get_args(ContractWarningCode))


_KG = {"title": "G", "model": {
    "type": "KnowledgeGraphDiagram",
    "nodes": [{"id": "Person", "nodeType": "class", "label": "Person"}],
    "edges": [],
}}


def test_a_forced_timeout_returns_failure_and_leaves_the_diagram_valid(client, app_state, monkeypatch):
    def _time_out(kg, timeout_seconds):
        raise ConsistencyCheckTimeout(f"The consistency check did not finish within {timeout_seconds} seconds.")

    monkeypatch.setattr(kg_validation, "check_kg_consistency", _time_out)

    result = _validate(client, _KG)

    assert result["failure"] == "timeout"
    assert result["isValid"] is True
    assert result["errors"] == []
    assert any("did not finish within" in w for w in result["warnings"])


def test_a_busy_checker_returns_failure(client, app_state, monkeypatch):
    monkeypatch.setattr(kg_validation, "KG_CONSISTENCY_MAX_CONCURRENT", 1)
    app_state.kg_consistency_slots = kg_validation.consistency_check_slots()
    slots = app_state.kg_consistency_slots
    assert slots.acquire(blocking=False)
    try:
        result = _validate(client, _KG)
    finally:
        slots.release()

    assert result["failure"] == "busy"


def test_a_server_without_the_checker_returns_failure_unavailable(client, app_state, monkeypatch):
    def _no_pyshacl(kg, timeout_seconds):
        raise ImportError("No module named 'pyshacl'")

    monkeypatch.setattr(kg_validation, "check_kg_consistency", _no_pyshacl)

    result = _validate(client, _KG)

    assert result["failure"] == "unavailable"
    assert result["isValid"] is True


def test_an_internal_error_returns_failure_not_a_model_defect(client, monkeypatch):
    def _crash(json_data):
        raise RuntimeError("converter bug")

    monkeypatch.setattr(validation_router, "process_class_diagram", _crash)

    result = _validate(client, CLEAN)

    assert result["failure"] == "internal_error"
    # The one sentence the editor shows; the message is not the diagram's fault.
    assert result["errors"] == ["An unexpected error occurred during validation."]
    assert result["contract_warnings"] == []


def test_an_ocl_check_that_fails_internally_returns_failure(client, monkeypatch):
    def _crash(_model):
        raise RuntimeError("checker bug")

    monkeypatch.setattr(ocl_checker, "_collect_all_constraints", _crash)

    result = _validate(client, CLEAN)

    assert result["failure"] == "internal_error"
    assert result["ocl_message"] == OCL_CHECK_FAILED_MESSAGE
