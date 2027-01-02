"""HTTP-level tests for POST /besser_api/spec-driven/preview.

The preview endpoint is pure computation — no LLM call, no API key, no
run slot — so these tests exercise the full route with a real
ASGITransport and assert on the response body shape rather than SSE
frames.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import (
    BPMN_DIAGRAM_MODEL,
    CLASS_DIAGRAM_MODEL,
)


BASE_URL = "http://testserver"


def _project(diagrams: dict) -> dict:
    return {
        "id": "test-project",
        "type": "BesserProject",
        "name": "TestProject",
        "createdAt": "2026-04-15T00:00:00Z",
        "diagrams": diagrams,
        "currentDiagramIndices": {k: 0 for k in diagrams},
    }


async def _preview_async(body: dict) -> httpx.Response:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
        return await ac.post("/besser_api/spec-driven/preview", json=body)


def _preview(body: dict) -> httpx.Response:
    """Sync wrapper — pytest-asyncio isn't configured here, so we drive
    the async ASGI transport via ``asyncio.run`` the same way the rest
    of the spec-driven generation HTTP tests do."""
    return asyncio.run(_preview_async(body))


def test_preview_of_a_class_diagram_only():
    body = {
        "project": _project({
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        }),
        "instructions": "Build a FastAPI backend with JWT auth",
    }
    resp = _preview(body)

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["primary_kind"] == "class"
    # Turn and cost estimates must be positive integers / floats
    assert payload["estimated_turns"] > 0
    assert payload["estimated_cost_usd"] > 0
    # Model summary reports the primary alongside what's present
    assert payload["model_summary"]["primary"] == "class"


def test_preview_empty_project_returns_400():
    body = {
        "project": _project({}),
        "instructions": "Do something",
    }
    resp = _preview(body)

    assert resp.status_code == 400
    # The error message should point the user at what's missing rather
    # than claim ClassDiagram specifically — agent / sm / gui-only
    # projects are valid now.
    assert "at least one modeling artifact" in resp.json()["detail"]


def test_preview_accepts_real_wme_bpmn_bucket():
    body = {
        "project": _project({
            "BPMN": [{
                "id": "bpmn-1",
                "title": "Approval",
                "model": BPMN_DIAGRAM_MODEL,
            }],
        }),
        "instructions": "Generate an executable BPMN workflow",
    }

    resp = _preview(body)

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["primary_kind"] == "bpmn"


def test_preview_respects_max_cost_cap():
    body = {
        "project": _project({
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        }),
        "instructions": "Build a huge thing with auth and docker and tests and stripe payments",
        "max_cost_usd": 0.05,          # artificially tight
        "max_runtime_seconds": 60,
    }
    resp = _preview(body)

    assert resp.status_code == 200
    payload = resp.json()
    # Cost is clamped to the request's max_cost_usd so the UI never
    # shows a number the user hasn't authorised.
    assert payload["estimated_cost_usd"] <= 0.05
    # Duration is clamped to the runtime cap for the same reason.
    assert payload["estimated_duration_seconds"] <= 60
    assert any("cost limit" in note for note in payload["notes"])
    assert any("runtime limit" in note for note in payload["notes"])


def test_preview_names_no_generator_for_a_request_the_run_has_not_planned():
    """English keywords guessed one, a web application for a command line tool too."""
    body = {
        "project": _project({"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}]}),
        "instructions": "Build a Go command line tool that lists the books",
    }
    payload = _preview(body).json()

    assert payload["summary"] == "Generate code from Class Diagram"
    assert not [key for key in payload if "generator" in key]


def test_preview_modify_mode_matches_incremental_execution():
    body = {
        "project": _project({
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        }),
        "instructions": "Add filtering to the existing book list",
        "mode": "modify",
        "base_run_id": "a" * 32,
    }
    resp = _preview(body)

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["execution_mode"] == "modify"
    assert "Modify the previous generated app" in payload["summary"]
    assert any("Incremental mode" in note for note in payload["notes"])


def test_preview_modify_mode_requires_base_run_id():
    body = {
        "project": _project({
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        }),
        "instructions": "Add filtering",
        "mode": "modify",
    }
    resp = _preview(body)

    assert resp.status_code == 422


def test_preview_whitespace_instructions_rejected():
    body = {
        "project": _project({
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        }),
        "instructions": "   ",
    }
    resp = _preview(body)

    # Pydantic validator rejects whitespace-only instructions with 422
    assert resp.status_code == 422


@pytest.mark.parametrize("value", ["deployment", 7])
def test_preview_ignores_an_unknown_primary_kind_with_a_note(value):
    """S33 review: generate and resume ignore an unknown ``primary_kind_override`` with a
    warning (narrow-only); preview answered 422 to the same body."""
    body = {
        "project": _project({"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}]}),
        "instructions": "Build a FastAPI backend",
        "primary_kind_override": value,
    }
    resp = _preview(body)

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["primary_kind"] == "class"
    assert any("primary_kind_override" in note and "ignored" in note for note in payload["notes"])


def test_preview_keeps_a_known_primary_kind_and_notes_nothing_about_it():
    body = {
        "project": _project({"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}]}),
        "instructions": "Build a FastAPI backend",
        "primary_kind_override": " class ",
    }
    resp = _preview(body)

    assert resp.status_code == 200, resp.text
    assert resp.json()["primary_kind"] == "class"
    assert not any("primary_kind_override" in note for note in resp.json()["notes"])


def test_preview_names_the_diagram_types_a_run_does_not_read():
    """A Component diagram next to the class diagram was ignored, and the plan did not say it."""
    component = {"nodes": [{"id": "c1", "type": "component", "data": {"name": "Payments"}}], "edges": []}
    resp = _preview({
        "project": _project({
            "ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
            "ComponentDiagram": [{"id": "co1", "title": "Architecture", "model": component}],
        }),
        "instructions": "Build a FastAPI backend",
    })

    assert resp.status_code == 200, resp.text
    assert any(note.startswith("Diagrams this run does not read: Component.") for note in resp.json()["notes"])
