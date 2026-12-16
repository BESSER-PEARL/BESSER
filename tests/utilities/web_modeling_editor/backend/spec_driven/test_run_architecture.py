"""Opt-in: a run hands the architecture it planned to the editor as a Component diagram.

A real orchestrator runs behind the runner with a scripted client: the ``done`` event says what was
planned, ``GET /spec-driven/download/{run_id}/architecture`` returns the diagram, and that diagram
reads back through the converters the editor's project goes through.
"""
import asyncio
import copy

import pytest

from besser.spec_driven_agent.planning.architecture import plan_of
from besser.utilities.web_modeling_editor.backend.models.diagram import DiagramInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    component_object_to_json,
    process_component_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import SmartGenerationRunner
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_done_verdict import _cleanup
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _build_request,
    _collect_frames,
    _parse,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_run_model_offer import _forget_in_memory, _get
from tests.utilities.web_modeling_editor.backend.spec_driven.test_run_trace import _Block, _ScriptedClient

STRIPE = {"add_components": [{"name": "Stripe", "kind": "external_service"}],
          "add_connections": [{"source": "FastAPI backend", "target": "Stripe", "interface": "Payments API"}],
          "remove_components": []}
NO_CHANGE = {"add_components": [], "add_connections": [], "remove_components": []}


@pytest.fixture(autouse=True)
def _clean():
    yield
    _cleanup()


class _PlanningClient(_ScriptedClient):
    def __init__(self, answer):
        super().__init__()
        self.answer, self.asked = answer, []

    def chat(self, system, messages, tools, force_tool=None, **kwargs):
        if force_tool == "submit_architecture":
            self.asked.append(messages[0]["content"])
            return {"stop_reason": "tool_use", "content": [_Block(
                "tool_use", id="a1", name=force_tool, input=self.answer)]}
        return super().chat(system, messages, tools, **kwargs)


def _run(monkeypatch, answer=STRIPE, component_diagrams=None, **request):
    client = _PlanningClient(answer)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: client)
    body = _build_request(target_generator_override="generate_fastapi_backend", **request)
    if component_diagrams:
        body.project.diagrams["ComponentDiagram"] = [DiagramInput(**copy.deepcopy(d)) for d in component_diagrams]
    runner = SmartGenerationRunner(body, runtime=current_runtime())
    frames = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    return runner, client, frames, next(f for f in frames if f["event"] == "done")


def _names(diagram):
    plan = plan_of(process_component_diagram({"title": diagram["title"], "model": diagram["model"]}))
    return {c["name"] for c in plan["components"]}


def test_off_by_default_nothing_is_planned(monkeypatch):
    runner, client, _, done = _run(monkeypatch)
    assert client.asked == []
    assert done["architecture"] is None
    assert "architecture" not in done["recipe"]
    assert _get(f"/besser_api/spec-driven/download/{runner.run_id}/architecture").status_code == 404


def test_done_announces_a_diagram_that_reads_back_as_a_component_model(monkeypatch):
    runner, _, frames, done = _run(monkeypatch, planArchitecture=True)
    planned = done["architecture"]
    assert planned["status"] == "planned"
    assert planned["components"] == ["FastAPI backend", "Database", "Stripe"]
    assert any(f["event"] == "step" and f["message"] == "Planning the architecture" for f in frames)

    response = _get(planned["url"])
    assert response.status_code == 200
    diagram = response.json()["diagram"]
    assert (diagram["id"], diagram["plannedBy"]) == (planned["diagramId"], planned["plannedBy"])
    assert diagram["plannedBy"] == runner.public_run_id != runner.run_id, "the run id opens its routes"

    model = process_component_diagram({"title": diagram["title"], "model": diagram["model"]})
    assert model.validate()["success"]
    again = component_object_to_json(model)
    assert {n["id"]: n["position"] for n in again["nodes"]} == {n["id"]: n["position"] for n in diagram["model"]["nodes"]}
    assert {e["id"]: e["type"] for e in again["edges"]} == {e["id"]: e["type"] for e in diagram["model"]["edges"]}
    assert done["updatedModel"] is None, "the class model did not change"

    _forget_in_memory(runner.run_id)
    assert _get(planned["url"]).json()["diagram"] == diagram, "another process serves the kept copy"


def _early(frames):
    return [f for f in frames if f["event"] == "architecture"]


def test_the_diagram_is_sent_as_soon_as_it_is_planned(monkeypatch):
    runner, _, frames, done = _run(monkeypatch, planArchitecture=True)
    [early] = _early(frames)
    names = [f["event"] for f in frames]
    assert names.index("architecture") < names.index("tool_call") < names.index("done")
    assert early["plan"] == {**done["architecture"], "url": None}, "nothing to fetch before the run is packaged"
    assert early["diagram"] == _get(done["architecture"]["url"]).json()["diagram"], "the run ends with the same diagram"
    assert _names(early["diagram"]) == {"FastAPI backend", "Database", "Stripe"}


def test_a_failed_plan_is_said_at_once_and_no_option_sends_nothing(monkeypatch):
    _, _, frames, _ = _run(monkeypatch, answer={"add_components": 3}, planArchitecture=True)
    [early] = _early(frames)
    assert (early["plan"]["status"], early["diagram"]) == ("failed", None)
    _, _, frames, _ = _run(monkeypatch)
    assert _early(frames) == []


def test_a_run_that_fails_after_planning_has_sent_its_diagram(monkeypatch):
    class _Dies(runner_module.LLMOrchestrator):
        def _run_phase2(self, *args, **kwargs):
            raise RuntimeError("the worker broke")

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Dies)
    client = _PlanningClient(STRIPE)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: client)
    body = _build_request(target_generator_override="generate_fastapi_backend", planArchitecture=True)
    frames = [_parse(f) for f in asyncio.run(_collect_frames(SmartGenerationRunner(body, runtime=current_runtime())))]
    [early] = _early(frames)
    assert _names(early["diagram"]) == {"FastAPI backend", "Database", "Stripe"}


def test_a_client_that_reconnects_gets_the_diagram_again(monkeypatch, tmp_path):
    """The real runner feeding the durable event log the worker keeps, read by a client from the start."""
    client = _PlanningClient(STRIPE)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: client)
    body = _build_request(target_generator_override="generate_fastapi_backend", planArchitecture=True)
    runner = SmartGenerationRunner(body, runtime=current_runtime())
    store = SqliteRunEventStore(tmp_path / "runs.sqlite3")

    async def go():
        manager = DurableRunManager(store)
        await manager.start(runner.run_id, runner.generate_and_stream())
        await manager.wait(runner.run_id)
        return [[_parse(frame) async for frame in manager.subscribe(runner.run_id, after_sequence=0) if b"data:" in frame]
                for _ in range(2)]

    try:
        first, again = asyncio.run(go())
    finally:
        store.close()
    assert _early(first) == _early(again)
    [early] = _early(again)
    assert _names(early["diagram"]) == {"FastAPI backend", "Database", "Stripe"}


def test_a_resume_that_holds_this_runs_own_diagram_does_not_offer_to_update_it():
    plan = {"components": [{"name": "API", "kind": "backend"}], "connections": []}
    record = {"status": "planned", "plan": plan, "to_build": []}
    runner = SmartGenerationRunner(_build_request(planArchitecture=True), runtime=current_runtime(), run_id="a" * 32)
    _, diagram = runner._planned_architecture(record)
    body = _build_request(planArchitecture=True)
    body.project.diagrams["ComponentDiagram"] = [DiagramInput(**diagram)]
    resumed = SmartGenerationRunner(body, runtime=current_runtime(), run_id="a" * 32)
    event, _ = resumed._planned_architecture(record)
    assert (event.status, event.diagramId, event.replaces) == ("planned", diagram["id"], None)


def test_a_resumed_run_names_the_same_diagram():
    """The editor added it during the interrupted attempt: a new id would add it again."""
    plan = {"components": [{"name": "API", "kind": "backend"}], "connections": []}
    record = {"status": "planned", "plan": plan, "to_build": []}
    ids = set()
    for _ in range(2):
        runner = SmartGenerationRunner(_build_request(planArchitecture=True), runtime=current_runtime(), run_id="a" * 32)
        event, diagram = runner._planned_architecture(record)
        ids |= {event.diagramId, diagram["id"]}
    assert len(ids) == 1
    other = SmartGenerationRunner(_build_request(planArchitecture=True), runtime=current_runtime(), run_id="b" * 32)
    assert other._planned_architecture(record)[0].diagramId not in ids


def test_a_bad_plan_is_said_and_the_run_still_delivers(monkeypatch):
    runner, _, frames, done = _run(monkeypatch, answer={"add_components": 3}, planArchitecture=True)
    assert done["architecture"] == {
        "status": "failed", "components": [], "url": None, "diagramId": None, "plannedBy": None, "replaces": None}
    assert done["fileCount"] > 0
    assert _get(f"/besser_api/spec-driven/download/{runner.run_id}/architecture").status_code == 404


def test_a_plan_that_gives_no_valid_diagram_reads_as_failed(monkeypatch):
    def refuse(*_):
        raise ValueError("not valid")

    monkeypatch.setattr(runner_module, "component_object_to_json", refuse)
    _, _, _, done = _run(monkeypatch, planArchitecture=True)
    assert done["architecture"]["status"] == "failed" and done["fileCount"] > 0


def test_the_users_own_diagram_is_left_alone_and_the_planned_one_is_updated(monkeypatch):
    _, _, _, first = _run(monkeypatch, planArchitecture=True)
    planned = _get(first["architecture"]["url"]).json()["diagram"]
    for node in planned["model"]["nodes"]:
        if node["data"]["name"] == "FastAPI backend":
            node["position"] = {"x": 777, "y": 55}
    own = {"id": "own", "title": "My architecture", "model": copy.deepcopy(planned["model"])}

    # Only a drawing of the user's own: a second diagram is planned beside it.
    _, client, _, done = _run(monkeypatch, planArchitecture=True, component_diagrams=[own])
    assert done["architecture"]["status"] == "planned"
    assert done["architecture"]["diagramId"] not in ("own", planned["id"])

    # The planned one is in the project: nothing changes, or that diagram changes.
    _, client, _, done = _run(monkeypatch, answer=NO_CHANGE, planArchitecture=True, component_diagrams=[own, planned])
    assert "Stripe" in client.asked[0]
    assert (done["architecture"]["status"], done["architecture"]["url"]) == ("unchanged", None)

    mail = {"add_components": [{"name": "Mailgun", "kind": "external_service"}], "add_connections": [],
            "remove_components": ["Stripe"]}
    _, _, _, done = _run(monkeypatch, answer=mail, planArchitecture=True, component_diagrams=[own, planned])
    assert (done["architecture"]["status"], done["architecture"]["diagramId"]) == ("updated", planned["id"])
    assert done["architecture"]["replaces"] == planned["plannedBy"]
    updated = _get(done["architecture"]["url"]).json()["diagram"]
    assert _names(updated) == {"FastAPI backend", "Database", "Mailgun"}
    backend = next(n for n in updated["model"]["nodes"] if n["data"]["name"] == "FastAPI backend")
    assert backend["position"] == {"x": 777, "y": 55}, "where the user put it"


def test_a_plan_that_does_not_fit_the_edited_diagram_becomes_a_new_one(monkeypatch):
    """The user gave two components one name: that diagram stays, and the plan is not reported as failed."""
    _, _, _, first = _run(monkeypatch, planArchitecture=True)
    planned = _get(first["architecture"]["url"]).json()["diagram"]
    twin = copy.deepcopy(next(n for n in planned["model"]["nodes"] if n["data"]["name"] == "Stripe"))
    twin["id"] = "twin"
    planned["model"]["nodes"].append(twin)
    mail = {"add_components": [{"name": "Mailgun", "kind": "external_service"}], "add_connections": [],
            "remove_components": []}
    _, _, _, done = _run(monkeypatch, answer=mail, planArchitecture=True, component_diagrams=[planned])
    assert done["architecture"]["status"] == "planned"
    assert done["architecture"]["diagramId"] != planned["id"] and done["architecture"]["replaces"] is None


@pytest.mark.parametrize("record", [{}, {"plan": 3, "status": "planned"}, {"plan": {"components": [1]}, "status": "planned"}])
def test_a_damaged_record_cannot_break_packaging(record):
    runner = SmartGenerationRunner(_build_request(planArchitecture=True), runtime=current_runtime())
    event, diagram = runner._planned_architecture(record)
    assert event.status == "failed" and diagram is None


def test_a_planned_diagram_that_does_not_convert_is_not_touched(monkeypatch):
    broken = {"id": "p1", "title": "Planned architecture", "plannedBy": "x", "model": {
        "nodes": [{"id": "a", "type": "component", "position": {"x": 0, "y": 0}, "data": {"name": 3}}], "edges": []}}
    _, _, _, done = _run(monkeypatch, planArchitecture=True, component_diagrams=[broken])
    assert done["architecture"]["status"] == "planned" and done["architecture"]["diagramId"] != "p1"
