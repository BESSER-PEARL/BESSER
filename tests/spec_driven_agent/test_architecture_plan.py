"""Opt-in: a run plans its architecture before it writes code (``planning/architecture.py``)."""
import json

import pytest

from besser.BUML.metamodel.uml_component import (
    AgenticEdge, Component, Database, InterfaceProvided, InterfaceRequired, Subsystem,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.architecture import (
    changed_plan, component_model, plan_of, recorded_plan, scaffold_plan,
)
from besser.spec_driven_agent.state.checkpoint import load_checkpoint
from tests.spec_driven_agent.run_transport import CRASH, Step, claude_run_client, plain
from tests.spec_driven_agent.scripted_rig import MODEL_ID, REQUEST, ScriptedAgent
from tests.spec_driven_agent.shelf_app import shelf_model

REDIS = {
    "add_components": [{"name": "Redis cache", "kind": "other"}],
    "add_connections": [{"source": "FastAPI backend", "target": "Redis cache", "interface": ""}],
    "remove_components": [],
}
NO_CHANGE = {"add_components": [], "add_connections": [], "remove_components": []}


class PlanningAgent(ScriptedAgent):
    """``ScriptedAgent`` that also answers the architecture call."""

    def __init__(self, workspace, architecture, calls=()):
        super().__init__(str(workspace), list(calls), ["Add a stats endpoint in main_api.py"])
        self.architecture = architecture

    def classify(self, tool_names):
        return "architecture" if "submit_architecture" in tool_names else super().classify(tool_names)

    def reply(self, kind):
        if kind != "architecture":
            return super().reply(kind)
        if self.architecture == CRASH:
            return CRASH
        step = Step(calls=[("submit_architecture", self.architecture)]) if self.architecture else Step(text="Sure!")
        step.usage = self.usage(self.served)
        return step


def _run(tmp_path, answer=REDIS, *, method="run", request=REQUEST, **options):
    agent = PlanningAgent(tmp_path, answer)
    client, fake = claude_run_client(MODEL_ID, agent, with_thinking=False)
    agent.transport = fake
    orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), use_streaming=False,
        enable_requirements_ledger=False, **options)
    agent.orchestrator = orchestrator
    getattr(orchestrator, method)(request)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    return orchestrator, fake, recipe


def _prompt(fake, kind):
    return json.dumps(plain(fake.of(kind)[0]), ensure_ascii=False)


# -- the option off -------------------------------------------------------

def test_off_by_default_no_call_no_prompt_section_no_recipe_key(tmp_path):
    orchestrator, fake, recipe = _run(tmp_path)
    assert "architecture" not in [request.kind for request in fake.requests]
    assert not any("Planned architecture" in json.dumps(plain(request.kwargs)) for request in fake.requests)
    assert "architecture" not in recipe
    assert orchestrator.run_outcome().architecture is None


def test_on_adds_one_call_and_leaves_the_calls_before_it_alone(tmp_path):
    (tmp_path / "off").mkdir(), (tmp_path / "on").mkdir()
    _, off, _ = _run(tmp_path / "off")
    _, on, _ = _run(tmp_path / "on", plan_architecture=True)
    kinds = [r.kind for r in on.requests]
    assert kinds.count("architecture") == 1
    assert [k for k in kinds if k not in ("architecture", "phase2")] == [r.kind for r in off.requests if r.kind != "phase2"]
    assert kinds.index("architecture") < kinds.index("gap") < kinds.index("phase2")


# -- a create run ---------------------------------------------------------

def test_the_plan_starts_from_the_scaffold_and_reaches_the_agent(tmp_path):
    orchestrator, fake, recipe = _run(tmp_path, plan_architecture=True)

    asked = _prompt(fake, "architecture")
    assert "FastAPI backend (backend)" in asked and "Database (database)" in asked
    record = orchestrator.run_outcome().architecture
    assert record["status"] == "planned"
    assert [c["name"] for c in record["plan"]["components"]] == ["FastAPI backend", "Database", "Redis cache"]
    assert recorded_plan(recipe["architecture"]) == record["plan"]

    system = _prompt(fake, "phase2")
    assert "## Planned architecture" in system
    assert "FastAPI backend uses Redis cache" in system
    assert any("Redis cache" in task["text"] for task in recipe["tasks"]), "what the scaffold lacks is on the checklist"


def test_a_plan_for_an_app_written_from_scratch_does_not_read_as_a_scaffold(tmp_path):
    whole = {"add_components": [{"name": "Go API", "kind": "backend"}], "add_connections": [], "remove_components": []}
    orchestrator, fake, recipe = _run(tmp_path, whole, plan_architecture=True, target_generator_bound=True)
    assert "nothing recorded yet" in _prompt(fake, "architecture")
    system = _prompt(fake, "phase2")
    assert "## Planned architecture" in system and "Go API (backend)" in system
    assert "The scaffold already ships its project files" not in system
    assert "## What was already generated" not in system
    assert orchestrator.run_outcome().architecture["to_build"] == [], "the whole app is to build"


def test_a_scaffold_that_already_fits_adds_no_checklist_item(tmp_path):
    orchestrator, _, recipe = _run(tmp_path, NO_CHANGE, plan_architecture=True)
    assert orchestrator.run_outcome().architecture["plan"] == scaffold_plan("generate_fastapi_backend")
    assert not any("planned components" in task["text"] for task in recipe["tasks"])


@pytest.mark.parametrize("answer", [
    None,                                                    # prose, no tool call
    CRASH,                                                   # the provider fails
    {"add_components": "nonsense"},                          # nothing usable
    {**NO_CHANGE, "remove_components": ["FastAPI backend", "Database"]},  # an empty plan
])
def test_a_bad_plan_never_stops_the_run(tmp_path, answer):
    orchestrator, fake, recipe = _run(tmp_path, answer, plan_architecture=True)
    record = orchestrator.run_outcome().architecture
    assert (record["status"], record["plan"]) == ("failed", None)
    assert recipe["architecture"] == {"status": "failed"}
    assert orchestrator.run_outcome().phase3_seconds is not None, "the run went on to its last phase"
    assert "## Planned architecture" not in _prompt(fake, "phase2")


def test_a_resume_keeps_the_plan_without_asking_again(tmp_path):
    agent = PlanningAgent(tmp_path, REDIS, [("write_file", {"path": "NOTES.md", "content": "hi\n"})])

    def client_for(scripted):
        client, fake = claude_run_client(MODEL_ID, scripted, with_thinking=False)
        scripted.transport = fake
        return client, fake

    def orchestrator_for(client):
        return LLMOrchestrator(llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path),
                               use_streaming=False, enable_requirements_ledger=False, plan_architecture=True)

    client, _ = client_for(agent)
    first = agent.orchestrator = orchestrator_for(client)
    first._finish_checkpoint = lambda: None  # as if the worker died: the checkpoint stays
    first.run(REQUEST)
    assert load_checkpoint(str(tmp_path)).architecture == first.run_outcome().architecture

    again = PlanningAgent(tmp_path, REDIS)
    client, fake = client_for(again)
    second = again.orchestrator = orchestrator_for(client)
    handed = []
    second.on_architecture = handed.append
    second.resume(REQUEST)
    assert handed == [first.run_outcome().architecture], "the interrupted attempt's events are dropped"
    assert not fake.of("architecture")
    assert second.run_outcome().architecture == first.run_outcome().architecture


# -- handed over while the run goes on ------------------------------------

def test_the_plan_is_handed_over_before_the_agent_writes_code(tmp_path):
    handed, agents = [], []

    def on_architecture(record):
        handed.append((record["status"], [r.kind for r in agents[0].requests]))

    agent = PlanningAgent(tmp_path, REDIS)
    client, fake = claude_run_client(MODEL_ID, agent, with_thinking=False)
    agent.transport = fake
    agents.append(fake)
    agent.orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), use_streaming=False,
        enable_requirements_ledger=False, plan_architecture=True, on_architecture=on_architecture)
    agent.orchestrator.run(REQUEST)
    [(status, kinds)] = handed
    assert status == "planned"
    assert kinds[-1] == "architecture" and "phase2" not in kinds


def test_a_failed_plan_is_handed_over_too_and_a_raising_callback_changes_nothing(tmp_path):
    handed = []

    def on_architecture(record):
        handed.append(record["status"])
        raise RuntimeError("the editor is gone")

    orchestrator, _, _ = _run(tmp_path, None, plan_architecture=True, on_architecture=on_architecture)
    assert handed == ["failed"]
    assert orchestrator.run_outcome().phase3_seconds is not None


def test_without_the_option_nothing_is_handed_over(tmp_path):
    handed = []
    _run(tmp_path, on_architecture=handed.append)
    assert handed == []


# -- an edit run ----------------------------------------------------------

def test_an_edit_starts_from_the_plan_the_project_holds(tmp_path):
    first, _, _ = _run(tmp_path, plan_architecture=True)
    held = first.run_outcome().architecture["plan"]

    same, fake, _ = _run(tmp_path, NO_CHANGE, method="modify", request="Sort the books by title.",
                         plan_architecture=True, architecture=held)
    asked = _prompt(fake, "architecture")
    assert "Redis cache" in asked and "Sort the books by title." in asked
    assert same.run_outcome().architecture == {"status": "unchanged", "plan": held, "to_build": []}

    stripe = {"add_components": [{"name": "Stripe", "kind": "external_service"}], "remove_components": ["Redis cache"],
              "add_connections": [{"source": "FastAPI backend", "target": "Stripe", "interface": "Payments API"}]}
    changed, _, _ = _run(tmp_path, stripe, method="modify", request="Take payments with Stripe.",
                         plan_architecture=True, architecture=held)
    record = changed.run_outcome().architecture
    assert record["status"] == "planned" and record["to_build"] == ["Stripe"]
    assert [c["name"] for c in record["plan"]["components"]] == ["FastAPI backend", "Database", "Stripe"]


def test_a_component_the_user_added_to_the_planned_diagram_is_to_build(tmp_path):
    first, _, _ = _run(tmp_path, NO_CHANGE, plan_architecture=True)
    edited = changed_plan(first.run_outcome().architecture["plan"], REDIS)
    edit, _, recipe = _run(tmp_path, NO_CHANGE, method="modify", request="Follow my architecture.",
                           plan_architecture=True, architecture=edited)
    assert edit.run_outcome().architecture["status"] == "unchanged"
    assert any("Redis cache" in task["text"] for task in recipe["tasks"])


def test_an_edit_of_a_project_without_the_diagram_starts_from_the_last_run(tmp_path):
    _run(tmp_path, plan_architecture=True)
    edit, fake, _ = _run(tmp_path, NO_CHANGE, method="modify", request="Sort the books.", plan_architecture=True)
    assert "Redis cache" in _prompt(fake, "architecture")
    assert edit.run_outcome().architecture["status"] == "planned", "the project lacks the diagram: it is offered again"


# -- plan and diagram -----------------------------------------------------

def test_links_that_name_no_component_are_dropped_and_names_are_matched_loosely():
    plan = changed_plan(scaffold_plan("generate_web_app"), {
        "add_components": [{"name": " react  FRONTEND ", "kind": "frontend"}, {"name": "", "kind": "other"}, "x",
                           {"name": "Worker", "kind": "teapot"}],
        "add_connections": [{"source": "Worker", "target": "nowhere", "interface": ""},
                            {"source": "Worker", "target": "worker", "interface": ""},
                            {"source": "worker", "target": "database", "interface": None}],
        "remove_components": None,
    })
    assert plan["components"][-1] == {"name": "Worker", "kind": "other"}
    assert len(plan["components"]) == 4
    assert plan["connections"][-1] == {"source": "Worker", "target": "Database", "interface": ""}
    assert len(plan["connections"]) == 3


def _full_plan():
    return changed_plan(scaffold_plan("generate_web_app", "Librarian"), {
        "add_components": [{"name": "GPT", "kind": "llm"}, {"name": "Stripe", "kind": "external_service"}],
        "add_connections": [{"source": "Librarian", "target": "GPT", "interface": ""},
                            {"source": "FastAPI backend", "target": "Stripe", "interface": "Payments API"}],
        "remove_components": []})


def _unordered(plan):
    return {key: sorted(map(str, plan[key])) for key in plan}


def test_the_diagram_uses_interfaces_and_the_agentic_profile():
    plan = _full_plan()
    model = component_model(plan)
    assert _unordered(plan_of(model)) == _unordered(plan)
    assert {i.name for i in model.interfaces} == {"REST API", "Chat", "Payments API"}
    assert [type(c) for c in model.components if c.name == "Database"] == [Database]
    assert [(r.source.name, r.target.name) for r in model.relationships if isinstance(r, AgenticEdge)] == [("Librarian", "GPT")]


def test_updating_a_diagram_keeps_what_the_user_drew():
    model = component_model(_full_plan())
    backend = next(c for c in model.components if c.name == "FastAPI backend")
    backend.layout = {"bounds": {"x": 7, "y": 9, "width": 200, "height": 100}}
    group, note = Subsystem(name="Cloud"), Component(name="")
    model.add_component(group), model.add_component(note)
    group.add_child(backend)

    held = plan_of(model)
    plan = changed_plan(held, {"remove_components": ["Stripe"], "add_connections": [
        {"source": "FastAPI backend", "target": "Mailgun", "interface": "Mail API"}],
        "add_components": [{"name": "Mailgun", "kind": "external_service"}]})
    updated = component_model(plan, model)

    assert backend.parent is group and backend.layout["bounds"]["x"] == 7
    assert note in updated.components
    names = {c.name for c in updated.all_components()}
    assert "Stripe" not in names and "Mailgun" in names
    assert {i.name for i in updated.interfaces} == {"REST API", "Chat", "Mail API"}, "Stripe's interface went with it"
    mailgun = next(c for c in updated.components if c.name == "Mailgun")
    assert mailgun.layout["bounds"]["y"] > 100, "placed below what is there"
    assert all(r.target in updated.interfaces for r in updated.relationships
               if isinstance(r, (InterfaceProvided, InterfaceRequired)))


def test_a_recorded_plan_that_is_damaged_is_not_used():
    assert recorded_plan({"status": "failed"}) is None
    assert recorded_plan("x") is None
    assert recorded_plan({"components": [{"name": "A", "kind": "backend"}], "connections": "y"}) == {
        "components": [{"name": "A", "kind": "backend"}], "connections": []}
