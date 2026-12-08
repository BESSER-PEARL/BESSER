"""A screen added to the GUI model gets its generated page in a modify run.

library_loans, 2026-12-08, run C2: the user added a class Reservation and a "Reservations" screen.
The update run regenerated only the domain-model part of the web app (the backend and the typed
client), so the agent hand-wrote ``pages/Reservations.tsx`` (247 lines), its route in App.tsx and
its navigation link. App.tsx there was already edited by the agent (a hand-written ``NAV_ITEMS``
navigation and a librarian session wrapper), next to generated route lines.
"""
import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.regeneration import generate_new_screens
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.agent_trace import AttributionState
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json
from tests.spec_driven_agent.test_regenerate_web_app import BASE, CHANGED, GENERATOR, STAYS, _build

pytest.importorskip("pygit2")

APP = "web_app/frontend/src/App.tsx"
ROOM = "web_app/frontend/src/pages/Room.tsx"
# The recorded shape: a hand-written navigation above the generated routes.
NAV = ('import { NavLink } from "react-router-dom";\n\n'
       "/** The screens of the app, in the order the navigation shows them. */\n"
       'const NAV_ITEMS = [{ to: "/guest", label: "Guests" }];\n')
TOP_NAV = '        <nav>{NAV_ITEMS.map((i) => <NavLink key={i.to} to={i.to}>{i.label}</NavLink>)}</nav>\n'


def _models(classes=CHANGED, associations=STAYS):
    class_json = class_diagram(classes, associations)
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    pages = {name: [{"type": "table", "attributes": {"id": f"{name.lower()}-table", "chart-title": name,
                                                     "data-source": f"cls-{name}"}}] for name in classes}
    return domain, process_gui_diagram(gui_json(pages), class_json, domain)


def _delivered(workspace) -> set[str]:
    return {p.relative_to(workspace).as_posix() for p in workspace.rglob("*") if p.is_file()}


@pytest.fixture
def app(tmp_path):
    """A web app of one screen (Guest), whose App.tsx the agent edited, as the previous run delivered it."""
    workspace = tmp_path / "app"
    workspace.mkdir()
    _build(workspace, BASE)
    app_tsx = workspace / APP
    text = app_tsx.read_text(encoding="utf-8")
    text = text.replace('import Guest from "./pages/Guest";\n', NAV + 'import Guest from "./pages/Guest";\n')
    text = text.replace('        <main className="app-main">\n', TOP_NAV + '        <main className="app-main">\n')
    app_tsx.write_text(text, encoding="utf-8")
    return workspace


def test_the_page_of_a_new_screen_is_generated_and_routed(app, tmp_path):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _build(fresh, CHANGED, STAYS)
    domain, gui = _models()

    screens, reason = generate_new_screens(str(app), domain, gui, _delivered(app), "Front Desk")

    assert screens is not None, reason
    assert screens.pages == [ROOM]
    assert (app / ROOM).read_bytes() == (fresh / ROOM).read_bytes()
    text = (app / APP).read_text(encoding="utf-8")
    assert 'import Room from "./pages/Room";' in text
    assert '<Route path="/room" element={<Room />} />' in text
    assert NAV in text and TOP_NAV in text  # the agent's edits are kept
    assert screens.routed and not screens.left_to_agent()
    state = AttributionState.load(str(app))
    lines = (app / ROOM).read_text(encoding="utf-8").splitlines()
    assert all(state.contributors[o]["kind"] == "generator" for o in state.owners_of(ROOM, lines) if o >= 0)
    assert "web_app/frontend/src/pages/Room.tsx" in screens.note()


def test_a_page_deleted_on_purpose_is_not_brought_back(app):
    domain, gui = _models()
    delivered = _delivered(app) | {ROOM}  # the previous run delivered Room.tsx; it was deleted since

    screens, reason = generate_new_screens(str(app), domain, gui, delivered, "Front Desk")

    assert screens is None and "no new screen" in reason
    assert not (app / ROOM).exists()


def test_an_existing_page_is_left_as_it_is(app):
    domain, gui = _models()
    page = app / "web_app/frontend/src/pages/Guest.tsx"
    page.write_text("// rewritten by hand\n", encoding="utf-8")

    generate_new_screens(str(app), domain, gui, _delivered(app), "Front Desk")

    assert page.read_text(encoding="utf-8") == "// rewritten by hand\n"


def test_without_a_generated_route_line_the_routes_are_left_to_the_agent(app):
    app_tsx = app / APP
    text = app_tsx.read_text(encoding="utf-8")
    text = text.replace('            <Route path="/guest" element={<Guest />} />\n',
                        '            <Route path="/guest" element={<Guest />} />  {/* the main screen */}\n')
    app_tsx.write_text(text, encoding="utf-8")
    domain, gui = _models()

    screens, reason = generate_new_screens(str(app), domain, gui, _delivered(app), "Front Desk")

    assert screens is not None, reason
    assert (app / ROOM).is_file()
    assert app_tsx.read_text(encoding="utf-8") == text
    assert screens.left_to_agent() == [{"path": APP, "reason": "edits_conflict"}]
    assert '<Route path="/room" element={<Room />} />' in screens.note()


class _Client:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, **kwargs):
        raise AssertionError("no LLM call expected")


def test_a_modify_run_generates_the_new_screens_without_a_class_change(app):
    """A screen-only change: the class model is the same, the GUI model gained a screen."""
    domain, gui = _models(CHANGED, STAYS)
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, gui_model=gui,
                                   output_dir=str(app), enable_checkpointing=False)
    orchestrator._seed_generator_used = GENERATOR
    orchestrator._seed_output_files = _delivered(app)
    orchestrator._modify_mode = True

    orchestrator._generate_new_screens()

    assert ROOM in orchestrator._regenerated_files and APP in orchestrator._regenerated_files
    assert ROOM in orchestrator.executor._generator_files
    assert "new screens" in orchestrator._regeneration_note()
    events = [json.loads(line) for line in (app / ".besser_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e.get("event") == "regeneration" and ROOM in (e.get("payload", e).get("screens") or [])
               for e in events)


# event_registration, 2026-12-08: in run C2 (79403b66, "rename Attendee to Participant everywhere,
# including the API and the screen") the agent deleted pages/Attendees.tsx with delete_file and wrote
# pages/Participants.tsx; the GUI model kept its "Attendees" screen. Run C3 (0ccc48cb) changed only
# behaviour, yet regenerated pages/Attendees.tsx and its App.tsx route as a "new screen": C2's
# output_files no longer listed the page it had deleted.
LODGING = "web_app/frontend/src/pages/Lodging.tsx"


def _renamed_by_an_earlier_run(workspace):
    """The Room screen's page, renamed by hand to Lodging.tsx by the previous run (``delete_file`` +
    ``write_file``), with the recipe that run left: output_files without Room.tsx."""
    _build(workspace, CHANGED, STAYS)
    (workspace / ROOM).rename(workspace / LODGING)
    app_tsx = workspace / APP
    app_tsx.write_text(app_tsx.read_text(encoding="utf-8").replace("Room", "Lodging").replace("/room", "/lodging"),
                       encoding="utf-8")
    recipe = {"generator_used": GENERATOR,
              "output_files": [{"path": rel, "size": 1, "source": "llm" if rel == LODGING else "generator"}
                               for rel in sorted(_delivered(workspace))],
              "tool_calls": [{"turn": 33, "tool": "delete_file", "input": {"path": ROOM}, "success": True},
                             {"turn": 34, "tool": "write_file", "input": {"path": LODGING}, "success": True}]}
    (workspace / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")


def _edit_run(workspace, classes=CHANGED):
    domain, gui = _models(classes, STAYS)
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, gui_model=gui,
                                   output_dir=str(workspace), enable_checkpointing=False, enable_tracing=False)
    orchestrator._modify_mode = True
    orchestrator._seed_generator_files_from_recipe()
    return orchestrator


def test_a_page_the_previous_run_deleted_is_not_generated_again(tmp_path):
    _renamed_by_an_earlier_run(tmp_path)
    app_tsx = (tmp_path / APP).read_bytes()

    orchestrator = _edit_run(tmp_path)
    orchestrator._generate_new_screens()

    assert not (tmp_path / ROOM).exists()
    assert (tmp_path / APP).read_bytes() == app_tsx
    assert orchestrator._regenerated_files == []


def test_the_deleted_page_stays_deleted_in_the_run_after(tmp_path):
    _renamed_by_an_earlier_run(tmp_path)
    orchestrator = _edit_run(tmp_path)
    orchestrator._generate_new_screens()
    orchestrator._save_recipe("refuse a registration for a full event", 1.0)  # no tool call of its own
    assert ROOM in json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))["deleted_files"]

    orchestrator = _edit_run(tmp_path)
    orchestrator._generate_new_screens()

    assert not (tmp_path / ROOM).exists()
    assert orchestrator._regenerated_files == []


def test_a_new_screen_is_still_generated_next_to_a_deleted_page(tmp_path):
    _renamed_by_an_earlier_run(tmp_path)

    orchestrator = _edit_run(tmp_path, {**CHANGED, "Desk": [("code", "str")]})
    orchestrator._generate_new_screens()

    desk = "web_app/frontend/src/pages/Desk.tsx"
    assert orchestrator._screens.pages == [desk]
    assert (tmp_path / desk).is_file() and not (tmp_path / ROOM).exists()
