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
