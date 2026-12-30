"""A screen added to the GUI model gets its generated page in a modify run.

library_loans, 2026-12-08, run C2: the user added a class Reservation and a "Reservations" screen.
The update run regenerated only the domain-model part of the web app (the backend and the typed
client), so the agent hand-wrote ``pages/Reservations.tsx`` (247 lines), its route in App.tsx and
its navigation link. App.tsx there was already edited by the agent (a hand-written ``NAV_ITEMS``
navigation and a librarian session wrapper), next to generated route lines.
"""
import json
import re

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.regeneration import (
    follow_screens,
    generate_new_screens,
    generate_web_app_frontend,
    screen_output,
)
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.agent_trace import AttributionState
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json
from tests.spec_driven_agent.test_regenerate_web_app import BASE, CHANGED, GENERATOR, STAYS, _build, _files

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


# A change to a screen that exists. Before, an edit run generated pages only for new screens: a
# retitled table, another column or a changed text never reached the app, and nothing told the agent.
GUEST = "web_app/frontend/src/pages/Guest.tsx"


def _screens(titles: dict[str, str], classes=BASE, associations=()):
    """The models with one table screen per class in ``titles``, titled so."""
    class_json = class_diagram(classes, associations)
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    pages = {name: [{"type": "table", "attributes": {"id": f"{name.lower()}-table", "chart-title": title,
                                                     "data-source": f"cls-{name}"}}]
             for name, title in titles.items()}
    return domain, process_gui_diagram(gui_json(pages), class_json, domain)


def _generated(titles, classes=BASE, associations=()):
    files, error = generate_web_app_frontend(*_screens(titles, classes, associations), "Front Desk")
    assert files is not None, error
    return files


@pytest.fixture
def delivered_app(tmp_path):
    """A web app of one screen as the generator wrote it, and what the run recorded of its screens."""
    _build(tmp_path, BASE)
    return tmp_path, screen_output(_generated({"Guest": "Guest"}))


def test_an_untouched_page_follows_the_changed_screen(delivered_app):
    app, recorded = delivered_app
    generated = _generated({"Guest": "People staying"})
    assert generated[GUEST] != (app / GUEST).read_bytes()  # the generator does write the title
    before = _files(app)

    followed, reason = follow_screens(str(app), generated, recorded, _delivered(app))

    assert followed is not None, reason
    assert GUEST in followed.replaced and not followed.left_to_agent()
    assert (app / GUEST).read_bytes() == generated[GUEST]
    # Only files whose generated text changed were written, and they hold that text.
    after = _files(app)
    assert {rel for rel in after if after[rel] != before.get(rel)} == set(followed.replaced)
    assert all(after[rel] == generated[rel] for rel in followed.replaced)
    assert "web_app/frontend/src/pages/Guest.tsx" in followed.note() and "(its screens) do not" not in followed.note()


def test_the_same_screens_change_no_file(delivered_app):
    app, recorded = delivered_app
    (app / GUEST).write_text((app / GUEST).read_text(encoding="utf-8") + "// restyled by hand\n", encoding="utf-8")
    before = _files(app)

    followed, reason = follow_screens(str(app), _generated({"Guest": "Guest"}), recorded, _delivered(app))

    assert followed is None and "same screens" in reason
    assert _files(app) == before


def test_an_edited_page_is_kept_and_the_change_is_named(delivered_app):
    app, recorded = delivered_app
    edited = (app / GUEST).read_text(encoding="utf-8") + "// restyled by hand\n"
    (app / GUEST).write_text(edited, encoding="utf-8")

    followed, reason = follow_screens(str(app), _generated({"Guest": "People staying"}), recorded, _delivered(app))

    assert followed is not None, reason
    assert (app / GUEST).read_text(encoding="utf-8") == edited
    assert followed.replaced == [] and followed.left_to_agent() == [
        {"path": GUEST, "reason": "edited_without_stored_output"}]
    assert "People staying" in followed.note()


def test_the_page_of_a_removed_screen_goes_with_its_route(tmp_path):
    _build(tmp_path, CHANGED, STAYS)
    recorded = screen_output(_generated({"Guest": "Guest", "Room": "Room"}, CHANGED, STAYS))

    followed, reason = follow_screens(str(tmp_path), _generated({"Guest": "Guest"}, CHANGED, STAYS), recorded,
                                      _delivered(tmp_path))

    assert followed is not None, reason
    assert ROOM in followed.removed and not (tmp_path / ROOM).exists()
    assert "pages/Room" not in (tmp_path / APP).read_text(encoding="utf-8")


def _edit_with_screens(workspace, titles, recorded, classes=BASE, associations=(), deleted=()):
    domain, gui = _screens(titles, classes, associations)
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, gui_model=gui,
                                   output_dir=str(workspace), enable_checkpointing=False, enable_tracing=False)
    orchestrator.executor.app_name = "Front Desk"  # as the run that built the app named it
    orchestrator._modify_mode = True
    orchestrator._seed_generator_used = GENERATOR
    orchestrator._seed_output_files = _delivered(workspace)
    orchestrator._seed_deleted_files = set(deleted)
    orchestrator._seed_screen_output = recorded
    orchestrator._generate_new_screens()
    return orchestrator


def test_a_modify_run_brings_an_existing_screen_up_to_the_gui_model(delivered_app):
    from besser.utilities.provenance import get_besser_version

    app, recorded = delivered_app

    orchestrator = _edit_with_screens(app, {"Guest": "People staying"},
                                      {"besser_version": get_besser_version(), "files": recorded})

    assert "People staying" in (app / GUEST).read_text(encoding="utf-8")
    assert orchestrator._regenerated_files == [GUEST] and GUEST in orchestrator._regeneration_note()
    # The next run compares with what this one generated.
    orchestrator._save_recipe("show the people staying", 1.0)
    saved = json.loads((app / ".besser_recipe.json").read_text(encoding="utf-8"))["screen_output"]
    assert saved["files"] == screen_output(_generated({"Guest": "People staying"}))
    again = _edit_run(app, BASE)
    assert again._seed_screen_output == saved


@pytest.mark.parametrize("recorded_by", [None, "0.0.1"])
def test_screens_are_not_replaced_without_a_record_of_this_besser(delivered_app, recorded_by):
    """An app delivered before the record, or by another BESSER: what differs could be the
    generator's own template. Nothing is replaced, and this run's output is recorded."""
    app, recorded = delivered_app
    before = _files(app)

    orchestrator = _edit_with_screens(app, {"Guest": "People staying"},
                                      recorded_by and {"besser_version": recorded_by, "files": recorded})

    assert _files(app) == before and orchestrator._regenerated_files == []
    assert orchestrator._screen_output["files"] == screen_output(_generated({"Guest": "People staying"}))


def test_a_new_web_app_records_its_screens_for_the_next_run(tmp_path):
    domain, gui = _screens({"Guest": "Guest"})
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, gui_model=gui,
                                   output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False)

    reply = json.loads(orchestrator.executor.execute(GENERATOR, {}))

    assert not reply.get("error"), reply
    files, error = generate_web_app_frontend(domain, gui, orchestrator.executor.app_name)
    assert files is not None, error
    assert orchestrator._screen_output["files"] == screen_output(files) and GUEST in files


# A file the run keeps goes on importing, so what it imports must stay.
TABLE = "web_app/frontend/src/components/table/TableComponent.tsx"
TABLE_STYLE = "web_app/frontend/src/components/table/TableComponent.css"
_RELATIVE_IMPORT = re.compile(r"""\b(?:from|import)\s*\(?\s*["'](\.[^"']+)["']""")


def _missing_imports(workspace) -> list[tuple[str, str]]:
    """Each relative import in the frontend's sources that names no file, as (file, module)."""
    src = workspace / "web_app/frontend/src"
    missing = []
    for path in sorted([*src.rglob("*.ts"), *src.rglob("*.tsx")]):
        for module in _RELATIVE_IMPORT.findall(path.read_text(encoding="utf-8")):
            target = path.parent / module
            files = [target, target / "index.ts", target / "index.tsx",
                     *(target.with_name(target.name + ext) for ext in (".ts", ".tsx", ".d.ts", ".js", ".css"))]
            if not any(file.is_file() for file in files):
                missing.append((path.relative_to(src).as_posix(), module))
    return missing


@pytest.mark.parametrize("edited", [GUEST, TABLE])
def test_what_a_kept_file_imports_is_not_deleted(delivered_app, edited):
    """The Guest screen loses its table. Its page, or the table component, was edited and is kept:
    the components it imports stay, and so does the stylesheet a kept component imports."""
    app, recorded = delivered_app
    assert _missing_imports(app) == []  # the check finds every import of the generated app
    path = app / edited
    path.write_text(path.read_text(encoding="utf-8") + "// restyled by hand\n", encoding="utf-8")
    class_json = class_diagram(BASE, ())
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    gui = process_gui_diagram(gui_json({"Guest": [{"type": "text", "content": "hello"}]}), class_json, domain)
    generated, error = generate_web_app_frontend(domain, gui, "Front Desk")
    assert generated is not None, error
    assert TABLE not in generated and TABLE_STYLE not in generated  # the generator dropped the table

    followed, reason = follow_screens(str(app), generated, recorded, _delivered(app))

    assert followed is not None, reason
    assert _missing_imports(app) == []
    assert (app / TABLE).is_file() and TABLE_STYLE in followed.kept_in_use
    assert {"path": TABLE_STYLE, "reason": "still_in_use"} in followed.left_to_agent()


DESK = "web_app/frontend/src/pages/Desk.tsx"
THREE = {**CHANGED, "Desk": [("code", "str")]}


@pytest.mark.parametrize("room_deleted", [False, True])
def test_an_edited_app_tsx_is_not_listed_for_a_page_the_run_routes_or_the_app_deleted(tmp_path, room_deleted):
    """A Desk screen is added to an app whose App.tsx was edited. Its import and route are merged
    into App.tsx, so the note does not ask for them a second time; and the lines of the Room page,
    deleted on request earlier, are not asked for at all."""
    from besser.utilities.provenance import get_besser_version

    before = {"Guest": "Guest", "Room": "Room"}
    domain, gui = _screens(before, THREE, STAYS)
    reply = json.loads(ToolExecutor(str(tmp_path), domain_model=domain, gui_model=gui, app_name="Front Desk")
                       .execute(GENERATOR, {}))
    assert not reply.get("error"), reply
    recorded = {"besser_version": get_besser_version(), "files": screen_output(_generated(before, THREE, STAYS))}
    app_tsx = tmp_path / APP
    text = app_tsx.read_text(encoding="utf-8").replace(
        'import Guest from "./pages/Guest";\n', NAV + 'import Guest from "./pages/Guest";\n')
    if room_deleted:
        (tmp_path / ROOM).unlink()
        text = "".join(line for line in text.splitlines(keepends=True) if "Room" not in line)
    app_tsx.write_text(text, encoding="utf-8")

    orchestrator = _edit_with_screens(tmp_path, {**before, "Desk": "Desk"}, recorded, THREE, STAYS,
                                      deleted=[ROOM] if room_deleted else [])

    routed = app_tsx.read_text(encoding="utf-8")
    assert orchestrator._screens.pages == [DESK] and orchestrator._screens.routed
    assert routed.count('import Desk from "./pages/Desk";') == 1 and NAV in routed
    assert routed.count('<Route path="/desk" element={<Desk />} />') == 1
    assert orchestrator._left_to_agent == []  # what the recipe and the run card show
    note = orchestrator._regeneration_note()
    assert "could not be merged" not in note and "The screens BESSER generated" not in note
    assert 'from "./pages/' not in note and "<Route" not in note
    assert f"Their imports and routes were added to `{APP}`" in note
    if room_deleted:
        assert not (tmp_path / ROOM).exists() and "Room" not in routed and "Room" not in note


# A create run that was stopped and resumed lost the record of its screens, and so did an edit run
# that did not touch them: from then on no screen edit reached the pages again.
def _run_for(app, domain, gui, **options):
    return LLMOrchestrator(llm_client=_Client(), domain_model=domain, gui_model=gui, output_dir=str(app),
                           enable_tracing=False, source_project_export={"name": "Front Desk"}, **options)


def _follow_a_retitled_screen(app):
    orchestrator = _run_for(app, *_screens({"Guest": "People staying"}), enable_checkpointing=False)
    orchestrator._modify_mode = True
    orchestrator._seed_generator_files_from_recipe()
    orchestrator._generate_new_screens()
    return "People staying" in (app / GUEST).read_text(encoding="utf-8")


def test_a_screen_edit_reaches_the_pages_after_a_resumed_run(delivered_app, monkeypatch):
    app, recorded = delivered_app
    request = "Build a front desk"
    stopped = _run_for(app, *_screens({"Guest": "Guest"}))
    stopped._project_fingerprint = stopped._compute_project_fingerprint(request)
    stopped._generator_used = GENERATOR
    stopped._save_checkpoint_for_turn(1, [{"role": "user", "content": request}], request)

    resumed = _run_for(app, *_screens({"Guest": "Guest"}))
    monkeypatch.setattr(resumed, "_run_phase2", lambda instructions, extra_issues=None: None)
    for name in ("_create_snapshot", "_run_phase3_validation", "_remove_snapshot"):
        monkeypatch.setattr(resumed, name, lambda: None)
    resumed.resume(request)

    recipe = json.loads((app / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert recipe["screen_output"]["files"] == recorded
    assert _follow_a_retitled_screen(app)


def test_an_edit_run_without_the_screens_keeps_their_record(delivered_app):
    from besser.utilities.provenance import get_besser_version

    app, recorded = delivered_app
    (app / ".besser_recipe.json").write_text(json.dumps({
        "generator_used": GENERATOR,
        "screen_output": {"besser_version": get_besser_version(), "files": recorded},
        "output_files": [{"path": rel, "size": 1, "source": "generator"} for rel in sorted(_delivered(app))],
    }), encoding="utf-8")
    run = _run_for(app, _screens({"Guest": "Guest"})[0], None, enable_checkpointing=False)
    run._modify_mode = True
    run._seed_generator_files_from_recipe()
    run._generator_used = run._seed_generator_used
    run._generate_new_screens()
    run._save_recipe("add a health endpoint", 1.0)

    assert _follow_a_retitled_screen(app)
