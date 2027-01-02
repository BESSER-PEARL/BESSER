"""Customization's prompt holds short file and route lists, whatever the model's window.

First built for small windows: two check runs of 2026-12-09 on qwen4 (then a 60,000 row) spent
22-26k characters on the two long lists, and 52 campaign runs compacted 232 times. Every model
now gets the same prompt, and what the long lists named is one tool call away: the calls the
notes name are run here against a generated app.
"""
from __future__ import annotations

import json
import re
from unittest import mock

import pytest

from besser.spec_driven_agent.agent import prompt_builder
from besser.spec_driven_agent.agent.prompt_builder import build_endpoint_manifest, build_inventory, prompt_sections
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from tests.spec_driven_agent import prompt_budget
from tests.spec_driven_agent.scripts.benchmark_shelf import offline_context
from tests.spec_driven_agent.shelf_app import generate_backend


def _request(tmp_path, fixture, model_id: str, tracing: bool = False, name: str = "ws") -> str:
    workspace = tmp_path / name
    workspace.mkdir()
    with offline_context(), mock.patch.object(prompt_budget._CaptureClient, "model", model_id):
        system, _ = prompt_budget.phase2_request(fixture, workspace, tracing=tracing)
    return system


def test_a_60k_window_recaps_inventory_and_routes_and_still_names_every_entity(tmp_path):
    fixture = prompt_budget.conference_fixture()
    system = _request(tmp_path, fixture, "qwen3-coder:30b", tracing=True)
    sections = prompt_sections(system)

    # Whole: 39,614 characters, inventory 6,110 and endpoint section 17,316.
    assert len(system) < 28_000
    assert len(sections["inventory"]) + len(sections["endpoint_manifest"]) < 7_000
    assert prompt_builder.INVENTORY_RECAP_NOTE in system and prompt_builder.ENDPOINT_RECAP_NOTE in system
    for cls in fixture.domain_model.get_classes():
        assert cls.name in sections["inventory"], cls.name
        assert f"  {cls.name.lower()}: " in sections["endpoint_manifest"], cls.name
    # The model, the request, the checklist and the requirements stay whole.
    for task in prompt_budget.GAP_TASKS:
        assert task in system
    for item in prompt_budget.REQUIREMENTS:
        assert item["text"] in system

    records = [json.loads(line) for line in (tmp_path / "ws" / TRACE_FILENAME).read_text().splitlines()]
    event, = [r["payload"] for r in records if r["event"] == "prompt_prefix"]
    assert event["recap_model"] is False


@pytest.mark.parametrize("fixture", ["conference", "shelf_client"])
@pytest.mark.parametrize("model_id", [  # 60k, 100k, 128k, 200k, 1M
    "qwen3-coder:30b", "qwen4:35b-a3b", "gpt-4o", "claude-haiku-4-5", "claude-sonnet-5"])
def test_every_window_gets_the_same_prompt(tmp_path, fixture, model_id):
    build = prompt_budget.FIXTURES[fixture]
    unknown = _request(tmp_path, build(), "prompt-budget-stub", name="unknown")
    assert _request(tmp_path, build(), model_id, name="known") == unknown
    assert prompt_builder.WRITE_ROUTES_NOTE in unknown and prompt_builder.RULES_PLACE in unknown


@pytest.fixture(scope="module")
def web_app(tmp_path_factory):
    """A generated web app with a page per class: its workspace, inventory and whole endpoint section."""
    from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table

    workspace, model = str(tmp_path_factory.mktemp("web_app")), prompt_budget.conference_model()
    screens = set()
    for cls in model.get_classes():
        table = Table(name=f"{cls.name}_table", title=cls.name, columns=[
            FieldColumn(label=attribute.name, field=attribute) for attribute in cls.attributes])
        table.data_binding = DataBinding(domain_concept=cls)
        screens.add(Screen(name=f"{cls.name}s", description="", route_path=f"/{cls.name.lower()}s",
                           view_elements={table}, is_main_page=cls.name == "Conference"))
    gui = GUIModel("conference", package="", versionCode="1", versionName="1", description="",
                   modules={Module("main", screens=screens)})
    executor = ToolExecutor(workspace, domain_model=model, gui_model=gui)
    reply = json.loads(executor.execute("generate_web_app", {}))
    assert not reply.get("error"), reply
    return executor, build_inventory(workspace, model, "generate_web_app"), build_endpoint_manifest(workspace)


def _search(executor, **args) -> list[dict]:
    reply = json.loads(executor.execute("search_in_files", args))
    assert "error" not in reply and not reply.get("truncated"), reply
    return reply["matches"]


def _patterns(note: str) -> list[str]:
    """The search patterns a note names, in order."""
    return re.findall(r"`([^`]*\([^`]*)`", note)


def test_one_named_call_lists_every_write_route_of_a_class_and_its_links(web_app):
    executor, _, whole = web_app
    written = re.findall(r"^- W\d+ (\w+) (/(\w+)/\S*) .*@(\S+):\d+(?: \[.*)?$", whole, re.M)
    assert len(written) > 50  # more than one search shows, so the note's narrowing is needed
    decorators, narrowed = _patterns(prompt_builder.WRITE_ROUTES_NOTE)
    for classes in ({"talk", "session", "speaker", "review"}, {"invoice", "attendee", "payment"}):
        matches = _search(executor, file_glob="*.py",
                          pattern=decorators + narrowed.replace("book|author", "|".join(sorted(classes))))
        listed = {(match["text"].split("(")[0].rpartition(".")[2].upper(), match["text"].split('"')[1], match["file"])
                  for match in matches}
        assert listed == {(method, path, file) for method, path, group, file in written if group in classes}


def test_one_named_call_finds_every_symbol_and_page_the_long_list_named(web_app):
    executor, inventory, _ = web_app
    note = prompt_builder.INVENTORY_RECAP_NOTE
    by_name, all_of_a_file = _patterns(note)
    recapped = prompt_builder.recap_inventory(inventory, "")
    assert note in recapped
    named = [(path, name, int(line))
             for path, symbols in re.findall(r"^  - (\S+) \([\d,]+ bytes\): (.*@.*)$", inventory, re.M)
             for name, line in re.findall(r"(\w+)@(\d+)", symbols)]
    assert any(path.endswith("/sql_alchemy.py") and name == "Talk" for path, name, _ in named)
    for path, name, line in named:
        found = _search(executor, pattern=by_name.replace("<name>", rf"{name}\b"))
        assert (path, line) in {(match["file"], match["line"]) for match in found}, (path, name)
    router, = {path for path, _, _ in named if path.endswith("/routers/talk.py")}
    lines = {match["line"]: match["text"] for match in _search(executor, pattern=all_of_a_file, path=router)}
    for path, name, line in named:
        assert path != router or name in lines[line]
    pages = re.findall(r"^  - (\S+/pages/)(\S+) \(", inventory, re.M)
    assert len(pages) == 15
    listed = json.loads(executor.execute("list_files", {"path": pages[0][0]}))["files"]
    for folder, page in pages:
        assert f"{folder}{page} " in listed and page in recapped


def test_the_recap_keeps_the_property_lists_of_components(web_app):
    _, inventory, _ = web_app
    recapped = prompt_builder.recap_inventory(inventory, "")
    cards = re.findall(r"(\w*(?:Props|Options)\{[^}]*\})", inventory)
    assert len(cards) > 5 and any(card.startswith("TableOptions{") for card in cards)
    for card in cards:
        assert card in recapped
    assert len(recapped) < 0.7 * len(inventory)


def test_the_inventory_recap_keeps_named_files_and_every_appended_note():
    inventory = "\n".join([
        "Generator `generate_web_app` produced 4 files:",
        "  - backend/main_api.py (12,840 bytes): root@250, health@260",
        *(f"  - backend/services/service_{n}.py (1,000 bytes): first_step@1, second_step@20" for n in range(31)),
        "  - backend/routers/book.py (9,000 bytes): get_all_book@17, create_book@98",
        "  - backend/routers/author.py (8,000 bytes): get_all_author@17",
        "  - frontend/src/pages/Home.tsx (2,000 bytes): Home@5",
        "  ... and 3 more files",
        "",
        "Entities with full CRUD: Author, Book",
        "",
        "## Model change since the last run",
        "Book gained isbn.",
    ])
    recapped = prompt_builder.recap_inventory(inventory, "Validate the ISBN in backend/routers/book.py and on Home.tsx")
    assert "  - backend/routers/book.py (9,000 bytes): get_all_book@17, create_book@98" in recapped
    assert "  - frontend/src/pages/Home.tsx (2,000 bytes): Home@5" in recapped
    assert "  - backend/routers/ (1 file): author.py" in recapped
    assert "  - backend/ (1 file): main_api.py" in recapped and "root@250" not in recapped
    for kept in ("  ... and 3 more files", "Entities with full CRUD: Author, Book",
                 "## Model change since the last run", "Book gained isbn."):
        assert kept in recapped
    assert "backend/services/ (31 files): service_0.py, " in recapped and "service_29.py (+1 more)" in recapped
    # Never longer than the list itself.
    short = "  - app.py (10 bytes): main@1"
    assert prompt_builder.recap_inventory(short, "") == short
    # A name inside a longer one is not a mention.
    assert "main_api.py (12,840" not in prompt_builder.recap_inventory(inventory, "update domain_api.py")


def test_the_route_recap_counts_every_route_and_is_never_longer(tmp_path):
    from tests.spec_driven_agent.shelf_app import shelf_model

    generate_backend(tmp_path, shelf_model(author=True))
    whole = build_endpoint_manifest(str(tmp_path))
    recapped = build_endpoint_manifest(str(tmp_path), recap=True)
    assert len(recapped) <= len(whole)
    # Route lines read "  GET, PUT, DELETE     /book/{book_id}/".
    routes = sum(len(line.split("/", 1)[0].split(",")) for line in whole.splitlines()
                 if line.startswith("  ") and line.split()[0].rstrip(",") in ("GET", "POST", "PUT", "PATCH", "DELETE"))
    counted = dict(re.findall(r"^  (\S+): (\d+) routes? in \S+", recapped, re.M))
    assert sum(map(int, counted.values())) == routes
    # The named call on the named file lists the group's routes.
    pattern, = _patterns(prompt_builder.ENDPOINT_RECAP_NOTE)
    path, = re.findall(r"^  book: \d+ routes? in (\S+)$", recapped, re.M)
    assert len(_search(ToolExecutor(str(tmp_path)), pattern=pattern, path=path)) == int(counted["book"])


def test_an_operator_compaction_cap_does_not_change_the_prompt(tmp_path, monkeypatch):
    """BESSER_LLM_COMPACT_THRESHOLD is a cost policy: it lowers a known window's compaction
    limit and must not change the prompt."""
    from besser.spec_driven_agent.agent import compaction

    monkeypatch.setattr(compaction, "_OPERATOR_CAP", 30_000)
    build = prompt_budget.FIXTURES["conference"]
    assert (_request(tmp_path, build(), "gpt-4o", name="capped")
            == _request(tmp_path, build(), "prompt-budget-stub", name="unknown"))


def test_a_hand_written_backend_names_the_call_that_shows_its_routes(tmp_path):
    """A router prefix and a path on the line after its decorator: neither is in the decorator's own line."""
    (tmp_path / "order items.py").write_text('router = APIRouter(prefix="/orders")\n' + "".join(
        f'@router.post(\n    "/step{n}",\n)\ndef step{n}(): ...\n' for n in range(12)), encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    assert "  orders: 12 routes in order items.py" in recapped
    pattern, = _patterns(prompt_builder.ENDPOINT_RECAP_NOTE)
    shown = json.dumps(_search(ToolExecutor(str(tmp_path)), pattern=pattern, path="order items.py", context_lines=1))
    assert "/orders" in shown and all(f"/step{n}" in shown for n in range(12))
