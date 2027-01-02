"""Customization's prompt holds short file and route lists, whatever the model's window.

First built for small windows: two check runs of 2026-12-09 on qwen4 (then a 60,000 row) spent
22-26k characters on the two long lists, and 52 campaign runs compacted 232 times. Every model
now gets the same prompt, and what the long lists named is one tool call away: the calls the
notes name are run here against a generated app.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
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
        assert f"  /{cls.name.lower()}: " in sections["endpoint_manifest"], cls.name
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


def _write_routes(executor, pattern: str, file_glob: str) -> set[tuple[str, str, str]]:
    return {(match["text"].split("(")[0].rpartition(".")[2].upper(), match["text"].split('"')[1], match["file"])
            for match in _search(executor, file_glob=file_glob, pattern=pattern)}


def test_the_named_calls_list_every_write_route_also_one_under_another_path(web_app):
    """Over 50 write routes: one call is cut, the named parts are not, and /checkout/ is among them."""
    executor, _, _ = web_app
    extra = Path(executor.workspace, "web_app", "backend", "routers", "extra.py")
    extra.write_text('from fastapi import APIRouter\nrouter = APIRouter()\n'
                     '@router.post("/checkout/")\ndef checkout(): ...\n', encoding="utf-8")
    try:
        whole = build_endpoint_manifest(executor.workspace)
        written = set(re.findall(r"^- W\d+ (\w+) (/\S*) .*@(\S+):\d+(?: \[.*)?$", whole, re.M))
        every, *parts = _patterns(prompt_builder.WRITE_ROUTES_NOTE)
        assert len(written) > 50 and any(path == "/checkout/" for _, path, _ in written)
        assert json.loads(executor.execute("search_in_files", {"file_glob": "*.py", "pattern": every}))["truncated"]
        assert len(parts) == 3
        assert set().union(*(_write_routes(executor, part, "*.py") for part in parts)) == written
        halves = re.findall(r"`(\[[^`]*\.py)`", prompt_builder.WRITE_ROUTES_NOTE)
        assert len(halves) == 2
        assert set().union(*(_write_routes(executor, part, half) for part in parts for half in halves)) == written
    finally:
        extra.unlink()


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
    path, = re.findall(r"^  /book: \d+ routes? in (\S+)$", recapped, re.M)
    assert len(_search(ToolExecutor(str(tmp_path)), pattern=pattern, path=path)) == int(counted["/book"])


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
    assert "  /orders: 12 routes in order items.py" in recapped
    pattern, = _patterns(prompt_builder.ENDPOINT_RECAP_NOTE)
    shown = json.dumps(_search(ToolExecutor(str(tmp_path)), pattern=pattern, path="order items.py", context_lines=1))
    assert "/orders" in shown and all(f"/step{n}" in shown for n in range(12))


ROOMS = ("rooms", "bookings", "guests", "invoices", "staff", "keys")
MOUNTS = {
    # app/main.py, app/api/v1.py, the router's own prefix
    "in the app's file": ("from app.api.routes import {name}\n",
                          "app.include_router({name}.router, prefix='/api/v1/{name}')\n", None, ""),
    "router imported by name": ("from app.api.routes.{name} import router as {name}_router\n",
                                "app.include_router({name}_router, prefix='/api/v1/{name}')\n", None, ""),
    "through a parent router": ("from app.api.v1 import router as api_router\n",
                                "app.include_router(api_router, prefix='/api/v1')\n",
                                "router.include_router({name}.router)\n", "prefix='/{name}'"),
}


def _mounted_project(root, style: str, names=ROOMS) -> None:
    """A FastAPI project whose route files do not show where they are mounted."""
    imports, mount, parent, own = MOUNTS[style]
    routes = root / "app" / "api" / "routes"
    routes.mkdir(parents=True)

    def lines(template: str) -> str:
        return "".join(dict.fromkeys(template.format(name=name) for name in names))

    (root / "app" / "main.py").write_text(
        "from fastapi import FastAPI\n" + lines(imports) + "app = FastAPI()\n" + lines(mount), encoding="utf-8")
    if parent:
        (root / "app" / "api" / "v1.py").write_text(
            "from fastapi import APIRouter\n" + lines("from app.api.routes import {name}\n")
            + "router = APIRouter()\n" + lines(parent), encoding="utf-8")
    for name in names:
        (routes / f"{name}.py").write_text(
            f"from fastapi import APIRouter\nrouter = APIRouter({own.format(name=name)})\n" + "".join(
                f"@router.{method}('{path}')\ndef {method}{n}(): ...\n" for n, (method, path) in enumerate([
                    ("get", "/"), ("post", "/"), ("get", "/{id}"), ("put", "/{id}"), ("delete", "/{id}"),
                    *(("post", f"/{{id}}/step{step}") for step in range(1, 9))])), encoding="utf-8")


@pytest.mark.parametrize("names", [ROOMS, ROOMS[:1]], ids=["six routers", "one router"])
@pytest.mark.parametrize("style", MOUNTS)
def test_a_mount_in_another_file_is_in_the_prompt(tmp_path, style, names):
    _mounted_project(tmp_path, style, names)
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    if len(names) == 1 and "parent" not in style and "by name" not in style:
        # Resolved by the plain list too, which is shorter here.
        assert " /api/v1/rooms/{id}/step8" in recapped and prompt_builder.ENDPOINT_RECAP_NOTE not in recapped
        return
    for name in names:
        mount = "/api/v1" if "parent" in style else f"/api/v1/{name}"
        assert (f"  /api/v1/{name}: 13 routes in app/api/routes/{name}.py, mounted at {mount}\n") in recapped
    # Mount, the router's prefix and the path the named search shows: the served path.
    pattern, = _patterns(prompt_builder.ENDPOINT_RECAP_NOTE)
    shown = [match["text"] for match in _search(ToolExecutor(str(tmp_path)), pattern=pattern,
                                                path="app/api/routes/rooms.py")]
    assert sum("@router" in text for text in shown) == 13
    assert any("prefix='/rooms'" in text for text in shown) == ("parent" in style)


UNKNOWN_MOUNT = "mount unknown, paths are local to the router: read include_router/mount at "


def test_a_mount_that_cannot_be_read_is_said(tmp_path):
    _mounted_project(tmp_path, "in the app's file")
    main = tmp_path / "app" / "main.py"
    main.write_text(main.read_text().replace("prefix='/api/v1/rooms'", "prefix=settings.ROOMS"), encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    assert f"  /: 13 routes in app/api/routes/rooms.py, {UNKNOWN_MOUNT}app/main.py:9-14\n" in recapped
    assert "  /api/v1/keys: 13 routes in app/api/routes/keys.py, mounted at /api/v1/keys\n" in recapped
    # Said for a single router too, where the exact list would be shorter but without the mount.
    _mounted_project(tmp_path / "one", "through a parent router", ROOMS[:1])
    (tmp_path / "one" / "app" / "main.py").unlink()
    recapped = build_endpoint_manifest(str(tmp_path / "one"), recap=True, generated=False)
    assert f"  /rooms: 13 routes in app/api/routes/rooms.py, {UNKNOWN_MOUNT}app/api/v1.py:4\n" in recapped


@pytest.mark.parametrize("names", [ROOMS, ROOMS[:1]], ids=["six routers", "one router"])
@pytest.mark.parametrize("outer", ["'/api/v1'", "settings.API_V1_STR"])
def test_a_readable_inner_prefix_is_not_stated_as_the_whole_mount(tmp_path, outer, names):
    """The app serves /api/v1/rooms/; the chain is not read past ``api_router``."""
    _mounted_project(tmp_path, "in the app's file", names)
    main = tmp_path / "app" / "main.py"
    inner = main.read_text().replace("/api/v1/", "/").replace("import FastAPI", "import APIRouter")
    (tmp_path / "app" / "api" / "main.py").write_text(
        inner.replace("app = FastAPI()", "api_router = APIRouter()").replace("app.include", "api_router.include"),
        encoding="utf-8")
    main.write_text("from fastapi import FastAPI\nfrom app.api.main import api_router\napp = FastAPI()\n"
                    f"app.include_router(api_router, prefix={outer})\n", encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    files = ", ".join(sorted(f"app/api/routes/{name}.py" for name in names))
    calls = "app/api/main.py:9-14" if len(names) > 1 else "app/api/main.py:4"
    assert f"  /: {13 * len(names)} routes in {files}, {UNKNOWN_MOUNT}app/main.py:4, {calls}\n" in recapped
    assert "mounted at" not in recapped and "/rooms" not in recapped.replace("routes/rooms.py", "")


def test_routers_that_share_a_file_name_say_where_they_are_mounted(tmp_path):
    for name in ROOMS:
        (tmp_path / "app" / name).mkdir(parents=True)
        (tmp_path / "app" / name / "router.py").write_text(
            "router = APIRouter()\n" + "".join(f"@router.get('/step{n}')\ndef step{n}(): ...\n" for n in range(13)),
            encoding="utf-8")
    (tmp_path / "app" / "main.py").write_text(
        "".join(f"from app.{name}.router import router as {name}\n" for name in ROOMS) + "app = FastAPI()\n"
        + "".join(f"app.include_router({name}, prefix='/{name}')\n" for name in ROOMS), encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    files = ", ".join(sorted(f"app/{name}/router.py" for name in ROOMS))
    assert f"  /: 78 routes in {files}, {UNKNOWN_MOUNT}app/main.py:8-13\n" in recapped and "mounted at" not in recapped


@pytest.mark.parametrize("unread", ["own prefix", "mounted app"])
def test_no_mount_is_stated_when_another_part_of_the_path_is_unread(tmp_path, unread):
    _mounted_project(tmp_path, "in the app's file")
    if unread == "own prefix":
        rooms = tmp_path / "app" / "api" / "routes" / "rooms.py"
        rooms.write_text(rooms.read_text().replace("APIRouter()", "APIRouter(prefix=settings.ROOMS)"), encoding="utf-8")
    else:
        (tmp_path / "server.py").write_text("from fastapi import FastAPI\nfrom app.main import app as api\n"
                                            "server = FastAPI()\nserver.mount('/shop', api)\n", encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    assert "/api/v1/rooms" not in recapped and UNKNOWN_MOUNT in recapped
    assert ("server.py:4" in recapped and "mounted at" not in recapped) == (unread == "mounted app")


def test_a_small_backend_without_routers_keeps_its_exact_list(tmp_path):
    (tmp_path / "app.py").write_text(
        "from flask import Flask\napp = Flask(__name__)\n@app.get('/orders/open')\ndef orders(): ...\n", encoding="utf-8")
    recapped = build_endpoint_manifest(str(tmp_path), recap=True, generated=False)
    assert " /orders/open" in recapped and "mount unknown" not in recapped


def test_nothing_sends_the_agent_to_exact_routes_the_prompt_does_not_hold(tmp_path):
    from besser.spec_driven_agent.validation.endpoint_coherence import collect_endpoint_coherence_issues

    _mounted_project(tmp_path, "in the app's file")
    page = tmp_path / "frontend" / "src" / "Rooms.tsx"
    page.parent.mkdir(parents=True)
    page.write_text('export const load = () => fetch("/room/");\n', encoding="utf-8")
    issue, = collect_endpoint_coherence_issues(str(tmp_path))
    assert "manifest" not in issue and "from the route's decorator in the backend" in issue
    for generated in (True, False):
        section = build_endpoint_manifest(str(tmp_path), recap=True, generated=generated)
        prompt = prompt_builder.build_system_prompt(
            domain_model=None, gui_model=None, agent_model=None, instructions="Add a page",
            max_turns=5, inventory="The existing project has 8 files:",
            endpoint_manifest=section)
        assert "Backend REST API" in prompt and "/api/v1/rooms: 13 routes" in prompt
        assert "EXACT routes" not in prompt and "verbatim, a request" not in prompt
