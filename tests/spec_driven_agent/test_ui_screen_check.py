"""Phase 3 opens every screen of a built frontend in a headless browser.

No validation step rendered a page: a frontend that builds and then throws on
mount, stays blank, gets a 500 from its own backend, or never shows the records
the API holds passed every check. ``ui_probe`` creates records through the
app's API, boots the backend, serves the build output and opens each declared
screen (plus the links pages lead to) headless. Every finding is a warning; a
screen that threw and showed nothing is also a blocker candidate for the trace.

The fixture under ``fixtures/screen_app`` is a committed stand-in for a built
app and its backend (no npm install): one screen per behaviour, healthy ones
included. The browser tests drive a Chromium-family browser already installed on
the machine and skip without one, like the Node-dependent tests skip without Node.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

import pytest

from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.ui_probe import collect_screen_report, discover_routes, not_run
from besser.spec_driven_agent.validation.user_wording import user_sentence

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "screen_app")
HAVE_BROWSER = ui_probe.find_browser() is not None and shutil.which("node") is not None
needs_browser = pytest.mark.skipif(not HAVE_BROWSER, reason="needs Node.js and a Chromium-family browser")

# Every behaviour of the fixture app, by route and the page file declared for it.
LAB = (("/", "OrderList"), ("/orders/:id", "OrderDetail"), ("/throws", "Broken"), ("/empty", "Blank"),
       ("/server-error", "Report"), ("/missing", "CustomerList"), ("/delayed", "Delayed"), ("/items", "Items"),
       ("/portal", "Portal"), ("/profile", "Profile"), ("/protected", "Protected"), ("/benign", "Benign"),
       ("/quote", "Quote"), ("/webgl", "Scene"), ("/error-page", "Failing"))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _copy(root) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    shutil.copytree(FIXTURE, root)


def _declare(root, *routes: tuple[str, str], basename: str = "") -> None:
    """Replace the router with one declaring only ``routes`` (path, page)."""
    lines = [f'import {page} from "./pages/{page}";' for _, page in routes]
    lines += ["export default () => (", f'  <BrowserRouter{f" basename={basename!r}" if basename else ""}>',
              "  <Routes>"]
    lines += [f'    <Route path="{path}" element={{<{page} />}} />' for path, page in routes]
    lines += ["  </Routes>", "  </BrowserRouter>", ");", ""]
    (root / "frontend" / "src" / "App.jsx").write_text("\n".join(lines), encoding="utf-8")


def _run(root, monkeypatch, **kwargs) -> dict:
    """The check on ``root``, its backend on a free port instead of the bundle's default."""
    port = _free_port()
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    return collect_screen_report(str(root), ["frontend"], **kwargs)


# The fixtures say nothing of how their build is served, so the check sends the API paths their
# screens call on their own address to the backend, and says it did (test_frontend_delivery_serving.py).
_UNKNOWN_SERVER = "[frontend] not checked: whether the deployed app's server forwards the API paths"


def _delivered(issues: list[str]) -> list[str]:
    """The findings but the note that the deployed app's server is unknown."""
    return [issue for issue in issues if _UNKNOWN_SERVER not in issue]


def _by_route(issues: list[str], route: str) -> list[str]:
    return [issue for issue in issues if f" route {route} " in issue or f" route {route}:" in issue]


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """One run over every screen of the fixture (the browser start is the slow part)."""
    if not HAVE_BROWSER:
        pytest.skip("needs Node.js and a Chromium-family browser")
    root = tmp_path_factory.mktemp("lab") / "workspace"
    _copy(root)
    _declare(root, *LAB)
    with pytest.MonkeyPatch.context() as patch:
        return _run(root, patch)


# ----------------------------------------------------- every finding is a warning


@needs_browser
def test_nothing_the_screen_check_reports_blocks(lab):
    assert lab["issues"]
    assert all(issue.startswith("screen warning:") for issue in lab["issues"]), lab["issues"]
    assert {_classify_issue(issue).severity for issue in lab["issues"]} == {"warning"}


@needs_browser
def test_a_screen_that_throws_and_shows_nothing_is_a_warning_and_a_blocker_candidate(lab):
    assert _by_route(lab["issues"], "/throws") == [
        "screen warning: [frontend] route /throws (frontend/src/pages/Broken.jsx): an uncaught TypeError: "
        "Cannot read properties of undefined (reading 'length') was thrown and the page showed nothing"]
    assert lab["candidates"] == [{"project": "frontend", "route": "/throws", "file": "frontend/src/pages/Broken.jsx",
                                  "exception": "TypeError: Cannot read properties of undefined (reading 'length')"}]


@needs_browser
def test_an_exception_on_a_page_that_rendered_is_worded_as_such(lab):
    assert _by_route(lab["issues"], "/benign") == [
        "screen warning: [frontend] route /benign: an uncaught Error: telemetry endpoint missing was thrown "
        "while the page loaded; the page still rendered"]


@needs_browser
def test_an_empty_screen_says_what_it_was_opened_with(lab):
    # The fixture's backend has no entity the check can create, so its database stays empty.
    for route in ("/empty", "/items", "/protected"):
        found = _by_route(lab["issues"], route)
        assert len(found) == 1 and "the page showed nothing with no signed-in user and an empty database" in found[0]
    assert "GET /api/me answered 404" in _by_route(lab["issues"], "/profile")[0]


@needs_browser
def test_an_empty_page_is_looked_at_again_for_a_few_seconds_not_the_screens_limit(lab):
    seconds = {screen["route"]: screen["seconds"] for screen in lab["screens"]}
    assert ui_probe.SCREEN_SECONDS == 15
    assert seconds["/empty"] < 10 and seconds["/protected"] < 10, seconds


@needs_browser
def test_late_renders_portals_and_webgl_pages_are_healthy(lab):
    opened = {screen["route"] for screen in lab["screens"]}
    for route in ("/", "/orders/7", "/delayed", "/portal", "/webgl"):
        assert route in opened  # no finding because it was looked at, not because the check did not run
        assert _by_route(lab["issues"], route) == [], route


@needs_browser
def test_a_500_is_told_apart_from_a_backend_that_needs_a_network(lab):
    assert _by_route(lab["issues"], "/server-error") == [
        "screen warning: [frontend] route /server-error (frontend/src/pages/Report.jsx): "
        "GET /api/report answered 500 from the app's backend"]
    assert _by_route(lab["issues"], "/quote") == [
        "screen warning: [frontend] route /quote: not checked: GET /api/quote answered 500 in the sandbox "
        "(no network there; the backend log shows a connection error)"]
    assert user_sentence(_by_route(lab["issues"], "/quote")[0]) == (
        "Part of the app's screens could not be checked in a browser; the run's detailed report says what "
        "was not covered.")


@needs_browser
def test_react_routers_error_page_is_reported(lab):
    found = _by_route(lab["issues"], "/error-page")
    assert len(found) == 1
    assert "the page shows React Router's error page: rows is undefined" in found[0]
    assert "1 console error(s), first: TypeError: rows is undefined" in found[0]


@needs_browser
def test_a_404_during_load_is_reported(lab):
    assert _by_route(lab["issues"], "/missing") == [
        "screen warning: [frontend] route /missing (frontend/src/pages/CustomerList.jsx): "
        "GET /api/customers answered 404"]


@needs_browser
def test_a_build_served_under_a_base_path_loads(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)
    index = root / "frontend" / "dist" / "index.html"
    index.write_text(index.read_text().replace('src="/assets/app.js"', 'src="/app/assets/app.js"'))
    _declare(root, ("/", "OrderList"), ("/orders/:id", "OrderDetail"), ("/admin", "AdminLayout"), basename="/app")
    report = _run(root, monkeypatch)
    assert report["issues"] == [
        f"screen warning: {_UNKNOWN_SERVER} its screens call on its own address (GET /api/orders) to the backend: "
        "nothing in the output says how the build is served, so the check sent them to the backend as "
        "`npm run dev` does"]
    assert [screen["route"] for screen in report["screens"]] == ["/", "/admin", "/orders/7"]


@needs_browser
def test_a_healthy_app_has_no_findings(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)  # the committed router, with a nested relative route
    report = _run(root, monkeypatch, timeout=120)
    opened = {screen["route"]: screen["file"] for screen in report["screens"]}
    assert opened["/admin/audit"] == "frontend/src/pages/AuditLog.jsx"
    for route in ("/", "/orders/7", "/admin", "/admin/audit"):
        assert route in opened
        assert _by_route(report["issues"], route) == []


# ----------------------------------------------- records the API lists, on screen


@pytest.fixture
def shop(tmp_path):
    """A generated backend (Order, Product, Customer, Item, Tag) and a frontend that shows orders
    in input fields, customers as a select's options, products by price only, and items nowhere."""
    from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, IntegerType, Property, StringType
    from besser.generators.backend import BackendGenerator

    pytest.importorskip("fastapi")
    root = tmp_path / "workspace"
    model = DomainModel(name="Shop", types={
        Class(name="Order", attributes={Property(name="title", type=StringType)}),
        Class(name="Product", attributes={Property(name="label", type=StringType),
                                          Property(name="price", type=FloatType)}),
        Class(name="Customer", attributes={Property(name="fullName", type=StringType)}),
        Class(name="Item", attributes={Property(name="name", type=StringType)}),
        Class(name="Tag", attributes={Property(name="weight", type=IntegerType)})})
    BackendGenerator(model=model, output_dir=str(root / "backend")).generate()
    (root / "frontend" / "dist" / "assets").mkdir(parents=True)
    (root / "frontend" / "src").mkdir()
    (root / "frontend" / "dist" / "index.html").write_text(
        '<!doctype html><script type="module" src="/assets/app.js"></script><div id="root"></div>')
    (root / "frontend" / "dist" / "assets" / "app.js").write_text(
        'const root = document.getElementById("root");\n'
        'const route = location.pathname.replace(/\\/+$/, "") || "/";\n'
        'const show = (text) => { const p = document.createElement("p"); p.textContent = text; root.append(p); };\n'
        'const list = (path, field) => fetch(path).then((r) => r.json())\n'
        '  .then((rows) => rows.forEach((row) => show(String(row[field]))));\n'
        'const rows = (path) => fetch(path).then((r) => r.json());\n'
        'if (route === "/") show("Shop");\n'
        'else if (route === "/orders") rows("/order/").then((all) => all.forEach((row) => {\n'
        '  const field = document.createElement("input"); field.value = row.title; root.append(field); }));\n'
        'else if (route === "/customers") rows("/customer/").then((all) => {\n'
        '  const pick = document.createElement("select"); root.append(pick);\n'
        '  all.forEach((row) => pick.append(new Option(row.fullName, row.id))); });\n'
        'else if (route === "/products") { show("Products"); list("/product/", "price"); }\n')
    (root / "frontend" / "src" / "App.jsx").write_text(
        '<Routes><Route path="/" element={<p />} /><Route path="/orders" element={<p />} />'
        '<Route path="/customers" element={<p />} /><Route path="/products" element={<p />} /></Routes>\n')
    return root


@needs_browser
def test_a_created_record_whose_text_no_opened_screen_shows_is_reported(shop, monkeypatch):
    report = _run(shop, monkeypatch)
    # Orders (in input fields) and customers (a select's options) are found.
    item, product, tag = _delivered(report["issues"])
    assert re.fullmatch(
        r"screen warning: \[frontend\] created an Item through the API \(POST /item/\) and the API lists it, but "
        r"its text \(p\d-item-name\) was not found in the page text or form fields of any of the 4 opened "
        r"screen\(s\); no opened screen loads GET /item/", item), item
    assert re.fullmatch(
        r"screen warning: \[frontend\] created a Product .* screens that load GET /product/: /products", product)
    assert tag == "screen warning: [frontend] not checked: records on the screens: Tag (it has no text field to look for)"
    assert user_sentence(item) == ("An Item was created through the app's API, but its text was not found in the "
                                   "page text or form fields of any screen that was opened.")
    assert user_sentence(tag).startswith("Part of the app's screens could not be checked")


def test_a_record_the_api_does_not_list_is_not_checked():
    created = {"Order": {"path": "/order/", "texts": ["p1-order-title"], "expected": ["p1-order-title"]}}
    screens = [{"route": "/", "found": [], "calls": []}]
    assert ui_probe._data_findings("[web]", created, {}, {"Order": {"status": 401, "listed": False}}, screens) == [
        "screen warning: [web] not checked: records on the screens: Order (GET /order/ answered 401)"]


def test_a_record_whose_only_text_is_optional_is_looked_for_but_not_missed(tmp_path):
    """Its row may be on a screen without its notes: not found means not checked, never a warning."""
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.backend import BackendGenerator

    pytest.importorskip("fastapi")
    model = DomainModel(name="Clinic", types={
        Class(name="Visit", attributes={Property(name="minutes", type=IntegerType),
                                        Property(name="notes", type=StringType, is_optional=True)}),
        Class(name="Site", attributes={Property(name="url", type=StringType)}),
        Class(name="Doctor", attributes={Property(name="name", type=StringType),
                                         Property(name="photo", type=StringType, is_optional=True)}),
        Class(name="Weight", attributes={Property(name="grams", type=IntegerType)})})
    BackendGenerator(model=model, output_dir=str(tmp_path / "backend")).generate()
    created, skipped = ui_probe._seed(str(tmp_path / "backend"), str(tmp_path / "seed.db"), str(tmp_path), model, 60)

    assert skipped == {"Weight": "it has no text field to look for"}
    assert re.fullmatch(r"p\d-visit-notes", created["Visit"]["texts"][0]) and created["Visit"]["expected"] == []
    assert re.fullmatch(r"https://example.com/probe/\d", created["Site"]["texts"][0]) and not created["Site"]["expected"]
    # A required text is enough to look for: the optional one is left out, as a user may.
    assert created["Doctor"]["texts"] == created["Doctor"]["expected"] and len(created["Doctor"]["texts"]) == 1

    listed = {name: {"status": 200, "listed": True} for name in created}
    shown = [{"route": "/", "calls": [], "found": [created["Visit"]["texts"][0], created["Doctor"]["texts"][0]]}]
    assert ui_probe._data_findings("[web]", created, {}, listed, shown) == [
        "screen warning: [web] not checked: records on the screens: "
        "Site (its only text is optional or a link, and no opened screen shows it)"]
    missing, unchecked = ui_probe._data_findings("[web]", created, {}, listed, [{"route": "/", "found": []}])
    assert "created a Doctor" in missing and "Site (" in unchecked and "Visit (" in unchecked


def test_an_image_at_a_sample_text_is_no_broken_image():
    def parts(path):
        return ui_probe._screen_findings({"rendered": True, "idle": True, "requests": [
            {"type": "Image", "method": "GET", "url": f"http://127.0.0.1:1/{path}", "status": 404}]}, True)[0]

    assert parts("p3-doctor-photo") == []
    assert parts("logo.png") == ["GET /logo.png answered 404"]


def test_a_record_the_check_could_not_create_blames_the_sample_not_the_app():
    assert ui_probe._refusal({"verdict": "rejected", "attempts": [{"status": 400}]}) == (
        "the check's sample was refused (400)")
    assert ui_probe._refusal({"verdict": "unresolved", "unresolved": [["team", "Team"]]}) == (
        "the check could not first create the Team it needs")


# ------------------------------------------------------------- optional, bounded


def test_no_browser_is_one_not_run_note(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_probe, "find_browser", lambda: None)
    report = collect_screen_report(str(tmp_path), ["frontend"])
    assert report["issues"] == ["screens: not run (no browser available)"]
    assert _classify_issue(report["issues"][0]).severity == "warning"
    assert user_sentence(report["issues"][0]) == (
        "Not run: opening the app's screens in a browser (no browser available), so they are not covered.")


def test_the_setting_turns_the_check_off(tmp_path, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_SCREEN_CHECK", "0")
    monkeypatch.setattr(ui_probe, "find_browser", lambda: pytest.fail("looked for a browser while off"))
    assert collect_screen_report(str(tmp_path), ["frontend"])["issues"] == [
        not_run("turned off on this server")]


@needs_browser
def test_each_screen_is_time_boxed(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"), ("/slow", "Report"), ("/throws", "Broken"))
    monkeypatch.setattr(ui_probe, "SCREEN_SECONDS", 3)
    report = _run(root, monkeypatch)
    # The hanging request ended that screen, not the check: the next screen was still opened.
    assert [screen["route"] for screen in report["screens"]] == ["/", "/slow", "/throws"]
    slow = _by_route(report["issues"], "/slow")
    assert len(slow) == 1 and "the page did not settle within" in slow[0]


@needs_browser
def test_one_deadline_bounds_the_whole_check(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"), ("/slow", "Report"), ("/throws", "Broken"))
    monkeypatch.setattr(ui_probe, "SCREEN_SECONDS", 600)
    report = _run(root, monkeypatch, timeout=30)
    assert [screen["route"] for screen in report["screens"]] == ["/", "/slow"]
    assert [issue for issue in report["issues"] if "stopped the check" in issue] == [
        "screen warning: [frontend] not checked: the time limit stopped the check after 2 screen(s); "
        "not opened: /throws"]


def _browser_that_waits(root, monkeypatch, seconds: int | None) -> None:
    """The check's browser becomes the real one started ``seconds`` late (``None``: it never starts)."""
    from besser.spec_driven_agent.execution.sandbox import sandbox_home

    home = sandbox_home(str(root))  # of the run's folders, the one the sandbox shows the check
    os.makedirs(home, exist_ok=True)
    script = os.path.join(home, "late-browser.sh")
    with open(script, "w", encoding="utf-8") as handle:
        # ``exec`` so the check's kill reaches the process that waits, and nothing is left behind.
        handle.write("#!/bin/sh\nexec sleep 600\n" if seconds is None else
                     f'#!/bin/sh\nsleep {seconds}\nexec "{ui_probe.find_browser()}" "$@"\n')
    os.chmod(script, 0o755)
    monkeypatch.setattr(ui_probe, "find_browser", lambda: script)


@needs_browser
@pytest.mark.skipif(os.name == "nt", reason="the stand-in browser is a shell script")
def test_a_browser_that_is_slow_to_start_still_gets_the_checks_time(tmp_path, monkeypatch):
    # CI run 47827261771: on a loaded runner the browser had not opened its DevTools endpoint after
    # 30 s and the whole check read "not run" with about 100 of its 150 seconds unused.
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"))
    _browser_that_waits(root, monkeypatch, 33)
    report = _run(root, monkeypatch)
    assert [issue for issue in report["issues"] if issue.startswith("screens: not run")] == []
    assert [screen["route"] for screen in report["screens"]] == ["/"]


@needs_browser
@pytest.mark.skipif(os.name == "nt", reason="the stand-in browser is a shell script")
def test_a_browser_that_never_starts_ends_with_the_checks_deadline(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"))
    _browser_that_waits(root, monkeypatch, None)
    folders = _watch_scratch_folders(monkeypatch)
    report = _run(root, monkeypatch, timeout=21)
    assert len(report["issues"]) == 1
    waited = re.fullmatch(r"screens: not run \(\[frontend\] the browser did not open its DevTools endpoint "
                          r"in (\d+) s\)", report["issues"][0])
    assert waited, report["issues"]
    assert int(waited.group(1)) <= 21 - ui_probe._PROCESS_SLACK_SECONDS  # the check's time, not the start's 30 s
    assert report["seconds"] < 21
    assert folders and _still_running(root, *folders) == []  # the stand-in browser and the backend up before it


def _watch_scratch_folders(monkeypatch) -> list[str]:
    """The scratch folders the check makes from here on: each process it starts names one or runs in one."""
    folders = []
    make = ui_probe.tempfile.mkdtemp

    def recorded(*args, **kwargs):
        folders.append(make(*args, **kwargs))
        return folders[-1]

    monkeypatch.setattr(ui_probe.tempfile, "mkdtemp", recorded)
    return folders


def _still_running(*paths, seconds: float = 5) -> list[str]:
    """The processes that name one of ``paths`` and are still there ``seconds`` after the check.

    A process is known by its command line and, where ``/proc`` shows it (Linux), by its working
    folder; elsewhere a process that names the folder only that way (the backend) is not seen.
    """
    paths = [str(path) for path in paths]
    for attempt in range(int(seconds / 0.25) + 1):
        if attempt:
            time.sleep(0.25)
        found = []
        if os.path.isdir("/proc/self"):
            for pid in filter(str.isdigit, os.listdir("/proc")):
                try:
                    with open(f"/proc/{pid}/cmdline", "rb") as handle:
                        command = handle.read().replace(b"\0", b" ").decode(errors="replace")
                    where = os.readlink(f"/proc/{pid}/cwd")
                except OSError:
                    continue  # gone, or not ours
                if any(path in command or path in where for path in paths):
                    found.append(f"{pid} in {where}: {command[:300]}")
        else:
            listing = subprocess.run(["ps", "-eww", "-o", "args"], capture_output=True, text=True, check=True).stdout
            found = [line for line in listing.splitlines() if any(path in line for path in paths)]
        if not found:
            break
    return found


@pytest.mark.skipif(os.name == "nt", reason="reads the process list of a POSIX system")
def test_the_leftover_search_sees_a_process_by_its_command_line_and_its_folder(tmp_path):
    # What the tests below rely on: a process left behind is found, and one that is gone is not.
    named, folder = tmp_path / "named", tmp_path / "folder"
    named.mkdir()
    folder.mkdir()
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    by_name = subprocess.Popen([*sleep, str(named)])
    by_folder = subprocess.Popen(sleep, cwd=folder)
    try:
        assert len(_still_running(named, seconds=0)) == 1
        if os.path.isdir("/proc/self"):
            assert len(_still_running(folder, seconds=0)) == 1
    finally:
        for process in (by_name, by_folder):
            process.kill()
            process.wait()
    assert _still_running(named, folder) == []


def _unconfined(monkeypatch) -> None:
    """The driver runs outside the sandbox, where nothing but the driver itself stops what it started.

    In the sandbox its processes share a process namespace that ends with it, whatever it leaves.
    """
    def run(config, *, workspace, work, env, timeout):
        config_path = os.path.join(work, "config.json")
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle)
        done = subprocess.run([shutil.which("node"), ui_probe._DRIVER, config_path], cwd=work, env=env,
                              capture_output=True, text=True, timeout=timeout)
        return ui_probe._last_report(done.stdout)

    monkeypatch.setattr(ui_probe, "_run_driver", run)


@needs_browser
def test_a_finished_check_leaves_no_process_behind(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"))
    folders = _watch_scratch_folders(monkeypatch)
    report = _run(root, monkeypatch)
    assert [screen["route"] for screen in report["screens"]] == ["/"]
    assert folders and _still_running(root, *folders) == []  # the create probe, the driver, the backend, the browser


@needs_browser
def test_a_port_in_use_ends_the_check_and_leaves_no_process_behind(tmp_path, monkeypatch):
    # The driver's early way out, before it has started a backend or a browser: the process that
    # could be left is the driver. The sandbox has a network of its own, so the driver runs outside
    # it here to see the port this test holds.
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"))
    folders = _watch_scratch_folders(monkeypatch)
    _unconfined(monkeypatch)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
        report = collect_screen_report(str(root), ["frontend"])
    assert report["issues"] == [f"screens: not run ([frontend] port {port} the build calls is in use)"]
    assert folders and _still_running(root, *folders) == []


@needs_browser
@pytest.mark.skipif(os.name == "nt", reason="the stand-in browsers are shell scripts")
@pytest.mark.parametrize("browser, ended", [
    ("real", None),
    ("exits", r"screens: not run \(\[frontend\] the browser exited at startup: no display\)"),
    ("hangs", r"screens: not run \(\[frontend\] the browser did not open its DevTools endpoint in \d+ s\)"),
], ids=["screens-opened", "browser-exits", "browser-never-starts"])
def test_the_driver_stops_the_backend_and_the_browser_it_started(tmp_path, monkeypatch, browser, ended):
    # Outside the sandbox, so that the driver's own clean-up is what is looked at: the backend is
    # up when the driver ends, after its screens or because its browser exited or never started.
    from besser.spec_driven_agent.execution.sandbox import sandbox_home

    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/", "OrderList"))
    if browser == "exits":
        script = os.path.join(sandbox_home(str(root)), "no-browser.sh")
        os.makedirs(os.path.dirname(script), exist_ok=True)
        with open(script, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\necho 'no display' >&2\nexit 3\n")
        os.chmod(script, 0o755)
        monkeypatch.setattr(ui_probe, "find_browser", lambda: script)
    elif browser == "hangs":
        _browser_that_waits(root, monkeypatch, None)
    folders = _watch_scratch_folders(monkeypatch)
    _unconfined(monkeypatch)
    report = _run(root, monkeypatch, timeout=21 if browser == "hangs" else ui_probe.TOTAL_SECONDS)
    if ended is None:
        assert [screen["route"] for screen in report["screens"]] == ["/"]
        assert [issue for issue in report["issues"] if "the backend did not start" in issue] == []
    else:
        assert len(report["issues"]) == 1 and re.fullmatch(ended, report["issues"][0]), report["issues"]
    assert folders and _still_running(root, *folders) == []


@needs_browser
def test_a_check_stopped_from_outside_leaves_no_process_behind(tmp_path, monkeypatch):
    # On a starved machine the driver can be stopped before it ends itself (its own stop comes too
    # slowly): its browser, its backend and itself must all be gone. Here the driver believes it has 30 s more
    # than the check gives it, and is stopped while a screen is still loading.
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/slow", "Report"))
    monkeypatch.setattr(ui_probe, "SCREEN_SECONDS", 600)
    monkeypatch.setattr(ui_probe, "_PROCESS_SLACK_SECONDS", -30)
    folders = _watch_scratch_folders(monkeypatch)
    report = _run(root, monkeypatch, timeout=21)
    assert report["seconds"] < 36  # ended by the check's limit, not by the driver 30 s after it
    # As a warning that keeps the screen opened before it, or as "not run" if none was in time.
    assert [issue for issue in report["issues"] if re.search(r"timed out after \d+s", issue)], report["issues"]
    assert folders and _still_running(root, *folders) == []


@needs_browser
def test_a_driver_whose_process_starts_late_reports_itself_before_the_check_stops_it(tmp_path, monkeypatch):
    # Measured on a server held to 0.08 CPU, 12 checks at once: the driver's process started 13 to 63 s
    # after its launch, counted its time from its own start, and was stopped from outside before it
    # reported ("timed out after Ns"). Here the start comes 5 s after the driver's time has ended, which
    # is 10 s before the outside stop, on a screen that never settles. (The lateness follows the time the
    # driver was given, so a slow preparation on a loaded machine does not eat those 10 s.)
    root = tmp_path / "workspace"
    _copy(root)
    _declare(root, ("/slow", "Report"))
    monkeypatch.setattr(ui_probe, "SCREEN_SECONDS", 600)
    lateness, drive = [], ui_probe._run_driver

    def started_late(config, *, timeout, **kwargs):
        lateness.append(config["total_ms"] / 1000 + 5)
        time.sleep(lateness[0])  # the launch has happened: the outside stop keeps its time
        return drive(config, timeout=timeout - lateness[0], **kwargs)

    monkeypatch.setattr(ui_probe, "_run_driver", started_late)
    folders = _watch_scratch_folders(monkeypatch)
    report = _run(root, monkeypatch, timeout=30)
    assert len(report["issues"]) == 1
    own = re.fullmatch(r"screens: not run \(\[frontend\] no time was left: the check's process started "
                       r"(\d+) s after it was launched\)", report["issues"][0])
    assert own, report["issues"]  # the driver's own report, not the outside stop's "timed out after Ns"
    [late] = lateness
    assert int(late) <= int(own.group(1)) <= late + 9
    assert report["seconds"] < 30
    assert folders and _still_running(root, *folders) == []


@pytest.mark.skipif(shutil.which("node") is None or os.name == "nt",
                    reason="needs Node.js; the stand-in browser is a shell script")
@pytest.mark.parametrize("total, ends_in, backend, error, within", [
    # Started 14 s late of its 20 s: the 6 s that are left, not 20 s from its own start. (The ranges
    # leave Node 3 s to start on a loaded machine.)
    (20, 6, False, r"the browser did not open its DevTools endpoint in [3-6] s", 12),
    # A clock set back (or a launcher's set forward) cannot give it more than its total.
    (3, 3600, False, r"the browser did not open its DevTools endpoint in [23] s", 9),
    # Started after its time was over: one report that says so, and nothing started.
    (20, -40, False, r"no time was left: the check's process started 6[0-3] s after it was launched", 5),
    # A backend that used what was left: said so, not a browser that "did not open ... in 0 s".
    (20, 6, True, r"no time was left to start the browser: the check's process started 1[4-7] s after it was "
                  r"launched and the backend had not started after [3-6] s", 12),
    # The same with the clock set back: its total, and no negative lateness in the note.
    (3, 3600, True, r"no time was left to start the browser: the check's process started 0 s after it was "
                    r"launched and the backend had not started after [34] s", 9),
    # A config without the time of day: its total from its own start, not a time that is over at once.
    (3, None, False, r"the browser did not open its DevTools endpoint in [23] s", 9),
    # A browser that announces its endpoint and never answers on it (no error: the driver's last stop,
    # 2 s after its time, is all that ends it): that stop follows the 6 s that are left too.
    (20, 6, False, None, 14),
], ids=["started-late", "never-more-than-its-total", "no-time-left", "the-backend-used-what-was-left",
        "no-negative-lateness", "no-time-of-day", "the-last-stop-too"])
def test_the_drivers_time_ends_when_its_launcher_said_and_never_later_than_its_total(
        tmp_path, total, ends_in, backend, error, within):
    browser = tmp_path / "browser-that-never-starts.sh"
    announce = ("import socket, sys; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); "
                "print('DevTools listening on ws://127.0.0.1:%d/x' % s.getsockname()[1], file=sys.stderr, flush=True); ")
    browser.write_text(f'#!/bin/sh\nexec "{sys.executable}" -c "{"" if error else announce}import time; '
                       'time.sleep(600)" "$0"\n', encoding="utf-8")
    browser.chmod(0o755)
    (tmp_path / "profile").mkdir()
    config = {"site": str(tmp_path / "site"), "base": "/", "prefix": "", "browser": str(browser),
              "profile": str(tmp_path / "profile"), "browser_args": [], "own_ports": [],
              # A backend that never answers: the same stand-in, on a port nothing listens on.
              "backend": {"argv": [str(browser)], "cwd": str(tmp_path), "env": {}, "port": _free_port(),
                          "ready_path": "/", "boot_ms": 30000, "seed": []} if backend else None,
              "routes": ["/"], "hash": False, "serving": {"known": False, "locations": []}, "route_patterns": [],
              "markers": [], "max_screens": 1, "screen_ms": 15000, "total_ms": total * 1000}
    if ends_in is not None:
        config["deadline_at_ms"] = int(time.time() * 1000) + ends_in * 1000
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    started = time.monotonic()
    done = subprocess.run([shutil.which("node"), ui_probe._DRIVER, str(tmp_path / "config.json")],
                          capture_output=True, text=True, timeout=60)
    seconds = time.monotonic() - started
    report = ui_probe._last_report(done.stdout)
    assert report, done.stdout + done.stderr
    if error:
        assert re.fullmatch(error, report["error"]) and not report["timed_out"], done.stdout + done.stderr
    else:
        assert report["timed_out"] and report["error"] is None, done.stdout + done.stderr
    assert report["screens"] == [] and seconds < within
    assert "Warning" not in done.stderr, done.stderr  # Node's, for a timer that was given no number
    assert _still_running(tmp_path) == []


def test_a_check_the_time_limit_stopped_before_any_screen_did_not_run(tmp_path, monkeypatch):
    # The driver's own stop with nothing opened read "not checked: the time limit stopped the check
    # after 0 screen(s)", a warning: kept as the tree's result and never tried again, unlike the same
    # stop from outside ("screens: not run (... timed out after Ns)").
    report = _report_with(tmp_path, monkeypatch, [], timed_out=True, unvisited=["/"])
    assert report["issues"] == [
        "screens: not run ([frontend] the time limit stopped the check before it opened a screen)"]
    assert report["screens"] == []


def test_every_frontend_shares_one_deadline(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "chromium")
    monkeypatch.setattr(ui_probe, "_probe_project", lambda output, rel, browser, backend, model, deadline, forms:
                        seen.append(deadline) or {"issues": [], "screens": [], "candidates": [], "forms": []})
    started = time.monotonic()
    collect_screen_report(str(tmp_path), ["web", "admin"], timeout=10_000)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0] - started <= ui_probe.TOTAL_SECONDS + 1


# -------------------------------------------------------------------- route reading


def test_routes_are_read_from_jsx_object_routers_nesting_and_lazy_pages(tmp_path):
    src = tmp_path / "src"
    (src / "pages").mkdir(parents=True)
    for page in ("Books", "BookForm", "Authors", "Layout", "Loans"):
        (src / "pages" / f"{page}.tsx").write_text(f"export default function {page}() {{ return null; }}\n")
    (src / "App.tsx").write_text(
        'import Books from "./pages/Books";\n'
        'import Layout from "./pages/Layout";\n'
        'import Loans from "./pages/Loans";\n'
        'const BookForm = lazy(() => import("./pages/BookForm"));\n'
        '<BrowserRouter basename="/library">\n'
        "<Route path='/books' element={<Guard><Books /></Guard>} />\n"
        '<Route path="/books/:id/edit" element={<BookForm />} />\n'
        '<Route path="/" element={<Layout />}>\n'
        '  <Route path="loans" element={<Loans />} />\n'
        "</Route>\n"
        '<Route path="*" element={<p>Not found</p>} />\n', encoding="utf-8")
    (src / "router.ts").write_text(
        'import { Authors } from "./pages/Authors";\n'
        "export const router = createHashRouter([{ path: '/catalogue', children: [\n"
        "  { path: 'authors', element: <Authors /> }] }]);\n", encoding="utf-8")
    routes = discover_routes(str(tmp_path))
    assert routes.visit == ["/", "/books", "/catalogue", "/catalogue/authors", "/loans"]
    assert routes.hash is True and routes.basename == "/library"
    files = {pattern: page for pattern, page in routes.declared}
    assert files[ui_probe._route_pattern("/books")] == "src/pages/Books.tsx"
    assert files[ui_probe._route_pattern("/books/:id/edit")] == "src/pages/BookForm.tsx"
    assert files[ui_probe._route_pattern("/loans")] == "src/pages/Loans.tsx"
    assert files[ui_probe._route_pattern("/catalogue/authors")] == "src/pages/Authors.tsx"


def test_the_build_base_is_read_from_its_index(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-1.js").write_text("")
    (tmp_path / "index.html").write_text('<script type="module" src="/app/assets/index-1.js"></script>')
    assert ui_probe._build_base(str(tmp_path)) == "/app/"
    (tmp_path / "index.html").write_text('<script type="module" src="/assets/index-1.js"></script>')
    assert ui_probe._build_base(str(tmp_path)) == "/"


def test_the_backend_answers_on_every_local_port_the_bundle_calls(tmp_path):
    # A build-time API address and the code's fallback both stay in the bundle.
    (tmp_path / "a.js").write_text('const A="http://127.0.0.1:8130"||"http://localhost:8000";'
                                   'fetch(`${A}/x`);fetch("http://127.0.0.1:8130/y")', encoding="utf-8")
    assert ui_probe._bundle_backend_ports(str(tmp_path)) == [8130, 8000]
    (tmp_path / "a.js").write_text('fetch("/api/x")', encoding="utf-8")
    assert ui_probe._bundle_backend_ports(str(tmp_path)) == [8000]


@pytest.mark.parametrize("address", [
    # The generated client, as Vite builds it.
    '`http://${((e=globalThis.location)==null?void 0:e.hostname)||"localhost"}:8000`.replace(/\\/+$/,"")',
    '`${window.location.protocol}//${window.location.hostname}:8000`',
    '"http://"+location.hostname+":8000"',
])
def test_the_backend_answers_on_the_port_the_bundle_calls_on_the_pages_host(tmp_path, address):
    """The app calls the host it was opened on, so its bundle holds no ``localhost:8000``: another local service
    the app names was taken for the backend's address, and the backend answered on that port alone."""
    (tmp_path / "a.js").write_text(f'const A={address};fetch("http://localhost:11434/api/tags");'
                                   'new WebSocket(`ws://${location.hostname}:8765`)', encoding="utf-8")

    assert sorted(ui_probe._bundle_backend_ports(str(tmp_path))) == [8000, 11434]


def test_screen_findings_never_block_and_read_for_the_user():
    for message in ("screen: [web] route /x: an uncaught TypeError was thrown and the page showed nothing",
                    "screen warning: [web] route /x: GET /api/x answered 404"):
        assert _classify_issue(message).severity == "warning"
    assert user_sentence("screen warning: [web] route /x: GET /api/x answered 404") == (
        "A screen of the app reported a problem when it was opened in a browser.")


def test_a_crash_caused_elsewhere_names_its_cause():
    crash = {"exceptions": [{"text": "TypeError: data is undefined", "promise": False}],
             "rendered": False, "idle": True}
    down = {**crash, "requests": [{"method": "GET", "url": "http://localhost:8000/api/x", "error": "refused",
                                   "own": True, "unreachable": True}]}
    cdn = {**crash, "requests": [{"method": "GET", "url": "https://cdn.example.org/lib.js", "type": "Script",
                                  "error": "net::ERR_NAME_NOT_RESOLVED", "own": False}]}
    assert ui_probe._screen_findings(down, False)[0][0].endswith("(the app's backend was not reachable)")
    assert ui_probe._screen_findings(cdn, False)[0][0].endswith("(an external script could not load without a network)")


def test_a_backend_the_screen_could_not_reach_is_not_checked_not_a_screen_problem():
    """The check's own backend was down: nothing was learned about the screen."""
    down = {"rendered": True, "idle": True, "requests": [
        {"method": "GET", "url": "http://localhost:8000/order/", "status": 502, "own": True, "unreachable": True}]}

    parts, coverage, candidate = ui_probe._screen_findings(down, False)

    assert (parts, candidate) == ([], "")
    assert coverage == ["the backend was not reachable for GET /order/"]
    message = f"screen warning: [frontend] route /orders: not checked: {coverage[0]}"
    assert user_sentence(message).startswith("Part of the app's screens could not be checked")


def test_screens_not_checked_merge_into_one_line_of_a_long_list():
    from besser.spec_driven_agent.validation.user_wording import summary_lines, user_finding

    messages = [f"screen warning: [frontend] route /r{n}: not checked: the backend was not reachable for GET /x/"
                for n in range(6)]
    entries = [(user_finding(message), user_finding(message).sentence) for message in messages]

    assert summary_lines(entries, 8) == (["Part of the app's screens could not be checked in a browser (6 findings); "
                                          "the run's detailed report says what was not covered."], 6)


def test_a_backend_that_answered_with_an_error_is_still_a_screen_finding():
    answered = {"rendered": True, "idle": True, "requests": [
        {"method": "GET", "url": "http://localhost:8000/order/", "status": 500, "own": True}]}

    parts, coverage, _ = ui_probe._screen_findings(answered, False)

    assert parts == ["GET /order/ answered 500 from the app's backend"] and coverage == []


# ------------------------------------------------------------------ the sandbox


def _fake_tools(monkeypatch):
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "/usr/bin/chromium-headless-shell")
    monkeypatch.setattr(ui_probe.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)


def _driver_report(**fields) -> str:
    return ui_probe._MARKER + json.dumps({"backend": {"status": "up", "seeded": {}}, "screens": [], **fields})


def test_the_screen_check_runs_confined_with_no_network_on_a_scratch_copy(tmp_path, monkeypatch):
    from besser.spec_driven_agent.execution import sandbox as sandbox_mod

    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    _fake_tools(monkeypatch)
    calls = []

    def confined(argv, **kwargs):
        if argv[1] != ui_probe._DRIVER:  # the create probe's child
            return subprocess.CompletedProcess(argv, 0, "", "")
        with open(argv[2], encoding="utf-8") as handle:
            calls.append((argv, kwargs, json.load(handle)))
        return subprocess.CompletedProcess(argv, 0, _driver_report(), "")

    monkeypatch.setattr(sandbox_mod, "run_confined", confined)
    issues = collect_screen_report(str(root), ["frontend"])["issues"]
    assert not any(issue.startswith(ui_probe.NOT_RUN_PREFIX) for issue in issues), issues
    ((argv, kwargs, config),) = calls
    assert argv[:2] == ["/usr/bin/node", ui_probe._DRIVER]
    assert "network" not in kwargs, "run_confined's default is no network"
    assert kwargs["workspace"] == str(root) and kwargs["writable"] == [kwargs["cwd"]]
    assert not kwargs["cwd"].startswith(str(root)), "the check must work on a scratch copy"
    assert config["backend"]["cwd"].startswith(kwargs["cwd"]) and config["site"].startswith(kwargs["cwd"])
    assert config["backend"]["port"] == 8000 and config["routes"][0] == "/" and config["base"] == "/"


def test_the_launcher_gives_the_driver_the_time_of_day_its_time_ends(tmp_path, monkeypatch):
    # Without it the driver counts its time from its own start, which is the late-start defect again;
    # the test of that needs a browser, and this one does not.
    from besser.spec_driven_agent.execution import sandbox as sandbox_mod

    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    _fake_tools(monkeypatch)
    launches = []

    def confined(argv, **kwargs):
        if argv[1] != ui_probe._DRIVER:
            return subprocess.CompletedProcess(argv, 0, "", "")
        with open(argv[2], encoding="utf-8") as handle:
            launches.append((json.load(handle), kwargs["timeout"], time.time() * 1000))
        return subprocess.CompletedProcess(argv, 0, _driver_report(), "")

    monkeypatch.setattr(sandbox_mod, "run_confined", confined)
    before = time.time() * 1000
    collect_screen_report(str(root), ["frontend"], timeout=100)
    [(config, timeout, launched)] = launches
    assert config["total_ms"] == int((timeout - ui_probe._PROCESS_SLACK_SECONDS) * 1000)
    assert before <= config["deadline_at_ms"] - config["total_ms"] <= launched


def test_a_stopped_check_keeps_the_screens_it_opened(tmp_path, monkeypatch):
    from besser.spec_driven_agent.execution import sandbox as sandbox_mod

    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    _fake_tools(monkeypatch)
    opened = {"route": "/throws", "rendered": False, "idle": True, "ms": 900,
              "exceptions": [{"text": "TypeError: x is undefined", "promise": False}]}

    def confined(argv, **kwargs):
        if argv[1] != ui_probe._DRIVER:
            return subprocess.CompletedProcess(argv, 0, "", "")
        from besser.spec_driven_agent.execution.process import CommandStopped

        raise CommandStopped(argv, 30, "the run was cancelled",
                             output=_driver_report(screens=[opened], unvisited=["/empty"]))

    monkeypatch.setattr(sandbox_mod, "run_confined", confined)
    report = collect_screen_report(str(root), ["frontend"])
    assert [screen["route"] for screen in report["screens"]] == ["/throws"]
    assert report["candidates"][0]["route"] == "/throws"
    assert ("screen warning: [frontend] not checked: the run was cancelled stopped the check after 1 screen(s); "
            "not opened: /empty") in report["issues"]


def test_without_a_sandbox_the_screen_check_is_not_run(tmp_path, monkeypatch):
    from besser.spec_driven_agent.execution import sandbox as sandbox_mod
    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable

    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    _fake_tools(monkeypatch)

    def unavailable(*_args, **_kwargs):
        raise SandboxUnavailable("bubblewrap (bwrap) is not installed")

    monkeypatch.setattr(sandbox_mod, "run_confined", unavailable)
    assert collect_screen_report(str(root), ["frontend"])["issues"] == [
        "screens: not run ([frontend] the shell sandbox is unavailable on this server)"]


# ------------------------------------------------------------------- Phase 3 wiring


class _Usage:
    estimated_cost = 0.0


class _Client:
    model = "mock-model"
    usage = _Usage()


class _Trace:
    def __init__(self):
        self.events = []

    def write(self, event, **payload):
        self.events.append((event, payload))


@pytest.fixture
def orch(tmp_path):
    from besser.BUML.metamodel.structural import Class, DomainModel
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    return LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Shop", types={Class(name="Order")}),
                           output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)


def test_screens_open_only_after_the_build_passed_and_candidates_reach_the_trace(orch, monkeypatch):
    calls = []
    candidate = {"project": "frontend", "route": "/", "file": "", "exception": "Error: x"}

    def report(output_dir, projects, *, timeout, domain_model):
        calls.append((projects, domain_model))
        return {"issues": ["screen warning: [frontend] route /: x"], "screens": [{}], "candidates": [candidate],
                "seconds": 1.0}

    monkeypatch.setattr(ui_probe, "collect_screen_report", report)
    orch._trace = _Trace()
    revision = orch._workspace_revision()
    orch._frontend_build_verdicts[("frontend", revision, (), "vite build")] = "frontend build [frontend]: failed"
    assert orch._collect_screen_issues() == [] and calls == []

    orch._frontend_build_verdicts[("frontend", revision, ("installed",), "vite build")] = None
    assert orch._collect_screen_issues() == ["screen warning: [frontend] route /: x"]
    assert orch._collect_screen_issues() == ["screen warning: [frontend] route /: x"]
    assert calls == [(["frontend"], orch.domain_model)], "an unchanged tree was opened again"
    exits = [payload for event, payload in orch._trace.events if payload.get("phase") == "phase3_screens"
             and event == "phase_exit"]
    assert exits[0][ui_probe.BLOCKER_CANDIDATES] == [candidate]


def test_a_screen_check_that_did_not_run_is_tried_again(orch, monkeypatch):
    outcomes = [not_run("[frontend] timed out after 150s"), not_run("no browser available")]
    calls = []

    def report(output_dir, projects, *, timeout, domain_model):
        calls.append(projects)
        return {"issues": [outcomes[min(len(calls), 2) - 1]], "screens": [], "candidates": [], "seconds": 0.0}

    monkeypatch.setattr(ui_probe, "collect_screen_report", report)
    orch._frontend_build_verdicts[("frontend", orch._workspace_revision(), (), "vite build")] = None
    orch._collect_screen_issues()
    orch._collect_screen_issues()
    orch._collect_screen_issues()
    assert len(calls) == 2, "a timed-out check was cached, or a missing browser was looked for again"


def test_phase3_collects_the_screen_findings_as_warnings(orch, monkeypatch):
    monkeypatch.setattr(type(orch), "_collect_screen_issues", lambda self: ["screen warning: [web] route /: marker"])
    issues = orch._collect_validation_issues()
    assert any(issue.message == "screen warning: [web] route /: marker" and issue.severity == "warning"
               for issue in issues)


# ------------------------------------------------- every screen crashes on load

# b06-a4's screens (worker run ad74edd8d1ca42e1bba6000ce4da3acb): AuthProvider was never mounted, so every
# page's useAuth() threw. mc15-a2skip (bd54495ba175422f8562dd7b5a85202b) did the same with a <BrowserRouter>
# inside another. Both runs ended `completed`: the screen check saw it and only warned.
_NO_PROVIDER = "TypeError: Cannot destructure property 'user' of 'tt(...)' as it is null."


def _screen(route: str, crashed: bool = True, **fields) -> dict:
    if not crashed:
        return {"route": route, "rendered": True, "idle": True, "ms": 400, **fields}
    return {"route": route, "rendered": False, "idle": True, "ms": 900,
            "exceptions": [{"text": _NO_PROVIDER, "promise": False}], **fields}


def _report_with(tmp_path, monkeypatch, screens: list[dict], **fields) -> dict:
    from besser.spec_driven_agent.execution import sandbox as sandbox_mod

    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    _fake_tools(monkeypatch)

    def confined(argv, **kwargs):
        if argv[1] != ui_probe._DRIVER:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 0, _driver_report(screens=screens, **fields), "")

    monkeypatch.setattr(sandbox_mod, "run_confined", confined)
    return collect_screen_report(str(root), ["frontend"])


def _crashes(report: dict) -> list[str]:
    return [issue for issue in report["issues"] if issue.startswith(ui_probe.CRASH_PREFIX)]


def test_every_screen_crashing_on_load_is_a_blocker(tmp_path, monkeypatch):
    report = _report_with(tmp_path, monkeypatch, [_screen("/"), _screen("/listings"), _screen("/offers")])
    [crash] = _crashes(report)
    assert _classify_issue(crash).severity == "blocker"
    assert crash.startswith("screen crash: [frontend] every one of the 3 opened screen(s) threw an uncaught error "
                            f"while loading and showed nothing, so the app is a blank page wherever it is opened: "
                            f"{_NO_PROVIDER} on /, /listings, /offers")
    assert user_sentence(crash) == "Every screen of the app is blank, because each one fails with an error as it opens."
    # Each screen keeps its own warning.
    assert len([issue for issue in report["issues"] if issue.startswith("screen warning:")
                and "showed nothing" in issue]) == 3


@pytest.mark.parametrize("screens, fields", [
    # b14-a3 and mc17-a3: one of six screens threw, the others rendered.
    ([_screen("/"), _screen("/teams", crashed=False), _screen("/reviews", crashed=False)], {}),
    # The check stopped before it opened every screen it meant to.
    ([_screen("/")], {"unvisited": ["/listings"], "stopped": "the run was cancelled"}),
    # The page threw because the check's own backend did not answer: nothing learned about the app.
    ([_screen("/", requests=[{"method": "GET", "url": "http://localhost:8000/x/", "error": "refused",
                              "own": True, "unreachable": True}])], {}),
])
def test_anything_short_of_every_screen_crashing_stays_a_warning(tmp_path, monkeypatch, screens, fields):
    assert _crashes(_report_with(tmp_path, monkeypatch, screens, **fields)) == []


def test_a_crash_finding_the_check_could_not_look_for_again_is_not_retired(orch):
    """A fix attempt that breaks the build, or a check that did not run, makes the finding disappear:
    that is no repair."""
    from besser.spec_driven_agent.pipeline.orchestrator import ValidationIssue

    before = [ValidationIssue("blocker", "screen crash: [frontend] every one of the 3 opened screen(s) threw")]
    for after in (["screens: not run (no time left in the run)"],
                  ["screen warning: [frontend] not checked: the time limit stopped the check after 1 screen(s)"]):
        assert orch._retired(before, [], after_issues=[_classify_issue(message) for message in after]) == [], after


def test_a_build_failure_hides_the_screens():
    """A build that fails leaves no screen to open, so an attempt that fixes the build and reveals a blank
    app is not reverted for it. Side effect: a fix run keeps an inherited build failure a blocker instead of
    labelling it as open since the previous version (``_label_seed_findings``), as it does for every finding
    that stops other checks from running."""
    from besser.spec_driven_agent.validation.issues import could_not_run, hidden_families

    hidden = hidden_families(["frontend build [frontend]: src/App.jsx: Unexpected token"])
    assert ("screens", "") in hidden
    assert could_not_run("screen crash: [frontend] every one of the 3 opened screen(s) threw", hidden)


# ------------------------------------------------------------ an app that asks for a sign-in

_BEHIND_A_SIGN_IN = """<!doctype html><title>Shop</title><body><script type="module">
const session = JSON.parse(localStorage.getItem("besser.session") ?? "null");
const send = (method, body) => fetch("http://localhost:PORT/customer/", { method, body,
  headers: { "content-type": "application/json", ...(session && { authorization: `Bearer ${session.token}` }) } });
if (!session) document.body.innerHTML = "<h1>Sign in</h1><form><input type=password><button>Sign in</button></form>";
else {
  const show = async () => { list.textContent = JSON.stringify(await (await send("GET")).json()); };
  document.body.innerHTML = '<p id="list"></p><form id="add"><input name="name"><button>Add customer</button></form>';
  add.onsubmit = async (event) => {
    event.preventDefault();
    await send("POST", JSON.stringify({ name: add.elements.name.value }));
    show();
  };
  show();
}
</script>"""


@pytest.fixture
def behind_a_sign_in(tmp_path, monkeypatch):
    """An app with BESSER's accounts, whose one page shows the data only to whoever is signed in; and its check."""
    for package in ("argon2", "limits"):
        pytest.importorskip(package)
    from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
    from besser.generators.backend import BackendGenerator

    model = DomainModel(name="Shop", types={Class(name="Customer", attributes={Property(name="name", type=StringType)})})
    BackendGenerator(model, output_dir=str(tmp_path / "backend"), accounts=True).generate()
    port = _free_port()
    (tmp_path / "frontend" / "src").mkdir(parents=True)
    (tmp_path / "frontend" / "dist").mkdir()
    (tmp_path / "frontend" / "package.json").write_text("{}", encoding="utf-8")
    (tmp_path / "frontend" / "dist" / "index.html").write_text(
        _BEHIND_A_SIGN_IN.replace("PORT", str(port)), encoding="utf-8")
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    return lambda: collect_screen_report(str(tmp_path), ["frontend"], domain_model=model)


@needs_browser
def test_the_check_signs_in_and_sees_the_data_and_the_forms(behind_a_sign_in):
    # It opened every screen signed out: of an app with a sign-in it saw that page and nothing else.
    report = behind_a_sign_in()
    assert _delivered(report["issues"]) == []
    assert [screen["route"] for screen in report["screens"]] == ["/", "/"]  # signed out, then signed in
    assert [(form["route"], form["status"], form["shown"]) for form in report["forms"]] == [("/", 200, True)]


@needs_browser
def test_a_check_that_cannot_sign_in_says_what_it_saw(behind_a_sign_in, monkeypatch):
    real = ui_probe._run_driver

    def refused(config, **kwargs):
        config["backend"]["sign_in"]["password"] = "another-password"
        return real(config, **kwargs)

    monkeypatch.setattr(ui_probe, "_run_driver", refused)
    report = behind_a_sign_in()
    [said] = [issue for issue in report["issues"] if "sign in" in issue]
    assert "not checked: the screens behind the sign-in" in said and "saw only the page to sign in on" in said
    assert _classify_issue(said).severity == "warning"
    assert user_sentence(said) == ("The screens behind the sign-in could not be checked in a browser: the check saw only "
                                   "the page to sign in on.")
    assert report["forms"] == []


@pytest.mark.parametrize("accounts, sign_in", [("ACCOUNTS = ['cash']", False), ('__tablename__ = "besser_account"', True)])
def test_only_an_app_with_bessers_accounts_is_signed_in_to(tmp_path, monkeypatch, accounts, sign_in):
    root = tmp_path / "workspace"
    shutil.copytree(FIXTURE, root)
    (root / "backend" / "accounts.py").write_text(accounts + "\n", encoding="utf-8")
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "chromium")
    monkeypatch.setattr(ui_probe, "_seed", lambda *_, **__: ({}, {}))
    configs = []
    monkeypatch.setattr(ui_probe, "_run_driver", lambda config, **_: configs.append(config) or {"not_run": "stopped here"})
    collect_screen_report(str(root), ["frontend"])
    assert bool(configs[0]["backend"]["sign_in"]) is sign_in


def test_a_finding_of_the_page_seen_signed_out_says_so():
    said = "screen warning: [frontend] route / signed out: not checked: the check could not finish this screen: closed"
    assert _classify_issue(said).severity == "warning" and "could not be checked" in user_sentence(said)
