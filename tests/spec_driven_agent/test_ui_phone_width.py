"""The screen check also looks at each page it opened in a phone's window.

In a stored run (a library app, December 2026) every page was 148 to 211 px wider than a 390 px screen:
two menu entries and the Edit and Delete buttons lay outside it, and the run said nothing. The finding is
a warning, and only about controls: a wide table in a box of its own that scrolls is how it should be.
"""

import shutil
import socket

import pytest

from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.test_prompt_fits_any_target import API, WEB, _create, _system

needs_browser = pytest.mark.skipif(ui_probe.find_browser() is None or shutil.which("node") is None,
                                   reason="needs Node.js and a Chromium-family browser")

_MENU = ('<nav style="display:flex">' + "".join(
    f'<a href="{path}" style="flex:none;width:130px">{name}</a>'
    for name, path in (("Home", "/"), ("Books", "/books"), ("Members", "/boxed"), ("Loans", "/drawer"))) + "</nav>")
_TABLE = ('<table><tr><td><div style="width:420px">A long title</div></td>'
          "<td><button>Edit</button><button>Delete</button></td></tr></table>")
_FITS = '<p>Fits</p><button>Save</button>'
# A menu a script redraws a moment after the window became narrow.
_REDRAWN = (f'<div id="menu">{_MENU}</div><script>addEventListener("resize", () => setTimeout(() => '
            '{ document.getElementById("menu").innerHTML = "<button>Menu</button>"; }, 250));</script>')
_DRAWER = _FITS + ('<aside style="position:fixed;top:0;right:0;width:200px;transform:translateX(100%)">'
                   "<button>Close</button></aside>")
_SLIDES = _FITS + ('<div style="overflow:hidden"><div style="display:flex;transform:translateX(0)">' + "".join(
    f'<div style="flex:none;width:100%"><button>Slide {number}</button></div>' for number in (1, 2)) + "</div></div>")


def _app(root, pages: dict[str, str]):
    """A built frontend showing ``pages`` (route -> HTML), with no backend."""
    dist, src = root / "frontend" / "dist", root / "frontend" / "src"
    dist.mkdir(parents=True)
    src.mkdir()
    sections = "".join(f'<template data-route="{route}">{html}</template>' for route, html in pages.items())
    (dist / "index.html").write_text(
        f'<!doctype html><body>{sections}<div id="root"></div><script>'
        "const page = document.querySelector(`template[data-route='${location.pathname}']`);"
        'document.getElementById("root").append(document.createRange().createContextualFragment(page.innerHTML));'
        "</script></body>", encoding="utf-8")
    (src / "App.jsx").write_text("<Routes>" + "".join(
        f'<Route path="{route}" element={{<p />}} />' for route in pages) + "</Routes>", encoding="utf-8")
    return root


def _report(root, monkeypatch) -> dict:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    report = ui_probe.collect_screen_report(str(root), ["frontend"])
    assert report["screens"], report["issues"]
    return report


def _findings(root, monkeypatch) -> list[str]:
    return [issue for issue in _report(root, monkeypatch)["issues"] if ui_probe.OFF_PHONE in issue]


@needs_browser
def test_controls_outside_a_phones_window_are_named_with_their_pages(tmp_path, monkeypatch):
    fixed = _MENU.replace("display:flex", "display:flex;position:fixed;left:0;right:0")
    pages = {"/": _MENU, "/books": fixed + _TABLE, "/fits": _FITS}

    found = _findings(_app(tmp_path, pages), monkeypatch)

    assert len(found) == 1, "one finding for the app: a menu every page has is one defect"
    assert "'Loans' on /, /books;" in found[0]
    assert "'Edit', 'Delete' on /books" in found[0]
    assert "Books'" not in found[0] and "/fits" not in found[0] and "Save" not in found[0]
    assert _classify_issue(found[0]).severity == "warning"


@needs_browser
def test_a_page_area_that_scrolls_or_cuts_off_does_not_hide_the_defect(tmp_path, monkeypatch):
    pages = {"/": f'<main style="overflow-y:auto"><h1>Books</h1>{_TABLE}</main>',
             "/cut": f'<div style="overflow-x:hidden">{_TABLE}</div>'}

    [finding] = _findings(_app(tmp_path, pages), monkeypatch)

    assert "'Edit', 'Delete' on every page (2)" in finding


@needs_browser
def test_a_page_a_phone_can_use_is_not_reported(tmp_path, monkeypatch):
    pages = {"/": _FITS, "/boxed": f'<div style="overflow-x:auto">{_TABLE}</div>', "/drawer": _DRAWER,
             "/slides": _SLIDES, "/redrawn": _REDRAWN, "/text": '<div style="width:600px">A wide picture, and no control</div>'}

    assert _findings(_app(tmp_path, pages), monkeypatch) == []


_PANEL = '<aside style="position:absolute;top:0;width:300px;{}"><button>Close</button></aside>'


@needs_browser
@pytest.mark.parametrize("page", [
    "<style>body{overflow-x:hidden}</style>" + _FITS + _PANEL.format("right:-300px"),
    "<style>html{overflow-x:clip}</style>" + _FITS + _PANEL.format("right:0;transform:translateX(100%)"),
    f'{_FITS}<div style="overflow:hidden;display:flex"><div style="flex:none;width:100%">Page</div>'
    '<div aria-hidden="true" inert style="flex:none;width:300px"><button>Close</button></div></div>',
    f'{_FITS}<ul><li style="position:relative;width:300px">More<ul style="position:absolute;left:100%;top:0;opacity:0">'
    "<li><button>Close</button></li></ul></li></ul>",
], ids=["beside-the-page", "moved-off-the-page", "inert", "submenu-not-opened"])
def test_a_closed_menu_is_not_reported_but_a_defect_on_its_page_is(tmp_path, monkeypatch, page):
    [finding] = _findings(_app(tmp_path, {"/": page, "/books": page + _TABLE}), monkeypatch)

    assert "'Edit', 'Delete' on /books" in finding and "Close" not in finding


@needs_browser
def test_the_phone_look_leaves_nothing_for_the_next_page(tmp_path, monkeypatch):
    stores = _FITS + '<script>addEventListener("resize", () => localStorage.setItem("nav", "narrow"))</script>'
    reads = _FITS + '<script>if (localStorage.getItem("nav")) throw new Error("still narrow")</script>'

    issues = _report(_app(tmp_path, {"/": stores, "/books": reads}), monkeypatch)["issues"]

    assert not [issue for issue in issues if "still narrow" in issue]


@needs_browser
@pytest.mark.parametrize("on_resize", ['alert("too small")', "for (const from = Date.now(); Date.now() - from < 20000;);"],
                         ids=["dialog", "hangs"])
def test_a_page_that_does_not_answer_at_that_width_is_said_and_not_waited_for(tmp_path, monkeypatch, on_resize):
    page = _FITS + f'<script>addEventListener("resize", () => {{ {on_resize} }})</script>'

    report = _report(_app(tmp_path, {"/": page, "/books": _TABLE}), monkeypatch)

    [unread] = [issue for issue in report["issues"] if "as narrow as a phone's" in issue]
    assert "route /" in unread and ui_probe.COVERAGE in unread and _classify_issue(unread).severity == "warning"
    assert [issue for issue in report["issues"] if ui_probe.OFF_PHONE in issue and "/books" in issue]
    assert report["screens"][0]["seconds"] < 6


def test_a_menu_on_every_page_is_said_once():
    routes = ui_probe._Routes(["/"], [("^/books/?$", "src/pages/Books.jsx")], False, None, False)
    screens = [{"route": route, "phone": {"wider": wider, "controls": controls}} for route, wider, controls in (
        ("/", 148, ["Members", "Loans"]), ("/books", 211, ["Members", "Loans", "Edit"]),
        ("/loans", 148, ["Members", "Loans"]))]

    [finding] = ui_probe._phone_findings("[frontend]", routes, "frontend", screens)

    assert "up to 211 px wider" in finding
    assert "'Members', 'Loans' on every page (3); 'Edit' on /books (frontend/src/pages/Books.jsx)" in finding
    assert ui_probe._phone_findings("[frontend]", routes, "frontend", [{"route": "/", "phone": None}]) == []
    assert user_sentence(finding) == (
        "On a phone, some controls are outside the screen: 'Members', 'Loans' on every page (3); 'Edit' on /books.")


@pytest.mark.parametrize("answer, told", [
    ({**WEB, "generator": "generate_fastapi_backend"}, True), ({**WEB, "unsupported_stack": "Vue"}, True),
    ({**API, "unsupported_stack": "Go"}, False),
    ({"target_kind": "other", "target_description": "Android app", "has_user_interface": True,
      "unsupported_stack": "Kotlin"}, False)])
def test_only_a_run_that_writes_web_screens_is_told_about_phones(tmp_path, answer, told):
    assert ("It fits a\n      phone too" in _system(_create(tmp_path, answer))) is told
