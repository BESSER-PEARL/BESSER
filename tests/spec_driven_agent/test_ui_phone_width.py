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


def _findings(root, monkeypatch) -> list[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    report = ui_probe.collect_screen_report(str(root), ["frontend"])
    assert report["screens"], report["issues"]
    return [issue for issue in report["issues"] if ui_probe.OFF_PHONE in issue]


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
