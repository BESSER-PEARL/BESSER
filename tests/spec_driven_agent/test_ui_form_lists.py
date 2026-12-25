"""The form check (``test_ui_form_check.py``): whether the page shows the record that a form saved."""

from __future__ import annotations

import pytest

from tests.spec_driven_agent.test_ui_screen_check import _free_port, needs_browser
from tests.spec_driven_agent.ui_form_page import _CREATE, _about, _create_page, _not_checked, _safety_app

_LIVE = """const live = new WebSocket("ws://" + %s + "/live");
live.onmessage = (event) => { document.querySelector("#rows").textContent = event.data; };"""


@needs_browser
def test_a_list_that_a_websocket_keeps_up_to_date_has_no_finding(tmp_path, monkeypatch):
    pytest.importorskip("websockets")
    port = _free_port()
    page = _create_page(after="null", extra=_LIVE % f'"localhost:{port}"')
    report, _ = _safety_app(tmp_path, page, monkeypatch, [port])
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_list_whose_websocket_cannot_connect_is_told_as_not_checked(tmp_path, monkeypatch):
    # The web app's own server does not forward it.
    report, audit = _safety_app(tmp_path, _create_page(after="null", extra=_LIVE % "location.host"), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_page_that_fails_after_a_save_does_not_make_the_save_fail(tmp_path, monkeypatch):
    port = _free_port()
    form = _CREATE.replace("<form>", f'<form method="post" action="http://localhost:{port}/answers/303">')
    report, audit = _safety_app(tmp_path, f'<h1>Books</h1>{form}<script>fetch("/book/")</script>', monkeypatch, [port])
    assert ("GET", "/answers/500", 500) in [(r["method"], r["path"], r["status"]) for r in audit]
    assert _about(report, "/") == []


@needs_browser
@pytest.mark.parametrize("after, extra", [
    ("(document.body.innerHTML = '<h1>Books</h1><p>Thank you</p>')", ""),
    ("null", "setInterval(load, 5000);"),
    ("null", 'new WebSocket("ws://localhost:PORT/closes").onmessage = load;')],
    ids=["another view", "refreshes itself", "closed WebSocket"])
def test_a_list_the_page_can_show_later_is_told_as_not_checked(tmp_path, monkeypatch, after, extra):
    if "WebSocket" in extra:
        pytest.importorskip("websockets")
    port = _free_port()
    page = _create_page(after=after, extra=extra.replace("PORT", str(port))).replace(
        '<div id="rows">', '<h2>All books</h2><div id="rows">')
    report, audit = _safety_app(tmp_path, page, monkeypatch, [port])
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_list_that_a_timer_of_the_save_refreshes_has_no_finding(tmp_path, monkeypatch):
    report, _ = _safety_app(tmp_path, _create_page(after="setTimeout(load, 4000)"), monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)


_MESSAGE = """(() => { const box = document.body.appendChild(document.createElement("div"));
  box.innerHTML = "Saved <button>Done</button>"; %s })()"""


@needs_browser
def test_a_stale_list_with_a_message_that_closes_itself_is_still_a_warning(tmp_path, monkeypatch):
    page = _create_page(after=_MESSAGE % "setTimeout(() => box.remove(), 3000);")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert "did not show it until it was loaded again" in issue


@needs_browser
def test_a_list_that_waits_for_the_message_to_be_closed_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _create_page(after=_MESSAGE % "box.lastChild.onclick = () => { box.remove(); load(); };")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


# A box over the page, without a role, that a button opens.
_DIALOG = """<button id="open" onclick="box.hidden = false">Add book</button>
<div id="box" hidden style="%s">""" + _CREATE + """<button onclick="box.hidden = true; load()">Close</button></div>"""


@needs_browser
@pytest.mark.parametrize("style, after, told", [
    ("position: fixed; top: 0", "null", False), ("position: fixed; top: 0", "(box.hidden = true)", True),
    ("", "null", True)], ids=["open dialog", "closed dialog", "opened in the page"])
def test_a_list_behind_a_dialog_is_judged_once_the_dialog_is_closed(tmp_path, monkeypatch, style, after, told):
    report, audit = _safety_app(tmp_path, _create_page(form=_DIALOG % style, after=after), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert ["did not show it until it was loaded again" in issue for issue in _about(report, "/")] == [True] * told
    assert _not_checked(report) != told


@needs_browser
def test_a_list_that_loads_slowly_has_no_finding(tmp_path, monkeypatch):
    after = "new Promise(done => setTimeout(done, 900)).then(() => fetch('/slow')).then(load)"
    report, _ = _safety_app(tmp_path, _create_page(after=after), monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)
