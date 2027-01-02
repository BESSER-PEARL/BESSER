"""The form check (``test_ui_form_check.py``): which buttons and forms of a screen it presses and fills in."""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.validation.issues import _classify_issue
from tests.spec_driven_agent.test_ui_screen_check import needs_browser
from tests.spec_driven_agent.ui_form_page import _CREATE, _SLOTS, _about, _create_page, _not_checked, _safety_app


@needs_browser
def test_only_clear_create_controls_are_exercised(tmp_path, monkeypatch):
    page = '''<h1>Books</h1>
<form role="search"><input name="search"><button>Search</button></form>
<form><input type="email"><input type="password"><button>Login</button></form>
<form><input name="filter"><button>Apply filter</button></form>
<form id="searchForm"><input name="q"><button>New results</button></form>
<form><input name="title"><button>OK</button></form>
<button id="delete">Delete book</button><button id="unknown">Continue</button>
<form id="create"><input name="title" required><input name="pages" type="number" required>
<button type="button" id="remove">Delete existing</button><button>Create book</button></form>
<div id="rows"></div><script>
const list = document.querySelector('#rows');
async function load() { list.textContent = JSON.stringify(await fetch('/book/').then(r => r.json())); }
load();
for (const form of document.forms) form.onsubmit = e => { e.preventDefault(); fetch('/touched'); fetch('/touched', {method:'POST'}); };
for (const id of ['delete', 'remove', 'unknown']) document.getElementById(id).onclick = () => { fetch('/touched'); fetch('/book/1', {method:'DELETE'}); };
document.querySelector('#create').onsubmit = async e => {
 e.preventDefault(); const f = e.target;
 await fetch('/book/', {method:'POST', headers:{'Content-Type':'application/json'},
 body:JSON.stringify({title:f.elements.title.value, pages:Number(f.elements.pages.value)})}); await load();
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(r['method'], r['path']) for r in audit if r['method'] != 'GET'] == [('POST', '/book/')]
    assert not [r for r in audit if r['path'] == '/touched']
    assert all(any(row['title'] == 'Existing book' for row in r['rows']) for r in audit)
    assert len(report['forms']) == 1 and report['forms'][0]['shown'] is True
    assert _not_checked(report)
    assert not report['candidates']


@needs_browser
def test_a_plus_sign_and_other_buttons_leave_a_create_form_clear(tmp_path, monkeypatch):
    form = _CREATE.replace("Create book", "+ Add book") + "<button>Refresh</button><button>Delete book</button>"
    report, audit = _safety_app(tmp_path, _create_page(form=form), monkeypatch)
    assert [(r["method"], r["path"]) for r in audit if r["method"] != "GET"] == [("POST", "/book/")]
    assert report["forms"][0]["shown"] is True and not _not_checked(report)


@needs_browser
def test_a_create_label_never_overrides_a_destructive_submit(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form aria-label="Create book"><input name="title">
<button>Delete book</button></form><script>
fetch('/book/'); document.querySelector('form').onsubmit = e => {
 e.preventDefault(); fetch('/touched'); fetch('/book/1', {method:'DELETE'});
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r['path'] == '/touched' or r['method'] != 'GET']
    assert report['forms'] == []
    assert _not_checked(report)


@needs_browser
def test_a_missing_field_does_not_trigger_unclear_or_destructive_buttons(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form><input name="title" required>
<button type="button">Delete book</button><button type="button">Help</button><button>Create book</button>
<p role="alert"></p>
</form><script>
fetch('/book/'); document.querySelector('form').onsubmit = e => {
 e.preventDefault(); fetch('/book/', {method:'POST', headers:{'Content-Type':'application/json'},
 body:JSON.stringify({title:e.target.elements.title.value})});
};
for (const b of document.querySelectorAll('button[type=button]')) b.onclick = () => {
 fetch('/touched'); fetch('/book/1', {method:'DELETE'});
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r['path'] == '/touched' or r['method'] == 'DELETE']
    assert {(r['method'], r['path'], r['status']) for r in audit if r['method'] != 'GET'} == {('POST', '/book/', 422)}
    (issue,) = _about(report, '/')
    assert "request has no 'pages'" in issue
    assert _classify_issue(issue).severity == 'warning'
    assert not _not_checked(report)


_WAITS = _CREATE.replace("<button>", "<button disabled>")
_ENABLES = """document.forms[0].oninput = () => {
  document.querySelector("form button").disabled = !document.forms[0].checkValidity(); };"""


@needs_browser
@pytest.mark.parametrize("endpoint, after, told", [
    ("/answers/500", "load()", "POST /answers/500 answered 500"),
    ("/book/", "null", "did not show it until it was loaded again")], ids=["refused", "stale"])
def test_a_form_whose_button_waits_for_its_fields_is_tried(tmp_path, monkeypatch, endpoint, after, told):
    page = _create_page(endpoint, after=after, form=_WAITS, extra=_ENABLES)
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert told in issue and _classify_issue(issue).severity == "warning"
    assert not _not_checked(report)


@needs_browser
def test_a_form_whose_button_stays_disabled_is_told_as_not_checked(tmp_path, monkeypatch):
    report, audit = _safety_app(tmp_path, _create_page(form=_WAITS), monkeypatch)
    assert not [r for r in audit if r["method"] != "GET"]
    assert report["forms"] == [] and _not_checked(report)


@needs_browser
@pytest.mark.parametrize("control", [
    "<nav><button>New book</button></nav>", "<ul><li><button>Add book</button></li></ul>",
    "<table><tr><td><button>Add book</button></td></tr></table>", "<button disabled>New book</button>",
    "<form><button type=button>New book</button></form>"], ids=["nav", "list", "table", "disabled", "form"])
def test_a_create_button_that_is_not_pressed_is_told_as_not_checked(tmp_path, monkeypatch, control):
    page = f"""<h1>Books</h1>{control}<script>fetch("/book/");
document.querySelector("button").onclick = () => fetch("/touched", {{method: "POST"}});</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert _not_checked(report)


@needs_browser
def test_a_button_is_not_pressed_beside_a_create_form(tmp_path, monkeypatch):
    # The form it opens stands above the one that was there.
    page = _SLOTS % ('<button id="author">New author</button>', """show(below, "Create book", "/book/");
author.onclick = () => show(above, "Create author", "/answers/500");""")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(form["form_id"], form["path"], form["shown"]) for form in report["forms"]] == [("visible:0", "/book/", True)]
    assert len([r for r in audit if r["method"] == "POST"]) == 1
    assert _not_checked(report)


@needs_browser
def test_a_form_that_was_open_before_the_press_is_not_the_buttons(tmp_path, monkeypatch):
    # The page keeps the first button's form open on the next visit; the second button's form cannot save.
    page = _SLOTS % ('<button id="author">New author</button><button id="editor">New editor</button>', """
author.onclick = () => { localStorage.kept = 1; show(above, "Create author", "/book/"); };
if (localStorage.kept) author.onclick();
editor.onclick = () => show(below, "Create editor", "/answers/500");""")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(form["form_id"], form["path"]) for form in report["forms"]] == [("0:0", "/book/")]
    assert len([r for r in audit if r["method"] == "POST"]) == 1
    assert _not_checked(report)


@needs_browser
@pytest.mark.parametrize("hide", ["", "below.hidden = true;"], ids=["above it", "in its place"])
def test_a_refused_form_whose_button_opens_another_form_is_still_a_warning(tmp_path, monkeypatch, hide):
    page = _SLOTS % ("", """
show(below, "Create book", "/answers/500", '<button type="button" id="author">New author</button>');
author.onclick = () => { show(above, "Create author", "/book/"); %s };""" % hide)
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert {r["path"] for r in audit if r["method"] == "POST"} == {"/answers/500"}
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
@pytest.mark.parametrize("button, pressed", [
    ('<button id="author" title="Shortcut: N">New author</button>', True),
    ('<button id="author" aria-label="Open the author form">New author</button>', True),
    ('<button id="author"><span class="material-icons">add</span>New author</button>', True),
    ('<button id="author"><span class="material-icons">event</span> New author</button>', True),
    ('<button id="author"><svg><title>Plus</title></svg>New author</button>', True),
    ('<button id="author"><svg width="9" height="9"><title>New author</title></svg></button>', True),
    ('<button id="author"><span class="material-icons">library_add</span>new author</button>', True),
    ('<button id="author"><span class="material-icons">edit_note</span>New author</button>', False),
    ('<button id="author" title="Search first">New author</button>', False),
], ids=["title", "aria-label", "icon", "icon and space", "svg title", "only an svg title", "icon and lowercase text",
        "icon that says edit", "title that says search"])
def test_what_comes_before_a_buttons_text_does_not_hide_it(tmp_path, monkeypatch, button, pressed):
    page = _SLOTS % (button, 'author.onclick = () => show(below, "Create author", "/answers/500");')
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert bool([r for r in audit if r["path"] == "/answers/500"]) == pressed == bool(_about(report, "/"))
    assert _not_checked(report) != pressed


@needs_browser
def test_a_submit_button_with_a_tooltip_is_tried(tmp_path, monkeypatch):
    form = _CREATE.replace("<button>", '<button title="Ctrl+Enter">')
    report, _ = _safety_app(tmp_path, _create_page(form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]
    assert not _not_checked(report)


@needs_browser
def test_a_submit_button_outside_its_form_is_not_one_left_out(tmp_path, monkeypatch):
    form = '<form id="new"><input name="title" required></form><button form="new">Create book</button>'
    report, _ = _safety_app(tmp_path, _create_page(body="{title: f.elements.title.value, pages: 1}", form=form),
                            monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert not _not_checked(report)


@needs_browser
def test_a_plural_label_is_no_create_label(tmp_path, monkeypatch):
    page = """<h1>Books</h1><form id="filters"><input name="genre"><button>Add</button></form>
<button>Add filters</button><script>fetch("/book/");
const touch = (event) => { event.preventDefault(); fetch("/touched"); };
document.forms[0].onsubmit = touch; document.querySelectorAll("button")[1].onclick = touch;</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert report["forms"] == []


@needs_browser
def test_text_a_form_already_holds_is_kept(tmp_path, monkeypatch):
    form = '<form><input name="title" required><input name="currency" value="EUR"><button>Create book</button></form>'
    body = '{title: f.elements.currency.value === "EUR" ? f.elements.title.value : null, pages: 1}'
    report, _ = _safety_app(tmp_path, _create_page(body=body, form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]


@needs_browser
def test_a_page_without_a_form_that_polls_adds_no_note(tmp_path, monkeypatch):
    page = '<h1>Books</h1><button>Refresh</button><script>setInterval(() => fetch("/book/"), 200)</script>'
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert any("did not settle" in issue for issue in report["issues"])
    assert not _not_checked(report)


@needs_browser
def test_a_word_before_a_capital_letter_is_no_icon(tmp_path, monkeypatch):
    page = """<h1>Trips</h1><button>visit New York</button><script>fetch("/book/");
document.querySelector("button").onclick = () => fetch("/touched");</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert not _not_checked(report)


# Every saved record adds a card with a control of its own above "New member", which fails for every user.
_CARDS = """<h1>Studio</h1><div id="project"></div><div id="cards"></div><div id="member"></div><script>
const control = (label) => INLINE ? `<form><input name="title" required><button>${label}</button></form>`
  : `<div><button type="button">${label}</button></div>`;
const url = (label) => label === "New member" ? "/answers/500" : "/book/";
const load = async () => { cards.innerHTML = (await fetch("/book/").then(r => r.json())).map((book) =>
  `<section><p>${book.title}</p>${control("Add task")}</section>`).join(""); };
project.innerHTML = control("New project"); member.innerHTML = control("New member"); load();
onclick = ({ target }) => { if (target.type === "button") target.parentNode.innerHTML =
  `<form data-of="${target.innerText}"><input name="title" required><button>Create it</button></form>`; };
onsubmit = async (event) => { event.preventDefault(); const form = event.target;
  await fetch(url(form.dataset.of || form.innerText.trim()), {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({title: form.elements.title.value, pages: 1})}); load(); };</script>"""


@needs_browser
@pytest.mark.parametrize("inline", ["true", "false"], ids=["forms", "buttons"])
def test_a_saved_record_that_adds_forms_does_not_hide_the_next_one(tmp_path, monkeypatch, inline):
    report, _ = _safety_app(tmp_path, _CARDS.replace("INLINE", inline), monkeypatch)
    assert [form["path"] for form in report["forms"]] == ["/book/", "/book/", "/answers/500"]
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
def test_the_same_form_on_every_row_is_tried_once(tmp_path, monkeypatch):
    rows = '<form><input name="text" required><button disabled>Add comment</button></form>' * 5
    page = _create_page("/answers/500").replace("<h1>Books</h1>", "<h1>Books</h1>" + rows).replace(
        'document.querySelector("form")', "document.forms[5]")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert any("POST /answers/500 answered 500" in issue for issue in _about(report, "/"))
    assert _not_checked(report)
