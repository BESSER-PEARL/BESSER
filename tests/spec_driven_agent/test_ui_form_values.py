"""The form check (``test_ui_form_check.py``): what it fills in, and how it reads what the form then sends."""

from __future__ import annotations

import pytest

from tests.spec_driven_agent.test_ui_screen_check import needs_browser
from tests.spec_driven_agent.ui_form_page import (
    _ALL, _BOOK, _CREATE, _SLOTS, _TITLE, _about, _create_page, _fields, _not_checked, _safety_app,
)


@needs_browser
def test_a_refused_form_with_a_field_the_check_cannot_fill_is_told_as_not_checked(tmp_path, monkeypatch):
    form = _CREATE.replace("<button>", '<input name="due" readonly><button>')
    report, _ = _safety_app(tmp_path, _create_page("/answers/400", form=form), monkeypatch)
    assert _about(report, "/") == []
    assert _not_checked(report)


@needs_browser
def test_a_form_that_saves_only_other_values_has_no_finding(tmp_path, monkeypatch):
    # Text where the backend wants digits, and a number an existing record has.
    report, audit = _safety_app(tmp_path, _create_page("/code/"), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [409, 201]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_post_the_screen_sends_by_itself_is_not_the_forms(tmp_path, monkeypatch):
    # While loading, on a timer that ends during the submit, and while a field is typed in.
    extra = """post("/answers/500", {}); setTimeout(() => post("/answers/500", {}), 700);
document.querySelector("input").oninput = () => setTimeout(() => post("/answers/500", {}), 150);"""
    report, audit = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch)
    assert [r for r in audit if r["path"] == "/answers/500"]
    assert [(form["path"], form["status"], form["shown"]) for form in report["forms"]] == [("/book/", 201, True)]
    assert not [issue for issue in report["issues"] if "create form" in issue]


@needs_browser
def test_a_form_that_sends_nothing_is_told_as_not_checked(tmp_path, monkeypatch):
    extra = """document.querySelector("form").onsubmit = e => { e.preventDefault(); };
setTimeout(() => post("/answers/500", {}), 700);"""
    report, _ = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch)
    assert not [issue for issue in report["issues"] if "may be unable to save" in issue]
    assert report["forms"] == [] and _not_checked(report)


@needs_browser
def test_a_form_that_saves_its_parts_first_has_no_finding(tmp_path, monkeypatch):
    form = """<form><input name="title" required><span id="parts"></span>
<button type="button" id="add">Add writer</button><button>Create novel</button></form>"""
    extra = """add.onclick = () => parts.insertAdjacentHTML("beforeend", '<input class="writer" required>');
document.forms[0].onsubmit = async e => { e.preventDefault(); const f = e.target, writers = [];
  for (const writer of f.querySelectorAll(".writer")) { await post("/book/", {title: writer.value, pages: 2}); writers.push(1); }
  if ((await post("/novel/", {title: f.elements.title.value, writers})).ok) await load(); };"""
    report, audit = _safety_app(tmp_path, _create_page(form=form, extra=extra), monkeypatch)
    assert [(r["path"], r["status"]) for r in audit if r["method"] == "POST"] == [
        ("/novel/", 400), ("/book/", 201), ("/novel/", 201)]
    assert [(form["path"], form["status"], form["shown"]) for form in report["forms"]] == [("/novel/", 201, True)]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_form_that_saved_although_a_part_was_refused_is_told_as_not_checked(tmp_path, monkeypatch):
    # Without a part the save is a 500; with one it is saved, and the part itself is a duplicate.
    form = """<form><input name="title" required><span id="parts"></span>
<button type="button" id="add">Add writer</button><button>Create novel</button></form>"""
    extra = """add.onclick = () => parts.insertAdjacentHTML("beforeend", '<input class="writer" required>');
document.forms[0].onsubmit = async e => { e.preventDefault(); const f = e.target, parts = f.querySelectorAll(".writer");
  for (const part of parts) await post("/answers/409", {name: part.value});
  await post("/bug/parts", {title: f.elements.title.value, writers: parts.length ? [1] : undefined}); };"""
    report, audit = _safety_app(tmp_path, _create_page(form=form, extra=extra), monkeypatch)
    assert ("/bug/parts", 200) in [(r["path"], r["status"]) for r in audit]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_part_that_another_form_adds_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _SLOTS % ("", """
show(below, "Create novel", "/novel/", '<button type="button" id="writer">Add writer</button>');
writer.onclick = () => show(above, "Create writer", "/book/");""")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
@pytest.mark.parametrize("kind, first, second", [
    ("date", "start", "end"), ("date", "end", "start"), ("datetime-local", "start", "end"), ("time", "start", "end"),
    ("month", "start", "end"), ("week", "start", "end"), ('date" min="2029-12-24', "start", "end")],
    ids=["date", "end first", "datetime", "time", "month", "week", "date with a minimum"])
def test_a_form_that_asks_for_a_later_end_is_saved(tmp_path, monkeypatch, kind, first, second):
    form = _fields(_TITLE, *(f'<input type="{kind}" name="{name}" required>' for name in (first, second)))
    report, _ = _safety_app(tmp_path, _create_page("/trip/", _ALL, form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
@pytest.mark.parametrize("field", [
    '<label>Color<input></label>', "<div><label>Color</label><input></div>", "<p>Color</p><input>",
    "<div><label>Color</label><div><input></div></div>", "<div><input><label>Color</label></div>"],
    ids=["around", "before", "paragraph", "before its box", "after"])
def test_a_field_the_form_shows_and_does_not_send_is_a_warning(tmp_path, monkeypatch, field):
    form = _fields(_TITLE, field, "<button type=button>Close</button>")
    body = "{title: f.elements.title.value, colour: f.elements[1].value}"
    report, _ = _safety_app(tmp_path, _create_page("/visit/", body, form=form), monkeypatch)
    (issue,) = _about(report, "/")
    assert "request has no 'color'" in issue


# The backend sends a POST without the last slash on to the route with it (307, the POST is repeated).
@needs_browser
@pytest.mark.parametrize("body, status", [(_BOOK, 201), ("{title: f.elements.title.value}", 422)])
def test_a_save_that_is_sent_on_is_judged_by_its_last_answer(tmp_path, monkeypatch, body, status):
    report, audit = _safety_app(tmp_path, _create_page("/book", body), monkeypatch)
    assert ("/book", 307) in [(r["path"], r["status"]) for r in audit if r["method"] == "POST"]
    assert [form["status"] for form in report["forms"]] == [status]
    assert bool(_about(report, "/")) == (status == 422)


def _choice(name, *values):
    return f'<select name="{name}" required><option value="">Choose</option>' + "".join(
        f'<option value="{value}">No. {value}</option>' for value in values) + "</select>"


@needs_browser
@pytest.mark.parametrize("values, saved", [((1,), []), ((1, 2), [201])], ids=["one pair", "another pair"])
def test_a_pair_of_records_that_exists_already_is_no_warning(tmp_path, monkeypatch, values, saved):
    form = _fields(_choice("student", *values), _choice("course", *values), label="Add enrolment")
    report, _ = _safety_app(tmp_path, _create_page("/enrolment/", _ALL, form=form), monkeypatch)
    assert [form["status"] for form in report["forms"]] == saved
    assert _about(report, "/") == [] and _not_checked(report) != bool(saved)


# As above, where the backend takes any body and fails on the missing field itself.
@needs_browser
@pytest.mark.parametrize("kind", ["key", "column"])
def test_a_500_about_a_field_that_unused_stars_can_give_is_told_as_not_checked(tmp_path, monkeypatch, kind):
    form = _CREATE.replace("<button>", "<p>How was it?</p><button type=button aria-label='1 star'>*</button><button>")
    report, _ = _safety_app(tmp_path, _create_page(f"/bug/{kind}", form=form), monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)


# The backend reads the text by hand, and what the check typed is not what it can read: a 500.
@needs_browser
@pytest.mark.parametrize("how", ["date", "choice", "parts", "record"])
def test_a_500_that_the_typed_text_can_cause_is_told_as_not_checked(tmp_path, monkeypatch, how):
    form = _fields(_TITLE, '<label>Text<input name="text" required></label>')
    report, audit = _safety_app(tmp_path, _create_page(f"/parse/{how}", _ALL, form=form), monkeypatch)
    assert len([r for r in audit if r["path"] == f"/parse/{how}"]) in (0, 2)  # the audit has no line for one that raised
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_form_that_saved_on_the_second_try_is_no_warning(tmp_path, monkeypatch):
    # Letters get a 500; digits are saved, on a page that shows them with its next refresh.
    form = _fields(_TITLE, '<input name="text" required>')
    page = _create_page("/parse/number", _ALL, form=form, after="null", extra="setInterval(load, 5000);")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [r["status"] for r in audit if r["path"] == "/parse/number"][-1] == 201
    assert _about(report, "/") == [] and _not_checked(report)


# The page says nothing when it cannot read the date a user typed, and sends none.
@needs_browser
@pytest.mark.parametrize("field, date", [
    ('placeholder="DD/MM/YYYY"', "undefined"), ('aria-label="Due date"', "undefined"), ("", "null")],
    ids=["format not sent", "date not sent", "sent as null"])
def test_a_date_typed_as_text_is_told_as_not_checked(tmp_path, monkeypatch, field, date):
    form = _fields(_TITLE, f'<label>Due<input name="due" required {field}></label>')
    body = f"{{title: f.elements.title.value, due: {date}}}"
    report, audit = _safety_app(tmp_path, _create_page("/loan/", body, form=form), monkeypatch)
    assert {r["status"] for r in audit if r["path"] == "/loan/"} == {422}
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_form_tried_after_the_backend_stopped_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _SLOTS % ("", 'show(above, "Create author", "/stops"); show(below, "Create book", "/book/");')
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)
