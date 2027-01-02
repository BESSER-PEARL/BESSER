"""The form check (``test_ui_form_check.py``): when a refused form is a warning, and when it is not judged."""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.validation.issues import _classify_issue
from tests.spec_driven_agent.test_ui_screen_check import needs_browser
from tests.spec_driven_agent.ui_form_page import (
    _ALL, _BOOK, _CREATE, _TITLE, _about, _create_page, _fields, _not_checked, _safety_app,
)


@needs_browser
@pytest.mark.parametrize("endpoint, body, status", [
    ("/answers/500", _BOOK, 500), ("/no/such/route", _BOOK, 404),
    ("/bug/attribute", _BOOK, 500), ("/bug/key", _BOOK, 500), ("/bug/argument", _BOOK, 500), ("/bug/column", _BOOK, 500),
    ("/book/", '{title: f.elements.title.value, pages: "many"}', 422),
    ("/book/", "{title: null, pages: 1}", 422)])
def test_a_refused_create_form_is_a_warning_with_the_status(tmp_path, monkeypatch, endpoint, body, status):
    report, _ = _safety_app(tmp_path, _create_page(endpoint, body), monkeypatch)
    (issue,) = _about(report, "/")
    assert f"the create form may be unable to save: with the fields the check could fill in, POST {endpoint} " \
           f"answered {status}" in issue
    assert _classify_issue(issue).severity == "warning"
    assert not report["candidates"] and not _not_checked(report)


@needs_browser
@pytest.mark.parametrize("page", [
    _create_page("/answers/500", after="f.remove()"),
    f'''<h1>Books</h1>{_CREATE.replace("<form>", '<form method="post" action="/answers/500">')}
<script>fetch("/book/")</script>'''], ids=["closes", "loads a page"])
def test_a_refused_form_that_is_gone_afterwards_is_still_a_warning(tmp_path, monkeypatch, page):
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
@pytest.mark.parametrize("endpoint", [
    "/answers/400?detail=Relationship already exists", "/answers/400?detail=At least 10 characters required",
    "/answers/400?detail=At least 2 pages required", "/answers/401", "/answers/403", "/answers/404?detail=Coupon not found",
    "/answers/400?detail=At least one item is required", "/novel/", "/room/", "/caught",
    "/answers/503", "/raises?message=UNIQUE constraint failed: book.title", "/raises?message=OPENAI_API_KEY is not set",
    "/raises?message=FOREIGN KEY constraint failed", "/bug/setting", "/bug/service", "/bug/sqlite"])
def test_a_refusal_that_the_values_or_the_setup_can_cause_is_told_as_not_checked(tmp_path, monkeypatch, endpoint):
    report, _ = _safety_app(tmp_path, _create_page(endpoint), monkeypatch)
    assert _about(report, "/") == [] and report["forms"] == []
    assert _not_checked(report)


@needs_browser
@pytest.mark.parametrize("endpoint, form, body, extra", [
    ("/visit/", _fields(_TITLE, "<p>Color</p><button type=button>Red</button>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, '<input name="search">'), "{title: f.elements.title.value}",
     """document.forms[0].elements.search.oninput = () => rows.insertAdjacentHTML("afterend", "<div>Red</div>");
document.forms[0].elements.search.placeholder = "Search a color";"""),
    ("/visit/", _fields(_TITLE, "<button type=button onclick=\"fetch('/touched')\">Continue</button>"), _ALL, ""),
    ("/task/", _fields(_TITLE), _ALL,
     """rows.insertAdjacentHTML("beforebegin", '<select aria-label="Project"><option value="">All</option></select>');"""),
    ("/task/", _fields(_TITLE, label="Add task"), "{title: f.elements.title.value, project_id: window.project}",
     """rows.insertAdjacentHTML("beforebegin", '<h2>Projects</h2><p onclick="project = 1">Website</p>');"""),
    ("/note/", _fields(_TITLE), "{title: f.elements.title.value, owner_id: localStorage.user}", ""),
    ("/visit/", _fields(_TITLE, "<p>Color</p><div>Red</div>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<div><p>Color</p><div>Red</div></div><div><input placeholder=Pages></div>"),
     _ALL, ""),
    ("/visit/", _fields(_TITLE, "<canvas></canvas>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<color-picker>Red</color-picker>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<p>How was it?</p><button type=button aria-label='1 star'>*</button>"), _ALL, ""),
], ids=["picker", "suggestions", "later step", "choice beside the form", "card beside the form", "signed-in user",
        "plain element", "plain element before a field", "canvas", "custom element", "stars in other words"])
def test_a_field_the_check_cannot_give_is_told_as_not_checked(tmp_path, monkeypatch, endpoint, form, body, extra):
    report, audit = _safety_app(tmp_path, _create_page(endpoint, body, form=form, extra=extra), monkeypatch)
    assert {r["status"] for r in audit if r["path"] == endpoint} == {422}
    assert not [r for r in audit if r["path"] == "/touched"]
    assert _about(report, "/") == [] and _not_checked(report)
