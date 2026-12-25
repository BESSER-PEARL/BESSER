"""A generated method button against the handler of the method it calls.

Live run (new_year_resolution_tracker, 8.10.1): the model declares
``User.addProgressEntry(resolution: Resolution, entry: ProgressEntry)``. The
generated button sends the id of a selected ProgressEntry for ``entry``; the
agent's handler refused anything but a dict there, so every click was a 422
while every check passed.
"""

from pathlib import Path

import pytest

from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.method_parameters import collect_method_parameter_issues

HANDLER = '''\
from fastapi import APIRouter, Body, HTTPException

router = APIRouter()


@router.post("/user/{{user_id}}/methods/addProgressEntry/", response_model=None)
async def execute_user_addProgressEntry(
    user_id: int,
    params: dict = Body(default=None, embed=True),
):
    body = params or {{}}
{body}
    return {{"ok": True}}
'''

# As the agent wrote it: ``resolution`` takes an id or an object, ``entry`` only an object.
REFUSES_AN_ID = '''\
    resolution_ref = body.get("resolution")
    entry_data = body.get("entry")
    if resolution_ref is None or entry_data is None or not isinstance(entry_data, dict):
        raise HTTPException(status_code=422, detail="Provide 'resolution' and 'entry'")
    resolution_id = resolution_ref.get("id") if isinstance(resolution_ref, dict) else resolution_ref
    notes = entry_data.get("notes")
'''

BUTTON = '''\
import React from "react";
import { MethodButton } from "../components/MethodButton";

export default function Profile() {
  return (
    <MethodButton id="b1" endpoint="/user/{user_id}/methods/addProgressEntry/" label="Add progress" parameters={[
      {"name": "resolution", "type": "Resolution", "required": true, "inputKind": "lookup", "entity": "Resolution"},
      {"name": "entry", "type": "ProgressEntry", "required": true, "inputKind": "lookup", "entity": "ProgressEntry"}
    ]} isInstanceMethod={true} instanceSourceTableId="table-users" />
  );
}
'''


# The component as the React generator writes it.
GENERATED_METHOD_BUTTON = (Path(__file__).resolve().parents[2] / "besser" / "generators" / "react" / "templates"
                           / "src" / "components" / "MethodButton.tsx.j2").read_text(encoding="utf-8")


def _app(tmp_path, body, button=BUTTON, component=GENERATED_METHOD_BUTTON):
    routers = tmp_path / "backend" / "routers"
    routers.mkdir(parents=True)
    (routers / "user_methods.py").write_text(HANDLER.format(body=body), encoding="utf-8")
    pages = tmp_path / "frontend" / "src" / "pages"
    pages.mkdir(parents=True)
    (pages / "Profile.tsx").write_text(button, encoding="utf-8")
    if component is not None:
        components = tmp_path / "frontend" / "src" / "components"
        components.mkdir(parents=True)
        (components / "MethodButton.tsx").write_text(component, encoding="utf-8")
    return str(tmp_path)


def test_a_handler_refusing_the_id_the_button_sends_is_a_blocker(tmp_path):
    [issue] = collect_method_parameter_issues(_app(tmp_path, REFUSES_AN_ID))

    assert issue.startswith("api call: backend/routers/user_methods.py line 14: execute_user_addProgressEntry "
                            "refuses params['entry'] unless it is a dict or list")
    assert "'Add progress' in frontend/src/pages/Profile.tsx line 6 sends the id of a selected ProgressEntry" in issue
    assert _classify_issue(issue).severity == "blocker"


def test_a_value_read_as_a_mapping_on_every_call_is_reported(tmp_path):
    body = '''\
    entry = body.get("entry")
    date = entry["date"]
'''
    [issue] = collect_method_parameter_issues(_app(tmp_path, body))

    assert "reads params['entry'] as a mapping (entry['date'])" in issue


def test_the_record_of_an_abstract_class_is_sent_as_an_object(tmp_path):
    """The button sends such a record with its subclass: several can have the same id."""
    button = BUTTON.replace('"entity": "ProgressEntry"}', '"entity": "ProgressEntry", "typeField": "type"}')

    assert button != BUTTON
    assert collect_method_parameter_issues(_app(tmp_path, REFUSES_AN_ID, button=button)) == []


def test_what_the_button_can_send_is_left_alone(tmp_path):
    # The generator's own reading of a class-typed parameter, a value that may be either,
    # and a mapping use that runs only on a branch.
    body = '''\
    resolution = method_record_param(database, Resolution, Resolution.id, body.get("resolution"))
    entry = body.get("entry")
    entry_id = entry.get("id") if isinstance(entry, dict) else entry
    other = body.get("resolution")
    if user_id > 1:
        print(other["title"])
'''
    assert collect_method_parameter_issues(_app(tmp_path, body)) == []


def test_a_parameter_the_button_does_not_send_is_left_alone(tmp_path):
    button = BUTTON.replace('"name": "entry"', '"name": "note"')
    assert collect_method_parameter_issues(_app(tmp_path, REFUSES_AN_ID, button)) == []


def test_the_advice_names_what_clears_the_finding(tmp_path):
    """The advice said "or change the button and the handler together", but no change to the
    button's parameters makes the generated component send an object (review, 2026-12-02)."""
    [issue] = collect_method_parameter_issues(_app(tmp_path, REFUSES_AN_ID))

    assert "change the button" not in issue
    assert issue.endswith("Make the handler accept that value (for a lookup, load the record by the id). "
                          "The generated MethodButton sends only such values, whatever type a parameter "
                          "declares.")


def test_a_method_button_component_the_app_changed_is_not_assumed_to_send_scalars(tmp_path):
    """An app whose MethodButton sends what it parses from a JSON field got a blocker it could not
    clear: the check assumed the generated component without reading it."""
    component = GENERATED_METHOD_BUTTON.replace(
        "onChange={(e) => handleParamChange(param.name, typed(e.target.value))}",
        "onChange={(e) => handleParamChange(param.name, JSON.parse(e.target.value))}", 1)
    assert component != GENERATED_METHOD_BUTTON
    assert collect_method_parameter_issues(_app(tmp_path, REFUSES_AN_ID, component=component)) == []
    assert collect_method_parameter_issues(_app(tmp_path / "none", REFUSES_AN_ID, component=None)) == []


def test_an_earlier_branch_that_handles_the_id_is_read(tmp_path):
    """A handler that returns for the id the button sends before it reads a mapping works."""
    body = '''\
    entry = body.get("entry")
    if entry is None:
        raise HTTPException(422)
    if str(entry).isdigit():
        return {"loaded": int(entry)}
    date = entry["date"]
'''
    assert collect_method_parameter_issues(_app(tmp_path, body)) == []


def test_a_none_check_does_not_handle_the_id(tmp_path):
    body = '''\
    entry = body.get("entry")
    if entry is None:
        raise HTTPException(422)
    date = entry["date"]
'''
    [issue] = collect_method_parameter_issues(_app(tmp_path, body))
    assert "reads params['entry'] as a mapping (entry['date'])" in issue


@pytest.mark.parametrize("body", [
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except (TypeError, KeyError):
        entry_id = entry
''',
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry.get("id")
    except AttributeError:
        entry_id = entry
''',
])
def test_a_mapping_read_whose_error_the_handler_catches_is_left_alone(tmp_path, body):
    """The id the button sends raises TypeError or AttributeError there, and the handler catches it."""
    assert collect_method_parameter_issues(_app(tmp_path, body)) == []


def test_a_mapping_read_in_a_try_that_catches_another_error_is_reported(tmp_path):
    body = '''\
    entry = body.get("entry")
    try:
        date = entry["date"]
    except ValueError:
        date = None
'''
    [issue] = collect_method_parameter_issues(_app(tmp_path, body))
    assert "reads params['entry'] as a mapping (entry['date'])" in issue


def _wrapped(body):
    """``body`` inside a try whose handlers re-raise: the call still fails as the body does."""
    indented = "".join(f"    {line}" if line.strip() else line for line in body.splitlines(keepends=True))
    return f'''\
    try:
{indented}    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
'''


@pytest.mark.parametrize("body, reason", [
    ('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except (TypeError, KeyError):
        raise HTTPException(status_code=422, detail="entry must be an object")
''', "reads params['entry'] as a mapping (entry['id'])"),
    (_wrapped(REFUSES_AN_ID), "refuses params['entry'] unless it is a dict or list"),
    ('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError as exc:
        if exc.args:
            print(exc)
        raise HTTPException(status_code=422, detail="entry must be an object")
''', "reads params['entry'] as a mapping (entry['id'])"),
    ('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        if entry is None:
            raise HTTPException(status_code=422, detail="entry is required")
        else:
            raise HTTPException(status_code=422, detail="entry must be an object")
''', "reads params['entry'] as a mapping (entry['id'])"),
    ('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        raise HTTPException(status_code=422, detail="entry must be an object")
    finally:
        print("done")
''', "reads params['entry'] as a mapping (entry['id'])"),
    (_wrapped('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        raise HTTPException(status_code=422, detail="entry must be an object")
'''), "reads params['entry'] as a mapping (entry['id'])"),
])
def test_a_handler_that_catches_the_error_and_raises_on_every_path_is_reported(tmp_path, body, reason):
    """The id the button sends still ends in an error response on every call."""
    [issue] = collect_method_parameter_issues(_app(tmp_path, body))
    assert reason in issue


@pytest.mark.parametrize("body", [
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        if entry is None:
            raise HTTPException(status_code=422, detail="entry is required")
        entry_id = entry
''',
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        if not str(entry).isdigit():
            raise HTTPException(status_code=422, detail="entry must be an id")
        return {"ok": True, "entry": entry}
''',
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        entry_id = entry
    finally:
        print("done")
''',
    _wrapped('''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except TypeError:
        entry_id = entry
'''),
    '''\
    entry = body.get("entry")
    try:
        try:
            entry_id = entry["id"]
        except TypeError:
            raise HTTPException(status_code=422, detail="entry must be an object")
    except Exception:
        entry_id = None
''',
    '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    except (TypeError, KeyError):
        return {"error": "entry must be an object"}
''',
])
def test_a_handler_with_a_path_that_does_not_raise_is_left_alone(tmp_path, body):
    """Some path through the handler that catches the scalar's error ends without raising: a branch that
    raises only for some values, a recovery inside a re-raising wrapper or under a ``finally``, an outer
    handler that recovers the inner one's error, or a returned value (statically not told from a result)."""
    assert collect_method_parameter_issues(_app(tmp_path, body)) == []


def test_a_mapping_read_in_a_try_with_only_a_finally_is_reported(tmp_path):
    body = '''\
    entry = body.get("entry")
    try:
        entry_id = entry["id"]
    finally:
        print("done")
'''
    [issue] = collect_method_parameter_issues(_app(tmp_path, body))
    assert "reads params['entry'] as a mapping (entry['id'])" in issue
