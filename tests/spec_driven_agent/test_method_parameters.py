"""A generated method button against the handler of the method it calls.

Live run (new_year_resolution_tracker, 8.10.1): the model declares
``User.addProgressEntry(resolution: Resolution, entry: ProgressEntry)``. The
generated button sends the id of a selected ProgressEntry for ``entry``; the
agent's handler refused anything but a dict there, so every click was a 422
while every check passed.
"""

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


def _app(tmp_path, body, button=BUTTON):
    routers = tmp_path / "backend" / "routers"
    routers.mkdir(parents=True)
    (routers / "user_methods.py").write_text(HANDLER.format(body=body), encoding="utf-8")
    pages = tmp_path / "frontend" / "src" / "pages"
    pages.mkdir(parents=True)
    (pages / "Profile.tsx").write_text(button, encoding="utf-8")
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
