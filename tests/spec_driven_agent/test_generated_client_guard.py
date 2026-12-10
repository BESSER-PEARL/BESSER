"""The generated API client (src/api/generated/) is the generator's: the agent does not edit it.

library_loans, 2026-12-08, run C2: the planner asked to "extend the generated frontend API client",
and the agent added ``reservationApi.cancel`` to client.ts with modify_file, although the prompt said
never to edit it. An edit there conflicts with the next model change, which then left the file to
the agent with every later change. The write tools now refuse it with a pointer to ``apiRequest``,
and a regeneration writes the generator's version over an edit that conflicts.
"""
import json

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.regeneration import regenerate
from besser.spec_driven_agent.state.generator_output import load_generator_output
from tests.spec_driven_agent.test_regenerate_web_app import BASE, CHANGED, CLIENT, GENERATOR, STAYS, _build, _domain

pytest.importorskip("pygit2")

PAGE = "web_app/frontend/src/pages/Guest.tsx"
CREATE = '    apiRequest<T.Guest>("POST", `/guest/`, { body }),\n'
# The recorded shape: a route added to the generated client by hand, next to a generated function.
CANCEL = ('    apiRequest<T.Guest>("POST", `/guest/`, { body: { ...body, status: "active" } }),\n'
          "  /** POST /guest/{guest_id}/cancel/ */\n"
          "  cancel: (guest_id: number): Promise<T.Guest> =>\n"
          '    apiRequest<T.Guest>("POST", `/guest/${guest_id}/cancel/`),\n')


@pytest.fixture
def executor(tmp_path):
    workspace = tmp_path / "app"
    workspace.mkdir()
    domain = _build(workspace)
    executor = ToolExecutor(str(workspace), domain_model=domain)
    executor._generator_files.update(p.relative_to(workspace).as_posix()
                                     for p in (workspace / "web_app").rglob("*") if p.is_file())
    return executor, workspace


@pytest.mark.parametrize("tool, args", [
    ("modify_file", {"old_text": CREATE, "new_text": CANCEL}),
    ("write_file", {"content": "export const x = 1;\n"}),
    ("delete_file", {}),
    ("replace_file_lines", {"read_id": "r1", "start_line": 1, "end_line": 1, "new_text": "x\n"}),
])
def test_the_write_tools_refuse_the_generated_client(executor, tool, args):
    tools, workspace = executor
    before = (workspace / CLIENT).read_bytes()

    reply = json.loads(tools.execute(tool, {"path": CLIENT, **args}))

    assert "apiRequest" in reply.get("error", ""), reply
    assert (workspace / CLIENT).read_bytes() == before


def test_a_page_and_a_new_module_beside_the_client_stay_editable(executor):
    tools, workspace = executor
    reply = json.loads(tools.execute("write_file", {
        "path": "web_app/frontend/src/api/guestExtras.ts",
        "content": 'import { apiRequest } from "./generated/client";\n'
                   'export const cancelGuest = (id: number) => apiRequest("POST", `/guest/${id}/cancel/`);\n'}))

    assert "error" not in reply, reply


def test_a_conflicting_edit_of_the_client_takes_the_generators_version(tmp_path):
    workspace = tmp_path / "app"
    workspace.mkdir()
    base = _build(workspace)
    client = workspace / CLIENT
    text = client.read_text(encoding="utf-8")
    assert text.count(CREATE) == 1
    client.write_text(text.replace(CREATE, CANCEL), encoding="utf-8")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _build(fresh, CHANGED, STAYS)

    regeneration, reason = regenerate(str(workspace), GENERATOR, _domain(), None, (), base, "Front Desk")

    assert regeneration is not None, reason
    assert client.read_bytes() == (fresh / CLIENT).read_bytes()
    assert all(update.path != CLIENT for update in regeneration.to_update)
    assert CLIENT not in load_generator_output(str(workspace), "web_app").pending
    dropped = next(update for update in regeneration.overwritten if update.path == CLIENT)
    assert "  cancel: (guest_id: number): Promise<T.Guest> =>" in dropped.removed
    assert CREATE.rstrip("\n") not in dropped.removed  # the generator's own line is not reported as lost
    note = regeneration.note()
    assert "apiRequest" in note and "cancel: (guest_id: number)" in note


def test_without_a_stored_output_a_hand_edited_client_is_replaced_too(tmp_path):
    from besser.spec_driven_agent.state.generator_output import GENERATOR_OUTPUT_FILENAME

    workspace = tmp_path / "app"
    workspace.mkdir()
    base = _build(workspace, BASE)
    (workspace / GENERATOR_OUTPUT_FILENAME).unlink()
    client = workspace / CLIENT
    client.write_text(client.read_text(encoding="utf-8").replace(CREATE, CANCEL), encoding="utf-8")

    regeneration, reason = regenerate(str(workspace), GENERATOR, _domain(), None, (), base, "Front Desk")

    assert regeneration is not None and regeneration.method == "attribution", reason
    assert all(update.path != CLIENT for update in regeneration.to_update)
    assert "cancel:" not in client.read_text(encoding="utf-8")
    assert any(update.path == CLIENT for update in regeneration.overwritten)


def test_the_planner_is_told_not_to_target_the_generated_client():
    """C2's task 9 read "Extend the generated frontend API client with reservation ... calls"."""
    from besser.spec_driven_agent.planning.gap_analyzer import _SYSTEM_PROMPT

    assert "Never target the generated API client (src/api/generated/)" in _SYSTEM_PROMPT
