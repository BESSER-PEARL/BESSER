"""Every offered tool is classified, and each class gets the handling it needs.

What a tool does to the workspace is spread over hand-kept name sets: the
orchestrator's ``_serial_key`` and ``_WRITE_TOOLS``, ``_WRITE_TOOLS_ON_RECORD``,
``_READONLY_TOOLS``, ``_EDIT_TOOLS``, the executor's file-tool guard, the
``needed_for`` argument in ``agent/tools.py`` and the trace model's write set. A tool added the
documented "three edits" way (schema, requirements, handler) reached none of them:
its serial key was ``id:``, so it could run in parallel with a ``modify_file`` on
the same path (last writer wins), and its writes were not on record.

This test classifies every offered tool itself (after grok-build's
``unclassified_path_tools`` audit, Apache-2.0). A tool with a top-level ``path``
argument writes that path unless it is a declared path reader. ``test_api`` is
classified as state-mutating here: it retains scenarios and reruns them. Its place in
``_READONLY_TOOLS`` only means it is not loop-counted, which this test leaves alone.
"""

import json
import threading

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.generators.registry import agent_tools
from besser.spec_driven_agent.agent import tools as agent_tools_module
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline import constants
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state import trace_model

# Read one path; its serial key is path-derived only when the batch writes that path.
PATH_READERS = {"read_file": "reads the file; ordered only against writes to it in the same batch"}
# Read the whole workspace; a barrier between the writes on either side of them.
WORKSPACE_READERS = {
    "list_files": "lists the workspace",
    "search_in_files": "searches the workspace",
}
READ_ONLY = {"read_model": "looks up the domain model held in memory"}
# Change run state other than a workspace path: they run alone, after the batch.
STATE_MUTATING = {
    "test_api": "retains valid scenarios and reruns them after code changes",
    "validate_app": "records accepted citations and serves a cached result",
    "task_list": "changes the run's checklist",
}
# Write the workspace, but not one path named by an argument. Exempt from the
# path-derived serial key and from the LLM's write record, with the reason.
EXEMPT_WRITERS = {
    "run_command": "any path: serial key 'shell', a barrier around writes; its writes are the command's, "
                   "not an edit on record",
    "add_component": "writes the generator's files for a component: runs alone like a generator (_GENERATOR_NAMES)",
}
EXEMPT_WRITERS.update({
    tool.name: "replaces whole generated files: runs alone in model order (_GENERATOR_NAMES); "
               "its files are attributed to the generator, not recorded as LLM writes"
    for tool in agent_tools()
})

# Sets that must name every path writer.
WRITE_SETS = {
    "_WRITE_TOOLS_ON_RECORD": lambda: constants._WRITE_TOOLS_ON_RECORD,
    "LLMOrchestrator._WRITE_TOOLS": lambda: LLMOrchestrator._WRITE_TOOLS,
    "agent.tools needed_for": lambda: {
        name for name, tool in _offered().items() if "needed_for" in tool["input_schema"].get("properties", {})},
    "trace_model._WRITE_TOOLS": lambda: trace_model._WRITE_TOOLS,
}

_PATH = "app/models.py"


class _MockClient:
    model = "mock"

    def __init__(self):
        self.usage = UsageTracker("mock")

    def chat(self, **kwargs):
        return {"stop_reason": "end_turn", "content": []}


class _Block:
    type = "tool_use"

    def __init__(self, bid, name, tool_input):
        self.id = bid
        self.name = name
        self.input = tool_input


@pytest.fixture
def orch(tmp_path):
    user = Class(name="User")
    user.attributes = {Property(name="id", type=PrimitiveDataType("int"), is_id=True)}
    return LLMOrchestrator(llm_client=_MockClient(), domain_model=DomainModel(name="M", types={user}),
                           output_dir=str(tmp_path))


def _offered() -> dict[str, dict]:
    """Every tool a run can be offered (``get_tools_for`` only filters this list)."""
    return {tool["name"]: tool for tool in agent_tools_module.get_all_tools_including_generators()}


def _takes_path(tool: dict) -> bool:
    return "path" in (tool.get("input_schema") or {}).get("properties", {})


def _path_writers() -> set[str]:
    return {
        name for name, tool in _offered().items()
        if _takes_path(tool) and name not in PATH_READERS and name not in WORKSPACE_READERS
    }


def _classification_problems(orch) -> list[str]:
    """Each way an offered tool escapes the handling its class needs."""
    offered = _offered()
    classified = (PATH_READERS.keys() | WORKSPACE_READERS.keys() | READ_ONLY.keys()
                  | STATE_MUTATING.keys() | EXEMPT_WRITERS.keys())
    writers = _path_writers()
    problems = [f"{name}: unclassified" for name in sorted(offered.keys() - classified - writers)]
    problems += [f"{name}: classified but takes no path" for name in sorted(PATH_READERS)
                 if name in offered and not _takes_path(offered[name])]
    problems += [f"{name}: takes a path but is classified {category}" for name in sorted(writers)
                 for category, table in (("workspace reader", WORKSPACE_READERS), ("read-only", READ_ONLY),
                                         ("state-mutating", STATE_MUTATING), ("exempt", EXEMPT_WRITERS))
                 if name in table]
    for name in sorted(writers):
        key = orch._serial_key(_Block("w", name, {"path": _PATH}))
        if key != orch._serial_key(_Block("m", "modify_file", {"path": _PATH})) or not key.startswith("path:"):
            problems.append(f"{name}: serial key {key!r} is not derived from its path")
        problems += [f"{name}: missing from {label}" for label, names in WRITE_SETS.items() if name not in names()]
        # A path writer is loop-counted (loop detection itself is not changed here).
        if name in constants._READONLY_TOOLS:
            problems.append(f"{name}: in _READONLY_TOOLS, so its writes are not loop-counted")
    problems += [f"{name}: in _EDIT_TOOLS but not a path writer" for name in sorted(constants._EDIT_TOOLS - writers)]
    problems += [f"{name}: in _EDIT_STREAK_TOOLS but takes no path"
                 for name in sorted(constants._EDIT_STREAK_TOOLS - writers - PATH_READERS.keys())]
    for name in sorted(EXEMPT_WRITERS):
        key = orch._serial_key(_Block("x", name, {}))
        expected = "shell" if name in agent_tools_module._SHELL_TOOLS else None
        if expected and key != expected:
            problems.append(f"{name}: serial key {key!r}, expected {expected!r}")
        if expected is None and name not in LLMOrchestrator._GENERATOR_NAMES:
            problems.append(f"{name}: exempt as a generator but not in _GENERATOR_NAMES")
    return problems


def test_every_offered_tool_is_classified_and_handled(orch):
    assert _classification_problems(orch) == []


def test_test_api_is_state_mutating_not_read_only():
    # 'Read-only' in _READONLY_TOOLS means 'not loop-counted'; test_api stays there.
    assert "test_api" in STATE_MUTATING
    assert "test_api" not in READ_ONLY | WORKSPACE_READERS | PATH_READERS
    assert "test_api" in constants._READONLY_TOOLS


@pytest.mark.parametrize("name", sorted(STATE_MUTATING))
def test_a_state_mutating_tool_runs_alone_after_the_batch(orch, name):
    """It must not race an in-flight edit or another call of the batch."""
    order, lock = [], threading.Lock()

    def run_one(block, turn):
        with lock:
            order.append(block.name)
        return {"type": "tool_result", "tool_use_id": block.id, "content": "{}"}

    orch._run_one_tool = run_one
    blocks = [_Block("a", "write_file", {"path": "a.py"}), _Block("s", name, {}),
              _Block("b", "modify_file", {"path": "b.py"})]
    results = orch._run_tool_blocks(blocks, 0)

    assert [r["tool_use_id"] for r in results] == ["a", "s", "b"]
    assert order[-1] == name and sorted(order[:-1]) == ["modify_file", "write_file"]


@pytest.mark.parametrize("name", sorted(_path_writers()))
def test_a_path_writer_cannot_touch_a_run_record(tmp_path, name):
    """The executor's file-tool guard (run records, edit scope, path lock) covers every path writer."""
    schema = _offered()[name]["input_schema"]
    args = {key: (1 if spec.get("type") == "integer" else "x") for key, spec in schema["properties"].items()
            if key in schema.get("required", ())}
    args["path"] = ".besser_checkpoint.json"
    (tmp_path / ".besser_checkpoint.json").write_text("{}", encoding="utf-8")

    result = json.loads(ToolExecutor(workspace=str(tmp_path)).execute(name, args))

    assert "run record" in str(result.get("error", "")), result
    assert (tmp_path / ".besser_checkpoint.json").read_text(encoding="utf-8") == "{}"


# ---------------------------------------------------------------------------
# The audit catches a tool added the documented way and nowhere else.
# ---------------------------------------------------------------------------

_DUMMY = {
    "name": "patch_file",
    "description": "Apply a patch to one file.",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
                     "required": ["path", "patch"]},
}


def _patch_file(executor, args):
    target = executor._safe_path(args["path"])
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(args.get("patch", ""))
    return {"success": True}


@pytest.fixture
def dummy_path_writer(monkeypatch):
    """A path-writing tool added to the tool list and the handler table only."""
    monkeypatch.setattr(agent_tools_module, "FILE_TOOLS", [*agent_tools_module.FILE_TOOLS, _DUMMY])
    monkeypatch.setitem(ToolExecutor._handlers, "patch_file", _patch_file)


def test_a_path_writer_added_to_the_tool_list_only_fails_the_audit(orch, dummy_path_writer):
    problems = _classification_problems(orch)

    assert "patch_file: serial key 'id:w' is not derived from its path" in problems
    assert "patch_file: missing from _WRITE_TOOLS_ON_RECORD" in problems


def test_a_path_writer_added_to_the_tool_list_only_escapes_the_run_record_guard(tmp_path, dummy_path_writer):
    with pytest.raises(AssertionError):
        test_a_path_writer_cannot_touch_a_run_record(tmp_path, "patch_file")
