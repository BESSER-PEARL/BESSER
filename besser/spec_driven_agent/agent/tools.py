"""
Tool definitions for the LLM-augmented generator.

Six categories:
1. **Generator tools** — BESSER's built-in code generators
2. **File tools** — read, write, modify, search files in the workspace
3. **Model tools** — look up the run's domain model
4. **Frontend tools** — add a library component to the generated web app
5. **Execution tools** — run commands, install deps, test code
6. **Validation tools** — check the application, test its API, keep the checklist
"""

import json
import re
from typing import Any

from besser.generators.react.used_files import component_names
from besser.generators.registry import agent_tools


# ======================================================================
# Generator tools
# ======================================================================

# Declared in besser.generators.registry, with the web editor's generators.
GENERATOR_TOOLS: list[dict[str, Any]] = [tool.schema() for tool in agent_tools()]


# ======================================================================
# File tools
# ======================================================================

# The edit-recovery ladder, in the order ToolExecutor._note_edit_outcome applies
# it. Rule 2 and the Phase 3 fix prompt quote the ladder; rewrite_step quotes its
# top rung. One wording, so no voice names a different next step.
REWRITE_ACTION = ("call read_file on the WHOLE file (no offset/limit), then write_file the "
                  "complete file back with your change applied")
EDIT_RECOVERY_LADDER = ("When a refused edit returns a located_range, call replace_file_lines with "
                        "its read_id instead of quoting old_text again; after two refused edits on "
                        f"one file, {REWRITE_ACTION}.")
# A designed page is never written over (see design_system.py); stated after the ladder.
DESIGNED_PAGE_EXCEPTION = "A designed page is the exception: replace_file_lines on the block instead."

# The write tools' argument for a file outside a fix attempt's files. Offered only
# while an attempt's edits are limited (``with_scope_widening``), not on every turn.
_NEEDED_FOR = {"type": "string", "description": (
    "Only when this fix attempt refused the file as outside its files: the listed "
    "blocker the file is needed to fix. Omit it otherwise.")}
_SCOPED_WRITE_TOOLS = frozenset({"write_file", "modify_file", "replace_file_lines", "delete_file"})


def with_scope_widening(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``tools`` with ``needed_for`` on the write tools, for a fix attempt whose edits are
    limited to its files."""
    widened = []
    for tool in tools:
        if tool.get("name") in _SCOPED_WRITE_TOOLS:
            schema = tool["input_schema"]
            tool = {**tool, "input_schema": {
                **schema, "properties": {**schema["properties"], "needed_for": _NEEDED_FOR}}}
        widened.append(tool)
    return widened

FILE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": (
            "List workspace files as '<path> <size in bytes>' lines (optionally scoped by "
            "subdirectory path and/or glob pattern); dependencies, virtualenvs and build "
            "output are skipped, and past 300 files the rest are counted."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional relative subdirectory within the workspace.",
                },
                "glob": {
                    "type": "string",
                    "description": "Optional fnmatch pattern (e.g. '*.tsx' or 'routers/*.py').",
                },
            },
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a workspace file; without offset and limit, the whole file (a Python or "
            "TS/JS file over 16,000 chars: an outline of its declarations with line spans, and "
            "its first 60 lines). Every line "
            "comes back as 'N| code' with N its 1-based line number (quote the code without "
            "the prefix). offset is a 0-based skip: offset=50, limit=30 shows lines 51-80. "
            "The first line names the lines shown and their read_id for replace_file_lines, "
            "e.g. [app.py lines 51-80 of 200, read_id 3:7]."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path within the workspace"},
                "offset": {
                    "type": "integer",
                    "description": "Lines to SKIP before the first displayed line (0-based). Default: 0",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max lines to read. Default: all remaining lines",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Create a new file, or replace an existing file's whole content. An existing "
            "file must be in this conversation in full (read or written) and unchanged since. Refused, the file "
            "unchanged, when a parseable file would no longer parse or import, or when "
            "a rewrite of a file this run did not create (generated and over 200 lines; "
            "in a modify run, over 15 lines) drops its code: over 40% of its lines, a "
            "top-level declaration or class member, a route or registration, or code left as "
            "a placeholder. For a small change to a large file, modify_file is cheaper."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path within the workspace"},
                "content": {"type": "string", "description": "Full file content"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "modify_file",
        "description": (
            "Replace old_text with new_text in an existing file, or apply an ordered list "
            "of {old_text, new_text} edits atomically in one call. Each old_text must match "
            "exactly one place (indentation included) unless replace_all; keep it short, the "
            "lines that change plus enough neighbours to be unique — batch changes to one "
            "file in edits or send one call per change site in the same turn. Calls on "
            "different files run in parallel. A miss changes nothing and returns the nearest "
            "lines (did_you_mean) or the span it located (located_range, with a read_id for "
            "replace_file_lines). already_applied / possible_replay: duplicate edit refused. "
            "An edit that would leave a parseable file unparseable or unimportable is refused; "
            "new code spanning 90% or more of a file is held to write_file's rewrite rule."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "edits": {
                    "type": "array",
                    "description": "Ordered list of {old_text, new_text} hunks applied atomically.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                        },
                        "required": ["old_text", "new_text"],
                    },
                },
                "replace_all": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Replace every exact occurrence. Leave false for normal edits; "
                        "true only when all matches intentionally need the same change."
                    ),
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "replace_file_lines",
        "description": (
            "Replace lines start_line..end_line (1-based, inclusive) of a file with new_text, "
            "without quoting them. read_id comes from a read_file or a located_range that "
            "showed those lines; once the file changes it is stale and refused, so read again "
            "before another range edit on the same file. new_text is the complete literal "
            "replacement (empty deletes the lines; to insert, include the anchor line). "
            "Refused, the file unchanged, for unseen lines, abbreviated code, or a replacement "
            "that breaks the file's syntax or import; new code spanning 90% or more of a file "
            "is held to write_file's rewrite rule."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path within the workspace"},
                "read_id": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                "new_text": {"type": "string"},
            },
            "required": ["path", "read_id", "start_line", "end_line", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_in_files",
        "description": (
            "Search workspace files (or a scoped path) for a case-insensitive regex (an invalid "
            "regex is searched as literal text). In 'content' mode (default), returns up to 50 "
            "matches as {file, line, text} (with before/after when context_lines > 0), each "
            "line clipped to 200 chars, with truncated=true when the cap is hit. Use "
            "output_mode='files_with_matches' for matching paths or 'count' for per-file "
            "counts. node_modules, .git, venv/.venv, __pycache__, dist, build and lock files "
            "are skipped."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "file_glob": {
                    "type": "string",
                    "description": "Optional filename glob, matched against the file NAME only (e.g. '*.py', '*.tsx'); a pattern containing '/' is refused.",
                    "default": "*",
                },
                "path": {
                    "type": "string",
                    "description": "Optional relative subdirectory or single file within the workspace.",
                },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "default": 0,
                    "description": "Lines of context (0..5) before and after each match in content mode.",
                },
                "output_mode": {
                    "type": "string",
                    "enum": ["content", "files_with_matches", "count"],
                    "default": "content",
                    "description": "Result mode: content (matching lines), files_with_matches (paths), or count (per-file counts).",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "delete_file",
        "description": (
            "Delete one regular file (not a directory), by its path relative to the "
            "workspace root. The result lists imports of a top-level module the delete "
            "removed (still_imported). To change a generated file, edit it instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
        },
    },
]


# ======================================================================
# Model tools
# ======================================================================

MODEL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_model",
        "description": (
            "Look up the domain model. No name: every class, enumeration and association. A "
            "class name: its typed attributes, methods, parents, inherited members, association "
            "ends (role, multiplicity, navigability, composition), generalizations and OCL "
            "constraints. An enumeration: its literals. Unknown names get the closest ones."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "additionalProperties": False,
        },
    },
]

# ======================================================================
# Frontend tools
# ======================================================================

FRONTEND_TOOLS: list[dict[str, Any]] = [
    {
        "name": "add_component",
        "description": (
            "Add a component of BESSER's React library to the generated web app, which has only those its pages use: "
            "the component, the files it imports, its styles and its npm packages. Prefer it to writing a similar "
            "component yourself. The components: " + ", ".join(component_names()) + "."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
]

# ======================================================================
# Execution tools — the key differentiator from a simple code writer
# ======================================================================

EXECUTION_TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_command",
        "description": (
            "Run a shell command and return stdout + stderr, to test, lint and build. "
            "dist/, build/ and target/ are not delivered: copy a finished file the user asked for "
            "to deliverables/, and serve it from there. Each command starts in the workspace root, "
            "or in working_dir: a "
            "`cd` lasts for its own command only. One shell session serves the whole run: "
            "exported variables (`export X=1`, `source .venv/bin/activate`) carry over, and a "
            "background process (`python app.py > app.log 2>&1 &`) keeps running, so curl "
            "in the next command can test a server; what it prints later is discarded, so "
            "redirect it to a file. A command "
            "still running at its 120-second timeout (or its `timeout`) is killed with "
            "everything it started; the session and earlier background processes survive, so "
            "start servers in the background. After a note that the session was restarted or a "
            "one-off sandbox was used, earlier background processes are gone. For "
            "commands joined with ';', a note says when exit_code is the last one's and an "
            "earlier one failed. Destructive or exfiltrating commands are refused. Output is "
            "cut at ~15k chars; full_output_path then holds all of it. A runtime that is not "
            "installed gives success=false, missing_command=true: the check failed, not "
            "passed. git is not installed and the workspace is not a git repository. Several "
            "calls in one turn run in the order given."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_dir": {
                    "type": "string",
                    "description": "Directory for this command, relative to the workspace root. "
                                   "Default: the workspace root.",
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        "Seconds before this command is killed: max 600, and never past "
                        "the run's remaining time. Raise it only for a command known to be "
                        "slow (a long build: cargo build, gradle; a first npm or pip install: "
                        "300)."
                    ),
                },
            },
            "required": ["command"],
        },
    },
]

# ======================================================================
# Validation tools
# ======================================================================

# One drop or blocked entry: drop says why the user did not ask for the item,
# blocked what remains unresolved and why.
_TASK_REASON = {"type": "object", "required": ["id", "reason"],
                "properties": {"id": {"type": "integer"}, "reason": {"type": "string"}}}

VALIDATION_TOOLS: list[dict[str, Any]] = [
    {
        "name": "test_api",
        "description": (
            "Exercise a real generated FastAPI workflow in an isolated copy with a fresh SQLite "
            "database: up to 20 requests, state shared within this call only. Later JSON values, "
            "paths, header values and expected_fields values, also inside lists, can use earlier "
            "responses as {{n.path}}, e.g. {{0.room.id}}; a list item is a path part, e.g. "
            "{{2.items.0.id}}. For a protected API, register and log in within the scenario and "
            "send the token on each later request, e.g. headers={\"Authorization\": "
            "\"Bearer {{1.access_token}}\"} when request 1 logged in (use the token field the "
            "login response really has). Allowed headers: Authorization, Accept, Content-Type, "
            "Accept-Language, If-Match, If-None-Match, Idempotency-Key and X-* such as X-API-Key; "
            "response cookies are kept for the scenario; credential values are redacted from "
            "results. A body is json, or form (urlencoded) and/or files (multipart, text "
            "content). No expected_status means 2xx; assert business results with expected_fields "
            "(dotted JSON path -> value). "
            "Test happy paths AND invalid input/state transitions from the original specification. "
            "Valid scenarios (at most 10) are kept and rerun after code changes; failures block "
            "completion. Give each workflow a scenario_id; to fix a mistaken payload or assertion, "
            "resubmit the whole scenario under that ID with correction_reason (a correction that "
            "leaves out a request which passed is refused: give unrelated checks their own "
            "scenario_id). Never weaken the specification to make broken code pass. Derive "
            "expected values from the original specification, not the current implementation. "
            "Inspect failed tests before changing either code or expectations. action: "
            "'run' (default; with only scenario_id it replays the saved scenario), 'list' (kept "
            "scenarios; in an edit run the previous version's too), 'get' (a scenario's requests, "
            "expectations and last report, without executing it), 'retire' (with scenario_id and "
            "correction_reason, drops a scenario another one replaced; reported as retired). "
            "No shell or external URLs. Passing proves only the submitted scenario, not every "
            "requirement."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["run", "list", "get", "retire"]},
                "scenario_id": {"type": "string", "description": "Stable workflow name (max 80 characters)"},
                "correction_reason": {"type": "string", "description": "Required when changing or retiring a saved scenario; explain why the previous test was wrong or what replaced it"},
                "backend": {"type": "string", "description": "Optional relative generated backend directory"},
                "requests": {
                    "type": "array", "minItems": 1, "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                            "path": {"type": "string", "description": "Local API path beginning with /"},
                            "json": {},
                            "form": {"type": "object", "additionalProperties": True},
                            "files": {"type": "object", "additionalProperties": {
                                "type": "object", "required": ["filename", "content"],
                                "properties": {"filename": {"type": "string"}, "content": {"type": "string"},
                                               "content_type": {"type": "string"}},
                                "additionalProperties": False}},
                            "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                            "expected_status": {"anyOf": [{"type": "integer"}, {"type": "array", "items": {"type": "integer"}}]},
                            "expected_fields": {"type": "object", "additionalProperties": True},
                        },
                        "required": ["method", "path"], "additionalProperties": False,
                    },
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_app",
        "description": (
            "Run the checks that decide the run, except the requirements judgment. tsc and "
            "the build need installed dependencies, the screen check a browser; a check that "
            "did not run is listed. "
            "No arbitrary shell commands or package installation. Call after a coherent "
            "code change, not again without one: ending your turn runs it too. Fix the "
            "returned blockers, then rerun. "
            "A passing result covers these checks only, not all business requirements. "
            "citations: the whole line a 'requirement unverified' blocker asks you to cite."
        ),
        "input_schema": {"type": "object", "properties": {"citations": {"type": "array", "items": {
            "type": "object", "required": ["requirement", "path", "line"],
            "properties": {"requirement": {"type": "integer"}, "path": {"type": "string"},
                           "line": {"type": "string"}}}}}},
    },
    {
        "name": "task_list",
        "description": (
            "Your checklist for this run. Every field is optional and one call may combine "
            "them: done marks items complete, add appends items for work no listed item covers, drop closes an "
            "item the user did not ask for, blocked records required work you cannot finish. "
            "A call with no fields lists every item. Every result lists the open items. The "
            "run does not finish while items are open. An item with a machine check closes "
            "by itself once the check passes, and done on it is refused while it fails; any "
            "other item closes when you mark it done."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "done": {"type": "array", "items": {"type": "integer"}},
                "add": {"type": "array", "items": {"type": "string"}},
                "drop": {"type": "array", "items": _TASK_REASON},
                "blocked": {"type": "array", "items": _TASK_REASON},
            },
        },
    },
]


def get_all_tools_including_generators() -> list[dict[str, Any]]:
    """Return ALL tools (including generators) — for no-generator mode."""
    return (
        GENERATOR_TOOLS
        + FILE_TOOLS
        + MODEL_TOOLS
        + FRONTEND_TOOLS
        + EXECUTION_TOOLS
        + VALIDATION_TOOLS
    )


# Which tool names require which model. Kept here so ``get_tools_for``
# below can filter without re-parsing descriptions at runtime. Every
# entry in GENERATOR_TOOLS should appear here; failure modes are loud
# (``assert`` below catches drift in tests).
_TOOL_MODEL_REQUIREMENTS: dict[str, frozenset[str]] = {
    # Generators: from their registry entry
    **{tool.name: tool.requires for tool in agent_tools()},
    "read_model": frozenset({"domain"}),
    "add_component": frozenset({"domain", "gui"}),
}


def get_available_generator_names(
    has_domain_model: bool = True,
    has_gui_model: bool = False,
    has_agent_model: bool = False,
    has_state_machines: bool = False,
    has_quantum_circuit: bool = False,
    has_object_model: bool = False,
    has_bpmn_model: bool = False,
    has_nn_model: bool = False,
) -> list[str]:
    """Names of the generators whose required models are present.

    Used by the orchestrator's Phase-1 selector so the LLM is only ever
    offered generators that can actually run — offering e.g.
    ``generate_web_app`` without a GUI model lets the model pick it,
    Phase 1 fails, and the run silently degrades to expensive
    from-scratch generation.
    """
    available: set[str] = set()
    if has_domain_model:
        available.add("domain")
    if has_gui_model:
        available.add("gui")
    if has_agent_model:
        available.add("agent")
    if has_state_machines:
        available.add("state_machine")
    if has_quantum_circuit:
        available.add("quantum")
    if has_object_model:
        available.add("object")
    if has_bpmn_model:
        available.add("bpmn")
    if has_nn_model:
        available.add("nn")
    return [
        tool["name"]
        for tool in GENERATOR_TOOLS
        if _TOOL_MODEL_REQUIREMENTS.get(tool["name"], frozenset()).issubset(available)
    ]


_SHELL_TOOLS = frozenset({"run_command"})

# A provider whose tool-call arguments fail to parse passes
# ``{INVALID_ARGUMENTS_KEY: "<parse error>"}`` instead of ``{}``, so the
# executor refuses the call rather than running it with no arguments.
INVALID_ARGUMENTS_KEY = "__invalid_arguments__"


def dumps_for_model(value: Any) -> str:
    """JSON text of a tool result or tool call as the model reads it.

    Non-ASCII stays literal: ``é`` is one token, ``\\u00e9`` several (a TS file
    with accented strings: 4,459 chars escaped, 2,459 literal). A lone
    surrogate, which a request body cannot carry as UTF-8, stays a ``\\uXXXX``
    escape, so ``json.loads`` still returns the same value.
    """
    text = json.dumps(value, default=str, ensure_ascii=False)
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


# A read_file result as the model reads it: a header line, the numbered lines, then a
# ``[name: text]`` line per note. Plain text: inside a JSON string every quote,
# backslash and line break of the file is escaped (about 12% more tokens on generated code).
_READ_FIELDS = ("content", "read_id", "start_line", "end_line", "total_lines", "truncated", "lines_read", "outline")
_READ_NOTES = ("hint", "ignored_arguments")
# A large file's outline (read_file without a range) follows the lines, under this line.
_READ_OUTLINE_HEAD = re.compile(r"\[outline of all \d+ lines\]")
_READ_HEADER = re.compile(
    r"\[(?P<path>.*) lines (?P<start_line>\d+)-(?P<end_line>\d+)(?: of (?P<total_lines>\d+))?"
    r"(?P<truncated>, truncated)?(?:, read_id (?P<read_id>[^\s\]]+))?\]")
_READ_NOTE = re.compile(r"\[(?P<name>" + "|".join(_READ_NOTES) + r"): (?P<text>.*)\]")


def tool_result_text(tool_name: str, path: str, payload: dict[str, Any]) -> str:
    """A tool result as the model reads it: a read_file result that shows lines as plain
    text (see ``parse_tool_result``), anything else as JSON."""
    if (tool_name != "read_file" or not isinstance(payload.get("content"), str)
            or not set(payload) <= {*_READ_FIELDS, *_READ_NOTES}
            or not all(isinstance(payload.get(note, ""), str) for note in (*_READ_NOTES, "outline"))
            or (payload.get("outline") and not isinstance(payload.get("total_lines"), int))):
        return dumps_for_model(payload)
    header = f"[{path.replace(chr(10), ' ')} lines {payload.get('start_line')}-{payload.get('end_line')}"
    if "total_lines" in payload:
        header += f" of {payload['total_lines']}"
    if payload.get("truncated"):
        header += ", truncated"
    if payload.get("read_id"):
        header += f", read_id {payload['read_id']}"
    notes = [f"[{note}: {payload[note].replace(chr(10), ' ')}]" for note in _READ_NOTES if payload.get(note)]
    outline = [f"[outline of all {payload['total_lines']} lines]", payload["outline"]] if payload.get("outline") else []
    return "\n".join([header + "]", payload["content"], *outline, *notes])


def parse_tool_result(text: Any) -> dict[str, Any] | None:
    """The fields of a tool result as the model was sent it (``tool_result_text``): a JSON
    object, or a plain-text read_file result read back into its fields plus ``path``.
    None for anything else."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    first, _, rest = text.partition("\n")
    header = _READ_HEADER.fullmatch(first)
    if header is None:
        return None
    lines = rest.split("\n")
    notes: dict[str, str] = {}
    while lines and (note := _READ_NOTE.fullmatch(lines[-1])) and note["name"] not in notes:
        notes[note["name"]] = note["text"]
        lines.pop()
    outline = next((index for index in range(len(lines) - 1, -1, -1) if _READ_OUTLINE_HEAD.fullmatch(lines[index])), None)
    if outline is not None:
        notes["outline"] = "\n".join(lines[outline + 1:])
        del lines[outline:]
    result: dict[str, Any] = {"path": header["path"], "content": "\n".join(lines),
                              "start_line": int(header["start_line"]), "end_line": int(header["end_line"])}
    if header["total_lines"]:
        result["total_lines"] = int(header["total_lines"])
    if header["truncated"]:
        result["truncated"] = True
    if header["read_id"]:
        result["read_id"] = header["read_id"]
    return {**result, **dict(reversed(notes.items()))}


def get_tools_for(
    has_domain_model: bool = True,
    has_gui_model: bool = False,
    has_agent_model: bool = False,
    has_state_machines: bool = False,
    has_quantum_circuit: bool = False,
    has_object_model: bool = False,
    has_bpmn_model: bool = False,
    has_nn_model: bool = False,
    allow_shell: bool = True,
) -> list[dict[str, Any]]:
    """Return the tool list scoped to which models are actually loaded.

    When a project has no domain model, every generator that takes one
    is dropped from the tool list — the LLM then defaults to
    ``write_file`` / ``run_command`` and builds from the primary model
    (state machine, agent, GUI-only, etc.) in natural code. This
    matches the model checks of ``ToolExecutor._run_generator`` so
    the LLM never sees a tool it would immediately get an error from.

    Parameters
    ----------
    has_domain_model
        Whether a ``DomainModel`` is available.
    has_gui_model, has_agent_model, has_state_machines, has_quantum_circuit
        Whether the corresponding BUML model is populated. Currently only
        GUI affects filtering (for React/WebApp); agent / SM /
        quantum flags are accepted for forward compatibility as future
        tools key on them.
    """
    available: set[str] = set()
    if has_domain_model:
        available.add("domain")
    if has_gui_model:
        available.add("gui")
    if has_agent_model:
        available.add("agent")
    if has_state_machines:
        available.add("state_machine")
    if has_quantum_circuit:
        available.add("quantum")
    if has_object_model:
        available.add("object")
    if has_bpmn_model:
        available.add("bpmn")
    if has_nn_model:
        available.add("nn")

    def _keep(tool: dict[str, Any]) -> bool:
        # Arbitrary-shell tools are a hosted-RCE surface: drop them unless the
        # caller (a trusted local/CLI/bench run) explicitly opts in.
        if not allow_shell and tool["name"] in _SHELL_TOOLS:
            return False
        requirements = _TOOL_MODEL_REQUIREMENTS.get(tool["name"], frozenset())
        return requirements.issubset(available)

    tools = [tool for tool in get_all_tools_including_generators() if _keep(tool)]
    return [_with_network_note(tool) if tool["name"] == "run_command" else tool
            for tool in tools]


_PRIVATE_NETWORK_NOTE = (
    " The shell has a private network: localhost is this run's alone, so any port is "
    "free, and the server's own services and other runs cannot be reached from it; "
    "outbound internet (package installs) works.")
_SHARED_NETWORK_NOTE = (
    " The shell shares localhost with other runs on this server: when a port is "
    "already in use, pick another one.")
_HOME_NOTE = (
    " Install tools the run needs for itself (an SDK, a build tool, their caches) under $HOME: "
    "in the workspace they would be delivered with the app. $HOME is deleted after the run: no "
    "delivered file may name it.")


def _with_network_note(tool: dict[str, Any]) -> dict[str, Any]:
    """run_command's text states the network and the ``$HOME`` the sessions actually get here."""
    from besser.spec_driven_agent.execution.sandbox import shell_home_is_the_runs, shell_network_is_private

    note = _PRIVATE_NETWORK_NOTE if shell_network_is_private() else _SHARED_NETWORK_NOTE
    if shell_home_is_the_runs():
        note += _HOME_NOTE
    return {**tool, "description": tool["description"] + note}
