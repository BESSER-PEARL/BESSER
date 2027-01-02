"""
Sandboxed tool executor for LLM-augmented generation.

Executes tool calls in an isolated workspace directory with:
- Path-traversal protection on all file operations
- Shell command execution with timeout and output capture
- Dependency installation with auto-detection
- File search (grep) across the workspace
- All BESSER generators as callable tools

Errors are returned as strings (not raised) so the LLM can handle
them intelligently — e.g., read the error, fix the code, retry.
"""

import ast
import copy
import fnmatch
import functools
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import count
from typing import Any, Callable, Literal, NamedTuple
from uuid import uuid4

from besser.BUML.metamodel.structural import DomainModel
from besser.generators.agents.agent_personalization import (
    _resolve_openai_api_key,
    personalization_uses_llm,
    without_llm_personalization,
)
from besser.generators.registry import GENERATORS, GeneratorSpec
from besser.llm.environment_key import EnvironmentKeyRefused
from besser.utilities.provenance import get_besser_version
# The canonical set, shared with get_tools_for() so the advertised list and the
# dispatch gate can never disagree about which tools are shell tools.
from besser.spec_driven_agent.agent.history_eviction import EVICTED_EDIT_BODY, REJECTED_DRAFT_PLACEHOLDER
from besser.spec_driven_agent.agent.model_inspection import inspect_model
from besser.spec_driven_agent.agent.runbook import (
    ShellEdits, backend_files, files_the_app_wrote, probe_input_files,
)
from besser.spec_driven_agent.agent.tools import _SHELL_TOOLS as _SHELL_TOOL_NAMES
from besser.spec_driven_agent.agent.tools import dumps_for_model
from besser.spec_driven_agent.agent.tools import (
    INVALID_ARGUMENTS_KEY,
    REWRITE_ACTION,
    get_all_tools_including_generators,
)
from besser.spec_driven_agent.execution.deadline import OUT_OF_TIME
from besser.spec_driven_agent.execution.process import (
    COMMAND_OUTPUT_DIR,
    _safe_subprocess_env,
    _SAFE_ENV_ALLOWLIST as _SAFE_ENV_ALLOWLIST,
    _SECRET_SUBSTRINGS as _SECRET_SUBSTRINGS,
)
from besser.spec_driven_agent.execution.sandbox import (
    SandboxUnavailable,
    run_confined,
    shell_home_is_the_runs,
)
from besser.spec_driven_agent.execution.shell_session import ShellSession
from besser.utilities.workspace_fs import (
    copytree_plain, is_link, makedirs_plain, open_plain, open_plain_write, remove_plain, walk_plain,
    write_atomic_plain_bytes,
)
from besser.utilities.three_way_merge import lf, with_endings_of
from besser.spec_driven_agent.repair.dependency_pins import pin_requirements_file
from besser.spec_driven_agent.agent.edit_apply import (
    LITERAL_DOTS_HINT,
    TYPOGRAPHIC_TRANSLATION,
    _OMISSION_PHRASES,
    _strip_line_numbers,
    added_elision,
    anchored_occurrences,
    apply_edit,
    describe_escape_mismatch,
    find_similar_lines,
    gutter_line,
    locate_anchored_span,
    locate_chunk,
    occurrence_locations,
    replacement_spans,
    stray_gutter_line,
    strip_read_display,
)
from besser.spec_driven_agent.model_serializer import serialize_domain_model
from besser.spec_driven_agent.planning.agent_wiring import gui_uses_agent
from besser.spec_driven_agent.planning.gap_analyzer import task_paths
from besser.spec_driven_agent.providers.tool_input import coerce_to_schema
from besser.spec_driven_agent.pipeline.constants import (
    _APPLICATION_OUTPUT_DIRS,
    REGENERABLE_GENERATORS,
    WORKSPACE_SKIP_DIRS,
    is_generated_client,
    is_regenerated,
)
from besser.spec_driven_agent.run_report import RECIPE_FILENAME
from besser.spec_driven_agent.state.agent_trace import TRACE_DIRNAME, record_generated_files
from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME
from besser.spec_driven_agent.state.generator_output import store_written_files
from besser.spec_driven_agent.state.project_files import walk_project
from besser.spec_driven_agent.state.trace_model import generator_output_record
from besser.spec_driven_agent.validation import frontend_source
from besser.spec_driven_agent.validation.app_environment import import_error, retried
from besser.spec_driven_agent.validation.frontend_resolution import _strip_comments

logger = logging.getLogger(__name__)

# Every tool's input schema by name, built once. Arguments are checked against
# it before dispatch (see normalize_arguments), so an omitted or wrong-typed
# field is a clear tool error rather than a raw exception from the handler.
_INPUT_SCHEMAS = {
    tool["name"]: tool["input_schema"] for tool in get_all_tools_including_generators()
}

# The folder of each regenerable generator, to its generator.
_REGENERABLE_OUTPUT_DIRS = {_APPLICATION_OUTPUT_DIRS[name]: name for name in REGENERABLE_GENERATORS}

# Each model kind a generator tool ``requires``: the executor attribute holding it,
# and how the refusal names it when the project has none. Checked in this order.
_GENERATOR_MODELS = {
    "domain": ("domain_model", "a domain model (ClassDiagram)"),
    "gui": ("gui_model", "a GUI model (GUINoCodeDiagram)"),
    "quantum": ("quantum_circuit", "a quantum circuit model (QuantumCircuitDiagram)"),
    "object": ("object_model", "an object model (ObjectDiagram)"),
    "agent": ("agent_model", "an agent model (AgentDiagram)"),
    "bpmn": ("bpmn_model", "a BPMN model (BPMNDiagram)"),
    "nn": ("nn_model", "a neural-network model (NNDiagram)"),
}


def _generator_handler(spec: GeneratorSpec) -> Callable[[Any, dict], dict]:
    """The ``_handlers`` entry of a generator tool."""
    def handler(executor: "ToolExecutor", args: dict) -> dict:
        return executor._run_generator(spec, args)
    return handler


# OpenCode edit.ts serializes the complete read/validate/write transaction by
# resolved path. Share locks across executors too; weak references prevent the
# registry retaining every generated path for the worker's entire lifetime.
_FILE_LOCKS = weakref.WeakValueDictionary()
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(path: str):
    key = os.path.normcase(os.path.realpath(path))
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


ToolExecutionStatus = Literal["ok", "error", "skipped"]


# Characters of a task's text shown when a result only needs to name the item:
# enough to recognise it; the full text is one task_list 'list' away.
_TASK_LABEL_CHARS = 80


# An ``add`` result when the list already held items; only then, so it costs nothing otherwise.
_ADD_TO_LISTED_NOTE = (
    "add is for work no listed item covers, not a restatement of one or a note to yourself. "
    "Drop an added item that repeats a listed one: task_list(drop=[{id, reason}])."
)


def _task_label(text: str) -> str:
    """A task's text cut to ``_TASK_LABEL_CHARS`` at a word boundary."""
    if len(text) <= _TASK_LABEL_CHARS:
        return text
    cut = text[:_TASK_LABEL_CHARS]
    space = cut.rfind(" ")
    if space > _TASK_LABEL_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "..."


def _checked(task: dict) -> str:
    """A passing check's verification: ``verified`` unless the item's evidence is still missing."""
    evidence = task.get("evidence")
    try:
        return "verified" if evidence is None or evidence() else "unverified"
    except Exception:
        return "unverified"  # The evidence could not be read: not verified.


def _closes_on_word(task: dict) -> bool:
    """An item with no check of its own: neither a verifier nor evidence, nor seeded unchecked."""
    return task.get("verify") is None and task.get("evidence") is None and not task.get("unchecked")


def _task_id(value) -> int | None:
    """A checklist id from model input (``1``, ``"1"``, ``1.0``), else None.

    One rule for every place task_list takes an id, and for every integer
    tool argument (``_coerce_argument``). A bool is an int subclass
    but not an id; a non-integral float is not truncated; ``inf`` (JSON
    ``1e400``) is refused rather than raising OverflowError.
    """
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


_JSON_TYPE_NAMES = {
    "string": "a string", "integer": "an integer", "number": "a number",
    "boolean": "a boolean", "array": "an array", "object": "an object",
}
_NOT_COERCIBLE = object()


def _json_type(value) -> str:
    """The JSON type of a decoded argument, as the model wrote it."""
    if value is None:
        return "null"
    for python_type, name in ((bool, "boolean"), (int, "integer"), (float, "number"),
                              (str, "string"), (list, "array"), (dict, "object")):
        if isinstance(value, python_type):
            return _JSON_TYPE_NAMES[name]
    return type(value).__name__


def _coerce_argument(value, declared: str):
    """``value`` as the declared JSON type, or ``_NOT_COERCIBLE``.

    Only the unambiguous mistakes are fixed: ``"12"`` / ``12.0`` for an
    integer (the task-id rule: no bool, no truncation, no inf/nan),
    ``"true"`` / ``"false"`` for a boolean, and a lone value for an array.
    Stringified arrays/objects were already decoded by the provider layer
    (``providers/tool_input.py``). A type the check does not know passes.
    """
    if declared == "string":
        return value if isinstance(value, str) else _NOT_COERCIBLE
    if declared == "integer":
        number = _task_id(value)
        return _NOT_COERCIBLE if number is None else number
    if declared == "boolean":
        if isinstance(value, bool):
            return value
        word = value.strip().lower() if isinstance(value, str) else None
        return word == "true" if word in ("true", "false") else _NOT_COERCIBLE
    if declared == "array":
        return value if isinstance(value, list) else [value]
    if declared == "object":
        return value if isinstance(value, dict) else _NOT_COERCIBLE
    return value


def _requests_text_error(requests) -> str | None:
    """Why test_api's ``requests`` is unusable when it arrived as text that is not
    valid JSON (wrapped as ``[text]`` by ``_coerce_argument``), else None."""
    if not (isinstance(requests, list) and len(requests) == 1 and isinstance(requests[0], str)):
        return None
    try:
        json.loads(requests[0], strict=False)
    except json.JSONDecodeError as exc:
        near = exc.doc[max(0, exc.pos - 30):exc.pos + 30]
        return (f"test_api was not run: requests arrived as a string, not an array, and the string is "
                f"not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno}, char {exc.pos}, "
                f"near {near!r}). Resend requests as a JSON array of request objects.")
    return None


def normalize_arguments(
    schema: dict, arguments: dict, *, required_override: set[str] | None = None
) -> tuple[dict, list[str]]:
    """Arguments checked against the top-level properties of ``schema``.

    Returns the coerced arguments and one problem per offending argument.
    An explicit null for an optional property means the property is absent.
    Nested items are left to the handlers.
    """
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or ()) if required_override is None else required_override
    normalized, problems = {}, []
    for name, value in arguments.items():
        spec = properties.get(name)
        if not isinstance(spec, dict):
            normalized[name] = value
            continue
        if value is None and name not in required:
            continue
        declared = spec.get("type")
        if isinstance(declared, str):
            coerced = _coerce_argument(value, declared)
            if coerced is _NOT_COERCIBLE:
                problems.append(
                    f"{name} must be {_JSON_TYPE_NAMES.get(declared, declared)}, "
                    f"got {_json_type(value)}"
                )
                continue
            value = coerced
        if "enum" in spec and value not in spec["enum"]:
            problems.append(
                f"{name} must be one of {', '.join(map(str, spec['enum']))}; got {str(value)[:80]!r}"
            )
            continue
        normalized[name] = value
    return normalized, problems


@dataclass(frozen=True)
class ToolExecutionResult:
    """Typed result used by the harness around the model-facing JSON payload.

    Tool payloads intentionally retain their historical shapes (``status`` may
    be ``written``, ``modified``, and so on), but orchestration must never infer
    success by searching the first bytes of a JSON string. This envelope gives
    loop guards, tracing, and future telemetry one canonical outcome while
    :meth:`ToolExecutor.execute` remains backward compatible for callers that
    expect a JSON string.
    """

    status: ToolExecutionStatus
    payload: dict[str, Any]

    @property
    def succeeded(self) -> bool:
        return self.status == "ok"

    def to_json(self) -> str:
        return dumps_for_model(self.payload)


# The bulk bodies a non-read result may carry, which end of each a clip keeps,
# and how to get the rest. read_file clips itself (``result_chars_cap``) so its
# read_id never authorizes unseen lines.
_BULK_BODIES = {
    "stdout": ("head", "full_output_path, when present, holds all of it; read it with offset/limit"),
    "stderr": ("tail", "full_output_path, when present, holds all of it; read it with offset/limit"),
    "files": ("head", "use search_in_files, or read_file on a path"),
    "matches": ("head", "narrow the pattern or set file_glob"),
}


def clip_bulk_body(payload: dict[str, Any], limit: int) -> None:
    """Clip ``payload``'s bulk bodies to ``limit`` characters in all, in place.

    Status fields (status, error, exit_code, paths, ids) are never touched.
    Each clipped body gets a ``<key>_clipped`` note: how much was shown of how
    much, and how to get the rest.
    """
    for key, (end, rest) in _BULK_BODIES.items():
        body = payload.get(key)
        size = len(body) if isinstance(body, str) else len(dumps_for_model(body)) if isinstance(body, list) else 0
        if size <= limit:
            limit -= size
            continue
        if isinstance(body, str):
            payload[key] = body[:limit] if end == "head" else body[len(body) - limit:]
        else:
            kept: list = []
            for item in body:
                if len(dumps_for_model(kept + [item])) > limit:
                    break
                kept.append(item)
            payload[key] = kept
        shown = len(payload[key]) if isinstance(body, str) else len(kept)
        unit = "characters" if isinstance(body, str) else "entries"
        payload[f"{key}_clipped"] = (f"showing the {'first' if end == 'head' else 'last'} {shown:,} of "
                                     f"{len(body):,} {unit} (what the model's context window has room "
                                     f"for now); for the rest, {rest}")
        limit = 0

# The file tools' arguments that carry code or text to match.
_EDIT_BODY_KEYS = ("content", "old_text", "new_text")
# task_list's earlier shape, still accepted: action=list|done|add|drop|blocked|mixed.
_TASK_LIST_ACTION_ARGUMENTS = frozenset({"action", "id", "ids", "reason", "text", "texts", "done_ids", "add_texts"})
_TASK_LIST_ACTION_SCHEMA = {"properties": {key: {"type": "array"} for key in ("ids", "texts", "done_ids", "add_texts")}}

# Default time a shell command can run (seconds); the model may ask for up to
# MAX_COMMAND_TIMEOUT for a long build or a first install.
COMMAND_TIMEOUT = 120
MAX_COMMAND_TIMEOUT = 600

# What the model sees when run_command cannot be confined. The cause and the
# operator override go to the server log only: named here, the model tried to
# set the override itself.
_SANDBOX_REFUSAL = (
    "Refused: the shell sandbox is unavailable on this server, so this command was not run."
)
# ``cause`` of a refusal the server, not the model, is responsible for (no sandbox, a required
# toolchain not installed). The loop guards step over it; a refusal without ``cause`` is the model's.
HARNESS_CAUSE = "harness"

# 1:1 typographic → ASCII map used by modify_file's fallback matching.
# Models routinely type an ASCII apostrophe/quote/dash where the file has
# the typographic variant (’ etc.); the exact match then fails on
# every retry. Every mapping is same-length so match
# indices in the normalized text are valid in the original.
_TYPOGRAPHIC_TRANSLATION = TYPOGRAPHIC_TRANSLATION

# Obvious destructive / exfiltration patterns we refuse to run. This is
# NOT a full sandbox — a committed attacker with prompt injection on the
# instructions can still cause damage within the workspace. It's a cheap
# filter that stops the easy mistakes: fork bombs, root-fs rm, curl-pipe-
# sh one-liners, writes to system paths, and credential theft from the
# user's home dir. Strong isolation requires a container/VM.
_COMMAND_DENY_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"(?:^|[\s;&|])sudo(?:\s|$)"),
    re.compile(r"(?:^|[\s;&|])su\s+-"),
    re.compile(r"rm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?:/|~|\$HOME|%USERPROFILE%)(?:\s|$)"),
    re.compile(r"\|\s*(?:sh|bash|zsh|ksh|fish|cmd|powershell|pwsh)\b"),
    re.compile(r"(?:curl|wget|iwr|Invoke-WebRequest)\b[^\n|]*\|\s*(?:sh|bash|zsh)\b"),
    re.compile(r":\(\)\s*\{.*:\|:&.*\};\s*:"),  # classic fork bomb
    re.compile(r"(?:^|\s)chmod\s+-R\s+[0-7]*777\s+/"),
    re.compile(r">\s*/etc/"),
    re.compile(r">\s*/dev/(?:sd|nvme|disk)"),
    re.compile(r"(?:~/|\$HOME/|%USERPROFILE%\\)\.ssh", re.IGNORECASE),
    re.compile(r"(?:~/|\$HOME/|%USERPROFILE%\\)\.aws", re.IGNORECASE),
)


def _check_command_safety(command: str) -> str | None:
    """Return a human-readable reason if ``command`` matches a deny pattern."""
    for pattern in _COMMAND_DENY_PATTERNS:
        match = pattern.search(command)
        if match:
            return (
                "Refused: command matches a security denylist "
                f"({match.group(0)!r}). Break the task into smaller, "
                "explicit commands."
            )
    return None

# Maximum output size returned to the LLM (chars).
# Lower = less context bloat = more turns before compaction needed.
MAX_OUTPUT_SIZE = 15_000
# Enough of stderr to show the "not found" line of a missing command.
_STDERR_TAIL_CHARS = 500

# Per-stream ceiling on a spilled command log (chars). The spill exists to
# keep what truncation drops, so it is deliberately far above MAX_OUTPUT_SIZE;
# the bound is only there so a runaway command cannot fill the disk.
MAX_SPILL_SIZE = 2_000_000

# Directories search_in_files never descends into: installed dependencies and
# build output, none of which the model wrote or can usefully edit.
_UNSEARCHED_DIRS = frozenset({
    "node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build",
})

# Reads remembered for the unchanged-re-read stub; read_ids beyond the 128
# kept in _read_views are invalid anyway.
_SHOWN_READS_MAX = 128

# Workspace-wide findings attached to one write, per check.
_CROSS_FILE_FINDINGS_MAX = 10
# Files a refusal outside a fix attempt's edit scope lists.
_SCOPE_FILES_LISTED = 25
# Workspace paths a cross-file finding names ("backend/routers/book.py line 3",
# "src/App.tsx:12:", "(BookCreate in backend/pydantic_classes.py)").
_NAMED_SOURCE_PATH_RE = re.compile(r"[\w./-]+\.(?:pyi?|[cm]?[jt]sx?)\b")
# The schema a schema-consumer mismatch names ("... but BookCreate does not define").
_UNDEFINED_FIELD_SCHEMA_RE = re.compile(r"\bbut (\w+) does not define\b")

# list_files shows at most this many files. A scaffold has ~150; an uncapped
# listing of a stray dependency tree was 232k chars in one result.
_LIST_FILES_MAX = 300
# search_in_files caps files_with_matches and count outputs at the same ceiling.
_SEARCH_FILES_MAX = _LIST_FILES_MAX
# Most context lines search_in_files shows around a match; more is clamped to this.
_SEARCH_CONTEXT_MAX = 5
# Directories named in a capped listing's "more files" line; the rest are counted.
_LIST_FILES_MAX_DIRS = 20

# Maximum file content returned by read_file (chars)
# A generated router runs to ~35k chars; 60k covers the largest observed
# generated file with headroom and costs ~15k tokens against an 80k
# compaction threshold.
MAX_FILE_READ = 60_000
# A read_file without offset and limit of a Python or TS/JS file over this many
# characters returns an outline of its declarations with their line spans and
# its first READ_WINDOW_LINES lines instead of the whole file (SWE-agent's filemap
# view starts at 16,000; Claude Code's Read stops at 2,000 lines). Whole-file reads
# were 46% of all tool-result characters in the 2026-12-09 campaign. The same for
# every model; on a known served window ``result_chars_cap`` still shrinks a read.
WHOLE_READ_MAX_CHARS = 16_000
READ_WINDOW_LINES = 60


# Run records live at the workspace root: every ``.besser_*`` file or
# directory (trace, checkpoint, attribution, recipe, command logs, probe) and
# the Agent Trace directory. The harness writes them; the model only reads.
_RUN_RECORD_PREFIX = ".besser_"


def _is_run_record(rel_path: str) -> bool:
    """True for a workspace-relative path at or under a run record.

    Compared case-insensitively: on a case-insensitive filesystem (macOS,
    Windows) ``.BESSER_CHECKPOINT.JSON`` is the checkpoint itself.
    """
    top = rel_path.replace("\\", "/").split("/", 1)[0].casefold()
    return top.startswith(_RUN_RECORD_PREFIX) or top == TRACE_DIRNAME.casefold()


# Run records a shell command must leave as they were: replayed on resume, and
# written only between tool batches, so any change during a command is the
# command's. The trace, attribution and probe files are written while commands
# run (other tool calls, the probe itself) and cannot be restored this way; the
# attribution and the generator store are sealed instead (``state.record_seal``).
_COMMAND_GUARDED_RECORDS = (CHECKPOINT_FILENAME, RECIPE_FILENAME)
# Above this a record is judged by its stat and never copied: a command could
# plant a file of any size there. A long run's checkpoint passes 30 MB.
_GUARDED_RECORD_MAX_BYTES = 64 * 1024 * 1024
# A guarded name holding a link, directory or special file: no loader reads it.
_NOT_A_FILE = "not a regular file"


class _LargeRecord(NamedTuple):
    """A guarded record over ``_GUARDED_RECORD_MAX_BYTES``: compared by stat only."""

    size: int
    mtime_ns: int


def _normalize_path_for_comparison(path: str) -> str:
    """Strip the Windows ``\\\\?\\`` extended-path prefix.

    On Windows, ``os.path.realpath`` sometimes returns paths with the
    ``\\\\?\\`` (or ``\\\\?\\UNC\\``) extended-length prefix, especially
    when long-path support is enabled at the OS level. This prefix can
    appear on child paths but NOT on the workspace root (or vice versa)
    depending on whether the path exists at resolution time. When that
    happens, a naive ``full.startswith(workspace)`` check fails for
    legitimate paths inside the workspace and the caller sees a bogus
    "Path traversal blocked" error.

    We strip the prefix from BOTH sides before comparison so the
    containment check is semantically correct regardless of whether
    either path has been normalized to extended form.

    No-op on Unix where the prefix doesn't exist.
    """
    if path.startswith("\\\\?\\UNC\\"):
        # Extended form for UNC paths: \\?\UNC\server\share → \\server\share
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        # Extended form for local paths: \\?\C:\foo → C:\foo
        return path[4:]
    return path


# Stderr fragments that indicate the requested binary isn't installed in
# the execution container. The runner image has Python +
# Node + a few essentials; everything else (ruby, go, rustc, dotnet, ...)
# routinely falls into this bucket. run_command still reports these as
# failures, flagged ``missing_command`` so the model knows why.
_RUNTIME_NOT_INSTALLED_PATTERNS: tuple[str, ...] = (
    "command not found",
    "not recognized as an internal or external command",  # Windows shell
)
# A bare "no such file or directory" is NOT one of these: it is also what a
# missing data file, requirements.txt or package.json produces. Only the
# exec-failure form names an absent binary.
_EXEC_ENOENT_RE = re.compile(
    r"^[^\S\n]*exec(?:ve)?:.*no such file or directory", re.IGNORECASE | re.MULTILINE,
)
# dash (the worker image's /bin/sh) says "/bin/sh: 1: ruby: not found".
_DASH_NOT_FOUND_RE = re.compile(r"^(?:/bin/)?sh: \d+: [^:\n]+: not found\s*$", re.MULTILINE)


def _looks_like_command_not_found(stderr: str) -> bool:
    """True if the subprocess stderr matches a "binary missing" message."""
    if not isinstance(stderr, str) or not stderr:
        return False
    lowered = stderr.lower()
    if any(pat in lowered for pat in _RUNTIME_NOT_INSTALLED_PATTERNS):
        return True
    return bool(_EXEC_ENOENT_RE.search(stderr) or _DASH_NOT_FOUND_RE.search(stderr))


# What a shell or an interpreter prints when a command of the line could not do its job.
_COMMAND_FAILURE_RE = re.compile(
    r"no such file or directory|can't open file|command not found|: not found\b|permission denied"
    r"|cannot access|not recognized as an internal or external command|traceback \(most recent call last\)",
    re.IGNORECASE)


def _joins_commands_unconditionally(command: str) -> bool:
    """Whether the line runs a later command whatever an earlier one returned (``a; b``, a new line)."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace = " \t\r"
    commands, words = 0, 0
    try:
        for token in lexer:
            # A quoted empty argument (`echo ""`) is a word, not a separator.
            if token and set(token) <= {";", "\n"}:
                commands, words = commands + bool(words), 0
            else:
                words += 1
    except ValueError:
        return False  # unbalanced quotes: the shell reports that itself
    return commands + bool(words) >= 2


# `pkill -f` / `pgrep -f` (or --full): matched against full command lines, the shell's own included.
_FULL_LINE_MATCH_RE = re.compile(r"\b(?:pkill|pgrep)\b[^;&|\n]*\s(?:-[a-zA-Z]*f|--full)\b")


def _signal_note(command: str, signal_number: int) -> str:
    """Why a command's shell exited on ``signal_number``, for the model."""
    try:
        name = signal.Signals(signal_number).name
    except ValueError:
        name = f"signal {signal_number}"
    note = f"The shell running this command was ended by {name} before it finished."
    if _FULL_LINE_MATCH_RE.search(command):
        note += (" pkill -f matches full command lines, and this command's shell has the pattern in its own "
                 "command line, so it stopped itself. Write the pattern so it does not match its own text "
                 "('[s]erver.py' matches server.py).")
    return note


def ends_shell_session(method):
    """Close ``self.executor``'s shell session when a run entry point returns
    or raises: its servers must not outlive the run."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            self.executor.close()
    return wrapper



_DEF_HEADER_RE = re.compile(r"^[^\S\n]*(?:async\s+)?(def|class)\s+(\w+)", re.MULTILINE)

# Recovery for an anchor the file does not hold. Never "use write_file": that
# wording turns targeted edits into whole-file rewrites of scaffold code
# (see Orchestrator._build_modify_loop_reminder).
_ANCHOR_ADVICE = (
    "To add code that does not exist yet, anchor on a line that IS in the file: "
    "old_text = that line copied from read_file output, new_text = that line "
    "followed by the new code. To change existing code, copy the real lines from "
    "read_file output."
)


_IMPORT_BREAK_ADVICE = (
    "Do not resend it unchanged. Fix what the reason names. For a missing name, "
    "define it in this same file before the code that uses it, or call read_file "
    "on the file to see the name it actually exports and use that spelling."
)


def _missing_definition(old_text: str, content: str) -> str:
    """``"There is no `def X` in this file. "`` when old_text quotes a
    definition header the file never had, else ``""``."""
    match = _DEF_HEADER_RE.search(old_text)
    if not match:
        return ""
    keyword, name = match.groups()
    if re.search(rf"^[^\S\n]*(?:async\s+)?{keyword}\s+{re.escape(name)}\b", content, re.MULTILINE):
        return ""
    return f"There is no `{keyword} {name}` in this file. "


_occurrence_locations = occurrence_locations
_anchored_occurrences = anchored_occurrences


# A column-0 TS/JS declaration and its name (none for `export default class extends X`).
_TOP_LEVEL_DECL_RE = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:function\*?|class|(?:const\s+)?enum|const|let|var|interface|type)\s+"
    r"(?!(?:extends|implements)\b)([A-Za-z_$][\w$]*)",
    re.MULTILINE,
)
_EXPORT_DEFAULT_RE = re.compile(r"^export\s+default\b", re.MULTILINE)
_ROUTE_ELEMENT_RE = re.compile(r"<Route\b")
# `export { A } from "./a"` / `export * from "./b"`: a barrel's re-exports.
_REEXPORT_RE = re.compile(r"^export\s+(?:type\s+)?(?:\*|\{)[^;\n]*\bfrom\b", re.MULTILINE)
# A rewrite of a large file shorter than this share of its non-blank lines has left code out.
_MIN_REWRITE_SHARE = 0.6
# A range edit over at least this share of a file's non-blank lines rewrites the file,
# so one that writes new code there is held to the rewrite rule.
_REWRITE_SPAN_SHARE = 0.9
# Above these sizes a rewrite of a file this run did not create must keep its code.
_GENERATED_REWRITE_LINES = 200
_MODIFY_RUN_REWRITE_LINES = 15
# A line that is only a comment (`// ...`, `/* ... */`, JSX `{/* ... */}`).
_COMMENT_ONLY_LINE_RE = re.compile(r"^\s*\{?\s*(?:/\*.*\*/|//.*?)\s*\}?\s*$")
# Fewer lost lines beside a new "remaining unchanged" comment is an edit, not left-out code.
_PLACEHOLDER_MIN_REPLACED = 3


def _placeholder_comments(source: str) -> set[str]:
    """Comment-only lines that stand in for omitted code ("remaining rows unchanged")."""
    return {line.strip() for line in source.splitlines()
            if _COMMENT_ONLY_LINE_RE.match(line) and any(p in line.lower() for p in _OMISSION_PHRASES)}


def _placeholder_standing_in(before: str, after: str) -> str | None:
    """Why a new placeholder comment stands in for code: it takes the place of at least
    ``_PLACEHOLDER_MIN_REPLACED`` lines the rewrite has fewer copies of, or it is added
    while a block of that many such lines is deleted elsewhere; else None."""
    new = _placeholder_comments(after) - _placeholder_comments(before)
    if not new:
        return None
    old, cur = ([line.strip() for line in text.splitlines() if line.strip()] for text in (before, after))
    missing = Counter(old) - Counter(cur)
    replaced, inserted, deleted = None, None, 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, cur, autojunk=False).get_opcodes():
        lost = sum((Counter(old[i1:i2]) & missing).values())
        comment = next((line for line in cur[j1:j2] if line in new), None)
        if tag == "replace" and comment and lost >= _PLACEHOLDER_MIN_REPLACED:
            replaced = replaced or f"this rewrite replaces {lost} lines with a placeholder comment ({comment[:80]})"
        elif tag == "insert" and comment:
            inserted = inserted or comment
        elif tag == "delete":
            deleted = max(deleted, lost)
    if replaced:
        return replaced
    if inserted and deleted >= _PLACEHOLDER_MIN_REPLACED:
        return f"this rewrite removes {deleted} lines and adds a placeholder comment ({inserted[:80]})"
    return None


class _Outline(NamedTuple):
    """What a rewrite must keep of a source file: its top-level names (and a Python
    class's members), and counts of the registrations a name check misses
    (decorators, routes, module-level calls)."""
    names: set[str]
    counts: dict[str, int]


def _declared_names(body: list) -> set[str]:
    """The functions, classes and assigned names a Python block defines."""
    names = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _outline(rel_path: str, code: str) -> _Outline | None:
    """The outline of Python or TS/JS source; None for other files and unparsable Python."""
    if rel_path.lower().endswith(".py"):
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return None
        names, decorators, calls = _declared_names(tree.body), 0, 0
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                decorators += len(node.decorator_list)
            if isinstance(node, ast.ClassDef):
                names.update(f"{node.name}.{member}" for member in _declared_names(node.body))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                calls += 1
        return _Outline(names, {"decorators": decorators, "module-level calls": calls})
    if frontend_source.supports(rel_path):
        code = _strip_comments(code, rel_path)
        return _Outline(set(_TOP_LEVEL_DECL_RE.findall(code)), {
            "`export default` statements": len(_EXPORT_DEFAULT_RE.findall(code)),
            "<Route> elements": len(_ROUTE_ELEMENT_RE.findall(code)),
            "re-exports": len(_REEXPORT_RE.findall(code))})
    return None


# An indented TS/JS function: `function name(` or `const name = (...) =>` / `= function`.
_NESTED_FUNCTION_RE = re.compile(
    r"^[ \t]+(?:export\s+)?(?:async\s+)?(?:function\*?\s+[A-Za-z_$][\w$]*\s*\("
    r"|(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*(?::[^=\n]+)?=\s*(?:async\s+)?"
    r"(?:function\b|(?:\([^()\n]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=>))",
    re.MULTILINE,
)
_IMPORT_LINE_RE = re.compile(r"^import\b", re.MULTILINE)
# A read outline with fewer declarations than this, or longer than this share of the
# file, saves nothing over the whole file: read_file returns the file instead.
_READ_OUTLINE_MIN_ENTRIES = 3
_READ_OUTLINE_MAX_SHARE = 0.4
_READ_OUTLINE_LINE_CHARS = 160


def _read_outline(rel_path: str, code: str) -> str | None:
    """Python or TS/JS source as ``start-end | first line`` per declaration, for read_file's
    view of a large file; None for other files, unparsable Python, or an outline that
    would not save much. Parsed as ``_outline`` parses (``ast``, ``_TOP_LEVEL_DECL_RE``)."""
    # (first line, last line or None, header lines to show), in source order
    entries: list[tuple[int, int | None, list[int]]] = []
    if rel_path.lower().endswith(".py"):
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return None

        def declaration(node) -> tuple[int, int | None, list[int]]:
            heads = [decorator.lineno for decorator in node.decorator_list] + [node.lineno]
            return heads[0], node.end_lineno, heads

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                entries.append(declaration(node))
                for member in node.body if isinstance(node, ast.ClassDef) else ():
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        entries.append(declaration(member))
                    elif isinstance(member, (ast.Assign, ast.AnnAssign)):
                        entries.append((member.lineno, member.end_lineno, [member.lineno]))
            elif (isinstance(node, (ast.Import, ast.ImportFrom)) and entries
                    and entries[-1][2] == [-1]):
                entries[-1] = (entries[-1][0], node.end_lineno, [-1])  # one entry per import block
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                entries.append((node.lineno, node.end_lineno, [-1]))
            else:
                entries.append((node.lineno, node.end_lineno, [node.lineno]))
    elif frontend_source.supports(rel_path):
        stripped = _strip_comments(code, rel_path)
        last_line = stripped.count("\n") + 1

        def line_of(match) -> int:
            return stripped.count("\n", 0, match.start()) + 1

        imports = {line_of(m) for m in _IMPORT_LINE_RE.finditer(stripped)}
        tops = sorted(imports | {line_of(m) for regex in (_TOP_LEVEL_DECL_RE, _EXPORT_DEFAULT_RE, _REEXPORT_RE)
                                 for m in regex.finditer(stripped)})
        nested = {line_of(m) for m in _NESTED_FUNCTION_RE.finditer(stripped)}
        source_lines = code.split("\n")
        for index, first in enumerate(tops):
            if first in imports and entries and entries[-1][2] == [-1]:
                continue  # one entry per import block; its span runs to the next declaration
            last = (tops[index + 1] - 1 if index + 1 < len(tops) else last_line)
            while last > first and not source_lines[last - 1].strip():
                last -= 1
            entries.append((first, last, [-1] if first in imports else [first]))
            entries.extend((line, None, [line]) for line in sorted(nested) if first < line <= last)
        for position, (first, last, heads) in enumerate(entries):
            if heads == [-1]:  # an import block runs to the next entry
                following = entries[position + 1][0] - 1 if position + 1 < len(entries) else last
                while following > first and not source_lines[following - 1].strip():
                    following -= 1
                entries[position] = (first, following, heads)
    else:
        return None
    if sum(heads != [-1] for _, _, heads in entries) < _READ_OUTLINE_MIN_ENTRIES:
        return None
    source = code.split("\n")
    rows = []
    for first, last, heads in entries:
        for number in heads:
            shown = first if number == -1 else number
            label = (f"{first}-{last}" if last and last > first else str(first)) if number == heads[0] else str(number)
            rows.append((label, source[shown - 1].rstrip()[:_READ_OUTLINE_LINE_CHARS]))
    width = max(len(label) for label, _ in rows)
    outline = "\n".join(f"{label:>{width}} | {text}" for label, text in rows)
    return outline if len(outline) <= _READ_OUTLINE_MAX_SHARE * len(code) else None


def _passing_run_summary(report: dict) -> dict:
    """A passing test_api run as counts and ids: each request's method, path, HTTP status and
    the ``id`` its JSON body carries, plus any reference notes. Response bodies stay in the
    retained report (``action=get``); a failing run is returned in full. A new dict: the
    orchestrator keeps ``report`` itself."""
    responses = [item for item in report.get("responses") or [] if isinstance(item, dict)]
    answers, notes = [], []
    for item in responses:
        body = item.get("json")
        record_id = body.get("id") if isinstance(body, dict) else None
        answers.append(f"{item.get('index')} {item.get('method')} {item.get('path')} -> {item.get('status')}"
                       + (f" id={record_id}" if isinstance(record_id, (int, str)) else ""))
        notes.extend(f"{item.get('index')}: {note}" for note in item.get("notes") or ())
    summary = {key: value for key, value in report.items() if key not in ("responses", "assertion_failures")}
    summary.update(requests_passed=len(responses), answers=answers,
                   responses_omitted="Every request passed; response bodies omitted. test_api action=get "
                                     "with this scenario_id shows them.")
    if notes:
        summary["notes"] = notes
    return summary


def _non_blank_lines(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.strip())


def _rewrites_whole_file(before: str, replaced: str, replacement: str, times: int = 1) -> bool:
    """True when an edit writes new code over at least ``_REWRITE_SPAN_SHARE`` of the
    file (``replaced`` counted ``times``); a pure removal (blank replacement) is a targeted edit."""
    return bool(replacement.strip()) and (
        times * _non_blank_lines(replaced) >= _REWRITE_SPAN_SHARE * _non_blank_lines(before))


def _rewrite_loss(rel_path: str, before: str, after: str) -> str:
    """Why a whole rewrite of an existing file loses its code; ``""`` when it keeps it."""
    old_lines, new_lines = (_non_blank_lines(text) for text in (before, after))
    if new_lines < _MIN_REWRITE_SHARE * old_lines:
        return (f"this rewrite has {new_lines} non-blank lines, under {_MIN_REWRITE_SHARE:.0%} "
                f"of the file's {old_lines}")
    old, new = _outline(rel_path, before), _outline(rel_path, after)
    if old and new:
        dropped = sorted(old.names - new.names)
        if dropped:
            shown = ", ".join(dropped[:20]) + (f" and {len(dropped) - 20} more" if len(dropped) > 20 else "")
            return f"this rewrite drops {len(dropped)} of its declarations: {shown}"
        for what, count in old.counts.items():
            if new.counts[what] < count:
                return f"this rewrite has {new.counts[what]} {what} where the file has {count}"
    elision = added_elision(after, before, rel_path)
    if elision:
        return (f"this rewrite abbreviates code at line {elision[0]} ({elision[1].strip()[:80]}; "
                "for a text that really ends in dots, write the character '\u2026')")
    placeholder = _placeholder_standing_in(before, after)
    if placeholder:
        return placeholder
    return ""


def _new_syntax_error(rel_path: str, before: str, after: str) -> tuple[str, int] | None:
    """``(message, line)`` when ``after`` no longer parses although ``before``
    did; ``None`` otherwise (unsupported language, or already broken).

    Python compiles; TS/TSX/JS/JSX go through the structural scanner in
    ``validation.frontend_source``, so an edit cannot corrupt a frontend file
    that was valid as generated.
    """
    if frontend_source.supports(rel_path):
        return frontend_source.new_syntax_error(before, after)
    if not rel_path.lower().endswith(".py"):
        return None
    try:
        compile(before, rel_path, "exec")
    except Exception:
        return None
    try:
        compile(after, rel_path, "exec")
    except SyntaxError as exc:
        return (exc.msg or "syntax error", exc.lineno or 0)
    except Exception:
        return None
    return None


# The ORM module every router star-imports. Breaking it does not break one
# file, it takes the whole application down, and the Phase 3 repair loop
# edits it often; a rollback catches that, but wastes the whole attempt.
_STRUCTURAL_MODULES = ("sql_alchemy.py", "pydantic_classes.py")
_IMPORT_SMOKE_TIMEOUT = 20
_IMPORT_REASON_CHARS = 600
# Not copied into the import probe's scratch copy: nothing a module import reads.
_IMPORT_PROBE_SKIP = ("node_modules", "__pycache__", ".git", "venv", ".venv", ".besser_*", "*.db")
# A file an edit tool creates: what open() gives under the usual 022 umask, so
# a container's non-root user can still read it (an atomic write's temp file is 0600).
_NEW_FILE_MODE = 0o644


def _commit_source(path: str, text: str, workspace: str) -> None:
    """Replace ``path`` with ``text`` in one rename.

    An existing file keeps its line endings: written with others, a user's file
    shows every line as changed after an edit of one.

    A reader sees the old file or the new one, never a prefix; a failure on
    the way (disk full, the worker killed) leaves the old file whole. An
    existing file keeps its permission bits (an executable script stays one).
    A link at ``path`` is replaced, never followed; a directory or special
    file there raises ``PermissionError``.
    """
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        info = None
    if info is not None and not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
        raise PermissionError(f"not a regular file: {path}")
    mode = stat.S_IMODE(info.st_mode) if info is not None and stat.S_ISREG(info.st_mode) else _NEW_FILE_MODE
    content = text.encode("utf-8")
    if info is not None and stat.S_ISREG(info.st_mode):
        with open_plain(path, "rb", root=workspace) as handle:
            content = with_endings_of(handle.read(), lf(content))
    write_atomic_plain_bytes(path, content, root=workspace, mode=mode)


def _names_a_package(error: str, workspace: str) -> bool:
    """The module an import lacks is a package, a database driver say: the server need not have it, the app does."""
    from besser.spec_driven_agent.validation.python_imports import (
        _EXTERNAL_IMPORT_ROOTS, _declared_dependency_roots, _is_declared,
    )

    missing = re.match(r"ModuleNotFoundError: No module named '(\w+)", error)
    return bool(missing) and (missing[1] in _EXTERNAL_IMPORT_ROOTS
                              or _is_declared(missing[1], _declared_dependency_roots(workspace), whole_name=True))


def _breaks_module_import(path: str, before: str, after: str,
                          workspace: str | None = None) -> str | None:
    """``reason`` when ``after`` makes a structural module unimportable.

    The same contract as ``_new_syntax_error``, one level up: an edit that
    leaves the file parseable but the module unimportable (a name used before
    definition, a relationship naming a property that no longer exists) is
    refused rather than written. Only judged when the module imported BEFORE
    the edit, so a file that was already broken can still be repaired.
    The probe imports a scratch copy of the module's folder, never the
    workspace, so nothing reading the workspace sees a candidate that is then
    refused. It runs sandboxed with no network; when it cannot be confined or
    the copy fails, it is skipped and the edit is allowed.
    """
    name = os.path.basename(path)
    if name not in _STRUCTURAL_MODULES:
        return None
    folder = os.path.dirname(path) or "."
    # The reason on one line: an error's own last line can be only a web address (Pydantic).
    probe = ("import sys, traceback\n"
             "try:\n"
             f"    import {name[:-3]}\n"
             "    try:\n"
             "        from sqlalchemy.orm import configure_mappers; configure_mappers()\n"
             "    except ImportError:\n"
             "        pass\n"
             "except NameError:\n"
             "    raise\n"  # one line, and before Python 3.12 only the interpreter adds the spelling it suggests
             "except Exception as error:\n"
             "    text = ''.join(traceback.TracebackException.from_exception(error).format_exception_only())\n"
             "    if isinstance(error, SyntaxError):\n"
             "        text = f'{type(error).__name__}: {error}'\n"
             f"    sys.exit(' '.join(text.split())[:{_IMPORT_REASON_CHARS}])\n")
    try:
        work = tempfile.mkdtemp(prefix="besser_import_probe_")
    except OSError as exc:  # e.g. the system temp folder is full; the workspace may not be
        logger.warning("write-time import check skipped, no scratch folder: %s", exc)
        return None
    scratch = os.path.join(work, "app")

    def imports(source: str) -> tuple[bool | None, str]:
        """Whether it imports, with the reason; ``None`` when this server cannot tell."""
        try:
            # Through open_plain_write: the probed code ran with this folder
            # writable and may have left a link where the module was.
            with open_plain_write(os.path.join(scratch, name), "w", root=work,
                                  encoding="utf-8", newline="\n") as handle:
                handle.write(source)
            result, why = retried(lambda env: run_confined(
                [sys.executable, "-c", probe], workspace=workspace or folder, writable=[work],
                cwd=scratch, timeout=_IMPORT_SMOKE_TIMEOUT, env=env,
            ), scratch, _safe_subprocess_env(), import_error)
            reason = "".join((result.stderr or "").strip().splitlines()[-1:])
            if why or _names_a_package(reason, workspace or folder):
                logger.warning("write-time import check of %s skipped: %s", name, why or reason)
                return None, ""
            return result.returncode == 0, reason
        except SandboxUnavailable as exc:
            logger.warning("write-time import check skipped, sandbox unavailable: %s", exc)
            return True, ""
        except Exception:
            # The probe itself failed; never turn that into a refusal.
            return True, ""

    try:
        try:
            copytree_plain(folder, scratch, _IMPORT_PROBE_SKIP)
        except OSError as exc:  # shutil.Error included
            logger.warning("write-time import check skipped, %s could not be copied: %s", folder, exc)
            return None
        was_ok, _ = imports(before)
        if not was_ok:
            return None
        # Judge what will actually land. A write finishes by repairing a
        # forgotten framework import, so an edit that only needs `Table` adding
        # to the sqlalchemy line must not be refused here - the two guards would
        # otherwise cancel out, the import one winning because it runs first.
        try:
            from besser.spec_driven_agent.repair.import_repair import repair_missing_imports

            repaired, _notes = repair_missing_imports(path, after, root=workspace)
        except Exception:
            repaired = after
        now_ok, reason = imports(repaired)
        return (reason or "the module no longer imports") if now_ok is False else None
    finally:
        shutil.rmtree(work, ignore_errors=True)


# Above this (old x new lines between the common head and tail) a whole line
# diff is too slow: 25M cells took ~0.25 s, 400M (20,000 lines) ~4 s. Each end
# of such a region is then diffed within _CHANGED_REGION_END_WINDOW lines.
_CHANGED_REGION_DIFF_MAX_CELLS = 30_000_000
_CHANGED_REGION_END_WINDOW = 200


def _first_hunk_length(old_part: list[str], new_part: list[str], context: int) -> int:
    """Leading lines of ``new_part`` through its first run of changes plus ``context``:
    all of it when no unchanged run longer than ``2 * context`` ends that run."""
    end = 0
    for tag, _i1, _i2, j1, j2 in SequenceMatcher(None, old_part, new_part, autojunk=False).get_opcodes():
        if tag != "equal":
            end = j2
        elif j1 and j2 - j1 > 2 * context:
            return min(end + context, len(new_part))
    return len(new_part)


def _changed_region(old: str, new: str, context: int = 2, cap: int = 60) -> str:
    """The lines of ``new`` that differ from ``old``, numbered, with
    ``context`` lines either side. Separate changes (an edit and the import
    the repair added for it) are shown as separate hunks. A region too large
    to diff shows the change at each end whole and marks the lines between
    as not compared."""
    old_lines, new_lines = old.split("\n"), new.split("\n")
    # The common head and tail are unchanged: diff only what lies between.
    shorter = min(len(old_lines), len(new_lines))
    head = 0
    while head < shorter and old_lines[head] == new_lines[head]:
        head += 1
    tail = 0
    while tail < shorter - head and old_lines[-1 - tail] == new_lines[-1 - tail]:
        tail += 1
    start = max(0, head - context)
    old_end = len(old_lines) - max(0, tail - context)
    new_end = len(new_lines) - max(0, tail - context)
    gap = "   ...|"
    if (old_end - start) * (new_end - start) > _CHANGED_REGION_DIFF_MAX_CELLS:
        window = _CHANGED_REGION_END_WINDOW
        first_end = start + _first_hunk_length(
            old_lines[start:start + window], new_lines[start:start + window], context)
        last_start = new_end - _first_hunk_length(
            old_lines[max(start, old_end - window):old_end][::-1],
            new_lines[max(start, new_end - window):new_end][::-1], context)
        if last_start <= first_end:
            spans = [(start, new_end)]
        else:
            spans = [(start, first_end), (last_start, new_end)]
            gap = f"   ...| (lines {first_end + 1}-{last_start} not compared)"
    else:
        matcher = SequenceMatcher(None, old_lines[start:old_end], new_lines[start:new_end], autojunk=False)
        spans = [(start + group[0][3], start + group[-1][4]) for group in matcher.get_grouped_opcodes(context)]
    rows = []
    for first, last in spans:
        if first >= last:
            continue
        if rows:
            rows.append(gap)
        rows += [f"{i + 1:>4}| {new_lines[i]}" for i in range(first, last)]
    if len(rows) > cap:
        rows = rows[:cap] + [f"   ...| ({len(rows) - cap} more changed lines)"]
    return "\n".join(rows)


_GUTTER_STRIPPED_NOTE = (
    "Your text carried read_file's 'NNN| ' line numbers; they were stripped "
    "before writing. Send the content itself, not the numbered display."
)


def _gutter_refusal(field: str, stray: tuple[int, str]) -> dict:
    """Refuse text carrying a line copied from read_file's numbered display.

    Uniform numbering is stripped (see ``_strip_line_numbers``). A lone copied
    line is usually context from past the selected range; stripped, it would
    duplicate the line it names.
    """
    index, line = stray
    return {
        "error": (
            f"Refused: {field} line {index} carries read_file's line-number gutter: "
            f"{line.strip()[:120]!r}. The 'NNN| ' prefix is display only, not file "
            f"content. No edit applied. Resend {field} with the code alone; a line "
            "shown outside the range you are replacing is already in the file, so "
            "leave it out rather than copying it."
        ),
        "rejection_kind": "line_number_prefix",
    }


class ToolExecutor:
    """
    Executes LLM tool calls in a sandboxed workspace.

    All file paths are resolved relative to the workspace and validated
    against path traversal.  Shell commands run with a timeout and their
    working directory locked to the workspace.

    Args:
        workspace: Absolute path to the output directory.
        domain_model: The BUML domain model.
        gui_model: Optional GUI model.
        agent_model: Optional agent model.
        agent_config: Optional agent config dict.
        openai_api_key: The run's own OpenAI key, if it has one: personalizes the agent of a web app.
        app_name: The project's name, given to the generators that show one (web app, React).
    """

    def __init__(
        self,
        workspace: str,
        domain_model: DomainModel | None = None,
        gui_model: Any = None,
        agent_model: Any = None,
        agent_config: dict | None = None,
        openai_api_key: str | None = None,
        quantum_circuit: Any = None,
        object_model: Any = None,
        bpmn_model: Any = None,
        nn_model: Any = None,
        per_write_diagnostics: bool = True,
        allow_shell: bool = False,
        app_name: str | None = None,
    ):
        self.workspace = _normalize_path_for_comparison(os.path.realpath(workspace))
        self.app_name = app_name
        self.readme = False  # packaging writes one for the whole output (ensure_run_instructions)
        self.allow_shell = allow_shell
        # The run's one shell: exported env and background processes carry
        # over between run_command calls; each command starts in the root. No process until first use.
        self._shell = ShellSession(self.workspace)
        # Seconds left in the run, set by the orchestrator; caps every command.
        self.time_left: Callable[[], float | None] | None = None
        # Serial number for spilled command logs (see _spill_command_output).
        self._command_log_count = 0
        self.domain_model = domain_model
        self.gui_model = gui_model
        self.agent_model = agent_model
        self.agent_config = agent_config
        self._openai_api_key = openai_api_key
        self.quantum_circuit = quantum_circuit
        self.object_model = object_model
        self.bpmn_model = bpmn_model
        self.nn_model = nn_model
        # Track files created by generators — used to warn if LLM overwrites them
        self._generator_files: set[str] = set()
        # Files the running app wrote under the backend during a shell command
        # (runbook.files_the_app_wrote): {path: [size, mtime_ns]}, left out of the output.
        self.command_app_files: dict[str, list[int]] = {}
        # Files a ``.besser_probe.py`` command read as a request body or upload (``@body.json``).
        self.probe_inputs: set[str] = set()
        # Delivered files a shell command changed by hand (reported, never a blocker).
        self.shell_edits = ShellEdits(workspace)
        # The large delivered folders an earlier run's commands filled, and this run's; set by the orchestrator.
        self.large_folders: Callable[[], tuple[dict[str, str], dict[str, str]]] | None = None
        # Folders ``_large_folders_note`` already named.
        self._large_folders_named: set[str] = set()
        # Called with each generator call's files and traced regions (the run
        # log's ``generator_output`` record); set by the orchestrator.
        self.on_generated: Callable[[dict], None] | None = None
        # Per generator output dir: when the call writing into it started.
        self._generation_started: dict[str, float] = {}
        # Per generator output dir: file stamps taken just before the
        # generator ran (see _gen_dir / _track_generated_files).
        self._pre_generation: dict[str, dict[str, tuple[int, int]]] = {}
        # Files write_file created this run: rewritten without the loss check.
        self._created_files: set[str] = set()
        # Consecutive failed modify_file attempts per path. Escalates the
        # error message from "not found" to "stop retyping old_text, read the
        # file".
        self._failed_modifies: dict[str, int] = {}
        # The old_text of the last miss per path. A byte-identical resend
        # cannot succeed.
        self._last_missed_old_text: dict[str, str] = {}
        # A turn's tool calls run on a thread pool: hold this while iterating
        # or evicting the shared rejection and read-view records below.
        self._bookkeeping_lock = threading.RLock()
        # Every rejected modify_file this run, (path, old_text, new_text) ->
        # times seen, and per path the highest repeat count; no-op calls
        # (old_text == new_text) count too. Only a successful edit on the path
        # clears these.
        self._rejected_edits: dict[tuple[str, str, str], int] = {}
        # The same TARGET refused again, whatever the draft: (path, anchor)
        # where anchor is old_text, or "lines N-M" for a range edit.
        self._rejected_targets: dict[tuple[str, str], int] = {}
        self._repeat_hits: dict[str, int] = {}
        # Per path, the count when that path's latest call repeated a rejected
        # edit, for the orchestrator's escalation (see ``last_repeat``). Kept
        # per path: one turn's calls on other paths must not clear it.
        self._repeat_reports: dict[str, int] = {}
        # Paths the orchestrator closed for the rest of the run -> reason.
        self._frozen_paths: dict[str, str] = {}
        # Files the model has actually SEEN this run: read, written, modified,
        # or inlined in the scaffold snapshot. A miss on any other path is a
        # quote from memory, and the reply says so first.
        self._known_paths: set[str] = set()
        # The stricter bar write_file needs to rewrite an existing file: every
        # line displayed (possibly over several windows), inlined or written in
        # full. A partial read or a one-line modify is not enough. With the digest
        # of what was seen: a command may have changed the file since.
        self._fully_seen: dict[str, str] = {}
        # Files seen whole whose last whole copy is no longer in the conversation.
        self._evicted_views: set[str] = set()
        self._read_coverage: dict[str, tuple[str, set[int]]] = {}
        # Finding replacement text in a file is not proof that an edit happened.
        # Receipts bind the exact request to the entire successful post-write
        # state. They are intentionally not inferred from resumed file contents.
        self._edit_receipts: dict[tuple[str, str, str, bool], str] = {}
        # A range edit names a server-issued read, not model-reconstructed old
        # code. Bind the visible lines to the resolved file and its full digest.
        # These capabilities deliberately expire on resume (read again).
        self._read_sequence = count(1)
        self._read_epoch = uuid4().hex[:12]
        # Reads per path, to catch a model crawling one file in tiny windows.
        self._read_counts: dict[str, int] = {}
        # path -> (start, end) of its last read, 0-based end-exclusive: a crawl continues it.
        self._last_read_spans: dict[str, tuple[int, int]] = {}
        self._read_views: dict[str, tuple[str, str, int, int]] = {}
        # Consecutive refused edits per path: the edit-recovery ladder's rung.
        self._edit_recovery: dict[str, int] = {}
        self.app_validator = None  # supplied by the orchestrator; no arbitrary command input
        self.requirement_citer = None  # validate_app citations; supplied by the orchestrator
        self.api_tester = None
        # Adds a component of BESSER's library to the generated frontend; supplied by the orchestrator.
        self.component_adder: Callable[[str], dict] | None = None
        # The hash of the current source, supplied by the orchestrator, and the hashes a passing
        # validate_app or test_api ran on: what credits an item closed on the model's word.
        self.source_revision = None
        self._passed_check_revisions: set[str] = set()
        self._per_write_diagnostics = per_write_diagnostics
        # Data contract from the domain model (id types, server-owned
        # fields). Every write_file/modify_file result carries the lint
        # findings for the new content, so the model sees a violation in
        # the SAME turn it wrote it — far cheaper than waiting for the
        # Phase 3 sweep to send it back with cold context.
        try:
            from besser.spec_driven_agent.validation.contract_checks import build_data_contract
            self._data_contract = build_data_contract(domain_model)
        except Exception:  # never let contract extraction break the executor
            self._data_contract = None
        # The run's work checklist (seeded from gap analysis via
        # ``set_tasks``). The LLM manages it through the ``task_list``
        # tool; the orchestrator's end_turn gate refuses to finish while
        # items are open.
        self._tasks: list[dict] = []
        self._autoclose_lock = threading.Lock()
        # MODIFY runs (set via ``enable_modify_guard``): every existing file is
        # part of the user's working app, so a rewrite of one over
        # _MODIFY_RUN_REWRITE_LINES must keep its code.
        self._modify_guard = False
        # Whole-application generators refused once the scaffold exists (#666).
        self._locked_generators: frozenset[str] = frozenset()
        # Per cross-file check: (finding, digests of the files it names) already
        # attached to a write. See _cross_file_findings.
        self._reported_findings: dict[str, set[tuple]] = {}
        # (path, offset, limit) -> (content digest, read_id, start, end) of a read
        # whose result is still in the conversation, and the request the last
        # read call answered with a stub. See _read_file_once; forget_shown_results.
        self._shown_reads: dict[tuple, tuple[str, str, int, int]] = {}
        self._last_stubbed_read: tuple | None = None
        # Requests answered with an outline (see _read_file): the same request again, even
        # after other reads in between (a batch), gets the whole file.
        self._outlined_reads: set[tuple] = set()
        # Characters of a read_file body the conversation has room for now, set
        # by the orchestrator per batch on a known served window (None: MAX_FILE_READ).
        self.result_chars_cap: int | None = None
        # The files a Phase 3 fix attempt may write (None: any), and the writes
        # outside them a call justified with ``needed_for``, for the trace.
        self._edit_scope: set[str] | None = None
        self.scope_widenings: list[dict] = []

    def set_edit_scope(self, allowed) -> None:
        """Limit the write tools to ``allowed`` paths and new files; None lifts the limit."""
        self._edit_scope = None if allowed is None else set(allowed)

    def _edit_scope_refusal(self, tool_name: str, rel_path: str, needed_for: str) -> dict | None:
        """The refusal of a write outside the edit scope, or None when it may run.

        A new file, or a call naming the blocker it is ``needed_for``, joins the scope.
        """
        scope = self._edit_scope
        if scope is None or rel_path in scope:
            return None
        if needed_for or not os.path.exists(os.path.join(self.workspace, rel_path)):
            scope.add(rel_path)
            if needed_for:
                self.scope_widenings.append({"tool": tool_name, "path": rel_path, "needed_for": needed_for[:300]})
            return None
        listed = sorted(scope)
        shown = ", ".join(listed[:_SCOPE_FILES_LISTED]) + (
            f" (+{len(listed) - _SCOPE_FILES_LISTED} more)" if len(listed) > _SCOPE_FILES_LISTED else "")
        return {"error": (
            f"{tool_name} refused: {rel_path} is outside this fix attempt. It may edit the files its "
            f"blockers name and the files those import or that import them ({shown}), and create new "
            f"files. If {rel_path} is needed to fix a listed blocker, resend this call with needed_for "
            "set to that blocker."
        )}

    def forget_shown_results(self) -> None:
        """The conversation no longer holds earlier tool results (compaction,
        eviction, a fresh repair conversation, a resume): show them in full."""
        self._shown_reads.clear()
        self._last_stubbed_read = None
        with self._bookkeeping_lock:
            self._outlined_reads.clear()
        self._reported_findings.clear()

    def forget_full_views(self, paths) -> None:
        """The conversation no longer shows these files whole: write_file needs a read first."""
        for path in map(self._rel_key, paths):
            if path in self._fully_seen:
                self._evicted_views.add(path)
            self._fully_seen.pop(path, None)
            self._read_coverage.pop(path, None)

    def keep_full_views(self, shown=()) -> None:
        """The conversation was replaced and shows only the files ``shown`` whole."""
        kept = set(map(self._rel_key, shown))
        self.forget_full_views([path for path in {*self._fully_seen, *self._read_coverage} if path not in kept])

    def close(self) -> None:
        """End the run's shell session; every process it holds is killed."""
        self._shell.close()

    def stop_shell_processes(self, before: str = "the harness re-checked the workspace") -> None:
        """Before a harness validation sweep or a generator: nothing the model left running
        (a dev server writing build output, a watcher) may overlap it."""
        self._shell.stop_processes(f"the shell session was ended before {before}")

    def enable_modify_guard(self) -> None:
        """Turn on the edit-first guardrail (modify runs only)."""
        self._modify_guard = True

    def update_generator_files(self, written: list[str], removed: list[str]) -> None:
        """Follow a regeneration: the scaffold guard protects what it wrote, not what it deleted."""
        self._generator_files.update(written)
        self._generator_files.difference_update(removed)

    def lock_generators(self, names) -> None:
        """Refuse these generators from now on (added to any already locked):
        re-running one would regenerate the app over every edit made since."""
        self._locked_generators |= frozenset(names)

    @property
    def locked_generators(self) -> frozenset[str]:
        return self._locked_generators

    def set_scaffold_family(self, family: str | None, instructions: str = "") -> None:
        """Record which framework the Phase-1 scaffold committed to.

        Used by the per-write lint: content that imports a RIVAL framework
        (a Flask rewrite of a FastAPI scaffold) gets an immediate warning —
        the free tier's framework-switch habit, caught at write time
        instead of after the run burned its budget.
        """
        self._scaffold_family = family
        self._scaffold_instructions = instructions

    def _framework_switch_warning(self, rel_path: str, content: str) -> str | None:
        from besser.spec_driven_agent.planning.stack_metadata import effective_rivals

        family = getattr(self, "_scaffold_family", None)
        # Shares one rule with Phase 3 so a user who asked for Flask is not
        # warned at write time and then blocked at validation for the same file.
        rivals = effective_rivals(family, getattr(self, "_scaffold_instructions", ""))
        if not rivals or not rel_path.endswith(".py"):
            return None
        for rival in rivals:
            if re.search(rf"^[^\S\n]*(?:from|import)\s+{rival}\b", content, re.MULTILINE):
                return (
                    f"FRAMEWORK SWITCH: this file imports {rival}, but the "
                    f"scaffold is {family} — a HARD constraint violation. "
                    f"Extend the existing {family} app; do not rewrite it "
                    f"in {rival}."
                )
        return None

    def set_tasks(self, tasks: list) -> None:
        """Seed the checklist (one entry per gap-analysis task).

        An entry may be a plain string, or a dict ``{"text": ...,
        "verify": callable}``. A deterministic verifier must pass before the
        item closes. Without one, the item closes on the model's word. An
        ``"evidence"`` callable is what the verifier cannot show (a test that
        ran): until it passes, a closed item is implemented, not verified.
        """
        self._tasks = []
        for i, t in enumerate(tasks or []):
            if isinstance(t, dict):
                text = str(t.get("text", "")).strip()
                verify = t.get("verify")
                kind = t.get("kind")
                planning_notes = [note for note in (t.get("planning_notes") or []) if isinstance(note, str)]
                action = t.get("_action_contract")
                evidence = t.get("evidence")
            else:
                text, verify, evidence = str(t).strip(), None, None
                kind = None
                planning_notes = []
                action = None
            if text:
                self._tasks.append(
                    {"id": len(self._tasks) + 1, "text": text,
                     "done": False, "verify": verify,
                     **({"evidence": evidence} if evidence is not None else {}),
                     "verification": "unverified",
                     "files": task_paths(text),
                     **({"kind": kind} if isinstance(kind, str) and kind else {}),
                     **({"planning_notes": planning_notes} if planning_notes else {}),
                     **({"_action_contract": list(action)} if action else {}),
                     **({"unchecked": True} if isinstance(t, dict) and t.get("unchecked") is True else {}),
                     # What a planned step delivers: the judge confirms the step through them.
                     **({"requirements": list(t["requirements"])} if isinstance(t, dict) and t.get("requirements") else {}),
                     "blocked": False}
                )

    def autoclose_verified_tasks(self) -> list[dict]:
        """Close open items whose deterministic verifier now passes.

        A task with a real verifier does not need the model to argue for it:
        the harness can see the endpoint is implemented, and checklist
        bookkeeping otherwise costs more turns than the edits. Checking here
        also means a model that never learns the checklist protocol still gets
        credit for what it built. Any other item closes only on the model's word.
        """
        closed = []
        for task in self._tasks:
            verify = task.get("verify")
            if verify is None or task.get("done") or task.get("dropped"):
                continue
            try:
                passed = bool(verify())
            except Exception:
                continue
            if not passed:
                continue
            # Writes finish in parallel threads and each calls this: claim
            # the item under the lock so only one of them reports closing it.
            with self._autoclose_lock:
                if task.get("done") or task.get("dropped"):
                    continue
                task.update(done=True, verification=_checked(task), blocked=False)
                task.pop("blocked_reason", None)
            closed.append({"id": task["id"], "label": _task_label(task["text"])})
        return closed

    def close_finished_blocked_tasks(self) -> list[dict]:
        """Close blocked items without a check whose every named file has been written, one of them
        deleted after the block and still gone: the deletion it was blocked on is done. An edit
        after the block shows nothing (another item's work writes the same file). Nothing checked it,
        so it stays ``unverified`` and keeps its ``blocked_reason`` for the report."""
        closed = []
        with self._autoclose_lock:
            for task in self._tasks:
                files, deleted = task.get("files") or (), task.get("deleted") or ()
                after_block = deleted[task.get("blocked_at_deleted", len(deleted)):]
                if (task.get("blocked") and task.get("verify") is None and files
                        and all(rel in (task.get("written") or ()) for rel in files)
                        and any(not os.path.lexists(os.path.join(self.workspace, rel)) for rel in after_block)):
                    task.update(done=True, blocked=False, verification="unverified")
                    closed.append(task)
        return closed

    def settle_evidence(self) -> list[dict]:
        """Set each closed item's verification from its evidence now; return those it does not verify."""
        missing = []
        for task in self._tasks:
            if task.get("evidence") is None or not task["done"] or task.get("dropped"):
                continue
            task["verification"] = _checked(task)
            if task["verification"] != "verified":
                missing.append(task)
        return missing

    def _note_task_write(self, rel_path: str, *, deleted: bool = False) -> None:
        """Record an edit that changed ``rel_path`` on every open item whose text
        names it: reported with the item, never a reason to close it. A deletion
        is also recorded under ``deleted``: what a request that removes a file did."""
        with self._autoclose_lock:
            for task in self._tasks:
                if not task["done"] and rel_path in (task.get("files") or ()):
                    if rel_path not in task.setdefault("written", []):
                        task["written"].append(rel_path)
                    if deleted and rel_path not in task.setdefault("deleted", []):
                        task["deleted"].append(rel_path)
        self.drop_stale_check_credits()

    def task_writes(self) -> dict[int, list[str]]:
        """Each item's recorded edits, for :meth:`restore_task_writes` after a rollback."""
        return {t["id"]: list(t["written"]) for t in self._tasks if "written" in t}

    def restore_task_writes(self, marks: dict[int, list[str]]) -> None:
        """Forget the edits a rollback discarded: keep only those recorded at ``marks``."""
        with self._autoclose_lock:
            for task in self._tasks:
                if task["id"] in marks:
                    task["written"] = list(marks[task["id"]])
                else:
                    task.pop("written", None)

    def check_credits(self) -> set[int]:
        """The items the agent's own passing check verified, for :meth:`restore_check_credits`."""
        return {t["id"] for t in self._tasks if t.get("check_credit")}

    def restore_check_credits(self, marks: set[int]) -> None:
        """Take back what a check of a tree a rollback discarded verified: that tree does not ship."""
        for task in self._tasks:
            if task.get("check_credit") and task["id"] not in marks:
                task.pop("check_credit")
                task["verification"] = "unverified"

    def reopen_unverifiable_tasks(self) -> list[int]:
        """Re-run verifiers on completed items and reopen those that now fail.

        Restoring the pre-Phase-3 tree undoes the code but not the checklist,
        so work Phase 3 implemented would otherwise stay done/verified over
        restored stubs. Only items with a deterministic verifier can be
        re-judged; other completions are left alone rather than guessed at.
        """
        reopened = []
        for task in self._tasks:
            verify = task.get("verify")
            if verify is None or not task.get("done") or task.get("dropped"):
                continue
            try:
                still_true = bool(verify())
            except Exception:
                still_true = False
            if not still_true:
                task.update(done=False, verification="unverified", blocked=False)
                task.pop("blocked_reason", None)
                reopened.append(task["id"])
        return reopened

    def task_snapshot(self) -> list[dict]:
        """Return the serializable checklist state for crash recovery.

        Verifier callables are process-local and intentionally excluded. The
        orchestrator supplies freshly reconstructed deterministic verifiers to
        :meth:`restore_tasks` when resuming.
        """
        return [
            {"id": t["id"], "text": t["text"], "done": bool(t["done"]),
             **({"has_verifier": True} if t.get("verify") else {}),
             "blocked": bool(t.get("blocked")),
             "verification": t.get("verification", "unverified"),
             **{key: t[key] for key in ("blocked_reason", "dropped", "planning_notes", "kind", "written", "deleted", "_action_contract", "unchecked", "check_credit", "added", "requirements") if key in t}}
            for t in self._tasks
        ]

    def restore_tasks(
        self,
        snapshot: list[dict],
        verification_tasks: list[dict] | None = None,
    ) -> None:
        """Restore a checkpointed checklist without reopening completed work."""
        seeded = {
            str(item.get("text", "")).strip(): item
            for item in (verification_tasks or [])
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        }
        restored: list[dict] = []
        for item in snapshot or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            raw_id = item.get("id")
            task_id = (
                raw_id
                if isinstance(raw_id, int) and raw_id > 0
                else len(restored) + 1
            )
            restored.append({
                "id": task_id,
                "text": text,
                "done": item.get("done") is True,
                "verify": seeded.get(text, {}).get("verify"),
                **({"evidence": seeded[text]["evidence"]} if seeded.get(text, {}).get("evidence") else {}),
                "blocked": item.get("blocked") is True,
                "verification": item.get("verification", "unverified"),
                "files": task_paths(text),
                **{key: item[key] for key in ("blocked_reason", "dropped", "planning_notes", "kind", "written", "deleted", "_action_contract", "unchecked", "check_credit", "added", "requirements") if key in item},
            })
        self._tasks = restored

    def evidence_snapshot(self) -> dict:
        """The paths the model has seen this run, for a checkpoint; those seen whole with their digest."""
        return {"known_paths": sorted(self._known_paths),
                "full_views": dict(sorted(self._fully_seen.items())),
                "evicted_views": sorted(self._evicted_views)}

    def restore_evidence(self, snapshot: dict) -> None:
        """Restore :meth:`evidence_snapshot`. A file changed since then is no longer seen whole."""
        self._known_paths.update(p for p in snapshot.get("known_paths") or [] if isinstance(p, str))
        self._evicted_views.update(p for p in snapshot.get("evicted_views") or [] if isinstance(p, str))
        full_views = snapshot.get("full_views")
        for path, digest in (full_views if isinstance(full_views, dict) else {}).items():
            if digest and digest == self._named_file_digest(path):
                self._fully_seen[path] = digest
            else:
                self._evicted_views.add(path)

    def open_tasks(self) -> list[dict]:
        """Checklist items still to do.

        A BLOCKED item is excluded: the model recorded it as work it cannot
        finish, so it no longer holds the end-turn gate. It is reported through
        :meth:`blocked_tasks` instead.
        """
        return [t for t in self._tasks if not t["done"] and not t.get("blocked")]

    def blocked_tasks(self) -> list[dict]:
        """Unresolved items the model recorded as blocked."""
        return [t for t in self._tasks if t.get("blocked")]

    def unverified_tasks(self) -> list[dict]:
        """Implemented checklist items whose acceptance has not been checked."""
        return [t for t in self._tasks if t["done"] and not t.get("dropped")
                and t.get("verification", "unverified") != "verified"]

    @staticmethod
    def _requested_task_ids(args: dict) -> tuple[list[int], list]:
        """Ids from ``ids=[...]`` or a single ``id=N``; also the unusable ones.

        Accepting a list is the point: marking items done one per turn made
        bookkeeping 40% of all turns across a 10-run batch (83% in the worst
        run), because every turn pays a full prompt prefill.
        """
        raw = args.get("ids")
        if raw is None:
            single = args.get("id")
            raw = [] if single is None else [single]
        elif not isinstance(raw, (list, tuple)):
            raw = [raw]
        ids: list[int] = []
        bad: list = []
        for value in raw:
            task_id = _task_id(value)
            if task_id is None:
                bad.append(value)
            else:
                ids.append(task_id)
        seen, unique = set(), []
        for i in ids:                        # keep order, drop repeats
            if i not in seen:
                seen.add(i)
                unique.append(i)
        return unique, bad

    @staticmethod
    def _listed_task(task: dict) -> dict:
        """One row of action='list': full text only where the work is still owed."""
        status = ("dropped" if task.get("dropped") else "blocked" if task.get("blocked")
                  else "done" if task["done"] and task.get("verification") == "verified"
                  else "implemented" if task["done"] else "open")
        verification = task.get("verification", "unverified")
        row: dict = {"id": task["id"]}
        if status in ("open", "blocked"):
            row["text"] = task["text"]
        else:
            row["label"] = _task_label(task["text"])
        row["status"] = status
        # Implied by status except for an implemented item's evidence check.
        if verification != ("verified" if status == "done" else "unverified"):
            row["verification"] = verification
        if status == "open" and task.get("planning_notes"):
            row["planning_notes"] = task["planning_notes"]
        if task.get("dropped"):
            row["reason"] = task["dropped"]
        elif task.get("blocked_reason"):
            row["reason"] = task["blocked_reason"]
        return row

    def _task_list(self, args: dict) -> dict:
        """``{done, add, drop, blocked}``, any combination; none lists the checklist.

        The earlier ``action=...`` shape (``_TASK_LIST_ACTION_ARGUMENTS``) is still accepted.
        """
        if "action" not in args:
            # An empty array is a field left unused: models fill every optional one.
            verbs = {verb: args.get(field) for verb, field in (
                ("done_ids", "done"), ("add_texts", "add"), ("drop", "drop"), ("blocked", "blocked"))
                if args.get(field) not in (None, [])}
            result = self._do_mixed(verbs) if verbs else self._task_list({"action": "list"})
            # Once per result, as labels: the conversation re-sends every result.
            result.get("results", {}).get("done", {}).pop("open_items", None)
            result["open_items"] = [{"id": t["id"], "label": _task_label(t["text"])} for t in self.open_tasks()]
            return result
        # Its arrays are not in the schema, so the provider did not decode them.
        args = coerce_to_schema(args, _TASK_LIST_ACTION_SCHEMA)
        action = args.get("action")
        if action == "list":
            return {
                "tasks": [self._listed_task(t) for t in self._tasks],
                "open": len(self.open_tasks()),
                "unverified": len(self.unverified_tasks()),
            }
        if action == "done":
            return self._do_done(args)
        if action == "blocked":
            return self._do_blocked(args)
        if action == "drop":
            return self._do_drop(args)
        if action == "add":
            return self._do_add(args)
        if action == "mixed":
            return self._do_mixed(args)
        return {"error": f"Unknown action '{action}'. Use list | done | add | drop | blocked | mixed."}

    def _do_done(self, args: dict) -> dict:
        """action='done' — also the `done_ids` verb inside a mixed call.

        An item with a deterministic verifier closes only when it passes; any
        other item closes on the model's word. What nothing confirmed is
        reported as such at validation, never as a defect.
        """
        if args.get("ids") is None and args.get("id") is None:
            # The reply names closed items `done_ids`.
            args = {**args, "ids": args.get("done_ids")}
        ids, bad = self._requested_task_ids(args)
        if not ids:
            return {"error": (
                "done requires item ids (integers). Call task_list with no fields to see ids."
                + (f" Not integers: {bad}." if bad else "")
            )}

        done: list[int] = []
        refused: list[dict] = []
        unknown: list[int] = []
        unchecked: list[int] = []  # closed here on the model's word, with no passing check of this source
        checked_revision: str | None = None  # hashed once, when a close on the model's word needs it
        by_id = {t["id"]: t for t in self._tasks}

        for task_id in ids:
            t = by_id.get(task_id)
            if t is None:
                unknown.append(task_id)
                continue
            if t["done"]:
                done.append(task_id)
                continue
            verify = t.get("verify")
            if verify is not None:
                try:
                    verified = bool(verify())
                    reason = "its check still fails"
                except Exception as exc:
                    verified = False
                    reason = f"verification could not run ({type(exc).__name__}): {str(exc)[:300]}"
                if not verified:
                    refused.append({"id": task_id, "reason": reason})
                    continue
                t["verification"] = _checked(t)
            elif _closes_on_word(t):
                if checked_revision is None:
                    checked_revision = self._checked_source_revision() or ""
                if checked_revision:
                    # A passing check ran on this source: after the item's edits.
                    t.update(verification="verified", check_credit=checked_revision)
                else:
                    unchecked.append(task_id)
            t["done"] = True
            t["blocked"] = False
            t.pop("blocked_reason", None)
            done.append(task_id)

        remaining = self.open_tasks()
        result: dict = {
            "status": "done" if done else "refused",
            "done_ids": done,
            "verified_ids": [task_id for task_id in done if by_id[task_id].get("verification") == "verified"],
            "unverified_ids": [task_id for task_id in done if by_id[task_id].get("verification") != "verified"],
            "open_remaining": len(remaining),
            # Labels, not full text: the conversation re-sends every result.
            "open_items": [{"id": r["id"], "label": _task_label(r["text"])} for r in remaining],
        }
        if len(ids) == 1:
            result["id"] = ids[0]
        if refused:
            result["refused"] = refused
            result["advice"] = (
                "The harness re-runs these checks after every edit and closes an item "
                "itself once its check passes: make the change rather than calling done again."
            )
        if unknown:
            result["unknown_ids"] = unknown
        if unchecked and self.source_revision is not None and (self.app_validator or self.api_tester):
            # Said once per item: only a close changes an item from open to done.
            result["check_needed"] = (
                f"No passing check ran on the source as it is now, so item(s) {', '.join(map(str, unchecked))} "
                "are closed with no check. Call validate_app or rerun a test_api workflow now: a pass marks "
                "them verified. Without one, the run report lists them as closed with no check."
            )

        if not done:
            # ``_result_status`` treats an outcome as an error ONLY when the
            # payload carries an "error" key, and the loop guards, tracing
            # and "don't re-attempt" memory all depend on seeing a call that
            # accepted nothing as one. `advice` already says what to do next.
            parts = [f"Task {item['id']} is NOT done - {item['reason']}." for item in refused]
            parts += [f"No task with id {task_id}. Call task_list with no fields to see ids." for task_id in unknown]
            if parts:
                result["error"] = " ".join(parts)
        return result

    def _do_blocked(self, args: dict) -> dict:
        """action='blocked' — also one entry of the `blocked` list inside a mixed call."""
        ids, bad = self._requested_task_ids(args)
        reason = str(args.get("reason") or "").strip()
        if not ids or bad or not reason:
            return {"error": "blocked requires an item id and a non-empty reason explaining what remains unresolved."}
        by_id = {t["id"]: t for t in self._tasks}
        if any(task_id not in by_id for task_id in ids):
            return {"error": "Unknown task id. Call task_list with no fields to see ids."}
        for task_id in ids:
            task = by_id[task_id]
            task.pop("dropped", None)
            task.update(done=False, blocked=True, blocked_reason=reason[:2000], verification="unverified",
                        blocked_at_deleted=len(task.get("deleted", ())))
        return {"status": "blocked", "blocked_ids": ids, "reason": reason[:2000], "open": len(self.open_tasks())}

    def _do_drop(self, args: dict) -> dict:
        """action='drop' — also one entry of the `drop` list inside a mixed call.

        The honest exit for an item the user never asked for. Without
        it the end-turn gate leaves only a false 'done'.
        """
        task_id = _task_id(args.get("id"))
        reason = str(args.get("reason") or "").strip()
        if task_id is None or not reason:
            return {"error": (
                "drop requires an item `id` (an integer) and a non-empty `reason` "
                "saying why the user did not ask for it."
            )}
        for t in self._tasks:
            if t["id"] != task_id:
                continue
            # An item the harness's own check closed may still be one the user did not ask for.
            if t["done"] and (t.get("dropped") or t.get("verify") is None):
                return {"error": f"Task {task_id} is already closed."}
            t["done"] = True
            t["dropped"] = reason
            t["blocked"] = False
            t.pop("blocked_reason", None)
            logger.info("Checklist item %d dropped (%s): %r", task_id, reason, t["text"][:80])
            return {"status": "dropped", "id": task_id, "open": len(self.open_tasks())}
        return {"error": f"Unknown task id {task_id}. Call task_list with no fields to see ids."}

    def _do_add(self, args: dict) -> dict:
        """action='add' — also the `add_texts` verb inside a mixed call.

        `texts` appends several in one call (one add per turn wastes turns,
        as with ``done``); `text` keeps the single shape existing prompts and
        checkpoints use.
        """
        raw = args.get("texts")
        batched = isinstance(raw, list)
        if not batched:
            raw = [args.get("text")]
        items = [t.strip() for t in raw if isinstance(t, str) and t.strip()]
        if not items:
            return {"error": (
                "add requires at least one non-empty item text."
            )}
        ids: list[int] = []
        appended: set[int] = set()
        listed = bool(self._tasks)
        for text in items:
            # Same item already listed (case, whitespace, trailing period
            # aside): hand back its id rather than a second copy the model
            # will later notice and work through again.
            key = " ".join(text.lower().split()).rstrip(".")
            existing = next(
                (t for t in self._tasks
                 if " ".join(t["text"].lower().split()).rstrip(".") == key),
                None,
            )
            if existing is not None:
                ids.append(existing["id"])
                continue
            new_id = max((t["id"] for t in self._tasks), default=0) + 1
            # ``added``: the model's item, reported apart from the planned ones.
            self._tasks.append({"id": new_id, "text": text, "done": False, "files": task_paths(text),
                                "added": True})
            ids.append(new_id)
            appended.add(new_id)
        note = {"note": _ADD_TO_LISTED_NOTE} if listed and appended else {}
        if batched:
            return {"status": "added", "ids": ids, "open": len(self.open_tasks()), **note}
        # Single-item shape unchanged, including the "exists" status a
        # caller may branch on.
        only = ids[0]
        return {
            "status": "added" if only in appended else "exists",
            "id": only,
            "open": len(self.open_tasks()),
            **note,
        }

    def _do_mixed(self, args: dict) -> dict:
        """action='mixed' — several checklist verbs in ONE call.

        Mixing a ``done`` and an ``add`` in the same turn would otherwise need
        two calls (plus often a ``list``) because ``action`` is a single enum.
        Each verb here
        reuses the EXACT single-action handler that ``action='done'`` /
        ``'add'`` / ``'drop'`` / ``'blocked'`` calls, so every gate
        (deterministic verifiers, drop's and blocked's reason requirement)
        still applies per item, unchanged.

        The response nests each verb's own result under ``results`` so a
        model can tell which parts succeeded and which were refused: a mixed
        call that half-succeeds carries no top-level ``error`` (real progress
        happened, the same convention a partial ``done`` batch already uses)
        but still shows the failing verb's own error underneath.
        """
        done_ids = args.get("done_ids")
        add_texts = args.get("add_texts")
        drop_items = args.get("drop")
        blocked_items = args.get("blocked")
        if done_ids is None and add_texts is None and drop_items is None and blocked_items is None:
            return {"error": (
                "action='mixed' requires at least one of `done_ids`, `add_texts`, "
                "`drop`, or `blocked`. Use the single-verb actions to do just one thing."
            )}

        results: dict[str, dict] = {}
        succeeded = False
        failed = False

        def _record(verb: str, sub: dict) -> None:
            nonlocal succeeded, failed
            results[verb] = sub
            if self._result_status(sub) == "error":
                failed = True
            else:
                succeeded = True

        if done_ids is not None:
            _record("done", self._do_done({"ids": done_ids}))

        if add_texts is not None:
            _record("add", self._do_add({"texts": add_texts}))

        if drop_items is not None:
            if not isinstance(drop_items, list) or not drop_items:
                _record("drop", {"error": "`drop` must be a non-empty list of {id, reason} objects."})
            else:
                dropped_ids: list[int] = []
                errors: list[str] = []
                for item in drop_items:
                    sub = self._do_drop(item if isinstance(item, dict) else {})
                    if self._result_status(sub) == "error":
                        errors.append(sub.get("error", "drop failed"))
                    else:
                        dropped_ids.append(sub["id"])
                # ``_result_status`` only recognizes a singular "error" key, so
                # a verb where EVERY entry failed must carry one too, or the
                # harness (and _record's own success/failure split) would
                # misread total failure here as success.
                _record("drop", {
                    "dropped_ids": dropped_ids,
                    **({"errors": errors} if errors else {}),
                    **({"error": " | ".join(errors)} if errors and not dropped_ids else {}),
                })

        if blocked_items is not None:
            if not isinstance(blocked_items, list) or not blocked_items:
                _record("blocked", {"error": "`blocked` must be a non-empty list of {id, reason} objects."})
            else:
                blocked_ids: list[int] = []
                errors: list[str] = []
                for item in blocked_items:
                    sub = self._do_blocked(item if isinstance(item, dict) else {})
                    if self._result_status(sub) == "error":
                        errors.append(sub.get("error", "blocked failed"))
                    else:
                        blocked_ids.extend(sub.get("blocked_ids", []))
                _record("blocked", {
                    "blocked_ids": blocked_ids,
                    **({"errors": errors} if errors else {}),
                    **({"error": " | ".join(errors)} if errors and not blocked_ids else {}),
                })

        result: dict = {
            "status": "ok" if succeeded and not failed else "partial" if succeeded else "refused",
            "results": results,
            "open": len(self.open_tasks()),
        }
        if not succeeded:
            parts = []
            for verb, sub in results.items():
                if sub.get("error"):
                    parts.append(f"{verb}: {sub['error']}")
                elif sub.get("errors"):
                    parts.append(f"{verb}: " + " | ".join(sub["errors"]))
            result["error"] = " ".join(parts) if parts else "Nothing in this mixed task_list call was accepted."
        return result

    def _contract_warnings(self, rel_path: str, content: str) -> str | None:
        """Lint freshly-written content against the model's data contract."""
        switch = self._framework_switch_warning(rel_path, content)
        if self._data_contract is None:
            return switch
        try:
            from besser.spec_driven_agent.validation.contract_checks import format_findings, lint_file
            findings = lint_file(rel_path, content, self._data_contract)
        except Exception:
            return switch
        if not findings:
            return switch
        note = (
            "DATA-CONTRACT VIOLATIONS in the content you just wrote — "
            "fix them now, while you still have the file in context:\n"
            + format_findings(findings)
        )
        return f"{switch}\n{note}" if switch else note

    def _repair_imports(self, rel_path: str, content: str) -> tuple[str, list[str]]:
        """``content`` with a forgotten framework import added, and the notes
        for the result's ``auto_imports``. Called before the write, so the
        receipt and snippet describe what lands on disk. An ORM module that
        stops importing kills every router that star-imports it.

        Silent on failure: this is a convenience, and Phase 3 remains the
        backstop.
        """
        try:
            from besser.spec_driven_agent.repair.import_repair import repair_missing_imports

            repaired, notes = repair_missing_imports(rel_path, content, root=self.workspace)
            if not notes or repaired == content:
                return content, []
            return repaired, notes
        except Exception:
            logger.debug("import repair failed on %s", rel_path, exc_info=True)
            return content, []

    def _append_write_feedback(
        self,
        result: dict,
        rel_path: str,
        content: str,
    ) -> None:
        """Attach bounded contract and parser feedback to a successful write."""
        warnings = self._contract_warnings(rel_path, content)
        if warnings:
            result["contract_warnings"] = warnings
        if not self._per_write_diagnostics:
            return
        try:
            from besser.spec_driven_agent.validation.write_diagnostics import diagnose_written_content

            diagnostics = diagnose_written_content(rel_path, content, workspace=self.workspace)
            if rel_path.endswith(".py"):
                # A schema edit can break untouched routers. Report those
                # consumers immediately, not only at final validation.
                from besser.spec_driven_agent.validation.python_source import _create_schema_router_mismatches

                diagnostics.extend(self._cross_file_findings("project-contract", rel_path, content, [{
                    "source": "project-contract", "severity": "error",
                    "code": "schema-consumer-mismatch", "message": message,
                } for message in _create_schema_router_mismatches(self.workspace)]))
        except Exception:
            diagnostics = []
        if rel_path.endswith((".py", ".js", ".jsx", ".ts", ".tsx")):
            try:
                from besser.spec_driven_agent.validation.frontend_schema import collect_frontend_schema_diagnostics

                diagnostics.extend(self._cross_file_findings("frontend-schema", rel_path, content,
                    collect_frontend_schema_diagnostics(self.workspace, changed_path=rel_path, content=content)))
            except Exception:
                # An optional cross-file check must not erase parser findings
                # already collected for the successful write.
                logger.debug("Frontend/schema write diagnostics failed", exc_info=True)
            try:
                from besser.spec_driven_agent.validation.api_call_shapes import collect_api_call_diagnostics

                diagnostics.extend(self._cross_file_findings("api-call", rel_path, content,
                    collect_api_call_diagnostics(self.workspace, changed_path=rel_path, content=content)))
            except Exception:
                logger.debug("API call shape write diagnostics failed", exc_info=True)
        if diagnostics:
            result["diagnostics"] = diagnostics
            result["diagnostic_message"] = (
                "The content was written, but diagnostics found errors. Fix them "
                "now while this file is still in context."
            )
            if any("in_other_files" in item for item in diagnostics):
                result["diagnostic_message"] += (
                    " A finding with in_other_files is fixed in the files it names; "
                    "it is reported once, not after every write."
                )

    def _cross_file_findings(self, source: str, rel_path: str, content: str,
                             findings: list[dict]) -> list[dict]:
        """The workspace-wide findings worth attaching to this write.

        One about the written file (it names the file, or the file declares
        the schema it names) is always kept. Any other is kept only the first
        time it is seen at the current content of the files it names, so an
        unrelated write does not carry it again; a finding that goes away and
        comes back is new again.
        """
        reported = self._reported_findings.setdefault(source, set())
        present: set[tuple] = set()
        kept: list[dict] = []
        for finding in findings:
            message = finding.get("message", "")
            named = sorted(set(_NAMED_SOURCE_PATH_RE.findall(message)))
            schema = _UNDEFINED_FIELD_SCHEMA_RE.search(message)
            about_this_file = rel_path in named or bool(
                schema and re.search(rf"^class {schema.group(1)}\b", content, re.MULTILINE))
            key = (message, tuple(self._named_file_digest(path) for path in named))
            present.add(key)
            if about_this_file or key not in reported:
                others = [path for path in named if path != rel_path]
                kept.append({**finding, "in_other_files": others} if others else finding)
        self._reported_findings[source] = present
        return kept[:_CROSS_FILE_FINDINGS_MAX]

    def _named_file_digest(self, rel_path: str) -> str:
        """Content digest of a workspace file a finding names; "" when unreadable."""
        try:
            with open_plain(self._safe_path(rel_path), "r", root=self.workspace, encoding="utf-8") as handle:
                return self._content_digest(handle.read())
        except (OSError, ValueError, UnicodeDecodeError):
            return ""

    def _require_domain_model(self, tool_name: str) -> dict | None:
        """Return an error dict if no domain model is loaded, else None.

        Called at the top of every handler that needs ``self.domain_model``.
        Surfaces a clear "you can't do this without a ClassDiagram" error
        to the LLM instead of raising an AttributeError mid-handler.
        """
        if self.domain_model is None:
            return {
                "error": (
                    f"{tool_name} requires a domain model (ClassDiagram) "
                    "but this project does not include one. Skip this tool "
                    "and use write_file / run_command instead."
                ),
            }
        return None

    @staticmethod
    def _result_status(payload: dict[str, Any]) -> ToolExecutionStatus:
        """Classify a handler payload without relying on its presentation."""
        if (
            payload.get("error") is not None
            or payload.get("status") == "error"
            or payload.get("success") is False
        ):
            return "error"
        if payload.get("skipped") is True or payload.get("status") == "skipped":
            return "skipped"
        return "ok"

    def execute_typed(
        self, tool_name: str, arguments: dict, *, offered_tools: list[dict] | None = None
    ) -> ToolExecutionResult:
        """Execute a tool and return a machine-readable harness outcome.

        Handler failures stay data, never exceptions. The model-facing payload
        is deliberately unchanged; only the harness gains an explicit
        ``ok | error | skipped`` status.
        """
        # The shell gate is enforced HERE, not only in the advertised tool list.
        # `get_tools_for(allow_shell=False)` filters the menu, but the handler
        # table still holds these two and a model can name one anyway — on an
        # OpenAI-compatible endpoint the tool name comes verbatim out of the
        # model's output, and the Phase-3 fix prompt names `run_command`
        # unconditionally. Filtering the menu is not a gate; refusing is.
        if tool_name in _SHELL_TOOL_NAMES and not self.allow_shell:
            logger.warning(
                "Refused %s: shell tools are disabled for this run", tool_name,
            )
            return ToolExecutionResult("error", {
                "error": (
                    f"{tool_name} is not available in this run. Shell access is "
                    "disabled. Use the file tools (write_file / modify_file) "
                    "instead — do not try to run commands."
                ),
            })

        # Same reasoning as the shell gate: the toolset no longer offers these,
        # but a model can still name one.
        if tool_name in self._locked_generators:
            logger.warning("Refused %s: the application scaffold already exists", tool_name)
            return ToolExecutionResult("error", {
                "error": (
                    f"{tool_name} is not available: the application is already "
                    "generated, and running it again would overwrite every edit "
                    "made since. Change the existing files with modify_file / "
                    "write_file instead. To change the stack, start a fresh run."
                ),
            })

        handler = self._handlers.get(tool_name)
        if not handler:
            if offered_tools is not None:
                callable_names = [tool["name"] for tool in offered_tools]
            else:
                callable_names = sorted(
                    name for name in self._handlers if name not in self._locked_generators
                    and (self.allow_shell or name not in _SHELL_TOOL_NAMES))
            return ToolExecutionResult("error", {"error": (
                f"Unknown tool: {tool_name}. Available tools: {', '.join(callable_names)}. "
                "Call one of these by its exact name.")})
        if offered_tools is not None and not any(tool["name"] == tool_name for tool in offered_tools):
            return ToolExecutionResult("error", {"error": (
                f"{tool_name} is not available in this phase. Choose a tool from the current menu."
            )})
        if isinstance(arguments, dict) and INVALID_ARGUMENTS_KEY in arguments:
            return ToolExecutionResult("error", {"error": (
                f"{tool_name} was not run: its arguments were not valid JSON "
                f"({arguments[INVALID_ARGUMENTS_KEY]}). Resend the call with the "
                "arguments as one well-formed JSON object."
            )})
        if not isinstance(arguments, dict):
            return ToolExecutionResult("error", {"error": (
                f"{tool_name} was not run: its arguments must be a JSON object, "
                f"not {type(arguments).__name__}. Resend the call."
            )})
        schema = _INPUT_SCHEMAS.get(tool_name, {})
        missing = [name for name in schema.get("required", ()) if name not in arguments]
        if missing:
            return ToolExecutionResult("error", {"error": (
                f"{tool_name} is missing required argument(s): {', '.join(missing)}. "
                "Nothing was done; resend the call with every required field."
            )})
        declared = schema.get("properties") or {}
        ignored = [name for name in arguments if name not in declared
                   and not (tool_name == "task_list" and "action" in arguments
                            and name in _TASK_LIST_ACTION_ARGUMENTS)]
        required_override = None
        if tool_name == "modify_file" and arguments.get("edits") is None:
            # Keep single-edit null-rejection behavior when edits[] is absent.
            required_override = {"path", "old_text", "new_text"}
        arguments, problems = normalize_arguments(
            schema, arguments, required_override=required_override,
        )
        if problems:
            return ToolExecutionResult("error", {"error": (
                f"{tool_name} was not run: {'; '.join(problems)}. "
                "Resend the call with these arguments corrected."
            )})
        try:
            file_tool = tool_name in {"read_file", "modify_file", "replace_file_lines", "write_file", "delete_file"}
            lock = _file_lock(self._safe_path(arguments["path"])) if file_tool else nullcontext()
            with lock:
                # Aliases of a file must share rejection/freeze/read state too.
                if file_tool:
                    arguments = {**arguments, "path": os.path.relpath(
                        self._safe_path(arguments["path"]), self.workspace,
                    ).replace("\\", "/")}
                    if tool_name != "read_file" and _is_run_record(arguments["path"]):
                        logger.warning("Refused %s on run record %s", tool_name, arguments["path"])
                        return ToolExecutionResult("error", {"error": (
                            f"{tool_name} refused: {arguments['path']} is a run record kept by "
                            "BESSER (trace, checkpoint, attribution, logs). It can be read but "
                            "not written, edited or deleted. Change the project's own files instead."
                        )})
                    placeholder = next((key for key in _EDIT_BODY_KEYS if any(
                        marker in str(arguments.get(key) or "")
                        for marker in (REJECTED_DRAFT_PLACEHOLDER, EVICTED_EDIT_BODY))), None)
                    if not placeholder and tool_name == "modify_file" and isinstance(arguments.get("edits"), list):
                        for item in arguments["edits"]:
                            if (isinstance(item, dict) and any(
                                marker in str(item.get(field) or "")
                                for field in ("old_text", "new_text")
                                for marker in (REJECTED_DRAFT_PLACEHOLDER, EVICTED_EDIT_BODY)
                            )) or (isinstance(item, str) and any(
                                marker in item
                                for marker in (REJECTED_DRAFT_PLACEHOLDER, EVICTED_EDIT_BODY)
                            )):
                                placeholder = "edits"
                                break
                    if placeholder:
                        return ToolExecutionResult("error", {"error": (
                            f"{tool_name} refused: {placeholder} holds a placeholder the "
                            "conversation shows in place of an omitted body, not code. Nothing "
                            "was written. Read the current source and send the real text."
                        ), "rejection_kind": "placeholder"})
                    if tool_name != "read_file":
                        needed_for = str(arguments.pop("needed_for", None) or "").strip()
                        refusal = self._edit_scope_refusal(tool_name, arguments["path"], needed_for)
                        if refusal:
                            logger.warning("Refused %s on %s: outside the fix attempt's files",
                                           tool_name, arguments["path"])
                            return ToolExecutionResult("error", refusal)
                raw_result = handler(self, arguments)
                if file_tool and isinstance(raw_result, dict):
                    self._add_edit_recovery(tool_name, arguments, raw_result)
                    self._pin_written_requirements(tool_name, arguments["path"], raw_result)
            payload = raw_result if isinstance(raw_result, dict) else {"result": raw_result}
            if ignored:
                payload["ignored_arguments"] = (
                    f"{', '.join(ignored)} not used: {tool_name} takes "
                    f"{', '.join(declared) or 'no arguments'}.")
            return ToolExecutionResult(self._result_status(payload), payload)
        except Exception as e:
            logger.warning("Tool %s failed: %s", tool_name, e, exc_info=True)
            return ToolExecutionResult(
                "error", {"error": f"{tool_name} failed: {self._model_error_text(e)}"}
            )

    def _pin_written_requirements(self, tool_name: str, rel_path: str, result: dict) -> None:
        """Apply the known-incompatible pins to a requirements.txt a write tool just wrote."""
        if (tool_name not in ("write_file", "modify_file", "replace_file_lines")
                or os.path.basename(rel_path) != "requirements.txt" or self._result_status(result) != "ok"):
            return
        in_view = self._fully_seen.get(rel_path) == self._named_file_digest(rel_path)
        try:
            pinned = pin_requirements_file(self._safe_path(rel_path), self.workspace)
        except OSError:
            logger.warning("dependency pin failed for %s", rel_path, exc_info=True)
            return
        if pinned:
            if in_view:
                self._fully_seen[rel_path] = self._named_file_digest(rel_path)
            result["pinned"] = pinned
            result["pinned_note"] = (
                "The file was pinned after your write, so it now differs from what you sent. "
                "Packages installed from it earlier no longer match it: install them again "
                "before running the app.")

    def _model_error_text(self, error: Exception) -> str:
        """``error`` as the model may see it: no absolute server path.

        An OSError names its file(s) relative to the workspace, or by base
        name when outside it; any other message loses the workspace prefix.
        """
        if isinstance(error, OSError) and error.strerror:
            names = [self._model_path(name) for name in (error.filename, error.filename2) if name]
            return ": ".join([error.strerror, ", ".join(names)]) if names else error.strerror
        return str(error).replace(self.workspace + os.sep, "").replace(self.workspace, ".")

    def _model_path(self, path) -> str:
        """``path`` relative to the workspace, or its base name when outside it."""
        # An OSError filename may also be bytes or an fd number.
        path = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else str(path)
        if os.path.isabs(path):
            try:
                rel = os.path.relpath(path, self.workspace)
            except ValueError:  # different drives on Windows
                rel = os.pardir
            outside = rel == os.pardir or rel.startswith(os.pardir + os.sep)
            path = os.path.basename(path) if outside else rel
        return path.replace("\\", "/")

    def execute(self, tool_name: str, arguments: dict) -> str:
        """
        Execute a tool call.  Returns a JSON string.

        Errors are returned as ``{"error": "..."}`` — never raised.
        """
        return self.execute_typed(tool_name, arguments).to_json()

    # ------------------------------------------------------------------
    # Path safety
    # ------------------------------------------------------------------

    def _safe_path(self, rel_path: str) -> str:
        """Resolve ``rel_path`` and confine it to the workspace in one step.

        The one containment check for every tool path and working directory.
        ``realpath`` resolves every ``..`` and symlink before the check, so a
        ``../`` path, an absolute path elsewhere or a link pointing out of the
        workspace is rejected. The check alone cannot stop a link swapped in
        after it (``run_command`` can start a process that does so in a loop),
        so callers open, write and delete the returned path only through
        ``workspace_fs`` with ``root=self.workspace``: those never follow a
        link at the file or at any directory below the workspace, and refuse
        FIFOs and other special files without blocking.
        """
        full = os.path.realpath(os.path.join(self.workspace, rel_path))
        # Strip the Windows extended-path prefix (``\\?\C:\...``): realpath
        # keeps it when _getfinalpathname fails transiently, and self.workspace
        # is stored without it, so both the check and every downstream
        # os.path.relpath(path, self.workspace) need the prefix-free form.
        full = _normalize_path_for_comparison(full)
        try:
            inside = os.path.commonpath(
                [os.path.normcase(full), os.path.normcase(self.workspace)]
            ) == os.path.normcase(self.workspace)
        except ValueError:  # different drives on Windows
            inside = False
        if not inside:
            logger.warning("Path traversal blocked: rel=%s resolved=%s workspace=%s",
                           rel_path, full, self.workspace)
            raise ValueError(f"Path traversal blocked: {rel_path}")
        return full

    def _safe_cwd(self, rel_dir: str = ".") -> str:
        """A working directory confined by ``_safe_path``, created if missing."""
        cwd = self._safe_path(rel_dir)
        makedirs_plain(cwd, root=self.workspace)
        return cwd

    def _resolves_inside(self, abs_path: str) -> bool:
        """False for a link (planted via run_command) that escapes the workspace."""
        try:
            self._safe_path(os.path.relpath(abs_path, self.workspace))
            return True
        except ValueError:
            return False

    def _list_dir(self, directory: str, virtualenvs: list[str] | None = None) -> list[dict]:
        """List files recursively, relative to workspace.

        Installed dependencies and caches are pruned: a single npm install
        can put 10k node_modules paths into one listing and overflow the
        model's context on the next turn. So is a virtualenv under any name
        (``env/``, ``.env311/``), recognised by its ``pyvenv.cfg``; its
        workspace-relative path is appended to ``virtualenvs`` when given.
        """
        from besser.spec_driven_agent.agent.prompt_builder import _SNAPSHOT_SKIP_DIRS

        files = []
        for root, dirs, filenames in walk_project(directory, _SNAPSHOT_SKIP_DIRS, self.workspace, written_only=True):
            venvs = [d for d in dirs if os.path.isfile(os.path.join(root, d, "pyvenv.cfg"))]
            if venvs:
                dirs[:] = [d for d in dirs if d not in venvs]
                if virtualenvs is not None:
                    virtualenvs.extend(
                        os.path.relpath(os.path.join(root, d), self.workspace).replace("\\", "/")
                        for d in venvs
                    )
            for f in filenames:
                abs_path = os.path.join(root, f)
                if not self._resolves_inside(abs_path):
                    continue
                rel = os.path.relpath(abs_path, self.workspace)
                try:
                    size = os.lstat(abs_path).st_size  # never a swapped-in link's target
                except OSError:  # dangling link
                    continue
                files.append({"path": rel.replace("\\", "/"), "size": size})
        return sorted(files, key=lambda x: x["path"])

    def _gen_dir(self, name: str) -> str:
        """Create and return a generator output subdirectory.

        Also records each existing file's (mtime, size) there, so
        ``_track_generated_files`` can tell the files this generator call
        wrote from files already in the folder (the model's own, on a
        Phase 2 re-run), which must keep their line attribution.
        """
        d = os.path.join(self.workspace, name)
        os.makedirs(d, exist_ok=True)
        self._pre_generation[os.path.normpath(d)] = self._file_stamps(d)
        self._generation_started[os.path.normpath(d)] = time.time()
        return d

    def _file_stamps(self, directory: str) -> dict[str, tuple[int, int]]:
        stamps: dict[str, tuple[int, int]] = {}
        for f in self._list_dir(directory):
            try:
                st = os.stat(os.path.join(self.workspace, f["path"]))
            except OSError:
                continue
            stamps[f["path"]] = (st.st_mtime_ns, st.st_size)
        return stamps

    def _track_generated_files(self, directory: str, tool: str | None = None,
                               generator: Any = None) -> list[dict]:
        """List files in a generator output dir and mark the ones this call
        wrote as generator-created.

        ``tool`` and ``generator`` (the tool name and the generator instance)
        let the call's files and ``traced_files`` reach the run log.
        """
        files = self._list_dir(directory)
        # Only the files this call wrote or rewrote are generator output: on a
        # Phase 2 re-run the folder also holds the model's own files, which
        # must keep their attribution and stay outside the scaffold guards.
        before = self._pre_generation.pop(os.path.normpath(directory), {})
        after = self._file_stamps(directory)
        written = [path for path, stamp in after.items() if before.get(path) != stamp]
        self._generator_files.update(written)
        # Line-level attribution for the run's Agent Trace record.
        out_dir = os.path.basename(os.path.normpath(directory))
        record_generated_files(self.workspace, written, out_dir, get_besser_version())
        if out_dir in _REGENERABLE_OUTPUT_DIRS:
            # The base a later model change is merged against (#659): the part a regeneration writes.
            regenerated = [path for path in written if is_regenerated(_REGENERABLE_OUTPUT_DIRS[out_dir], path)]
            store_written_files(self.workspace, out_dir, regenerated, get_besser_version())
        started = self._generation_started.pop(os.path.normpath(directory), time.time())
        if self.on_generated is not None and tool:
            try:
                self.on_generated(generator_output_record(
                    self.workspace, directory, written, getattr(generator, "traced_files", None) or {},
                    tool, started))
            except Exception:
                # The run log is instrumentation: the generator call stands.
                logger.warning("Could not log the output of %s", tool, exc_info=True)
        return files

    @staticmethod
    def _truncate(text: str, limit: int = MAX_OUTPUT_SIZE, keep_tail: bool = False) -> str:
        """
        Smart truncation.

        For error output (tracebacks), keeps the tail since that's where
        the actual error message is.  For normal output, keeps the head.

        Args:
            text: Text to truncate.
            limit: Maximum characters.
            keep_tail: If True, preserve the end (for error output).
        """
        if len(text) <= limit:
            return text
        if keep_tail:
            # Keep first 20% + last 60% — the error is usually at the end
            head_size = int(limit * 0.2)
            tail_size = int(limit * 0.6)
            return (
                text[:head_size]
                + f"\n\n... [{len(text) - head_size - tail_size} chars truncated] ...\n\n"
                + text[-tail_size:]
            )
        return text[:limit] + f"\n\n... [truncated, {len(text)} chars total]"

    # ------------------------------------------------------------------
    # Generator tools
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Modification guides — tell the LLM HOW to modify each generator's output
    # ------------------------------------------------------------------

    _MODIFICATION_GUIDES: dict[str, str] = {
        "generate_pydantic": (
            "To add validators: use modify_file to add @field_validator methods inside the class. "
            "To add new fields: find the class definition and insert a new field line."
        ),
        "generate_sqlalchemy": (
            "To change the database: modify the create_engine() call. "
            "To add indexes: find the Column definition and add index=True. "
            "A str column is Text, which MySQL, SQL Server and Oracle cannot index: change it to "
            "String_(255) before adding index=True or unique=True to it. "
            "To add constraints: add __table_args__ to the class."
        ),
        "generate_fastapi_backend": (
            "This generated a MODULAR FastAPI app: main_api.py (slim — CORS, middleware, "
            "exception handlers, system endpoints, and include_router() calls), database.py "
            "(engine/session/get_db), routers/<Class>.py (one APIRouter per class holding "
            "that class's CRUD/relationship/method endpoints, decorated with @router — NOT "
            "@app), sql_alchemy.py (ORM), pydantic_classes.py (schemas), and bal_stdlib.py "
            "(helpers). "
            "To add auth: create a NEW auth.py file, then use modify_file to add "
            "Depends(get_current_user) to the endpoints in the relevant routers/<Class>.py. "
            "Pages, sorting and filters exist: GET /<class>/paginated/ takes skip, limit (1 to 1000), "
            "sort=name,-other and a parameter per attribute; api_contract.json lists them. "
            "To add a new endpoint: add it to the appropriate routers/<Class>.py (use @router), "
            "or create a new router file and register it with include_router() in main_api.py. "
            "A str column is Text, which MySQL, SQL Server and Oracle cannot index: change it to "
            "String_(255) before adding index=True or unique=True to it. "
            "Change these files with modify_file; never replace one with a from-scratch rewrite."
        ),
        "generate_django": (
            "To add DRF: create a NEW serializers.py and viewsets.py, then modify urls.py to add router. "
            "To customize the admin: use modify_file on the ModelAdmin classes in admin.py."
        ),
    }

    def _run_generator(self, spec: GeneratorSpec, args: dict) -> dict:
        """Run a ``generate_*`` tool: the one path every generator tool takes.

        The class, folder, model, options and run inputs come from the registry
        entry. A generator that raises leaves its folder as it was before the
        call; a missing library is the harness's fault, not the model's.
        """
        tool = spec.agent_tool
        for kind, (attribute, described) in _GENERATOR_MODELS.items():
            if kind in tool.requires and getattr(self, attribute) is None:
                return {"error": (
                    f"{tool.name} requires {described} but this project does not include one. "
                    "Skip this tool and use write_file / run_command instead."
                )}
        kwargs = self._generator_arguments(tool, args)
        try:
            generator_class = spec.load_class()
        except ImportError as exc:
            return self._missing_library(tool.name, exc)
        # A generator writes, and Django's runs code, in the worker: only files nothing else is changing.
        self.stop_shell_processes(f"{tool.name} wrote its files")
        refusal = self._generator_folder_refusal(tool.output_dir)
        if refusal:
            logger.warning("%s refused: %s", tool.name, refusal)
            return {"error": f"{tool.name} refused: {refusal} A generator writes only into a real folder "
                             "inside the workspace. Remove the link (run_command) and call the tool again."}
        note = None
        try:
            try:
                out, generator = self._generate(tool, generator_class, kwargs)
            except Exception as exc:
                if not personalization_uses_llm(kwargs.get("agent_config")):
                    raise
                # An extra must not cost the app: once more, with the agent as it was modeled.
                logger.warning("%s failed with the agent's AI personalization (%s); running it without",
                               tool.name, type(exc).__name__)
                if isinstance(exc, EnvironmentKeyRefused):
                    reason = str(exc)
                elif _resolve_openai_api_key(kwargs["agent_config"]) is None:
                    reason = "no OpenAI key is available. Start the run with your own OpenAI key to include it."
                else:
                    reason = "OpenAI gave no usable answer."  # not the error's text: it can quote the key
                kwargs["agent_config"] = without_llm_personalization(kwargs["agent_config"])
                out, generator = self._generate(tool, generator_class, kwargs)
                note = "The agent was generated without its AI personalization: " + reason
        except ImportError as exc:
            return self._missing_library(tool.name, exc)
        result = {"status": "ok", "files": self._track_generated_files(out, tool.name, generator)}
        if note:
            result["note"] = note
        if tool.name in self._MODIFICATION_GUIDES:
            result["guide"] = self._MODIFICATION_GUIDES[tool.name]
        return result

    def _generator_arguments(self, tool, args: dict) -> dict:
        """The constructor's arguments: the model, what the generator takes from the run, and the options."""
        model_kind = "domain" if "domain" in tool.requires else next(iter(tool.requires))
        kwargs = {"model": getattr(self, _GENERATOR_MODELS[model_kind][0]), **self._generator_inputs(tool)}
        for name, schema in tool.parameters.items():
            if name in args:
                kwargs[name] = args[name]
            elif "default" in schema:
                kwargs[name] = copy.deepcopy(schema["default"])
        return kwargs

    def options_refusal(self, tool_name: str, options: dict) -> str | None:
        """Why the generator of ``tool_name`` does not take ``options`` for the run's models, or None when it does.
        Its constructor says so: nothing is generated."""
        spec = next(spec for spec in GENERATORS if spec.agent_tool is not None and spec.agent_tool.name == tool_name)
        try:
            with tempfile.TemporaryDirectory(prefix="besser_llm_regen_") as folder:
                spec.load_class()(output_dir=folder, **self._generator_arguments(spec.agent_tool, options))
        except ImportError:
            return None  # the generator call says which library is missing
        except Exception as exc:
            return str(exc)
        return None

    def _generate(self, tool, generator_class, kwargs: dict) -> tuple[str, Any]:
        """Run the generator into its folder; one that raises leaves the folder as it was."""
        created = not os.path.isdir(os.path.join(self.workspace, tool.output_dir))
        out = self._gen_dir(tool.output_dir)
        kept = {} if created else self._folder_bytes(out)
        try:
            generator = generator_class(output_dir=out, **kwargs)
            generator.generate()
        except BaseException:
            self._undo_generation(out, created, kept)
            raise
        return out, generator

    def _generator_folder_refusal(self, name: str) -> str | None:
        """Why no generator may write into the workspace folder ``name``, or None when it may.

        A generator class opens its files itself, with plain ``open``, so a link in its way
        (``run_command`` can plant one) would take its output out of the workspace. Refused
        before anything is created: a link at the folder or at a folder above it, wherever it
        points, and a link that resolves outside the workspace anywhere inside the existing
        folder. A link there that stays inside (as in ``node_modules/.bin``) is left alone and
        the folder it leads to is checked the same way, so two links cannot do what one may not.
        The interpreter links of a virtualenv (``.venv/bin/python3``) are let through.
        A folder that cannot be listed is refused, since a link in it could not be seen.
        Checked once, before the run: a link swapped in while the generator runs is not seen.
        """
        current = self.workspace
        for part in os.path.normpath(name).split(os.sep):
            current = os.path.join(current, part)
            rel = os.path.relpath(current, self.workspace).replace("\\", "/")
            if is_link(current):
                return f"{rel} is a symbolic link, not a folder."
            if os.path.lexists(current) and not os.path.isdir(current):
                return f"{rel} is not a folder."
        seen, pending = set(), [current]
        while pending:
            folder = pending.pop()
            if os.path.normcase(folder) in seen:
                continue
            seen.add(os.path.normcase(folder))
            try:
                entries = os.listdir(folder)
            except FileNotFoundError:  # not there yet (a first run), or gone since
                continue
            except OSError:  # chmod 311: the generator can still write through a link in it
                rel = os.path.relpath(folder, self.workspace).replace("\\", "/")
                return f"{rel} cannot be listed (chmod u+rx it), so a link in it cannot be ruled out."
            for entry in entries:
                path = os.path.join(folder, entry)
                if not is_link(path):
                    if os.path.isdir(path):
                        pending.append(path)
                elif self._is_virtualenv_interpreter(path):
                    continue
                elif not self._resolves_inside(path):
                    rel = os.path.relpath(path, self.workspace).replace("\\", "/")
                    return f"{rel} is a symbolic link that leads outside the workspace."
                elif os.path.isdir(path):
                    pending.append(self._safe_path(os.path.relpath(path, self.workspace)))
        return None

    @staticmethod
    def _is_virtualenv_interpreter(link: str) -> bool:
        """True for ``<venv>/bin/python``, ``python3`` or ``python3.12`` linking to a file: what
        ``python -m venv`` leaves, and no name a generator writes."""
        bin_dir = os.path.dirname(link)
        return (re.fullmatch(r"python[\d.]*", os.path.basename(link)) is not None
                and os.path.basename(bin_dir) == "bin"
                and os.path.isfile(os.path.join(os.path.dirname(bin_dir), "pyvenv.cfg"))
                and not os.path.isdir(link))

    def _generator_inputs(self, tool) -> dict:
        """The run values ``tool.inputs`` names, by constructor argument."""
        inputs = {name: getattr(self, name) for name in tool.inputs}
        if "agent_model" in inputs:
            # An agent no screen uses stays out of the web app, as on /generate-output.
            ships_agent = gui_uses_agent(self.gui_model)
            if self.agent_model is not None and not ships_agent:
                logger.warning("%s: agent %s left out, no screen uses it", tool.name, self.agent_model.name)
            inputs["agent_model"] = self.agent_model if ships_agent else None
            inputs["agent_config"] = self.agent_config if ships_agent else None
            if self._openai_api_key and personalization_uses_llm(inputs["agent_config"]):
                # In a copy, so that no record of the run's config holds the key.
                inputs["agent_config"] = {**inputs["agent_config"], "openai_api_key": self._openai_api_key}
        return inputs

    @staticmethod
    def _missing_library(tool_name: str, error: ImportError) -> dict:
        logger.warning("%s cannot run: %s", tool_name, error)
        return {"status": "error",
                "error": f"{tool_name} cannot run here: a library it needs is not installed ({error}).",
                "cause": HARNESS_CAUSE}

    def _folder_bytes(self, directory: str) -> dict[str, bytes]:
        """Each file's bytes in a generator folder that already exists, by workspace path.
        A link or special file is left out: it cannot be read plainly, so it is not restored."""
        kept = {}
        for rel in self._pre_generation[os.path.normpath(directory)]:
            try:
                with open_plain(os.path.join(self.workspace, rel), "rb", root=self.workspace) as handle:
                    kept[rel] = handle.read()
            except OSError:
                continue
        return kept

    def _undo_generation(self, directory: str, created: bool, kept: dict[str, bytes]) -> None:
        """Put a generator folder back as it was before a call that raised: a folder the
        call created goes, a file it created goes, a file it changed or deleted comes back.
        Nothing it wrote stays outside ``_generator_files``."""
        key = os.path.normpath(directory)
        before = self._pre_generation.pop(key, {})
        self._generation_started.pop(key, None)
        if created:
            shutil.rmtree(directory, ignore_errors=True)
            return
        after = self._file_stamps(directory)
        for rel in set(before) | set(after):
            path = os.path.join(self.workspace, rel)
            # Best effort, file by file: a failed step (a full disk) must not hide the
            # generator's own error or leave the other files as the generator left them.
            try:
                if rel not in before:
                    remove_plain(path, root=self.workspace)
                    parent = os.path.dirname(path)
                    while os.path.normpath(parent) != key and not os.listdir(parent):
                        os.rmdir(parent)
                        parent = os.path.dirname(parent)
                elif rel in kept and after.get(rel) != before[rel]:
                    makedirs_plain(os.path.dirname(path), root=self.workspace)
                    write_atomic_plain_bytes(path, kept[rel], root=self.workspace)
            except OSError:
                logger.warning("Could not put back %s after a failed generator call", rel, exc_info=True)
        logger.warning("A generator failed in %s; the folder was put back as it was",
                       os.path.relpath(directory, self.workspace))

    # ------------------------------------------------------------------
    # File tools
    # ------------------------------------------------------------------

    def _list_files(self, args: dict) -> dict:
        """One ``path size`` line per file, at most ``_LIST_FILES_MAX`` of them.

        Supports optional ``path`` (relative subdirectory inside workspace) and
        ``glob`` (fnmatch pattern). Past the cap, source files are kept first
        and the rest are counted per directory.
        """
        from besser.spec_driven_agent.agent.prompt_builder import _SYMBOL_PATTERNS

        sub_path = (args.get("path") or "").strip()
        glob_pattern = (args.get("glob") or "").strip()
        if sub_path and sub_path != ".":
            if _is_run_record(sub_path):
                return {"error": f"Cannot access internal run record: {sub_path}"}
            try:
                target_dir = self._safe_path(sub_path)
            except ValueError as exc:
                return {"error": str(exc)}
            if not os.path.exists(target_dir):
                return {"error": f"Directory not found: {sub_path}"}
            if not os.path.isdir(target_dir):
                return {"error": f"Not a directory: {sub_path}"}
        else:
            target_dir = self.workspace

        virtualenvs: list[str] = []
        files = [f for f in self._list_dir(target_dir, virtualenvs)
                 if not f["path"].startswith(".besser_")]
        if glob_pattern:
            norm_glob = glob_pattern.replace("\\", "/")
            has_sep = "/" in norm_glob
            filtered = []
            for f in files:
                rel_to_scope = (
                    os.path.relpath(os.path.join(self.workspace, f["path"]), target_dir).replace("\\", "/")
                    if target_dir != self.workspace else f["path"]
                )
                target_name = rel_to_scope if has_sep else posixpath.basename(rel_to_scope)
                matched = fnmatch.fnmatch(target_name, norm_glob) or (
                    has_sep and norm_glob.startswith("**/") and fnmatch.fnmatch(rel_to_scope, norm_glob[3:])
                )
                if matched:
                    filtered.append(f)
            files = filtered
        shown = files
        if len(files) > _LIST_FILES_MAX:
            ranked = sorted(files, key=lambda f: (
                os.path.splitext(f["path"])[1].lower() not in _SYMBOL_PATTERNS, f["path"],
            ))
            kept = {f["path"] for f in ranked[:_LIST_FILES_MAX]}
            shown = [f for f in files if f["path"] in kept]
        lines = [f"{f['path']} {f['size']}" for f in shown]
        result: dict[str, Any] = {"total": len(files)}
        if len(shown) < len(files):
            cut = Counter(posixpath.dirname(f["path"]) or "." for f in files if f["path"] not in kept)
            named = ", ".join(f"{d}/ ({n})" for d, n in cut.most_common(_LIST_FILES_MAX_DIRS))
            more_dirs = len(cut) - _LIST_FILES_MAX_DIRS
            lines.append(
                f"... {len(files) - len(shown)} more files not listed, by directory: {named}"
                + (f", and {more_dirs} more directories" if more_dirs > 0 else "")
                + ". Use search_in_files or read_file on a path to look further."
            )
            result["truncated"] = True
        result["files"] = "\n".join(lines)
        if virtualenvs:
            result["not_listed"] = "Python virtualenvs (installed packages): " + ", ".join(
                f"{v}/" for v in sorted(virtualenvs))
        return result

    def _located_range(self, rel: str, path: str, content: str, start: int, end: int,
                       why: str) -> dict | None:
        """Lines ``start``-``end`` of ``content``, numbered, with a fresh read_id.

        Saves the model a read_file turn before its range edit. ``None`` when the
        span would not fit in one read.
        """
        numbered = "\n".join(
            gutter_line(n, line)
            for n, line in enumerate(content.split("\n")[start - 1:end], start)
        )
        if len(numbered) > MAX_FILE_READ:
            return None
        return {
            "path": rel,
            "read_id": self._mint_read_view(path, content, start, end),
            "start_line": start, "end_line": end,
            "lines": numbered,
            "instruction": (
                f"{why} Call replace_file_lines with this read_id and these start_line/"
                "end_line, and new_text = their complete replacement. Do not "
                "re-quote old_text and do not paste the 'NNN| ' prefixes."
            ),
        }

    def _mint_read_view(self, path: str, content: str, start_line: int, end_line: int) -> str:
        """Authorize a 1-based inclusive line span of ``content`` for a range edit."""
        read_id = f"{self._read_epoch}:{next(self._read_sequence)}"
        view = (os.path.normcase(path), self._content_digest(content), start_line, end_line)
        with self._bookkeeping_lock:
            self._read_views[read_id] = view
            if len(self._read_views) > 128:
                del self._read_views[next(iter(self._read_views))]
        return read_id

    def _whole_view_id(self, path: str, content: str) -> str | None:
        """A live ``read_id`` that shows all of ``content`` at ``path``, or None."""
        key, digest = os.path.normcase(path), self._content_digest(content)
        last = content.count("\n") + (not content.endswith("\n"))
        with self._bookkeeping_lock:
            return next((read_id for read_id, view in reversed(self._read_views.items())
                         if view[:2] == (key, digest) and view[2] == 1 and view[3] >= last), None)

    def _read_file_once(self, args: dict) -> dict:
        """read_file, except for a re-read of lines an earlier result still shows.

        An earlier read still in the conversation (until forget_shown_results)
        of the same content whose lines cover the requested ones, whatever its
        offset and limit: a short stub naming that read instead of the text
        again. A recorded edit loop re-read one unchanged 3,167-token file 16
        times. The same request as the read call just before, when that call
        got a stub, gets the full text: the model insisted.
        """
        key = (self._rel_key(args["path"]), args.get("offset") or 0, args.get("limit"))
        insisted, self._last_stubbed_read = key == self._last_stubbed_read, None
        # The same request again after an outline: the model wants the whole file.
        with self._bookkeeping_lock:
            whole = key in self._outlined_reads
            self._outlined_reads.discard(key)
        # A frozen path is not editable, so the stub's read_id would be no use.
        covering = None if insisted or self._frozen(key[0]) else self._covering_read(key)
        if covering:
            self._last_stubbed_read = key
            read_id, start, end, wanted = covering
            return {
                "unchanged": True, "read_id": read_id, "start_line": start, "end_line": end,
                "note": (
                    f"{key[0]} lines {wanted[0]}-{wanted[1]} are unchanged since read_id {read_id} "
                    f"(lines {start}-{end}), whose result is still in this conversation; that read_id "
                    "is still valid for replace_file_lines. Re-reading is not needed. To get the text "
                    "again anyway, repeat this exact call next."
                ),
            }
        result = self._read_file(args, whole=whole)
        if "outline" in result:
            with self._bookkeeping_lock:
                self._outlined_reads.add(key)
        view = self._read_views.get(result.get("read_id"))
        if view is not None:
            with self._bookkeeping_lock:
                self._shown_reads.pop(key, None)
                self._shown_reads[key] = (view[1], result["read_id"], result["start_line"], result["end_line"])
                if len(self._shown_reads) > _SHOWN_READS_MAX:
                    del self._shown_reads[next(iter(self._shown_reads))]
        return result

    def _covering_read(self, key: tuple) -> tuple[str, int, int, tuple[int, int]] | None:
        """(read_id, start, end, requested lines) of a shown read of the file's current
        content whose lines cover what ``key`` (path, offset, limit) asks for; else None."""
        rel, offset, limit = key
        if type(offset) is not int or offset < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
            return None  # read_file reports the bad argument
        with self._bookkeeping_lock:
            if not any(path == rel for path, _, _ in self._shown_reads):
                return None
        try:
            with open_plain(self._safe_path(rel), "r", root=self.workspace, encoding="utf-8") as handle:
                content = handle.read()
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        total = len(content.split("\n"))
        start, end = min(offset, total) + 1, total if limit is None else min(offset + limit, total)
        if start > end:
            return None
        digest = self._content_digest(content)
        with self._bookkeeping_lock:
            shown = [value for (path, _, _), value in self._shown_reads.items() if path == rel]
            live = set(self._read_views)
        return next(((read_id, first, last, (start, end)) for seen, read_id, first, last in reversed(shown)
                     if seen == digest and read_id in live and first <= start and end <= last), None)

    def _read_file(self, args: dict, whole: bool = False) -> dict:
        """
        Read a file with optional line-based pagination, numbered ``7| code``.

        Supports offset (start line, 0-indexed) and limit (number of lines)
        for reading specific sections of large files without dumping
        everything into context. Without either, a Python or TS/JS file over
        ``WHOLE_READ_MAX_CHARS`` comes back as an outline and its first lines,
        unless ``whole`` or the edit-recovery ladder asks for the whole file.
        """
        path = self._safe_path(args["path"])
        if not os.path.isfile(path):
            return self._missing_file_result(args["path"])
        try:
            with open_plain(path, "r", root=self.workspace, encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            size = os.path.getsize(path)
            return {"error": f"Binary file ({size} bytes), cannot read as text: {args['path']}"}

        lines = content.split("\n")
        total_lines = len(lines)
        offset = args.get("offset", 0) or 0
        limit = args.get("limit")
        if (type(offset) is not int or offset < 0
                or (limit is not None and (type(limit) is not int or limit < 1))):
            return {"error": "offset must be a non-negative integer and limit a positive integer."}

        cap = MAX_FILE_READ if self.result_chars_cap is None else min(MAX_FILE_READ, self.result_chars_cap)
        # A large file read without a range: its declarations with their line spans and
        # its first lines, no read_id for the rest. A rewrite needs the whole file, so the
        # ladder's own step ("read the WHOLE file, then write_file") still gets it.
        outline = None
        if (not offset and limit is None and not whole and len(content) > WHOLE_READ_MAX_CHARS
                and self.rewrite_step(args["path"]) is None):
            outline = _read_outline(args["path"], content)
            if outline is not None and len(outline) > cap // 2:
                outline = None  # leave room for the first lines; the read is clipped as before
            if outline is not None:
                limit = READ_WINDOW_LINES
                cap -= len(outline)

        # Apply line-based slicing if offset or limit specified
        start = min(offset, total_lines)
        end = total_lines
        if limit is not None:
            end = min(start + limit, total_lines)

        # Prefix every line with its TRUE file line number, in the gutter
        # modify_file's line-number tier strips, so a region quoted straight
        # out of this output lands on that tier instead of a miss.
        selected = "\n".join(
            gutter_line(n, line)
            for n, line in enumerate(lines[start:end], start=start + 1)
        )

        # Only complete, actually displayed lines are eligible for a range
        # edit. Never authorize the unseen tail of a truncated read. On a known
        # served window the cap is also what the conversation has room for.
        requested_chars = len(selected)
        truncated = requested_chars > cap
        clipped = False
        if truncated:
            # A break AT the cap keeps a line of exactly the cap, as _unreadable_line does.
            boundary = selected.rfind("\n", 0, cap + 1)
            if boundary >= 0:
                selected = selected[:boundary]
                end = start + selected.count("\n") + 1
            else:
                # The first line alone exceeds the cap. Show it clipped and move
                # past it, or every read names this same offset again.
                clipped = True
                selected = (selected[:cap]
                            + f" ... [line {start + 1} clipped: {len(lines[start])} chars]")
                end = start + 1

        result = {"content": selected}
        # A clipped line was not seen whole, so no read_id may authorize it.
        if not clipped:
            result["read_id"] = self._mint_read_view(path, content, start + 1, end)
        result["start_line"] = start + 1
        result["end_line"] = end
        if clipped:
            result["truncated"] = True
            result["hint"] = (f"Read continues at offset={end}. Line {end} is too long to show "
                              "whole; change it with modify_file, not a range edit or a rewrite.")
        elif truncated:
            result["truncated"] = True
            result["content"] += (
                f"\n... [truncated: showing lines {start + 1}-{end} of {total_lines:,}, {len(selected):,} of "
                f"{requested_chars:,} characters"
                + (" (what the model's context window has room for now)" if cap < MAX_FILE_READ else "")
                + f"; read_file with offset={end} continues]")
            result["hint"] = f"Read continues at offset={end}; unseen lines cannot be edited with this read_id."
        if outline is not None:
            result["outline"] = outline
            result["truncated"] = True
            result["hint"] = (
                f"This file has {total_lines:,} lines ({len(content):,} characters), too many to show "
                f"whole: lines {start + 1}-{end} and the outline of its declarations, as 'start-end | "
                "first line'. Read the lines you need with offset = start - 1 and limit (offset=62, "
                "limit=27 shows lines 63-89); repeat this call, or set limit, to read all of it.")
        known = args["path"].replace("\\", "/").strip()
        self._known_paths.add(known)
        digest = self._content_digest(content)
        seen_digest, seen = self._read_coverage.get(known, (digest, set()))
        if seen_digest != digest:
            seen = set()
        if not clipped:
            seen.update(range(start, end))
        self._read_coverage[known] = (digest, seen)
        if len(seen) >= total_lines:
            self._fully_seen[known] = digest

        # Include metadata so the LLM knows about pagination
        if offset > 0 or limit is not None:
            result["start_line"] = start + 1  # 1-indexed for display
            result["end_line"] = end
            result["total_lines"] = total_lines
            result["lines_read"] = end - start
        elif total_lines > 200:
            # A whole large file still fits in MAX_FILE_READ; pagination is for
            # the ones that do not. Inviting it unconditionally teaches the
            # model to crawl a file in tiny windows.
            result["total_lines"] = total_lines

        # Crawling a file in narrow windows, or in wide ones each continuing the
        # last, can burn a third of the turn budget. Prose in the tool
        # description does not stop it, so say it where the behaviour happens.
        rel = args["path"].replace("\\", "/").strip()
        self._read_counts[rel] = self._read_counts.get(rel, 0) + 1
        window = end - start
        last = self._last_read_spans.get(rel)
        self._last_read_spans[rel] = (start, end)
        # Paging without a limit through a file larger than one read is not a crawl.
        continues = (args.get("limit") is not None and last is not None
                     and last[0] < start <= last[1] < end)
        if (self._read_counts[rel] >= 3 and not truncated and outline is None
                and 0 < window and (window < 40 or continues) and total_lines > 2 * window):
            result["hint"] = (
                f"This is read {self._read_counts[rel]} of {rel}, covering {window} "
                f"of {total_lines} lines. Read the whole function or class you intend "
                f"to change in one call: read_file without limit returns up to "
                f"{MAX_FILE_READ:,} characters from offset. Each window costs a turn "
                "and still omits the enclosing block."
            )

        return result

    def _unreadable_line(self, rel_path: str) -> tuple[int, int] | None:
        """(line, length) of a line read_file can only show clipped, in an
        existing file not yet seen whole. write_file cannot reproduce it."""
        path = self._safe_path(rel_path)
        if rel_path.strip() in self._fully_seen or not os.path.isfile(path):
            return None
        with open_plain(path, "r", root=self.workspace, encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if len(content) <= MAX_FILE_READ:
            return None
        return next(((n, len(line)) for n, line in enumerate(content.split("\n"), 1)
                     if len(gutter_line(n, line)) > MAX_FILE_READ), None)

    def _add_edit_recovery(self, tool: str, args: dict, result: dict) -> None:
        """Attach the edit-recovery ladder's next step to a refused edit.

        First refusal that comes with a ``located_range``: replace_file_lines
        on that range. From the second refused edit on a path: read the whole
        file and write_file it back. A landed edit resets the ladder; a read
        does not count as a write. Kept in the typed execution path so every
        orchestration phase, and every kind of refusal, gets the same ladder.
        """
        path = args["path"].replace("\\", "/")
        if tool in {"modify_file", "replace_file_lines", "write_file", "delete_file"}:
            if self._result_status(result) == "ok":
                self._edit_recovery.pop(path, None)
                self._failed_modifies.pop(path, None)
                self._last_missed_old_text.pop(path, None)
                self._clear_rejections(path)
            elif (tool in {"modify_file", "replace_file_lines"}
                    and result.get("status") not in {"already_applied", "possible_replay"}):
                self._edit_recovery[path] = self._edit_recovery.get(path, 0) + 1
                if tool == "replace_file_lines":
                    # A range edit carries no old_text for _modify_file's own
                    # fingerprinting, so key the rejection on the selected
                    # range. Without this, identical refused range edits leave
                    # last_repeat None and neither _REPEAT_STOP_AT nor the
                    # per-file streak guard can fire.
                    self._failed_modifies[path] = self._failed_modifies.get(path, 0) + 1
                    self._note_rejection(
                        path, f"lines {args.get('start_line')}-{args.get('end_line')}",
                        args.get("new_text") or "",
                    )
        # A modify_file miss that brackets one region, or a stale range edit,
        # already issued a read_id for the span, so steer on the FIRST refusal:
        # it saves a re-read and a guess at line numbers. located_range carries
        # the read_id, lines and instruction; the orchestrator reads only next_tool.
        located = result.get("located_range")
        if located and self._edit_recovery.get(path, 0) < 2:
            result["edit_recovery"] = {"next_tool": "replace_file_lines"}
            return
        step = self.rewrite_step(path)
        # Only on the refusal itself: repeating it on every later read of the
        # path cost 11k chars in one recorded loop.
        if step and tool in {"modify_file", "replace_file_lines"}:
            # One instruction per result: drop the first-miss aids that point
            # back at piecemeal edits.
            for competing in ("located_range", "did_you_mean", "advice"):
                result.pop(competing, None)
            result["edit_recovery"] = {
                "next_tool": "write_file", "path": path,
                "instruction": f"Two edits on this file have been refused. {step} No rejected "
                               "edit was applied; do not mark the requirement done.",
            }

    def rewrite_step(self, path: str) -> str | None:
        """The ladder's top rung for ``path``, or ``None`` while it does not apply.

        It applies from the second refused edit since the last landed one, on a
        file that is open and has no line too long to reproduce. NOT because
        write_file is more reliable (it is not): successful range edits on a
        drifted view overwrite neighbouring classes, so ending the ladder at
        replace_file_lines measurably loses scaffold code. The orchestrator's
        reminders quote this text, so every voice names the same step.
        """
        path = self._rel_key(path)
        if (self._edit_recovery.get(path, 0) < 2 or self._frozen(path)
                or self._unreadable_line(path)):
            return None
        return (f"Stop editing it piecemeal: {REWRITE_ACTION}. Reproduce "
                "every line you read - do not summarise, elide, or drop code you were not "
                "asked to change.")

    def _replace_file_lines(self, args: dict) -> dict:
        """Replace a deliberately selected range from an unchanged, visible read.

        No fuzzy targeting and no re-quotation of old code. Stale handles cannot
        overwrite intervening edits or replay an insertion, including on resume.
        """
        path = self._safe_path(args["path"])
        frozen = self._frozen(args["path"])
        if frozen:
            return frozen
        view = self._read_views.get(args.get("read_id", ""))
        start, end = args.get("start_line"), args.get("end_line")
        if view is None or view[0] != os.path.normcase(path):
            refusal = {"error": "Unknown read_id for this file. No edit applied.",
                       "rejection_kind": "unread_range"}
            return self._with_current_lines(refusal, args["path"], path, start, end,
                                            " Call read_file on the target region first.")
        if not os.path.isfile(path):
            return self._missing_file_result(args["path"])
        with open_plain(path, "r", root=self.workspace, encoding="utf-8") as source:
            before = source.read()
        if self._content_digest(before) != view[1]:
            refusal = {"error": "Stale read_id: the file changed after this read. No edit applied. "
                                "Do not reuse old line numbers or mark the task done.",
                       "rejection_kind": "stale_read"}
            # The requested span as it reads NOW, so no re-read turn is needed.
            if type(start) is not int or type(end) is not int or not 1 <= start <= end:
                start, end = view[2], view[3]
            end = min(end, before.count("\n") + 1)
            located = self._located_range(
                args["path"], path, before, start, end,
                "These are the CURRENT lines of the span you selected; the code may "
                "have moved, so check them first.",
            ) if start <= end else None
            if located:
                refusal["located_range"] = located
            else:
                refusal["error"] += " Read the region again."
            return refusal
        if (type(start) is not int or type(end) is not int
                or not view[2] <= start <= end <= view[3]):
            # read_file's ``offset`` is a 0-based skip; the numbers printed
            # beside each line are 1-based. Models confuse the two and resend
            # the identical call, so name the correction, don't restate the
            # range.
            hint = ""
            if type(start) is int and start == view[2] - 1:
                hint = (f" You selected {start}, one before the first displayed line: "
                        "read_file's offset is a 0-based skip, while the numbers shown "
                        "beside each line are the 1-based ones to use here. Use the "
                        "start_line/end_line that read_file returned.")
            refusal = {"error": f"Select 1-based inclusive lines within the displayed range {view[2]}-{view[3]}."
                                f"{hint} Unseen or truncated lines cannot be replaced.",
                       "rejection_kind": "unread_range",
                       "displayed_start_line": view[2], "displayed_end_line": view[3]}
            return self._with_current_lines(refusal, args["path"], path, start, end,
                                            " Read the complete target block first.")
        replacement = args.get("new_text")
        if not isinstance(replacement, str):
            return {"error": "new_text must be a string containing the complete replacement."}
        replacement = replacement.replace("\r\n", "\n")
        # read_file numbers what the model sees, and a model that selected a
        # range by those numbers often pastes them back. Strip them as
        # modify_file's ladder does, or " 101|       </nav>" lands on disk as
        # invalid source that nothing downstream may catch (e.g. with tsc off).
        numbering = _strip_line_numbers(replacement.split("\n"))
        stripped_numbering = numbering is not None
        if stripped_numbering:
            replacement = "\n".join(numbering)
        # Match read_file's newline-only numbering (splitlines would also
        # split form feeds / Unicode separators inside a source line).
        parts = before.split("\n")
        # Keep the terminal empty line if read_file displayed it. It is an
        # explicit zero-width EOF anchor, not an unseen/out-of-range line.
        lines = [line + "\n" for line in parts[:-1]] + [parts[-1]]
        old = "".join(lines[start - 1:end])
        stray = stray_gutter_line(replacement, before, old)
        if stray:
            return _gutter_refusal("new_text", stray)
        elision = added_elision(replacement, old, args["path"])
        if elision:
            return {"error": f"new_text abbreviates the code at line {elision[0]}: {elision[1].strip()!r}. Write every "
                             f"replacement line in full; no '...' placeholders. {LITERAL_DOTS_HINT}",
                    "rejection_kind": "elision"}
        # Preserve the boundary to the next line, not the caller's indentation.
        if replacement and not replacement.endswith("\n") and old.endswith("\n"):
            replacement += "\n"
        after = "".join(lines[:start - 1]) + replacement + "".join(lines[end:])
        if after == before:
            return {"error": "This range edit makes no change; it is not evidence of implementation. "
                             "The lines you selected already read exactly like new_text. Call "
                             "read_file on the region to see what is actually there, then send "
                             "the change you meant - or mark the task blocked with a reason.",
                    "status": "no_change", "replacements": 0}
        if _rewrites_whole_file(before, old, replacement):
            refusal = self._rewrite_refusal(args["path"].replace("\\", "/"), path, before, after)
            if refusal:
                return refusal
        broke = _new_syntax_error(args["path"], before, after)
        if broke:
            message, line = broke
            return {"error": f"Refused: replacement would make the file unparseable ({message} at line {line}). "
                             "The file was left unchanged. Correct new_text or select the complete enclosing block.",
                    "rejection_kind": "syntax_error", "syntax_line": line,
                    "would_write": "PROPOSED ONLY - NOT APPLIED:\n" + _changed_region(before, after),
                    "current_source": "CURRENT ON-DISK CONTENT:\n" + _changed_region(after, before)}
        unimportable = _breaks_module_import(path, before, after, self.workspace)
        if unimportable:
            return {"error": f"Refused: this edit leaves {args['path']} parseable but no longer "
                             f"importable ({unimportable}). Every router star-imports it, so this "
                             "would take the whole application down. The file was left unchanged. "
                             + _IMPORT_BREAK_ADVICE,
                    "rejection_kind": "breaks_import",
                    "would_write": "PROPOSED ONLY - NOT APPLIED:\n" + _changed_region(before, after)}
        after, auto_imports = self._repair_imports(args["path"], after)
        _commit_source(path, after, self.workspace)
        self._note_edited_view(args["path"], before)
        self._note_task_write(args["path"])
        result = {"status": "modified", "path": args["path"], "replacements": 1,
                  "matched_by": "read_bound_range", "snippet": _changed_region(before, after)}
        if stripped_numbering:
            result["note"] = _GUTTER_STRIPPED_NOTE
        if auto_imports:
            result["auto_imports"] = auto_imports
        self._append_write_feedback(result, args["path"], after)
        return result

    def _with_current_lines(self, refusal: dict, rel: str, path: str, start, end, otherwise: str) -> dict:
        """``refusal`` plus the requested lines of the existing file as they read now, with a
        fresh read_id (``located_range``), so the next call can be the edit; else ``otherwise``
        appended to its error. 9 of 30 recorded range edits were refused this way and each
        cost a read_file turn."""
        located = None
        if (type(start) is int and type(end) is int and 1 <= start <= end
                and os.path.isfile(path)):
            try:
                with open_plain(path, "r", root=self.workspace, encoding="utf-8") as source:
                    content = source.read()
            except (OSError, UnicodeDecodeError):
                content = None
            if content is not None and start <= content.count("\n") + 1:
                located = self._located_range(
                    rel, path, content, start, min(end, content.count("\n") + 1),
                    "These are the CURRENT lines of the span you selected; check them first.")
        if located:
            refusal["located_range"] = located
        else:
            refusal["error"] += otherwise
        return refusal

    def _missing_file_result(self, requested: str) -> dict:
        """Suggest real workspace paths, without guessing or remapping the read."""
        requested = requested.replace("\\", "/")
        result = {
            "error": f"File not found: {requested}",
            "advice": "Use list_files or read one of the existing paths below; no path was substituted.",
        }
        candidates: list[tuple[float, str]] = []
        inspected = 0
        for root, dirs, names in walk_plain(self.workspace):
            dirs[:] = sorted(d for d in dirs if d not in WORKSPACE_SKIP_DIRS and not d.startswith("."))
            for name in sorted(names):
                if name.startswith("."):
                    continue
                rel = os.path.relpath(os.path.join(root, name), self.workspace).replace("\\", "/")
                try:
                    self._safe_path(rel)  # Do not expose outside-workspace symlink targets.
                except ValueError:
                    continue
                score = SequenceMatcher(None, requested.lower(), rel.lower()).ratio()
                if name.lower() == requested.rsplit("/", 1)[-1].lower():
                    score += 1
                candidates.append((score, rel))
                inspected += 1
                if inspected >= 2000:
                    break
            if inspected >= 2000:
                break
        result["suggested_paths"] = [rel for _, rel in sorted(candidates, reverse=True)[:8]]
        return result

    @staticmethod
    def _content_digest(content: str) -> str:
        return hashlib.sha256(content.replace("\r\n", "\n").encode("utf-8")).hexdigest()

    def _write_file(self, args: dict) -> dict:
        rel_path = args["path"].replace("\\", "/")
        path = self._safe_path(rel_path)
        frozen = self._frozen(rel_path)
        if frozen:
            return frozen

        # read_file numbers what the model sees and Qwen pastes the gutter
        # back. Strip it, or a rewrite arriving as "   1| import re" is refused
        # as "unexpected indent at line 1" and resent unchanged (most of Qwen's
        # write_file refusals). Only read_file's exact display of a whole file
        # counts: numbered data (a .psv id column) is kept, and so is a new
        # file's "1| setup | done" table, which no read could have displayed.
        content = args.get("content")
        unnumbered = (strip_read_display(content.split("\n"), unpadded=os.path.isfile(path))
                      if isinstance(content, str) else None)
        if unnumbered is not None:
            args = {**args, "content": "\n".join(unnumbered)}

        # Rewriting a file the model has not seen in full this run is a
        # rewrite from memory, which loses scaffold code.
        if os.path.isfile(path) and rel_path.strip() not in self._known_paths:
            return {"error": (
                f"{args['path']} exists and you have not read it this run. Call "
                "read_file first, then modify_file for targeted changes (write_file "
                "only if a full rewrite is really needed)."
            )}
        long_line = self._unreadable_line(rel_path)
        if long_line:
            return {"error": (
                f"{args['path']} exists and its line {long_line[0]} ({long_line[1]} chars) is "
                "longer than read_file can show, so a full rewrite would drop it. Edit the "
                "file with modify_file instead."
            )}
        if os.path.isfile(path) and rel_path.strip() not in self._fully_seen:
            if rel_path.strip() in self._evicted_views:
                return {"error": (
                    f"{args['path']} exists and the conversation no longer shows all of it: "
                    "its earlier copies were omitted. Read it again with read_file before "
                    "rewriting it, or edit it with modify_file."
                )}
            return {"error": (
                f"{args['path']} exists and you have read only part of it this run; "
                "a full rewrite would drop the lines you have not seen. Read the "
                "rest with read_file, or edit the part you read with modify_file."
            )}

        before = None
        if os.path.isfile(path):
            with open_plain(path, "r", root=self.workspace, encoding="utf-8", errors="ignore") as f:
                before = f.read()
            if self._content_digest(before) != self._fully_seen[rel_path.strip()]:
                return {"error": (
                    f"{args['path']} changed after you last saw it, by a command or a generator: a full "
                    "rewrite would drop that change. Read it again with read_file before rewriting it, "
                    "or edit it with modify_file."
                )}
            refusal = self._rewrite_refusal(rel_path, path, before, args["content"])
            if refusal:
                return refusal
            broke = _new_syntax_error(rel_path, before, args["content"])
            if broke:
                msg, line_no = broke
                return {
                    "error": (
                        f"Refused: this rewrite would make {args['path']} unparseable "
                        f"({msg} at line {line_no}); the file was left unchanged. Fix "
                        "the syntax and resend the full content."
                    ),
                    "rejection_kind": "syntax_error",
                    "syntax_line": line_no,
                    "would_write": "PROPOSED ONLY - NOT APPLIED; these are not current file contents:\n"
                    + _changed_region(before, args["content"]),
                    "current_source": "CURRENT ON-DISK CONTENT - unchanged by this refused rewrite:\n"
                    + _changed_region(args["content"], before),
                }
            unimportable = _breaks_module_import(path, before, args["content"], self.workspace)
            if unimportable:
                return {"error": f"Refused: this rewrite leaves {args['path']} parseable but no longer "
                                 f"importable ({unimportable}). Every router star-imports it, so this "
                                 "would take the whole application down. The file was left unchanged. "
                                 + _IMPORT_BREAK_ADVICE,
                        "rejection_kind": "breaks_import",
                        "would_write": "PROPOSED ONLY - NOT APPLIED:\n"
                        + _changed_region(before, args["content"])}
        stray = stray_gutter_line(args["content"], before or "", before or "")
        if stray:
            return _gutter_refusal("content", stray)
        repaired, auto_imports = self._repair_imports(rel_path, args["content"])
        args = {**args, "content": repaired}
        makedirs_plain(os.path.dirname(path), root=self.workspace)
        _commit_source(path, args["content"], self.workspace)
        if before is None:
            self._created_files.add(rel_path)
        if before != args["content"]:
            self._note_task_write(args["path"])
        result = {"status": "written", "path": args["path"], "size": len(args["content"])}
        if unnumbered is not None:
            result["note"] = _GUTTER_STRIPPED_NOTE
        if auto_imports:
            result["auto_imports"] = auto_imports
        self._known_paths.add(args["path"].replace("\\", "/").strip())
        self._fully_seen[args["path"].replace("\\", "/").strip()] = self._named_file_digest(rel_path)
        self._append_write_feedback(result, rel_path, args["content"])
        return result

    def _note_edited_view(self, rel_path: str, before: str) -> None:
        """A file seen whole stays so through the model's own edit of ``before``: the result shows the change."""
        path = rel_path.replace("\\", "/").strip()
        if self._fully_seen.get(path) == self._content_digest(before):
            self._fully_seen[path] = self._named_file_digest(path)

    def _rewrite_refusal(self, rel_path: str, path: str, before: str, after: str) -> dict | None:
        """The rewrite rule: ``after`` must keep the code of a file this run did not
        create, when it is a generated file over 200 lines or, in a modify run, any
        file over 15 lines. Small files and the model's own files change freely."""
        limit = (_MODIFY_RUN_REWRITE_LINES if self._modify_guard
                 else _GENERATED_REWRITE_LINES if rel_path in self._generator_files else None)
        existing_lines = before.count("\n") + 1
        if not limit or rel_path in self._created_files or existing_lines <= limit:
            return None
        loss = _rewrite_loss(rel_path, before, after)
        if not loss:
            return None
        origin = ("was created by a BESSER generator" if rel_path in self._generator_files
                  else "existed before this run")
        read_id = self._whole_view_id(path, before)
        tools = (f"modify_file, or replace_file_lines with read_id {read_id}"
                 if read_id else "modify_file or replace_file_lines")
        return {"error": (
            f"'{rel_path}' {origin} ({existing_lines} lines) and {loss}. Keep that code. To remove "
            f"code on purpose, replace only its own lines with an empty new_text ({tools}); to "
            "rename it, edit only the line that names it."
        ), "rejection_kind": "rewrite_loss"}

    def mark_known(self, paths) -> None:
        """Record files whose contents the model was shown (scaffold snapshot)."""
        for p in paths:
            path = str(p).replace("\\", "/").strip()
            self._known_paths.add(path)
            self._fully_seen[path] = self._named_file_digest(path)

    # Three is the figure Cline (consecutiveMistakeCount) and Roo
    # (DEFAULT_CONSECUTIVE_MISTAKE_LIMIT) both settled on.
    _MAX_MODIFY_MISSES = 3

    def _rel_key(self, path: str) -> str:
        """``path`` as execute_typed rewrites it, so ``./app.py`` finds ``app.py``."""
        try:
            return os.path.relpath(self._safe_path(path.strip()), self.workspace).replace("\\", "/")
        except ValueError:
            return path.replace("\\", "/").strip()

    def consecutive_modify_misses(self, path: str) -> int:
        """Failed modify_file attempts on ``path`` since its last successful edit."""
        return self._failed_modifies.get(self._rel_key(path), 0)

    def repeat_rejections(self, path: str) -> int:
        """Highest number of times one already-rejected edit was sent to ``path``."""
        return self._repeat_hits.get(self._rel_key(path), 0)

    def freeze_path(self, path: str, reason: str) -> None:
        """Close ``path`` to modify_file / write_file for the rest of the run."""
        self._frozen_paths[self._rel_key(path)] = reason

    def _frozen(self, rel_path: str) -> dict | None:
        """The refusal of an edit to ``rel_path``, or None when it may be edited."""
        if is_generated_client(rel_path) and self._rel_key(rel_path) in self._generator_files:
            return {"error": (
                f"{rel_path} is the generated API client: a regeneration writes it from the model, so it "
                "is not edited by hand. Call a route it lacks with its apiRequest(method, path, { query, "
                "body }) from your own module or page, and declare a type it lacks there too."
            ), "rejection_kind": "generated_client"}
        reason = self._frozen_paths.get(rel_path.strip())
        if reason is None:
            return None
        return {
            "error": (
                f"{rel_path} is closed for edits for the rest of this run "
                f"({reason}). Continue with other work or finish."
            ),
        }

    # Refusals at one target before the orchestrator's escalation is told,
    # counting redrafts. One above the exact-text threshold (_REPEAT_FORCE_AT
    # = 3): alternating drafts slow the exact-text counter, yet a third
    # genuinely different edit to one range can still land. Advisory - it
    # steers strategy, it refuses nothing.
    _TARGET_REPEAT_AT = 4

    def _note_rejection(self, rel_path: str, old_text: str, new_text: str) -> int:
        """Record a rejected edit; return how often this exact call has now been seen."""
        key = (rel_path.strip(), old_text, new_text)
        target = (key[0], old_text)
        with self._bookkeeping_lock:
            seen = self._rejected_edits.get(key, 0) + 1
            self._rejected_edits[key] = seen
            hits = self._rejected_targets.get(target, 0) + 1
            self._rejected_targets[target] = hits
            reported = max(seen if seen > 1 else 0,
                           hits if hits >= self._TARGET_REPEAT_AT else 0)
            if reported:
                self._repeat_hits[key[0]] = max(self._repeat_hits.get(key[0], 0), reported)
                self._repeat_reports[key[0]] = reported
        return seen

    @property
    def last_repeat(self) -> tuple[str, int] | None:
        """``(path, times seen)`` with the highest count among paths whose
        latest call repeated a rejected edit; None when there is none."""
        with self._bookkeeping_lock:
            return max(self._repeat_reports.items(), key=lambda item: item[1], default=None)

    def _clear_rejections(self, rel_path: str) -> None:
        key_path = rel_path.strip()
        with self._bookkeeping_lock:
            for key in [k for k in self._rejected_edits if k[0] == key_path]:
                del self._rejected_edits[key]
            for key in [k for k in self._rejected_targets if k[0] == key_path]:
                del self._rejected_targets[key]
            self._repeat_hits.pop(key_path, None)
            self._repeat_reports.pop(key_path, None)

    def _build_modify_miss_error(
        self,
        *,
        args_path: str,
        rel_path: str,
        path: str,
        content: str,
        old_text: str,
        completed: tuple[tuple[int, int], ...],
        indent_shifted: bool,
        misses: int,
        resent: bool,
        hunk_prefix: str = "",
    ) -> dict:
        """Build structured miss recovery (located_range / did_you_mean / replay / elision)."""
        hint = find_similar_lines(old_text, content)
        span = locate_anchored_span(content, old_text)
        unread = (
            f"You have not read {args_path} this run, so old_text cannot be a "
            "copy of it: call read_file (offset/limit for a region) and quote from "
            "that. "
            if rel_path.strip() not in self._known_paths else ""
        )
        elision = added_elision(old_text, content, rel_path)
        retained_anchor = any(
            locate_chunk(content[lo:hi], old_text)
            for lo, hi in completed
        )
        if elision:
            line_no, line = elision
            err: dict = {
                "error": hunk_prefix + (
                    f"old_text abbreviates the file at line {line_no}: "
                    f"{line.strip()!r}. old_text must be the exact literal text, "
                    "never a shortened quote - call read_file on that region and "
                    "copy the full lines verbatim."
                ),
            }
        elif retained_anchor:
            err = {
                "status": "possible_replay",
                "replacements": 0,
                "error": hunk_prefix + (
                    f"Refused possible duplicate insertion in {args_path}: "
                    "the matching anchor is already inside replacement-shaped content. "
                    "No successful-edit receipt proves this request was applied. "
                    "The file was not changed; do not mark the task done on this basis. "
                    "Read the region and use a distinct surrounding anchor for a different change."
                ),
            }
        elif resent:
            err = {
                "error": hunk_prefix + (
                    f"This exact old_text was already rejected on {args_path} and "
                    "the file still does not contain it, so resending it cannot "
                    "succeed. Do not send it again. " + _ANCHOR_ADVICE
                ),
            }
        elif indent_shifted and (raw := content.find(old_text)) >= 0:
            quoted = len(old_text) - len(old_text.lstrip(" \t"))
            in_file = raw - (content.rfind("\n", 0, raw) + 1) + quoted
            err = {
                "error": hunk_prefix + (
                    f"old_text's first line is indented differently from "
                    f"{args_path}: the file's line has {in_file} leading "
                    f"spaces, the quote has {quoted}. Copy the line's "
                    "indentation exactly from read_file output."
                ),
            }
        elif not hint and not span:
            err = {
                "error": hunk_prefix + (
                    unread + f"old_text not found in {args_path}, and no region "
                    "of the current source closely resembles it. The file was not changed. "
                    "Read the target region and quote existing lines verbatim, "
                    "not a proposed edit that was refused. "
                    + _missing_definition(old_text, content) + _ANCHOR_ADVICE
                ),
            }
        else:
            err = {
                "error": hunk_prefix + (
                    unread + f"old_text not found in {args_path}. "
                    f"File has {content.count(chr(10))+1} lines, {len(content)} chars. "
                    f"Make sure old_text matches exactly including whitespace/indentation."
                ),
            }

        escaped = describe_escape_mismatch(content, old_text)
        if escaped:
            err["error"] = escaped + " " + err["error"]

        if span and err.get("status") != "possible_replay":
            located = self._located_range(
                args_path, path, content, span[0], span[1],
                "Your old_text brackets exactly these lines.",
            )
            if located:
                err["located_range"] = located
        if hint and "located_range" not in err:
            err["did_you_mean"] = (
                "Closest lines actually in the file - copy old_text verbatim "
                "from here:" + chr(10) + hint
            )
        if misses > self._MAX_MODIFY_MISSES:
            err["error"] = (
                f"modify_file has missed {misses} times in a row on {args_path}. "
                + err["error"]
            )
        return err

    def _validate_and_commit_modify(
        self,
        *,
        args_path: str,
        rel_path: str,
        path: str,
        content: str,
        new_content: str,
        receipt_key: Any,
        rej_old: str,
        rej_new: str,
        matched_by: str,
        replacements: int,
        rewrites_whole: bool,
        hunks_applied: int | None = None,
    ) -> dict:
        """Run final guards (no-op, rewrite-loss, syntax, import probe), repair imports, and commit once."""
        if new_content == content:
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, rej_old, rej_new)
            return {
                "status": "no_change", "replacements": 0,
                "error": "This edit makes no change after normalization. Do not resend it; "
                         "this is not evidence of completion. Read the current region for a different change.",
            }

        if rewrites_whole:
            refusal = self._rewrite_refusal(rel_path, path, content, new_content)
            if refusal:
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, rej_new)
                return refusal

        broke = _new_syntax_error(rel_path, content, new_content)
        if broke:
            msg, line_no = broke
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, rej_old, rej_new)
            return {
                "error": (
                    f"Refused: this edit would make {args_path} unparseable "
                    f"({msg} at line {line_no}) and the file was left unchanged. "
                    "Check the indentation of new_text against the surrounding code "
                    "and that every block you open is closed."
                ),
                "rejection_kind": "syntax_error",
                "syntax_line": line_no,
                "would_write": "PROPOSED ONLY - NOT APPLIED; these are not current file contents:\n"
                + _changed_region(content, new_content),
                "current_source": "CURRENT ON-DISK CONTENT - unchanged by this refused edit:\n"
                + _changed_region(new_content, content),
            }

        unimportable = _breaks_module_import(path, content, new_content, self.workspace)
        if unimportable:
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, rej_old, rej_new)
            return {
                "error": (
                    f"Refused: this edit leaves {args_path} parseable but no longer "
                    f"importable ({unimportable}). Every router star-imports it, so this "
                    "would take the whole application down. The file was left unchanged. "
                    + _IMPORT_BREAK_ADVICE
                ),
                "rejection_kind": "breaks_import",
                "would_write": "PROPOSED ONLY - NOT APPLIED:\n"
                + _changed_region(content, new_content),
            }

        new_content, auto_imports = self._repair_imports(rel_path, new_content)
        _commit_source(path, new_content, self.workspace)
        digest = self._content_digest(new_content)
        self._edit_receipts[receipt_key] = digest
        self._note_edited_view(rel_path, content)
        self._note_task_write(args_path)
        self._failed_modifies.pop(rel_path, None)
        self._last_missed_old_text.pop(rel_path, None)
        self._clear_rejections(rel_path)
        self._known_paths.add(rel_path.strip())
        result: dict[str, Any] = {
            "status": "modified",
            "path": args_path,
            "replacements": replacements,
        }
        if hunks_applied is not None:
            result["hunks_applied"] = hunks_applied
        result["snippet"] = _changed_region(content, new_content)
        if matched_by != "exact":
            result["matched_by"] = matched_by
        if auto_imports:
            result["auto_imports"] = auto_imports
        self._append_write_feedback(result, rel_path, new_content)
        return result

    def _modify_file_batch(
        self,
        args: dict,
        *,
        path: str,
        rel_path: str,
        replace_all: bool,
    ) -> dict:
        """Apply an ordered list of ``{old_text, new_text}`` hunks atomically."""
        raw_edits = args.get("edits")
        if not isinstance(raw_edits, list) or not raw_edits:
            return {
                "error": "edits must be a non-empty list of {old_text, new_text} objects.",
            }
        normalized_hunks: list[tuple[str, str]] = []
        for idx, item in enumerate(raw_edits, 1):
            if not isinstance(item, dict):
                return {
                    "error": (
                        f"modify_file was not run: edits hunk {idx} must be an object "
                        f"with 'old_text' and 'new_text', got {_json_type(item)}."
                    ),
                    "failed_hunk": idx,
                }
            old_raw = item.get("old_text")
            new_raw = item.get("new_text")
            if not isinstance(old_raw, str) or not isinstance(new_raw, str):
                return {
                    "error": (
                        f"modify_file was not run: edits hunk {idx} must have string "
                        "'old_text' and 'new_text'."
                    ),
                    "failed_hunk": idx,
                }
            normalized_hunks.append((
                old_raw.replace("\r\n", "\n"),
                new_raw.replace("\r\n", "\n"),
            ))

        batch_sig = tuple(normalized_hunks)
        rej_old = repr(batch_sig)
        frozen = self._frozen(rel_path)
        if frozen:
            self._note_rejection(rel_path, rej_old, "")
            return frozen

        with open_plain(path, "r", root=self.workspace, encoding="utf-8") as f:
            content = f.read()

        receipt_key = (os.path.normcase(path), batch_sig, replace_all)
        if self._edit_receipts.get(receipt_key) == self._content_digest(content):
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, rej_old, "")
            return {
                "status": "already_applied", "replacements": 0,
                "error": (
                    f"This exact edit batch was already applied to {args['path']} and "
                    "the file still matches its recorded post-edit state. Do not resend it. "
                    "This confirms the edit only, not completion of the requirement."
                ),
            }

        if (
            self.consecutive_modify_misses(rel_path) >= self._MAX_MODIFY_MISSES
            and self._rejected_edits.get((rel_path.strip(), rej_old, ""), 0) > 0
        ):
            self._note_rejection(rel_path, rej_old, "")
            return {
                "error": (
                    f"modify_file has missed {self._MAX_MODIFY_MISSES} times in a row on "
                    f"{args['path']} and this exact call was already rejected, so it is "
                    "refused. Do not send it again."
                ),
            }

        buf = content
        total_replacements = 0
        matched_modes: list[str] = []
        replaced_non_blank = 0
        has_non_blank_new = False
        total_hunks = len(normalized_hunks)

        for hunk_idx, (old_text, new_text) in enumerate(normalized_hunks, 1):
            hunk_prefix = f"Hunk {hunk_idx} of {total_hunks} failed in {args['path']} (no edits were applied): "
            if not old_text.strip():
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                return {
                    "error": hunk_prefix + "old_text is empty or whitespace only.",
                    "failed_hunk": hunk_idx,
                    "total_hunks": total_hunks,
                }
            if old_text == new_text:
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                return {
                    "error": hunk_prefix + "old_text and new_text are identical.",
                    "failed_hunk": hunk_idx,
                    "total_hunks": total_hunks,
                }
            new_elision = added_elision(new_text, old_text, rel_path)
            if new_elision:
                line_no, line = new_elision
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                return {
                    "error": hunk_prefix + (
                        f"new_text abbreviates the code at line {line_no}: {line.strip()!r}. "
                        f"Write out every line in full. {LITERAL_DOTS_HINT}"
                    ),
                    "failed_hunk": hunk_idx,
                    "total_hunks": total_hunks,
                }
            stray = stray_gutter_line(new_text, buf, old_text)
            if stray:
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                refusal = _gutter_refusal("new_text", stray)
                refusal["error"] = hunk_prefix + refusal["error"]
                refusal["failed_hunk"] = hunk_idx
                refusal["total_hunks"] = total_hunks
                return refusal

            outcome = apply_edit(buf, old_text, new_text, replace_all=replace_all)
            if outcome.ambiguous_exact_locations:
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                return {
                    "error": hunk_prefix + (
                        f"old_text occurs {len(outcome.ambiguous_exact_locations)} times and is "
                        "ambiguous. Include surrounding lines so it matches one place."
                    ),
                    "occurrences": list(outcome.ambiguous_exact_locations),
                    "failed_hunk": hunk_idx,
                    "total_hunks": total_hunks,
                }
            if outcome.ambiguous_flexible:
                self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
                self._note_rejection(rel_path, rej_old, "")
                return {
                    "error": hunk_prefix + (
                        "old_text is ambiguous after whitespace normalization. "
                        "Include surrounding lines to identify one location."
                    ),
                    "failed_hunk": hunk_idx,
                    "total_hunks": total_hunks,
                }
            if outcome.content is None:
                misses = self._failed_modifies.get(rel_path, 0) + 1
                self._failed_modifies[rel_path] = misses
                self._note_rejection(rel_path, rej_old, "")
                resent = self._last_missed_old_text.get(rel_path) == outcome.matched_old_text
                self._last_missed_old_text[rel_path] = outcome.matched_old_text
                # Compute recovery hints against the untouched on-disk content so any
                # issued read_id matches what is actually on disk. When prior hunks
                # mutated buf, recompute completed_spans/indent_shifted against content
                # so offsets never misalign with the untouched file.
                disk_completed = (
                    outcome.completed_spans if buf == content
                    else replacement_spans(content, new_text.replace("\r\n", "\n"))
                )
                disk_indent_shifted = outcome.indent_shifted if buf == content else (
                    outcome.matched_old_text in content
                    and not anchored_occurrences(content, outcome.matched_old_text)
                )
                err = self._build_modify_miss_error(
                    args_path=args["path"],
                    rel_path=rel_path,
                    path=path,
                    content=content,
                    old_text=outcome.matched_old_text,
                    completed=disk_completed,
                    indent_shifted=disk_indent_shifted,
                    misses=misses,
                    resent=resent,
                    hunk_prefix=hunk_prefix,
                )
                err["failed_hunk"] = hunk_idx
                err["total_hunks"] = total_hunks
                return err

            buf = outcome.content
            total_replacements += outcome.replacements
            matched_modes.append(outcome.matched_by)
            replaced_non_blank += _non_blank_lines(outcome.matched_old_text) * outcome.replacements
            has_non_blank_new |= bool(new_text.strip())

        batch_matched_by = (
            "flexible" if "flexible" in matched_modes
            else "typographic" if "typographic" in matched_modes
            else "exact"
        )
        rewrites_whole = has_non_blank_new and (
            replaced_non_blank >= _REWRITE_SPAN_SHARE * _non_blank_lines(content)
        )
        return self._validate_and_commit_modify(
            args_path=args["path"],
            rel_path=rel_path,
            path=path,
            content=content,
            new_content=buf,
            receipt_key=receipt_key,
            rej_old=rej_old,
            rej_new="",
            matched_by=batch_matched_by,
            replacements=total_replacements,
            rewrites_whole=rewrites_whole,
            hunks_applied=total_hunks,
        )

    def _modify_file(self, args: dict) -> dict:
        """Targeted search-and-replace, with a flexible apply ladder.

        Supports either single-hunk ``(old_text, new_text)`` or atomic batched
        ``edits=[{old_text, new_text}, ...]``.
        """
        path = self._safe_path(args["path"])
        if not os.path.isfile(path):
            return self._missing_file_result(args["path"])
        rel_path = args["path"].replace("\\", "/")
        # This call is the path's latest; it reports again only if it repeats.
        self._repeat_reports.pop(rel_path.strip(), None)
        replace_all = args.get("replace_all") is True

        has_edits = args.get("edits") is not None
        has_single = args.get("old_text") is not None or args.get("new_text") is not None
        if has_edits and has_single:
            return {
                "error": (
                    "modify_file was not run: ambiguous arguments. "
                    "Pass either 'edits' or 'old_text'/'new_text', not both."
                ),
            }

        if has_edits:
            return self._modify_file_batch(
                args, path=path, rel_path=rel_path, replace_all=replace_all,
            )

        if "old_text" not in args or "new_text" not in args:
            return {
                "error": (
                    "missing required argument: modify_file requires either 'edits' "
                    "(non-empty list of {old_text, new_text}) or both 'old_text' and 'new_text'."
                ),
            }

        # read() normalizes file newlines; normalize quoted text identically.
        old_text = args["old_text"].replace("\r\n", "\n")
        new_text = args["new_text"].replace("\r\n", "\n")
        frozen = self._frozen(rel_path)
        if frozen:
            self._note_rejection(rel_path, old_text, new_text)
            return frozen
        with open_plain(path, "r", root=self.workspace, encoding="utf-8") as f:
            content = f.read()
        receipt_key = (os.path.normcase(path), old_text, new_text, replace_all)
        if not old_text.strip():
            return {
                "error": "old_text is empty or whitespace only. To create a file "
                         "or append to it, use write_file instead.",
            }
        if self._edit_receipts.get(receipt_key) == self._content_digest(content):
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, old_text, new_text)
            line_no = locate_chunk(content, new_text) if new_text.strip() else None
            result = {
                "status": "already_applied", "replacements": 0,
                "error": (
                    f"This exact edit was successfully applied to {args['path']} and "
                    "the file still matches its recorded post-edit state. "
                    + (f"The replacement is already in the file at line {line_no}. " if line_no else "")
                    + "Do not resend it. "
                    "This confirms the edit only, not completion of the requirement."
                ),
            }
            hint = find_similar_lines(new_text, content) if new_text.strip() else None
            if hint:
                result["did_you_mean"] = "Current file lines for a different edit:\n" + hint
            return result
        if (
            self.consecutive_modify_misses(rel_path) >= self._MAX_MODIFY_MISSES
            and self._rejected_edits.get((rel_path.strip(), old_text, new_text), 0) > 0
        ):
            self._note_rejection(rel_path, old_text, new_text)
            return {
                "error": (
                    f"modify_file has missed {self._MAX_MODIFY_MISSES} times in a row on "
                    f"{args['path']} and this exact call was already rejected, so it is "
                    "refused. Do not send it again."
                ),
            }
        if old_text == new_text:
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            seen = self._note_rejection(rel_path, old_text, new_text)
            where = ""
            line_no = locate_chunk(content, new_text) if new_text.strip() else None
            if line_no:
                where = (
                    f" The identical text is already in the file at line {line_no}; "
                    "this is not evidence of an implemented change."
                )
            if seen > 1:
                return {
                    "error": (
                        f"This identical no-op call was already rejected {seen - 1} "
                        f"time(s) on {args['path']} and cannot succeed.{where} Do not "
                        "send it again. Make a real change or mark the task blocked with a reason."
                    ),
                }
            return {
                "error": (
                    "old_text and new_text are identical, so this call changes "
                    f"nothing.{where} Do not resend it. For a different change, send "
                    "old_text = the current lines copied from read_file output and "
                    "new_text = the changed lines."
                ),
            }
        new_elision = added_elision(new_text, old_text, rel_path)
        if new_elision:
            line_no, line = new_elision
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, old_text, new_text)
            return {
                "error": (
                    f"new_text abbreviates the code at line {line_no}: {line.strip()!r}. "
                    "new_text must be the complete literal text to write - an editor "
                    f"cannot expand \"...\". Write out every line in full. {LITERAL_DOTS_HINT}"
                ),
            }
        stray = stray_gutter_line(new_text, content, old_text)
        if stray:
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, old_text, new_text)
            return _gutter_refusal("new_text", stray)

        outcome = apply_edit(content, old_text, new_text, replace_all=replace_all)
        if outcome.ambiguous_exact_locations:
            occurrences = len(outcome.ambiguous_exact_locations)
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, old_text, new_text)
            return {
                "error": (
                    f"old_text occurs {occurrences} times in {args['path']} and is "
                    "ambiguous. Include surrounding lines so it matches exactly "
                    "one place, or set replace_all=true only when every occurrence "
                    "must change."
                ),
                "occurrences": list(outcome.ambiguous_exact_locations),
            }
        if outcome.ambiguous_flexible:
            self._failed_modifies[rel_path] = self._failed_modifies.get(rel_path, 0) + 1
            self._note_rejection(rel_path, old_text, new_text)
            return {"error": "old_text is ambiguous after whitespace normalization. "
                             "Include surrounding lines to identify one location. "
                             "replace_all requires exact quoted occurrences."}
        if outcome.content is None:
            misses = self._failed_modifies.get(rel_path, 0) + 1
            self._failed_modifies[rel_path] = misses
            self._note_rejection(rel_path, outcome.matched_old_text, new_text)
            resent = self._last_missed_old_text.get(rel_path) == outcome.matched_old_text
            self._last_missed_old_text[rel_path] = outcome.matched_old_text
            return self._build_modify_miss_error(
                args_path=args["path"],
                rel_path=rel_path,
                path=path,
                content=content,
                old_text=outcome.matched_old_text,
                completed=outcome.completed_spans,
                indent_shifted=outcome.indent_shifted,
                misses=misses,
                resent=resent,
            )

        rewrites_whole = _rewrites_whole_file(
            content, outcome.matched_old_text, new_text,
            outcome.replacements if replace_all else 1,
        )
        return self._validate_and_commit_modify(
            args_path=args["path"],
            rel_path=rel_path,
            path=path,
            content=content,
            new_content=outcome.content,
            receipt_key=receipt_key,
            rej_old=outcome.matched_old_text,
            rej_new=new_text,
            matched_by=outcome.matched_by,
            replacements=outcome.replacements,
            rewrites_whole=rewrites_whole,
        )

    def _import_findings(self) -> list[str]:
        """The workspace's Python and frontend imports that resolve to no file."""
        from besser.spec_driven_agent.validation.frontend_resolution import collect_frontend_resolution_issues
        from besser.spec_driven_agent.validation.python_imports import _unresolvable_local_imports

        return [*_unresolvable_local_imports(self.workspace), *collect_frontend_resolution_issues(self.workspace)]

    def _delete_file(self, args: dict) -> dict:
        """Delete a regular file from the workspace.

        Refuses to delete directories — the LLM should never need to
        recursively wipe a tree, and an accidental glob expansion at the
        prompt level would be catastrophic. Path traversal is blocked by
        ``_safe_path`` (same containment check used by every other file
        tool). The result names the imports the delete left unresolved.
        """
        path = self._safe_path(args["path"])
        if not os.path.exists(path):
            return {"error": f"File not found: {args['path']}"}
        frozen = self._frozen(args["path"])
        if frozen:
            return frozen
        if os.path.isdir(path):
            return {
                "error": (
                    f"Refused to delete: {args['path']} is a directory. "
                    "delete_file only removes regular files."
                ),
            }
        unresolved_before = set(self._import_findings())
        try:
            remove_plain(path, root=self.workspace)
        except OSError as exc:
            return {"error": f"Failed to delete {args['path']}: {exc}"}
        self._note_task_write(args["path"], deleted=True)
        result = {"status": "deleted", "path": args["path"]}
        still_imported = [finding for finding in self._import_findings() if finding not in unresolved_before]
        if still_imported:
            result["still_imported"] = still_imported[:10]
            result["note"] = "Other files still import what was deleted: change or remove those imports."
        return result

    def _read_model(self, args: dict) -> dict:
        """The domain model's overview, or one class or enumeration in full (``inspect_model``)."""
        refusal = self._require_domain_model("read_model")
        if refusal:
            return refusal
        name = args.get("name")
        if name is not None and not isinstance(name, str):
            return {"error": "name must be a string: a class or enumeration name."}
        return inspect_model(serialize_domain_model(self.domain_model), (name or "").strip() or None)

    def _search_in_files(self, args: dict) -> dict:
        """Search for a pattern across workspace files (or a scoped path)."""
        from besser.spec_driven_agent.agent.prompt_builder import is_bulk_file

        pattern = args["pattern"]
        file_glob = args.get("file_glob", "*")
        if "/" in file_glob or "\\" in file_glob:
            # An empty result would read as "pattern absent".
            return {"error": (
                f"file_glob {file_glob!r} contains a path separator, but it is matched "
                "against file NAMES only, so it would match nothing. Use a name pattern "
                "such as '*.tsx', or search everything and read the 'file' of each match."
            )}
        context_lines = args.get("context_lines", 0)
        if isinstance(context_lines, bool) or not isinstance(context_lines, int) or context_lines < 0:
            return {"error": "context_lines must be an integer between 0 and 5."}
        if context_lines > _SEARCH_CONTEXT_MAX:
            # 16 of 19 recorded search failures asked for 6: clamp, do not cost a turn.
            result = self._search_in_files({**args, "context_lines": _SEARCH_CONTEXT_MAX})
            if "error" not in result:
                result["note"] = (f"context_lines={context_lines} is over the maximum; "
                                  f"{_SEARCH_CONTEXT_MAX} lines of context are shown.")
            return result
        output_mode = args.get("output_mode", "content")
        if output_mode not in ("content", "files_with_matches", "count"):
            return {
                "error": (
                    f"output_mode must be one of content, files_with_matches, count; "
                    f"got {output_mode!r}"
                ),
            }

        scope_path = (args.get("path") or "").strip()
        single_file: str | None = None
        walk_root = self.workspace
        if scope_path and scope_path != ".":
            if _is_run_record(scope_path):
                return {"error": f"Cannot access internal run record: {scope_path}"}
            try:
                target = self._safe_path(scope_path)
            except ValueError as exc:
                return {"error": str(exc)}
            if not os.path.exists(target):
                return {"error": f"Path not found: {scope_path}"}
            if os.path.isfile(target):
                single_file = target
            elif os.path.isdir(target):
                walk_root = target
            else:
                return {"error": f"Not a regular file or directory: {scope_path}"}

        skipped_bulk = False
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            # Fall back to literal search
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        def _candidate_files():
            nonlocal skipped_bulk
            if single_file is not None:
                fname = os.path.basename(single_file)
                if not fnmatch.fnmatch(fname, file_glob):
                    return
                rel_path = os.path.relpath(single_file, self.workspace).replace("\\", "/")
                if rel_path.startswith(".besser_") and not rel_path.startswith(
                    COMMAND_OUTPUT_DIR + "/"
                ):
                    return
                if not self._resolves_inside(single_file):
                    return
                yield single_file, rel_path
                return

            for root, dirs, filenames in walk_project(walk_root, _UNSEARCHED_DIRS, self.workspace, written_only=True):
                dirs.sort(key=lambda name: name == COMMAND_OUTPUT_DIR)
                for fname in filenames:
                    if not fnmatch.fnmatch(fname, file_glob):
                        continue
                    if fname != file_glob and is_bulk_file(fname):
                        skipped_bulk = True
                        continue
                    abs_path = os.path.join(root, fname)
                    rel_path = os.path.relpath(abs_path, self.workspace).replace("\\", "/")
                    if rel_path.startswith(".besser_") and not rel_path.startswith(
                        COMMAND_OUTPUT_DIR + "/"
                    ):
                        continue
                    if not self._resolves_inside(abs_path):
                        continue
                    yield abs_path, rel_path

        bulk_note = (
            "lock files, minified bundles, source maps and binaries; "
            "name one exactly in file_glob to search it"
        )

        if output_mode == "files_with_matches":
            matched_files: list[str] = []
            for abs_path, rel_path in _candidate_files():
                try:
                    with open_plain(abs_path, "r", root=self.workspace, encoding="utf-8", errors="ignore") as f:
                        if any(regex.search(line) for line in f):
                            matched_files.append(rel_path)
                            if len(matched_files) >= _SEARCH_FILES_MAX:
                                res: dict[str, Any] = {
                                    "files": matched_files,
                                    "total": len(matched_files),
                                    "truncated": True,
                                    "hint": (
                                        f"More than {_SEARCH_FILES_MAX} matching files; "
                                        "narrow path, pattern, or file_glob."
                                    ),
                                }
                                if skipped_bulk:
                                    res["not_searched"] = bulk_note
                                return res
                except (OSError, UnicodeDecodeError):
                    continue
            res = {"files": matched_files, "total": len(matched_files)}
            if skipped_bulk:
                res["not_searched"] = bulk_note
            return res

        if output_mode == "count":
            counts: dict[str, int] = {}
            total_hits = 0
            matched_file_count = 0
            truncated = False
            for abs_path, rel_path in _candidate_files():
                try:
                    with open_plain(abs_path, "r", root=self.workspace, encoding="utf-8", errors="ignore") as f:
                        hits = sum(1 for line in f if regex.search(line))
                    if hits > 0:
                        matched_file_count += 1
                        total_hits += hits
                        if len(counts) < _SEARCH_FILES_MAX:
                            counts[rel_path] = hits
                        else:
                            truncated = True
                except (OSError, UnicodeDecodeError):
                    continue
            res = {"counts": counts, "total": total_hits}
            if truncated:
                res["truncated"] = True
                res["hint"] = (
                    f"Showing counts for the first {_SEARCH_FILES_MAX} of {matched_file_count} "
                    "matching files; narrow path, pattern, or file_glob."
                )
            if skipped_bulk:
                res["not_searched"] = bulk_note
            return res

        matches: list[dict[str, Any]] = []
        for abs_path, rel_path in _candidate_files():
            try:
                with open_plain(abs_path, "r", root=self.workspace, encoding="utf-8", errors="ignore") as f:
                    if context_lines == 0:
                        for i, line in enumerate(f, 1):
                            if regex.search(line):
                                matches.append({
                                    "file": rel_path,
                                    "line": i,
                                    "text": line.rstrip()[:200],
                                })
                                if len(matches) >= 50:
                                    return {"matches": matches, "truncated": True, "hint": (
                                        f"Only the first 50 matches are shown, up to {rel_path} line {i}. "
                                        "For the rest, narrow the pattern or set file_glob to a file name "
                                        "pattern, or read_file the files listed.")}
                    else:
                        file_lines = f.read().splitlines()
                        remaining = 50 - len(matches)
                        hit_lines: list[int] = []
                        for idx, line in enumerate(file_lines, 1):
                            if regex.search(line):
                                hit_lines.append(idx)
                                if len(hit_lines) > remaining:
                                    break
                        emitted_up_to = 0
                        for idx, line_no in enumerate(hit_lines[:remaining]):
                            next_hit = hit_lines[idx + 1] if idx + 1 < len(hit_lines) else None
                            before_start = max(1, line_no - context_lines, emitted_up_to + 1)
                            before = [file_lines[n - 1].rstrip()[:200] for n in range(before_start, line_no)]
                            after_end = min(len(file_lines), line_no + context_lines)
                            if next_hit is not None:
                                after_end = min(after_end, next_hit - 1)
                            after_start = max(line_no + 1, emitted_up_to + 1)
                            after = (
                                [file_lines[n - 1].rstrip()[:200] for n in range(after_start, after_end + 1)]
                                if after_end >= after_start else []
                            )
                            emitted_up_to = max(line_no, after_end)
                            matches.append({
                                "file": rel_path,
                                "line": line_no,
                                "text": file_lines[line_no - 1].rstrip()[:200],
                                "before": before,
                                "after": after,
                            })
                            if len(matches) >= 50:
                                return {"matches": matches, "truncated": True, "hint": (
                                    f"Only the first 50 matches are shown, up to {rel_path} line {line_no}. "
                                    "For the rest, narrow the pattern or set file_glob to a file name "
                                    "pattern, or read_file the files listed.")}
            except (OSError, UnicodeDecodeError):
                continue

        result: dict[str, Any] = {"matches": matches, "total": len(matches)}
        if skipped_bulk:
            result["not_searched"] = bulk_note
        return result

    # ------------------------------------------------------------------
    # Execution tools — the generate-test-fix loop enabler
    # ------------------------------------------------------------------

    @staticmethod
    def _cap_spill(stream: str) -> str:
        """Bound one spilled stream. 2 MB is ~130x the context cap."""
        if len(stream) <= MAX_SPILL_SIZE:
            return stream
        dropped = len(stream) - MAX_SPILL_SIZE
        return stream[:MAX_SPILL_SIZE] + f"\n\n... [{dropped} chars dropped from the spill]"

    def _spill_command_output(
        self, command: str, stdout: str, stderr: str,
    ) -> str | None:
        """Write the untruncated command output into the workspace.

        Returns the workspace-relative path, or None when nothing was cut.
        ``_truncate`` keeps head 20% + tail 60% of stderr, and a failing
        ``tsc`` / ``npm run build`` reports its errors in the discarded
        middle - the one part Phase 3 has to act on. The spill keeps them
        reachable through search_in_files / read_file.
        """
        limit = MAX_OUTPUT_SIZE // 2
        if len(stdout) <= limit and len(stderr) <= limit:
            return None
        self._command_log_count += 1
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", command).strip("-").lower()[:40] or "command"
        rel = f"{COMMAND_OUTPUT_DIR}/{self._command_log_count:03d}-{slug}.log"
        try:
            full = self._safe_path(rel)
            makedirs_plain(os.path.dirname(full), root=self.workspace)
            with open_plain_write(full, "w", root=self.workspace, encoding="utf-8", errors="replace",
                                  newline="") as fh:
                fh.write(
                    f"$ {command}\n\n===== stdout =====\n{self._cap_spill(stdout)}\n"
                    f"===== stderr =====\n{self._cap_spill(stderr)}\n"
                )
        except (OSError, ValueError):
            logger.debug("Could not spill command output for %s", command, exc_info=True)
            return None
        return rel

    def _command_timeout(self, requested: Any) -> int:
        """The requested timeout within [1, MAX_COMMAND_TIMEOUT], or the default."""
        timeout = COMMAND_TIMEOUT
        if requested is not None and not isinstance(requested, bool):
            try:
                timeout = int(float(requested))
            except (TypeError, ValueError):
                pass
        return max(1, min(timeout, MAX_COMMAND_TIMEOUT))

    def _run_command(self, args: dict) -> dict:
        """
        Run a shell command in the run's shell session.

        Security:
        - Working directory locked to workspace (or subdirectory)
        - The command runs in the run's namespace sandbox, which binds only
          this run's directory and has its own PID 1 (see execution.sandbox,
          execution.shell_session). The path lock covers tool arguments; the
          sandbox covers the command string (e.g. `cd ../<other_run>`).
        - Timeout enforced per command
        - Output truncated to prevent context blow-up, full log spilled to
          the workspace when it is
        """
        command = args["command"]
        # The workspace root unless working_dir says otherwise: a cd never carries over.
        start_dir = self._safe_cwd(args.get("working_dir") or ".")
        own_timeout = self._command_timeout(args.get("timeout"))
        left = self.time_left() if self.time_left else None
        # Never past the run's deadline; when that is what sets the timeout, a
        # kill at the timeout is the run's stop, not the command's own limit.
        timeout = own_timeout if left is None else max(1, min(own_timeout, int(left)))
        cut_by_run = timeout < own_timeout

        # Refuse obviously-destructive or exfil commands before we hand
        # them to the shell. Returned as a normal tool error so the LLM
        # can re-plan.
        deny_reason = _check_command_safety(command)
        if deny_reason:
            logger.warning("run_command denied: %s", deny_reason)
            return {
                "error": deny_reason,
                "command": command,
                "exit_code": None,
                "success": False,
            }
        if left is not None and left < 1:
            return {"error": f"Command stopped: {OUT_OF_TIME}. It was not run.",
                    "stopped": OUT_OF_TIME, "command": command}

        logger.info("Running command: %s (in %s)", command, start_dir)
        records = {name: self._guarded_record(name) for name in _COMMAND_GUARDED_RECORDS}
        before = backend_files(self.workspace)
        sources = self.shell_edits.before_command()
        try:
            # Fail closed: a command that cannot be confined is not run.
            # Falling back to an unconfined shell would silently restore both
            # holes the sandbox exists to close.
            result = self._shell.run(command, working_dir=start_dir,
                                     timeout=timeout)
        except SandboxUnavailable as exc:
            logger.error("run_command refused, sandbox unavailable: %s", exc)
            return {
                "error": _SANDBOX_REFUSAL,
                "cause": HARNESS_CAUSE,
                "command": command,
                "exit_code": None,
                "success": False,
            }
        except Exception as e:
            logger.exception("run_command failed")
            self._restore_guarded_records(records)
            return {"error": f"Failed to run command: {e}"}

        extra: dict = {}
        self.command_app_files.update(
            files_the_app_wrote(before, backend_files(self.workspace), command, self.workspace,
                                os.path.relpath(start_dir, self.workspace)))
        self.probe_inputs |= probe_input_files(command, os.path.relpath(start_dir, self.workspace))
        self.shell_edits.after_command(sources)
        if note := self._large_folders_note():
            extra["large_folders_note"] = note
        self.drop_stale_check_credits()  # a command can edit the source as write_file does
        restored, not_restored = self._restore_guarded_records(records)
        if restored:
            extra["run_records_restored"] = restored
            extra["run_records_note"] = (
                f"This command changed {', '.join(restored)}, a run record kept by BESSER. "
                "It was put back as it was. Do not write, move or delete .besser_* files."
            )
        if not_restored:
            extra["run_records_not_restored"] = sorted(not_restored)
            extra["run_records_not_restored_note"] = (
                "This command changed run records kept by BESSER that could not be put back: "
                + "; ".join(f"{name} ({why})" for name, why in sorted(not_restored.items()))
                + ". Undo what the command did to them and do not write, move or delete .besser_* files."
            )
        if result.notes:
            extra["notes"] = result.notes

        stopped = result.stopped or (OUT_OF_TIME if result.timed_out and cut_by_run else "")
        if stopped:
            return {
                "error": f"Command stopped: {stopped}. It was not run, or was killed "
                         "with everything it started.",
                "stopped": stopped,
                "command": command,
                "stdout": self._truncate(result.stdout, MAX_OUTPUT_SIZE // 2),
                "stderr": self._truncate(result.stderr, MAX_OUTPUT_SIZE // 2, keep_tail=True),
                **extra,
            }
        if result.timed_out:
            # What it printed before the kill is often the reason it hung.
            survivors = (" The shell session and processes earlier commands left "
                         "running are unaffected." if result.persistent else "")
            return {
                "error": f"Command timed out after {timeout} seconds and was killed, "
                         f"with everything it started.{survivors}",
                "command": command,
                "stdout": self._truncate(result.stdout, MAX_OUTPUT_SIZE // 2),
                "stderr": self._truncate(result.stderr, MAX_OUTPUT_SIZE // 2, keep_tail=True),
                **extra,
            }

        raw_stdout = result.stdout or ""
        raw_stderr = result.stderr or ""
        stdout = self._truncate(raw_stdout, MAX_OUTPUT_SIZE // 2)
        # For stderr (errors), keep the tail where the actual error message is
        stderr = self._truncate(raw_stderr, MAX_OUTPUT_SIZE // 2, keep_tail=True)

        payload = {
            "exit_code": result.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "success": result.returncode == 0,
            **extra,
        }
        if (result.returncode == 0 and _COMMAND_FAILURE_RE.search(raw_stderr)
                and _joins_commands_unconditionally(command)):
            payload["note"] = (
                "exit_code is that of the last command only. This line joins commands with ';' or a "
                "new line and stderr reports a failure, so an earlier command did not do its job: "
                "read stderr, and join commands with && to stop at the first failure."
            )
        # A missing binary is a failure like any other: the model must not
        # read a check whose tool is absent as a passed one.
        if result.returncode != 0 and _looks_like_command_not_found(stderr):
            logger.warning("run_command: command not found in the execution environment: %s", command)
            payload["missing_command"] = True
            payload["stderr_tail"] = raw_stderr.strip()[-_STDERR_TAIL_CHARS:]
            payload["note"] = (
                "A program this command needs is not installed in the execution "
                "environment, so the command did not run. Treat its check as "
                "failed, not as passing."
            )
        # A negative exit code is the signal that ended the shell; it prints nothing of its own.
        if result.returncode is not None and result.returncode < 0:
            payload["note"] = _signal_note(command, -result.returncode)
        spilled = self._spill_command_output(command, raw_stdout, raw_stderr)
        if spilled:
            payload["full_output_path"] = spilled
            payload["full_output_note"] = (
                "stdout/stderr above are truncated and the middle is missing. "
                f"The complete output is in {spilled}: use search_in_files to "
                "locate the errors, then read_file with offset/limit. That file "
                "is run-internal and is not part of the generated project."
            )
        return payload

    def _large_folders_note(self) -> str:
        """What a command is answered, once per folder, when commands of this run or an earlier one filled a
        large one that is delivered. Nothing where ``$HOME`` is not the run's own: tools moved there would
        outlive the run."""
        if self.large_folders is None or not shell_home_is_the_runs():
            return ""
        inherited, filled = ({path: text for path, text in folders.items() if path not in self._large_folders_named}
                             for folders in self.large_folders())
        self._large_folders_named.update(inherited, filled)
        if inherited or filled:
            logger.warning("run_command: commands filled folders that are delivered: %s",
                           ", ".join([*inherited.values(), *filled.values()]))
        return " ".join(filter(None, (self._inherited_folders_note(", ".join(inherited.values())),
                                      self._filled_folders_note(", ".join(filled.values())))))

    @staticmethod
    def _inherited_folders_note(held: str) -> str:
        return held and (
            f"An earlier run's commands, not this one, left this in the app, and it is delivered again: {held}. "
            "The user may want it: leave it, unless it plainly holds only tools a run installed for itself (an SDK, "
            "a build tool, a cache) and no file of the app or its build needs it there. Then move it to $HOME, which "
            "is deleted after the run, with one command. Spend no more than that on it; the request comes first.")

    @staticmethod
    def _filled_folders_note(held: str) -> str:
        return held and (
            f"Commands put this in the workspace, so it is delivered with the app: {held}. If it holds tools "
            "for this run (an SDK, a build tool, a cache), move them to $HOME now. $HOME is deleted after the "
            "run, so no delivered file may name it: pass the tool's path in the command or its environment. "
            "Keep what the app itself needs.")

    def _guarded_record(self, name: str) -> "bytes | _LargeRecord | str | None":
        """Run record ``name`` as a command must leave it: its bytes, its stat when over
        ``_GUARDED_RECORD_MAX_BYTES``, ``_NOT_A_FILE``, or None when absent."""
        path = os.path.join(self.workspace, name)
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            return None
        except OSError:
            return _NOT_A_FILE
        if not stat.S_ISREG(info.st_mode):
            return _NOT_A_FILE
        if info.st_size > _GUARDED_RECORD_MAX_BYTES:
            return _LargeRecord(info.st_size, info.st_mtime_ns)
        try:
            with open_plain(path, "rb", root=self.workspace) as handle:
                content = handle.read(_GUARDED_RECORD_MAX_BYTES + 1)
        except OSError:
            return _NOT_A_FILE
        if len(content) > _GUARDED_RECORD_MAX_BYTES:  # grew after the stat
            return _LargeRecord(len(content), info.st_mtime_ns)
        return content

    def _restore_guarded_records(
        self, before: "dict[str, bytes | _LargeRecord | str | None]",
    ) -> tuple[list[str], dict[str, str]]:
        """Put back each record that differs from ``before``.

        Returns the names restored and, per record that could not be, why.
        A name that held no regular file before has nothing to put back.
        """
        restored: list[str] = []
        failed: dict[str, str] = {}
        for name, state in before.items():
            if state == _NOT_A_FILE or self._guarded_record(name) == state:
                continue
            if isinstance(state, _LargeRecord):
                failed[name] = (f"it was over {_GUARDED_RECORD_MAX_BYTES >> 20} MB before the command, "
                                "so no copy was kept")
                continue
            path = os.path.join(self.workspace, name)
            try:
                if state is None:
                    remove_plain(path, root=self.workspace)
                else:
                    write_atomic_plain_bytes(path, state, root=self.workspace)
            except OSError as exc:
                # A planted directory stays: there is no link-safe tree removal.
                failed[name] = exc.strerror or type(exc).__name__
                logger.warning("run_command changed run record %s; not restored: %s", name, exc)
                continue
            logger.warning("run_command changed run record %s; restored", name)
            restored.append(name)
        return restored, failed

    # ------------------------------------------------------------------
    # Validation tools
    # ------------------------------------------------------------------

    def _validate_app(self, args: dict) -> dict:
        if self.app_validator is None:
            return {"error": "Application verification is unavailable in this executor; do not claim the app was verified."}
        citations = args.get("citations")
        # Cited first, so the result's requirement blockers reflect the accepted citations.
        cited = self.requirement_citer(citations) if citations and self.requirement_citer else None
        result = self.app_validator()
        if cited is not None and isinstance(result, dict):
            result = {**result, "citations": cited}
        if isinstance(result, dict) and result.get("verified") is True:
            self._record_passing_check()
        if args.get("done") and isinstance(result, dict):
            # After the check, so an item without its own closes verified by it.
            result = {**result, "done": self._close_checked(args["done"], result)}
        if isinstance(result, dict) and result.get("blocker_count") == 0 and self._tasks:
            # The ids task_list(done) needs: without them the next turn was a task_list 'list' alone.
            # Not only on verified: a check this server never runs withholds that on every call.
            # A copy: the orchestrator caches and re-serves its result.
            result = {**result, "open_items": [
                {"id": t["id"], "label": _task_label(t["text"])} for t in self.open_tasks()]}
        return result

    def _close_checked(self, ids: list, result: dict) -> dict:
        """``validate_app(done=...)``: task_list's ``done``, on the check that just ran. An item
        without its own check needs this one to report no blocker."""
        refused = []
        if not (result.get("blocker_count") == 0 or result.get("verified") is True):
            wanted, _bad = self._requested_task_ids({"ids": ids})
            refused = [task["id"] for task in self._tasks
                       if task["id"] in wanted and task.get("verify") is None and not task["done"]]
        rest = [value for value in ids if _task_id(value) not in refused]
        closed = self._do_done({"ids": rest}) if rest else {"status": "refused", "done_ids": []}
        if refused:
            closed["refused"] = closed.get("refused", []) + [
                {"id": task_id, "reason": "validate_app still reports a blocker"} for task_id in refused]
        # No list of open items (a passing result has it) and no request for a check: one just ran.
        for key in ("open_items", "check_needed", "advice"):
            closed.pop(key, None)
        return closed

    def _add_component(self, args: dict) -> dict:
        if self.component_adder is None:
            return {"error": "This run has no generated frontend to add a component to; write it yourself."}
        return self.component_adder(str(args.get("name") or "").strip())

    def _test_api(self, args: dict) -> dict:
        if self.api_tester is None:
            return {"error": "API workflow verification is unavailable; do not claim workflows were tested."}
        not_json = _requests_text_error(args.get("requests"))
        if not_json:
            return {"error": not_json}
        result = self.api_tester(args)
        if isinstance(result, dict) and result.get("status") == "passed" and args.get("action", "run") == "run":
            self._record_passing_check()
            return _passing_run_summary(result)
        return result

    def _checked_source_revision(self) -> str | None:
        """The source as it is now when a passing validate_app or test_api ran on it, else None."""
        if self.source_revision is None or not self._passed_check_revisions:
            return None
        try:
            revision = self.source_revision()
        except Exception:
            logger.warning("Source revision unreadable; no check credited", exc_info=True)
            return None
        return revision if revision in self._passed_check_revisions else None

    def _record_passing_check(self) -> None:
        """Remember the source a passing check ran on, and verify every item already closed on the
        model's word: the check ran after the edits it closed them on. Each credit holds that source."""
        if self.source_revision is None:
            return
        try:
            revision = self.source_revision()
        except Exception:
            logger.warning("Source revision unreadable; no check credited", exc_info=True)
            return
        self._passed_check_revisions.add(revision)
        with self._autoclose_lock:
            for task in self._tasks:
                if (task["done"] and not task.get("dropped") and not task.get("blocked_reason")
                        and _closes_on_word(task)
                        and (task.get("check_credit") or task.get("verification", "unverified") == "unverified")):
                    task.update(verification="verified", check_credit=revision)

    def drop_stale_check_credits(self) -> list[int]:
        """Take back each credit whose source changed after the check that gave it, when no passing check
        ran on the source as it is now: the tree that ships was edited after its last check."""
        credited = [t for t in self._tasks if t.get("check_credit")]
        if not credited or self.source_revision is None:
            return []
        try:
            revision = self.source_revision()
        except Exception:
            logger.warning("Source revision unreadable; check credits left as they are", exc_info=True)
            return []
        if revision in self._passed_check_revisions:
            return []
        dropped = []
        with self._autoclose_lock:  # a batch's writes run in parallel
            for task in credited:
                if task.get("check_credit") not in (None, revision):
                    task.pop("check_credit")
                    task["verification"] = "unverified"
                    dropped.append(task["id"])
        return dropped

    # ------------------------------------------------------------------
    # Handler dispatch table
    # ------------------------------------------------------------------

    _handlers: dict[str, Any] = {
        # Generators: one per registry entry with an agent tool, all through _run_generator
        **{spec.agent_tool.name: _generator_handler(spec) for spec in GENERATORS if spec.agent_tool is not None},
        # Files
        "list_files": _list_files,
        "read_file": _read_file_once,
        "write_file": _write_file,
        "replace_file_lines": _replace_file_lines,
        "modify_file": _modify_file,
        "search_in_files": _search_in_files,
        "delete_file": _delete_file,
        # Model
        "read_model": _read_model,
        # The generated frontend
        "add_component": _add_component,
        # Execution
        "run_command": _run_command,
        # Validation
        "validate_app": _validate_app,
        "test_api": _test_api,
        # Work checklist
        "task_list": _task_list,
    }
