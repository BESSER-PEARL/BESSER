"""Shell runbook: the procedure that turns shell access into verification.

Shell access on its own does not make a model verify anything: models given
a ``test_api`` tool rarely call it, and an agent with unrestricted shell can
make hundreds of calls without ever booting the application.

Two things are missing, and this module supplies both.

**1. A boot that cannot block.** A server started in the foreground of
``run_command`` burns the whole 120-second budget, is killed, and returns
nothing. Booting a web app from this tool therefore requires the model to know
a detach idiom that differs per platform (``… > log 2>&1 &`` on Linux,
``start /b … > log 2>&1`` on Windows) and to get it right first time - with a
120-second dead end as the penalty for getting it wrong. ``.besser_probe.py``
does the detaching in Python, so the model issues one literal command that
behaves identically on both platforms. The run's shell session keeps the
server running between commands (see ``execution/shell_session.py``).

**2. A procedure with a defined next step at every branch.** Telling a model
to "verify the app" is an exhortation; it measurably does not work. The
runbook below is a numbered sequence of literal commands in which every
outcome names the single next command to run.

Nothing here scores the application or decides what is correct - that stays
with the model and with the harness's own probe (``constructibility.py``).
This module only removes the mechanical obstacles between an edit and a
traceback.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import logging
import os
import posixpath
import re
import shlex
import stat
from dataclasses import dataclass
from typing import Iterable

from besser.spec_driven_agent.pipeline.constants import (
    _RECIPE_EXCLUDED_DIRS,
    DELIVERABLES_DIR,
    RUN_DIR_PREFIX,
    WORKSPACE_SKIP_DIRS,
    is_excluded_output_file,
)
from besser.spec_driven_agent.pipeline.repair_scope import _JS_MANIFESTS, _PYTHON_MANIFESTS
from besser.spec_driven_agent.settings import AgentSettings
from besser.spec_driven_agent.state.agent_trace import _LOCK_FILES
from besser.spec_driven_agent.validation import route_returns
from besser.utilities.workspace_fs import is_plain_relpath, open_plain, open_plain_write, remove_plain, walk_plain

logger = logging.getLogger(__name__)

PROBE_FILENAME = ".besser_probe.py"
# Written by the probe: the files that appeared under the backend while it ran the app.
RUNTIME_FILES_FILENAME = ".besser_probe.runtime_files.json"
# The record comes from the sandbox. The probe stops at MAX_RECORDED entries
# (about 300 KB); a larger record is not the probe's and is not parsed.
_MAX_RUNTIME_RECORD_BYTES = 1_000_000
_MAX_RUNTIME_RECORD_ENTRIES = 2000
_MAX_SCRATCH_SCAN_BYTES = 1_000_000
# Shell scripts at the workspace root are the only files the run-folder cleanup may delete.
_HELPER_SCRIPT_SUFFIXES = (".sh", ".ps1", ".bat", ".cmd")
# A root-level script that runs the probe may also be Python; its request bodies are data.
_PROBE_SCRIPT_SUFFIXES = (".py",) + _HELPER_SCRIPT_SUFFIXES
_PROBE_FIXTURE_SUFFIXES = (".json", ".csv", ".xml")
# Calls through which a Python script loads or runs the probe: the import machinery and exec, and
# a subprocess or os call (only as such: ``asyncio.run`` runs no probe).
_PROBE_LOAD_CALLS = frozenset({"spec_from_file_location", "SourceFileLoader", "run_path", "exec"})
_PROCESS_MODULES = frozenset({"subprocess", "os"})
_PROCESS_CALLS = frozenset({"system", "popen", "run", "Popen", "call", "check_call", "check_output"})
_SHELL_OPERATORS = frozenset({"&&", "||", ";", "|", "&", ";;"})

# Environment kill switch (BESSER_LLM_SHELL_RUNBOOK). Default on whenever
# shell tools are enabled; ``0`` gives the shell without the procedure (an
# escape hatch if the section misfires on a stack the probe does not understand).
def runbook_enabled() -> bool:
    return AgentSettings().llm_shell_runbook


def find_backend(output_dir: str) -> str | None:
    """Workspace-relative path of the generated FastAPI service, if present.

    Same signature as ``constructibility._fastapi_backends``: ``main_api.py``
    next to ``sql_alchemy.py``. The probe script only knows how to drive that
    scaffold family, so on any other stack the runbook renders nothing rather
    than handing the model commands that cannot work.
    """
    try:
        for root, dirs, files in walk_plain(output_dir):
            dirs[:] = sorted(d for d in dirs if d not in WORKSPACE_SKIP_DIRS and not d.startswith(".besser_"))
            if "main_api.py" in files and "sql_alchemy.py" in files:
                rel = os.path.relpath(root, output_dir).replace("\\", "/")
                return "." if rel == "." else rel
    except OSError:
        logger.debug("runbook: backend scan failed", exc_info=True)
    return None


def install_probe(output_dir: str) -> bool:
    """Write ``.besser_probe.py`` into the workspace root. Never raises.

    The ``.besser_`` prefix is the established marker for run-internal files:
    they are excluded from the delivered ZIP, the recipe manifest, the
    scaffold inventory, ``list_files`` and ``search_in_files``. The model
    reaches this one only through the literal path the runbook prints.
    """
    try:
        path = os.path.join(output_dir, PROBE_FILENAME)
        # The worker writes this unsandboxed: never through a planted link.
        with open_plain_write(path, "w", root=output_dir,
                              encoding="utf-8", newline="\n") as handle:
            handle.write(PROBE_SCRIPT)
        return True
    except OSError:
        logger.debug("runbook: could not install the probe script", exc_info=True)
        return False


@dataclass(frozen=True)
class RuntimeFileRemoval:
    """What the end-of-run removal of the app's own files did."""

    removed: tuple[str, ...] = ()
    # Still the app's and still in the output: the operating system refused the delete.
    not_removed: tuple[str, ...] = ()
    # Why the probe's record could not be used in full; "" when it could.
    note: str = ""


def _read_runtime_record(output_dir: str) -> tuple[dict, str]:
    """The probe's ``{path: [size, mtime_ns]}`` record and why it is incomplete, if it is."""
    record = os.path.join(output_dir, RUNTIME_FILES_FILENAME)
    try:
        if os.lstat(record).st_size > _MAX_RUNTIME_RECORD_BYTES:
            return {}, "the record of files the app wrote is too large to read"
        with open_plain(record, "r", root=output_dir, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}, ""
    except (OSError, ValueError, RecursionError):
        return {}, "the record of files the app wrote could not be read"
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict):
        return {}, "the record of files the app wrote could not be read"
    overflow = data.get("overflow")
    note = (f"the app wrote more files than the record holds ({overflow} more)"
            if type(overflow) is int and overflow > 0 else "")
    return files, note


def _is_app_file_path(rel: object, backend: str) -> bool:
    """A path the probe can have recorded: a plain one under the backend folder,
    through no dot-folder, naming no run record, and free of the trailing dot or
    space under which Windows opens another file."""
    if not is_plain_relpath(rel) or not rel.startswith(backend + "/"):
        return False
    *folders, name = rel.split("/")
    return (not name.startswith(".besser_")
            and not any(folder.startswith(".") for folder in folders)
            and not any(part != part.rstrip(". ") for part in (*folders, name)))


# Code, configuration and docs: a file of these kinds a command left is never taken for the app's data.
_NOT_DATA_SUFFIXES = frozenset({
    ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".sql", ".sh", ".ps1", ".bat", ".cmd",
    ".toml", ".ini", ".cfg", ".conf", ".yaml", ".yml", ".env", ".txt", ".md", ".rst", ".lock",
    ".html", ".css", ".mako", ".jinja", ".j2", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".cs",
})
# A name a program generated: 32 hex digits or a UUID, as an app names a stored upload.
_GENERATED_NAME_RE = re.compile(
    r"(?<![0-9a-f])(?:[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?![0-9a-f])",
    re.I)
# Content a program generated as a key: one random token, hex or base64(url), or a PEM
# private key, in a file no larger than a key (run 9828e6ec: ``backend/.token_secret``).
_HEX_KEY_RE = re.compile(r"[0-9a-f]{32,}|[0-9A-F]{32,}")
_BASE64_KEY_RE = re.compile(r"[A-Za-z0-9+/_-]{32,}={0,2}")
_MAX_KEY_FILE_BYTES = 8192


# Bounds on the listing around a shell command: past the first, nothing is recorded for that command.
_MAX_COMMAND_LISTING = 5000
# Files left by the same command read for a name (each only when small: see _read_small_text).
_MAX_REFERRERS = 50


def backend_files(output_dir: str) -> dict[str, list[int]] | None:
    """``{path: [size, mtime_ns]}`` of the files under the generated backend, as the probe
    lists them (no dot-folder, no virtualenv, no run record); empty without a backend below
    the root, None past ``_MAX_COMMAND_LISTING`` files."""
    root = os.path.realpath(output_dir)
    backend = find_backend(root)
    if backend in (None, "."):
        return {}
    found: dict[str, list[int]] = {}
    for folder, dirs, names in walk_plain(os.path.join(root, backend)):
        if "pyvenv.cfg" in names:  # a virtualenv under any name
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in WORKSPACE_SKIP_DIRS and d != "htmlcov" and not d.startswith(".")]
        for name in names:
            if name.startswith(".besser_"):
                continue
            try:
                info = os.lstat(os.path.join(folder, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                if len(found) >= _MAX_COMMAND_LISTING:
                    logger.info("runbook: the backend holds more than %d files; files a command leaves "
                                "are not recorded", _MAX_COMMAND_LISTING)
                    return None
                rel = os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
                found[rel] = [info.st_size, info.st_mtime_ns]
    return found


def _text_file(root: str, rel: str) -> str | None:
    """A small file's text when it is UTF-8 text the output would ship; None for a database,
    log or other excluded name, a binary file, or one that cannot be read."""
    path = os.path.join(root, *rel.split("/"))
    if is_excluded_output_file(rel.rsplit("/", 1)[-1]):
        return None
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_SCRATCH_SCAN_BYTES:
            return None
        with open_plain(path, "rb", root=root) as handle:
            text = handle.read().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return None if "\0" in text else text


def _named_by(root: str, name: str, referrers: list[str]) -> bool:
    """Whether one of ``referrers``, read as text (``_text_file``), contains ``name``: the app's
    own database storing an upload's path is not a file the command built."""
    return any(name in (_text_file(root, rel) or "") for rel in referrers)


def _holds_generated_key(root: str, rel: str, size: int) -> bool:
    """Whether a file's whole content is a generated key: a PEM private key, or one token of
    hex holding a digit and a letter, or of base64 holding a digit and both cases (a word or
    a slug is no key)."""
    if size > _MAX_KEY_FILE_BYTES:
        return False
    text = (_text_file(root, rel) or "").strip()
    if text.startswith("-----BEGIN") and "PRIVATE KEY-----" in text.split("\n", 1)[0]:
        return True
    kinds = (str.isdigit, str.isalpha) if _HEX_KEY_RE.fullmatch(text) else (
        str.isdigit, str.isupper, str.islower) if _BASE64_KEY_RE.fullmatch(text) else ()
    return bool(kinds) and all(any(kind(c) for c in text) for kind in kinds)


# A word of a script's text: what lies between spaces, quotes and shell or make punctuation.
_SCRIPT_WORD_SPLIT_RE = re.compile(r"[\s'\"`;&|()<>=,:$]+")
_MAKEFILES = ("GNUmakefile", "makefile", "Makefile")


def _scripts_run_by(words: list[str], folders: list[str], root: str) -> list[str]:
    """The workspace files ``words`` run, resolved from each of ``folders``: a file named as a
    word (``python scripts/make_key.py``, ``bash setup.sh``), the module of ``python -m``
    (``tools/genkey.py`` or ``tools/genkey/__main__.py``) and the makefile ``make`` reads
    (in the folder ``make -C`` names, if any)."""
    names = list(words)
    for word, nxt in zip(words, words[1:]):
        if word == "-m" and re.fullmatch(r"[\w.]+", nxt):
            module = nxt.replace(".", "/")
            names += [f"{module}.py", f"{module}/__main__.py"]
    for index, word in enumerate(words):
        if posixpath.basename(word) in ("make", "gmake"):
            rest = words[index + 1:]
            folder = next((nxt for flag, nxt in zip(rest, rest[1:]) if flag == "-C"), "")
            names += [posixpath.join(folder, makefile) for makefile in _MAKEFILES]
    found = []
    for folder in dict.fromkeys(folders):
        for name in dict.fromkeys(names):
            rel = posixpath.normpath(posixpath.join(folder, name))
            if is_plain_relpath(rel) and os.path.isfile(os.path.join(root, *rel.split("/"))):
                found.append(rel)
    return list(dict.fromkeys(found))


def _files_named_in(command: str, root: str, cwd: str) -> list[str]:
    """The workspace files a command runs (``_scripts_run_by``), resolved from its start folder
    ``cwd`` (workspace-relative) and from each folder it ``cd``s into, and the files those
    scripts run in turn, one step on (``make keys`` reads the Makefile, which runs
    ``tools/genkey.py``; ``bash setup.sh`` runs ``gen_key.py``), also resolved from the
    script's own folder. Only a makefile or a shell script is read for that step: neither a
    Python file's words nor its imports are followed."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    cwd = cwd.replace("\\", "/")
    folders = [cwd] + [posixpath.join(cwd, nxt) for word, nxt in zip(words, words[1:]) if word == "cd"]
    scripts = _scripts_run_by(words, folders, root)[:_MAX_REFERRERS]
    found = list(scripts)
    for script in scripts:
        if not (script.endswith((".sh", ".bash")) or posixpath.basename(script) in _MAKEFILES):
            continue  # a Python file's words are its code, not commands
        script_words = [word for word in _SCRIPT_WORD_SPLIT_RE.split(_text_file(root, script) or "") if word]
        found += _scripts_run_by(script_words, [posixpath.dirname(script) or ".", *folders], root)
    return list(dict.fromkeys(found))[:_MAX_REFERRERS]


def files_the_app_wrote(before: dict[str, list[int]] | None, after: dict[str, list[int]] | None,
                        command: str, root: str, cwd: str = ".") -> dict[str, list[int]]:
    """The files a shell command left under the backend that the running app wrote there:
    new since ``before``, named nowhere in ``command``, in no other file the command
    created or changed (a script writing an image and the manifest naming it) and in no
    file it names (a script it runs), and either of a data kind (not code, configuration or
    docs) named by a generated id (``_GENERATED_NAME_RE``), or holding a generated key under
    any name (``_holds_generated_key``). A file the command itself creates (``> seed.json``,
    ``cp``, a migration, ``python make_key.py``) is not one of them."""
    if before is None or after is None:
        return {}
    text = command or ""
    candidates = {rel: seen for rel, seen in after.items()
                  if rel not in before
                  and rel not in text and rel.rsplit("/", 1)[-1] not in text
                  and ((os.path.splitext(rel)[1].lower() not in _NOT_DATA_SUFFIXES
                        and _GENERATED_NAME_RE.search(rel.rsplit("/", 1)[-1]))
                       or _holds_generated_key(root, rel, seen[0]))}
    if not candidates:
        return {}
    referrers = sorted(rel for rel, seen in after.items()
                       if rel not in candidates and before.get(rel) != seen)[:_MAX_REFERRERS]
    referrers += [rel for rel in _files_named_in(text, root, cwd) if rel not in candidates]
    return {rel: seen for rel, seen in candidates.items()
            if not _named_by(root, rel.rsplit("/", 1)[-1], referrers)}


def remove_app_runtime_files(output_dir: str, keep: Iterable[str],
                             command_files: dict[str, list[int]] | None = None) -> RuntimeFileRemoval:
    """Delete what the app wrote while the probe ran it, and the probe's record of it.

    A generated signing key or an upload is state of that test run, not part
    of the app: shipped, every deployment would share it. The record comes
    from the sandbox and is not trusted. A file is deleted only when it is
    under the backend folder this function finds itself, is not in ``keep``
    (the workspace-relative paths a generator or a write tool wrote, or that
    were there when the run started) and still has the size and modification
    time the probe recorded. A file the output leaves out by name anyway is
    left where it is. ``command_files`` (:func:`files_the_app_wrote`, recorded by the
    worker around each shell command) are removed by the same rules. Never raises.
    """
    root = os.path.realpath(output_dir)
    removable, rejected, note = app_runtime_files(root, keep, command_files)
    removed: list[str] = []
    not_removed: list[str] = []
    for rel in removable:
        try:
            remove_plain(os.path.join(root, *rel.split("/")), root=root)
        except OSError as exc:
            logger.warning("runbook: could not remove %s, which the app wrote in its test run: %s",
                           rel, exc.strerror or type(exc).__name__)
            not_removed.append(rel)
        else:
            removed.append(rel)
    if rejected:
        logger.warning("runbook: ignored %d entr(ies) of %s that do not name a file the app wrote "
                       "under the backend: %s", len(rejected), RUNTIME_FILES_FILENAME,
                       ", ".join(rejected[:10]))
    if note:
        logger.warning("runbook: %s; such files may remain in the output", note)
    try:
        remove_plain(os.path.join(root, RUNTIME_FILES_FILENAME), root=root)
    except OSError:
        logger.debug("runbook: could not remove the runtime-file record", exc_info=True)
    return RuntimeFileRemoval(tuple(removed), tuple(not_removed), note)


def app_runtime_files(output_dir: str, keep: Iterable[str],
                      command_files: dict[str, list[int]] | None = None) -> tuple[list[str], list[str], str]:
    """The files :func:`remove_app_runtime_files` deletes, by its rules, with the record
    entries it rejects and why the record could not be used in full. Never raises."""
    root = os.path.realpath(output_dir)
    files, note = _read_runtime_record(root)
    files = {**files, **(command_files or {})}
    if not files:
        return [], [], note
    backend = find_backend(root)
    if files and backend is None:
        files, note = {}, "no backend folder was found, so the record of files the app wrote was not used"
    elif files and backend == ".":
        # At the workspace root "under the backend" confines nothing: a lock
        # file or seed data written during a probe call would go too.
        files, note = {}, ("the backend is the workspace root, so files the app wrote "
                           "cannot be told from the rest; none were removed")
    if len(files) > _MAX_RUNTIME_RECORD_ENTRIES:
        note = note or f"the record names {len(files)} files; only the first {_MAX_RUNTIME_RECORD_ENTRIES} were read"
    kept = {os.path.normcase(os.path.realpath(os.path.join(root, rel))) for rel in keep}
    removable: list[str] = []
    rejected: list[str] = []
    for rel in sorted(files, key=str)[:_MAX_RUNTIME_RECORD_ENTRIES]:
        if not _is_app_file_path(rel, backend):
            rejected.append(repr(rel)[:120])
            continue
        *folders, name = rel.split("/")
        if is_excluded_output_file(name) or _RECIPE_EXCLUDED_DIRS.intersection(folders):
            continue
        path = os.path.join(root, *folders, name)
        try:
            info = os.lstat(path)
        except OSError:
            continue
        # A link, or a name the file system resolves to another file.
        resolved = os.path.normcase(os.path.realpath(path))
        if not stat.S_ISREG(info.st_mode) or resolved != os.path.normcase(path):
            rejected.append(repr(rel)[:120])
            continue
        if resolved in kept or [info.st_size, info.st_mtime_ns] != files[rel]:
            # Written on purpose, or edited since the app wrote it: it ships.
            continue
        removable.append(rel)
    return removable, rejected, note


def _read_small_text(root: str, rel: str) -> str | None:
    """A regular workspace file's text, or None when it is missing, special or too large."""
    path = os.path.join(root, *rel.split("/"))
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_SCRATCH_SCAN_BYTES:
            return None
        with open_plain(path, "r", root=root, encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except OSError:
        return None


def _is_helper_script(rel: str) -> bool:
    """A shell script at the workspace root; any Python file may be the app's."""
    return "/" not in rel and rel.lower().endswith(_HELPER_SCRIPT_SUFFIXES)


def _is_referenced(root: str, rel: str) -> bool:
    """Whether another workspace file names the file ``rel``."""
    name = rel.rsplit("/", 1)[-1]
    for folder, dirs, files in walk_plain(root):
        dirs[:] = [d for d in dirs if d not in _RECIPE_EXCLUDED_DIRS and not d.startswith(".")]
        for other in files:
            other_rel = os.path.relpath(os.path.join(folder, other), root).replace("\\", "/")
            if other.startswith(".besser_") or other_rel == rel:
                continue
            text = _read_small_text(root, other_rel)
            if text and name in text:
                return True
    return False


def probe_input_files(command: str, cwd: str) -> set[str]:
    """Workspace-relative paths a ``.besser_probe.py`` command sends as a request body (a whole
    ``@body.json`` argument of the probe call); ``cwd`` is the command's start folder relative to
    the workspace. An upload (``-F "file=@x"``) may be the app's own data and is not one."""
    if PROBE_FILENAME not in command:
        return set()
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return set()
    found = set()
    in_probe = False
    for token in tokens:
        if token in _SHELL_OPERATORS:
            in_probe = False
        elif token.endswith(PROBE_FILENAME):
            in_probe = True
        elif in_probe and token.startswith("@") and len(token) > 1:
            rel = posixpath.normpath(posixpath.join(cwd.replace("\\", "/"), token[1:]))
            if is_plain_relpath(rel):
                found.add(rel)
    return found


def _names_module(root: str, rel: str) -> bool:
    """Whether another workspace file names ``rel`` or, for Python, its module (``import rel``)."""
    stem, suffix = os.path.splitext(rel)
    if suffix != ".py":
        return _is_referenced(root, rel)
    word = re.compile(r"(?<![\w.])" + re.escape(stem) + r"(?!\w)")
    for folder, dirs, files in walk_plain(root):
        dirs[:] = [d for d in dirs if d not in _RECIPE_EXCLUDED_DIRS and not d.startswith(".")]
        for other in files:
            other_rel = os.path.relpath(os.path.join(folder, other), root).replace("\\", "/")
            if other.startswith(".besser_") or other_rel == rel:
                continue
            text = _read_small_text(root, other_rel)
            if text and word.search(text):
                return True
    return False


def _python_runs_probe(text: str) -> bool:
    """A Python script that loads or runs ``.besser_probe.py``: the name in a string outside a
    docstring, and an import-machinery, exec or subprocess call. Unparsable: not known to."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    docstrings = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)}
    names = any(isinstance(node, ast.Constant) and isinstance(node.value, str) and PROBE_FILENAME in node.value
                and id(node) not in docstrings for node in ast.walk(tree))
    modules = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for alias in node.names if alias.name in _PROCESS_MODULES}
    imported = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and node.module in _PROCESS_MODULES for alias in node.names if alias.name in _PROCESS_CALLS}

    def loads(func: ast.expr) -> bool:
        if isinstance(func, ast.Attribute):
            return func.attr in _PROBE_LOAD_CALLS or (
                func.attr in _PROCESS_CALLS and isinstance(func.value, ast.Name) and func.value.id in modules)
        return isinstance(func, ast.Name) and (func.id in _PROBE_LOAD_CALLS or func.id in imported)

    return names and any(isinstance(node, ast.Call) and loads(node.func) for node in ast.walk(tree))


def _script_runs_probe(rel: str, text: str) -> bool:
    """Whether a root-level script runs ``.besser_probe.py``, not only mentions it in a comment,
    a docstring or an ``echo``."""
    if rel.lower().endswith(".py"):
        return _python_runs_probe(text)
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith(("#", "rem ", "::", "echo", "printf", "write-host", "write-output")):
            continue
        if PROBE_FILENAME in line.split(" #", 1)[0]:
            return True
    return False


def _remove_probe_bound_files(root: str, removable: set[str], probe_inputs: set[str]) -> list[str]:
    """Delete the agent's root-level scripts that run ``.besser_probe.py``, then the data files
    only such a script named and the bodies (``@body.json``) only probe commands sent, when a
    probe script went too. The probe is not delivered, so none of them works outside this run.
    A file another file names is the app's, and is kept; so is any file in doubt."""
    removed: list[str] = []
    named: set[str] = set()
    for rel in sorted(removable):
        if (not is_plain_relpath(rel) or "/" in rel or not rel.lower().endswith(_PROBE_SCRIPT_SUFFIXES)
                or rel.startswith(".")):
            continue
        text = _read_small_text(root, rel)
        if not text or not _script_runs_probe(rel, text) or _names_module(root, rel):
            continue
        try:
            remove_plain(os.path.join(root, rel), root=root)
        except OSError as exc:
            logger.warning("runbook: could not remove %s: %s", rel, exc.strerror or type(exc).__name__)
            continue
        removed.append(rel)
        named |= {other for other in removable if "/" not in other
                  and re.search(r"(?<![\w.-])" + re.escape(other) + r"(?![\w.-])", text)}
    # A body only the probe was sent is scratch when the run also wrote a script around the probe
    # (run 2a886baa: drive_workflow.py and probe_upload.json); without one it may be the app's data.
    sent = {rel for rel in probe_inputs if rel.lower().endswith(".json")} if removed else set()
    for rel in sorted((named | sent) & removable):
        if ("/" in rel or not rel.lower().endswith(_PROBE_FIXTURE_SUFFIXES) or rel in _INSTALL_FILES
                or rel.startswith(".") or _is_referenced(root, rel)):
            continue
        try:
            remove_plain(os.path.join(root, rel), root=root)
            removed.append(rel)
        except OSError as exc:
            logger.warning("runbook: could not remove %s: %s", rel, exc.strerror or type(exc).__name__)
    return removed


def remove_run_folder_bound_files(output_dir: str, written: Iterable[str], removable: Iterable[str],
                                  probe_inputs: Iterable[str] = ()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Sort the files in ``written`` that name the run's temporary workspace path, or its ``$HOME``
    (``sandbox_home``: that path and a suffix).

    Both folders are removed after the run, so such a file works only in this
    run's sandbox. One of ``removable`` (the agent's own writes) that is a
    shell script at the workspace root no other file names is deleted. Every other such
    file is part of the app or used by it, and is kept. The agent's scripts that run
    ``.besser_probe.py``, and the data only they or probe commands sent it (``probe_inputs``),
    are deleted too: see ``_remove_probe_bound_files``. Returns ``(removed, kept)``.
    Never raises.
    """
    root = os.path.realpath(output_dir)
    if not os.path.basename(root).startswith(RUN_DIR_PREFIX):
        return (), ()
    needles = {root, os.path.abspath(output_dir)}
    needles |= {needle.replace("\\", "/") for needle in needles}
    removable = set(removable)
    removed: list[str] = []
    kept: list[str] = []
    for rel in sorted(set(written)):
        if not is_plain_relpath(rel):
            continue
        *folders, name = rel.split("/")
        if (name.startswith(".besser_") or is_excluded_output_file(name)
                or _RECIPE_EXCLUDED_DIRS.intersection(folders)):
            continue
        text = _read_small_text(root, rel)
        # A compiled file keeps the folder it was built in, and does not use it.
        if not text or "\0" in text or not any(needle in text for needle in needles):
            continue
        if rel in removable and _is_helper_script(rel) and not _is_referenced(root, rel):
            try:
                remove_plain(os.path.join(root, *folders, name), root=root)
                removed.append(rel)
                continue
            except OSError as exc:
                logger.warning("runbook: could not remove %s: %s", rel, exc.strerror or type(exc).__name__)
        kept.append(rel)
    probe_bound = _remove_probe_bound_files(root, removable - set(removed), set(probe_inputs))
    return tuple(removed + probe_bound), tuple(rel for rel in kept if rel not in probe_bound)


# A folder past either holds more than an app's own files do: in 320 real downloads the largest
# had 955 files and 21 MB.
LARGE_FOLDER_FILES = 1000
_LARGE_FOLDER_BYTES = 50 * 1024 ** 2


def large_folders_from_commands(output_dir: str, app_files: Iterable[str]) -> dict[str, str]:
    """``{folder: "folder/ (files, MB)"}`` of the large delivered folders that only commands wrote to: each
    the outermost one holding none of ``app_files`` (a generator's, a write tool's, or there at the
    start and not put there by an earlier run's commands). ``deliverables/`` is none of them. Never raises.

    An installed tool and a library or data set the app needs look the same here, so this reports."""
    root = os.path.realpath(output_dir)
    app_folders = {""}
    for rel in app_files:
        while rel := rel.rpartition("/")[0]:
            app_folders.add(rel)
    found: dict[str, tuple[int, int]] = {}
    for folder, dirs, names in walk_plain(root):
        dirs[:] = [d for d in dirs if d not in _RECIPE_EXCLUDED_DIRS]
        rel = os.path.relpath(folder, root).replace(os.sep, "/")
        parts = [] if rel == "." else rel.split("/")
        top = next((path for end in range(1, len(parts) + 1)
                    if (path := "/".join(parts[:end])) not in app_folders), None)
        if top is None or parts[0] == DELIVERABLES_DIR:
            continue
        files, size = found.get(top, (0, 0))
        for name in names:
            if not is_excluded_output_file(name):
                with contextlib.suppress(OSError):  # gone since the walk
                    size += os.lstat(os.path.join(folder, name)).st_size
                    files += 1
        found[top] = files, size
    return {path: f"{path}/ ({files:,} files, {size / 1024 ** 2:,.0f} MB)" for path, (files, size) in sorted(found.items())
            if files > LARGE_FOLDER_FILES or size > _LARGE_FOLDER_BYTES}


# Changed by an install, whoever runs it: never reported as a source edit.
_INSTALL_FILES = _LOCK_FILES | frozenset(_PYTHON_MANIFESTS + _JS_MANIFESTS)


def _source_files(root: str) -> dict[str, list[int]] | None:
    """``{path: [size, mtime_ns]}`` of the files the output delivers, install files and files
    over ``_MAX_SCRATCH_SCAN_BYTES`` aside; None past ``_MAX_COMMAND_LISTING`` files."""
    found: dict[str, list[int]] = {}
    for folder, dirs, names in walk_plain(root):
        dirs[:] = [d for d in dirs if d not in _RECIPE_EXCLUDED_DIRS and not d.startswith(".")]
        for name in names:
            if name.startswith(".besser_") or is_excluded_output_file(name) or name in _INSTALL_FILES:
                continue
            try:
                info = os.lstat(os.path.join(folder, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_SCRATCH_SCAN_BYTES:
                if len(found) >= _MAX_COMMAND_LISTING:
                    return None
                found[os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")] = [
                    info.st_size, info.st_mtime_ns]
    return found


def _file_digest(root: str, rel: str) -> str | None:
    try:
        with open_plain(os.path.join(root, *rel.split("/")), "rb", root=root) as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


class ShellEdits:
    """The delivered files a shell command changed, against every content a recorded writer
    gave them: the content before the first command, and after each landed tool write."""

    def __init__(self, workspace: str):
        self.root = os.path.realpath(workspace)
        self._known: dict[str, set[str]] | None = None
        self._changed: list[str] = []  # each command's changed files, in order
        self._added_or_removed: set[str] = set()  # paths a command created or deleted
        self.inherited_folders: Iterable[str] = ()  # filled by an earlier run's commands: none of the app's files

    def before_command(self) -> dict[str, list[int]] | None:
        listing = _source_files(self.root)
        if self._known is None and listing is not None:
            self._known = {rel: {digest} for rel in listing if (digest := _file_digest(self.root, rel))}
        return listing

    def after_command(self, before: dict[str, list[int]] | None) -> None:
        after = _source_files(self.root)
        if before is not None and after is not None:
            self._changed.extend(sorted(rel for rel, seen in after.items() if rel in before and before[rel] != seen))
            self._added_or_removed.update(before.keys() ^ after.keys())

    def change_count(self) -> int:
        """How many file changes the commands so far made; ``edited(since=...)`` takes it."""
        return len(self._changed)

    def note_write(self, rel: str) -> None:
        """A write tool landed on ``rel``; before any command the first listing records it."""
        digest = _file_digest(self.root, rel)
        if self._known is not None and digest:
            self._known.setdefault(rel, set()).add(digest)

    def added_or_removed(self) -> list[str]:
        """Created by a command and holding content no recorded writer gave it, or deleted by one
        after a recorded writer gave it content (a file a command made and removed is neither)."""
        known = self._known or {}
        inherited = tuple(f"{folder}/" for folder in self.inherited_folders)
        return sorted(rel for rel in self._added_or_removed if not rel.startswith(inherited)
                      and ((digest := _file_digest(self.root, rel)) and digest not in known.get(rel, ())
                           or not os.path.lexists(os.path.join(self.root, *rel.split("/"))) and rel in known))

    def edited(self, since: int = 0) -> list[str]:
        """Changed by a command (one after the first ``since`` changes) and now holding content
        no recorded writer gave them."""
        return [rel for rel in sorted(set(self._changed[since:]))
                if (digest := _file_digest(self.root, rel)) and digest not in (self._known or {}).get(rel, ())]


def unreferenced_new_files(output_dir: str, earlier: Iterable[str], named: Iterable[str]) -> list[str]:
    """The delivered files not in ``earlier`` (there at the start, or a generator's) that no
    task names (``named``) and no other delivered file names, by file name or, as an import
    does, by name without its suffix (a Python module also as the last part of a dotted import)."""
    root = os.path.realpath(output_dir)
    files = _source_files(root) or {}
    texts = {rel: _read_small_text(root, rel) or "" for rel in files}
    unused = []
    for rel in sorted(set(files) - set(earlier) - set(named)):
        name = rel.rsplit("/", 1)[-1]
        if name.startswith("."):  # tool configuration (.gitignore, .env.example): read by name by no file
            continue
        if name in ("__init__.py", "conftest.py"):  # loaded by their folder, named by no file
            continue
        stem = re.escape(name.rsplit(".", 1)[0])
        used = re.compile(rf"(?<![\w.-])(?:{re.escape(name)}|{stem})(?![\w-])"
                          + (rf"|(?:from|import)\s+[\w.]*\.{stem}(?!\w)" if name.endswith(".py") else ""))
        if not any(used.search(text) for other, text in texts.items() if other != rel):
            unused.append(rel)
    return unused


def reached_new_files(output_dir: str, earlier: Iterable[str], named: Iterable[str]) -> set[str] | None:
    """The delivered files not in ``earlier`` or ``named`` that a path names, from a file in either
    or from a new file reached so: a quoted path ending in ``/<name without suffix>``, a Python
    import of the module, or the file name with its suffix. A bare word, as prose carries, does not.
    None when the workspace is too large to list."""
    root = os.path.realpath(output_dir)
    files = _source_files(root)
    if files is None:
        return None
    texts = {rel: _read_small_text(root, rel) or "" for rel in files}
    reached = set(files) & (set(earlier) | set(named))
    pending = {}
    for rel in set(files) - reached:
        name = rel.rsplit("/", 1)[-1]
        if name.startswith(".") or name in ("__init__.py", "conftest.py"):  # as in unreferenced_new_files
            reached.add(rel)
            continue
        stem = re.escape(name.rsplit(".", 1)[0])
        pending[rel] = re.compile(
            rf"(?<![\w.-]){re.escape(name)}(?![\w-])|['\"`][^'\"`\s]*/{stem}['\"`]"
            + (rf"|(?:from|import)\s+(?:[\w.]*\.)?{stem}(?!\w)|from\s+[\w.]+\s+import\s+[\w\s,(]*?\b{stem}\b"
               if name.endswith(".py") else ""))
    sources = set(reached)
    while sources and pending:
        found = {rel for rel, path in pending.items()
                 if any(path.search(texts[source]) for source in sources if source != rel)}
        for rel in found:
            del pending[rel]
        reached |= found
        sources = found
    return reached - set(earlier) - set(named)


def runbook_section(output_dir: str) -> str:
    """The runbook block for the system prompt, or "" when it does not apply.

    Returns "" when the kill switch is off, when the workspace holds no
    FastAPI backend, or when the script could not be written - never a
    procedure the model cannot actually execute.
    """
    if not runbook_enabled():
        return ""
    backend = find_backend(output_dir)
    if backend is None:
        return ""
    if not install_probe(output_dir):
        return ""
    where = "" if backend == "." else f" (it finds the backend at `{backend}/`)"
    return f"""

## Runtime verification — run the app, do not just read it

Shell tools are enabled for this run. Reading code does not tell you whether
it works; the defects that ship are startup crashes, 422s on the payload the
form actually sends, and actions that answer 200 without changing anything.
All three are invisible in a diff and obvious in one request.

`{PROBE_FILENAME}` is already in the workspace root{where}. It starts the
server detached (a plain `python main_api.py` through `run_command` blocks for
the full 120s timeout and tells you nothing), captures its log, and prints
tracebacks. Run these from the workspace root, exactly as written:

```
python {PROBE_FILENAME} up                       # boot; prints BOOT_OK / BOOT_FAILED
python {PROBE_FILENAME} routes                   # each path, the body it reads, what it returns
python {PROBE_FILENAME} routes <entity>          # only the paths containing that word
python {PROBE_FILENAME} req GET /health
python {PROBE_FILENAME} req POST /<entity> '{{"field": "value"}}'   # JSON body in single quotes
python {PROBE_FILENAME} req POST /<entity> @body.json            # body from a file; - reads stdin
python {PROBE_FILENAME} req POST /<entity>/upload -F "file=@sample.pdf"   # multipart upload
python {PROBE_FILENAME} req POST /<entity>/<id>/<action> {{}}
python {PROBE_FILENAME} req GET /<entity> -H "Authorization: Bearer <token>"
python {PROBE_FILENAME} log 60                   # last 60 lines of the server log
python {PROBE_FILENAME} down                     # stop it
```

The shell is one session for the whole run, so the server `up` starts keeps
running between commands: `routes` and `req` reach that same server, and `down`
stops it. If the session was restarted in between (a result's notes say so),
`req` and `routes` boot a fresh server themselves; the SQLite file keeps
records either way. The probe path is relative to the workspace root, where every
command starts. Files the app writes while it runs here (its database, a key
it generates, uploads) are not delivered with the app: its own code has to
create whatever it needs at startup.

### The procedure — every outcome has exactly one next step

1. `up`. If it prints **BOOT_FAILED**, the traceback printed under it is the
   real error: fix that file and line, then run `up` again. Nothing else you
   do matters until it prints BOOT_OK. If it prints **MISSING_DEPENDENCY**,
   run `python -m pip install -r requirements.txt` with working_dir that
   directory and timeout=300, then `up` again.
2. `routes`. Use the paths and field names it prints for every request below.
   Do not use the paths you remember writing - `routes` is the live truth.
   A frontend caller you write sends the body exactly as `<-` shows it (a
   `{{"params": {{...}}}}` body keeps that wrapper) and reads `-> object {{...}}`
   by those keys: only `-> list` is an array.
3. **Create one of every entity with `test_api`**, not `req`: a scenario
   creates parents before children, reusing each returned id (`{{{{0.id}}}}`),
   and reads every record back by id. `test_api` keeps each scenario and
   reruns it after every edit, so its result is evidence; a `req` result is
   not. A **422** means the payload disagrees with the schema the app
   declares: re-read that schema in `routes` and correct the *payload*.
   Never relax a schema, drop a constraint or delete a validator to make a
   request pass.
4. **Call every action the specification describes with `test_api`**, with
   the literal `{{}}` body the generated button sends, on a record the same
   scenario created, then GET that record and assert with `expected_fields`
   the field the action was supposed to change. An action that answers 200
   and changes nothing is a failure, not a pass - it is the single most
   common defect in these apps.
5. A **500** in a scenario is your bug: `log 60` holds the traceback. Fix the
   named file and line, `down`, `up` (the server does not reload), reproduce
   the one failing request with `req` while you debug, then rerun the
   scenario by its scenario_id. A **401/403** means the endpoint needs auth:
   register and log in through the app's own endpoints (`routes auth`) in the
   scenario and pass the token as a header on the later requests.
6. Only when every create and every action scenario passes may you report
   the app as working. If an action cannot be made to work, leave its
   checklist item blocked with what you observed - do not close it.

State what you actually observed - a status code and the value you read back -
not that you "verified" something.
"""


# ----------------------------------------------------------------------
# The workspace-resident script. Stdlib only (the generated backend's venv
# is not guaranteed to hold httpx or requests), and small enough that its
# output cannot eat the 15k-char tool-output budget.
# ----------------------------------------------------------------------

_PROBE_TEMPLATE = r'''#!/usr/bin/env python3
"""Drive the generated backend from the shell: boot it, call it, read its log.

Run-internal helper written by the BESSER generator; not part of the app.

    python .besser_probe.py up
    python .besser_probe.py routes
    python .besser_probe.py req POST /book '{"title": "x"}'
    python .besser_probe.py req GET /book -H "Authorization: Bearer <token>"
    python .besser_probe.py req POST /book/upload -F "file=@cover.png" -F "title=x"
    python .besser_probe.py log 60
    python .besser_probe.py down

Exists because run_command has a 120-second cap: a foreground server
consumes the whole budget and returns nothing. This starts the server as a
detached child with its output on disk, so the command returns in a second
or two on every platform.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, ".besser_probe.state.json")
LOG = os.path.join(ROOT, ".besser_probe.server.log")
RUNTIME_FILES = os.path.join(ROOT, ".besser_probe.runtime_files.json")
SKIP = {"node_modules", ".venv", "venv", "__pycache__", ".git", "dist", "build"}
MAX_RECORDED = 2000          # files noted as written by the app; the rest are only counted
MAX_LIFETIME = 1800          # a forgotten server reaps itself after 30 minutes
BOOT_WAIT = 45
BODY_CHARS = 1800
# In the server's own command line, so `down` can tell it from an unrelated
# process holding the same pid (e.g. a pid recorded in another pid namespace).
SERVE_MARKER = "BESSER_PROBE_SERVE"


def find_backend():
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith(".besser_"))
        if "main_api.py" in files and "sql_alchemy.py" in files:
            return root
    return None


def free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def reusable_port(port):
    """``port`` when nothing holds it, else None."""
    import socket
    if type(port) is not int or not 0 < port < 65536:
        return None
    with socket.socket() as sock:
        if os.name != "nt":
            # As uvicorn binds: the stopped server's TIME_WAIT does not block it.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return None
    return port


def read_state():
    try:
        with open(STATE, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def log_tail(lines=40):
    try:
        with open(LOG, encoding="utf-8", errors="replace") as handle:
            content = handle.readlines()
    except OSError:
        return "(no server log yet)"
    return "".join(content[-lines:]).rstrip() or "(server log is empty)"


def app_files(backend):
    found = set()
    for root, dirs, files in os.walk(backend):
        # Dot-folders hold tool caches and run records, never the app's data.
        dirs[:] = [d for d in dirs if d not in SKIP and d != "htmlcov" and not d.startswith(".")]
        found.update(os.path.relpath(os.path.join(root, name), ROOT).replace("\\", "/")
                     for name in files if not name.startswith(".besser_"))
    return found


def file_stat(rel):
    try:
        info = os.stat(os.path.join(ROOT, rel))
    except OSError:
        return None
    return [info.st_size, info.st_mtime_ns]


def recording(action):
    """Run `action` (a boot or a request) and note the files that appeared
    under the backend meanwhile, each with its size and modification time: the
    running app wrote them (a generated key, an upload), so they are left out
    of the delivered app. A noted file that changed between two probe calls
    was edited by something else and is no longer noted."""
    backend = find_backend()
    if backend is None or os.path.samefile(backend, ROOT):
        # With the app at the workspace root its files cannot be told from the rest.
        return action()
    try:
        with open(RUNTIME_FILES, encoding="utf-8") as handle:
            noted = dict(json.load(handle)["files"])
    except (OSError, ValueError, TypeError, KeyError):
        noted = {}
    noted = {path: seen for path, seen in noted.items() if file_stat(path) == seen}
    before = app_files(backend)
    try:
        return action()
    finally:
        noted.update(dict.fromkeys(app_files(backend) - before))
        noted = {path: file_stat(path) for path in sorted(noted)}
        noted = {path: seen for path, seen in noted.items() if seen}
        if noted or os.path.exists(RUNTIME_FILES):
            kept = dict(list(noted.items())[:MAX_RECORDED])
            with open(RUNTIME_FILES, "w", encoding="utf-8") as handle:
                json.dump({"files": kept, "overflow": len(noted) - len(kept)}, handle)


def request(method, path, body, port, timeout=25, _hops=0, extra_headers=None, form=None):
    """``form``, when given, is an encoded multipart body and its Content-Type."""
    url = "http://127.0.0.1:%d%s" % (port, path if path.startswith("/") else "/" + path)
    data = None
    headers = {"Accept": "application/json"}
    headers.update(extra_headers or {})
    if form is not None:
        data, headers["Content-Type"] = form
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        # FastAPI answers POST /person with 307 -> /person/, and urllib will
        # not replay a POST body across a redirect. Follow it ourselves with
        # the SAME method and body, which is what 307/308 mean; otherwise
        # every create reads as a bare "307" with an empty body.
        location = exc.headers.get("Location") if exc.headers else None
        if exc.code in (301, 302, 303, 307, 308) and location and _hops < 3:
            if location.startswith("http"):
                location = "/" + location.split("/", 3)[-1] if location.count("/") > 2 else "/"
            follow = "GET" if exc.code == 303 else method
            return request(follow, location, body, port, timeout, _hops + 1, extra_headers, form)
        return exc.code, exc.read().decode("utf-8", "replace")
    except Exception as exc:                    # connection refused, reset, timeout
        return 0, "%s: %s" % (type(exc).__name__, exc)


def is_up(port):
    status, _ = request("GET", "/openapi.json", None, port, timeout=3)
    return status == 200


def command_line(pid):
    """The command line of ``pid``, or "" when it is gone or unreadable."""
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as handle:
            return handle.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        pass
    try:
        if os.name == "nt":
            argv = ["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Process -Filter 'ProcessId=%d').CommandLine" % pid]
        else:
            argv = ["ps", "-ww", "-o", "args=", "-p", str(pid)]
        return subprocess.run(argv, capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return ""


def is_probe_server(pid, port):
    """Whether ``pid`` is the server this probe started on ``port``."""
    if type(pid) is not int or pid <= 0 or pid in (os.getpid(), os.getppid()):
        return False
    return ("%s port=%s" % (SERVE_MARKER, port)) in command_line(pid)


def cmd_down(quiet=False):
    state = read_state()
    pid = state.get("pid")
    # The recorded pid may name another process now: after the shell session
    # restarted, pids are reused in the new pid namespace and it can even be a
    # sibling of this one. Only a process that is recognisably our own server
    # is stopped.
    if pid and not is_probe_server(pid, state.get("port")):
        pid = None
    if not pid:
        if not quiet:
            print("NOT_RUNNING")
        return 0
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           capture_output=True)
        else:
            os.kill(pid, 15)
            time.sleep(0.6)
            try:
                os.kill(pid, 9)
            except OSError:
                pass
    except ProcessLookupError:
        pass                            # already gone, e.g. with its sandbox
    except Exception as exc:
        print("STOP_FAILED %s: %s" % (type(exc).__name__, exc))
    # Only the port stays: the next boot takes it again while it is free, so a
    # URL written with it keeps working across restarts.
    try:
        with open(STATE, "w", encoding="utf-8") as fh:
            json.dump({"port": state.get("port")}, fh)
    except OSError:
        pass
    if not quiet:
        print("STOPPED pid=%s" % pid)
    return 0


def cmd_up(quiet=False):
    return recording(lambda: boot(quiet))[0]


def boot(quiet=False):
    """Start a server; returns (exit code, the port THIS call started).

    The port is returned, not re-read from the state file, which a concurrent
    invocation may have overwritten with its own.
    """
    backend = find_backend()
    if backend is None:
        print("NO_BACKEND: no directory holds both main_api.py and sql_alchemy.py.")
        return 2, None
    cmd_down(quiet=True)
    port = reusable_port(read_state().get("port")) or free_port()
    serve = (
        "# %s port=%d\n"
        "import os,sys,threading,time\n"
        "sys.path.insert(0, os.getcwd())\n"
        "threading.Timer(%d, lambda: os._exit(0)).start()\n"
        "import main_api\n"
        "app = getattr(main_api, 'app', None)\n"
        "if app is None:\n"
        "    app = next((v for v in vars(main_api).values()\n"
        "                if hasattr(v, 'openapi') and hasattr(v, 'routes')), None)\n"
        "if app is None:\n"
        "    raise SystemExit('main_api defines no FastAPI app')\n"
        "import uvicorn\n"
        "uvicorn.run(app, host='127.0.0.1', port=%d, log_level='info')\n"
    ) % (SERVE_MARKER, port, MAX_LIFETIME, port)
    handle = open(LOG, "w", encoding="utf-8")
    try:
        creation = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" \
            else {"start_new_session": True}
        child = subprocess.Popen([sys.executable, "-u", "-c", serve], cwd=backend,
                                 stdout=handle, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, **creation)
    finally:
        handle.close()
    rel = os.path.relpath(backend, ROOT).replace("\\", "/")
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump({"pid": child.pid, "port": port, "backend": rel}, fh)

    deadline = time.time() + BOOT_WAIT
    while time.time() < deadline:
        if child.poll() is not None:
            tail = log_tail(50)
            kind = "MISSING_DEPENDENCY" if "ModuleNotFoundError" in tail else "BOOT_FAILED"
            print("%s  backend=%s" % (kind, rel))
            print("--- the server died on startup; this is the real error ---")
            print(tail)
            if kind == "MISSING_DEPENDENCY":
                print("NEXT: run_command('python -m pip install -r requirements.txt', working_dir='%s', "
                      "timeout=300), then rerun `up`." % rel)
            else:
                print("NEXT: fix the file and line named in the traceback above, "
                      "then rerun `up`. Nothing else can be checked until it boots.")
            return 1, None
        if is_up(port):
            if not quiet:
                print("BOOT_OK  port=%d  backend=%s  pid=%d" % (port, rel, child.pid))
                print("NEXT: `routes` to see the paths and schemas the app really has.")
            return 0, port
        time.sleep(0.4)
    print("BOOT_TIMEOUT after %ds  backend=%s" % (BOOT_WAIT, rel))
    print(log_tail(40))
    print("NEXT: read the log above; the process started but never served "
          "/openapi.json. A blocking call at import time is the usual cause.")
    return 1, None


def ensure_up():
    """Port of a live server, booting one if none answers; None on failure.

    The run's shell session normally keeps the server `up` started; when the
    session was restarted (idle timeout, a one-off sandbox) it is gone, and
    this boots a new one; the SQLite file keeps records between them. A
    recorded port is reused only while our own server still holds it;
    otherwise whatever listens there now belongs to someone else.
    """
    state = read_state()
    port = state.get("port")
    if port and is_probe_server(state.get("pid"), port) and is_up(port):
        return port
    code, port = recording(lambda: boot(quiet=True))
    return port if code == 0 else None


# <route_returns>


def cmd_routes(argv):
    port = ensure_up()
    if not port:
        return 1
    status, body = request("GET", "/openapi.json", None, port)
    if status != 200:
        print("OPENAPI_FAILED %s\n%s" % (status, body[:400]))
        return 1
    print_routes(json.loads(body), source_shapes(find_backend()), argv[0].lower() if argv else None)
    print("NEXT: create one of every entity with `req POST <path> {...}`, "
          "parents first, reusing each returned id.")
    return 0


def print_routes(spec, returns, wanted=None):
    print("PATHS (method path  <- the JSON body it reads, * = required  -> what a 2xx answer is)")
    wrapped = False
    for path, operations in sorted(spec.get("paths", {}).items()):
        if wanted and wanted not in path.lower():
            continue
        for method, operation in sorted(operations.items()):
            if method.upper() not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                continue
            fields, embedded = _body_fields(operation, spec)
            wrapped = wrapped or embedded
            answer = _answer(operation, spec, returns.get((method.upper(), path)))
            print("  %-6s %s%s%s" % (method.upper(), path, ("  <- " + fields) if fields else "",
                                     ("  -> " + answer) if answer else ""))
    if wrapped:
        print('NOTE: a body shown as {"params": {...}} is sent with that key around the values, '
              'e.g. {"params": {"field": "value"}}; the values alone never reach the handler.')


def _schema(schema, spec):
    if "$ref" in schema:
        return spec.get("components", {}).get("schemas", {}).get(schema["$ref"].rsplit("/", 1)[-1], {})
    return schema


def _body_fields(operation, spec):
    """The request body as its top-level keys and types, resolved one $ref deep, and
    whether it is FastAPI's wrapper of Body(embed=True) parameters."""
    try:
        schema = (operation["requestBody"]["content"]["application/json"]["schema"])
    except (KeyError, TypeError):
        return "", False
    embedded = schema.get("$ref", "").rsplit("/", 1)[-1].startswith("Body_")
    schema = _schema(schema, spec)
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    parts = []
    for name, definition in properties.items():
        kind = definition.get("type") or definition.get("format") or "?"
        if "anyOf" in definition:
            kind = "|".join(sorted({o.get("type", "?") for o in definition["anyOf"]}))
        kind = {"object": "{...}", "array": "[...]"}.get(kind, kind)
        parts.append('"%s": %s%s' % (name, kind, "*" if name in required else ""))
    if not parts:
        return "", False
    return "{" + ", ".join(parts[:14]) + (", ..." if len(parts) > 14 else "") + "}", embedded


def _answer(operation, spec, shape):
    """What a 2xx answer is: the declared response schema, else what the handler returns."""
    for status, response in sorted((operation.get("responses") or {}).items()):
        if status.startswith("2"):
            schema = _schema(((response.get("content") or {}).get("application/json") or {}).get("schema") or {},
                             spec)
            if schema.get("type") == "array":
                return "list"
            if schema.get("properties"):
                return "object {%s}" % ", ".join(schema["properties"])
            break
    if not shape:
        return ""
    return "list" if shape[0] == "list" else "object {%s}" % ", ".join(sorted(shape[1]))


def source_shapes(backend):
    """(METHOD, path) -> what each route handler under ``backend`` returns, read from
    its source; None for a route two handlers declare."""
    shapes = {}
    for root, dirs, files in os.walk(backend) if backend else ():
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py"):
                continue
            try:
                with open(os.path.join(root, name), encoding="utf-8-sig") as handle:
                    tree = ast.parse(handle.read())
            except (OSError, SyntaxError, ValueError):
                continue
            for method, path, function, decorator in route_handlers(tree):
                shapes[(method, path)] = None if (method, path) in shapes else response_shape(function, decorator)
    return shapes


def split_headers(argv):
    """Remove ``-H 'Name: value'`` / ``--header 'Name: value'`` pairs from argv."""
    rest, headers = [], {}
    items = iter(argv)
    for item in items:
        if item in ("-H", "--header"):
            raw = next(items, "")
        elif item.startswith("--header="):
            raw = item[len("--header="):]
        else:
            rest.append(item)
            continue
        # cmd.exe does not strip single quotes, so 'Name: a b' arrives in parts.
        while raw[:1] in ("'", '"') and not (len(raw) > 1 and raw.endswith(raw[0])):
            part = next(items, None)
            if part is None:
                break
            raw += " " + part
        name, sep, value = raw.strip().strip("'\"").partition(":")
        if not sep or not name.strip():
            raise ValueError("a header must look like 'Name: value'")
        headers[name.strip()] = value.strip()
    return rest, headers


def split_form(argv):
    """Remove curl-style ``-F name=value`` / ``-F name=@path`` pairs from argv."""
    rest, fields = [], []
    items = iter(argv)
    for item in items:
        if item in ("-F", "--form"):
            raw = next(items, "")
        elif item.startswith("--form="):
            raw = item[len("--form="):]
        else:
            rest.append(item)
            continue
        raw = raw.strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1]             # cmd.exe passes the quotes bash would have removed
        name, sep, value = raw.partition("=")
        if not sep or not name:
            raise ValueError("a form field must look like name=value or name=@path")
        fields.append((name, value))
    return rest, fields


def encode_form(fields):
    """A multipart/form-data body and its Content-Type.

    ``@path[;type=mime][;filename=name]`` sends a file, as curl's ``-F`` does.
    """
    import mimetypes
    import uuid

    def quoted(text):
        return text.replace('"', "%22").replace("\r", "").replace("\n", "")

    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields:
        head = 'Content-Disposition: form-data; name="%s"' % quoted(name)
        if value.startswith("@"):
            path, *options = value[1:].split(";")
            option = dict(item.partition("=")[::2] for item in options)
            with open(path, "rb") as handle:
                data = handle.read()
            kind = option.get("type") or mimetypes.guess_type(path)[0] or "application/octet-stream"
            filename = option.get("filename") or os.path.basename(path)
            head += '; filename="%s"\r\nContent-Type: %s' % (quoted(filename), quoted(kind))
        else:
            data = value.encode("utf-8")
        parts.append(b"--%s\r\n%s\r\n\r\n%s\r\n" % (boundary.encode(), head.encode("utf-8"), data))
    return b"".join(parts) + b"--%s--\r\n" % boundary.encode(), "multipart/form-data; boundary=" + boundary


def cmd_req(argv):
    try:
        argv, headers = split_headers(argv)
    except ValueError as exc:
        print('BAD_HEADER %s\nNEXT: pass it as -H "Authorization: Bearer <token>".' % exc)
        return 2
    try:
        argv, fields = split_form(argv)
        form = encode_form(fields) if fields else None
    except (ValueError, OSError) as exc:
        print('BAD_FORM %s\nNEXT: pass a field as -F "name=value" and a file as -F "file=@path".' % exc)
        return 2
    if len(argv) < 2:
        print("USAGE: req <METHOD> <PATH> ['JSON' | @file.json | - | -F name=value -F file=@path] [-H 'Name: value']")
        return 2
    method, path = argv[0], argv[1]
    unknown = [arg for arg in argv[2:] if arg.startswith("--")]
    if unknown:
        print("UNKNOWN_OPTION %s\nNEXT: req takes METHOD PATH, then one JSON body (or -F "
              "fields) and -H headers; read the status it prints yourself." % " ".join(unknown))
        return 2
    raw = " ".join(argv[2:]).strip()
    # A quote style that one shell strips and the other passes through must not
    # decide whether a request happens: cmd.exe keeps the single quotes bash
    # would have eaten, and both keep a doubled double-quote.
    while len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        raw = raw[1:-1].strip()
    body = None
    if raw and form is not None:
        print("BAD_FORM a request carries a JSON body or -F fields, not both.")
        return 2
    if raw == "-":
        raw = (sys.stdin.read() if sys.stdin else "").strip()
        if not raw:
            print("BAD_BODY nothing arrived on stdin.\nNEXT: send the JSON with a here-document: "
                  "req POST /x - <<'EOF' ... EOF, or pass @body.json.")
            return 2
    elif raw.startswith("@"):
        source = raw[1:]
        try:
            with open(source, encoding="utf-8") as handle:
                raw = handle.read().strip()
        except OSError as exc:
            print("BAD_BODY %s\nNEXT: name a JSON file that exists, e.g. @body.json." % exc)
            return 2
        if not raw:
            print("BAD_BODY %s is empty.\nNEXT: write the JSON body into it first." % source)
            return 2
    if raw:
        try:
            body = json.loads(raw)
        except ValueError as exc:
            if raw[:1] in "{[" and '"' not in raw:
                advice = "your shell removed the double quotes. Wrap the body in single quotes"
            else:
                advice = "pass the body as one JSON value in single quotes"
            print("BAD_JSON %s\nNEXT: %s: '{\"title\": \"x\"}'. For a body with a single quote "
                  "in it, pass - and send the JSON on stdin (a <<'EOF' here-document), "
                  "or @file.json." % (exc, advice))
            return 2
    elif method.upper() in ("POST", "PUT", "PATCH") and form is None:
        body = {}                       # the literal {} a generated button sends
    port = ensure_up()
    if not port:
        return 1
    status, text = recording(lambda: request(method, path, body, port, extra_headers=headers, form=form))
    # Header names only: a value can be a credential.
    sent = ("  (headers: %s)" % ", ".join(sorted(headers))) if headers else ""
    print("%s %s %s%s" % (status or "CONNECTION_FAILED", method.upper(), path, sent))
    print(text[:BODY_CHARS] + (" ...[truncated]" if len(text) > BODY_CHARS else ""))
    if status == 0:
        print("--- server log (last 40) ---")
        print(log_tail(40))
        print("NEXT: the server is not answering. Rerun `up` and fix what it reports.")
    elif status >= 500:
        print("--- server log (last 40) ---")
        print(log_tail(40))
        print("NEXT: a 5xx is a bug in the app. Fix the file and line in the "
              "traceback above, then `down`, `up`, and repeat THIS request.")
    elif status == 422:
        print("NEXT: the payload disagrees with the schema the app declares. "
              "Run `routes %s` and correct the PAYLOAD - do not weaken the schema."
              % path.strip("/").split("/")[0])
    elif status == 404:
        print("NEXT: the path, or a record named by an id in the path or the body, does not exist. "
              "The body above says which; `routes` lists the paths.")
    elif status in (401, 403):
        if headers:
            print("NEXT: the credential was refused. Log in again through the app's own "
                  "endpoint and repeat with the token its response returns.")
        else:
            print("NEXT: the endpoint requires auth. Register and log in through the "
                  "app's own endpoints (`routes auth`), then repeat this request with "
                  '-H "Authorization: Bearer <access_token from the login response>".')
    elif 300 <= status < 400:
        print("NEXT: unfollowed redirect. Retry against the Location path "
              "(most often the same path with a trailing slash).")
    elif status >= 400:
        print("NEXT: read the body above; it names the rejected field or rule.")
    elif 200 <= status < 300 and method.upper() in ("POST", "PUT", "PATCH"):
        print("NEXT: a 2xx is not proof of effect. GET the entity back and check "
              "the field this call was supposed to change actually changed.")
    return 0 if 200 <= status < 300 else 1


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    action, rest = argv[0], argv[1:]
    if action == "up":
        return cmd_up()
    if action == "down":
        return cmd_down()
    if action == "routes":
        return cmd_routes(rest)
    if action == "req":
        return cmd_req(rest)
    if action == "log":
        try:
            count = int(rest[0]) if rest else 40
        except ValueError:
            count = 40
        print(log_tail(count))
        return 0
    print("UNKNOWN: %s. Use up | routes | req | log | down." % action)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''
# Stands in for route_returns where its source is not installed (bytecode only).
_NO_ROUTE_RETURNS = """import ast


def route_handlers(tree):
    return ()


def response_shape(function, decorator=None):
    return None
"""


def _with_route_returns(template: str) -> str:
    """The probe script, describing a route's response with the same code as the
    Phase 3 check; without that source ``routes`` prints no response it read."""
    try:
        source = inspect.getsource(route_returns)
    except (OSError, TypeError):
        logger.debug("runbook: route_returns source unavailable", exc_info=True)
        source = _NO_ROUTE_RETURNS
    return template.replace("# <route_returns>\n", source, 1)


PROBE_SCRIPT = _with_route_returns(_PROBE_TEMPLATE)
