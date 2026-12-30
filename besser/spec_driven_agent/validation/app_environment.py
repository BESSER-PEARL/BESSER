"""Environment variables an app needs before it starts, for the checks that start it.

The checks run with a scrubbed environment, so an app that reads ``os.environ["JWT_SECRET"]``
with no default (ordinary safe practice) does not start in them. That is no defect: a check whose
first start fails starts the app once more with a placeholder for the variables the app needs, and
only when that is not enough for every variable its source reads and nothing sets. A placeholder in
a variable the app can do without switches on a feature that then fails on it.
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

# URL-safe base64 of 32 bytes, so it is valid where a key has to have a form (Fernet, HS256).
PLACEHOLDER = "YmVzc2VyLWNoZWNrLXBsYWNlaG9sZGVyLXZhbHVlLTA="
_DATABASE_PLACEHOLDER = "sqlite://"
_SKIP_DIRS = frozenset({"node_modules", "__pycache__", "venv", ".venv", ".git"})
# ``environ["X"]``, and a call on one upper-case name, as in a helper of the app (``require("X")``,
# ``config("X")``): the app needs these. ``environ.get("X")`` and ``getenv("X")`` give nothing instead of
# an error. One with a default is not read: it has a value.
_ITEM_RE = re.compile(r"""\benv(?:iron)?\s*\[\s*(['"])([A-Za-z_]\w*)\1\s*\]""")
_NAME_ARGUMENT_RE = re.compile(r"""(?<!getenv)(?<!\.get)\(\s*(['"])([A-Z][A-Z0-9_]+)\1\s*\)""")
_GET_RES = tuple(map(re.compile, (
    r"""(?:\benv(?:iron)?\.get|\bgetenv)\(\s*(['"])([A-Za-z_]\w*)\1\s*\)""",
    r"""\.get\(\s*(['"])([A-Z][A-Z0-9_]+)\1\s*\)""")))
# The app says itself what it does without the variable: ``getenv("X") or "y"``, ``if getenv("X"):``,
# ``if "X" in environ:``. An empty value after ``or`` says nothing: the app may refuse that one next.
_CALL = r"""[\w.]+\(\s*(['"])([A-Za-z_]\w*)\1\s*\)"""
_DISPENSABLE_RES = tuple(map(re.compile, (
    r"(?<![\w.])(?<!not )" + _CALL + r"""\s*or\b(?!\s*(?:None\b|(['"])\3))""",
    r"\b(?:el)?if\s+" + _CALL + r"\s*(?::|else\b|is\s+not\s+None\b)",
    r"""\b(?:el)?if\s+(['"])([A-Za-z_]\w*)\1\s+in\s+(?:os\.)?env""")))
# The variable an error names: ``KeyError: 'JWT_SECRET'``, ``JWT_SECRET must be set``.
_NAMED_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
# pydantic-settings names the missing field in its error only; the variable has the class's prefix.
_MISSING_FIELD_RE = re.compile(r"\b(\w+)\s+Field required")
_PREFIX_RE = re.compile(r"""\benv_prefix['"]?\s*[=:]\s*['"](\w+)['"]""")
# Raised by code that is wrong whatever the variables hold, also when it names one of them.
_CODE_ERROR_RE = re.compile(r"(?:NameError|UnboundLocalError|AttributeError|TypeError|ImportError|KeyError|"
                            r"ModuleNotFoundError|SyntaxError|IndentationError|TabError)\b")
# The frames of a traceback; what follows the last one is the exception, on one line or more (pydantic).
_FRAMES_RE = re.compile(r"^  File \".*\n(?:    .*\n)*", re.M)


def placeholder_env(folder: str, env: dict, error: str = "", *, first: bool = True,
                    optional: bool = True, dispensable: bool = False) -> dict[str, str]:
    """A placeholder for each variable the app in ``folder`` reads with no default and ``env`` lacks.

    ``error`` is what its start said: after the ``first``, a word in it is a variable only when the source
    has it as a string of its own. ``optional``: also those whose absence is no error where they are read.
    ``dispensable``: also those the source says what to do without.
    """
    from besser.utilities.workspace_fs import walk_plain

    named = set(_NAMED_RE.findall(error))
    needed, prefixes = set(named) if first else set(), {""}
    names, without = set(), set()
    reads = (_ITEM_RE, _NAME_ARGUMENT_RE, *(_GET_RES if optional else ()))
    for root, dirs, files in walk_plain(folder):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".besser_")]
        for name in files:
            if not name.endswith(".py"):
                continue
            try:
                with open(os.path.join(root, name), encoding="utf-8-sig", errors="replace") as handle:
                    source = handle.read()
            except OSError:
                continue
            names |= {match[2] for pattern in reads for match in pattern.finditer(source)}
            without |= {match[2] for pattern in _DISPENSABLE_RES for match in pattern.finditer(source)}
            needed |= {name for name in named if f"'{name}'" in source or f'"{name}"' in source}
            prefixes |= set(_PREFIX_RE.findall(source))
    needed |= {prefix + field for field in _MISSING_FIELD_RE.findall(error) for prefix in prefixes}
    needed |= names if dispensable else names - without
    found = {name: _DATABASE_PLACEHOLDER if name.upper().endswith(("DATABASE_URL", "DB_URL")) else PLACEHOLDER
             for name in sorted(needed) if name not in env}
    if found:
        logger.warning("The app failed as it is; checking it with placeholder values for %s", ", ".join(found))
    return found


def run_supplied(run, folder: str, env: dict, error: str, failed, *, started: bool = False) -> tuple:
    """``(result, extra)``: ``run(extra)`` with placeholders ``extra`` for an app that failed with ``error``.

    Again while it stops at one more variable: names read in a loop or through another name show one at
    a time. The variables it may do without get one last, when it still fails. ``extra`` is empty when it
    reads no variable, or none that helps. ``started``: ``error`` came after the start, so it is about more
    than variables.
    """
    result, extra = None, {}
    for optional in (False, True):
        while more := placeholder_env(folder, {**env, **extra}, error, first=not (extra or started), optional=optional):
            result = run({**extra, **more})
            before, error = error, failed(result)
            if extra and error == before:
                break  # what it names is no variable
            extra |= more
            if not error:
                return result, extra
    # What the source does without the others may be to stop (``else: raise``): then it starts with them.
    if more := placeholder_env(folder, {**env, **extra}, error, first=False, dispensable=True):
        last = run({**extra, **more})
        if not failed(last):
            return last, {**extra, **more}
    return result, extra


def retried(run, folder: str, env: dict, failed) -> tuple:
    """``(result, why)``: ``run(env)``, or the run with placeholders when the first ``failed`` (its error, else
    ``""``) for want of them. ``why``: the app refused the placeholders, so neither run proves a defect
    (``needs_values``); else ``None``."""
    result = run(env)
    error = failed(result)
    if not error:
        return result, None
    second, extra = run_supplied(lambda extra: run({**env, **extra}), folder, env, error, failed)
    if not extra:
        return result, None
    second_error = failed(second)
    why = needs_values(second_error, error, extra) if second_error else None
    return (result if why else second), why


def needs_values(error: str, first_error: str, supplied: dict) -> str | None:
    """Why a start that failed with the placeholders ``supplied`` (``error``) proves no defect, else ``None``.

    Another exception than the first is no evidence that a placeholder caused it: the error has to show
    the placeholder, or to name its variable (``APP_ENV must be dev or prod``).
    """
    named = not _CODE_ERROR_RE.match(error) and is_named(supplied, error)
    if error == first_error or not (PLACEHOLDER in error or named):
        return None
    return (f"the app needs environment variables ({first_error}); with placeholder values it stopped at: "
            + error.replace(PLACEHOLDER, "<placeholder>"))


def is_named(names, error: str) -> bool:
    """Whether ``error`` names one of the variables ``names``."""
    return not set(names).isdisjoint(_NAMED_RE.findall(error))


def exception_text(output: str) -> str:
    """The exception that ended a Python child, else the last line it printed."""
    frames = list(_FRAMES_RE.finditer(output))
    text = output[frames[-1].end():].strip() if frames else ""
    return text or (output.strip().splitlines() or [""])[-1]


def import_error(result) -> str:
    """The exception a Python child failed with, else ``""``."""
    return exception_text(result.stderr or "") if result.returncode else ""
