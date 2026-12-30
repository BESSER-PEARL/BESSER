"""Environment variables an app needs before it starts, for the checks that start it.

The checks run with a scrubbed environment, so an app that reads ``os.environ["JWT_SECRET"]``
with no default (ordinary safe practice) does not start in them. That is no defect: a check whose
first start fails starts the app once more with a placeholder for every variable the app's own
source reads and nothing sets.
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
# ``environ["X"]``, ``environ.get("X")``, ``getenv("X")``, and a call on one upper-case name, as in a
# helper of the app (``require("X")``, ``config("X")``). One with a default is not read: it has a value.
_READ_RE = re.compile(r"""(?:\benviron\s*\[|\benviron\.get\(|\bgetenv\()\s*(['"])([A-Za-z_]\w*)\1\s*[\])]""")
_NAME_ARGUMENT_RE = re.compile(r"""\(\s*(['"])([A-Z][A-Z0-9_]+)\1\s*\)""")
# The variable an error names: ``KeyError: 'JWT_SECRET'``, ``JWT_SECRET must be set``.
_NAMED_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
# pydantic-settings names the missing field in its error only; the variable has the class's prefix.
_MISSING_FIELD_RE = re.compile(r"^(\w+)\s*\n\s+Field required", re.M)
_PREFIX_RE = re.compile(r"""\benv_prefix['"]?\s*[=:]\s*['"](\w+)['"]""")
# Raised by code that is wrong whatever the variables hold.
_CODE_ERROR_RE = re.compile(r"(?:NameError|UnboundLocalError|AttributeError|TypeError|ImportError|"
                            r"ModuleNotFoundError|SyntaxError|IndentationError|TabError)\b|KeyError: (?!'[A-Z][A-Z0-9_]+')")


def placeholder_env(folder: str, env: dict, error: str = "") -> dict[str, str]:
    """A placeholder for each variable the app in ``folder`` reads with no default and ``env`` lacks.

    ``error`` is what its first start said.
    """
    from besser.utilities.workspace_fs import walk_plain

    names, prefixes = set(), {""}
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
            names |= {match[2] for pattern in (_READ_RE, _NAME_ARGUMENT_RE) for match in pattern.finditer(source)}
            prefixes |= set(_PREFIX_RE.findall(source))
    names |= set(_NAMED_RE.findall(error))
    names |= {prefix + field for field in _MISSING_FIELD_RE.findall(error) for prefix in prefixes}
    found = {name: _DATABASE_PLACEHOLDER if name.upper().endswith(("DATABASE_URL", "DB_URL")) else PLACEHOLDER
             for name in sorted(names) if name not in env}
    if found:
        logger.warning("The app failed as it is; checking it with placeholder values for %s", ", ".join(found))
    return found


def retried(run, folder: str, env: dict, failed):
    """``run(env)``, or the run with placeholders when the first ``failed`` (its error, else ``""``) for want of them."""
    result = run(env)
    error = failed(result)
    extra = placeholder_env(folder, env, error) if error else {}
    if not extra:
        return result
    second = run({**env, **extra})
    second_error = failed(second)
    return result if second_error and needs_values(second_error, error) else second


def needs_values(error: str, first_error: str) -> str | None:
    """Why a start that failed with placeholders too (``error``) proves no defect, or ``None`` when it does:
    the variables changed nothing, or the code itself is wrong."""
    if error == first_error or (_CODE_ERROR_RE.match(error) and PLACEHOLDER not in error):
        return None
    return (f"the app needs environment variables ({first_error}); with placeholder values it stopped at: "
            + error.replace(PLACEHOLDER, "<placeholder>"))


def import_error(result) -> str:
    """The last line a Python child printed when it failed, else ``""``."""
    lines = (result.stderr or "").strip().splitlines()
    return lines[-1] if result.returncode and lines else ""
