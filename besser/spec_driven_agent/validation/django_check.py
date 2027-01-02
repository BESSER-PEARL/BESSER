"""Phase 3: does a delivered Django project start, and can its schema be built?

The constructibility probe drives only the generated FastAPI service, so a Django project was
never started: a model field Django refuses (a ``CharField`` with no ``max_length``, a
``ForeignKey`` with no ``on_delete``) shipped as a completed run. This check runs, on a scratch
copy of each project, in the sandbox with no network, ``manage.py check``, ``makemigrations``
and ``migrate`` against a scratch SQLite database, whatever database the settings name (the
generator's containerized settings name a PostgreSQL server the check cannot reach). It stops
at the first command that fails.

A failed command is an ``application startup:`` blocker, the boot class the FastAPI probe uses:
the project does not start, or its schema cannot be built; so is a module missing from one of the
project's own packages. A package the server does not have (``ModuleNotFoundError`` naming
anything else), the time cap, or no sandbox is a check that did not run, never a defect. No record is created: a project that passes has started and migrated, nothing more
(``RECORDS_NOT_CHECKABLE``).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

logger = logging.getLogger(__name__)

PREFIX = "application startup:"
CHECK_NAME = "the Django startup check"
# The wall time the commands of one project may take together. Each starts Django once
# (a second or two) and migrate builds a few dozen tables on SQLite; the cap stops a project
# that hangs at import from holding Phase 3 for the FastAPI probe's 90 s.
_CHECK_SECONDS = 60
# The models first: with a relation to a missing model, Django 5.2's check of the admin raises an
# AttributeError that hides which field is wrong.
_COMMANDS = (("check", "--tag", "models"), ("check",), ("makemigrations", "--noinput"), ("migrate", "--noinput"))
# The settings module the copy is started with: the project's own, on a scratch SQLite database.
_SETTINGS_MODULE = "besser_check_settings"
_SETTINGS_RE = re.compile(r"""DJANGO_SETTINGS_MODULE['"]\s*,\s*['"]([\w.]+)['"]""")
_FRAME_RE = re.compile(r'^[^\S\n]*File "(?P<file>[^"]+)", line (?P<line>\d+)', re.M)
_MISSING_MODULE_RE = re.compile(r"No module named '([\w.]+)'")
# Not searched for projects. The copy of one skips only what is never its own code: ``data``, ``build``
# and ``dist`` are also names of Django apps.
_SKIP_DIRS = frozenset({"node_modules", "__pycache__", ".besser_snapshot", "dist", "build", "data", "venv", ".venv"})
_COPY_SKIP = ("node_modules", "__pycache__", "venv", ".venv", ".besser_*", "*.sqlite3", "*.db")
_ERROR_CHARS = 600


def django_projects(output_dir: str) -> list[str]:
    """Folders holding a ``manage.py`` that names its settings module (``startproject``'s layout)."""
    from besser.utilities.workspace_fs import walk_plain

    found: list[str] = []
    try:
        for root, dirs, files in walk_plain(output_dir):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".besser_"))
            if "manage.py" in files and _settings_module(root):
                found.append(root)
    except OSError:
        pass
    return found


def _settings_module(folder: str) -> str | None:
    try:
        with open(os.path.join(folder, "manage.py"), encoding="utf-8") as handle:
            match = _SETTINGS_RE.search(handle.read())
    except (OSError, UnicodeError):
        return None
    return match.group(1) if match else None


def collect_django_report(output_dir: str) -> dict:
    """``{"issues": [...], "projects": [{"project": rel, "boot": ...}]}``.

    ``boot`` is ``ok``, ``failed`` (a blocker), or why the check did not run:
    ``missing_dependency`` or ``probe_error``.
    """
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env

    issues: list[str] = []
    projects: list[dict] = []
    for folder in django_projects(output_dir):
        rel = os.path.relpath(folder, output_dir).replace("\\", "/")
        boot, finding = _check_project(folder, output_dir, rel, _safe_subprocess_env())
        if finding:
            issues.append(finding)
        projects.append({"project": rel, "boot": boot})
    return {"issues": issues, "projects": projects}


def _not_checked(rel: str, reason: str) -> str:
    from besser.spec_driven_agent.validation.issues import _check_did_not_run

    return _check_did_not_run(CHECK_NAME, f"{rel}: {reason}")


def _check_project(folder: str, workspace: str, rel: str, env: dict) -> tuple[str, str | None]:
    """``(boot, finding)`` of one project; never raises."""
    from besser.spec_driven_agent.validation.app_environment import exception_text, needs_values, run_supplied
    from besser.utilities.workspace_fs import copytree_plain

    work = tempfile.mkdtemp(prefix="besser_probe_")
    try:
        app_dir = os.path.join(work, "app")
        copytree_plain(folder, app_dir, _COPY_SKIP)
        database = os.path.join(work, "check.sqlite3")
        with open(os.path.join(app_dir, _SETTINGS_MODULE + ".py"), "w", encoding="utf-8") as handle:
            handle.write(f"from {_settings_module(folder)} import *  # noqa: F401,F403\n\n"
                         f"DATABASES = {{'default': {{'ENGINE': 'django.db.backends.sqlite3', "
                         f"'NAME': {database!r}}}}}\n")
        env = {**env, "DJANGO_SETTINGS_MODULE": _SETTINGS_MODULE, "PYTHONDONTWRITEBYTECODE": "1"}
        ends_at = time.monotonic() + _CHECK_SECONDS
        boot, finding, error = _run_commands(app_dir, work, workspace, rel, env, ends_at)
        again, extra = run_supplied(
            lambda extra: _run_commands(app_dir, work, workspace, rel, {**env, **extra}, ends_at), app_dir, env, error,
            lambda ran: (exception_text(ran[2]) or "no output") if ran[0] == "failed" else "",
            ran=lambda ran: ran[0] != "probe_error") if boot == "failed" else (None, {})
        if extra:
            boot, finding, second = again
            reason = (needs_values(exception_text(second), exception_text(error), extra)
                      if boot == "failed" else None)
            # The system check's own list names wrong fields, whatever the variables hold.
            if reason and "ERRORS:" not in second:
                return "probe_error", _not_checked(rel, reason)
        return boot, finding
    except OSError as exc:
        logger.warning("Could not copy %s for the Django startup check", rel, exc_info=True)
        return "probe_error", _not_checked(rel, f"could not copy it ({exc})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_commands(app_dir: str, work: str, workspace: str, rel: str, env: dict,
                  ends_at: float) -> tuple[str, str | None, str]:
    """``(boot, finding, output of the failed command)`` of ``_COMMANDS`` in the copy."""
    from besser.spec_driven_agent.execution.process import timeout_cause
    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined

    for command in _COMMANDS:
        try:
            result = run_confined([sys.executable, "manage.py", *command], workspace=workspace, writable=[work],
                                  cwd=app_dir, env=env, timeout=max(ends_at - time.monotonic(), 1.0))
        except SandboxUnavailable as exc:
            return "probe_error", _not_checked(rel, str(exc)), ""
        except subprocess.TimeoutExpired as exc:
            return "probe_error", _not_checked(rel, timeout_cause(exc, f"timed out after {_CHECK_SECONDS}s")), ""
        except OSError as exc:
            return "probe_error", _not_checked(rel, f"could not be launched: {exc}"), ""
        if result.returncode == 0:
            continue
        # A traceback goes to stderr; the system check's report too, after migrate's progress on stdout.
        output = result.stderr or result.stdout or ""
        error = _error_text(output).replace(app_dir + os.sep, "")
        if error.startswith("ModuleNotFoundError") and not _own_module(error, app_dir):
            return "missing_dependency", _not_checked(rel, error), output
        site = _project_site(output, app_dir)
        location = f"{rel}/{site}" if site else rel
        return "failed", f"{PREFIX} {location}: manage.py {command[0]} failed - {error}", output
    return "ok", None, ""


def _error_text(output: str) -> str:
    """The system check's errors, else the exception line that ended the command."""
    lines = [line.rstrip() for line in output.splitlines()]
    if "ERRORS:" in lines:
        errors = []
        for line in lines[lines.index("ERRORS:") + 1:]:
            if not line.strip():
                break
            errors.append(line.strip())
        if errors:
            return "; ".join(errors)[:_ERROR_CHARS]
    tail = [line.strip() for line in lines if line.strip()]
    return (tail[-1] if tail else "no output")[:_ERROR_CHARS]


def _own_module(error: str, app_dir: str) -> bool:
    """The missing module is in one of the project's own packages (``shop.serializers``, a
    ``manage.py`` naming a settings module that is not there): a defect, not a package the server lacks."""
    match = _MISSING_MODULE_RE.search(error)
    if not match:
        return False
    top = os.path.join(app_dir, match[1].split(".")[0])
    return os.path.isdir(top) or os.path.isfile(top + ".py")


def _project_site(output: str, app_dir: str) -> str | None:
    """``file line N`` of the last traceback frame inside the project copy, relative to it
    (never the check's own settings wrapper, which the project does not have)."""
    root = os.path.realpath(app_dir)
    for match in reversed(list(_FRAME_RE.finditer(output))):
        path = os.path.realpath(match["file"])
        try:
            inside = os.path.commonpath([path, root]) == root
        except ValueError:  # another drive
            continue
        if inside and os.path.basename(path) not in ("manage.py", _SETTINGS_MODULE + ".py"):
            return f"{os.path.relpath(path, root).replace(os.sep, '/')} line {match['line']}"
    return None
