"""Do the backend and the pages of an app agree on whether people sign in?

Deterministic, no LLM. ``accounts.py`` of a generated backend closes the API only once ``main_api.py``
calls ``accounts.install(app)``, and the pages have the screen to sign in only inside ``AccountGate``.
An edit or a merge that loses one of them leaves an app that starts and compiles, with its data open to
whoever reaches it or with nobody able to get in. Those findings start with ``sign-in:`` and are blockers.
A ``sign-in notice:`` is a warning written for the user: the app works, but its sign-in went with the login
component, or people cannot learn or set what the sign-in with Google or Microsoft needs.
"""

from __future__ import annotations

import os
import re

from besser.generators.backend.api_generator import PROVIDER_LABELS, PROVIDER_VARIABLES, PROVIDERS_FILE
from besser.spec_driven_agent.agent.runbook import find_backend
from besser.spec_driven_agent.validation.docker_context import compose_environments
from besser.spec_driven_agent.validation.python_source import walk_app_tree
from besser.utilities.workspace_fs import read_plain_text

# The table that BESSER's accounts are in: an ``accounts.py`` of the app's own does not have it.
ACCOUNTS_TABLE = "besser_account"
_INSTALLED = re.compile(r"^[ \t]*(?:accounts\.install\(|from accounts import .*\binstall\b)", re.M)
# On a line that is no comment.
_GATE = re.compile(r"^(?![ \t]*(?://|\*|\{?/\*)).*<AccountGate", re.M)
# The routes ``AccountGate`` asks, whoever wrote them.
_AUTH_ROUTES = re.compile(r"""["']/auth\b""")

SIGN_IN_REMOVED = (
    "sign-in notice: The GUI model has no login component any more, so BESSER took its sign-in out of the app. Without "
    "another one, anyone who can reach the app can read and change its data. To close it again, put a login component "
    "on a screen and run the agent again.")


def has_accounts(folder: str) -> bool:
    """Whether the backend in ``folder`` has the accounts BESSER generates."""
    return ACCOUNTS_TABLE in (read_plain_text(os.path.join(folder, "accounts.py")) or "")


def providers_in(source: str) -> list[str]:
    """The providers people can sign in with, by the text of the backend's ``sign_in_providers.py``."""
    return [name for name, variables in PROVIDER_VARIABLES.items() if variables[0] in source]


def _says(folder: str, suffix: str, pattern: re.Pattern) -> bool:
    return any(pattern.search(read_plain_text(os.path.join(root, name)) or "")
               for root, names in walk_app_tree(folder) for name in names if name.endswith(suffix))


def collect_sign_in_issues(workspace: str, removed: bool = False) -> list[str]:
    """``removed``: this run took the accounts out of the backend, as the screens lost their login component."""
    issues, closed, gates = [], False, []
    for root, names in walk_app_tree(workspace):
        rel = os.path.relpath(root, workspace).replace(os.sep, "/")
        if "accounts.py" in names and has_accounts(root):
            closed = True
            if not _says(root, ".py", _INSTALLED):
                issues.append(
                    f"sign-in: {rel}/accounts.py is there, but no file of the backend calls `accounts.install(app)`, so "
                    "the API answers anyone who reaches it. Call it right after the FastAPI app is created in "
                    "main_api.py; only when nobody signs in to this app any more, delete accounts.py instead.")
            else:
                issues.extend(_setup_issues(workspace, root))
        if "AccountGate.tsx" in names:
            gates.append((root, rel))
    backend = find_backend(workspace)
    for root, rel in gates:
        used = _says(os.path.dirname(root), ".tsx", _GATE)
        if closed and not used:
            issues.append(
                f"sign-in: {rel}/AccountGate.tsx is there, but no page uses `<AccountGate>`, so nobody can sign in. "
                "Wrap the app in it in src/index.tsx, inside the router; only when nobody signs in to this app any "
                "more, delete the folder instead.")
        if used and not closed and backend and not _says(os.path.join(workspace, backend), ".py", _AUTH_ROUTES):
            issues.append(
                f"sign-in: the pages are inside `<AccountGate>` of {rel}, but the backend has no accounts, so every page "
                "asks for a sign-in that the API does not have and nobody gets in. Take `AccountGate` out of "
                "src/index.tsx and keep what is inside it.")
    return issues + ([SIGN_IN_REMOVED] if removed and not closed else [])


def _setup_issues(workspace: str, backend: str) -> list[str]:
    """What people need to turn on the providers of the backend in the folder ``backend``, where the app lacks it."""
    issues = []
    for provider in providers_in(read_plain_text(os.path.join(backend, PROVIDERS_FILE)) or ""):
        label, variables = PROVIDER_LABELS[provider], PROVIDER_VARIABLES[provider]
        for path, environment in compose_environments(workspace, backend):
            if missing := [name for name in variables if name not in environment]:
                rel = os.path.relpath(path, workspace).replace(os.sep, "/")
                issues.append(
                    f"sign-in notice: With Docker Compose the button for {label} cannot appear: {rel} does not pass "
                    f"{', '.join(missing)} to the backend. List them under `environment` of its service, without values.")
        if not all(_says(workspace, ".md", re.compile(name)) for name in variables):
            issues.append(
                f"sign-in notice: No README of the app says how to turn on the sign-in with {label}: it needs "
                f"{', '.join(variables)} in the environment of the backend. "
                f"{os.path.relpath(backend, workspace).replace(os.sep, '/')}/{PROVIDERS_FILE} says what each is.")
    return issues
