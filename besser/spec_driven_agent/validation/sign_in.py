"""Does an app with BESSER's accounts still use them?

Deterministic, no LLM. ``accounts.py`` of a generated backend closes the API only once ``main_api.py``
calls ``accounts.install(app)``, and the pages have the screen to sign in only inside ``AccountGate``.
An edit or a merge that loses either line leaves an app that starts and compiles, with its data open to
whoever reaches it or with nobody able to sign in. Findings start with ``sign-in:`` and are blockers.
"""

from __future__ import annotations

import os
import re

from besser.spec_driven_agent.validation.python_source import walk_app_tree
from besser.utilities.workspace_fs import read_plain_text

# The table that BESSER's accounts are in: an ``accounts.py`` of the app's own does not have it.
ACCOUNTS_TABLE = "besser_account"
_INSTALLED = re.compile(r"^[ \t]*(?:accounts\.install\(|from accounts import .*\binstall\b)", re.M)


def has_accounts(folder: str) -> bool:
    """Whether the backend in ``folder`` has the accounts BESSER generates."""
    return ACCOUNTS_TABLE in (read_plain_text(os.path.join(folder, "accounts.py")) or "")


def collect_sign_in_issues(workspace: str) -> list[str]:
    def says(folder: str, suffix: str, pattern: re.Pattern) -> bool:
        return any(pattern.search(read_plain_text(os.path.join(root, name)) or "")
                   for root, names in walk_app_tree(folder) for name in names if name.endswith(suffix))

    issues = []
    for root, names in walk_app_tree(workspace):
        rel = os.path.relpath(root, workspace).replace(os.sep, "/")
        if "accounts.py" in names and has_accounts(root) and not says(root, ".py", _INSTALLED):
            issues.append(
                f"sign-in: {rel}/accounts.py is there, but no file of the backend calls `accounts.install(app)`, so the "
                "API answers anyone who reaches it. Call it right after the FastAPI app is created in main_api.py; "
                "only when nobody signs in to this app any more, delete accounts.py instead.")
        if "AccountGate.tsx" in names and not says(os.path.dirname(root), ".tsx", re.compile("<AccountGate")):
            issues.append(
                f"sign-in: {rel}/AccountGate.tsx is there, but no page uses `<AccountGate>`, so nobody can sign in. "
                "Wrap the app in it in src/index.tsx, inside the router; only when nobody signs in to this app any "
                "more, delete the folder instead.")
    return issues
