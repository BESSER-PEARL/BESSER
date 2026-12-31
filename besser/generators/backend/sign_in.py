"""Generating over an app that asks people to sign in: it goes on doing so until somebody turns that off.

The option ``accounts`` of :class:`~besser.generators.backend.BackendGenerator` and
:class:`~besser.generators.web_app.WebAppGenerator` is settled here when it is left out or false.
"""

from __future__ import annotations

import logging
import os
import re

from besser.generators import regeneration
from besser.generators.backend.api_generator import ACCOUNTS_FILE, ACCOUNTS_TABLES
from besser.utilities.workspace_fs import read_plain_text

logger = logging.getLogger(__name__)

OPEN_TO_ALL = "everybody who reaches the app can read and change its data"
TURN_OFF = f"accounts=false turns that off, and then {OPEN_TO_ALL}"

# The line of main_api.py that closes the API. ``accounts.py`` alone closes nothing: it can be left over.
_INSTALLED = re.compile(r"^accounts\.install\(app\)", re.MULTILINE)
# Where the backend is in the output of the two generators.
_BACKENDS = ("", "backend/")


def asks_people_to_sign_in(folder: str) -> bool:
    """Whether the app generated in ``folder`` asks people to sign in: as the record of its last generation has it, or
    as the app itself does, for one that was generated without a record or since."""
    return any(_closed(lambda rel, inside=inside: regeneration.recorded_file(folder, inside + rel))
               or _closed(lambda rel, inside=inside: _on_disk(folder, inside + rel)) for inside in _BACKENDS)


def _closed(read) -> bool:
    return bool(_INSTALLED.search(read("main_api.py") or "")) and ACCOUNTS_TABLES[0] in (read(ACCOUNTS_FILE) or "")


def _on_disk(folder: str, rel: str) -> str | None:
    return read_plain_text(os.path.join(folder, *rel.split("/")), root=folder, encoding="utf-8", errors="replace")


def settled(accounts: bool | None, folder: str) -> bool:
    """Whether the app to generate into ``folder`` asks people to sign in. ``accounts`` is the option; None when it was
    left out: the app that is there then decides. What becomes of its sign-in is logged as a warning."""
    if accounts or not asks_people_to_sign_in(folder):
        return bool(accounts)
    if accounts is None:
        logger.warning("%s: people still sign in, as before; the option %s", folder, TURN_OFF)
        return True
    logger.warning("%s: people do not sign in any more, as accounts=false says: %s", folder, OPEN_TO_ALL)
    return False
