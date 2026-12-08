"""Run ownership: the principal that started or imported a run is the only one that may use it.

A principal is an opaque token the backend mints (``POST /besser_api/run-principal``):
derived from the GitHub user when the request is signed in, else random. The
client sends it in the ``X-BESSER-Principal`` header. Neither container needs a
secret to check it: the run's owner record holds the SHA-256 of the principal
that started or imported the run, and a request matches when its principal hashes
to it. The record is a file beside the run's workspace on the shared run volume,
so the worker (which starts runs) and the backend (which pushes and imports them)
read the same one, and the run's own shell, confined to its workspace, cannot.

``BESSER_RUN_ACCESS_MODE`` decides what a mismatch does: ``log`` (the default,
while clients without a principal are still about) logs and counts it and serves
the request; ``enforce`` answers as for an unknown run.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import time
from collections import Counter, OrderedDict
from typing import Optional

from besser.utilities.web_modeling_editor.backend.constants.constants import LLM_TEMP_DIR_PREFIX
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    _DOWNLOAD_DIR_SUFFIX,
    _run_workspace_root,
)
from besser.utilities.workspace_fs import read_plain_text, write_atomic_plain

logger = logging.getLogger(__name__)

PRINCIPAL_HEADER = "X-BESSER-Principal"
# What the backend mints: 43 URL-safe characters. A little slack either way, nothing else.
_PRINCIPAL_RE = re.compile(r"[A-Za-z0-9_-]{32,128}")
_RUN_ID_RE = re.compile(r"[a-f0-9]{32}")
_OWNER_SUFFIX = ".owner"
_OWNER_RECORD_MAX_BYTES = 128
# As often as the run registry's sweep, which removes the downloads.
_SWEEP_INTERVAL_SECONDS = 60
# Separates this use of the OAuth app's secret from GitHub's own.
_GITHUB_PRINCIPAL_CONTEXT = b"besser-run-principal/github/"
# The (run, principal) pairs whose mismatch was logged: a client polling a run it does not own
# would otherwise log every 2 seconds. Bounded; the oldest pair goes first.
_LOGGED_PAIRS_MAX = 10_000
_logged_pairs: "OrderedDict[tuple[str, Optional[str]], None]" = OrderedDict()
_logged_pairs_lock = threading.Lock()

#: Why a request was not the run's principal; the keys of the mismatch counts.
NO_PRINCIPAL = "no_principal"
NO_OWNER = "no_owner"
OTHER_PRINCIPAL = "other_principal"


def is_principal(value: Optional[str]) -> bool:
    """Whether ``value`` has the shape of a principal the backend mints."""
    return bool(value) and _PRINCIPAL_RE.fullmatch(value) is not None


def mint_anonymous_principal() -> str:
    """A fresh random principal, for a request that is not signed in to GitHub."""
    return secrets.token_urlsafe(32)


def github_principal(user_id: int, oauth_secret: str) -> str:
    """The principal of GitHub user ``user_id``: the same for every session of that user.

    Keyed by the OAuth app's client secret, which only the backend holds.
    """
    digest = hmac.new(oauth_secret.encode("utf-8"), _GITHUB_PRINCIPAL_CONTEXT + str(user_id).encode("ascii"),
                      hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def principal_hash(principal: str) -> str:
    """What an owner record keeps of a principal."""
    return hashlib.sha256(principal.encode("utf-8")).hexdigest()


def owner_record_path(run_id: str) -> Optional[str]:
    """``besser_llm_<run id>.owner`` in the run workspace root; None for anything but a run id."""
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        return None
    root = os.path.abspath(_run_workspace_root())
    path = os.path.normpath(os.path.join(root, f"{LLM_TEMP_DIR_PREFIX}{run_id}{_OWNER_SUFFIX}"))
    # A run id cannot leave the root; the check is in the form static analysis follows (CodeQL py/path-injection).
    if not path.startswith(os.path.join(root, "")):
        return None
    return path


def record_owner(run_id: str, principal: Optional[str]) -> None:
    """Make ``principal`` the owner of ``run_id``; without a principal the run gets no owner."""
    path = owner_record_path(run_id)
    if path is None or not is_principal(principal):
        logger.info("Run %s has no principal: no request can match it once run access is enforced", run_id)
        return
    try:
        write_atomic_plain(path, principal_hash(principal) + "\n", root=os.path.dirname(path))
    except OSError:
        logger.warning("Run %s: its owner record could not be written; once run access is enforced "
                       "no request can match it", run_id, exc_info=True)


def _owner_hash(run_id: str) -> Optional[str]:
    path = owner_record_path(run_id)
    if path is None:
        return None
    text = read_plain_text(path, root=os.path.dirname(path))
    if text is None or len(text) > _OWNER_RECORD_MAX_BYTES:
        return None
    return text.strip() or None


def mismatch(run_id: str, principal: Optional[str]) -> Optional[str]:
    """None when ``principal`` owns ``run_id``; else why not (``NO_PRINCIPAL``, ``NO_OWNER``, ``OTHER_PRINCIPAL``)."""
    if not is_principal(principal):
        return NO_PRINCIPAL
    owner = _owner_hash(run_id)
    if owner is None:
        return NO_OWNER
    if not hmac.compare_digest(owner, principal_hash(principal)):
        return OTHER_PRINCIPAL
    return None


def _first_mismatch_of_pair(run_id: str, principal: Optional[str]) -> bool:
    """True the first time ``(run_id, principal)`` mismatches (or once it was forgotten)."""
    key = (run_id, principal_hash(principal) if is_principal(principal) else None)
    with _logged_pairs_lock:
        if key in _logged_pairs:
            return False
        _logged_pairs[key] = None
        if len(_logged_pairs) > _LOGGED_PAIRS_MAX:
            _logged_pairs.popitem(last=False)
        return True


def allows(run_id: str, principal: Optional[str], action: str, *, mode: str, counts: Counter) -> bool:
    """Whether a request with ``principal`` may do ``action`` on ``run_id``.

    A mismatch is counted in ``counts`` under ``(action, reason)`` and logged
    (never the principal or its hash): at warning level once per run and
    principal, at debug level after that. It is refused only in ``enforce`` mode.
    """
    reason = mismatch(run_id, principal)
    if reason is None:
        return True
    counts[(action, reason)] += 1
    enforced = mode == "enforce"
    level = logging.WARNING if _first_mismatch_of_pair(run_id, principal) else logging.DEBUG
    logger.log(level, "Run access mismatch: %s of run %s (%s), %s; %d %s mismatches so far "
               "(warned once per run and principal)",
               action, run_id, reason, "refused" if enforced else "served (log mode)",
               counts[(action, reason)], action)
    return not enforced


def sweep_owner_records(ttl_seconds: int) -> int:
    """Delete the owner records older than ``ttl_seconds`` whose run has no download left; return how many.

    A packaged run keeps its record as long as its download (the archive TTL from
    when it finished); any other run keeps it ``ttl_seconds`` from its start.
    """
    root = _run_workspace_root()
    cutoff = time.time() - ttl_seconds
    removed = 0
    try:
        names = os.listdir(root)
    except OSError:
        logger.warning("Could not list %s to sweep run owner records", root)
        return 0
    # ``besser_llm_<run id>_<suffix>.download``: the run ids that still have a download.
    downloaded = {name[len(LLM_TEMP_DIR_PREFIX):][:32] for name in names
                  if name.startswith(LLM_TEMP_DIR_PREFIX) and name.endswith(_DOWNLOAD_DIR_SUFFIX)}
    for name in names:
        if not (name.startswith(LLM_TEMP_DIR_PREFIX) and name.endswith(_OWNER_SUFFIX)):
            continue
        run_id = name[len(LLM_TEMP_DIR_PREFIX):-len(_OWNER_SUFFIX)]
        if run_id in downloaded:
            continue
        path = os.path.join(root, name)
        try:
            if os.lstat(path).st_mtime >= cutoff:
                continue
            os.remove(path)
            removed += 1
        except FileNotFoundError:
            continue  # the other container swept it first
        except OSError:
            logger.warning("Could not remove the run owner record %s", path, exc_info=True)
    return removed


async def periodic_sweep(ttl_seconds: int, interval_seconds: int = _SWEEP_INTERVAL_SECONDS) -> None:
    """Run ``sweep_owner_records`` every ``interval_seconds``, off the event loop, until cancelled."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            removed = await asyncio.to_thread(sweep_owner_records, ttl_seconds)
        except Exception:
            logger.exception("Could not sweep run owner records")
            continue
        if removed:
            logger.info("Removed %d expired run owner record(s)", removed)
