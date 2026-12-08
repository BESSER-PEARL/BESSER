"""Harness-held digests of the run records a shell command could rewrite.

The line attribution (``.besser_attribution.json``), its start state and the
stored generator output sit at the workspace root, where the run's shell
writes. The harness seals them: each time it writes one, it keeps the sha256
of the bytes it wrote in ``<workspace>.seal/records.json``, beside the
workspace, where the run's sandbox binds nothing. A sealed record whose bytes
differ from its digest, or that appeared or vanished, was changed by something
other than the harness: its readers refuse it and packaging drops it.

A record already in the workspace when the seal starts (a modify run's seed)
is sealed as found. It is *trusted* only when the seed's own seal trusted the
same bytes: a store that came with an app from GitHub, or from a run whose
workspace has expired, is checked against its model before a merge uses it.

A snapshot copies the records; the seal it was taken with is kept beside the
seal (``snapshot.json``), so a rollback, also in a process that resumed the run,
restores the records and their seal together.

A workspace without a seal (a push's copy of a run, a test) is not checked.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from typing import Iterable, Optional

from besser.utilities.workspace_fs import open_plain, remove_plain, write_atomic_plain_bytes

logger = logging.getLogger(__name__)

SEAL_DIR_SUFFIX = ".seal"
_SEAL_FILENAME = "records.json"
# The seal as the last snapshot copied the records, kept for a rollback (also after a resume).
_SNAPSHOT_SEAL_FILENAME = "snapshot.json"
# The reason a reader gives for a record that differs from its seal.
CHANGED_OUTSIDE = "changed outside BESSER"
# The digest of a name that holds a link, a directory or a file that cannot be read.
_NOT_A_FILE = "not a regular file"

# Serializes each write of a record with the update of its digest, and the seal's own updates.
_LOCK = threading.RLock()


def seal_dir(workspace: str) -> str:
    """Where ``workspace``'s seal is kept: beside it, outside what its shell can write."""
    return os.path.realpath(workspace).rstrip("/\\") + SEAL_DIR_SUFFIX


def _seal_path(workspace: str) -> str:
    return os.path.join(seal_dir(workspace), _SEAL_FILENAME)


def _digest(data: Optional[bytes]) -> Optional[str]:
    return None if data is None else hashlib.sha256(data).hexdigest()


def _on_disk(workspace: str, name: str) -> Optional[str]:
    """The digest of record ``name`` as it is now; None when absent."""
    try:
        with open_plain(os.path.join(workspace, name), "rb", root=workspace) as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        return None
    except OSError:
        return _NOT_A_FILE


def _load(workspace: str) -> Optional[dict]:
    """The seal's entries (``name -> {"sha256", "trusted"}``), None when the workspace has
    no seal, or ``{}`` for a seal that cannot be read, which matches no record."""
    path = _seal_path(workspace)
    try:
        with open(path, "rb") as handle:
            data = json.loads(handle.read())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("The run record seal of %s is unreadable: every sealed record is taken as changed",
                       workspace)
        return {}
    return data if isinstance(data, dict) else {}


def _save(workspace: str, entries: dict) -> None:
    os.makedirs(seal_dir(workspace), exist_ok=True)
    write_atomic_plain_bytes(_seal_path(workspace), json.dumps(entries, sort_keys=True).encode("utf-8"))


def start_seal(workspace: str, names: Iterable[str], base: Optional[str] = None) -> None:
    """Seal ``names`` as the workspace holds them now. A record copied from the workspace
    ``base`` is trusted when ``base``'s seal trusted the same bytes. A workspace that has a
    seal already (a resumed run) keeps it."""
    with _LOCK:
        if _load(workspace) is not None:
            return
        base_entries = (_load(base) if base else None) or {}
        entries = {}
        for name in names:
            digest = _on_disk(workspace, name)
            found = base_entries.get(name)
            trusted = (digest is None or isinstance(found, dict) and found.get("trusted") is True
                       and found.get("sha256") == digest)
            entries[name] = {"sha256": digest, "trusted": trusted}
        _save(workspace, entries)


def write_sealed(workspace: str, name: str, data: bytes, trusted: Optional[bool] = True) -> None:
    """Write record ``name`` and seal its bytes. ``trusted`` None keeps the record's trust:
    an update of a record the harness did not write whole."""
    with _LOCK:
        write_atomic_plain_bytes(os.path.join(workspace, name), data, root=workspace)
        _update(workspace, name, _digest(data), trusted)


def remove_sealed(workspace: str, name: str) -> None:
    """Remove record ``name`` (a link there is removed, not followed) and seal its absence.
    Raises ``OSError`` when it cannot be removed; the seal then still holds the old digest."""
    with _LOCK:
        try:
            remove_plain(os.path.join(workspace, name), root=workspace)
        except FileNotFoundError:
            pass
        _update(workspace, name, None, True)


def _update(workspace: str, name: str, digest: Optional[str], trusted: Optional[bool]) -> None:
    entries = _load(workspace)
    if entries is None:
        return
    if trusted is None:
        old = entries.get(name)
        trusted = isinstance(old, dict) and old.get("trusted") is True
    entries[name] = {"sha256": digest, "trusted": trusted}
    _save(workspace, entries)


def matches_seal(workspace: str, name: str, data: Optional[bytes]) -> bool:
    """Whether ``data`` (None: the record is absent) is what the harness last wrote at ``name``.
    True for a workspace without a seal and for a record it does not seal."""
    entries = _load(workspace)
    if entries is None or (entries and name not in entries):
        return True
    entry = entries.get(name)
    return isinstance(entry, dict) and entry.get("sha256") == _digest(data)


def is_trusted(workspace: str, name: str) -> bool:
    """Whether record ``name`` was written by this run's harness, or came from a seed that
    trusted the same bytes. True for a workspace without a seal."""
    entries = _load(workspace)
    if entries is None:
        return True
    entry = entries.get(name)
    return isinstance(entry, dict) and entry.get("trusted") is True


def changed_records(workspace: str) -> list[str]:
    """The sealed records that differ from what the harness last wrote, by name."""
    with _LOCK:
        entries = _load(workspace)
        if entries is None:
            return []
        if not entries:
            return ["the run record seal"]
        return sorted(name for name, entry in entries.items()
                      if not isinstance(entry, dict) or entry.get("sha256") != _on_disk(workspace, name))


def seal_lock() -> threading.RLock:
    """Held by a reader across its read of a record and of the record's seal, so a harness
    write between the two does not read as a change made outside the harness."""
    return _LOCK


def keep_snapshot_seal(workspace: str) -> None:
    """Keep the seal as it is now, beside it, for a snapshot that copied the records. Kept on
    disk so a rollback in a later process (a resumed run) restores it too."""
    with _LOCK:
        entries = _load(workspace)
        if entries is not None:
            write_atomic_plain_bytes(os.path.join(seal_dir(workspace), _SNAPSHOT_SEAL_FILENAME),
                                     json.dumps(entries, sort_keys=True).encode("utf-8"))


def restore_snapshot_seal(workspace: str) -> None:
    """Put back the seal :func:`keep_snapshot_seal` kept, once its snapshot's records are
    restored. A record changed in the snapshot then still differs from its seal; a kept seal
    that cannot be read matches no record."""
    with _LOCK:
        current = _load(workspace)
        if current is None:
            return
        try:
            with open(os.path.join(seal_dir(workspace), _SNAPSHOT_SEAL_FILENAME), "rb") as handle:
                entries = json.loads(handle.read())
        except FileNotFoundError:
            logger.warning("The rollback of %s found no seal kept with its snapshot: every record "
                           "the snapshot changed is taken as changed", workspace)
            return
        except (OSError, ValueError):
            entries = None
        if not isinstance(entries, dict):
            logger.warning("The seal kept with the snapshot of %s is unreadable: every sealed record "
                           "is taken as changed", workspace)
            # Each name stays sealed with no digest: an empty seal would leave the records the
            # harness does not write again unchecked once it writes one.
            entries = dict.fromkeys(current)
        _save(workspace, entries)


def drop_snapshot_seal(workspace: str) -> None:
    """Remove the seal kept with a snapshot, with the snapshot."""
    try:
        os.remove(os.path.join(seal_dir(workspace), _SNAPSHOT_SEAL_FILENAME))
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove the seal kept with the snapshot of %s: %s", workspace, exc)


def remove_seal(workspace: str) -> None:
    """Delete the workspace's seal, with the workspace."""
    shutil.rmtree(seal_dir(workspace), ignore_errors=True)
