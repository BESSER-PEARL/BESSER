"""Writing the files of the user's project."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import sqlite3
import stat
import tempfile
import time
from pathlib import Path
from typing import Iterator

from besser.utilities.workspace_fs import write_atomic_plain_bytes


def write_file(path: str | Path, content: str | bytes) -> None:
    """Write ``content`` (a text as UTF-8, its line endings as they are) to ``path`` in one step: when it cannot be
    written whole, as on a full disk, a file that is there stays as it was. A link is followed, and the
    permissions of the file are kept.

    Raises:
        OSError: The file cannot be written.
    """
    target = os.path.realpath(path)
    if os.path.exists(target):
        if not os.access(target, os.W_OK):  # replacing it would only need the folder to be writable
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        mode = stat.S_IMODE(os.stat(target).st_mode)
    else:
        umask = os.umask(0o077)
        os.umask(umask)
        mode = 0o666 & ~umask
    write_atomic_plain_bytes(target, content.encode("utf-8") if isinstance(content, str) else content, mode=mode)


# How long a command waits for another one that works on the same file or folder.
_LOCK_SECONDS = 60
# Python answers Ctrl-C only between two attempts.
_LOCK_ATTEMPT_SECONDS = 0.5


class LockError(Exception):
    """The file or folder could not be locked; nothing was done."""


@contextlib.contextmanager
def locked(path: str | Path) -> Iterator[None]:
    """Hold the lock of ``path``, a file or folder that may not exist yet: one ``besser`` process or thread at a time.

    The lock is that of an empty SQLite database in the temporary folder: it works alike on every system, the
    system releases it when the process dies, and nothing is written in the project. Processes with different
    temporary folders do not see each other's.

    Raises:
        LockError: Another process held it for ``_LOCK_SECONDS``, or the temporary folder cannot be written.
    """
    # Per user, as another user could not open the file.
    key = "\0".join((os.path.expanduser("~"), os.path.normcase(os.path.realpath(path))))
    name = f"besser_lock_{hashlib.sha256(key.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}"
    deadline = time.monotonic() + _LOCK_SECONDS
    connection = None
    try:
        connection = sqlite3.connect(os.path.join(tempfile.gettempdir(), name), timeout=_LOCK_ATTEMPT_SECONDS,
                                     isolation_level=None)
        while True:
            try:
                connection.execute("BEGIN EXCLUSIVE")
                break
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                if time.monotonic() >= deadline:
                    raise LockError(f"another besser command has been working on {path} for {_LOCK_SECONDS} s: run "
                                    "this one again when it has finished") from None
    except sqlite3.Error as exc:
        raise LockError(f"cannot lock {path} with a file in {tempfile.gettempdir()}: {exc}") from exc
    finally:
        if connection is not None and not connection.in_transaction:
            connection.close()
    try:
        yield
    finally:
        connection.close()
