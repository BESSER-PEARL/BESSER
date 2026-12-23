"""Writing the files of the user's project."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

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
