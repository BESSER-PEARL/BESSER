"""Whose the ``start.py`` in the folder of a web app is: the file itself says so.

People write a ``start.py`` of their own, and web apps have one only since BESSER 9.1. The one BESSER writes ends with
a line that says so and holds a digest of the lines above it. A ``start.py`` without that line is the user's: no
generation touches it. One whose digest fits is as BESSER wrote it, whichever version that was, so a newer version
replaces it also where no record says what was generated: a download of the editor, a folder recorded before 9.1.
"""

from __future__ import annotations

import hashlib
import os

from besser.generators.generated_header import without_header
from besser.utilities.three_way_merge import lf
from besser.utilities.workspace_fs import is_plain_file, open_plain

START_FILE = "start.py"
_WRITTEN_BY_BESSER = b"\n# Written by BESSER ("
# The one that development versions of 9.1 wrote before it had that line.
_DIGEST_WITHOUT_THE_LINE = "839c8e76c58c"


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:12]


def signed(content: bytes) -> bytes:
    """``content``, a ``start.py`` that BESSER writes, with its last line."""
    return b"%s%s%s). Delete this line to keep your own edits.\n" % (
        content, _WRITTEN_BY_BESSER, _digest(content).encode("ascii"))


def with_last_line_of(generated: bytes, content: bytes) -> bytes:
    """``content``, a ``start.py`` that BESSER wrote, with the last line of ``generated``, the one it writes now. The
    digest differs in each version, and a merge would take that for a change beside any edit at the end of the file."""
    above, line, _ = lf(content).rpartition(_WRITTEN_BY_BESSER)
    return above + line + generated.rpartition(_WRITTEN_BY_BESSER)[2] if line else content


def is_unchanged(content: bytes) -> bool:
    """Whether ``content`` is a ``start.py`` as some version of BESSER wrote it. Neither the header that a record adds
    nor the line endings count."""
    content = lf(without_header(content))
    above, line, _ = content.rpartition(_WRITTEN_BY_BESSER)
    return content == signed(above) if line else _digest(content) == _DIGEST_WITHOUT_THE_LINE


def is_users(folder: str) -> bool:
    """Whether the user wrote the ``start.py`` in ``folder``. A link or a folder of that name is the user's too."""
    path = os.path.join(folder, START_FILE)
    if not is_plain_file(path, root=folder):
        return os.path.lexists(path)
    with open_plain(path, "rb", root=folder) as file:
        content = file.read()
    return _WRITTEN_BY_BESSER not in lf(content) and not is_unchanged(content)
