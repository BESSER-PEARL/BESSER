"""Three-way merge of file trees, for regenerating output that someone has edited.

A merge where, for every file, a side is unchanged needs nothing more. A real merge
(both sides changed one file) runs on libgit2 through ``pygit2``, an optional dependency
(``besser[regen]``, also in ``besser[agents]``); without it, it raises :class:`MergeUnavailableError`.
"""

from __future__ import annotations

import difflib
import tempfile
from typing import NamedTuple

from besser.utilities.unused_imports import with_names_of
from besser.utilities.workspace_fs import is_text


class TreeMerge(NamedTuple):
    """A merge of ``{path: content}`` trees."""

    clean: dict[str, bytes]
    #: Path -> the file with conflict markers. ``None`` when markers cannot show the
    #: conflict: one side deleted the file, or a side is not UTF-8 text.
    conflicts: dict[str, bytes | None]


class MergeUnavailableError(RuntimeError):
    """Some files changed on both sides, and merging them needs ``pygit2``, which is not installed."""

    def __init__(self, files: list[str]):
        super().__init__(f"merging {', '.join(files)} needs pygit2, which is not installed")
        #: The files changed on both sides, sorted.
        self.files = files


def _load_pygit2():
    """``pygit2``, or ``None`` when it is not installed. Loaded by the first merge: the ``besser`` command imports
    this module on every run, and hardly any of them merges."""
    try:
        import pygit2
    except ImportError:
        return None
    return pygit2


def merge_available() -> bool:
    """Whether ``pygit2`` is installed."""
    return _load_pygit2() is not None


def merge_trees(base: dict[str, bytes], ours: dict[str, bytes], theirs: dict[str, bytes],
                prefer_ours: bool = False) -> TreeMerge:
    """Merge three ``{path: content}`` trees; ``prefer_ours`` takes our lines where both sides changed the same ones.

    Renames are not guessed: libgit2 misses a class rename once the file was
    edited, and a guess could pair a removed class's file with an added one.
    A caller that knows a file moved passes it under its new path in ``base``
    and ``ours``.

    Raises:
        MergeUnavailableError: A file changed on both sides and ``pygit2`` is not installed.
    """
    both_changed = _changed_on_both_sides(base, ours, theirs)
    if not both_changed:
        return TreeMerge(_one_sided_merge(base, ours, theirs), {})
    pygit2 = _load_pygit2()
    if pygit2 is None:
        raise MergeUnavailableError(both_changed)
    # TemporaryDirectory, as libgit2's objects are read-only: on Windows rmtree cannot remove them.
    with tempfile.TemporaryDirectory(prefix="besser_merge_", ignore_cleanup_errors=True) as work:
        repo = pygit2.init_repository(work, bare=True)

        def tree(files: dict[str, bytes]):
            index = pygit2.Index()
            for path, content in files.items():
                index.add(pygit2.IndexEntry(path, repo.create_blob(content), pygit2.enums.FileMode.BLOB))
            return index.write_tree(repo)

        favor = pygit2.enums.MergeFavor.OURS if prefer_ours else pygit2.enums.MergeFavor.NORMAL
        index = repo.merge_trees(tree(base), tree(ours), tree(theirs), favor=favor, flags=pygit2.enums.MergeFlag(0))
        conflicts = {}
        for ancestor, mine, their in index.conflicts or ():
            path = (mine or their or ancestor).path
            conflicts[path] = _with_markers(repo, ancestor, mine, their) if mine and their else None
        merged = TreeMerge({e.path: repo[e.id].data for e in index if e.path not in conflicts}, conflicts)
        for path in both_changed:
            if path.endswith(".py") and path in merged.clean and path in base and path in ours:
                merged.clean[path] = _with_imports_in_use(merged.clean[path], ours[path], base[path])
        repo.free()
        return merged


def _with_imports_in_use(merged: bytes, ours: bytes, base: bytes) -> bytes:
    """``merged`` with the imports of ``base`` that the other side dropped and our edit uses."""
    try:
        return with_names_of(*(content.decode("utf-8") for content in (merged, ours, base))).encode("utf-8")
    except UnicodeDecodeError:
        return merged


def _changed_on_both_sides(base: dict[str, bytes], ours: dict[str, bytes], theirs: dict[str, bytes]) -> list[str]:
    """The paths where neither side is the base and the sides differ (a missing file is ``None``)."""
    return sorted(path for path in set(base) | set(ours) | set(theirs)
                  if base.get(path) != ours.get(path) != theirs.get(path) != base.get(path))


def _one_sided_merge(base: dict[str, bytes], ours: dict[str, bytes], theirs: dict[str, bytes]) -> dict[str, bytes]:
    """The merge when every path changed on one side at most: the changed side, a deletion included."""
    merged = {}
    for path in set(base) | set(ours) | set(theirs):
        content = theirs.get(path) if ours.get(path) == base.get(path) else ours.get(path)
        if content is not None:
            merged[path] = content
    return merged


def _with_markers(repo, ancestor, ours, theirs) -> bytes | None:
    # Checked here because libgit2 looks for NUL in the first 8000 bytes only, and pygit2 reads
    # the result as a C string: a later NUL would silently cut the file short.
    if not all(is_text(repo[side.id].data) for side in (ancestor, ours, theirs) if side):
        return None
    return repo.merge_file_from_index(ancestor, ours, theirs).contents.encode("utf-8")


def lf(content: bytes) -> bytes:
    """``content`` with LF line endings: on Windows a generator writes CRLF, and an editor may convert."""
    return content.replace(b"\r\n", b"\n")


def same_text(a: bytes | None, b: bytes | None) -> bool:
    """The same text, line endings aside."""
    return a is not None and b is not None and lf(a) == lf(b)


#: Most pairs of lines (old times new) that ``with_endings_of`` compares: difflib takes cubic time when many lines
#: are equal, 0.2 s at this size.
_MAX_DIFF_PAIRS = 100_000


def with_endings_of(current: bytes, merged: bytes) -> bytes:
    """``merged`` (LF) with the line endings of ``current``. When those are mixed, each line keeps its own and a
    new one takes that of the line above it. A changed part too large to compare is matched line by line."""
    crlf = current.count(b"\r\n")
    if not crlf:
        return merged
    if crlf == current.count(b"\n"):
        return merged.replace(b"\n", b"\r\n")
    old, (*new, last) = current.split(b"\n")[:-1], merged.split(b"\n")
    cr = [b"\r" if line.endswith(b"\r") else b"" for line in old]
    old = [line.removesuffix(b"\r") for line in old]
    # What both texts start and end with is not compared: an edit then costs what it changes, not what the file holds.
    shorter = min(len(old), len(new))
    head = next((i for i in range(shorter) if old[i] != new[i]), shorter)
    tail = next((i for i in range(shorter - head) if old[-1 - i] != new[-1 - i]), shorter - head)
    old_tail, new_tail = len(old) - tail, len(new) - tail
    if (old_tail - head) * (new_tail - head) <= _MAX_DIFF_PAIRS:
        middle = [tuple(head + i for i in spans) for _, *spans in difflib.SequenceMatcher(
            None, old[head:old_tail], new[head:new_tail], autojunk=False).get_opcodes()]
    else:
        middle = [(head, old_tail, head, new_tail)]
    lines, ending = [], cr[0]
    for start, end, new_start, new_end in [(0, head, 0, head), *middle, (old_tail, len(old), new_tail, len(new))]:
        for number, line in enumerate(new[new_start:new_end], start):
            ending = cr[number] if number < end else ending
            lines.append(line + ending)
    return b"\n".join([*lines, last])
