"""``merge_trees``: a merge where each file changed on one side at most needs no pygit2."""
import importlib.util
import itertools
import sys

import pytest

from besser.utilities import three_way_merge
from besser.utilities.three_way_merge import MergeUnavailableError, merge_trees

# Each side of one file: missing, the base text, or one of two other texts.
VERSIONS = [None, b"base\n", b"one\n", b"two\n"]


def _tree(content):
    return {} if content is None else {"f.txt": content}


def _one_sided_cases():
    for base, ours, theirs in itertools.product(VERSIONS, repeat=3):
        if base == ours or base == theirs or ours == theirs:
            yield base, ours, theirs


@pytest.mark.parametrize("base, ours, theirs", list(_one_sided_cases()))
def test_without_pygit2_a_one_sided_merge_takes_the_changed_side(monkeypatch, base, ours, theirs):
    monkeypatch.setitem(sys.modules, "pygit2", None)

    merged = merge_trees(_tree(base), _tree(ours), _tree(theirs))

    expected = theirs if ours == base else ours
    assert merged.clean == _tree(expected) and merged.conflicts == {}


@pytest.mark.skipif(importlib.util.find_spec("pygit2") is None, reason="compares with pygit2's merge")
@pytest.mark.parametrize("base, ours, theirs", list(_one_sided_cases()))
def test_a_one_sided_merge_is_the_one_libgit2_makes(monkeypatch, base, ours, theirs):
    with_libgit2 = three_way_merge._changed_on_both_sides
    monkeypatch.setattr(three_way_merge, "_changed_on_both_sides", lambda *trees: with_libgit2(*trees) or ["all"])
    libgit2 = merge_trees(_tree(base), _tree(ours), _tree(theirs))
    monkeypatch.undo()

    assert merge_trees(_tree(base), _tree(ours), _tree(theirs)) == libgit2


def test_without_pygit2_files_changed_on_both_sides_are_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "pygit2", None)
    base = {"a.txt": b"a\n", "b.txt": b"b\n"}

    with pytest.raises(MergeUnavailableError) as raised:
        merge_trees(base, {"a.txt": b"mine\n", "b.txt": b"b\n"}, {"a.txt": b"model\n", "b.txt": b"new\n"})

    assert raised.value.files == ["a.txt"]


@pytest.mark.parametrize("current, merged, expected", [
    (b"a\r\nb\r\n", b"a\nx\nb\n", b"a\r\nx\r\nb\r\n"),
    (b"a\nb\n", b"a\nx\nb\n", b"a\nx\nb\n"),
    # Mixed: each line keeps its own, a changed one too; a new one follows the line above it.
    (b"a\r\nb\nc\r\nd", b"a\nb\nc\nd", b"a\r\nb\nc\r\nd"),
    (b"a\r\nb\nc\r\n", b"a\nB\nc\n", b"a\r\nB\nc\r\n"),
    (b"a\r\nb\nc\r\n", b"a\nx\nb\ny\nc\nz\n", b"a\r\nx\r\nb\ny\nc\r\nz\r\n"),
    (b"a\r\nb\nc\r\n", b"c\n", b"c\r\n"),
    (b"a\r\nb\nc", b"a\nb\nc\nd\n", b"a\r\nb\nc\nd\n"),
    (b"a\r\nb\n", b"", b""),
    # Lines equal to the ones around them, at the start and the end.
    (b"a\r\na\n", b"a\na\na\n", b"a\r\na\na\n"),
    (b"a\r\na\na\n", b"a\n", b"a\r\n"),
    # The first and the last line change, and one is added between them.
    (b"a\r\nb\nc\r\nd\n", b"A\nb\nx\nc\nD\n", b"A\r\nb\nx\nc\r\nD\n"),
])
def test_an_edited_text_keeps_its_line_endings(current, merged, expected):
    assert three_way_merge.with_endings_of(current, merged) == expected


def test_the_time_for_mixed_line_endings_is_linear(assert_scales_linearly):
    """The first and the last line change, so nothing is left out of the comparison, and most lines are equal."""
    def make(size):
        blank = b"\n" * size
        return lambda: three_way_merge.with_endings_of(b"a\n" + blank + b"b\r\n", b"A\n" + blank + b"\nB\n")

    assert_scales_linearly(make, 500, repeats=1)


def test_a_large_changed_part_keeps_its_line_endings():
    """Too large to compare: a line there takes the ending of the line it stands for, and no text is lost."""
    current = b"".join(b"line %d\n" % i if i % 7 else b"line %d\r\n" % i for i in range(1_000))
    assert three_way_merge.with_endings_of(current, current.replace(b"\r", b"").replace(b"line", b"row")) == \
        current.replace(b"line", b"row")

    longer = b"first\n" + current.replace(b"\r", b"").replace(b"line 999", b"row 999\nlast")
    assert three_way_merge.lf(three_way_merge.with_endings_of(current, longer)) == longer
