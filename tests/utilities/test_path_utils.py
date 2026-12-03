import os

import pytest

from besser.utilities.path_utils import normalize_relative_path, safe_join


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("data/files", "data/files"),
        ("data\\files\\", "data/files"),
        ("/tmp/sandbox", "tmp/sandbox"),
        ("C:\\Users\\me\\ws", "Users/me/ws"),
        ("c:/ws", "ws"),
        ("./a/./b", "a/b"),
        ("  a//b  ", "a/b"),
        ("//server/share", "server/share"),
    ],
)
def test_normalize_relative_path_returns_posix_relative_path(raw, expected):
    assert normalize_relative_path(raw) == expected


@pytest.mark.parametrize("raw", ["../escape", "a/../../b", "C:\\..\\x", "a/.."])
def test_normalize_relative_path_rejects_parent_segments(raw):
    with pytest.raises(ValueError, match=r"'\.\.'"):
        normalize_relative_path(raw)


@pytest.mark.parametrize("raw", ["", "   ", "/", "C:", "C:\\", "./.", None])
def test_normalize_relative_path_rejects_empty_result(raw):
    with pytest.raises(ValueError, match="relative path segment"):
        normalize_relative_path(raw)


@pytest.mark.parametrize("name", ["a.py", "agent_model_helper.py", "s-1_x.jsonl", "nested/dir/f.txt", "./a.py",
                                  "a/../b.py", "agent_model_...py", "\u00fcml.py"])
def test_safe_join_resolves_a_name_inside_the_base(tmp_path, name):
    path = safe_join(str(tmp_path), name)
    assert path == os.path.realpath(os.path.join(tmp_path, name))
    assert path.startswith(os.path.realpath(tmp_path) + os.sep)


@pytest.mark.parametrize("name", ["../escape.py", "a/../../escape.py", "..", ".", "", os.path.abspath(os.sep + "etc")])
def test_safe_join_refuses_a_name_that_leaves_the_base(tmp_path, name):
    with pytest.raises(ValueError, match="resolves outside"):
        safe_join(str(tmp_path / "base"), name)


def test_safe_join_refuses_a_link_that_leads_out(tmp_path):
    (tmp_path / "base").mkdir()
    try:
        os.symlink(tmp_path, tmp_path / "base" / "up")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    with pytest.raises(ValueError, match="resolves outside"):
        safe_join(str(tmp_path / "base"), "up/escape.py")


def test_a_refused_path_does_not_name_the_base_folder(tmp_path):
    """The error can reach an HTTP client, so it must not carry the server's folder."""
    with pytest.raises(ValueError) as refused:
        safe_join(str(tmp_path), "../outside.txt")
    assert str(tmp_path) not in str(refused.value)
