"""Filesystem path helpers shared by generators and backend services."""

import os
import re

_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def safe_join(base_dir: str, name: str) -> str:
    """``name`` joined to ``base_dir`` and resolved; ``ValueError`` if it is not inside ``base_dir``.

    Links are resolved on both sides, so a name, or a link at it, that leads out of
    ``base_dir`` is refused. The resolved path is checked with a prefix test, the
    form CodeQL recognises as a path-injection guard.
    """
    real_base = os.path.realpath(base_dir)
    full_path = os.path.realpath(os.path.join(real_base, name))
    # A filesystem root (``/``, ``C:\``) already ends with the separator.
    if not full_path.startswith(real_base.rstrip(os.sep) + os.sep):
        # The base folder is a server path: it stays out of the message, which can reach a client.
        raise ValueError(f"Invalid path: {name!r} resolves outside its folder")
    return full_path


def normalize_relative_path(path: str) -> str:
    """Normalize a user-supplied path into a POSIX path relative to some base directory.

    Backslashes are converted to ``/``, a leading drive letter (``C:``) and
    leading slashes are stripped, and empty or ``.`` segments are dropped.

    Args:
        path (str): The path to normalize (absolute or relative, POSIX or Windows style).

    Returns:
        str: A non-empty POSIX relative path such as ``"data/files"``.

    Raises:
        ValueError: If the normalized path is empty or contains a ``..`` segment
            (which could escape the base directory).
    """
    candidate = (path or "").strip().replace("\\", "/")
    candidate = _DRIVE_PREFIX.sub("", candidate, count=1).lstrip("/")
    parts = [part for part in candidate.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"Path {path!r} must not contain '..' segments.")
    if not parts:
        raise ValueError(f"Path {path!r} does not contain any relative path segment.")
    return "/".join(parts)


def is_repo_json_path(value: str) -> bool:
    """A relative ``.json`` path inside a repository, without ``.`` or ``..`` segments."""
    return (
        value.endswith(".json") and not value.startswith("/") and "\\" not in value
        and not any(part in ("", ".", "..") for part in value.split("/"))
    )
