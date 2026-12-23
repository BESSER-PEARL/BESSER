"""Expand the model arguments of ``besser validate`` into the model files to check.

A file argument is checked as named. A directory is searched recursively, in
sorted order, for ``.json`` and ``.py`` files. Loading a ``.py`` model executes
it, so the ``.py`` files found in a directory are skipped unless the caller
allows executing them. The ``.json`` files found are sniffed first, so that the
JSON files a project folder holds besides its models (``package.json``,
``tsconfig.json``) do not fail the run.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from besser.cli.loading import STDIN

MODEL_SUFFIXES = (".json", ".py")

# Directories never searched: tools' environments, caches and installed
# packages, which hold third-party JSON and Python files, not the user's models.
# Hidden directories (".git", ".venv", ".tox", ...) are skipped too.
SKIPPED_DIRECTORIES = frozenset({"venv", "env", "node_modules", "__pycache__", "site-packages"})

# Why a file found in a directory is not checked.
# What to do about it is in the run's note, once (``besser validate``), not on every skipped file.
SKIP_PY = "a .py model is executed when loaded"
SKIP_NOT_A_MODEL = "not an editor export (no 'diagrams' or 'model' object)"
SKIP_NOT_JSON = "not a JSON file"
SKIP_OUTSIDE = "a symbolic link to a file outside the directory"
SKIP_BROKEN_LINK = "a symbolic link to nothing"
SKIP_LINKED_DIRECTORY = "a symbolic link to a directory: not followed"
SKIP_NO_MODEL = "holds no B-UML model"


@dataclass(frozen=True)
class ModelFile:
    """One model file to check."""

    # As the user can open it: the argument, or a directory argument joined with the path under it.
    path: str
    # Named on the command line rather than found in a directory.
    explicit: bool


@dataclass(frozen=True)
class SkippedFile:
    """A file found in a directory and not checked."""

    path: str
    reason: str


@dataclass
class ModelFiles:
    """What the model arguments expand to."""

    files: list[ModelFile] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    # Some argument is a directory.
    searched_directory: bool = False


def is_editor_export(data: Any) -> bool:
    """Whether ``data``, a parsed JSON document, has the shape of an editor export.

    The same shapes ``besser.cli.loading`` reads: a project (an object with
    ``diagrams``), possibly wrapped in ``{"project": ...}``, or one diagram (an
    object with ``model``).
    """
    if isinstance(data, dict) and isinstance(data.get("project"), dict):
        data = data["project"]
    return isinstance(data, dict) and (isinstance(data.get("diagrams"), dict) or isinstance(data.get("model"), dict))


def _sniff_json(path: Path) -> str | None:
    """Why the JSON file at ``path`` is not a model, or ``None`` when it looks like an editor export."""
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return SKIP_NOT_JSON
    return None if is_editor_export(data) else SKIP_NOT_A_MODEL


def _file_key(path: str) -> str:
    """What tells two paths to one file apart: its real path (standard input is itself)."""
    return path if path == STDIN else os.path.realpath(path)


def _resolves_inside(path: Path, real_root: Path) -> bool | None:
    """Whether ``path`` resolves to a path under ``real_root``; ``None`` when it does not resolve (a link loop)."""
    try:
        return path.resolve().is_relative_to(real_root)
    except (OSError, RuntimeError):  # RuntimeError: a symlink loop, before Python 3.13
        return None


def _search(argument: str, exec_py: bool, named: frozenset[str], found: ModelFiles) -> None:
    """Add the model files under the directory ``argument`` to ``found``.

    A file of ``named`` (the keys of the files named on the command line) is
    left to its own argument. Symbolic links are not followed out of the
    directory: a linked file counts only when it resolves to a file inside it,
    and a linked directory is not entered (it could lead outside, or back up
    into a loop).
    """
    root = Path(argument)
    real_root = root.resolve()
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        here = Path(directory)
        for name in sorted(subdirectories):
            if (here / name).is_symlink():
                found.skipped.append(SkippedFile((here / name).as_posix(), SKIP_LINKED_DIRECTORY))
        subdirectories[:] = sorted(
            name for name in subdirectories
            if not name.startswith(".") and name not in SKIPPED_DIRECTORIES and not (here / name).is_symlink()
        )
        for name in sorted(names):
            path = here / name
            suffix = path.suffix.lower()
            if suffix not in MODEL_SUFFIXES or _file_key(str(path)) in named:
                continue
            inside = _resolves_inside(path, real_root)
            if inside is False:
                found.skipped.append(SkippedFile(path.as_posix(), SKIP_OUTSIDE))
            elif inside is None or not path.is_file():
                found.skipped.append(SkippedFile(path.as_posix(), SKIP_BROKEN_LINK))
            elif suffix == ".py" and not exec_py:
                found.skipped.append(SkippedFile(path.as_posix(), SKIP_PY))
            elif suffix == ".json" and (reason := _sniff_json(path)):
                found.skipped.append(SkippedFile(path.as_posix(), reason))
            else:
                found.files.append(ModelFile(path.as_posix(), explicit=False))


def _unique(entries: list[Any], path: Callable[[Any], str]) -> list[Any]:
    """``entries`` without the ones whose file an earlier entry already names."""
    unique, seen = [], set()
    for entry in entries:
        key = _file_key(path(entry))
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return unique


def find_model_files(arguments: list[str] | tuple[str, ...], exec_py: bool = False) -> ModelFiles:
    """The model files ``arguments`` name, in order: each file as given, each directory searched.

    A file reached twice is checked, or listed as skipped, once. A file named
    on the command line keeps the meaning of a named file wherever it is
    named, before or after a directory holding it: it is loaded at its own
    place in the arguments, never skipped. Arguments that are neither a
    directory nor a file are kept as given, for the loader to report.
    """
    is_directory = [argument != STDIN and Path(argument).is_dir() for argument in arguments]
    named = frozenset(
        _file_key(argument) for argument, directory in zip(arguments, is_directory) if not directory
    )
    found = ModelFiles()
    for argument, directory in zip(arguments, is_directory):
        if directory:
            found.searched_directory = True
            _search(argument, exec_py, named, found)
        else:
            found.files.append(ModelFile(argument, explicit=True))
    found.files = _unique(found.files, lambda model_file: model_file.path)
    found.skipped = _unique(found.skipped, lambda skipped: skipped.path)
    return found
