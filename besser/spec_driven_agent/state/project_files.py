"""The project's own files in folders a build writes to.

``dist``, ``build`` and ``target`` are left out of a delivery by name, as is what MSBuild
writes to ``bin`` and ``obj``. A source file can lie there too (``internal/build/version.go``),
and only its origin tells it from output: a write tool or a heredoc wrote it, or it
came with the repository or the previous app. Those paths are recorded in the workspace, so
packaging, a push and the seed of an edit, which run at different times and in different
processes, keep the same files.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import threading
from typing import Iterable, Iterator, Optional

from besser.spec_driven_agent.pipeline.constants import (
    _RECIPE_EXCLUDED_DIRS,
    BUILD_OUTPUT_DIRS,
    MSBUILD_OUTPUT_DIRS,
    MSBUILD_PROJECT_SUFFIXES,
    is_excluded_output_file,
)
from besser.utilities.workspace_fs import (
    is_plain_file,
    is_plain_relpath,
    read_plain_text,
    walk_plain,
    write_atomic_plain,
)

logger = logging.getLogger(__name__)

PROJECT_FILES_FILENAME = ".besser_project_files.json"
# Never delivered, wherever they lie.
_NEVER_KEPT_DIRS = _RECIPE_EXCLUDED_DIRS - BUILD_OUTPUT_DIRS
_LOCK = threading.Lock()  # the run's tools can run in parallel threads
_HEREDOC = re.compile(r"""<<-?\s*(["']?)(\w+)\1""")
_CD = re.compile(r"""^\s*cd\s+(["']?)([^\s"']+)\1\s*$""")
# ``> file``, ``>> file`` and ``tee file``.
_WRITTEN_TO = re.compile(r"""(?:(?<![0-9&=<-])>{1,2}|\btee\s+(?:-a\s+)?)\s*(["']?)([^\s"'|;&<>()]+)\1""")


def msbuild_output(dirs: Iterable[str], names: Iterable[str]) -> set[str]:
    """Those of a folder's ``dirs`` MSBuild writes to: ``bin`` and ``obj`` beside a project file."""
    found = MSBUILD_OUTPUT_DIRS.intersection(dirs)
    return found if found and any(name.endswith(MSBUILD_PROJECT_SUFFIXES) for name in names) else set()


def _in_output_folder(workspace: str, rel: str) -> bool:
    return _is_pruned(workspace, rel.split("/")[:-1], BUILD_OUTPUT_DIRS)


def _can_be_kept(rel: str) -> bool:
    *folders, name = rel.split("/")
    return not (_NEVER_KEPT_DIRS.intersection(folders) or name.startswith(".besser_") or is_excluded_output_file(name))


def recorded_files(workspace: str) -> set[str]:
    """The recorded paths, those deleted since included."""
    text = read_plain_text(os.path.join(workspace, PROJECT_FILES_FILENAME), root=workspace)
    if text is None:
        return set()
    try:
        paths = json.loads(text)
    except ValueError:
        logger.warning("The record of the project's files in build folders cannot be read: %s", workspace)
        return set()
    return {rel for rel in paths if is_plain_relpath(rel) and _can_be_kept(rel)} if isinstance(paths, list) else set()


def record_project_files(workspace: str, paths: Optional[Iterable[str]] = None) -> None:
    """Record those of ``paths`` that lie in a build's output folder as the project's own;
    without ``paths``, every file there now: nothing was built yet in a tree just unpacked or seeded."""
    if paths is None:
        paths = [os.path.relpath(os.path.join(folder, name), workspace).replace(os.sep, "/")
                 for folder, names in _output_folders(workspace) for name in names]
    found = {rel for rel in paths if is_plain_relpath(rel) and _can_be_kept(rel)
             and is_plain_file(os.path.join(workspace, *rel.split("/")), root=workspace)
             and _in_output_folder(workspace, rel)}
    if not found:
        return
    with _LOCK:
        known = recorded_files(workspace)
        if found - known:
            write_atomic_plain(os.path.join(workspace, PROJECT_FILES_FILENAME),
                               json.dumps(sorted(known | found)), root=workspace)


def _output_folders(workspace: str, msbuild_only: bool = False) -> Iterable[tuple[str, list[str]]]:
    """``(folder, file names)`` of each folder in or below a build's output folder."""
    inside: set[str] = set()
    for folder, dirs, names in walk_plain(workspace):
        dirs[:] = [d for d in dirs if d not in _NEVER_KEPT_DIRS and not d.startswith(".besser_")
                   and not (msbuild_only and d in BUILD_OUTPUT_DIRS)]
        if folder in inside:
            yield folder, names
            inside.update(os.path.join(folder, d) for d in dirs)
        else:
            inside.update(os.path.join(folder, d) for d in
                          BUILD_OUTPUT_DIRS.intersection(dirs) | msbuild_output(dirs, names))


def kept_files(workspace: str) -> list[str]:
    """The project's own files in the build output folders of ``workspace``.

    Where a recorded file is gone, the files of its kind beside it count too: a repository that
    tracks its ``dist`` gets the renamed bundles of a new build with the page that loads them."""
    kinds: dict[str, set[str]] = {}
    recorded = recorded_files(workspace)
    for rel in recorded:
        gone = not os.path.exists(os.path.join(workspace, *rel.split("/")))
        kinds.setdefault(posixpath.dirname(rel), set()).update([posixpath.splitext(rel)[1]] if gone else ())
    found = []
    for folder, suffixes in kinds.items():
        path = os.path.join(workspace, *folder.split("/"))
        for name in os.listdir(path) if os.path.isdir(path) else ():
            rel = f"{folder}/{name}"
            suffix = posixpath.splitext(name)[1]
            if ((rel in recorded or suffix and suffix in suffixes) and _can_be_kept(rel)
                    and is_plain_file(os.path.join(path, name), root=workspace)):
                found.append(rel)
    return sorted(found)


def walk_project(top: str, skipped: Iterable[str], workspace: Optional[str] = None) -> Iterator[
        tuple[str, list[str], list[str]]]:
    """``walk_plain(top)`` without the folders named in ``skipped`` and MSBuild's output, then the
    folders in those that hold the project's own files, with these files alone."""
    skipped = frozenset(skipped)
    for folder, dirs, names in walk_plain(top):
        output = skipped | msbuild_output(dirs, names)
        dirs[:] = [d for d in dirs if d not in output]
        yield folder, dirs, names
    workspace = workspace or top
    below = os.path.join(top, "")
    own: dict[str, list[str]] = {}
    for rel in kept_files(workspace):
        path = os.path.join(workspace, *rel.split("/"))
        if path.startswith(below) and _is_pruned(top, path[len(below):].split(os.sep)[:-1], skipped):
            own.setdefault(os.path.dirname(path), []).append(os.path.basename(path))
    for folder, names in own.items():
        yield folder, [], names


def _is_pruned(folder: str, parts: list[str], skipped: frozenset[str]) -> bool:
    """Whether the walk above left out one of the nested folders ``parts`` of ``folder``."""
    for part in parts:
        if part in skipped or part in MSBUILD_OUTPUT_DIRS and msbuild_output([part], os.listdir(folder)):
            return True
        folder = os.path.join(folder, part)
    return False


def msbuild_files(workspace: str) -> list[str]:
    """What MSBuild wrote to ``bin`` and ``obj``; the name lists cannot leave it out, as ``bin`` often holds source."""
    kept = set(kept_files(workspace))
    return [rel for folder, names in _output_folders(workspace, msbuild_only=True) for name in names
            if (rel := os.path.relpath(os.path.join(folder, name), workspace).replace(os.sep, "/")) not in kept]


def shell_written_paths(command: str, working_dir: str = "") -> set[str]:
    """Workspace-relative paths a shell command writes given text to: ``cat > a/b.go <<EOF``.
    What any other command prints to a file can be a build's output (``esbuild a.ts > dist/a.js``)."""
    start = cwd = posixpath.normpath(working_dir.replace("\\", "/") or ".")
    found = set()
    end_of_text = None
    for line in command.splitlines():
        if end_of_text is not None:
            if line.strip() == end_of_text:
                end_of_text = None
            continue
        for part in re.split(r"&&|\|\||;", line):
            if moved := _CD.match(part):
                cwd = posixpath.normpath(posixpath.join(cwd, moved[2]))
            if not (text := _HEREDOC.search(part)):
                continue
            end_of_text = text[2]
            if all(stage.split()[:1] in (["cat"], ["tee"]) for stage in part.split("|")):
                for _quote, path in _WRITTEN_TO.findall(part):
                    found |= {posixpath.normpath(posixpath.join(folder, path)) for folder in (cwd, start)}
    return found
