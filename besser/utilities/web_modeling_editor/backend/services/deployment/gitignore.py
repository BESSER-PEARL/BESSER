"""Which files of a folder its ``.gitignore`` files exclude."""

import os
import tempfile
from typing import Iterable

import pygit2


def gitignored(folder: str, paths: Iterable[str]) -> set[str]:
    """Those of ``paths`` (relative to ``folder``, ``/`` separators) the ``.gitignore`` files in ``folder`` exclude.

    libgit2 matches them, from a throwaway git directory outside ``folder``, which is only read. It differs
    from git on one form: ``!name`` in a deeper ``.gitignore`` does not re-include a file a shallower one
    excludes by a glob (``!*.ext`` does).
    """
    with tempfile.TemporaryDirectory(prefix="besser_", ignore_cleanup_errors=True) as git_dir:
        pygit2.init_repository(git_dir, bare=True)
        config = pygit2.Repository(git_dir).config
        config["core.bare"] = False
        config["core.worktree"] = os.path.realpath(folder)
        config["core.excludesFile"] = os.devnull  # the folder's rules, not this machine's own
        repo = pygit2.Repository(git_dir)
        try:
            return {path for path in paths if repo.path_is_ignored(path)}
        finally:
            repo.free()
