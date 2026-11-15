"""Link-free traversal, reads and writes of run workspaces.

The workspace is written by model-authored commands, but the harness reads it
unsandboxed: a planted ``leak.txt -> /proc/self/environ`` read by a walk, a
snapshot copy or a prompt section puts the worker's keys in front of the
model, and a write to a planted ``.besser_trace.jsonl -> <outside file>``
lands outside the run. Only regular files and real directories are visited,
read or copied; symlinks, devices, sockets and FIFOs are skipped, and a write
replaces a link rather than following it.
"""

import errno
import os
import posixpath
import shutil
import stat
import tempfile
from typing import Iterable, Iterator

# An NTFS junction: a directory to os.lstat and os.path.islink, though it leads elsewhere like a link.
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003


def is_link(path: str) -> bool:
    """True for a symlink or an NTFS junction, without following it."""
    try:
        info = os.lstat(path)
    except (OSError, ValueError):
        return False
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT


def is_plain_entry(path: str) -> bool:
    """True for a regular file or a real directory, without following links."""
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) and not is_link(path)


def _refuse_link_parents(path: str, root: "str | None") -> str:
    """``path`` made absolute; ``OSError`` when it is outside ``root`` or a
    directory between ``root`` and it is a link."""
    path = os.path.abspath(path)
    if root is not None:
        root = os.path.abspath(root)
        try:
            rel = os.path.relpath(path, root)
        except ValueError:  # another drive
            raise PermissionError(f"outside the workspace: {path}") from None
        if rel == os.pardir or rel.startswith(os.pardir + os.sep):
            raise PermissionError(f"outside the workspace: {path}")
        current = root
        for part in rel.split(os.sep)[:-1]:
            current = os.path.join(current, part)
            if is_link(current):
                raise PermissionError(f"reached through a link: {path}")
    return path


def _refuse_unless_plain_file(path: str, root: "str | None") -> None:
    """Raise ``OSError`` unless ``path`` is a regular file reached without a
    link: the file itself, and every directory between ``root`` and it."""
    path = _refuse_link_parents(path, root)
    if not stat.S_ISREG(os.lstat(path).st_mode):  # FileNotFoundError when absent
        raise PermissionError(f"not a regular file (link or special): {path}")


def is_plain_file(path, root: "str | None" = None) -> bool:
    """``os.path.isfile`` that is False for anything :func:`open_plain` refuses."""
    try:
        _refuse_unless_plain_file(os.fspath(path), None if root is None else os.fspath(root))
        return True
    except (OSError, ValueError):  # ValueError: a NUL byte in the path
        return False


def open_plain(path, mode: str = "r", *, root: "str | None" = None, **kwargs):
    """``open()`` for a workspace file that refuses a link or special file.

    Raises ``OSError`` (``PermissionError``) instead of following it, so call
    sites that already treat an unreadable file as absent keep working.
    """
    _refuse_unless_plain_file(os.fspath(path), None if root is None else os.fspath(root))
    return open(path, mode, **kwargs)


def read_plain_text(path, root: "str | None" = None, **kwargs) -> "str | None":
    """The file's text, or ``None`` when it is absent, a link, special, or
    undecodable. ``kwargs`` go to ``open`` (encoding defaults to utf-8)."""
    kwargs.setdefault("encoding", "utf-8")
    try:
        with open_plain(path, "r", root=root, **kwargs) as handle:
            return handle.read()
    except (OSError, UnicodeError):
        return None


def open_plain_write(path, mode: str = "w", *, root: "str | None" = None, **kwargs):
    """``open(path, mode)`` for writing (``w``/``a``/``x``, text or binary)
    that never writes through a link.

    A link planted at ``path`` is removed and a real file created in its
    place; a directory or special file there, a link parent or a path outside
    ``root`` raises ``OSError``. ``O_NOFOLLOW`` closes the check/open race
    where the platform has it.
    """
    path = _refuse_link_parents(os.fspath(path), None if root is None else os.fspath(root))
    try:
        existing = os.lstat(path).st_mode
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing):
        if not stat.S_ISLNK(existing):
            raise PermissionError(f"not a regular file: {path}")
        os.unlink(path)
    flags = (os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_BINARY", 0))  # newlines stay Python's job
    if "a" in mode:
        flags |= os.O_APPEND
    elif "x" in mode:
        flags |= os.O_EXCL
    else:
        flags |= os.O_TRUNC
    fd = os.open(path, flags, 0o666)
    try:
        return os.fdopen(fd, mode.replace("x", "w"), **kwargs)
    except Exception:
        os.close(fd)
        raise


def write_atomic_plain_bytes(path, content: bytes, *, root: "str | None" = None,
                             mode: "int | None" = None) -> None:
    """Replace ``path`` with ``content`` via a fresh temp file and a rename.

    ``mkstemp`` creates the temp file with ``O_EXCL``, and the rename replaces a
    link at ``path`` rather than writing through it. ``mode`` sets the new file's
    permissions (the temp file's are 0600).
    """
    path = _refuse_link_parents(os.fspath(path), None if root is None else os.fspath(root))
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".besser_tmp_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def is_plain_relpath(rel: str) -> bool:
    """A plain workspace-relative path (no ``..``, ``\\``, drive, root or NUL)."""
    return (isinstance(rel, str) and rel == posixpath.normpath(rel) and not rel.startswith(("/", "../"))
            and not any(c in rel for c in ("\\", ":", "\x00")))


def is_text(content: bytes) -> bool:
    """UTF-8 without NUL bytes."""
    if b"\x00" in content:
        return False
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def write_atomic_plain(path, text: str, *, root: "str | None" = None,
                       encoding: str = "utf-8", newline: "str | None" = None) -> None:
    """:func:`write_atomic_plain_bytes` for text. ``newline`` is ``open``'s:
    ``""`` writes the line endings of ``text`` unchanged."""
    if newline != "":
        text = text.replace("\n", newline or os.linesep)
    write_atomic_plain_bytes(path, text.encode(encoding), root=root)


def walk_plain(top: str) -> Iterator[tuple[str, list[str], list[str]]]:
    """``os.walk(top)`` without links or special files.

    ``dirs`` is os.walk's own list, so in-place pruning (``dirs[:] = ...``)
    still steers the walk.
    """
    for root, dirs, files in os.walk(top):
        dirs[:] = [d for d in dirs if is_plain_entry(os.path.join(root, d))]
        yield root, dirs, [f for f in files if is_plain_entry(os.path.join(root, f))]


def _lstat_mode_at(name: str, dir_fd: int) -> int:
    """The mode of ``name`` in the folder open as ``dir_fd``, without following a link; 0 when absent."""
    try:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
    except OSError:
        return 0


def _open_dir_nofollow(path: str, dir_fd: "int | None" = None) -> int:
    """Open the real folder ``path`` (relative to ``dir_fd``); ``OSError`` for a link or anything else."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)


def _make_dir_at(name: str, dir_fd: int, exist_ok: bool) -> int:
    """Create the folder ``name`` in the folder open as ``dir_fd`` (keeping an
    existing real folder when ``exist_ok``) and return it open."""
    try:
        os.mkdir(name, dir_fd=dir_fd)
    except FileExistsError:
        if not exist_ok:
            raise
    return _open_dir_nofollow(name, dir_fd)


def _copy_plain_file_at(name: str, src_dir_fd: int, dst_name: str, dst_dir_fd: int) -> None:
    """Copy the regular file ``name`` of the folder open as ``src_dir_fd`` to
    ``dst_name`` in the folder open as ``dst_dir_fd``, with its mode and times
    as ``shutil.copy2`` keeps them. Anything else is skipped, including a link
    swapped in after the check. Whatever is at ``dst_name`` is replaced, never
    written through: a link or a hard link to an outside file is unlinked."""
    if not stat.S_ISREG(_lstat_mode_at(name, src_dir_fd)):
        return
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # O_NOFOLLOW met a link
            return
        raise
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return
        try:
            os.unlink(dst_name, dir_fd=dst_dir_fd)
        except FileNotFoundError:
            pass
        # O_EXCL: an entry planted again after the unlink fails the copy, unwritten.
        out = os.open(dst_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dst_dir_fd)
        with os.fdopen(out, "wb") as target:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fchmod(out, stat.S_IMODE(info.st_mode))
            os.utime(out, ns=(info.st_atime_ns, info.st_mtime_ns))


def copy_plain_file(src: str, dst: str) -> None:
    """``shutil.copy2(src, dst)`` for a file of a workspace the run's shell can
    write: only a regular file is copied (anything else, or nothing, at ``src``
    is skipped), never what a link points at, and a link at ``dst`` is replaced
    rather than written through. The folders holding ``src`` and ``dst`` are
    opened by path, links included, so the shell must not be able to replace
    them: a run's own root is fine, a folder inside it is not.
    """
    if not hasattr(os, "fwalk"):
        # Windows (development only) has no dir_fd: checked, then copied by path.
        if is_plain_entry(src) and os.path.isfile(src):
            shutil.copy2(src, dst)
        return
    src_dir = os.open(os.path.dirname(src) or os.curdir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        dst_dir = os.open(os.path.dirname(dst) or os.curdir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            _copy_plain_file_at(os.path.basename(src), src_dir, os.path.basename(dst), dst_dir)
        finally:
            os.close(dst_dir)
    finally:
        os.close(src_dir)


def copytree_plain(src: str, dst: str, ignore_patterns: Iterable[str] = (),
                   dirs_exist_ok: bool = False) -> None:
    """``shutil.copytree`` that drops every non-plain entry instead of copying
    what a link points at. ``ignore_patterns`` are base-name globs.

    Where ``os.fwalk`` exists (Linux, the production host) this also holds
    while either tree changes during the copy: folders and files are opened
    relative to their parent's descriptor and checked after the open, so a link
    swapped into ``src`` at any depth is dropped, and one planted under ``dst``
    is replaced (a file) or refused (a folder) rather than written through.
    A link at ``dst`` is refused too; the folders above ``src`` and ``dst`` are
    opened as given. Failed copies raise ``shutil.Error`` at the end, as
    ``shutil.copytree`` does.
    """
    by_pattern = shutil.ignore_patterns(*ignore_patterns)
    if not hasattr(os, "fwalk"):
        # Windows (development only) has no fwalk or dir_fd: each entry is checked
        # before shutil copies it by path, so a link swapped in between, or one
        # planted in the destination, is followed.
        def _ignore(directory: str, names: list[str]) -> set[str]:
            ignored = set(by_pattern(directory, names))
            ignored.update(n for n in names if not is_plain_entry(os.path.join(directory, n)))
            return ignored

        shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=dirs_exist_ok)
        return

    errors: list[tuple[str, str, str]] = []
    os.lstat(src)  # FileNotFoundError before dst is created, as shutil.copytree
    os.makedirs(dst, exist_ok=dirs_exist_ok)
    # The open destination folders from dst down to the one being copied into.
    targets = [_open_dir_nofollow(dst)]
    try:
        # fwalk enters a folder only when the folder it opened is the one lstat
        # saw, top-down and depth-first: the ancestors of a folder are the
        # folders entered before it that are still open.
        for folder, dirs, files, folder_fd in os.fwalk(
                src, onerror=lambda exc: errors.append((exc.filename, dst, str(exc)))):
            rel = os.path.relpath(folder, src)
            target = os.path.join(dst, rel)
            if rel != os.curdir:
                depth = rel.count(os.sep) + 1
                while len(targets) > depth:
                    os.close(targets.pop())
                try:
                    targets.append(_make_dir_at(os.path.basename(folder), targets[-1], dirs_exist_ok))
                except OSError as exc:
                    errors.append((folder, target, str(exc)))
                    dirs[:] = []
                    continue
            ignored = by_pattern(folder, dirs + files)
            dirs[:] = [d for d in dirs if d not in ignored and stat.S_ISDIR(_lstat_mode_at(d, folder_fd))]
            for name in files:
                if name in ignored:
                    continue
                try:
                    _copy_plain_file_at(name, folder_fd, name, targets[-1])
                except OSError as exc:
                    errors.append((os.path.join(folder, name), os.path.join(target, name), str(exc)))
    finally:
        for fd in targets:
            os.close(fd)
    if errors:
        raise shutil.Error(errors)
