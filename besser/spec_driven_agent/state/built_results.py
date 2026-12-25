"""The finished files of a run: those the app opens in its build folders, and ``deliverables/``.

``dist``, ``build`` and ``target`` hold throwaway output, so nothing delivers them. A file
the app's own code serves or opens there (an installer behind a download route) is
delivered all the same, or the delivered route points at nothing. So is the project's own
source there (``state/project_files.py``), as in any other folder. What counts as opening
is a string literal of an app source file that ends in the file's name: not a comment, a
URL, a package import, a build script or a web page's own assets, which its build writes.

``deliverables/`` is an ordinary folder the agent is told to use. It is delivered, its archives
included, once the private-data check passed it.

A file that is absent, too large or holds private data is ``missing``: the run says so
(``not delivered:``). A built file only a README names is ``left_out``: the run mentions it,
unless a delivered file has the same contents.

Worked out from the files alone, so packaging, a push and the seed of an edit agree, also
once the other built files are removed.
"""

from __future__ import annotations

import codecs
import functools
import gzip
import hashlib
import io
import mimetypes
import os
import posixpath
import re
import zipfile
from dataclasses import dataclass

from pygments.token import Comment, String, Text

from besser.spec_driven_agent.pipeline.constants import (
    _RECIPE_EXCLUDED_DIRS,
    BUILD_OUTPUT_DIRS,
    DELIVERABLES_DIR,
    is_excluded_output_file,
)
from besser.spec_driven_agent.planning.code_text import _lexer_for
from besser.spec_driven_agent.state.project_files import kept_files, msbuild_files
from besser.spec_driven_agent.validation.issues import NOT_DELIVERED
from besser.utilities.secret_redaction import redact_text
from besser.utilities.workspace_fs import copy_plain_file, open_plain, remove_plain, walk_plain

# All of them together: a run's download must still unpack within the cap a later edit applies (500 MB).
MAX_RESULTS_BYTES = 250 * 1024 * 1024
# Bytes the private-data check reads of one file, members included; past it the file is refused.
MAX_SCANNED_BYTES = 24 * 1024 * 1024
# A source file larger than this is data.
_MAX_SOURCE_BYTES = 1_000_000

_FOLDERS = "|".join(sorted(BUILD_OUTPUT_DIRS))
# The cheap test before a file is lexed: a build folder as a whole path segment.
_NAMES_A_BUILD_FOLDER = re.compile(rf"[\"'`/\\](?:{_FOLDERS})[\"'`/\\]")
_BUILD_SCRIPT = re.compile(r"(?:^|/)(?:(?:scripts?|ci|tests?|__tests__)/|(?:build|setup|gulpfile|gruntfile)[._-])"
                           r"|\.config\.\w+$", re.I)
# What stands between two literals of one path: ``"dist", "app.bin"``, ``Path("dist") / "app.bin"``.
_PATH_JOINT = re.compile(r"\s*\)?\s*[,/+]\s*")

# Code a literal follows when nothing stands before it: a leading slash is then an address.
_STARTS_A_VALUE = re.compile(r"(?:^|[=(,\[{:>])\s*$")

_PRIVATE_NAME = re.compile(r"\.env(?:\.(?!(?:example|sample|template|dist)$).*)?$"
                           r"|\.(?:jks|keystore|bks|p12|pfx|key|ppk|pepk|db3?|sqlite3?)(?:[-.](?:wal|shm|journal|bak))?$")
# SQLite, its write-ahead log, Java key stores.
_PRIVATE_HEADS = (b"SQLite format 3\0", b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83", b"\xfe\xed\xfe\xed", b"\xce\xce\xce\xce")
# A PKCS#12 store (version 3) or a private key (version 0) in DER.
_DER_KEY = re.compile(rb"\x30(?:\x80|\x81.|\x82..|\x83...)\x02\x01[\x00\x03]", re.S)
_GZIP = b"\x1f\x8b"
# Archives the check does not look into: one in a zip, 7z, rar, xz, bzip2, zstd; and a tar by its magic.
_ARCHIVE_HEADS = (b"PK\x03\x04", b"PK\x05\x06", b"7z\xbc\xaf", b"Rar!", b"\xfd7zXZ", b"BZh", b"\x28\xb5\x2f\xfd")


PRIVATE_REASON = "it is kept out: it holds, or could not be checked for, a key, a database or other private data"


@dataclass(frozen=True)
class MissingResult:
    path: str
    named_by: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class BuiltResults:
    # Left out by its folder or name everywhere else, so each place adds it.
    delivered: tuple[str, ...] = ()
    missing: tuple[MissingResult, ...] = ()
    left_out: tuple[str, ...] = ()
    # All that is delivered of both kinds: ``delivered`` and what ``deliverables/`` holds.
    finished: tuple[str, ...] = ()
    # What is taken out although no name leaves it out: refused in ``deliverables/``, or MSBuild's output.
    withheld: tuple[str, ...] = ()


def find_built_results(workspace: str) -> BuiltResults:
    """What the app opens in the build folders of ``workspace`` and what its ``deliverables/`` holds."""
    workspace = os.path.realpath(workspace)
    built: dict[str, list[str]] = {}  # file name -> paths in build folders, shallowest first
    archives: list[str] = []
    others: list[str] = []
    finished: dict[str, list[str]] = {}
    skipped = _RECIPE_EXCLUDED_DIRS - BUILD_OUTPUT_DIRS
    own = set(kept_files(workspace))
    for folder, dirs, names in walk_plain(workspace):
        dirs[:] = [d for d in dirs if d not in skipped and not d.startswith(".besser_")]
        rel_folder = os.path.relpath(folder, workspace).replace(os.sep, "/")
        prefix = "" if rel_folder == "." else rel_folder + "/"
        for name in names:
            if prefix.startswith(f"{DELIVERABLES_DIR}/"):
                finished[prefix + name] = []
            elif prefix + name not in own and BUILD_OUTPUT_DIRS.intersection(rel_folder.split("/")):
                built.setdefault(name, []).append(prefix + name)
            else:
                (archives if name.lower().endswith(".zip") else others).append(prefix + name)
    for paths in built.values():
        paths.sort(key=lambda rel: (rel.count("/"), rel))

    opened: dict[str, list[str]] = {}
    absent: dict[str, list[str]] = {}
    readme_words: set[str] = set()
    elsewhere = {posixpath.basename(rel) for rel in [*others, *finished]}
    for rel in sorted(others):
        if posixpath.splitext(posixpath.basename(rel))[0].lower() == "readme":
            readme_words.update(re.split(r"[\s`'\"()<>\[\]/\\,;:*]+", _text(workspace, rel)))
        elif _is_app_source(rel):
            found, gone = _opened_by(workspace, rel, built, elsewhere)
            for path in found:
                opened.setdefault(path, []).append(rel)
            for path in gone:
                absent.setdefault(path, []).append(rel)
    passed, refused = _deliverable(workspace, {**opened, **finished})
    missing = refused + [MissingResult(path, tuple(who), "the run did not build it")
                         for path, who in sorted(absent.items())]
    elsewhere |= {posixpath.basename(rel) for rel in opened}
    left_out = sorted(path for path in [*archives, *(paths[0] for paths in built.values())]
                      if (name := posixpath.basename(path)) not in elsewhere and "." in name
                      and {name, name + "."} & readme_words and not _is_bundle_part(name))
    if left_out:
        shipped = [*passed, *own, *(rel for rel in others if not _left_out_by_name(rel))]
        left_out = [path for path in left_out if not _has_copy(workspace, path, shipped)]
    withheld = [item.path for item in missing if item.path.startswith(f"{DELIVERABLES_DIR}/")]
    return BuiltResults(tuple(sorted({*filter(_left_out_by_name, passed), *filter(_left_out_by_name, own)})),
                        tuple(missing), tuple(left_out), tuple(passed), (*withheld, *msbuild_files(workspace)))


def _has_copy(workspace: str, rel: str, shipped: list[str]) -> bool:
    """Whether one of the ``shipped`` files has the contents of ``rel``; only those of its size are read."""
    def size(path: str) -> int:
        return os.path.getsize(os.path.join(workspace, *path.split("/")))

    try:
        wanted = size(rel)
        same_size = [path for path in shipped if wanted and size(path) == wanted]
        return bool(same_size) and _digest(workspace, rel) in {_digest(workspace, path) for path in same_size}
    except OSError:  # gone since the walk
        return False


def _digest(workspace: str, rel: str) -> bytes:
    with open_plain(os.path.join(workspace, *rel.split("/")), "rb", root=workspace) as handle:
        return hashlib.file_digest(handle, "sha256").digest()


def _left_out_by_name(rel: str) -> bool:
    return any(map(is_excluded_output_file, rel.split("/")))


def _text(workspace: str, rel: str) -> str:
    path = os.path.join(workspace, *rel.split("/"))
    try:
        if os.path.getsize(path) > _MAX_SOURCE_BYTES:
            return ""
        with open_plain(path, "r", root=workspace, encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except OSError:
        return ""


def _is_app_source(rel: str) -> bool:
    from besser.spec_driven_agent.planning.requirements_ledger import _SOURCE_SUFFIXES

    # Shell and Gradle scripts start and build the app.
    code = _SOURCE_SUFFIXES - {".sh", ".kts", ".sql"}
    return posixpath.splitext(rel)[1].lower() in code and not _BUILD_SCRIPT.search(rel)


def _is_bundle_part(name: str) -> bool:
    """A page, a program text, an image or a font: what a web or source build writes by the dozen."""
    from besser.spec_driven_agent.planning.requirements_ledger import _SOURCE_SUFFIXES

    kind = mimetypes.guess_type(name)[0] or ""
    return (posixpath.splitext(name)[1].lower() in _SOURCE_SUFFIXES | {".map", ".json", ".class", ".webmanifest"}
            or kind.startswith(("image/", "font/")) or kind in ("text/html", "text/css"))


def _opened_by(workspace: str, rel: str, built: dict[str, list[str]], elsewhere: set[str]) -> tuple[set[str], set[str]]:
    """``(existing built files, absent ones)`` a string literal of the source file ``rel`` names.

    An existing file is matched by its name; a name a delivered file has too (``elsewhere``)
    only with its build folder. An absent one needs the folder before it: in the literal, or as
    the literal joined to it. URLs, absolute paths and package paths are none."""
    try:
        info = os.stat(os.path.join(workspace, *rel.split("/")))
    except OSError:
        return set(), set()
    found, gone = set(), set()
    before = ("", "")
    for gap, value in _literals_in(workspace, rel, info.st_size, info.st_mtime_ns):
        (gap_before, folder), before = before, (gap, value)
        parts = [part for part in value.split("/") if part not in ("", ".", "..")]
        if not parts or "://" in value or value.startswith("/") and _STARTS_A_VALUE.search(gap):
            continue
        name = parts[-1]
        start = next((k for k, part in enumerate(parts[:-1]) if part in BUILD_OUTPUT_DIRS), None)
        head = [part for part in parts[:start or 0] if not set("{}$%").intersection(part)]
        if _is_bundle_part(name) or head and not any(
                os.path.isdir(os.path.join(workspace, base, *head)) for base in ("", posixpath.dirname(rel))):
            continue
        tail = "/" + "/".join(parts[start or 0:])
        if start is None and folder.rpartition("/")[2] in BUILD_OUTPUT_DIRS and _PATH_JOINT.fullmatch(gap) and not (
                "," in gap and gap_before.rstrip().endswith("(")):  # ``f("target", "user.name")``
            start, tail = 0, "/" + folder.rpartition("/")[2] + tail
        match = next((item for item in built.get(name, ()) if ("/" + item).endswith(tail)), None)
        if match and (start is not None or name not in elsewhere):
            found.add(match)
        elif (not match and start is not None and "." in name[1:] and not is_excluded_output_file(name)
              and not set("{}*$<>%? ").intersection(tail)):
            gone.add(tail[1:])
    return found, gone


@functools.lru_cache(maxsize=2048)
def _literals_in(workspace: str, rel: str, _size: int, _mtime_ns: int) -> list[tuple[str, str]]:
    """``(the code before it, value)`` of each string literal of a source file that names a build folder,
    comments and docstrings aside; an interpolated value splits a literal. Lexed once while it does not change."""
    text = _text(workspace, rel)
    lexer = _lexer_for(posixpath.splitext(rel)[1].lower())
    if lexer is None or not _NAMES_A_BUILD_FOLDER.search(text):
        return []
    found: list[tuple[str, str]] = []
    piece = gap = ""
    for token, value in [*lexer.get_tokens(text), (Text, "")]:
        if token in Comment or token in String.Doc or token in String.Affix:
            continue
        if token in String and token not in String.Interpol:
            piece += value
            continue
        if piece:
            found.append((gap, piece.strip("\"'`").replace("\\\\", "/").replace("\\", "/")))
            piece = gap = ""
        gap = (gap + value)[-40:]  # longer than any joint
    return found


def _deliverable(workspace: str, opened: dict[str, list[str]]) -> tuple[list[str], list[MissingResult]]:
    delivered, refused, total = [], [], 0
    for rel, who in sorted(opened.items()):
        path = os.path.join(workspace, *rel.split("/"))
        try:
            info = os.stat(path)
        except OSError:  # gone since the walk: the app's own process can still write here
            continue
        if (is_excluded_output_file(rel.rpartition("/")[2].lower()) and not rel.lower().endswith(".zip")
                or _holds_private_data(path, info.st_size, info.st_mtime_ns)):
            reason = PRIVATE_REASON
        elif _left_out_by_name(rel) and total + info.st_size > MAX_RESULTS_BYTES:
            reason = f"at {info.st_size / 1024 ** 2:.0f} MB it is over the {MAX_RESULTS_BYTES // 1024 ** 2} MB limit"
        else:
            delivered.append(rel)
            total += info.st_size if _left_out_by_name(rel) else 0
            continue
        refused.append(MissingResult(rel, tuple(who), reason))
    return delivered, refused


@functools.lru_cache(maxsize=64)
def _holds_private_data(path: str, _size: int, _mtime_ns: int) -> bool:
    """Whether a file, or a member of an archive, is or holds a secret; also True for what cannot be read."""
    budget = [MAX_SCANNED_BYTES]
    try:
        with open_plain(path, "rb", root=os.path.dirname(path)) as handle:
            if zipfile.is_zipfile(handle):
                with zipfile.ZipFile(handle) as archive:
                    return any(_is_private(member.filename, archive.open(member), budget)
                               for member in archive.infolist() if not member.is_dir())
            handle.seek(0)
            # Of one large text the beginning is checked; an archive is refused past the budget.
            return _is_private(path, io.BytesIO(handle.read(MAX_SCANNED_BYTES // 2)), budget)
    except Exception:  # a damaged or encrypted archive, one past the budget
        return True


def _is_private(name: str, stream, budget: list[int]) -> bool:
    def read(count: int) -> bytes:
        content = stream.read(min(count, budget[0] + 1))
        budget[0] -= len(content)
        if budget[0] < 0:
            raise ValueError("more to check than the budget allows")
        return content

    if _PRIVATE_NAME.search(name.lower()):
        return True
    head = read(512)
    if head.startswith(_GZIP):
        packed = io.BytesIO(head + read(budget[0] + 1))
        return _is_private(name.lower().removesuffix(".gz"), gzip.GzipFile(fileobj=packed), budget)
    if head.startswith(_PRIVATE_HEADS + _ARCHIVE_HEADS) or head[257:262] == b"ustar" or _DER_KEY.match(head):
        return True
    try:
        if "\0" in codecs.getincrementaldecoder("utf-8")().decode(head):
            return False
    except UnicodeDecodeError:  # binary, as after a PDF's first line
        return False
    return redact_text((head + read(budget[0] + 1)).decode("utf-8", "ignore"), env_style=False)[1] > 0


def not_delivered_issues(workspace: str) -> list[str]:
    """One finding per file the app opens or ``deliverables/`` holds that the delivery does not."""
    return [f"{NOT_DELIVERED}{item.path}: "
            + (f"it is opened in {', '.join(item.named_by[:5])}, but " if item.named_by else "") + f"{item.reason}."
            + ("" if item.reason == PRIVATE_REASON else
               f" Put the finished file in {DELIVERABLES_DIR}/, which is delivered, and open it there")
            for item in find_built_results(workspace).missing]


def copy_results(source: str, target: str) -> tuple[str, ...]:
    """Bring ``target``, a copy of ``source`` made by the excluded names, in line with the delivery:
    add the files left out by name that are delivered, and take out what is ``withheld`` (returned)."""
    results = find_built_results(source)
    for rel in results.delivered:
        destination = os.path.join(target, *rel.split("/"))
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        copy_plain_file(os.path.join(source, *rel.split("/")), destination, root=source, dst_root=target)
    for path in (os.path.join(target, *rel.split("/")) for rel in results.withheld):
        if os.path.lexists(path):  # absent when its name left it out
            remove_plain(path, root=target)
    return results.withheld
