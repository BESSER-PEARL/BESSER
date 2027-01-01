"""Bring a generated folder up to a changed model without losing edits.

``generator.regenerate()`` runs the generator in a scratch folder and merges the
result into the output folder three ways: what it generated last time (the
record file in the folder), the folder as it is now, and the new output. An edit
is either kept or flagged, never overwritten.

``record_output()`` generates and writes that record without merging, so a folder
it wrote regenerates from the start; it needs no pygit2, nor does a regeneration
where no generated file you edited also changed in the model's output. ``preview_output()`` and
``preview_regeneration()`` say what the two would change, and change nothing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from besser.generators.generated_header import (
    README_FILE, README_MARKER, find_readme, mark_generated, without_header,
)
from besser.generators.ignore_files import joined_with_users
from besser.utilities.provenance import ATTRIBUTION_FILENAME, GENERATOR_OUTPUT_FILENAME, get_besser_version
from besser.utilities.three_way_merge import MergeUnavailableError, lf, merge_trees, same_text, with_endings_of
from besser.utilities.workspace_fs import (
    is_link,
    is_plain_entry,
    is_plain_file,
    is_plain_relpath,
    is_text,
    open_plain,
    read_plain_text,
    remove_leftover_temps,
    walk_plain,
    write_atomic_plain,
    write_atomic_plain_bytes,
)

if TYPE_CHECKING:
    from besser.generators.generator_interface import GeneratorInterface

logger = logging.getLogger(__name__)

RECORD_FILENAME = ".besser_generated.json"
_RECORD_FORMAT = 1
# The record's key for the BESSER version that wrote it.
_VERSION_KEY = "besser_version"
_YOUR_EDIT = b"<<<<<<< your edit"
_GENERATED = b">>>>>>> generated from your model"
_UNRESOLVED = re.compile(rb"^" + re.escape(_YOUR_EDIT) + rb"\r?$", re.MULTILINE)
_CONFLICT = re.compile(f"^{_YOUR_EDIT.decode()}\r?\n(.*?)^=======\r?\n(.*?)^{_GENERATED.decode()}\r?$\n?",
                       re.MULTILINE | re.DOTALL)
_PATHS_NAMED = 3  # in the refusal of a folder without a record
_GUIDE = "https://besser.readthedocs.io/en/latest/generators/regenerating.html#folders-generated-earlier"
_NOT_OUTPUT = frozenset({".git", ".venv", "__pycache__", "node_modules"})
_DEFAULT_MODE = 0o644
# npm rewrites it at every installation, each version in its own way.
_LOCK_FILE = "package-lock.json"
# Scratch folders: the generator's output, and the copy a preview merges into. The editor
# backend's hourly cleanup removes stale ``besser_*`` folders.
_SCRATCH_PREFIX = "besser_regenerate_"
# What a preview says of each file it would write.
NEW, CHANGED, UNCHANGED = "new", "changed", "unchanged"
# A Spec-Driven app keeps its own base and line authorship. A merge here would update neither: the
# next modify run would read these lines as a person's edits.
_SPEC_DRIVEN_RECORDS = (GENERATOR_OUTPUT_FILENAME, ATTRIBUTION_FILENAME)


def _first_few(files: list[str]) -> str:
    """The first of ``files``, comma-separated, with ``...`` when there are more."""
    return ", ".join(files[:_PATHS_NAMED]) + (", ..." if len(files) > _PATHS_NAMED else "")


@dataclass(frozen=True)
class EarlierOutput:
    """The folder that a run generates into, as it is before the run: a generator that leaves out what nobody uses reads
    here what is used, or there already."""

    folder: str
    #: The text files of the last generation, by path relative to the folder with ``/``; empty without a usable record.
    recorded: dict[str, str] = field(default_factory=dict)
    #: The owner agreed that generated files which nothing uses, and nobody edited, leave the folder.
    drop_unused: bool = False

    @classmethod
    def read(cls, folder: str, drop_unused: bool = False) -> EarlierOutput:
        try:
            record = _load_record(folder, recorded_generator(folder))
        except RegenerationError:  # said by the run itself when it needs the record
            record = None
        files = record["files"] if record else {}
        return cls(folder, {rel: content.decode("utf-8") for rel, content in files.items()}, drop_unused)

    def inside(self, name: str) -> EarlierOutput:
        """The folder ``name`` in it."""
        return EarlierOutput(os.path.join(self.folder, name), {
            rel[len(name) + 1:]: text for rel, text in self.recorded.items() if rel.startswith(f"{name}/")}, self.drop_unused)

    def text(self, rel: str) -> str | None:
        return text_on_disk(self.folder, rel)

    def generated(self, rel: str) -> str | None:
        """The file as the last generation wrote it, without what its owner added; without a record, as it is."""
        return self.recorded.get(rel, self.text(rel))

    def has(self, rel: str) -> bool:
        """Whether the app has the file, or had it until its owner deleted it."""
        return rel in self.recorded or os.path.lexists(os.path.join(self.folder, *rel.split("/")))

    def is_edited(self, rel: str) -> bool:
        """Whether the file is there and not as the last generation wrote it."""
        text = self.text(rel)
        return text is not None and (rel not in self.recorded or _is_edited(text.encode(), self.recorded[rel].encode()))


class RegenerationError(Exception):
    """The folder cannot be regenerated safely. Raised before any generated file is written."""

    def _naming(self, copy: str, folder: str) -> RegenerationError:
        """The same refusal, naming ``folder`` where it names ``copy`` (the scratch copy a preview merges into)."""
        return type(self)(str(self).replace(copy, folder))


class UnrecordedOutputError(RegenerationError):
    """The folder holds generated files and no record of them: it has to be adopted first.

    Attributes:
        folder: The output folder.
        files: The generated files already in it, relative to it with ``/``, sorted.
    """

    def __init__(self, folder: str, files: list[str]):
        self.folder, self.files = folder, list(files)
        super().__init__(f"{folder} holds generated files ({self.named_files()}) but no {RECORD_FILENAME}, so edits "
                         "cannot be told from generated code. Run regenerate(adopt=True) once on a generator holding "
                         "the model those files came from, with the version of BESSER that generated them.")

    def named_files(self) -> str:
        """The first few of ``files``, comma-separated, with ``...`` when there are more."""
        return _first_few(self.files)

    def _naming(self, copy: str, folder: str) -> UnrecordedOutputError:
        return type(self)(self.folder.replace(copy, folder), self.files)


class NotThisOutputError(RegenerationError):
    """``adopt`` on a folder that another version of BESSER, or another model, generated: it lacks files, and others
    differ. What that version or model did otherwise would count as edits, and hide what this one generates.

    Attributes:
        folder: The output folder.
        missing: The generated files that are not in it, relative to it with ``/``, sorted.
        differing: Those that are there and differ.
    """

    def __init__(self, folder: str, missing: list[str], differing: list[str]):
        self.folder, self.missing, self.differing = folder, list(missing), list(differing)
        super().__init__(
            f"{folder} is not what this version of BESSER generates from this model: it lacks {_first_few(self.missing)}, "
            f"and {_first_few(self.differing)} differ. Nothing was changed, as your edits cannot be told from what "
            "another version or model generated. If you edited nothing, generate over it. To keep your edits, record it "
            "with the version of BESSER and the model that made it, then regenerate with this version: "
            f"{_GUIDE}. If you deleted those files yourself, put them back first.")

    def _naming(self, copy: str, folder: str) -> NotThisOutputError:
        return type(self)(self.folder.replace(copy, folder), self.missing, self.differing)


class ConflictsPendingError(RegenerationError):
    """Files still hold the conflict markers the last regeneration wrote.

    Attributes:
        folder: The output folder.
        files: The files with markers, relative to it with ``/``, sorted.
    """

    def __init__(self, folder: str, files: list[str]):
        self.folder, self.files = folder, list(files)
        super().__init__(f"Resolve the conflict markers in {', '.join(self.files)} first.")

    def _naming(self, copy: str, folder: str) -> ConflictsPendingError:
        return type(self)(self.folder.replace(copy, folder), self.files)


class AlreadyRecordedError(RegenerationError):
    """``adopt`` on a folder that already has its record.

    Attributes:
        folder: The output folder.
    """

    def __init__(self, folder: str):
        self.folder = folder
        super().__init__(f"{folder} already has {RECORD_FILENAME}: there is nothing to adopt.")

    def _naming(self, copy: str, folder: str) -> AlreadyRecordedError:
        return type(self)(self.folder.replace(copy, folder))


class MergeNeedsPygit2Error(RegenerationError):
    """Files you edited also changed in the new output, and merging them needs pygit2; no file was merged."""

    def __init__(self, files: list[str]):
        super().__init__(f"Merging your edits in {', '.join(files)} with the new output needs pygit2, "
                         'which is not installed: pip install "besser[regen]"')
        #: The files that need a merge, relative to the folder with ``/``.
        self.files = files

    def _naming(self, copy: str, folder: str) -> MergeNeedsPygit2Error:
        return self  # it names files relative to the folder only


class NotRecordableError(RegenerationError):
    """The generator, with its options, or the folder cannot take a record; ``generate()`` still can."""


@dataclass
class RegenerationReport:
    """What a regeneration did. Paths are relative to the output folder, with ``/``."""

    #: Took the new output: new files, and files nobody edited; on adopting, the files that were missing.
    written: list[str] = field(default_factory=list)
    #: Edited files that now also hold the model's changes. A clean merge can still
    #: break, for instance an edit using an attribute the model removed: run your tests.
    merged: list[str] = field(default_factory=list)
    #: Hold conflict markers to resolve; the next run refuses until they are gone.
    conflicted: list[str] = field(default_factory=list)
    #: Generated files the model no longer produces, removed as nobody edited them.
    deleted: list[str] = field(default_factory=list)
    #: Files the model no longer produces and that may hold your work, left in place: edited
    #: text, any binary file, and an old name when both case variants of a rename exist.
    kept_removed_from_model: list[str] = field(default_factory=list)
    #: The README of a backend, once you made it yours by deleting or writing below its last line, and a ``start.py``
    #: of your own in a web app, on each run: left in place, and not generated any more.
    kept_as_yours: list[str] = field(default_factory=list)
    #: Files someone deleted and the model changed, left deleted.
    not_restored: list[str] = field(default_factory=list)
    #: Files that clash with the model but cannot be merged as text, left as they were.
    not_merged: list[str] = field(default_factory=list)
    #: On adopting a folder, or the ``start.py`` of a web app recorded before there was one: files that differ from this
    #: model's output. These read as edits from now on, so check that this is the model the folder came from.
    differs_from_model: list[str] = field(default_factory=list)


def regenerate_output(generator: GeneratorInterface, adopt: bool = False) -> RegenerationReport:
    """See :meth:`GeneratorInterface.regenerate`."""
    _require_support(generator)
    folder = generator.output_dir
    _make_folder(folder)
    name = type(generator).__name__
    record = _load_record(folder, name)
    _require_usable_state(folder, record, adopt)

    output, modes = generate_in_scratch(generator)
    new = {rel: content for rel, content in output.items() if is_text(content)}
    users = generator._users_files(folder)
    base = {rel: content for rel, content in record["files"].items() if rel not in users} if record else {}
    current = _read_files(folder, set(base) | set(new))
    new = generator._keep_generated_values(base or current, new)
    in_record = set(base)
    base = generator._generated_before(base, current, new)
    for rel, generated in (new if adopt else base).items():
        if rel in current and rel.rpartition("/")[2] == _LOCK_FILE and _locks_the_same(current[rel], generated):
            current[rel] = with_endings_of(current[rel], lf(generated))
    binaries = sorted(set(output) - set(new))

    def save(files: dict[str, bytes], conflicted: list[str]) -> None:
        _save_record(folder, generator._without_secrets(files), binaries, conflicted, name)

    report = RegenerationReport(kept_as_yours=sorted(users))
    recorded = new
    if adopt:
        # A missing file may be one a stopped generation never wrote: recorded as it is, it would read as deleted by you.
        missing = {rel: new.get(rel, content) for rel, content in output.items()
                   if not os.path.lexists(os.path.join(folder, *rel.split("/")))}
        recorded = {**new, **base}
        report.differs_from_model = sorted(
            rel for rel in new if rel not in missing and _is_edited(current.get(rel), recorded[rel]))
        if missing and report.differs_from_model:
            raise NotThisOutputError(folder, sorted(missing), report.differs_from_model)
        _require_writable_paths(folder, missing)
        for rel, content in sorted(missing.items()):
            _write(folder, rel, content, modes.get(rel, _DEFAULT_MODE))
            report.written.append(rel)
    else:
        # First, as a case rename already moves a file: through a planted link it would leave the folder.
        _require_writable_paths(folder, output)
        if record is None:
            _require_no_generated_files(folder, output)
            # A crash from here on resumes with the next run, rather than needing an adoption.
            save({}, [])
        readme = next((rel for rel in base if rel.lower() == README_FILE.lower()), README_FILE)
        if (readme in current and readme not in output and _is_bessers_readme(base.get(readme, b""))
                and find_readme(folder)[1]):
            # The model still has one: it was left out by generate_in_scratch().
            report.kept_as_yours.append(readme)
            del base[readme], current[readme]
        report.differs_from_model = sorted(
            rel for rel in set(base) - in_record if _is_edited(current.get(rel), base[rel]))
        joined = {}
        for rel in sorted((new.keys() & current.keys()) - base.keys()):
            both = joined_with_users(rel, current[rel], new[rel])
            if both is None:
                continue
            if not same_text(current[rel], both):
                joined[rel] = with_endings_of(current[rel], both)
            # From now on the lines of the user are edits of the generated file
            base[rel], current[rel] = new[rel], joined.get(rel, current[rel])
        # A file that only a later ``generate()`` wrote, which neither records nor adds a header, is no file of the user's.
        base.update({rel: new[rel] for rel in (new.keys() & current.keys()) - base.keys()
                     if same_text(current[rel], without_header(new[rel]))})
        report.kept_removed_from_model.extend(_follow_case_renames(folder, base, current, new))
        # ``generate()`` writes no header, but the record has it: that is no edit, and must not clash with the first lines.
        bare = {rel for rel in current.keys() & base.keys() if without_header(base[rel]) != base[rel]
                and without_header(current[rel]) == current[rel]}
        _apply(folder, _without_headers(base, bare), current, _without_headers(new, bare), modes, report, save)
        for rel, content in joined.items():  # after the merge, which can be refused
            _write(folder, rel, content, _DEFAULT_MODE)
            report.merged.append(rel)
        _write_binaries(folder, output, new, modes, report)
        report.kept_removed_from_model.extend(
            rel for rel in (record or {}).get("binaries", []) if rel not in output
            and is_plain_file(os.path.join(folder, *rel.split("/")), root=folder))
    save(recorded, report.conflicted)
    _log(folder, report)
    return report


def _without_headers(files: dict[str, bytes], bare: set[str]) -> dict[str, bytes]:
    return {rel: without_header(content) if rel in bare else content for rel, content in files.items()}


def _is_edited(found: bytes | None, generated: bytes) -> bool:
    """A file generated before files carried their header differs from the output by that line only."""
    return not same_text(found, generated) and not same_text(found, without_header(generated))


def _locks_the_same(found: bytes, generated: bytes) -> bool:
    """Whether two ``package-lock.json`` install the same packages from the same addresses: npm adds a last line ending, and fields that only
    some of its versions write, which is nobody's edit."""
    def installs(text: bytes) -> tuple:
        packages = json.loads(text)["packages"]
        wanted = {name: section for name, section in packages[""].items() if name.lower().endswith("dependencies")}
        return wanted, {path: [entry.get(key) for key in ("version", "resolved", "integrity", "link")]
                        for path, entry in packages.items() if path}

    try:
        return installs(found) == installs(generated)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):  # conflict markers, or another format
        return False


def record_output(generator: GeneratorInterface) -> list[str]:
    """Generate into the output folder, overwriting, and record the output as a first ``regenerate()`` does.

    ``regenerate()`` then merges into the folder without adopting it. Recording needs no
    pygit2, only a merge does. Files the generator does not produce are left alone, and the
    record is the same bytes for the same output.

    Returns:
        The files written, sorted, relative to the output folder with ``/``.

    Raises:
        NotRecordableError: The generator or the folder cannot take a record; the generator has not run.
        RegenerationError: A folder or link is where a file goes; nothing was written.
    """
    _require_support(generator)
    folder = generator.output_dir
    _require_not_spec_driven(folder)
    output, modes = generate_in_scratch(generator)
    _require_writable_paths(folder, output)
    _make_folder(folder)
    if not os.path.lexists(os.path.join(folder, RECORD_FILENAME)):
        # A run stopped from here on leaves a part of the files: with this, the next one writes the others.
        _save_record(folder, {}, [], [], type(generator).__name__)
    for rel, content in sorted(output.items()):
        _write(folder, rel, content, modes.get(rel, _DEFAULT_MODE))
    write_atomic_plain(os.path.join(folder, RECORD_FILENAME), _first_record(generator, output),
                       root=folder, newline="")
    generator._say_after_run(lambda rel: text_on_disk(folder, rel))
    return sorted(output)


def overwrite_output(generator: GeneratorInterface, folder: str) -> None:
    """Write what ``generator`` generates over the files in ``folder``, without a record or a header. Files it does
    not produce are left alone, and nothing is written when it fails: for a ``generate()`` that needs an empty folder.

    Raises:
        RegenerationError: A folder or link is where a file goes; nothing was written.
    """
    output, modes = generate_in_scratch(generator, mark=False)
    _require_writable_paths(folder, output)
    for rel, content in sorted(output.items()):
        parent, name = os.path.split(os.path.join(folder, *rel.split("/")))
        found = name_on_disk(parent, name)
        if found != name:
            # Writing keeps the old name, and the code would not find the file on a disk that tells case apart.
            os.rename(os.path.join(parent, found), os.path.join(parent, name))
        _write(folder, rel, content, modes.get(rel, _DEFAULT_MODE))


def name_on_disk(folder: str, name: str) -> str:
    """How ``name`` is written in ``folder``: a disk that ignores case finds ``Shop`` under ``shop`` too. ``name``
    itself when nothing is there."""
    if not os.path.lexists(os.path.join(folder, name)):
        return name
    names = os.listdir(folder)
    return name if name in names else next((found for found in names if found.casefold() == name.casefold()), name)


def preview_output(generator: GeneratorInterface, record: bool = False) -> dict[str, str]:
    """What generating into the output folder would write, without writing it: path -> ``NEW``, ``CHANGED``
    or ``UNCHANGED``, sorted. With ``record``, as :func:`record_output` would, record included.

    The generator runs in a scratch folder, so it must not act outside its output: one that would
    (a backend that pushes an image) is refused.

    Raises:
        NotRecordableError: With ``record``, the generator or the folder cannot take a record.
        RegenerationError: The generator would act outside its output, or, with ``record``,
            a folder or link is where a file goes.
    """
    refusal = generator._regeneration_refusal()
    if refusal:
        raise RegenerationError(f"{type(generator).__name__} cannot preview its output: {refusal}")
    folder = generator.output_dir
    if record:
        _require_support(generator)
        _require_not_spec_driven(folder)
    output, _ = generate_in_scratch(generator)
    planned = dict(output)
    if record:
        _require_writable_paths(folder, output)
        planned[RECORD_FILENAME] = _first_record(generator, output).encode("utf-8")
    generator._say_after_run(lambda rel: output[rel].decode("utf-8", "replace") if rel in output else None, dry_run=True)
    return {rel: _status(folder, rel, content) for rel, content in sorted(planned.items())}


def preview_regeneration(generator: GeneratorInterface, adopt: bool = False) -> RegenerationReport:
    """What ``regenerate(adopt)`` would do, done on a scratch copy of the output folder, which is left as it is.

    Raises:
        RegenerationError: As ``regenerate()``, naming the output folder.
    """
    _require_support(generator)
    folder = generator.output_dir
    if os.path.lexists(folder) and not os.path.isdir(folder):
        raise RegenerationError(f"{folder} is not a folder.")
    scratch = tempfile.mkdtemp(prefix=_SCRATCH_PREFIX)
    copy = os.path.join(scratch, "output")
    try:
        if os.path.isdir(folder):
            # Links are copied as links, so the copy is refused where the folder would be.
            shutil.copytree(folder, copy, symlinks=True, ignore=shutil.ignore_patterns(*_NOT_OUTPUT))
        generator.output_dir = copy
        try:
            report = regenerate_output(generator, adopt)
            generator._say_after_run(lambda rel: text_on_disk(copy, rel), dry_run=True)
            return report
        except RegenerationError as exc:
            raise exc._naming(copy, folder) from exc
    finally:
        generator.output_dir = folder
        shutil.rmtree(scratch, ignore_errors=True)


def _status(folder: str, rel: str, content: bytes) -> str:
    path = os.path.join(folder, *rel.split("/"))
    if not os.path.lexists(path):
        return NEW
    if is_plain_file(path, root=folder):
        with open_plain(path, "rb", root=folder) as handle:
            if handle.read() == content:
                return UNCHANGED
    return CHANGED


def _make_folder(folder: str) -> None:
    """Create the output folder if missing; a file at its path, or at a parent's, is a refusal."""
    if os.path.lexists(folder) and not os.path.isdir(folder):
        raise RegenerationError(f"{folder} is not a folder.")
    try:
        os.makedirs(folder, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as exc:
        raise RegenerationError(f"Cannot create the folder {folder}: a file is where one of its folders goes.") from exc


def _require_support(generator: GeneratorInterface) -> None:
    """What a record needs: a stable output and an explicit folder. Merging an edit also needs pygit2."""
    if not generator.regenerable:
        raise NotRecordableError(f"{type(generator).__name__} cannot regenerate: its output differs from run to run "
                                "for one model, so a merge could not tell a model change from noise.")
    refusal = generator._regeneration_refusal()
    if refusal:
        raise NotRecordableError(f"{type(generator).__name__} cannot regenerate: {refusal}")
    if generator.output_dir is None:
        raise NotRecordableError("Regenerating needs an explicit output_dir: "
                                 "it says which folder's record and edits to use.")


def _require_not_spec_driven(folder: str) -> None:
    for name in _SPEC_DRIVEN_RECORDS:
        if os.path.lexists(os.path.join(folder, name)):
            raise NotRecordableError(f"{folder} is a Spec-Driven Agent app (it has {name}): "
                                     "change its model through a modify run, which keeps its authorship record.")


def _require_usable_state(folder: str, record: dict | None, adopt: bool) -> None:
    _require_not_spec_driven(folder)
    if adopt and record:
        raise AlreadyRecordedError(folder)
    pending = []
    for rel in (record or {}).get("conflicted", []):
        path = os.path.join(folder, *rel.split("/"))
        if is_plain_file(path, root=folder):
            with open_plain(path, "rb", root=folder) as handle:
                if _UNRESOLVED.search(handle.read()):
                    pending.append(rel)
    if pending:
        raise ConflictsPendingError(folder, sorted(pending))


def _require_no_generated_files(folder: str, output: dict[str, bytes]) -> None:
    """Without a record, edits cannot be told from generated code in a file the generator also produces."""
    existing = sorted(rel for rel in output if os.path.lexists(os.path.join(folder, *rel.split("/"))))
    if existing:
        raise UnrecordedOutputError(folder, existing)


def _require_writable_paths(folder: str, output: dict[str, bytes]) -> None:
    """Fail before the first write, not halfway through: a folder or link where a file goes, or the reverse."""
    for rel in sorted(output):
        parts = rel.split("/")
        current = folder
        for part in parts[:-1]:
            current = os.path.join(current, part)
            if is_link(current) or (os.path.lexists(current) and not os.path.isdir(current)):
                raise RegenerationError(f"Cannot write {rel}: {current} is not a plain folder.")
        path = os.path.join(current, parts[-1])
        if is_link(path) or os.path.isdir(path):
            raise RegenerationError(f"Cannot write {rel}: a folder or link is already at that path.")


def generate_in_scratch(generator: GeneratorInterface,
                        mark: bool = True) -> tuple[dict[str, bytes], dict[str, int]]:
    """Run the generator elsewhere, as its ``generate()`` may overwrite or delete the output folder.

    With ``mark``, each file it writes is marked as generated
    (:func:`besser.generators.generated_header.mark_generated`).
    A README, or the ``start.py`` of a web app, is left out where the output folder has the user's own, as
    ``generate()`` leaves that one alone; a README has the name the user gave BESSER's.

    Returns:
        Its output and each file's mode, by path relative to the folder with ``/``.
    """
    scratch = tempfile.mkdtemp(prefix=_SCRATCH_PREFIX)
    output_dir = generator.output_dir
    try:
        generator._earlier = EarlierOutput.read(output_dir, generator.drop_unused)
        generator.output_dir = scratch
        generator.generate()
        files, modes = _read_tree(scratch)
        if _is_bessers_readme(files.get(README_FILE, b"")):
            name, is_users = find_readme(output_dir)
            readme, mode = files.pop(README_FILE), modes.pop(README_FILE)
            if is_users:
                logger.warning("%s was not written by BESSER and is kept as it is.", os.path.join(output_dir, name))
            else:
                files[name], modes[name] = readme, mode
        for rel in sorted(generator._users_files(output_dir) & files.keys()):
            logger.warning("%s was not written by BESSER and is kept as it is.", os.path.join(output_dir, rel))
            del files[rel], modes[rel]
        if mark:
            files = mark_generated(files, generator.extension_file, generator.frontend_extension_file)
        return files, modes
    finally:
        generator.output_dir, generator._earlier = output_dir, None
        shutil.rmtree(scratch, ignore_errors=True)


def _is_bessers_readme(content: bytes) -> bool:
    return content.rstrip().endswith(README_MARKER.encode("utf-8"))


def _read_tree(top: str) -> tuple[dict[str, bytes], dict[str, int]]:
    files, modes = {}, {}
    for root, dirs, names in walk_plain(top):
        dirs[:] = [d for d in dirs if d not in _NOT_OUTPUT]
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, top).replace(os.sep, "/")
            modes[rel] = stat.S_IMODE(os.stat(path).st_mode)
            with open_plain(path, "rb", root=top) as handle:
                files[rel] = handle.read()
    return files, modes


def _read_files(folder: str, paths: set[str]) -> dict[str, bytes]:
    files = {}
    for rel in paths:
        path = os.path.join(folder, *rel.split("/"))
        if is_plain_file(path, root=folder):
            with open_plain(path, "rb", root=folder) as handle:
                files[rel] = handle.read()
    return files


def _follow_case_renames(folder: str, base: dict[str, bytes], current: dict[str, bytes],
                         new: dict[str, bytes]) -> list[str]:
    """A file the model renamed in case only (``book.java`` to ``Book.java``) moves, keeping its edits.

    On a case-insensitive disk both names are one file, which a merge would read as
    one deleted and one added. ``base`` and ``current`` are updated in place. Returns
    the old names kept because a case-sensitive disk holds both: no longer generated.
    """
    kept = []
    by_case = {rel.casefold(): rel for rel in new}
    if len(by_case) != len(new):
        raise RegenerationError("The generator's output has paths that differ only in case.")
    for old in [rel for rel in base if rel not in new and rel.casefold() in by_case]:
        target = by_case[old.casefold()]
        base[target] = base.pop(old)
        if old not in current:
            continue
        old_path = os.path.join(folder, *old.split("/"))
        target_path = os.path.join(folder, *target.split("/"))
        if target in current and not os.path.samefile(old_path, target_path):
            kept.append(old)
            continue
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        os.rename(old_path, target_path)
        current[target] = current.pop(old)
    return kept


def _apply(folder: str, base: dict[str, bytes], current: dict[str, bytes], new: dict[str, bytes],
           modes: dict[str, int], report: RegenerationReport, save) -> None:
    try:
        merged, conflicts = merge_trees({rel: lf(c) for rel, c in base.items()},
                                        {rel: lf(c) for rel, c in current.items()},
                                        {rel: lf(c) for rel, c in new.items()})
    except MergeUnavailableError as exc:
        raise MergeNeedsPygit2Error(exc.files) from exc
    except Exception as exc:  # libgit2's own errors have no shared base class worth naming here
        raise RegenerationError(f"The merge failed ({type(exc).__name__}: {exc}); your edits are untouched.") from exc
    planned = sorted(rel for rel, content in conflicts.items() if content is not None)
    if planned:
        # Before any marker is written, so a crash below cannot merge markers into markers on the next run.
        save(base, planned)
    for rel in sorted(set(base) | set(current) | set(new)):
        mine = current.get(rel)
        if rel in conflicts:
            _apply_conflict(folder, rel, conflicts[rel], mine, new, report)
        elif rel not in merged:
            if mine is not None:
                os.remove(os.path.join(folder, *rel.split("/")))
                report.deleted.append(rel)
        elif mine is None or lf(mine) != merged[rel]:
            content = with_endings_of(mine if mine is not None else new[rel], merged[rel])
            _write(folder, rel, content, modes.get(rel, _DEFAULT_MODE))
            untouched = mine is None or same_text(mine, base.get(rel))
            (report.written if untouched else report.merged).append(rel)


def _apply_conflict(folder: str, rel: str, content: bytes | None, mine: bytes | None, new: dict[str, bytes],
                    report: RegenerationReport) -> None:
    if content is not None:
        _write(folder, rel, with_endings_of(mine, _labelled(content, rel)), _DEFAULT_MODE)
        report.conflicted.append(rel)
    elif mine is None:
        report.not_restored.append(rel)
    elif rel in new:
        report.not_merged.append(rel)
    else:
        report.kept_removed_from_model.append(rel)


def _labelled(content: bytes, rel: str) -> bytes:
    """libgit2's markers say which side is which. They name the file, or nothing when that side is
    empty; any other line starting with marker characters is the user's own."""
    label = rb"(?: " + re.escape(rel.encode("utf-8")) + rb")?$"
    content = re.sub(rb"^<<<<<<<" + label, _YOUR_EDIT, content, flags=re.MULTILINE)
    return re.sub(rb"^>>>>>>>" + label, _GENERATED, content, flags=re.MULTILINE)


def _write_binaries(folder: str, output: dict[str, bytes], new: dict[str, bytes], modes: dict[str, int],
                    report: RegenerationReport) -> None:
    """Binary output is written once, and never merged or removed; one that changed since is left as it is, and reported."""
    for rel, content in sorted(output.items()):
        if rel in new:
            continue
        path = os.path.join(folder, *rel.split("/"))
        if not os.path.lexists(path):
            _write(folder, rel, content, modes.get(rel, _DEFAULT_MODE))
            report.written.append(rel)
        else:
            with open_plain(path, "rb", root=folder) as handle:
                if handle.read() != content:
                    report.not_merged.append(rel)


def _write(folder: str, rel: str, content: bytes, mode: int) -> None:
    """Replace the file in one step, keeping its mode: a full disk must not leave half an edit behind."""
    path = os.path.join(folder, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        mode = stat.S_IMODE(os.stat(path).st_mode)
    write_atomic_plain_bytes(path, content, root=folder, mode=mode)


def _load_record(folder: str, generator_name: str) -> dict | None:
    """The record as ``{"files": {path: bytes}, "binaries": [path], "conflicted": [path]}``, or ``None`` if there is none."""
    path = os.path.join(folder, RECORD_FILENAME)
    if not os.path.lexists(path):
        return None
    if not is_plain_entry(path):
        raise RegenerationError(f"{path} is not a regular file, so it was not used as the record.")
    try:
        data = json.loads(read_plain_text(path, root=folder, encoding="utf-8") or "")
        files, binaries, conflicted = data["files"], data["binaries"], data["conflicted"]
        if (data["format"] != _RECORD_FORMAT or not isinstance(files, dict)
                or not isinstance(binaries, list) or not isinstance(conflicted, list)):
            raise ValueError("unexpected content")
        if not all(_inside(rel) for rel in [*files, *binaries, *conflicted]):
            raise ValueError("a path outside the folder, or in .git")
        record = {"files": {rel: text.encode("utf-8") for rel, text in files.items()},
                  "binaries": binaries, "conflicted": conflicted}
        recorded_by = data["generator"]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise RegenerationError(f"The record {path} cannot be used ({type(exc).__name__}: {exc}). Restore it from "
                                "version control, or remove it and adopt the folder.") from exc
    if recorded_by != generator_name:
        raise RegenerationError(f"{folder} holds the output of {recorded_by}. Merging {generator_name} into it would "
                                "delete those files: give it its own output_dir.")
    return record


def recorded_version(folder: str) -> str | None:
    """The BESSER version that last wrote the record of ``folder``; ``None`` when there is no record,
    it cannot be read, or an older BESSER wrote it without one.

    A generator can change between versions, so a different one explains changes the model does not.
    """
    return _recorded(folder, _VERSION_KEY)


def recorded_generator(folder: str) -> str | None:
    """The class name of the generator whose output ``folder`` holds; ``None`` when no record says so."""
    return _recorded(folder, "generator")


def recorded_file(folder: str, rel: str) -> str | None:
    """The generated file ``rel`` as the record of ``folder`` has it; ``None`` when there is no record, it cannot be
    used, or it has no such text file."""
    generator = recorded_generator(folder)
    try:
        record = _load_record(folder, generator) if generator else None
    except RegenerationError:
        return None
    content = record["files"].get(rel) if record else None
    return None if content is None else content.decode("utf-8")


def text_on_disk(folder: str, rel: str) -> str | None:
    """The file ``rel`` of ``folder`` as it is there; ``None`` when there is no such plain file."""
    return read_plain_text(os.path.join(folder, *rel.split("/")), root=folder, encoding="utf-8", errors="replace")


def sides_of(text: str) -> tuple[str, str]:
    """``text`` with your lines at each conflict that a regeneration marked in it, and with the generated ones."""
    return _CONFLICT.sub(lambda conflict: conflict[1], text), _CONFLICT.sub(lambda conflict: conflict[2], text)


def placing_options(generator_class: type[GeneratorInterface], folder: str) -> list[dict[str, Any]]:
    """The options that decided where the files in ``folder`` went when ``generator_class`` generated them, one dict for
    each output they can be (:meth:`GeneratorInterface._placing_options`): as the record has the files, or, in a folder
    without a record, as they are there.

    Raises:
        RegenerationError: The record cannot be used, or is of another generator.
    """
    record = _load_record(folder, generator_class.__name__)
    if record is not None and record["files"]:
        files = record["files"]
        return generator_class._placing_options(files, lambda rel: files[rel].decode("utf-8"))
    paths = []
    for root, dirs, names in walk_plain(folder):
        dirs[:] = sorted(name for name in dirs if name not in _NOT_OUTPUT)
        paths.extend(os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/") for name in sorted(names))
    return generator_class._placing_options(paths, lambda rel: text_on_disk(folder, rel) or "")


def _recorded(folder: str, key: str) -> str | None:
    path = os.path.join(folder, RECORD_FILENAME)
    if not os.path.lexists(path) or not is_plain_entry(path):
        return None
    try:
        value = json.loads(read_plain_text(path, root=folder, encoding="utf-8") or "").get(key)
    except (OSError, ValueError, AttributeError, RecursionError):
        return None
    return value if isinstance(value, str) else None


def move_output(folder: str, output_dir: str, inside: str, generator_name: str) -> None:
    """Move the generated ``folder``, with everything in it, to ``output_dir``; or to its folder ``inside``,
    when ``generator_name`` is a generator that writes the same files there (a web app its backend). The
    record moves along, so ``regenerate()`` of that generator keeps the edits; a folder without one (nothing
    was generated in it yet) is only moved.

    Raises:
        RegenerationError: The record of ``folder`` cannot be used; nothing was moved.
        OSError: The folder cannot be moved.
    """
    record = _load_record(folder, recorded_generator(folder))
    target = os.path.join(output_dir, inside) if inside else output_dir
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    os.rename(folder, target)
    if inside and record is not None:
        _save_record(output_dir, {f"{inside}/{rel}": content for rel, content in record["files"].items()},
                     [f"{inside}/{rel}" for rel in record["binaries"]],
                     [f"{inside}/{rel}" for rel in record["conflicted"]], generator_name)
        os.remove(os.path.join(target, RECORD_FILENAME))


def remove_leftovers(folder: str) -> None:
    """Remove the temp files a killed generation left beside the files the record of ``folder`` lists. No other
    generation may be writing there."""
    record = _load_record(folder, recorded_generator(folder)) or {"files": {}, "binaries": []}
    for inside in sorted({"", *(rel.rpartition("/")[0] for rel in (*record["files"], *record["binaries"]))}):
        remove_leftover_temps(os.path.join(folder, *inside.split("/")), root=folder)


def _inside(rel: str) -> bool:
    """A plain path inside the folder, whichever platform reads it, and not git's own."""
    return is_plain_relpath(rel) and ".git" not in (part.casefold() for part in rel.split("/"))


def _save_record(folder: str, files: dict[str, bytes], binaries: list[str], conflicted: list[str],
                 generator_name: str) -> None:
    text = _record_text(files, binaries, conflicted, generator_name)
    write_atomic_plain(os.path.join(folder, RECORD_FILENAME), text, root=folder, newline="")


def _record_text(files: dict[str, bytes], binaries: list[str], conflicted: list[str], generator_name: str) -> str:
    record = {"format": _RECORD_FORMAT, "generator": generator_name, _VERSION_KEY: get_besser_version(),
              "binaries": binaries, "conflicted": conflicted,
              "files": {rel: lf(content).decode("utf-8") for rel, content in files.items()}}
    return json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False)


def _first_record(generator: GeneratorInterface, output: dict[str, bytes]) -> str:
    """The record a first ``regenerate()`` writes of ``output``: its text files, and the names of the rest."""
    text = {rel: content for rel, content in output.items() if is_text(content)}
    return _record_text(generator._without_secrets(text), sorted(set(output) - set(text)), [],
                        type(generator).__name__)


def _log(folder: str, report: RegenerationReport) -> None:
    if report.merged:
        logger.warning("Merged the model's changes into edited files in %s: %s. A clean merge can still break, "
                       "so run your tests.", folder, ", ".join(report.merged))
    if report.conflicted:
        logger.warning("Conflicts to resolve in %s: %s", folder, ", ".join(report.conflicted))
    for paths, what in ((report.kept_removed_from_model, "the model no longer produces, and that may hold your work: kept"),
                        (report.kept_as_yours, "are yours now, and no longer generated: kept"),
                        (report.not_restored, "deleted, and the model changed them: left deleted"),
                        (report.not_merged, "clash with the model but cannot be merged as text: left as they were"),
                        (report.differs_from_model, "differ from this model's output, and read as edits from now on")):
        if paths:
            logger.warning("Files in %s %s: %s", folder, what, ", ".join(paths))
