"""Line-level authorship of a run's output, emitted as an Agent Trace record.

A Spec-Driven Agent run delivers code that is partly deterministic scaffold and
partly written by the LLM. This module tracks, for every line of every text
file in the workspace, who wrote it, and turns that into an
`Agent Trace <https://agent-trace.dev/>`_ record (``.agent-trace/<run id>.json``)
that ships with the download and the GitHub push.

Attribution is kept in ``.besser_attribution.json`` at the workspace root: one
short hash per line plus the contributor of that line. It is updated at three
points, and never by tracking individual edits:

* a BESSER generator writes files: those files are attributed to the generator
  as a whole (:func:`record_generated_files`);
* a run is seeded from a previous run or a GitHub import: lines that no longer
  match the stored state were edited by a person in between
  (:func:`seed_attribution`);
* the run is packaged: lines that differ from the stored state were written or
  modified by the LLM (:func:`reconcile_workspace`).

Each update diffs the file's current lines against its stored lines, so a line
keeps its contributor however often the file was edited, as long as the line
itself is unchanged. The state file holds only hashes and contributor labels,
never file content, so it can ride along with the GitHub push (a later
continue-from-GitHub run reads it back to detect human edits).

The workspace is written by model-authored commands, so every read and write
here goes through :mod:`~besser.utilities.workspace_fs`:
a link planted at the state file, a source file or ``.agent-trace/`` is never
followed. Parallel generator calls update the state concurrently; a module lock
serializes each load-update-save cycle. The state and the start state are sealed
(:mod:`~besser.spec_driven_agent.state.record_seal`): one a command changed is
refused like an unreadable one.
"""

from __future__ import annotations

import bisect
import difflib
import fnmatch
import hashlib
import json
import logging
import os
import re
import stat
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from besser.spec_driven_agent.state.project_files import walk_project
from besser.spec_driven_agent.state.record_seal import (
    CHANGED_OUTSIDE,
    matches_seal,
    remove_sealed,
    seal_lock,
    write_sealed,
)
from besser.utilities.workspace_fs import (
    is_text,
    is_plain_entry,
    open_plain,
    write_atomic_plain,
)
from besser.utilities.provenance import ATTRIBUTION_FILENAME, PROVENANCE_FILENAME, get_besser_version
from besser.utilities.secret_redaction import redact_text

logger = logging.getLogger(__name__)

TRACE_DIRNAME = ".agent-trace"
# Lists the folder's records, so a reader finds every run without opening each one.
TRACE_INDEX_FILENAME = "index.json"
# A record or index larger than this is not read for the index.
_MAX_RECORD_BYTES = 16 * 1024 * 1024
AGENT_TRACE_VERSION = "0.1"
AGENT_TRACE_MIME_TYPE = "application/vnd.agent-trace.record+json"
TOOL_NAME = "BESSER Spec-Driven Agent"
METADATA_KEY = "org.besser-pearl"

_STATE_VERSION = 1
_HASH_LEN = 12
# Files above this size, and files that are not UTF-8 text, are not attributed:
# a line-level trace of a minified bundle or a binary says nothing useful.
_MAX_FILE_BYTES = 2 * 1024 * 1024
# The line diff is quadratic on long repetitive files (60k lines took minutes);
# above this many lines it is split at unique lines first (``matching_lines``).
_MAX_DIFF_LINES = 5_000
# Work cap of that split, as a multiple of both sides' line counts: a file where each split peels
# off only a few lines (every line twice) re-examines almost all of it each time, which is
# quadratic. Past the cap the remaining stretches stay unmatched, i.e. credited as changed.
_DIFF_WORK_FACTOR = 8
# Never attributed: the trace itself, the provenance file, run internals.
_ALWAYS_SKIPPED_DIRS = {TRACE_DIRNAME, ".git"}
_ALWAYS_SKIPPED_FILES = {PROVENANCE_FILENAME}
# Written by a package manager, whoever ran it: never the model's or a person's lines.
_LOCK_FILES = frozenset({"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
                         "bun.lock", "poetry.lock", "Pipfile.lock", "uv.lock", "Cargo.lock",
                         "composer.lock", "Gemfile.lock", "go.sum"})
PACKAGE_MANAGER = "package_manager"
# The generator name of the lines packaging redacted a secret in.
SECRET_REDACTION = "secret_redaction"
# The generator-kind contributor of the lines a GitHub push writes (README title, .gitattributes).
PUSH_CONTRIBUTOR = "besser_push"
# The model source and project link a GitHub push adds after the run's state is saved: not run
# output, and attributing it would credit it to a human on continue-from-GitHub.
_SKIPPED_ROOT_DIRS = {"buml", ".besser"}
# The state at the start of a run (after its seed), for the run's churn; a run internal.
START_STATE_FILENAME = ".besser_attribution_start.json"
# How the state hashes a line, written beside its anchor for a reader without BESSER.
LINE_HASH_SCHEME = f"sha256 of the UTF-8 line without its line ending, first {_HASH_LEN} hex digits"
# Caps on what one record lists and on the earlier records a seed reads.
_MAX_NOT_ATTRIBUTED = 200
_MAX_SEED_RECORDS = 50
# Lines a seed hashes to match earlier records' ranges: the records may come from an imported repo.
_MAX_RESTORE_LINES = 2_000_000
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_LOGIN = re.compile(r"^[A-Za-z0-9-]{1,39}(\[bot\])?$")
_SAFE_SHA = re.compile(r"^[0-9a-f]{40}$")
_SAFE_DATE = re.compile(r"^[0-9T:.+Z-]{10,32}$")

# Generator tools run in parallel threads and each one loads, updates and saves
# the state: without the lock, the last save drops the others' files, which
# packaging then credits to the AI. Re-entrant: seeding reconciles under it.
_STATE_LOCK = threading.RLock()


class AttributionStateError(Exception):
    """The workspace has an attribution state that cannot be trusted.

    Raised for an unreadable or malformed state file, a link planted in its
    place, a state marked broken after a failed update, or a sealed state
    changed outside the harness. A record built on
    it would credit someone else's lines to whoever writes next.
    ``reason`` says why without naming a path, so a run record may carry it.
    """

    def __init__(self, message: str, reason: str = "unreadable or malformed") -> None:
        super().__init__(message)
        self.reason = reason

# Contributor kinds, recorded in the state file (``kind``) and mapped onto the
# Agent Trace contributor types when the record is built.
KIND_GENERATOR = "generator"
KIND_AI = "ai"
KIND_HUMAN = "human"
KIND_UNKNOWN = "unknown"
# Another AI coding tool, named by a commit's trailers (an Agent Trace ``ai`` contributor).
KIND_AI_EXTERNAL = "ai_external"
# The counts a record reports per author: the kinds, with lock-file lines on their own.
KIND_PACKAGE_MANAGER = PACKAGE_MANAGER
_BUCKETS = (KIND_GENERATOR, KIND_AI, KIND_HUMAN, KIND_UNKNOWN, KIND_PACKAGE_MANAGER, KIND_AI_EXTERNAL)
# Contributor fields the record repeats under its namespace.
_EXPORTED_FIELDS = ("generator", "besser_version", "login", "commit_sha", "committed_at", "tool",
                    "matched_from_trace")


def generator_contributor(name: str, besser_version: Optional[str] = None) -> dict:
    """A deterministic BESSER generator (``unknown`` in the Agent Trace record)."""
    contributor = {"kind": KIND_GENERATOR, "generator": str(name)}
    if besser_version:
        contributor["besser_version"] = str(besser_version)
    return contributor


def ai_contributor(model_id: Optional[str], run_id: Optional[str] = None) -> dict:
    """The LLM of one run."""
    contributor: dict[str, Any] = {"kind": KIND_AI}
    if model_id:
        contributor["model_id"] = str(model_id)[:250]
    if run_id:
        contributor["run_id"] = str(run_id)
    return contributor


def human_contributor() -> dict:
    """A person who edited the code between two runs."""
    return {"kind": KIND_HUMAN}


def unknown_contributor() -> dict:
    """Code that was already there, with no attribution on record."""
    return {"kind": KIND_UNKNOWN}


def bucket(contributor: dict) -> str:
    """The count a contributor's lines go to: its kind, or ``package_manager`` for lock files."""
    kind = contributor.get("kind")
    if kind == KIND_GENERATOR and contributor.get("generator") == PACKAGE_MANAGER:
        return KIND_PACKAGE_MANAGER
    return kind if kind in _BUCKETS else KIND_UNKNOWN


# Providers whose model ids are public vendor names. Any other route (free, sponsored,
# pia, gateway, local) publishes only a model the server already shows for it.
_PUBLIC_MODEL_PROVIDERS = frozenset({"anthropic", "openai", "mistral", "nebius"})
_SAFE_MODEL_ID = re.compile(r"^[A-Za-z0-9._:/@-]{1,100}$")


def normalize_model_id(provider: Optional[str], model: Optional[str]) -> Optional[str]:
    """The model label a pushed file may carry: ``provider/model-name`` (models.dev
    convention) for a public provider; for any other route ``route/model-name`` when the
    server already shows that model for the route (``public_model_id``), else the bare route name.

    The label lands in the user's repo, so a model the route does not show and a value that
    is not a plain id (free text could hold a pasted key) never publish the model id.
    """
    model = (model or "").strip()
    if not model:
        return None
    provider = (provider or "").strip().lower()
    if provider not in _PUBLIC_MODEL_PROVIDERS:
        # Deferred: the provider module imports this one's importers.
        from besser.spec_driven_agent.providers.llm_client import public_model_id
        shown = public_model_id(provider, model) if provider else None
        label = f"{provider}/{shown}" if shown else ""
        if label and _SAFE_MODEL_ID.match(label) and redact_text(label)[0] == label:
            return label
        return provider or None
    if not _SAFE_MODEL_ID.match(model) or redact_text(model)[0] != model:
        return provider
    return model if "/" in model else f"{provider}/{model}"


def _line_hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:_HASH_LEN]


def read_text_bytes(workspace: str, rel: str) -> Optional[bytes]:
    """The file's content, or None when it is not attributable
    (absent, a link or reached through one, special, too large, or not text)."""
    try:
        with open_plain(os.path.join(workspace, rel), "rb", root=workspace) as handle:
            if os.fstat(handle.fileno()).st_size > _MAX_FILE_BYTES:
                return None
            data = handle.read()
    except OSError:
        return None
    return data if is_text(data) else None


def read_text_lines(workspace: str, rel: str) -> Optional[list[str]]:
    """The file's lines without line endings, or None when it is not attributable (see :func:`read_text_bytes`)."""
    data = read_text_bytes(workspace, rel)
    return None if data is None else data.decode("utf-8").splitlines()


def line_hashes(lines: list[str]) -> list[str]:
    """The hash attribution stores for each line."""
    return [_line_hash(line) for line in lines]


def _content_hash(lines: list[str]) -> str:
    return "sha256:" + hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def has_ranges(text: str, ranges: list[dict]) -> bool:
    """Whether ``text`` is the file a trace record describes with ``ranges``: every line hashes as recorded."""
    lines = text.splitlines()
    return sum(r["end_line"] - r["start_line"] + 1 for r in ranges) == len(lines) and all(
        _content_hash(lines[r["start_line"] - 1:r["end_line"]]) == r["content_hash"] for r in ranges)


class AttributionState:
    """Per-line contributors for the files of one workspace."""

    def __init__(self) -> None:
        self.contributors: list[dict] = []
        # rel path -> (line hashes, contributor index per line)
        self.files: dict[str, tuple[list[str], list[int]]] = {}
        # Files that are, line for line, what a generator wrote: recorded whole, nothing added or removed since.
        self.untouched: set[str] = set()
        # new path -> the path its lines were carried from, since the run's seed.
        self.moved: dict[str, str] = {}
        # What the stored file was anchored to (:func:`anchor_attribution`); never written back by ``save``.
        self.anchor: dict = {}
        # rel path -> sha256 of a file with no lines here (binary or too large); the start state's only.
        self.unattributed_sha256: dict[str, str] = {}

    # -- persistence -------------------------------------------------------

    @classmethod
    def load(cls, workspace: str, name: str = ATTRIBUTION_FILENAME) -> Optional["AttributionState"]:
        """The workspace's stored state, or None when there is none.

        Raises :class:`AttributionStateError` when a state is there but cannot
        be trusted, rather than silently starting over.
        """
        with seal_lock():
            return cls._load(workspace, name)

    @classmethod
    def _load(cls, workspace: str, name: str) -> Optional["AttributionState"]:
        path = os.path.join(workspace, name)
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            if not matches_seal(workspace, name, None):
                raise AttributionStateError(f"{path} was removed outside BESSER", CHANGED_OUTSIDE) from None
            return None
        except OSError as exc:
            raise AttributionStateError(f"cannot stat {path}: {exc}", "unreadable") from exc
        if not stat.S_ISREG(mode):
            raise AttributionStateError(f"not a regular file (link or special): {path}", "not a regular file")
        try:
            with open_plain(path, "rb", root=workspace) as handle:
                raw = handle.read()
            if not matches_seal(workspace, name, raw):
                raise AttributionStateError(f"{path} differs from what BESSER wrote", CHANGED_OUTSIDE)
            state = cls._from_payload(json.loads(raw.decode("utf-8")))
        except AttributionStateError:
            raise
        except Exception as exc:
            raise AttributionStateError(f"unreadable attribution state at {path}: {exc}") from exc
        if state is None:
            raise AttributionStateError(f"malformed attribution state at {path}")
        return state

    @classmethod
    def _from_payload(cls, data: Any) -> Optional["AttributionState"]:
        """The state a parsed state file describes, or None when it is malformed."""
        if data.get("broken"):
            raise AttributionStateError("attribution state was marked broken by a failed update",
                                        "marked broken by a failed update")
        state = cls()
        contributors = data["contributors"]
        if not isinstance(contributors, list) or not all(
            isinstance(c, dict) and c.get("kind") for c in contributors
        ):
            return None
        state.contributors = contributors
        for rel, entry in data["files"].items():
            hashes_blob = entry["hashes"]
            if not isinstance(hashes_blob, str) or len(hashes_blob) % _HASH_LEN:
                return None
            hashes = [
                hashes_blob[i:i + _HASH_LEN]
                for i in range(0, len(hashes_blob), _HASH_LEN)
            ]
            runs = entry["runs"]
            # The file may come from an imported repo: check the counts
            # before allocating them.
            if not isinstance(runs, list) or not all(
                isinstance(run, list) and len(run) == 2
                and all(type(n) is int for n in run)
                and 0 <= run[0] < len(contributors) and run[1] >= 0
                for run in runs
            ) or sum(count for _, count in runs) != len(hashes):
                return None
            owners: list[int] = []
            for index, count in runs:
                owners.extend([index] * count)
            state.files[str(rel)] = (hashes, owners)
        moved = data.get("moved")
        if isinstance(moved, dict):
            state.moved = {new: old for new, old in moved.items()
                           if isinstance(old, str) and new in state.files}
        untouched = data.get("untouched")  # absent in a state written before 9.1.0: nothing is known untouched
        if isinstance(untouched, list):
            state.untouched = {rel for rel in untouched if isinstance(rel, str) and rel in state.files}
        unattributed = data.get("unattributed_sha256")
        if isinstance(unattributed, dict):
            state.unattributed_sha256 = {rel: h for rel, h in unattributed.items() if isinstance(h, str)}
        run_id = data.get("run_id")
        if isinstance(run_id, str) and _SAFE_RUN_ID.match(run_id):
            state.anchor = {"run_id": run_id}
        return state

    def save(self, workspace: str, anchor: Optional[dict] = None, name: str = ATTRIBUTION_FILENAME) -> None:
        """Write the state; ``anchor`` (run id, base commit, whole-file hashes) only when given,
        since any other update describes a tree the anchor does not."""
        files: dict[str, dict] = {}
        for rel in sorted(self.files):
            hashes, owners = self.files[rel]
            files[rel] = {"hashes": "".join(hashes), "runs": _run_lengths(owners)}
        used = sorted({i for _, owners in self.files.values() for i in owners})
        # Drop contributors no line refers to any more, renumbering the runs.
        remap = {old: new for new, old in enumerate(used)}
        for entry in files.values():
            entry["runs"] = [[remap[i], n] for i, n in entry["runs"]]
        payload = {
            "version": _STATE_VERSION,
            "contributors": [self.contributors[i] for i in used],
            "files": files,
        }
        untouched = sorted(self.untouched & set(files))
        if untouched:
            payload["untouched"] = untouched
        moved = {new: old for new, old in self.moved.items() if new in files}
        if moved:
            payload["moved"] = moved
        if self.unattributed_sha256:
            payload["unattributed_sha256"] = dict(sorted(self.unattributed_sha256.items()))
        if anchor:
            payload.update(anchor, line_hash=LINE_HASH_SCHEME)
        # ``trusted`` None: a state that came with an app from outside stays untrusted, whatever this run adds.
        write_sealed(workspace, name, json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"),
                     trusted=None)

    # -- updates -----------------------------------------------------------

    def contributor_index(self, contributor: dict) -> int:
        for index, existing in enumerate(self.contributors):
            if existing == contributor:
                return index
        self.contributors.append(dict(contributor))
        return len(self.contributors) - 1

    def set_file(self, rel: str, lines: list[str], contributor: dict) -> None:
        """Attribute every line of ``rel`` to ``contributor``."""
        index = self.contributor_index(contributor)
        self.files[rel] = ([_line_hash(line) for line in lines], [index] * len(lines))
        (self.untouched.add if contributor.get("kind") == KIND_GENERATOR else self.untouched.discard)(rel)

    def reconcile_file(self, rel: str, lines: list[str], contributor: dict) -> int:
        """Keep the contributor of unchanged lines; give the rest to ``contributor``.

        Returns the number of lines newly attributed to ``contributor``.
        """
        new_hashes = [_line_hash(line) for line in lines]
        old = self.files.get(rel)
        index = self.contributor_index(contributor)
        if old is None:
            self.files[rel] = (new_hashes, [index] * len(new_hashes))
            return len(new_hashes)
        old_hashes, old_owners = old
        if old_hashes == new_hashes:
            return 0
        owners, kept = _carry_owners(old_hashes, old_owners, new_hashes, index)
        self.files[rel] = (new_hashes, owners)
        self.untouched.discard(rel)
        return len(new_hashes) - kept

    def credit_installed(self, folders: Iterable[str], written: Iterable[str]) -> None:
        """Give the AI's lines in ``folders``, which commands filled, to ``PACKAGE_MANAGER``, but for
        the files a write tool of the run wrote (``written``)."""
        prefixes = tuple(f"{folder}/" for folder in folders)
        installer = self.contributor_index(generator_contributor(PACKAGE_MANAGER)) if prefixes else 0
        for rel, (hashes, owners) in self.files.items():
            if rel.startswith(prefixes) and rel not in written:
                self.files[rel] = (hashes, [installer if bucket(self.contributors[owner]) == KIND_AI else owner
                                            for owner in owners])

    def is_untouched(self, rel: str, lines: list[str]) -> bool:
        """Whether ``rel``, now ``lines``, is exactly what a generator wrote."""
        return rel in self.untouched and self.files[rel][0] == line_hashes(lines)

    def owners_of(self, rel: str, lines: list[str]) -> list[int]:
        """The contributor index of each of ``lines``, ``rel`` as it is now; ``-1`` for a
        line changed since the state was recorded. The state itself is not updated."""
        new_hashes = line_hashes(lines)
        if rel not in self.files:
            return [-1] * len(new_hashes)
        old_hashes, old_owners = self.files[rel]
        return _carry_owners(old_hashes, old_owners, new_hashes, -1)[0]


def _carry_owners(
    old_hashes: list[str], old_owners: list[int], new_hashes: list[str], fill: int
) -> tuple[list[int], int]:
    """New lines' owners: unchanged lines keep theirs, the rest get ``fill``; also the count kept."""
    owners = [fill] * len(new_hashes)
    kept = 0
    for a, b, size in matching_lines(old_hashes, new_hashes):
        for offset in range(size):
            owners[b + offset] = old_owners[a + offset]
        kept += size
    return owners, kept


def matching_lines(old: list[str], new: list[str]) -> list[tuple[int, int, int]]:
    """The unchanged lines of ``old`` in ``new`` as ``(a, b, size)`` blocks, in order,
    ending with ``(len(old), len(new), 0)``.

    A line diff of files over ``_MAX_DIFF_LINES`` is too slow, so those are split first
    (a patience diff): the unchanged first and last lines match, the lines that occur once
    in each side anchor the rest, and each stretch between anchors is split the same way
    until it is small enough to diff. A long stretch without such a line stays unmatched, and
    so does every stretch left once ``_DIFF_WORK_FACTOR`` times the input has been examined.
    """
    if max(len(old), len(new)) <= _MAX_DIFF_LINES:
        return difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    return _matching_blocks_and_work(old, new)[0]


def _matching_blocks_and_work(old: list[str], new: list[str]) -> tuple[list[tuple[int, int, int]], int]:
    """``matching_lines`` of files over ``_MAX_DIFF_LINES``, and the lines its stretches examined."""
    blocks: list[tuple[int, int, int]] = []
    stretches = [(0, len(old), 0, len(new))]
    budget, work, skipped = _DIFF_WORK_FACTOR * (len(old) + len(new)), 0, 0
    while stretches:
        a_lo, a_hi, b_lo, b_hi = stretches.pop()
        if work > budget:
            skipped += 1
            continue
        work += (a_hi - a_lo) + (b_hi - b_lo)
        head = 0
        while a_lo + head < a_hi and b_lo + head < b_hi and old[a_lo + head] == new[b_lo + head]:
            head += 1
        tail = 0
        while a_lo + head < a_hi - tail and b_lo + head < b_hi - tail and old[a_hi - 1 - tail] == new[b_hi - 1 - tail]:
            tail += 1
        blocks += [(a_lo, b_lo, head), (a_hi - tail, b_hi - tail, tail)]
        a_lo, b_lo, a_hi, b_hi = a_lo + head, b_lo + head, a_hi - tail, b_hi - tail
        if a_lo == a_hi or b_lo == b_hi:
            continue
        if max(a_hi - a_lo, b_hi - b_lo) <= _MAX_DIFF_LINES:
            matcher = difflib.SequenceMatcher(None, old[a_lo:a_hi], new[b_lo:b_hi], autojunk=False)
            blocks += [(a_lo + a, b_lo + b, size) for a, b, size in matcher.get_matching_blocks()]
            continue
        anchors = _unique_anchors(old, a_lo, a_hi, new, b_lo, b_hi)
        if not anchors:
            continue
        for a, b in anchors:
            stretches.append((a_lo, a, b_lo, b))
            blocks.append((a, b, 1))
            a_lo, b_lo = a + 1, b + 1
        stretches.append((a_lo, a_hi, b_lo, b_hi))
    merged: list[tuple[int, int, int]] = []
    for a, b, size in sorted(block for block in blocks if block[2]):
        if merged and merged[-1][0] + merged[-1][2] == a and merged[-1][1] + merged[-1][2] == b:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + size)
        else:
            merged.append((a, b, size))
    if skipped:
        logger.warning("Line attribution: diff work cap reached on a %d-line file; %d stretch(es) left "
                       "unmatched and credited as changed", max(len(old), len(new)), skipped)
    return merged + [(len(old), len(new), 0)], work


def _unique_anchors(old: list[str], a_lo: int, a_hi: int,
                    new: list[str], b_lo: int, b_hi: int) -> list[tuple[int, int]]:
    """``(a, b)`` of the lines that occur once in each stretch, the longest run in order in both."""
    old_count = Counter(old[a_lo:a_hi])
    new_at: dict[str, int] = {}
    for b in range(b_lo, b_hi):
        line = new[b]
        new_at[line] = -1 if line in new_at else b
    pairs = [(a, new_at[old[a]]) for a in range(a_lo, a_hi)
             if old_count[old[a]] == 1 and new_at.get(old[a], -1) >= 0]
    # Longest increasing run of ``b`` (patience sorting): each pile's top, and each pair's predecessor.
    tops: list[int] = []
    top_index: list[int] = []
    previous = [-1] * len(pairs)
    for index, (_, b) in enumerate(pairs):
        pile = bisect.bisect_left(tops, b)
        if pile == len(tops):
            tops.append(b)
            top_index.append(index)
        else:
            tops[pile], top_index[pile] = b, index
        previous[index] = top_index[pile - 1] if pile else -1
    run, index = [], top_index[-1] if top_index else -1
    while index >= 0:
        run.append(pairs[index])
        index = previous[index]
    return run[::-1]


def split_installed(state: AttributionState) -> tuple[set[str], set[str], bool]:
    """``(files an earlier run's commands may have put there, files of the app, whether the first are certain)``,
    by who wrote their lines.

    The first are those a run credited to ``PACKAGE_MANAGER`` (:meth:`AttributionState.credit_installed`).
    A state from before that credit has none, so there they are the files an AI run wrote alone, which
    the app's own can be too. Empty files and lock files are in neither."""
    authors = {}
    for rel, (_, owners) in state.files.items():
        if rel.rsplit("/", 1)[-1] not in _LOCK_FILES:
            authors[rel] = {bucket(state.contributors[owner]) for owner in set(owners)
                            if state.contributors[owner].get("generator") != SECRET_REDACTION}
    credited = {rel for rel, kinds in authors.items() if kinds == {PACKAGE_MANAGER}}
    installed = credited or {rel for rel, kinds in authors.items() if kinds == {KIND_AI}}
    return installed, {rel for rel, kinds in authors.items() if kinds and rel not in installed}, bool(credited)


def _run_lengths(owners: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for owner in owners:
        if runs and runs[-1][0] == owner:
            runs[-1][1] += 1
        else:
            runs.append([owner, 1])
    return runs


def _skipped_file(name: str, file_globs: list[str]) -> bool:
    return (
        name.startswith(".besser_")
        or name in _ALWAYS_SKIPPED_FILES
        or any(fnmatch.fnmatch(name, pattern) for pattern in file_globs)
    )


def iter_attributable_files(
    workspace: str, excluded: Optional[Iterable[str]] = None
) -> Iterable[str]:
    """Workspace-relative paths (``/``-separated) of the files a trace covers.

    ``excluded`` holds directory names and file globs, the same set the
    packaging walk uses; internals, the trace directory, the provenance
    file and the pushed model source (``buml/``) are always skipped.
    """
    excluded_set = set(excluded or ()) | _ALWAYS_SKIPPED_DIRS
    file_globs = [p for p in excluded_set if "*" in p or "?" in p]
    for root, dirs, names in walk_project(workspace, excluded_set):
        dirs[:] = sorted(
            d for d in dirs
            if d not in excluded_set
            and not (root == workspace and d in _SKIPPED_ROOT_DIRS)
            and not d.startswith(".besser_")
        )
        for name in sorted(names):
            if _skipped_file(name, file_globs):
                continue
            yield os.path.relpath(os.path.join(root, name), workspace).replace(os.sep, "/")


def _load_or_new(workspace: str) -> AttributionState:
    return AttributionState.load(workspace) or AttributionState()


def _mark_broken(workspace: str) -> None:
    """Replace the state with a marker that makes every later load fail.

    A failed generator update leaves the state without that generator's
    files, so the packaging reconcile would credit them to the AI; the marker
    makes the run drop its record instead.
    """
    try:
        write_sealed(workspace, ATTRIBUTION_FILENAME,
                     json.dumps({"version": _STATE_VERSION, "broken": True}).encode("utf-8"))
    except OSError:
        logger.warning("Could not mark the attribution state of %s broken", workspace, exc_info=True)


def discard_attribution(workspace: str) -> None:
    """Remove the workspace's attribution state (a link there is removed, not followed)."""
    try:
        remove_sealed(workspace, ATTRIBUTION_FILENAME)
    except OSError:
        logger.warning("Could not remove the attribution state of %s", workspace, exc_info=True)


def record_generated_files(
    workspace: str,
    rel_paths: Iterable[str],
    generator: str,
    besser_version: Optional[str] = None,
) -> None:
    """Attribute the files a BESSER generator just wrote to that generator.

    Best-effort: attribution never breaks a generator call. On failure the
    state is marked broken, so the run ships no record rather than a wrong one.
    """
    with _STATE_LOCK:
        try:
            state = _load_or_new(workspace)
            contributor = generator_contributor(generator, besser_version)
            for rel in rel_paths:
                rel = str(rel).replace("\\", "/")
                if rel.split("/", 1)[0] in _ALWAYS_SKIPPED_DIRS:
                    continue
                lines = read_text_lines(workspace, rel)
                if lines is None:
                    state.files.pop(rel, None)
                else:
                    state.set_file(rel, lines, contributor)
            state.save(workspace)
        except AttributionStateError as exc:
            logger.warning("Generator attribution skipped: %s", exc)
        except Exception:
            logger.warning("Recording generator attribution failed", exc_info=True)
            _mark_broken(workspace)


def record_merged_files(
    workspace: str,
    rel_paths: Iterable[str],
    moves: dict[str, str],
    generator: str,
    besser_version: Optional[str] = None,
) -> None:
    """Attribute the lines a merge brought into edited generated files to the generator.

    The other lines keep their contributor; a file moved by a class rename
    (``moves``: old path -> new path) keeps its old path's record. Without a
    state there is nothing to keep, so nothing is recorded.
    """
    with _STATE_LOCK:
        try:
            state = AttributionState.load(workspace)
            if state is None:
                return
            for old, new in moves.items():
                if old in state.files:
                    _move(state, old, new)
            _reconcile(state, workspace, generator_contributor(generator, besser_version), None, rel_paths)
        except AttributionStateError as exc:
            logger.warning("Merge attribution skipped: %s", exc)
        except Exception:
            logger.warning("Recording merge attribution failed", exc_info=True)
            _mark_broken(workspace)


def reconcile_workspace(
    workspace: str,
    contributor: dict,
    excluded: Optional[Iterable[str]] = None,
    paths: Optional[Iterable[str]] = None,
) -> AttributionState:
    """Give every changed or new line in the workspace to ``contributor``.

    With ``paths``, only those files are reconciled. Files that are gone (or
    no longer attributable) are dropped from the state. Saves and returns the
    state. Raises :class:`AttributionStateError` when the stored state cannot
    be trusted.
    """
    with _STATE_LOCK:
        return _reconcile(_load_or_new(workspace), workspace, contributor, excluded, paths)


def _reconcile(
    state: AttributionState,
    workspace: str,
    contributor: dict,
    excluded: Optional[Iterable[str]],
    paths: Optional[Iterable[str]],
    save: bool = True,
) -> AttributionState:
    if paths is None:
        current = set(iter_attributable_files(workspace, excluded))
        gone = [rel for rel in state.files if rel not in current]
        _carry_moves(state, workspace, gone, sorted(rel for rel in current if rel not in state.files))
        for rel in gone:
            state.files.pop(rel, None)
        targets: Iterable[str] = sorted(current)
    else:
        targets = sorted({str(p).replace("\\", "/") for p in paths})
    lock_file_contributor = generator_contributor(PACKAGE_MANAGER)
    for rel in targets:
        lines = read_text_lines(workspace, rel)
        if lines is None:
            state.files.pop(rel, None)
            continue
        is_lock_file = rel.rsplit("/", 1)[-1] in _LOCK_FILES
        state.reconcile_file(rel, lines, lock_file_contributor if is_lock_file else contributor)
    if save:
        state.save(workspace)
    return state


def _move(state: AttributionState, old: str, new: str) -> None:
    """Carry ``old``'s lines and their contributors to ``new``, remembering where they came from."""
    state.files[new] = state.files.pop(old)
    state.untouched.discard(old)
    state.moved[new] = state.moved.pop(old, old)


def _carry_moves(state: AttributionState, workspace: str, gone: list[str], new: list[str]) -> None:
    """Give each new path the record of a gone path with the same content (a move or rename)."""
    by_content: dict[tuple, list[str]] = {}
    for rel in sorted(gone):
        hashes = state.files[rel][0]
        if hashes:
            by_content.setdefault(tuple(hashes), []).append(rel)
    if not by_content:
        return
    for rel in new:
        lines = read_text_lines(workspace, rel)
        sources = by_content.get(tuple(line_hashes(lines))) if lines else None
        if sources:
            _move(state, sources.pop(0), rel)


@contextmanager
def harness_writes(workspace: str, name: str, excluded: Optional[Iterable[str]] = None, *, create: bool = True):
    """Attribute the lines the enclosed harness step writes to ``name``, a generator-kind contributor.

    Lines the model changed before the step and that the step kept are left unrecorded, so the
    packaging reconcile still gives them to the AI. Best-effort, like :func:`record_generated_files`.
    With ``create=False`` a workspace without a state is left without one (a GitHub push of a
    run whose attribution failed: a state of the push's lines alone would make the rest human).
    """
    try:
        before = {rel: read_text_lines(workspace, rel) for rel in iter_attributable_files(workspace, excluded)}
    except Exception:
        logger.warning("Reading the workspace before a harness step failed", exc_info=True)
        before = None
    yield
    with _STATE_LOCK:
        try:
            if before is None:
                raise RuntimeError("no snapshot of the workspace before the harness step")
            loaded = AttributionState.load(workspace)
            if loaded is None and not create:
                return
            state = loaded or AttributionState()
            index = state.contributor_index(generator_contributor(name, get_besser_version()))
            changed = False
            for rel in iter_attributable_files(workspace, excluded):
                after = read_text_lines(workspace, rel)
                previous = before.get(rel)
                if after is None or after == previous:
                    continue
                # -1: a line the model wrote that the state has not recorded yet.
                prior = state.owners_of(rel, previous) if previous is not None else []
                if previous is not None and not state.is_untouched(rel, previous):
                    state.untouched.discard(rel)
                hashes = line_hashes(after)
                owners, _ = _carry_owners(line_hashes(previous or []), prior, hashes, index)
                state.files[rel] = ([h for h, o in zip(hashes, owners) if o != -1],
                                    [o for o in owners if o != -1])
                changed = True
            if changed:
                state.save(workspace)
        except AttributionStateError as exc:
            logger.warning("Harness attribution skipped: %s", exc)
        except Exception:
            logger.warning("Recording harness attribution failed", exc_info=True)
            _mark_broken(workspace)


def seed_attribution(
    workspace: str, excluded: Optional[Iterable[str]] = None, authors: Optional[dict[str, dict]] = None,
) -> bool:
    """Bring a freshly seeded workspace's attribution up to date (see :func:`seed_attribution_status`).

    Returns False when attribution failed: the run must then ship no record,
    or the person's edits would be credited to the AI.
    """
    return seed_attribution_status(workspace, excluded, authors)["status"] != "failed"


def seed_attribution_status(
    workspace: str, excluded: Optional[Iterable[str]] = None, authors: Optional[dict[str, dict]] = None,
) -> dict:
    """Bring a freshly seeded workspace's attribution up to date, and say how.

    The seed carries the previous run's state when it has one (a run seeded
    from an earlier run, or a GitHub repo a run was pushed to): any line that
    no longer matches it was edited by a person in between, credited to the
    commit author ``authors`` names for its path (:func:`authors_from_commits`)
    or to an anonymous person. A seed without a state (a repo pushed before
    attribution existed), or with one that cannot be trusted, has no record
    of who wrote anything, so its lines are ``unknown``. Either way a line
    range an earlier Agent Trace record in the workspace names, with the same
    content at the same lines, keeps that record's author.

    Returns ``{"status": "ok"|"reset_unknown"|"untrusted_state"|"failed", "reason",
    "previous_state_run_id"}``. The state as seeded is also kept as the run's start,
    which its churn is measured from.
    """
    with _STATE_LOCK:
        try:
            status: dict[str, Any] = {"status": "ok", "reason": None, "previous_state_run_id": None}
            try:
                state = AttributionState.load(workspace)
            except AttributionStateError as exc:
                logger.warning("Seed attribution state ignored: %s", exc)
                state = None
                status.update(status="untrusted_state", reason=exc.reason)
            if state is None:
                if status["status"] == "ok":
                    status.update(status="reset_unknown", reason="the seed has no attribution state")
                state = AttributionState()
            status["previous_state_run_id"] = state.anchor.get("run_id")
            state.moved = {}
            default = human_contributor() if status["status"] == "ok" else unknown_contributor()
            pending = {"kind": "seed pending"}
            _reconcile(state, workspace, pending, excluded, None, save=False)
            pending_index = state.contributor_index(pending)
            _restore_from_traces(state, workspace, pending_index)
            _assign_pending(state, pending_index, default, authors or {})
            state.save(workspace)
            state.unattributed_sha256 = unattributed_sha256(workspace, state, excluded)
            state.save(workspace, name=START_STATE_FILENAME)
            return status
        except Exception:
            logger.warning("Seeding attribution failed", exc_info=True)
            return {"status": "failed", "reason": "seeding the attribution failed", "previous_state_run_id": None}


def _assign_pending(state: AttributionState, pending: int, default: dict, authors: dict[str, dict]) -> None:
    """Give the lines the seed found changed to the author of their path, else to ``default``."""
    for rel, (hashes, owners) in state.files.items():
        if pending in owners:
            index = state.contributor_index(authors.get(rel) or default)
            state.files[rel] = (hashes, [index if owner == pending else owner for owner in owners])


def _trace_records(workspace: str) -> list[tuple[str, dict]]:
    """The workspace's Agent Trace records as ``(run id, record)``, oldest first (the newest ``_MAX_SEED_RECORDS``)."""
    directory = os.path.join(workspace, TRACE_DIRNAME)
    if not is_plain_entry(directory) or not os.path.isdir(directory):
        return []
    records = []
    for name in os.listdir(directory):
        run_id = name[:-len(".json")]
        if not name.endswith(".json") or name == TRACE_INDEX_FILENAME or not _SAFE_RUN_ID.match(run_id):
            continue
        record = _read_json(os.path.join(directory, name), workspace)
        if isinstance(record, dict) and isinstance(record.get("files"), list):
            timestamp = record.get("timestamp")
            records.append((timestamp if isinstance(timestamp, str) else "", run_id, record))
    records.sort(key=lambda item: (item[0], item[1]))
    return [(run_id, record) for _, run_id, record in records[-_MAX_SEED_RECORDS:]]


def _contributor_from_trace(conversation: Any, run_id: str) -> Optional[dict]:
    """The state contributor a record's conversation names, or None when it names none it can be trusted on.

    The record may come from an imported repo: only plain ids are taken from it.
    """
    if not isinstance(conversation, dict) or not isinstance(conversation.get("contributor"), dict):
        return None
    contributor = conversation["contributor"]
    related = conversation.get("related") if isinstance(conversation.get("related"), list) else []
    urls = [r.get("url") for r in related if isinstance(r, dict) and isinstance(r.get("url"), str)]
    kind = contributor.get("type")
    # Another AI tool and a named author are told apart only under BESSER's namespace.
    meta = contributor.get(METADATA_KEY) if isinstance(contributor.get(METADATA_KEY), dict) else {}
    named = {key: meta[key] for key, pattern in (("tool", _SAFE_NAME), ("login", _SAFE_LOGIN))
             if isinstance(meta.get(key), str) and pattern.match(meta[key])}
    if kind == "ai" and meta.get("kind") == KIND_AI_EXTERNAL and "tool" in named:
        found = {"kind": KIND_AI_EXTERNAL, **named}
    elif kind == "ai":
        model_id = contributor.get("model_id")
        sessions = [u[len("urn:besser:run:"):] for u in urls if u.startswith("urn:besser:run:")]
        found = ai_contributor(model_id if isinstance(model_id, str) and _SAFE_MODEL_ID.match(model_id) else None,
                               sessions[0] if sessions and _SAFE_RUN_ID.match(sessions[0]) else None)
    elif kind == "human":
        found = {**human_contributor(), **{k: v for k, v in named.items() if k == "login"}}
    else:
        refs = [u[len("urn:besser:generator:"):] for u in urls if u.startswith("urn:besser:generator:")]
        name, _, version = refs[0].partition("@") if refs else ("", "", "")
        if not _SAFE_NAME.match(name):
            return None
        found = generator_contributor(name, version if _SAFE_NAME.match(version) else None)
    found["matched_from_trace"] = run_id
    return found


def _restore_from_traces(state: AttributionState, workspace: str, pending: int) -> None:
    """Give lines the seed found changed back to the author an earlier record names for them.

    A range counts only when the file holds the same content at the same lines
    (its ``content_hash``); the newest record wins. Agent output that came back
    through a hand push, with a state that lost the file, so keeps its author.
    """
    # rel -> (lines, which lines the seed found changed)
    seen: dict[str, tuple[Optional[list[str]], list[bool]]] = {}
    budget = _MAX_RESTORE_LINES
    for run_id, record in _trace_records(workspace):
        for entry in record["files"]:
            rel = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(rel, str) or rel not in state.files:
                continue
            if rel not in seen:
                seen[rel] = (read_text_lines(workspace, rel), [o == pending for o in state.files[rel][1]])
            lines, changed = seen[rel]
            conversations = entry.get("conversations")
            if lines is None or not any(changed) or not isinstance(conversations, list):
                continue
            hashes, owners = state.files[rel]
            for conversation in conversations:
                ranges = conversation.get("ranges") if isinstance(conversation, dict) else None
                contributor = _contributor_from_trace(conversation, run_id) if isinstance(ranges, list) else None
                if contributor is None:
                    continue
                index = None
                for span in ranges:
                    start, end = (span.get("start_line"), span.get("end_line")) if isinstance(span, dict) else (0, 0)
                    if not (type(start) is int and type(end) is int and 1 <= start <= end <= len(lines)):
                        continue
                    budget -= end - start + 1
                    if budget < 0:
                        logger.warning("Seed stopped matching earlier Agent Trace records: over %d lines",
                                       _MAX_RESTORE_LINES)
                        return
                    if span.get("content_hash") != _content_hash(lines[start - 1:end]):
                        continue
                    index = state.contributor_index(contributor) if index is None else index
                    for i in range(start - 1, end):
                        if changed[i]:
                            owners[i] = index
            state.files[rel] = (hashes, owners)


def authors_from_commits(commits: Any) -> dict[str, dict]:
    """``path -> contributor`` for the paths the commits since a repo's last run changed.

    ``commits`` are the import's ``commits_since_run`` entries, each with ``sha``,
    ``committed_at``, ``contributor`` (``kind`` human or ai_external, ``login``,
    ``tool``) and ``files``, oldest first. A path changed by one author gets that
    author with the latest commit that changed it; a path two authors changed is
    left out, so it stays an anonymous person's: the commits do not say which line is whose.
    Commits BESSER pushed (``kind`` besser) are not a person's and are skipped.
    """
    touched: dict[str, list[dict]] = {}
    for commit in commits if isinstance(commits, list) else ():
        if not isinstance(commit, dict) or not isinstance(commit.get("files"), list):
            continue
        author = commit.get("contributor") if isinstance(commit.get("contributor"), dict) else {}
        kind = author.get("kind")
        if kind not in (KIND_HUMAN, KIND_AI_EXTERNAL):
            continue
        contributor: dict[str, Any] = {"kind": kind}
        for key, pattern in (("tool", _SAFE_NAME), ("login", _SAFE_LOGIN)):
            if isinstance(author.get(key), str) and pattern.match(author[key]):
                contributor[key] = author[key]
        if kind == KIND_AI_EXTERNAL and "tool" not in contributor:
            continue
        for key, value, pattern in (("commit_sha", commit.get("sha"), _SAFE_SHA),
                                    ("committed_at", commit.get("committed_at"), _SAFE_DATE)):
            if isinstance(value, str) and pattern.match(value):
                contributor[key] = value
        for path in commit["files"]:
            if isinstance(path, str):
                touched.setdefault(path, []).append(contributor)
    authors = {}
    for path, contributors in touched.items():
        identities = {(c["kind"], c.get("login"), c.get("tool")) for c in contributors}
        if len(identities) == 1:
            authors[path] = contributors[-1]
    return authors


def load_start_state(workspace: str) -> AttributionState:
    """The state the run started from (its seed), or an empty one for a run that started empty."""
    try:
        return AttributionState.load(workspace, START_STATE_FILENAME) or AttributionState()
    except AttributionStateError:
        logger.warning("The start attribution state of %s is unreadable; churn counts from empty", workspace)
        return AttributionState()


def anchor_attribution(workspace: str, run_id: str, base_commit_sha: Optional[str] = None) -> None:
    """Anchor the stored state to the tree it describes: the run that wrote it, the commit
    a push parents it on, and the whole-file sha256 of each attributed file. Best-effort."""
    with _STATE_LOCK:
        try:
            state = AttributionState.load(workspace)
            if state is None:
                return
            files_sha256 = {}
            for rel in sorted(state.files):
                data = read_text_bytes(workspace, rel)
                if data is not None:
                    files_sha256[rel] = hashlib.sha256(data).hexdigest()
            state.save(workspace, anchor={"run_id": run_id, "base_commit_sha": base_commit_sha,
                                          "files_sha256": files_sha256})
        except Exception:
            logger.warning("Anchoring the attribution state of %s failed", workspace, exc_info=True)


# ---------------------------------------------------------------------
# Agent Trace record
# ---------------------------------------------------------------------


def _trace_contributor(contributor: dict) -> dict:
    """The spec's contributor; BESSER's own kind (a generator, lock files, another AI tool, a named
    author) rides under ``METADATA_KEY`` whenever the spec's type alone does not say it."""
    kind = contributor.get("kind")
    if kind in (KIND_AI, KIND_AI_EXTERNAL):
        out = {"type": "ai"}
        if contributor.get("model_id"):
            out["model_id"] = contributor["model_id"]
    else:
        out = {"type": "human" if kind == KIND_HUMAN else "unknown"}
    extra = {key: contributor[key] for key in _EXPORTED_FIELDS if contributor.get(key)}
    if extra or bucket(contributor) != out["type"]:
        out[METADATA_KEY] = {"kind": bucket(contributor), **extra}
    return out


def _bucket_counts() -> dict[str, int]:
    return dict.fromkeys(_BUCKETS, 0)


def churn(before: AttributionState, after: AttributionState) -> dict:
    """What a run changed between its start (``before``) and its end, by author: lines added
    (by their new author) and removed (by their old one), and files added, deleted and modified."""
    added, removed = _bucket_counts(), _bucket_counts()
    files_added = files_modified = 0
    sources = set()
    for rel, (hashes, owners) in after.files.items():
        old_rel = rel if rel in before.files else after.moved.get(rel)
        if old_rel not in before.files:
            files_added += 1
            for owner in owners:
                added[bucket(after.contributors[owner])] += 1
            continue
        sources.add(old_rel)
        old_hashes, old_owners = before.files[old_rel]
        if old_hashes == hashes:
            continue
        files_modified += 1
        kept_old, kept_new = set(), set()
        for a, b, size in matching_lines(old_hashes, hashes):
            kept_old.update(range(a, a + size))
            kept_new.update(range(b, b + size))
        for i, owner in enumerate(owners):
            if i not in kept_new:
                added[bucket(after.contributors[owner])] += 1
        for i, owner in enumerate(old_owners):
            if i not in kept_old:
                removed[bucket(before.contributors[owner])] += 1
    files_deleted = 0
    for rel, (_, old_owners) in before.files.items():
        if rel not in sources:
            files_deleted += 1
            for owner in old_owners:
                removed[bucket(before.contributors[owner])] += 1
    return {"added": added, "removed_from": removed, "files_added": files_added,
            "files_deleted": files_deleted, "files_modified": files_modified}


def _not_attributed(workspace: str, rel: str) -> Optional[tuple[int, str]]:
    """``(bytes, reason)`` of a file attribution leaves out: ``too_large`` or ``binary``; None otherwise."""
    try:
        with open_plain(os.path.join(workspace, rel), "rb", root=workspace) as handle:
            size = os.fstat(handle.fileno()).st_size
            if size > _MAX_FILE_BYTES:
                return size, "too_large"
            return (size, "binary") if not is_text(handle.read()) else None
    except OSError:
        return None


def unattributed_sha256(
    workspace: str, state: AttributionState, excluded: Optional[Iterable[str]] = None,
) -> dict[str, str]:
    """The sha256 of each file ``state`` has no lines for because it is binary or too large, by path."""
    hashes = {}
    for rel in iter_attributable_files(workspace, excluded):
        if rel in state.files or _not_attributed(workspace, rel) is None:
            continue
        try:
            with open_plain(os.path.join(workspace, rel), "rb", root=workspace) as handle:
                hashes[rel] = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError:
            continue
    return hashes


def unattributed_changes(
    workspace: str, before: AttributionState, after: AttributionState, excluded: Optional[Iterable[str]] = None,
) -> int:
    """How many files with no lines to compare (binary or too large) a run added, changed or deleted
    since ``before`` (its start state), by their bytes."""
    now, then = unattributed_sha256(workspace, after, excluded), before.unattributed_sha256
    return sum(1 for rel in now.keys() | then.keys() if now.get(rel) != then.get(rel))


def _trace_related(contributor: dict) -> list[dict]:
    related = []
    if contributor.get("run_id"):
        related.append({"type": "session", "url": f"urn:besser:run:{contributor['run_id']}"})
    if contributor.get("kind") == KIND_GENERATOR:
        ref = contributor.get("generator", "unknown")
        if contributor.get("besser_version"):
            ref = f"{ref}@{contributor['besser_version']}"
        related.append({"type": "generator", "url": f"urn:besser:generator:{ref}"})
    return related


def creators_from_output_files(output_files: Any) -> dict[str, Optional[str]]:
    """The ``creators`` of :func:`build_trace_record` from the recipe's ``output_files``. A file the run
    found and did not write (``seeded``) has no known creator: ``source`` says ``llm`` for any non-generator file."""
    if not isinstance(output_files, list):
        return {}
    return {f["path"]: None if f.get("seeded") else f.get("source")
            for f in output_files if isinstance(f, dict) and isinstance(f.get("path"), str)}


def build_trace_record(
    workspace: str,
    state: AttributionState,
    *,
    run_id: str,
    besser_version: Optional[str] = None,
    base_generator: Optional[str] = None,
    model_id: Optional[str] = None,
    record_id: Optional[str] = None,
    timestamp: Optional[str] = None,
    excluded: Optional[Iterable[str]] = None,
    creators: Optional[dict[str, str]] = None,
    before: Optional[AttributionState] = None,
) -> dict:
    """The Agent Trace record for the workspace's current files.

    Ranges are maximal runs of lines with the same contributor, grouped into
    one conversation per contributor, and refer to the files as they are now.
    BESSER-specific detail (generator names, run ids, per-author line, byte and
    file counts, the files left out, the run's churn from ``before``) goes in
    ``metadata["org.besser-pearl"]``. ``creators`` maps a path to the recipe's
    ``output_files`` source (``generator`` or ``llm``), the author of a file
    that is not text or too large to attribute by line.
    """
    files: list[dict] = []
    totals, byte_totals = _bucket_counts(), _bucket_counts()
    file_totals = {**_bucket_counts(), "mixed": 0}
    for rel in sorted(state.files):
        data = read_text_bytes(workspace, rel)
        hashes, owners = state.files[rel]
        text = data.decode("utf-8") if data is not None else ""
        lines = text.splitlines()
        if data is None or len(lines) != len(owners) or not owners:
            continue
        sizes = [len(line.encode("utf-8")) for line in text.splitlines(keepends=True)]
        ranges_by_owner: dict[int, list[dict]] = {}
        start = 0
        for i in range(1, len(owners) + 1):
            if i == len(owners) or owners[i] != owners[start]:
                ranges_by_owner.setdefault(owners[start], []).append({
                    "start_line": start + 1,
                    "end_line": i,
                    "content_hash": _content_hash(lines[start:i]),
                })
                start = i
        conversations = []
        for owner in sorted(ranges_by_owner, key=lambda o: ranges_by_owner[o][0]["start_line"]):
            contributor = state.contributors[owner]
            conversation: dict[str, Any] = {
                "contributor": _trace_contributor(contributor),
                "ranges": ranges_by_owner[owner],
            }
            related = _trace_related(contributor)
            if related:
                conversation["related"] = related
            conversations.append(conversation)
        kinds = set()
        for owner, size in zip(owners, sizes):
            kind = bucket(state.contributors[owner])
            kinds.add(kind)
            totals[kind] += 1
            byte_totals[kind] += size
        file_totals[kinds.pop() if len(kinds) == 1 else "mixed"] += 1
        entry: dict[str, Any] = {"path": rel, "conversations": conversations}
        if rel in state.moved:
            entry["moved_from"] = state.moved[rel]
        files.append(entry)

    not_attributed = []
    for rel in iter_attributable_files(workspace, excluded):
        found = None if rel in state.files else _not_attributed(workspace, rel)
        if found is None:
            continue
        if rel.rsplit("/", 1)[-1] in _LOCK_FILES:
            creator = KIND_PACKAGE_MANAGER
        else:
            creator = {"generator": KIND_GENERATOR, "llm": KIND_AI, PACKAGE_MANAGER: KIND_PACKAGE_MANAGER}.get((creators or {}).get(rel), KIND_UNKNOWN)
        byte_totals[creator] += found[0]
        file_totals[creator] += 1
        not_attributed.append({"path": rel, "bytes": found[0], "reason": found[1], "creator": creator})

    tool: dict[str, str] = {"name": TOOL_NAME}
    if besser_version:
        tool["version"] = besser_version
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "lines": totals,
        "bytes": byte_totals,
        "files": file_totals,
    }
    if not_attributed:
        metadata["not_attributed"] = not_attributed[:_MAX_NOT_ATTRIBUTED]
        metadata["not_attributed_count"] = len(not_attributed)
    if before is not None:
        metadata["churn"] = churn(before, state)
    if base_generator:
        metadata["base_generator"] = base_generator
    if model_id:
        metadata["model_id"] = model_id
    return {
        "version": AGENT_TRACE_VERSION,
        "id": record_id or str(uuid.uuid4()),
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": tool,
        "files": files,
        "metadata": {METADATA_KEY: metadata},
    }


def write_trace_record(workspace: str, record: dict, run_id: str) -> str:
    """Write ``.agent-trace/<run id>.json``; returns its path.

    A link planted at ``.agent-trace`` is replaced by a real directory, and
    the record replaces rather than follows a link at its own path.
    """
    directory = os.path.join(workspace, TRACE_DIRNAME)
    if os.path.lexists(directory) and not is_plain_entry(directory):
        if not os.path.islink(directory):
            raise PermissionError(f"not a directory: {directory}")
        os.unlink(directory)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{run_id}.json")
    write_atomic_plain(path, json.dumps(record, indent=2) + "\n", root=workspace)
    _write_trace_index(workspace, directory, f"{run_id}.json", record.get("timestamp"))
    return path


def _read_json(path: str, root: str) -> Any:
    """A JSON file of the trace folder, or None when it is not a plain file, too large or not JSON."""
    try:
        with open_plain(path, "rb", root=root) as handle:
            if os.fstat(handle.fileno()).st_size > _MAX_RECORD_BYTES:
                return None
            return json.loads(handle.read())
    except (OSError, ValueError):
        return None


def _write_trace_index(workspace: str, directory: str, written: str, timestamp: Any) -> None:
    """``.agent-trace/index.json``: every record in the folder as ``{run_id, timestamp, file}``, oldest first.

    ``written`` is the record just written, with its ``timestamp``. Entries of the
    existing index are kept for the other records still there, so only records it
    does not list yet are read.
    """
    names = sorted(name for name in os.listdir(directory)
                   if name.endswith(".json") and name != TRACE_INDEX_FILENAME
                   and is_plain_entry(os.path.join(directory, name)))
    index_path = os.path.join(directory, TRACE_INDEX_FILENAME)
    index = _read_json(index_path, workspace)
    listed = {entry["file"]: entry for entry in (index if isinstance(index, list) else [])
              if isinstance(entry, dict) and isinstance(entry.get("file"), str)}
    listed[f"{TRACE_DIRNAME}/{written}"] = {"timestamp": timestamp}
    entries = []
    for name in names:
        file = f"{TRACE_DIRNAME}/{name}"
        record = listed.get(file) or _read_json(os.path.join(directory, name), workspace)
        timestamp = record.get("timestamp") if isinstance(record, dict) else None
        if not (isinstance(timestamp, str) and len(timestamp) <= 64):
            timestamp = None
        entries.append({"run_id": name[:-len(".json")], "timestamp": timestamp, "file": file})
    entries.sort(key=lambda entry: (entry["timestamp"] or "", entry["file"]))
    write_atomic_plain(index_path, json.dumps(entries, indent=2) + "\n", root=workspace)


def ai_share(state: AttributionState, run_id: Optional[str] = None, max_files: int = 200) -> dict:
    """AI-written share of the final lines, overall and per file.

    ``aiLines`` counts lines attributed to any run's LLM; ``aiLinesThisRun``
    only those of ``run_id``. ``files`` lists files with AI lines first (most
    AI lines first), capped at ``max_files``.
    """
    ai_indexes = {i for i, c in enumerate(state.contributors) if c.get("kind") == KIND_AI}
    this_run = {
        i for i in ai_indexes
        if run_id is not None and state.contributors[i].get("run_id") == run_id
    }
    per_file = []
    total_lines = total_ai = total_this_run = 0
    for rel in sorted(state.files):
        owners = state.files[rel][1]
        ai_lines = sum(1 for o in owners if o in ai_indexes)
        this_lines = sum(1 for o in owners if o in this_run)
        total_lines += len(owners)
        total_ai += ai_lines
        total_this_run += this_lines
        per_file.append({
            "path": rel,
            "aiLines": ai_lines,
            "totalLines": len(owners),
            "aiPct": round(100.0 * ai_lines / len(owners), 1) if owners else 0.0,
        })
    per_file.sort(key=lambda f: (-f["aiLines"], f["path"]))
    return {
        "aiLines": total_ai,
        "aiLinesThisRun": total_this_run,
        "totalLines": total_lines,
        "aiPct": round(100.0 * total_ai / total_lines, 1) if total_lines else 0.0,
        "files": per_file[:max_files],
        "fileCount": len(per_file),
    }
