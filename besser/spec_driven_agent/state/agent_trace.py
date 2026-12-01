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
serializes each load-update-save cycle.
"""

from __future__ import annotations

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
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from besser.utilities.workspace_fs import (
    is_text,
    is_plain_entry,
    open_plain,
    walk_plain,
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
# above this many lines only the unchanged head and tail keep their contributor.
_MAX_DIFF_LINES = 5_000
# Never attributed: the trace itself, the provenance file, run internals.
_ALWAYS_SKIPPED_DIRS = {TRACE_DIRNAME, ".git"}
_ALWAYS_SKIPPED_FILES = {PROVENANCE_FILENAME}
# Written by a package manager, whoever ran it: never the model's lines.
_LOCK_FILES = frozenset({"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
                         "bun.lock", "poetry.lock", "Pipfile.lock", "uv.lock", "Cargo.lock",
                         "composer.lock", "Gemfile.lock", "go.sum"})
# The model source a GitHub push adds after the run's state is saved: not run
# output, and attributing it would credit it to a human on continue-from-GitHub.
_SKIPPED_ROOT_DIRS = {"buml"}

# Generator tools run in parallel threads and each one loads, updates and saves
# the state: without the lock, the last save drops the others' files, which
# packaging then credits to the AI. Re-entrant: seeding reconciles under it.
_STATE_LOCK = threading.RLock()


class AttributionStateError(Exception):
    """The workspace has an attribution state that cannot be trusted.

    Raised for an unreadable or malformed state file, a link planted in its
    place, or a state marked broken after a failed update. A record built on
    it would credit someone else's lines to whoever writes next.
    """

# Contributor kinds, recorded in the state file (``kind``) and mapped onto the
# Agent Trace contributor types when the record is built.
KIND_GENERATOR = "generator"
KIND_AI = "ai"
KIND_HUMAN = "human"
KIND_UNKNOWN = "unknown"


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


class AttributionState:
    """Per-line contributors for the files of one workspace."""

    def __init__(self) -> None:
        self.contributors: list[dict] = []
        # rel path -> (line hashes, contributor index per line)
        self.files: dict[str, tuple[list[str], list[int]]] = {}

    # -- persistence -------------------------------------------------------

    @classmethod
    def load(cls, workspace: str) -> Optional["AttributionState"]:
        """The workspace's stored state, or None when there is none.

        Raises :class:`AttributionStateError` when a state is there but cannot
        be trusted, rather than silently starting over.
        """
        path = os.path.join(workspace, ATTRIBUTION_FILENAME)
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise AttributionStateError(f"cannot stat {path}: {exc}") from exc
        if not stat.S_ISREG(mode):
            raise AttributionStateError(f"not a regular file (link or special): {path}")
        try:
            with open_plain(path, "r", root=workspace, encoding="utf-8") as handle:
                data = json.load(handle)
            state = cls._from_payload(data)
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
            raise AttributionStateError("attribution state was marked broken by a failed update")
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
        return state

    def save(self, workspace: str) -> None:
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
        write_atomic_plain(
            os.path.join(workspace, ATTRIBUTION_FILENAME),
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
            root=workspace,
        )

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
        return len(new_hashes) - kept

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
    """The unchanged lines of ``old`` in ``new`` as ``(a, b, size)`` blocks, in order.

    A line diff of files over ``_MAX_DIFF_LINES`` is too slow, so for those only
    the unchanged first and last lines match.
    """
    if max(len(old), len(new)) > _MAX_DIFF_LINES:
        return _head_and_tail(old, new)
    return difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()


def _head_and_tail(old: list[str], new: list[str]) -> list[tuple[int, int, int]]:
    """The unchanged first and last lines, as ``(a, b, size)`` matching blocks."""
    limit = min(len(old), len(new))
    head = 0
    while head < limit and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < limit - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    return [(0, 0, head), (len(old) - tail, len(new) - tail, tail)]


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
    for root, dirs, names in walk_plain(workspace):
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
        write_atomic_plain(
            os.path.join(workspace, ATTRIBUTION_FILENAME),
            json.dumps({"version": _STATE_VERSION, "broken": True}),
            root=workspace,
        )
    except OSError:
        logger.warning("Could not mark the attribution state of %s broken", workspace, exc_info=True)


def discard_attribution(workspace: str) -> None:
    """Remove the workspace's attribution state (a link there is removed, not followed)."""
    try:
        os.unlink(os.path.join(workspace, ATTRIBUTION_FILENAME))
    except FileNotFoundError:
        pass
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
                    state.files[new] = state.files.pop(old)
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
) -> AttributionState:
    if paths is None:
        current = set(iter_attributable_files(workspace, excluded))
        for rel in list(state.files):
            if rel not in current:
                del state.files[rel]
        targets: Iterable[str] = sorted(current)
    else:
        targets = sorted({str(p).replace("\\", "/") for p in paths})
    lock_file_contributor = generator_contributor("package_manager")
    for rel in targets:
        lines = read_text_lines(workspace, rel)
        if lines is None:
            state.files.pop(rel, None)
            continue
        is_lock_file = contributor.get("kind") == KIND_AI and rel.rsplit("/", 1)[-1] in _LOCK_FILES
        state.reconcile_file(rel, lines, lock_file_contributor if is_lock_file else contributor)
    state.save(workspace)
    return state


@contextmanager
def harness_writes(workspace: str, name: str, excluded: Optional[Iterable[str]] = None):
    """Attribute the lines the enclosed harness step writes to ``name``, a generator-kind contributor.

    Lines the model changed before the step and that the step kept are left unrecorded, so the
    packaging reconcile still gives them to the AI. Best-effort, like :func:`record_generated_files`.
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
            state = _load_or_new(workspace)
            index = state.contributor_index(generator_contributor(name, get_besser_version()))
            changed = False
            for rel in iter_attributable_files(workspace, excluded):
                after = read_text_lines(workspace, rel)
                previous = before.get(rel)
                if after is None or after == previous:
                    continue
                # -1: a line the model wrote that the state has not recorded yet.
                prior = state.owners_of(rel, previous) if previous is not None else []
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


def seed_attribution(workspace: str, excluded: Optional[Iterable[str]] = None) -> bool:
    """Bring a freshly seeded workspace's attribution up to date.

    The seed carries the previous run's state when it has one (a run seeded
    from an earlier run, or a GitHub repo a run was pushed to): any line that
    no longer matches it was edited by a person in between. A seed without a
    state (a repo pushed before attribution existed), or with one that cannot
    be trusted, has no record of who wrote anything, so its lines are
    ``unknown``.

    Returns False when attribution failed: the run must then ship no record,
    or the person's edits would be credited to the AI.
    """
    with _STATE_LOCK:
        try:
            try:
                state = AttributionState.load(workspace)
            except AttributionStateError as exc:
                logger.warning("Seed attribution state ignored: %s", exc)
                state = None
            contributor = human_contributor() if state is not None else unknown_contributor()
            _reconcile(state or AttributionState(), workspace, contributor, excluded, None)
            return True
        except Exception:
            logger.warning("Seeding attribution failed", exc_info=True)
            return False


# ---------------------------------------------------------------------
# Agent Trace record
# ---------------------------------------------------------------------


def _trace_contributor(contributor: dict) -> dict:
    kind = contributor.get("kind")
    if kind == KIND_AI:
        out = {"type": "ai"}
        if contributor.get("model_id"):
            out["model_id"] = contributor["model_id"]
        return out
    if kind == KIND_HUMAN:
        return {"type": "human"}
    return {"type": "unknown"}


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
) -> dict:
    """The Agent Trace record for the workspace's current files.

    Ranges are maximal runs of lines with the same contributor, grouped into
    one conversation per contributor, and refer to the files as they are now.
    BESSER-specific detail (generator names, run ids, per-kind line counts)
    goes in ``metadata["org.besser-pearl"]``.
    """
    files: list[dict] = []
    totals = {KIND_GENERATOR: 0, KIND_AI: 0, KIND_HUMAN: 0, KIND_UNKNOWN: 0}
    for rel in sorted(state.files):
        lines = read_text_lines(workspace, rel)
        hashes, owners = state.files[rel]
        if lines is None or len(lines) != len(owners) or not owners:
            continue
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
        for owner in owners:
            kind = state.contributors[owner].get("kind", KIND_UNKNOWN)
            totals[kind if kind in totals else KIND_UNKNOWN] += 1
        files.append({"path": rel, "conversations": conversations})

    tool: dict[str, str] = {"name": TOOL_NAME}
    if besser_version:
        tool["version"] = besser_version
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "lines": totals,
    }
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
