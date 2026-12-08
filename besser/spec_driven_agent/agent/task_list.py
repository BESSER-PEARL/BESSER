"""The ``task_list`` checklist of the Spec-Driven Agent's tool executor.

Phase 2 works through the gap analysis as a checklist: the LLM marks items
done, blocked or dropped, or adds new ones, with ``task_list``; an item is
only verified when its deterministic verifier passes or the run's own writes
show the work. ``ToolExecutor`` (``agent/tool_executor.py``) mixes this in and
dispatches the tool to ``_task_list``; the state lives on the executor
(``self._tasks`` and the evidence of its writes).
"""

import logging
import os
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from besser.spec_driven_agent.planning.gap_analyzer import task_paths
from besser.spec_driven_agent.providers.tool_input import coerce_to_schema

logger = logging.getLogger(__name__)

# task_list's earlier shape, still accepted: action=list|done|add|drop|blocked|mixed.
_TASK_LIST_ACTION_ARGUMENTS = frozenset({"action", "id", "ids", "reason", "text", "texts", "done_ids", "add_texts"})
_TASK_LIST_ACTION_SCHEMA = {"properties": {key: {"type": "array"} for key in ("ids", "texts", "done_ids", "add_texts")}}
# Characters of a task's text shown when a result only needs to name the item:
# enough to recognise it; the full text is one task_list 'list' away.
_TASK_LABEL_CHARS = 80


# An ``add`` result when the list already held items; only then, so it costs nothing otherwise.
_ADD_TO_LISTED_NOTE = (
    "add is for work no listed item covers, not a restatement of one or a note to yourself. "
    "Drop an added item that repeats a listed one: task_list(drop=[{id, reason}])."
)


def _task_label(text: str) -> str:
    """A task's text cut to ``_TASK_LABEL_CHARS`` at a word boundary."""
    if len(text) <= _TASK_LABEL_CHARS:
        return text
    cut = text[:_TASK_LABEL_CHARS]
    space = cut.rfind(" ")
    if space > _TASK_LABEL_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "..."


def _checked(task: dict) -> str:
    """A passing check's verification: ``verified`` unless the item's evidence is still missing."""
    evidence = task.get("evidence")
    try:
        return "verified" if evidence is None or evidence() else "unverified"
    except Exception:
        return "unverified"  # The evidence could not be read: not verified.


def _task_id(value) -> int | None:
    """A checklist id from model input (``1``, ``"1"``, ``1.0``), else None.

    One rule for every place task_list takes an id, and for every integer
    tool argument (``_coerce_argument``). A bool is an int subclass
    but not an id; a non-integral float is not truncated; ``inf`` (JSON
    ``1e400``) is refused rather than raising OverflowError.
    """
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None

def _closes_on_word(task: dict) -> bool:
    """An item with no check of its own: neither a verifier nor evidence, nor seeded unchecked."""
    return task.get("verify") is None and task.get("evidence") is None and not task.get("unchecked")


class TaskListMixin:
    """The checklist methods of ``ToolExecutor``; see the module docstring."""

    # Set by ToolExecutor.__init__; declared here for the type checker only.
    workspace: str
    _known_paths: set[str]
    _successful_writes: dict[str, str]
    _autoclose_lock: threading.Lock

    if TYPE_CHECKING:
        def _safe_path(self, rel_path: str) -> str: ...

        @staticmethod
        def _content_digest(content: str) -> str: ...

        @staticmethod
        def _result_status(payload: dict[str, Any]) -> str: ...

        source_revision: Callable[[], str] | None
        app_validator: Callable[..., Any] | None
        api_tester: Callable[..., Any] | None

        def drop_stale_check_credits(self) -> list[int]: ...

        def _checked_source_revision(self) -> str | None: ...

    def set_tasks(self, tasks: list) -> None:
        """Seed the checklist (one entry per gap-analysis task).

        An entry may be a plain string, or a dict ``{"text": ...,
        "verify": callable}``. A deterministic verifier must pass before the
        item closes. Without one, the item closes on the model's word. An
        ``"evidence"`` callable is what the verifier cannot show (a test that
        ran): until it passes, a closed item is implemented, not verified.
        """
        self._tasks = []
        for i, t in enumerate(tasks or []):
            if isinstance(t, dict):
                text = str(t.get("text", "")).strip()
                verify = t.get("verify")
                kind = t.get("kind")
                planning_notes = [note for note in (t.get("planning_notes") or []) if isinstance(note, str)]
                action = t.get("_action_contract")
                evidence = t.get("evidence")
            else:
                text, verify, evidence = str(t).strip(), None, None
                kind = None
                planning_notes = []
                action = None
            if text:
                self._tasks.append(
                    {"id": len(self._tasks) + 1, "text": text,
                     "done": False, "verify": verify,
                     **({"evidence": evidence} if evidence is not None else {}),
                     "verification": "unverified",
                     "files": task_paths(text),
                     **({"kind": kind} if isinstance(kind, str) and kind else {}),
                     **({"planning_notes": planning_notes} if planning_notes else {}),
                     **({"_action_contract": list(action)} if action else {}),
                     **({"unchecked": True} if isinstance(t, dict) and t.get("unchecked") is True else {}),
                     "blocked": False}
                )

    def autoclose_verified_tasks(self) -> list[dict]:
        """Close open items whose deterministic verifier now passes.

        A task with a real verifier does not need the model to argue for it:
        the harness can see the endpoint is implemented, and checklist
        bookkeeping otherwise costs more turns than the edits. Checking here
        also means a model that never learns the checklist protocol still gets
        credit for what it built. Any other item closes only on the model's word.
        """
        closed = []
        for task in self._tasks:
            verify = task.get("verify")
            if verify is None or task.get("done") or task.get("dropped"):
                continue
            try:
                passed = bool(verify())
            except Exception:
                continue
            if not passed:
                continue
            # Writes finish in parallel threads and each calls this: claim
            # the item under the lock so only one of them reports closing it.
            with self._autoclose_lock:
                if task.get("done") or task.get("dropped"):
                    continue
                task.update(done=True, verification=_checked(task), blocked=False)
                task.pop("blocked_reason", None)
            closed.append({"id": task["id"], "label": _task_label(task["text"])})
        return closed

    def close_finished_blocked_tasks(self) -> list[dict]:
        """Close blocked items without a check whose every named file has been written, one of them
        deleted after the block and still gone: the deletion it was blocked on is done. An edit
        after the block shows nothing (another item's work writes the same file). Nothing checked it,
        so it stays ``unverified`` and keeps its ``blocked_reason`` for the report."""
        closed = []
        with self._autoclose_lock:
            for task in self._tasks:
                files, deleted = task.get("files") or (), task.get("deleted") or ()
                after_block = deleted[task.get("blocked_at_deleted", len(deleted)):]
                if (task.get("blocked") and task.get("verify") is None and files
                        and all(rel in (task.get("written") or ()) for rel in files)
                        and any(not os.path.lexists(os.path.join(self.workspace, rel)) for rel in after_block)):
                    task.update(done=True, blocked=False, verification="unverified")
                    closed.append(task)
        return closed

    def settle_evidence(self) -> list[dict]:
        """Set each closed item's verification from its evidence now; return those it does not verify."""
        missing = []
        for task in self._tasks:
            if task.get("evidence") is None or not task["done"] or task.get("dropped"):
                continue
            task["verification"] = _checked(task)
            if task["verification"] != "verified":
                missing.append(task)
        return missing

    def _note_task_write(self, rel_path: str, *, deleted: bool = False) -> None:
        """Record an edit that changed ``rel_path`` on every open item whose text
        names it: reported with the item, never a reason to close it. A deletion
        is also recorded under ``deleted``: what a request that removes a file did."""
        with self._autoclose_lock:
            for task in self._tasks:
                if not task["done"] and rel_path in (task.get("files") or ()):
                    if rel_path not in task.setdefault("written", []):
                        task["written"].append(rel_path)
                    if deleted and rel_path not in task.setdefault("deleted", []):
                        task["deleted"].append(rel_path)
        self.drop_stale_check_credits()

    def task_writes(self) -> dict[int, list[str]]:
        """Each item's recorded edits, for :meth:`restore_task_writes` after a rollback."""
        return {t["id"]: list(t["written"]) for t in self._tasks if "written" in t}

    def restore_task_writes(self, marks: dict[int, list[str]]) -> None:
        """Forget the edits a rollback discarded: keep only those recorded at ``marks``."""
        with self._autoclose_lock:
            for task in self._tasks:
                if task["id"] in marks:
                    task["written"] = list(marks[task["id"]])
                else:
                    task.pop("written", None)

    def reopen_unverifiable_tasks(self) -> list[int]:
        """Re-run verifiers on completed items and reopen those that now fail.

        Restoring the pre-Phase-3 tree undoes the code but not the checklist,
        so work Phase 3 implemented would otherwise stay done/verified over
        restored stubs. Only items with a deterministic verifier can be
        re-judged; other completions are left alone rather than guessed at.
        """
        reopened = []
        for task in self._tasks:
            verify = task.get("verify")
            if verify is None or not task.get("done") or task.get("dropped"):
                continue
            try:
                still_true = bool(verify())
            except Exception:
                still_true = False
            if not still_true:
                task.update(done=False, verification="unverified", blocked=False)
                task.pop("blocked_reason", None)
                reopened.append(task["id"])
        return reopened

    def task_snapshot(self) -> list[dict]:
        """Return the serializable checklist state for crash recovery.

        Verifier callables are process-local and intentionally excluded. The
        orchestrator supplies freshly reconstructed deterministic verifiers to
        :meth:`restore_tasks` when resuming.
        """
        return [
            {"id": t["id"], "text": t["text"], "done": bool(t["done"]),
             **({"has_verifier": True} if t.get("verify") else {}),
             "blocked": bool(t.get("blocked")),
             "verification": t.get("verification", "unverified"),
             **{key: t[key] for key in ("blocked_reason", "dropped", "planning_notes", "kind", "written", "deleted", "_action_contract", "unchecked", "check_credit", "added") if key in t}}
            for t in self._tasks
        ]

    def restore_tasks(
        self,
        snapshot: list[dict],
        verification_tasks: list[dict] | None = None,
    ) -> None:
        """Restore a checkpointed checklist without reopening completed work."""
        seeded = {
            str(item.get("text", "")).strip(): item
            for item in (verification_tasks or [])
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        }
        restored: list[dict] = []
        for item in snapshot or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            raw_id = item.get("id")
            task_id = (
                raw_id
                if isinstance(raw_id, int) and raw_id > 0
                else len(restored) + 1
            )
            restored.append({
                "id": task_id,
                "text": text,
                "done": item.get("done") is True,
                "verify": seeded.get(text, {}).get("verify"),
                **({"evidence": seeded[text]["evidence"]} if seeded.get(text, {}).get("evidence") else {}),
                "blocked": item.get("blocked") is True,
                "verification": item.get("verification", "unverified"),
                "files": task_paths(text),
                **{key: item[key] for key in ("blocked_reason", "dropped", "planning_notes", "kind", "written", "deleted", "_action_contract", "unchecked", "check_credit", "added") if key in item},
            })
        self._tasks = restored

    def evidence_snapshot(self) -> dict:
        """The paths the model has seen this run, for a checkpoint."""
        return {"known_paths": sorted(self._known_paths)}

    def restore_evidence(self, snapshot: dict) -> None:
        """Restore :meth:`evidence_snapshot`."""
        self._known_paths.update(p for p in snapshot.get("known_paths") or [] if isinstance(p, str))

    def open_tasks(self) -> list[dict]:
        """Checklist items still to do.

        A BLOCKED item is excluded: the model recorded it as work it cannot
        finish, so it no longer holds the end-turn gate. It is reported through
        :meth:`blocked_tasks` instead.
        """
        return [t for t in self._tasks if not t["done"] and not t.get("blocked")]

    def blocked_tasks(self) -> list[dict]:
        """Unresolved items the model recorded as blocked."""
        return [t for t in self._tasks if t.get("blocked")]

    def unverified_tasks(self) -> list[dict]:
        """Implemented checklist items whose acceptance has not been checked."""
        return [t for t in self._tasks if t["done"] and not t.get("dropped")
                and t.get("verification", "unverified") != "verified"]

    @staticmethod
    def _requested_task_ids(args: dict) -> tuple[list[int], list]:
        """Ids from ``ids=[...]`` or a single ``id=N``; also the unusable ones.

        Accepting a list is the point: marking items done one per turn made
        bookkeeping 40% of all turns across a 10-run batch (83% in the worst
        run), because every turn pays a full prompt prefill.
        """
        raw = args.get("ids")
        if raw is None:
            single = args.get("id")
            raw = [] if single is None else [single]
        elif not isinstance(raw, (list, tuple)):
            raw = [raw]
        ids: list[int] = []
        bad: list = []
        for value in raw:
            task_id = _task_id(value)
            if task_id is None:
                bad.append(value)
            else:
                ids.append(task_id)
        seen, unique = set(), []
        for i in ids:                        # keep order, drop repeats
            if i not in seen:
                seen.add(i)
                unique.append(i)
        return unique, bad

    @staticmethod
    def _listed_task(task: dict) -> dict:
        """One row of action='list': full text only where the work is still owed."""
        status = ("dropped" if task.get("dropped") else "blocked" if task.get("blocked")
                  else "done" if task["done"] and task.get("verification") == "verified"
                  else "implemented" if task["done"] else "open")
        verification = task.get("verification", "unverified")
        row: dict = {"id": task["id"]}
        if status in ("open", "blocked"):
            row["text"] = task["text"]
        else:
            row["label"] = _task_label(task["text"])
        row["status"] = status
        # Implied by status except for an implemented item's evidence check.
        if verification != ("verified" if status == "done" else "unverified"):
            row["verification"] = verification
        if status == "open" and task.get("planning_notes"):
            row["planning_notes"] = task["planning_notes"]
        if task.get("dropped"):
            row["reason"] = task["dropped"]
        elif task.get("blocked_reason"):
            row["reason"] = task["blocked_reason"]
        return row

    def _task_list(self, args: dict) -> dict:
        """``{done, add, drop, blocked}``, any combination; none lists the checklist.

        The earlier ``action=...`` shape (``_TASK_LIST_ACTION_ARGUMENTS``) is still accepted.
        """
        if "action" not in args:
            # An empty array is a field left unused: models fill every optional one.
            verbs = {verb: args.get(field) for verb, field in (
                ("done_ids", "done"), ("add_texts", "add"), ("drop", "drop"), ("blocked", "blocked"))
                if args.get(field) not in (None, [])}
            result = self._do_mixed(verbs) if verbs else self._task_list({"action": "list"})
            # Once per result, as labels: the conversation re-sends every result.
            result.get("results", {}).get("done", {}).pop("open_items", None)
            result["open_items"] = [{"id": t["id"], "label": _task_label(t["text"])} for t in self.open_tasks()]
            return result
        # Its arrays are not in the schema, so the provider did not decode them.
        args = coerce_to_schema(args, _TASK_LIST_ACTION_SCHEMA)
        action = args.get("action")
        if action == "list":
            return {
                "tasks": [self._listed_task(t) for t in self._tasks],
                "open": len(self.open_tasks()),
                "unverified": len(self.unverified_tasks()),
            }
        if action == "done":
            return self._do_done(args)
        if action == "blocked":
            return self._do_blocked(args)
        if action == "drop":
            return self._do_drop(args)
        if action == "add":
            return self._do_add(args)
        if action == "mixed":
            return self._do_mixed(args)
        return {"error": f"Unknown action '{action}'. Use list | done | add | drop | blocked | mixed."}

    def _do_done(self, args: dict) -> dict:
        """action='done' — also the `done_ids` verb inside a mixed call.

        An item with a deterministic verifier closes only when it passes; any
        other item closes on the model's word. What nothing confirmed is
        reported as such at validation, never as a defect.
        """
        if args.get("ids") is None and args.get("id") is None:
            # The reply names closed items `done_ids`.
            args = {**args, "ids": args.get("done_ids")}
        ids, bad = self._requested_task_ids(args)
        if not ids:
            return {"error": (
                "done requires item ids (integers). Call task_list with no fields to see ids."
                + (f" Not integers: {bad}." if bad else "")
            )}

        done: list[int] = []
        refused: list[dict] = []
        unknown: list[int] = []
        unchecked: list[int] = []  # closed here on the model's word, with no passing check of this source
        checked_revision: str | None = None  # hashed once, when a close on the model's word needs it
        by_id = {t["id"]: t for t in self._tasks}

        for task_id in ids:
            t = by_id.get(task_id)
            if t is None:
                unknown.append(task_id)
                continue
            if t["done"]:
                done.append(task_id)
                continue
            verify = t.get("verify")
            if verify is not None:
                try:
                    verified = bool(verify())
                    reason = "its check still fails"
                except Exception as exc:
                    verified = False
                    reason = f"verification could not run ({type(exc).__name__}): {str(exc)[:300]}"
                if not verified:
                    refused.append({"id": task_id, "reason": reason})
                    continue
                t["verification"] = _checked(t)
            elif _closes_on_word(t):
                if checked_revision is None:
                    checked_revision = self._checked_source_revision() or ""
                if checked_revision:
                    # A passing check ran on this source: after the item's edits.
                    t.update(verification="verified", check_credit=checked_revision)
                else:
                    unchecked.append(task_id)
            t["done"] = True
            t["blocked"] = False
            t.pop("blocked_reason", None)
            done.append(task_id)

        remaining = self.open_tasks()
        result: dict = {
            "status": "done" if done else "refused",
            "done_ids": done,
            "verified_ids": [task_id for task_id in done if by_id[task_id].get("verification") == "verified"],
            "unverified_ids": [task_id for task_id in done if by_id[task_id].get("verification") != "verified"],
            "open_remaining": len(remaining),
            # Labels, not full text: the conversation re-sends every result.
            "open_items": [{"id": r["id"], "label": _task_label(r["text"])} for r in remaining],
        }
        if len(ids) == 1:
            result["id"] = ids[0]
        if refused:
            result["refused"] = refused
            result["advice"] = (
                "The harness re-runs these checks after every edit and closes an item "
                "itself once its check passes: make the change rather than calling done again."
            )
        if unknown:
            result["unknown_ids"] = unknown
        if unchecked and self.source_revision is not None and (self.app_validator or self.api_tester):
            # Said once per item: only a close changes an item from open to done.
            result["check_needed"] = (
                f"No passing check ran on the source as it is now, so item(s) {', '.join(map(str, unchecked))} "
                "are closed with no check. Call validate_app or rerun a test_api workflow now: a pass marks "
                "them verified. Without one, the run report lists them as closed with no check."
            )

        if not done:
            # ``_result_status`` treats an outcome as an error ONLY when the
            # payload carries an "error" key, and the loop guards, tracing
            # and "don't re-attempt" memory all depend on seeing a call that
            # accepted nothing as one. `advice` already says what to do next.
            parts = [f"Task {item['id']} is NOT done - {item['reason']}." for item in refused]
            parts += [f"No task with id {task_id}. Call task_list with no fields to see ids." for task_id in unknown]
            if parts:
                result["error"] = " ".join(parts)
        return result

    def _do_blocked(self, args: dict) -> dict:
        """action='blocked' — also one entry of the `blocked` list inside a mixed call."""
        ids, bad = self._requested_task_ids(args)
        reason = str(args.get("reason") or "").strip()
        if not ids or bad or not reason:
            return {"error": "blocked requires an item id and a non-empty reason explaining what remains unresolved."}
        by_id = {t["id"]: t for t in self._tasks}
        if any(task_id not in by_id for task_id in ids):
            return {"error": "Unknown task id. Call task_list with no fields to see ids."}
        for task_id in ids:
            task = by_id[task_id]
            task.pop("dropped", None)
            task.update(done=False, blocked=True, blocked_reason=reason[:2000], verification="unverified",
                        blocked_at_deleted=len(task.get("deleted", ())))
        return {"status": "blocked", "blocked_ids": ids, "reason": reason[:2000], "open": len(self.open_tasks())}

    def _do_drop(self, args: dict) -> dict:
        """action='drop' — also one entry of the `drop` list inside a mixed call.

        The honest exit for an item the user never asked for. Without
        it the end-turn gate leaves only a false 'done'.
        """
        task_id = _task_id(args.get("id"))
        reason = str(args.get("reason") or "").strip()
        if task_id is None or not reason:
            return {"error": (
                "drop requires an item `id` (an integer) and a non-empty `reason` "
                "saying why the user did not ask for it."
            )}
        for t in self._tasks:
            if t["id"] != task_id:
                continue
            # An item the harness's own check closed may still be one the user did not ask for.
            if t["done"] and (t.get("dropped") or t.get("verify") is None):
                return {"error": f"Task {task_id} is already closed."}
            t["done"] = True
            t["dropped"] = reason
            t["blocked"] = False
            t.pop("blocked_reason", None)
            logger.info("Checklist item %d dropped (%s): %r", task_id, reason, t["text"][:80])
            return {"status": "dropped", "id": task_id, "open": len(self.open_tasks())}
        return {"error": f"Unknown task id {task_id}. Call task_list with no fields to see ids."}

    def _do_add(self, args: dict) -> dict:
        """action='add' — also the `add_texts` verb inside a mixed call.

        `texts` appends several in one call (one add per turn wastes turns,
        as with ``done``); `text` keeps the single shape existing prompts and
        checkpoints use.
        """
        raw = args.get("texts")
        batched = isinstance(raw, list)
        if not batched:
            raw = [args.get("text")]
        items = [t.strip() for t in raw if isinstance(t, str) and t.strip()]
        if not items:
            return {"error": (
                "add requires at least one non-empty item text."
            )}
        ids: list[int] = []
        appended: set[int] = set()
        listed = bool(self._tasks)
        for text in items:
            # Same item already listed (case, whitespace, trailing period
            # aside): hand back its id rather than a second copy the model
            # will later notice and work through again.
            key = " ".join(text.lower().split()).rstrip(".")
            existing = next(
                (t for t in self._tasks
                 if " ".join(t["text"].lower().split()).rstrip(".") == key),
                None,
            )
            if existing is not None:
                ids.append(existing["id"])
                continue
            new_id = max((t["id"] for t in self._tasks), default=0) + 1
            # ``added``: the model's item, reported apart from the planned ones.
            self._tasks.append({"id": new_id, "text": text, "done": False, "files": task_paths(text),
                                "added": True})
            ids.append(new_id)
            appended.add(new_id)
        note = {"note": _ADD_TO_LISTED_NOTE} if listed and appended else {}
        if batched:
            return {"status": "added", "ids": ids, "open": len(self.open_tasks()), **note}
        # Single-item shape unchanged, including the "exists" status a
        # caller may branch on.
        only = ids[0]
        return {
            "status": "added" if only in appended else "exists",
            "id": only,
            "open": len(self.open_tasks()),
            **note,
        }

    def _do_mixed(self, args: dict) -> dict:
        """action='mixed' — several checklist verbs in ONE call.

        Mixing a ``done`` and an ``add`` in the same turn would otherwise need
        two calls (plus often a ``list``) because ``action`` is a single enum.
        Each verb here
        reuses the EXACT single-action handler that ``action='done'`` /
        ``'add'`` / ``'drop'`` / ``'blocked'`` calls, so every gate
        (deterministic verifiers, drop's and blocked's reason requirement)
        still applies per item, unchanged.

        The response nests each verb's own result under ``results`` so a
        model can tell which parts succeeded and which were refused: a mixed
        call that half-succeeds carries no top-level ``error`` (real progress
        happened, the same convention a partial ``done`` batch already uses)
        but still shows the failing verb's own error underneath.
        """
        done_ids = args.get("done_ids")
        add_texts = args.get("add_texts")
        drop_items = args.get("drop")
        blocked_items = args.get("blocked")
        if done_ids is None and add_texts is None and drop_items is None and blocked_items is None:
            return {"error": (
                "action='mixed' requires at least one of `done_ids`, `add_texts`, "
                "`drop`, or `blocked`. Use the single-verb actions to do just one thing."
            )}

        results: dict[str, dict] = {}
        succeeded = False
        failed = False

        def _record(verb: str, sub: dict) -> None:
            nonlocal succeeded, failed
            results[verb] = sub
            if self._result_status(sub) == "error":
                failed = True
            else:
                succeeded = True

        if done_ids is not None:
            _record("done", self._do_done({"ids": done_ids}))

        if add_texts is not None:
            _record("add", self._do_add({"texts": add_texts}))

        if drop_items is not None:
            if not isinstance(drop_items, list) or not drop_items:
                _record("drop", {"error": "`drop` must be a non-empty list of {id, reason} objects."})
            else:
                dropped_ids: list[int] = []
                errors: list[str] = []
                for item in drop_items:
                    sub = self._do_drop(item if isinstance(item, dict) else {})
                    if self._result_status(sub) == "error":
                        errors.append(sub.get("error", "drop failed"))
                    else:
                        dropped_ids.append(sub["id"])
                # ``_result_status`` only recognizes a singular "error" key, so
                # a verb where EVERY entry failed must carry one too, or the
                # harness (and _record's own success/failure split) would
                # misread total failure here as success.
                _record("drop", {
                    "dropped_ids": dropped_ids,
                    **({"errors": errors} if errors else {}),
                    **({"error": " | ".join(errors)} if errors and not dropped_ids else {}),
                })

        if blocked_items is not None:
            if not isinstance(blocked_items, list) or not blocked_items:
                _record("blocked", {"error": "`blocked` must be a non-empty list of {id, reason} objects."})
            else:
                blocked_ids: list[int] = []
                errors: list[str] = []
                for item in blocked_items:
                    sub = self._do_blocked(item if isinstance(item, dict) else {})
                    if self._result_status(sub) == "error":
                        errors.append(sub.get("error", "blocked failed"))
                    else:
                        blocked_ids.extend(sub.get("blocked_ids", []))
                _record("blocked", {
                    "blocked_ids": blocked_ids,
                    **({"errors": errors} if errors else {}),
                    **({"error": " | ".join(errors)} if errors and not blocked_ids else {}),
                })

        result: dict = {
            "status": "ok" if succeeded and not failed else "partial" if succeeded else "refused",
            "results": results,
            "open": len(self.open_tasks()),
        }
        if not succeeded:
            parts = []
            for verb, sub in results.items():
                if sub.get("error"):
                    parts.append(f"{verb}: {sub['error']}")
                elif sub.get("errors"):
                    parts.append(f"{verb}: " + " | ".join(sub["errors"]))
            result["error"] = " ".join(parts) if parts else "Nothing in this mixed task_list call was accepted."
        return result
