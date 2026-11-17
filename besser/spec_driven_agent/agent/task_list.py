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
from typing import TYPE_CHECKING, Any

from besser.spec_driven_agent.agent.edit_apply import _strip_line_numbers
from besser.utilities.workspace_fs import open_plain

logger = logging.getLogger(__name__)

# A task whose verifier keeps refusing is retried at most this many times;
# unbounded retries can livelock a run until the turn cap.
_MAX_TASK_VERIFY_ATTEMPTS = 3
# Characters of a task's text shown when a result only needs to name the item:
# enough to recognise it; the full text is one task_list 'list' away.
_TASK_LABEL_CHARS = 80


def _task_label(text: str) -> str:
    """A task's text cut to ``_TASK_LABEL_CHARS`` at a word boundary."""
    if len(text) <= _TASK_LABEL_CHARS:
        return text
    cut = text[:_TASK_LABEL_CHARS]
    space = cut.rfind(" ")
    if space > _TASK_LABEL_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + "..."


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

    def set_tasks(self, tasks: list) -> None:
        """Seed the checklist (one entry per gap-analysis task).

        An entry may be a plain string, or a dict ``{"text": ...,
        "verify": callable}``. A deterministic verifier must pass before the
        item is verified. Without one, explicit current write evidence can
        record implementation only; acceptance remains unverified.
        """
        self._tasks = []
        for i, t in enumerate(tasks or []):
            if isinstance(t, dict):
                text = str(t.get("text", "")).strip()
                verify = t.get("verify")
                kind = t.get("kind")
                planning_notes = [note for note in (t.get("planning_notes") or []) if isinstance(note, str)]
            else:
                text, verify = str(t).strip(), None
                kind = None
                planning_notes = []
            if text:
                self._tasks.append(
                    {"id": len(self._tasks) + 1, "text": text,
                     "done": False, "verify": verify,
                     "verification": "unverified",
                     **({"kind": kind} if isinstance(kind, str) and kind else {}),
                     **({"planning_notes": planning_notes} if planning_notes else {}),
                     "attempts": 0, "blocked": False}
                )

    def autoclose_verified_tasks(self) -> list[dict]:
        """Close open items whose deterministic verifier now passes.

        A task with a real verifier does not need the model to argue for it:
        the harness can see the endpoint is implemented, and checklist
        bookkeeping otherwise costs more turns than the edits. Checking here
        also means a model that never learns the checklist protocol still gets
        credit for what it built.

        Only verifier-backed items qualify. An evidence-only task still needs
        the model to cite its work, because nothing here can judge it.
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
                task.update(done=True, verification="verified", blocked=False)
                task.pop("blocked_reason", None)
            closed.append({"id": task["id"], "label": _task_label(task["text"])})
        return closed

    def reopen_unverifiable_tasks(self) -> list[int]:
        """Re-run verifiers on completed items and reopen those that now fail.

        Restoring the pre-Phase-3 tree undoes the code but not the checklist,
        so work Phase 3 implemented would otherwise stay done/verified over
        restored stubs. Only items with a deterministic verifier can be
        re-judged; evidence-only completions are left alone rather than
        guessed at.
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
             "attempts": int(t.get("attempts") or 0),
             "blocked": bool(t.get("blocked")),
             "verification": t.get("verification", "unverified"),
             **{key: t[key] for key in ("blocked_reason", "dropped", "implementation_evidence", "planning_notes", "kind") if key in t}}
            for t in self._tasks
        ]

    def restore_tasks(
        self,
        snapshot: list[dict],
        verification_tasks: list[dict] | None = None,
    ) -> None:
        """Restore a checkpointed checklist without reopening completed work."""
        verifiers = {
            str(item.get("text", "")).strip(): item.get("verify")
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
                "verify": verifiers.get(text),
                "attempts": int(item.get("attempts") or 0),
                "blocked": item.get("blocked") is True,
                "verification": item.get("verification", "unverified"),
                **{key: item[key] for key in ("blocked_reason", "dropped", "implementation_evidence", "planning_notes", "kind") if key in item},
            })
        self._tasks = restored

    def evidence_snapshot(self) -> dict:
        """The writes and reads ``task_list`` evidence is checked against, for a checkpoint."""
        return {
            "successful_writes": {
                os.path.relpath(path, self.workspace).replace("\\", "/"): digest
                for path, digest in self._successful_writes.items()},
            "known_paths": sorted(self._known_paths),
        }

    def restore_evidence(self, snapshot: dict) -> None:
        """Restore :meth:`evidence_snapshot`: an edit made before a resume still counts.

        A write is matched by the digest of the file it left, so a file changed
        since then is still refused.
        """
        writes = snapshot.get("successful_writes")
        if isinstance(writes, dict):
            self._successful_writes.update({
                os.path.normcase(os.path.join(self.workspace, rel)): digest
                for rel, digest in writes.items() if isinstance(rel, str) and isinstance(digest, str)})
        self._known_paths.update(p for p in snapshot.get("known_paths") or [] if isinstance(p, str))

    def open_tasks(self) -> list[dict]:
        """Checklist items still to do.

        A BLOCKED item is excluded: its verifier has refused
        ``_MAX_TASK_VERIFY_ATTEMPTS`` times, so leaving it open would keep the
        run going until the turn cap for work that cannot be signed off. It is
        reported through :meth:`blocked_tasks` instead.
        """
        return [t for t in self._tasks if not t["done"] and not t.get("blocked")]

    def blocked_tasks(self) -> list[dict]:
        """Unresolved items, explicitly blocked or refused too many times."""
        return [t for t in self._tasks if t.get("blocked")]

    def unverified_tasks(self) -> list[dict]:
        """Implemented checklist items whose acceptance has not been checked."""
        return [t for t in self._tasks if t["done"] and not t.get("dropped")
                and t.get("verification", "unverified") != "verified"]

    def _task_implementation_evidence(self, task_id: int, args: dict) -> tuple[list[dict], str | None]:
        """Validate modification evidence, never treat it as acceptance proof."""
        evidence = args.get("evidence")
        if not isinstance(evidence, list) or not evidence or len(evidence) > 20:
            return [], "no verifier is attached; provide evidence=[{id, path, quote}] from actual successful writes, or mark blocked with a reason"
        accepted = []
        for item in evidence:
            if not isinstance(item, dict) or _task_id(item.get("id")) != task_id:
                continue
            rel, quote = item.get("path"), item.get("quote")
            if not isinstance(rel, str) or not isinstance(quote, str) or not quote.strip() or len(quote) > 4000:
                return [], "each evidence item requires a path and a non-empty exact quote of at most 4000 characters"
            try:
                path = self._safe_path(rel)
                with open_plain(path, "r", root=self.workspace, encoding="utf-8") as source:
                    content = source.read()
            except (ValueError, OSError, UnicodeError):
                return [], f"evidence path is not a readable workspace file: {rel}"
            # read_file numbers every line, so a quote copied straight out of
            # it never matches; strip that prefix as modify_file's ladder does,
            # or implemented tasks end up BLOCKED.
            if quote not in content:
                unnumbered = _strip_line_numbers(quote.splitlines())
                if unnumbered is not None and "\n".join(unnumbered) in content:
                    quote = "\n".join(unnumbered)
            digest = self._content_digest(content)
            origin = "written"
            if self._successful_writes.get(os.path.normcase(path)) != digest:
                if args.get("existing") is not True:
                    return [], (f"no successful write matches the current contents of {rel}; "
                                "if this implementation already exists, read it and submit "
                                "existing=true with exact executable evidence (acceptance remains unverified)")
                if os.path.relpath(path, self.workspace).replace("\\", "/") not in self._known_paths:
                    return [], f"read {rel} before citing an existing implementation"
                from besser.spec_driven_agent.planning.requirements_ledger import (
                    verify_evidence,
                )
                task = next((t for t in self._tasks if t["id"] == task_id), {})
                evidence_kind = task.get("kind")
                if not isinstance(evidence_kind, str) or evidence_kind not in (
                    "validation", "uniqueness", "rule", "computed", "transition", "action", "ui",
                ):
                    evidence_kind = "implementation"
                checked = verify_evidence([{
                    "id": task_id, "text": task.get("text", ""),
                    # An untyped planning task is not necessarily an action:
                    # unique columns, defaults and declarative UI bindings can
                    # already implement it. Evidence is not acceptance proof.
                    "kind": evidence_kind,
                    "status": "implemented", "evidence": f"{rel}: {quote}",
                }], self.workspace)
                if not checked or checked[0]["status"] != "implemented":
                    detail = checked[0].get("note", "") if checked else "no valid citation"
                    return [], ("existing implementation evidence could not be verified: "
                                f"{detail}; cite the actual implementation; acceptance remains unverified")
                origin = "existing"
            if quote not in content:
                return [], f"evidence quote is not present in {rel}"
            accepted.append({"path": os.path.relpath(path, self.workspace).replace("\\", "/"),
                             "quote": quote, "sha256": digest, "origin": origin})
        if not accepted:
            return [], f"no implementation evidence supplied for task {task_id}"
        return accepted, None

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
        """action='done' — also the `done_ids`+`evidence` verb inside a mixed call."""
        ids, bad = self._requested_task_ids(args)
        if not ids:
            return {"error": (
                "action='done' requires `id` (an integer) or `ids` "
                "(a list of integers). Use action='list' to see ids."
                + (f" Not integers: {bad}." if bad else "")
            )}

        done: list[int] = []
        refused: list[dict] = []
        blocked: list[dict] = []
        already_blocked: list[dict] = []
        unknown: list[int] = []
        by_id = {t["id"]: t for t in self._tasks}

        for task_id in ids:
            t = by_id.get(task_id)
            if t is None:
                unknown.append(task_id)
                continue
            was_blocked = bool(t.get("blocked"))
            if t["done"]:
                done.append(task_id)
                continue
            verify = t.get("verify")
            reason = None
            if verify is not None:
                try:
                    verified = bool(verify())
                except Exception as exc:
                    verified = False
                    reason = f"verification could not run ({type(exc).__name__}): {str(exc)[:300]}"
                if verified:
                    t["verification"] = "verified"
                elif reason is None:
                    reason = "its check still fails"
            else:
                evidence, reason = self._task_implementation_evidence(task_id, args)
                if reason is None:
                    t["implementation_evidence"] = evidence
                    t["verification"] = "unverified"
            if reason is not None:
                if was_blocked:
                    # A later repair may make the check pass. Re-evaluate
                    # it, but do not reopen another retry budget on failure.
                    already_blocked.append({"id": task_id, "reason": t.get("blocked_reason", reason)})
                    continue
                # Bound retries, including broken/missing verifiers.
                t["attempts"] = int(t.get("attempts") or 0) + 1
                if t["attempts"] >= _MAX_TASK_VERIFY_ATTEMPTS:
                    # Preserve the unresolved requirement without livelock.
                    t["blocked"] = True
                    t["blocked_reason"] = reason
                    blocked.append({"id": task_id, "reason": reason})
                else:
                    refused.append({
                        "id": task_id,
                        "attempts": t["attempts"],
                        "remaining_attempts": _MAX_TASK_VERIFY_ATTEMPTS - t["attempts"],
                        "reason": reason,
                    })
                continue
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
        if result["unverified_ids"]:
            result["verification_note"] = "Write evidence records implementation only; requirement acceptance is still unverified."
        if already_blocked:
            result["already_blocked"] = already_blocked
            if not done and not refused and not blocked and not unknown:
                result["status"] = "blocked"
        if refused:
            result["refused"] = refused
            result["advice"] = (
                "Do the work for the refused items, then mark them done. "
                "You may pass several ids at once: ids=[1,2,3]."
            )
        if blocked:
            result["blocked"] = blocked
            result["advice"] = (
                f"These items failed their check {_MAX_TASK_VERIFY_ATTEMPTS} "
                "times and are now recorded as BLOCKED. Do NOT call task_list "
                "for them again - move on to the remaining work."
            )
        if unknown:
            result["unknown_ids"] = unknown

        if not done:
            # ``_result_status`` treats an outcome as an error ONLY when the
            # payload carries an "error" key, and the loop guards, tracing
            # and "don't re-attempt" memory all depend on seeing a call that
            # accepted nothing as one. `advice` already says what to do next.
            parts = []
            for item in refused:
                parts.append(
                    f"Task {item['id']} is NOT done - {item['reason']} "
                    f"(attempt {item['attempts']} of {_MAX_TASK_VERIFY_ATTEMPTS})."
                )
            for item in blocked:
                parts.append(
                    f"Task {item['id']} is NOT done and is now BLOCKED "
                    f"after {_MAX_TASK_VERIFY_ATTEMPTS} failed checks."
                )
            for task_id in unknown:
                parts.append(
                    f"No task with id {task_id}. Use action='list' to see ids."
                )
            if parts:
                result["error"] = " ".join(parts)
        return result

    def _do_blocked(self, args: dict) -> dict:
        """action='blocked' — also one entry of the `blocked` list inside a mixed call."""
        ids, bad = self._requested_task_ids(args)
        reason = str(args.get("reason") or "").strip()
        if not ids or bad or not reason:
            return {"error": "action='blocked' requires id or ids and a non-empty reason explaining what remains unresolved."}
        by_id = {t["id"]: t for t in self._tasks}
        if any(task_id not in by_id for task_id in ids):
            return {"error": "Unknown task id. Use action='list' to see ids."}
        for task_id in ids:
            task = by_id[task_id]
            task.pop("dropped", None)
            task.update(done=False, blocked=True, blocked_reason=reason[:2000], verification="unverified")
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
                "action='drop' requires `id` (an integer) and a non-empty `reason` "
                "saying why the user did not ask for it."
            )}
        for t in self._tasks:
            if t["id"] != task_id:
                continue
            if t["done"]:
                return {"error": f"Task {task_id} is already closed."}
            t["done"] = True
            t["dropped"] = reason
            t["blocked"] = False
            t.pop("blocked_reason", None)
            logger.info("Checklist item %d dropped (%s): %r", task_id, reason, t["text"][:80])
            return {"status": "dropped", "id": task_id, "open": len(self.open_tasks())}
        return {"error": f"Unknown task id {task_id}. Use action='list' to see ids."}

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
                "action='add' requires non-empty `text`, or `texts` with "
                "at least one non-empty item."
            )}
        ids: list[int] = []
        appended: set[int] = set()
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
            self._tasks.append({"id": new_id, "text": text, "done": False})
            ids.append(new_id)
            appended.add(new_id)
        if batched:
            return {"status": "added", "ids": ids, "open": len(self.open_tasks())}
        # Single-item shape unchanged, including the "exists" status a
        # caller may branch on.
        only = ids[0]
        return {
            "status": "added" if only in appended else "exists",
            "id": only,
            "open": len(self.open_tasks()),
        }

    def _do_mixed(self, args: dict) -> dict:
        """action='mixed' — several checklist verbs in ONE call.

        Mixing a ``done`` and an ``add`` in the same turn would otherwise need
        two calls (plus often a ``list``) because ``action`` is a single enum.
        Each verb here
        reuses the EXACT single-action handler that ``action='done'`` /
        ``'add'`` / ``'drop'`` / ``'blocked'`` calls, so every gate
        (evidence, deterministic verifiers, the block-after-N-attempts guard,
        drop's reason requirement) still applies per item, unchanged.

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
            _record("done", self._do_done({
                "ids": done_ids, "evidence": args.get("evidence"), "existing": args.get("existing"),
            }))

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
