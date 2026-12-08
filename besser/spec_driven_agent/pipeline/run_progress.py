"""What the run card says the agent is doing while it plans and works.

Each sentence is built from facts the harness has: the phase, the kind of each
tool call, the file it edits and the checklist item that names that file. None
quotes the model's own text, and none needs a model call.
"""

from __future__ import annotations

import posixpath
import time
from collections.abc import Callable

PLANNING_STEP = "Planning the work: making a checklist from the request"
STARTING_STEP = "Starting the work"

_EDIT_TOOLS = frozenset({"write_file", "modify_file", "replace_file_lines", "delete_file"})
_READ_TOOLS = frozenset({"read_file", "list_files", "search_in_files"})
# What a batch runs after its edits, most telling first.
_RUNS = (
    ("run_command", "running a command the agent wrote"),
    ("test_api", "testing the app through its API"),
    ("validate_app", "running the app's checks"),
)
_MAX_PATH_CHARS = 60
# The card lists a checklist this long at most, each item cut to this many characters.
MAX_CHECKLIST_ITEMS = 50
MAX_CHECKLIST_TEXT = 240
# A step stays on the card at least this long, so a fast run of turns does not flicker.
MIN_STEP_SECONDS = 2.0


def _path(args: object) -> str | None:
    """The workspace path a file tool call names, normalized, or None."""
    if not isinstance(args, dict):
        return None
    raw = args.get("path", args.get("file_path"))
    if not isinstance(raw, str) or not raw.strip():
        return None
    return posixpath.normpath(raw.strip().replace("\\", "/"))


def _short(path: str) -> str:
    return path if len(path) <= _MAX_PATH_CHARS else "..." + path[-(_MAX_PATH_CHARS - 3):]


def batch_step(calls: list[tuple[str, object]], open_tasks: list[dict]) -> str | None:
    """The sentence for one turn's tool calls, ``(name, input)`` each; None when it says nothing new.

    ``open_tasks`` are the checklist's open items; an edit to a file one of them
    names is said to be work on that item.
    """
    names = {name for name, _ in calls}
    edited = list(dict.fromkeys(path for name, args in calls if name in _EDIT_TOOLS and (path := _path(args))))
    runs = next((text for tool, text in _RUNS if tool in names), None)
    if edited:
        step = f"Editing {_short(edited[0])}" + (
            f" and {len(edited) - 1} more file{'s' if len(edited) > 2 else ''}" if len(edited) > 1 else "")
        item = next((task["id"] for task in open_tasks if set(task.get("files") or ()) & set(edited)), None)
        if item is not None:
            step += f" (checklist item {item})"
        return step + (f", then {runs}" if runs else "")
    if runs:
        return runs[0].upper() + runs[1:]
    if any(name.startswith("generate_") for name in names):
        return "Running a BESSER generator"
    if names & _READ_TOOLS:
        return "Reading the code"
    return None


def checklist_items(snapshot: list[dict]) -> list[dict]:
    """The checklist as the run card shows it: ``{id, text, state}`` per item, ``state`` one of
    ``open``, ``done``, ``blocked`` or ``dropped`` (``ToolExecutor.task_snapshot`` rows in)."""
    items = []
    for task in snapshot[:MAX_CHECKLIST_ITEMS]:
        text = str(task.get("text") or "")
        state = ("dropped" if task.get("dropped") else "blocked" if task.get("blocked")
                 else "done" if task.get("done") else "open")
        items.append({"id": task.get("id"), "state": state,
                      "text": text if len(text) <= MAX_CHECKLIST_TEXT else text[:MAX_CHECKLIST_TEXT - 3] + "..."})
    return items


class StepThrottle:
    """Sends a step only when it differs from the one shown and that one has been
    shown ``min_seconds``; a step held back is sent at the next ``flush``."""

    def __init__(self, send: Callable[[str], None], min_seconds: float = MIN_STEP_SECONDS,
                 clock: Callable[[], float] = time.monotonic):
        self._send, self._min, self._clock = send, min_seconds, clock
        self._shown: str | None = None
        self._shown_at = 0.0
        self._pending: str | None = None

    def say(self, step: str | None) -> None:
        if not step:
            return
        if step == self._shown:
            self._pending = None
        elif self._shown is not None and self._clock() - self._shown_at < self._min:
            self._pending = step
        else:
            self._show(step)

    def flush(self) -> None:
        if self._pending and self._clock() - self._shown_at >= self._min:
            self._show(self._pending)

    def _show(self, step: str) -> None:
        self._shown, self._shown_at, self._pending = step, self._clock(), None
        self._send(step)
