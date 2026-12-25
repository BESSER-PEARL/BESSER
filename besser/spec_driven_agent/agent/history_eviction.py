"""
Context eviction for the agent loop's message history.

The Phase-2 tool loop re-sends the ENTIRE growing message array to the model on
every turn. The dominant growth term is stale FILE CONTENT:

* the body a ``write_file`` / ``modify_file`` tool_use carried in its ``input``
  (the whole file the model wrote), and
* the body a ``read_file`` tool_result returned (up to ``MAX_FILE_READ`` chars).

Once the model has moved past those turns, the bodies are dead weight — the file
lives on disk and can be re-read on demand (the compaction summary already tells
the model to "re-read before editing"). Re-sending them every turn is what makes
token cost grow ~quadratically with turn count.

This module replaces those stale bodies in OLDER messages with short stubs so the
per-turn context stops re-sending them. Crucially it:

* never REMOVES a block, so every ``tool_use`` keeps its paired ``tool_result``
  (both providers reject an orphaned pair);
* never touches the most recent ``preserve_recent`` messages (the model's active
  working set);
* is pure — it never mutates the caller's message/block objects; it returns a
  new list, building fresh representations only for the blocks it elides and
  keeping every other block by reference.

Content blocks come in two shapes depending on provider/turn: normalized dicts
(the tool_result blocks this repo builds) and SDK objects (Anthropic tool_use
blocks). The helpers below read both; elided blocks are always emitted as plain
dicts, which both provider clients accept as message-content input.

Every eviction rewrites the cached prompt prefix from the first stubbed block
on, so ``evict_superseded_file_bodies`` stubs in batches: nothing until the
stale bodies are a large share of the history, then all of them at once.

Old results of the check and lookup tools (``run_command``, ``search_in_files``,
``list_files``, ``test_api``, ``validate_app``) join a batch once newer results
of the same tool follow, except an open failure (see ``_OBSERVATION_TOOLS``);
they never start one. ``eviction_enabled`` says on which providers it pays.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from besser.spec_driven_agent.agent.tools import dumps_for_model, parse_tool_result

logger = logging.getLogger(__name__)

# File-writing tools whose tool_use ``input`` carries a large body we can elide.
_FILE_WRITE_TOOLS = frozenset({"write_file", "modify_file", "replace_file_lines"})
# Input keys that hold a file body (never elide ``path`` — the model needs it).
_BODY_INPUT_KEYS = frozenset({"content", "new_content", "file_text", "text", "new_str", "old_text", "new_text"})
# Shown in place of a refused edit's body; the write tools refuse it as content.
REJECTED_DRAFT_PLACEHOLDER = (
    "[Rejected draft omitted; NOT applied. Read current source and write a corrected replacement.]")
# Shown in place of an evicted edit body; the write tools refuse it as content too.
EVICTED_EDIT_BODY = (
    "[Earlier edit body omitted from the conversation; this does not mean it was applied. "
    "Check its tool result and call read_file for current contents.]")

_EDIT_RESULT_TOOLS = _FILE_WRITE_TOOLS | {"delete_file"}
# A batch waits until the stale bodies are this share of the history: one prefix
# rewrite then removes at least that much from every later request.
DEFAULT_BATCH_SHARE = 1 / 3
DEFAULT_MIN_BATCH_CHARS = 20_000
# A body this many turns old is stale unless it is the newest read of a file
# not edited since.
DEFAULT_STALE_AFTER_TURNS = 8

# Don't bother eliding anything smaller than this — the stub itself costs tokens,
# and small results (a write ack, a short file) aren't the problem.
DEFAULT_MIN_BODY_CHARS = 600
# Keep the most recent N messages fully intact (the active working set). Matches
# compaction's COMPACT_PRESERVE_RECENT so the two policies agree.
DEFAULT_PRESERVE_RECENT = 6

# Tools whose results the model gets again by calling the tool again. An old
# result is stale once this many newer results of the same tool follow, unless
# it is the newest result of its command / scenario and a failure: the model
# must still act on that one. They are stubbed with a batch of file bodies but
# do not count toward starting one: replayed on 138 traced runs, letting these
# small results start batches doubled the cache rewrites and lowered the net
# saving (1.3% to 0.8% of cost); riding along adds a little.
_OBSERVATION_TOOLS = frozenset({"run_command", "search_in_files", "list_files", "test_api", "validate_app"})
DEFAULT_KEEP_OBSERVATIONS = 2


def eviction_enabled(setting: bool | None, *, anthropic_cache: bool) -> bool:
    """Whether eviction runs: ``setting`` when given, else on except on Anthropic's API.

    On Anthropic a batch rewrites the history at 1.25x the input price and
    takes every thinking block out (``without_thinking_blocks``), so the
    history after the oldest one is rewritten too. 108 replayed Claude runs,
    none over 40 calls, showed no saving: 0.6% more cost without the call
    gate, no batch with it. Elsewhere a rewrite costs the input price, and
    free-tier and OpenAI runs of 60+ calls saved about 5% of cost net.
    """
    return (not anthropic_cache) if setting is None else setting


def _block_type(block: Any) -> Any:
    if isinstance(block, dict):
        return block.get("type")
    return getattr(block, "type", None)


def _stub_edits_summary(placeholder: str, edits: list) -> str:
    """Return a compact placeholder string preserving the hunk count for ``edits``."""
    count = len(edits)
    return f"{placeholder} ({count} {'hunk' if count == 1 else 'hunks'})"


def _rejected_draft_input(args: dict) -> dict[str, Any]:
    """Return a copy of ``args`` with body keys and ``edits[]`` stubbed."""
    stubbed: dict[str, Any] = {}
    for key, value in args.items():
        if key in _BODY_INPUT_KEYS:
            stubbed[key] = REJECTED_DRAFT_PLACEHOLDER
        elif key == "edits" and isinstance(value, list):
            stubbed[key] = _stub_edits_summary(REJECTED_DRAFT_PLACEHOLDER, value)
        else:
            stubbed[key] = value
    return stubbed


def _tool_use_body_chars(args: dict, min_body_chars: int) -> int:
    """Total character size of elidable body fields in a file-edit ``tool_use`` input."""
    total = 0
    for key, value in args.items():
        if key in _BODY_INPUT_KEYS and isinstance(value, str) and len(value) >= min_body_chars:
            total += len(value)
        elif key == "edits" and isinstance(value, list):
            serialized_len = len(_stringify(value))
            if serialized_len >= min_body_chars:
                total += serialized_len
    return total


def without_rejected_edit_drafts(messages: list[dict]) -> list[dict]:
    """A request-only projection: keep errors/current code, omit refused drafts.

    Replaying an invalid candidate beside each fresh read anchored Qwen to that
    candidate, even after changing editor tools. Do not make the model copy it
    again. Preserve IDs, ordering, successful edits and the original trace/history.
    Nothing is inferred applied; tool results retain their failure and guidance.
    """
    calls = _answered_calls(messages)
    # (index of the assistant message, tool_use id) of each refused edit.
    rejected = set()
    for index, message in enumerate(messages):
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            bid = _block_get(block, "tool_use_id")
            if _block_type(block) != "tool_result" or calls[index].get(bid, {}).get("name") not in _FILE_WRITE_TOOLS:
                continue
            try:
                result = json.loads(_block_get(block, "content"))
            except (TypeError, ValueError):
                continue
            if isinstance(result, dict) and result.get("error"):
                rejected.add((index - 1, bid))
    if not rejected:
        return messages
    projected = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            projected.append(message)
            continue
        blocks = []
        for block in content:
            if _block_type(block) == "tool_use" and (index, _block_get(block, "id")) in rejected:
                args = _block_get(block, "input") or {}
                if not isinstance(args, dict):
                    blocks.append(block)
                    continue
                blocks.append({"type": "tool_use", "id": _block_get(block, "id"),
                    "name": _block_get(block, "name"), "input": _rejected_draft_input(args)})
            elif (_block_type(block) == "tool_result"
                  and (index - 1, _block_get(block, "tool_use_id")) in rejected):
                result = json.loads(_block_get(block, "content"))
                result.pop("would_write", None)
                blocks.append({"type": "tool_result", "tool_use_id": _block_get(block, "tool_use_id"),
                               "content": dumps_for_model(result), "is_error": True})
            else:
                blocks.append(block)
        projected.append({**message, "content": blocks})
    return projected


# Anthropic reasoning blocks. Each one is signed over the conversation that
# produced it (system prompt, tools, every earlier message).
_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})
# What an assistant turn holds once its only blocks were reasoning: both
# providers reject an assistant message with no content.
_THINKING_ONLY_TURN_TEXT = "(reasoning omitted)"


def without_thinking_blocks(messages: list[dict]) -> tuple[list[dict], int]:
    """``(messages, removed)`` with every thinking block taken out.

    Call it whenever the history a thinking block was produced in stops being
    the history that is sent: a compaction that keeps recent turns, an
    eviction that stubs earlier ones, a resume that rebuilds the system
    prompt. Claude models from Fable 5.1 / Opus 5.5 / Sonnet 5.5 / Haiku 5.5
    on answer a replayed block whose prefix changed with HTTP 400 ("The block
    is bound to a different conversation"); removing ALL of them is the
    documented recovery, and text and tool calls stay. Pure: returns the
    input list itself when there is nothing to remove.
    """
    removed = 0
    out: list[dict] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            out.append(message)
            continue
        kept = [block for block in content if _block_type(block) not in _THINKING_BLOCK_TYPES]
        if len(kept) == len(content):
            out.append(message)
            continue
        removed += len(content) - len(kept)
        out.append({**message, "content": kept or [
            {"type": "text", "text": _THINKING_ONLY_TURN_TEXT}]})
    return (out, removed) if removed else (messages, 0)


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return str(value)


def _answered_calls(messages: list[dict]) -> list[dict[str, dict[str, Any]]]:
    """Per message, ``{tool_use id: {name, path}}`` of the calls its
    tool_results can answer: those of the assistant message right before it.

    Lets a ``tool_result`` (which carries only ``tool_use_id``) be attributed to
    the tool that produced it, so we elide only read_file results — not, say, a
    validation summary the model still needs. Paired by position, as both
    providers pair them: an OpenAI-compatible gateway may reuse an id in a
    later turn, and a history-wide id lookup then credits one call's result to
    another.
    """
    answered: list[dict[str, dict[str, Any]]] = []
    previous: dict[str, dict[str, Any]] = {}
    for msg in messages:
        answered.append(previous)
        content = msg.get("content")
        previous = {}
        if msg.get("role") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if _block_type(block) != "tool_use":
                continue
            bid = _block_get(block, "id")
            if not isinstance(bid, str):
                continue
            inp = _block_get(block, "input") or {}
            path = inp.get("path") if isinstance(inp, dict) else None
            previous[bid] = {"name": _block_get(block, "name"), "path": path,
                             "input": inp if isinstance(inp, dict) else {}}
    return answered


def _elide_tool_use(block: Any, min_body_chars: int) -> tuple[Any, bool]:
    """If ``block`` is a file-write tool_use with a large body, return a dict
    copy with the body replaced by a stub. Otherwise return (block, False)."""
    if _block_type(block) != "tool_use":
        return block, False
    name = _block_get(block, "name")
    if name not in _FILE_WRITE_TOOLS:
        return block, False
    inp = _block_get(block, "input")
    if not isinstance(inp, dict):
        return block, False
    new_input: dict[str, Any] = {}
    elided = False
    for key, val in inp.items():
        if (
            key in _BODY_INPUT_KEYS
            and isinstance(val, str)
            and len(val) >= min_body_chars
        ):
            new_input[key] = EVICTED_EDIT_BODY
            elided = True
        elif (
            key == "edits"
            and isinstance(val, list)
            and len(_stringify(val)) >= min_body_chars
        ):
            new_input[key] = _stub_edits_summary(EVICTED_EDIT_BODY, val)
            elided = True
        else:
            new_input[key] = val
    if not elided:
        return block, False
    return (
        {
            "type": "tool_use",
            "id": _block_get(block, "id"),
            "name": name,
            "input": new_input,
        },
        True,
    )


def _observation_stub(name: str, args: dict, result: dict | None, chars: int) -> str:
    """What replaces an old check or lookup result: what it was and how to get it again."""
    result = result or {}
    if name == "run_command":
        outcome = "an error" if result.get("error") else f"exit code {result.get('exit_code')}"
        note = (f"Earlier run_command output ({chars} chars, {outcome}) omitted to save context. "
                f"Run the command again if you need its output: {str(args.get('command') or '')[:200]}")
        if result.get("full_output_path"):
            note += f" Its full output was saved to {result['full_output_path']}."
    elif name == "test_api":
        scenario = f" for scenario {args['scenario_id']}" if args.get("scenario_id") else ""
        note = (f"Earlier test_api result{scenario} ({chars} chars, status "
                f"{result.get('status') or 'error'}) omitted to save context; newer test_api results "
                "follow. Call test_api again for a current result.")
    elif name == "validate_app":
        note = (f"Earlier validate_app result ({chars} chars) omitted to save context; newer "
                "validate_app results follow. Call validate_app again for the current state.")
    else:
        what = repr(str(args.get("pattern") or ""))[:120] if name == "search_in_files" else (
            args.get("path") or "the workspace")
        note = (f"Earlier {name} result for {what} ({chars} chars) omitted to save context. "
                f"Call {name} again if you need it.")
    return json.dumps({"note": note})


def _elide_tool_result(
    block: Any, calls: dict[str, dict[str, Any]], min_body_chars: int, observations: bool = False,
) -> tuple[Any, bool]:
    """If ``block`` is a large read_file tool_result (or, with ``observations``, a
    large result of an ``_OBSERVATION_TOOLS`` tool), return a dict copy with the
    body replaced by a stub. Otherwise return (block, False). ``calls`` are the
    tool calls this block's message answers (see ``_answered_calls``)."""
    if _block_type(block) != "tool_result":
        return block, False
    bid = _block_get(block, "tool_use_id")
    info = calls.get(bid) if isinstance(bid, str) else None
    name = info.get("name") if info else None
    if name != "read_file" and not (observations and name in _OBSERVATION_TOOLS):
        return block, False
    content = _block_get(block, "content")
    body = _stringify(content)
    if len(body) < min_body_chars:
        return block, False
    path = info.get("path")
    if name != "read_file":
        stub = _observation_stub(name, info.get("input") or {}, _parsed_result(block), len(body))
    else:
        stub = json.dumps(
            {
                "note": (
                    f"read_file result for {path or 'this file'} "
                    f"({len(body)} chars) elided to save context — call read_file "
                    f"again if you need its current contents."
                )
            }
        )
    new_block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": bid,
        "content": stub,
    }
    # Preserve an is_error flag if the original carried one.
    is_error = _block_get(block, "is_error")
    if is_error is not None:
        new_block["is_error"] = is_error
    return new_block, True


def evict_stale_file_bodies(
    messages: list[dict],
    *,
    preserve_recent: int = DEFAULT_PRESERVE_RECENT,
    min_body_chars: int = DEFAULT_MIN_BODY_CHARS,
) -> tuple[list[dict], int]:
    """Return ``(new_messages, elided_count)`` with stale file bodies stubbed.

    Elides ``write_file``/``modify_file`` bodies and ``read_file`` results in all
    but the last ``preserve_recent`` messages. Never removes a block (pairing is
    preserved) and never mutates the input; unchanged blocks are shared by
    reference. ``elided_count`` is how many blocks were stubbed (0 → nothing
    changed and the original list is returned unchanged).
    """
    if not isinstance(messages, list) or len(messages) <= preserve_recent:
        return messages, 0
    cutoff = len(messages) - preserve_recent
    return _stub_bodies(messages, lambda index, block: index < cutoff, min_body_chars)


def evict_superseded_file_bodies(
    messages: list[dict],
    *,
    preserve_recent: int = DEFAULT_PRESERVE_RECENT,
    min_body_chars: int = DEFAULT_MIN_BODY_CHARS,
    stale_after_turns: int = DEFAULT_STALE_AFTER_TURNS,
    batch_share: float = DEFAULT_BATCH_SHARE,
    min_batch_chars: int = DEFAULT_MIN_BATCH_CHARS,
    keep_observations: int = DEFAULT_KEEP_OBSERVATIONS,
) -> tuple[list[dict], int]:
    """``(new_messages, stubbed)``: every stale body stubbed in one batch, or none.

    Stale, outside the last ``preserve_recent`` messages:

    * a read whose lines a later read shows again, or of a file a later
      ``write_file`` or ``delete_file`` replaced;
    * a read of a file edited since, once ``stale_after_turns`` turns old;
    * an applied edit's body that a later whole-file read or ``write_file``
      supersedes, or that is ``stale_after_turns`` turns old;
    * a result of an ``_OBSERVATION_TOOLS`` tool followed by
      ``keep_observations`` newer results of that tool, unless it is a
      failure and the newest result of its command, scenario or search.

    The newest read of lines of a file not edited since is kept however old:
    the model edits from it, with its read_id. Nothing is stubbed until the
    stale file bodies reach ``batch_share`` of the history and ``min_batch_chars``.
    Refused edits are not counted: their bodies never reach a request (see
    ``without_rejected_edit_drafts``).
    """
    if not isinstance(messages, list) or len(messages) <= preserve_recent:
        return messages, 0
    cutoff = len(messages) - preserve_recent
    stale: set[int] = set()     # id() of the blocks to stub
    stale_chars = 0
    later_reads: dict[str, list[tuple[int, float]]] = {}
    edited: set[str] = set()
    replaced: set[str] = set()
    newer_results: dict[str, int] = {}     # per observation tool, results seen (newest first)
    newer_keys: set[tuple] = set()
    turns_after = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        answer = messages[index + 1].get("content") if index + 1 < len(messages) else None
        results = {_block_get(block, "tool_use_id"): block for block in answer
                   if _block_type(block) == "tool_result"} if isinstance(answer, list) else {}
        events: list[tuple[str, str, Any]] = []
        # Newest first within a turn too: the later of two calls is the newer result.
        for block in reversed(content) if isinstance(content, list) else []:
            args = _block_get(block, "input")
            if _block_type(block) != "tool_use" or not isinstance(args, dict):
                continue
            path = str(args.get("path") or "").replace("\\", "/").strip().removeprefix("./")
            result_block = results.get(_block_get(block, "id"))
            result = _parsed_result(result_block)
            name = _block_get(block, "name")
            if name in _OBSERVATION_TOOLS and result_block is not None:
                newer = newer_results.get(name, 0)
                newer_results[name] = newer + 1
                key = _observation_key(name, args)
                open_failure = key not in newer_keys and _is_failure(name, result)
                newer_keys.add(key)
                body = len(_stringify(_block_get(result_block, "content")))
                if index < cutoff and body >= min_body_chars and newer >= keep_observations and not open_failure:
                    stale.add(id(result_block))
                continue
            if not path or result is None or result.get("error"):
                continue
            if name == "read_file":
                if "content" not in result:     # an "unchanged" stub shows no lines
                    continue
                start = int(result.get("start_line") or 1)
                whole = not args.get("offset") and args.get("limit") is None and not result.get("truncated")
                span = (start, float("inf") if whole else int(result.get("end_line") or start))
                body = len(_stringify(_block_get(result_block, "content")))
                if index < cutoff and body >= min_body_chars and (
                        any(s <= span[0] and e >= span[1] for s, e in later_reads.get(path, ()))
                        or path in replaced
                        or (path in edited and turns_after >= stale_after_turns)):
                    stale.add(id(result_block))
                    stale_chars += body
                events.append(("read", path, span))
            elif name in _EDIT_RESULT_TOOLS:
                body = _tool_use_body_chars(args, min_body_chars)
                if index < cutoff and body and (
                        any(s <= 1 and e == float("inf") for s, e in later_reads.get(path, ()))
                        or path in replaced or turns_after >= stale_after_turns):
                    stale.add(id(block))
                    stale_chars += body
                events.append(("replace" if name in ("write_file", "delete_file") else "edit", path, None))
        for kind, path, span in events:
            if kind == "read":
                later_reads.setdefault(path, []).append(span)
            else:
                edited.add(path)
                if kind == "replace":
                    replaced.add(path)
        turns_after += 1
    history_chars = sum(_message_chars(message) for message in messages)
    if not stale or stale_chars < max(min_batch_chars, batch_share * history_chars):
        return messages, 0
    return _stub_bodies(messages, lambda index, block: id(block) in stale, min_body_chars, observations=True)


def _observation_key(name: str, args: dict) -> tuple:
    """What a newer result must repeat to settle an older failure: the same command,
    test_api scenario (or requests), search or listing."""
    if name == "run_command":
        return name, " ".join(str(args.get("command") or "").split())
    if name == "test_api":
        if args.get("scenario_id"):
            return name, str(args["scenario_id"])
        requests = args.get("requests") if isinstance(args.get("requests"), list) else []
        return name, str(args.get("action") or "run"), tuple(
            (str(r.get("method")), str(r.get("path"))) for r in requests if isinstance(r, dict))
    if name == "search_in_files":
        return name, str(args.get("pattern")), str(args.get("path"))
    if name == "list_files":
        return name, str(args.get("path"))
    return (name,)


def _is_failure(name: str, result: dict | None) -> bool:
    """Whether a check's result reports something the model must still fix. A
    result that is not a JSON object counts as one: nothing says it passed."""
    if result is None or result.get("error"):
        return True
    if name == "run_command":
        return result.get("success") is False or result.get("exit_code") not in (0, None)
    if name == "test_api":
        return result.get("status") != "passed"
    if name == "validate_app":
        return result.get("verified") is not True or bool(result.get("blocker_count"))
    return False


def unseen_after_eviction(before: list[dict], after: list[dict]) -> set[str]:
    """Paths whose body ``after`` stubbed and of which it shows no whole copy:
    no whole-file read and no ``write_file`` body left."""
    calls = _answered_calls(before)
    stubbed: set[str] = set()
    for index, (old, new) in enumerate(zip(before, after)):
        if old is new:
            continue
        for block, stub in zip(old["content"], new["content"]):
            if block is stub:
                continue
            if _block_type(block) == "tool_use":
                stubbed.add(_path_key((_block_get(block, "input") or {}).get("path")))
            elif (call := calls[index].get(_block_get(block, "tool_use_id"), {})).get("name") == "read_file":
                # A stubbed search or listing names a folder, not a file the model had in view.
                stubbed.add(_path_key(call.get("path")))
    return stubbed - files_shown_whole(after) if stubbed else stubbed


def files_shown_whole(messages: list[dict]) -> set[str]:
    """Paths of which ``messages`` show a whole copy: a whole-file read or a ``write_file`` body."""
    shown: set[str] = set()
    for index, message in enumerate(messages[:-1]):
        content, answer = message.get("content"), messages[index + 1].get("content")
        if message.get("role") != "assistant" or not isinstance(content, list) or not isinstance(answer, list):
            continue
        results = {_block_get(block, "tool_use_id"): block for block in answer
                   if _block_type(block) == "tool_result"}
        for block in content:
            args = _block_get(block, "input")
            result = _parsed_result(results.get(_block_get(block, "id")))
            if _block_type(block) != "tool_use" or not isinstance(args, dict) or not result or result.get("error"):
                continue
            name = _block_get(block, "name")
            if (name == "write_file" and args.get("content") != EVICTED_EDIT_BODY) or (
                    name == "read_file" and "content" in result and not result.get("truncated")
                    and not args.get("offset") and args.get("limit") is None):
                shown.add(_path_key(args.get("path")))
    return shown


def _path_key(path: Any) -> str:
    """A path as the executor keys what the model has seen."""
    return str(path or "").replace("\\", "/").strip()


def _parsed_result(block: Any) -> dict | None:
    """A tool result's fields (a JSON object or a plain-text read), or None."""
    if block is None:
        return None
    return parse_tool_result(_stringify(_block_get(block, "content")))


def _message_chars(message: Any) -> int:
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return len(_stringify(content or ""))
    return sum(len(_stringify(_block_get(block, "text") or _block_get(block, "input")
                              or _block_get(block, "content") or "")) for block in content)


def _stub_bodies(messages: list[dict], eligible, min_body_chars: int,
                 observations: bool = False) -> tuple[list[dict], int]:
    """Stub the large file bodies (and, with ``observations``, the large
    ``_OBSERVATION_TOOLS`` results) of the blocks ``eligible(index, block)`` accepts."""
    calls = _answered_calls(messages)
    elided = 0
    out: list[dict] = []
    for i, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_content: list[Any] = []
        changed = False
        for block in content:
            btype = _block_type(block)
            nb, did = block, False
            if eligible(i, block):
                if btype == "tool_use":
                    nb, did = _elide_tool_use(block, min_body_chars)
                elif btype == "tool_result":
                    nb, did = _elide_tool_result(block, calls[i], min_body_chars, observations)
            if did:
                elided += 1
                changed = True
            new_content.append(nb)
        out.append({**msg, "content": new_content} if changed else msg)
    if elided == 0:
        return messages, 0
    logger.info("History eviction: stubbed %d stale body/bodies", elided)
    return out, elided
