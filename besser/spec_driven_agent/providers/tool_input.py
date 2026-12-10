"""Coerce tool-call inputs back to the shapes their schema declares.

Models sometimes send an array or object argument as a JSON string, often
wrapping the whole input again (common on some Claude models for forced
tool calls), at times encoded twice or with a raw line break inside a value.
Decoding is schema-guided and provider-neutral: only a string where the schema allows no
string is touched, and only when it decodes to the declared shape. The inverse slip,
an edit body (``content``, ``old_text``, ``new_text``) sent as an array of string
chunks, is joined back only where the schema allows nothing but a string.

A call naming a tool the request did not offer is renamed to the offered tool
it plainly means (``bash`` to ``run_command``, ``WriteFile`` to ``write_file``),
never when two offered tools could be meant.

A whole input that is not an object (a JSON string of the object, an array,
a number) is decoded once more or replaced by the ``INVALID_ARGUMENTS_KEY``
marker, so every consumer of a block's ``input`` gets a dict.
"""

import json
import logging
import re
from typing import Any

from besser.spec_driven_agent.agent.tools import INVALID_ARGUMENTS_KEY

logger = logging.getLogger(__name__)

_CONTAINERS = {"array": list, "object": dict}
# The edit bodies a model may send as string chunks. Not every string: a
# ``command`` sent as argv (["npm", "install"]) must not run as "npminstall".
_CHUNKED_BODY_KEYS = frozenset({"content", "old_text", "new_text"})

# JSON type names for the marker's message, by the Python type json.loads gives.
_JSON_TYPE_NAMES = {str: "a string", list: "an array", int: "a number", float: "a number",
                    bool: "a boolean", type(None): "null"}


def tool_input_object(value: Any) -> dict:
    """``value`` as a tool call's input object: a dict as is, a string holding
    one decoded (some models encode the arguments twice), anything else the
    ``INVALID_ARGUMENTS_KEY`` marker the executor answers with an error."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if isinstance(value, dict):
        return value
    kind = _JSON_TYPE_NAMES.get(type(value), type(value).__name__)
    return {INVALID_ARGUMENTS_KEY: f"they decode to {kind}, not to an object"}


def _types(schema: dict) -> set[str]:
    declared = schema.get("type")
    types = set(declared if isinstance(declared, list) else [declared] if declared else [])
    for option in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        if isinstance(option, dict):
            types |= _types(option)
    return types


def _decode(value: str, types: set[str], key: str | None) -> Any:
    try:
        # strict=False: a value written as text may hold a raw line break.
        decoded = json.loads(value, strict=False)
        if isinstance(decoded, str):  # encoded twice
            decoded = json.loads(decoded, strict=False)
    except ValueError:
        return None
    # '{"requirements": [...]}' sent as the value of "requirements".
    if ("array" in types and isinstance(decoded, dict) and len(decoded) == 1
            and isinstance(decoded.get(key), list)):
        decoded = decoded[key]
    if any(isinstance(decoded, _CONTAINERS[t]) for t in types & _CONTAINERS.keys()):
        return decoded
    return None


def coerce_to_schema(value: Any, schema: Any, key: str | None = None) -> Any:
    """``value`` with stringified arrays/objects decoded wherever ``schema``
    requires one, and an edit body split into string chunks (MiniMax) joined where
    only a string is allowed; everything else is returned unchanged."""
    if not isinstance(schema, dict):
        return value
    types = _types(schema)
    if (key in _CHUNKED_BODY_KEYS and types == {"string"} and isinstance(value, list) and value
            and all(isinstance(v, str) for v in value)):
        return "".join(value)
    if isinstance(value, str) and "string" not in types and types & _CONTAINERS.keys():
        decoded = _decode(value, types, key)
        if decoded is not None:
            value = decoded
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        return {k: coerce_to_schema(v, properties.get(k), k) for k, v in value.items()}
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [coerce_to_schema(v, schema["items"]) for v in value]
    return value


def _fold(name: str) -> str:
    """``name`` compared without case, ``_``, ``-`` or spaces: ``WriteFile`` is ``write_file``."""
    return re.sub(r"[^0-9a-z]", "", name.casefold())


# Names other agents' tools use (OpenHands TOOL_NAME_ALIASES, Claude Code), by folded
# name, applied only to a name the run does not offer and only to a tool it does.
_TOOL_ALIASES = {_fold(alias): tool for alias, tool in {
    "bash": "run_command", "shell": "run_command", "sh": "run_command", "terminal": "run_command",
    "execute_bash": "run_command", "execute_command": "run_command", "run_shell_command": "run_command",
    "write": "write_file", "create_file": "write_file", "write_to_file": "write_file",
    "edit": "modify_file", "edit_file": "modify_file", "str_replace": "modify_file",
    "replace_in_file": "modify_file",
    "read": "read_file", "view": "read_file", "view_file": "read_file", "cat": "read_file",
    "ls": "list_files", "list_dir": "list_files", "list_directory": "list_files",
    "grep": "search_in_files", "search_files": "search_in_files",
}.items()}


def resolve_tool_name(name: str, offered: list[str]) -> str | None:
    """The offered tool ``name`` means, or None when no single one is meant.

    An offered name is itself. Otherwise the name is cut to its leading
    identifier (``str_replace </parameter``), then matched by folded spelling,
    then through ``_TOOL_ALIASES``. Offered names that fold alike match nothing.
    """
    if name in offered:
        return name
    match = re.match(r"\s*([A-Za-z_][\w\-]*)", name or "")
    if not match:
        return None
    key = _fold(match.group(1))
    by_fold: dict[str, list[str]] = {}
    for tool in offered:
        by_fold.setdefault(_fold(tool), []).append(tool)
    candidates = by_fold.get(key) or by_fold.get(_fold(_TOOL_ALIASES.get(key, "")))
    return candidates[0] if candidates and len(candidates) == 1 else None


def normalize_tool_blocks(content: list, tools: list[dict] | None) -> list:
    """Make every ``tool_use`` block's input an object, coerced against the tool it names,
    and rename a call to a tool the request did not offer when it plainly means one
    that it did (``resolve_tool_name``), so the history and the executor see that name."""
    schemas = {t.get("name"): t.get("input_schema") for t in tools or []}
    for block in content or []:
        if getattr(block, "type", None) != "tool_use":
            continue
        name = getattr(block, "name", None)
        if isinstance(name, str) and schemas and name not in schemas:
            resolved = resolve_tool_name(name, list(schemas))
            if resolved:
                logger.info("Tool call %r read as %s", name, resolved)
                block.name = resolved
        schema = schemas.get(getattr(block, "name", None))
        current = getattr(block, "input", None)
        if not isinstance(current, dict):
            current = block.input = tool_input_object(current)
        if isinstance(schema, dict) and isinstance(current, dict):
            fixed = coerce_to_schema(current, schema)
            if fixed != current:
                block.input = fixed
    return content
