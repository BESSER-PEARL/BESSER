"""Coerce tool-call inputs back to the shapes their schema declares.

Models sometimes send an array or object argument as a JSON string, often
wrapping the whole input again (common on some Claude models for forced
tool calls), at times encoded twice or with a raw line break inside a value.
Decoding is schema-guided and provider-neutral: only a string where the schema allows no
string is touched, and only when it decodes to the declared shape. The inverse slip,
an edit body (``content``, ``old_text``, ``new_text``) sent as an array of string
chunks, is joined back only where the schema allows nothing but a string.

A whole input that is not an object (a JSON string of the object, an array,
a number) is decoded once more or replaced by the ``INVALID_ARGUMENTS_KEY``
marker, so every consumer of a block's ``input`` gets a dict.
"""

import json
from typing import Any

from besser.spec_driven_agent.agent.tools import INVALID_ARGUMENTS_KEY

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


def normalize_tool_blocks(content: list, tools: list[dict] | None) -> list:
    """Make every ``tool_use`` block's input an object, coerced against the tool it names."""
    schemas = {t.get("name"): t.get("input_schema") for t in tools or []}
    for block in content or []:
        if getattr(block, "type", None) != "tool_use":
            continue
        schema = schemas.get(getattr(block, "name", None))
        current = getattr(block, "input", None)
        if not isinstance(current, dict):
            current = block.input = tool_input_object(current)
        if isinstance(schema, dict) and isinstance(current, dict):
            fixed = coerce_to_schema(current, schema)
            if fixed != current:
                block.input = fixed
    return content
