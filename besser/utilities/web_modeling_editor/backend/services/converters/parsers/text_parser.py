"""
Text parsing utilities for converting JSON to BUML format.
"""

import difflib
import logging
import re
import unicodedata
from typing import Optional

from besser.utilities.web_modeling_editor.backend.constants.constants import VALID_PRIMITIVE_TYPES

logger = logging.getLogger(__name__)


def sanitize_text(text):
    """Normalize unicode and strip control characters from user-provided text.

    The result is stored verbatim in metamodel objects, so no escaping happens
    here: quoting and backslash-escaping belong to code emission
    (``besser.utilities.buml_code_builder.common._escape_python_string``).
    Escaping at this point would be applied again by the code builders and
    grow on every JSON -> BUML -> JSON round trip.
    """
    if not isinstance(text, str):
        return text
    # One spelling for each accented letter, so equal texts compare equal; NFKC and NFKD would rewrite "m²" and "…"
    text = unicodedata.normalize("NFC", text)
    # Strip control characters but keep Unicode letters and symbols
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)


_CLOSING = {"(": ")", "[": "]", "{": "}", "<": ">"}


def _end_of_quoted(text: str, start: int) -> Optional[int]:
    """Where the quoted value that opens at ``start`` ends, or None when it is never closed. ``\\`` escapes the
    next character."""
    position = start + 1
    while position < len(text):
        if text[position] == text[start]:
            return position + 1
        position += 2 if text[position] == "\\" else 1
    return None


def split_top_level(text: str, separator: str, maxsplit: int = -1) -> list[str]:
    """``text`` split on ``separator`` where it stands outside quotes and brackets.

    ``"a: str = 'x,y', b: int"`` splits on ``,`` into two parts. A quote opens a value only after
    a separator, a space, ``=`` or a bracket, so the apostrophe of ``it's`` is an ordinary
    character; a quote or bracket that is never closed is one too.
    """
    parts, start, position, closing = [], 0, 0, []
    last = {char: text.rfind(char) for char in _CLOSING.values()}
    unclosed = set()  # the quotes found open to the end: a later one of the kind is too, so the text is read once
    while position < len(text):
        char = text[position]
        before = text[position - 1] if position else " "
        if char in "'\"" and char not in unclosed and not (before.isalnum() or before == "_"):
            end = _end_of_quoted(text, position)
            if end is not None:
                position = end
                continue
            unclosed.add(char)
        if closing and char == closing[-1]:
            closing.pop()
        elif char in _CLOSING and last[_CLOSING[char]] > position:
            closing.append(_CLOSING[char])
        elif not closing and text.startswith(separator, position) and maxsplit != len(parts):
            parts.append(text[start:position])
            position += len(separator)
            start = position
            continue
        position += 1
    return [*parts, text[start:]]


def unquote(text: str) -> str:
    """``text`` without the pair of quotes around it, if it has one."""
    text = text.strip()
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"" else text


def type_before_name(text: str, user_types) -> tuple[Optional[str], str]:
    """The type and the name of a declaration written as in Java, ``int age``; ``(None, text)`` for any other text."""
    words = text.split()
    if len(words) == 2:
        try:
            return resolve_type_name(words[0], user_types), words[1]
        except ValueError:
            pass
    return None, text.strip()


def resolve_type_name(text: str, user_types) -> str:
    """The B-UML name of the type written as ``text``: one of ``user_types`` or a primitive type.

    Common spellings of a primitive type are read (``String``, ``Integer``, ``long``, ``Decimal``).

    Raises:
        ValueError: for any other text, with what to write instead. The caller says where the type stands.
    """
    text = text.strip()
    if text in user_types:
        return text
    primitive = VALID_PRIMITIVE_TYPES.get(text.lower())
    if primitive is not None:
        return primitive
    names = [name for name in sorted(user_types) if name.lower() == text.lower()]
    if names:
        raise ValueError(f"did you mean '{names[0]}'? Names are case-sensitive")
    # List<Book>, list[Book], Book[] and Book[0..*]
    name, opening, _ = text.partition("<" if text.endswith(">") else "[")
    if opening and text.endswith((">", "]")) and re.fullmatch(r"\w+", name.rstrip()):
        raise ValueError("a type is that of one value, not of a collection: for several values in a class, draw an "
                         "association with multiplicity '0..*' to another class; in a method, write 'any'")
    close = difflib.get_close_matches(text, [*sorted(user_types), *VALID_PRIMITIVE_TYPES], n=1, cutoff=0.75)
    hint = f"did you mean '{close[0]}'? " if close else ""
    raise ValueError(
        f"{hint}use a primitive type (str, int, float, bool, date, datetime, time, timedelta, any), "
        f"or draw a class or an enumeration with this name"
    )
