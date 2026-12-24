"""Which model element names an LLM may write.

``NamedElement.name`` rejects only None, blank, spaces and hyphens, so ``routers/x``,
``due.date`` or ``O'Brien`` pass, and the generators turn model names into file paths
(``routers/<class>.py``), tables, Python and TypeScript code. Every name an LLM authors for
the model (a class, an attribute, an enumeration literal) goes through
:func:`model_name_refusal` before the model changes, and a refused name is left out, never
rewritten: the LLM's other names may refer to it.

The rule is an ASCII identifier, as the modeling agent's ``_VALID_IDENTIFIER_RE`` and the
B-OCL identifier token (``[a-zA-Z_][a-zA-Z0-9_]*``), that is neither a Python keyword nor a
TypeScript reserved word (both case-sensitive), does not start with ``__`` and is at most
:data:`MAX_MODEL_NAME_LENGTH` characters long.
"""

from __future__ import annotations

import keyword
import re

# PostgreSQL's identifier limit (NAMEDATALEN - 1): class and attribute names become tables and columns.
MAX_MODEL_NAME_LENGTH = 63

_ASCII_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Words TypeScript never accepts as a variable, parameter or class name: the ECMAScript reserved
# words, those reserved in strict mode (every module and class body) and ``await`` (modules).
TYPESCRIPT_RESERVED_WORDS = frozenset({
    "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete",
    "do", "else", "enum", "export", "extends", "false", "finally", "for", "function", "if", "implements",
    "import", "in", "instanceof", "interface", "let", "new", "null", "package", "private", "protected",
    "public", "return", "static", "super", "switch", "this", "throw", "true", "try", "typeof", "var",
    "void", "while", "with", "yield",
})


def model_name_refusal(name) -> str | None:
    """Why ``name`` cannot be the name of a model element an LLM wrote; None when it can."""
    if not isinstance(name, str):
        return "not a string"
    if not _ASCII_IDENTIFIER.fullmatch(name):
        return "not an ASCII identifier"
    if keyword.iskeyword(name):
        return "a Python keyword"
    if name in TYPESCRIPT_RESERVED_WORDS:
        return "a TypeScript reserved word"
    # Python reserves ``__x__`` and mangles ``__x`` in a class body: a SQLAlchemy column named
    # ``__tablename__`` replaces the table name, and ``__x`` becomes the column ``_Book__x``.
    if name.startswith("__"):
        return "starts with __, a Python system or private name"
    if len(name) > MAX_MODEL_NAME_LENGTH:
        return f"longer than {MAX_MODEL_NAME_LENGTH} characters"
    return None
