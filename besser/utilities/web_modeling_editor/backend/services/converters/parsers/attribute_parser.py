"""
Attribute parsing utilities for converting JSON to BUML format.
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from besser.BUML.metamodel.structural import Enumeration, Class
from besser.utilities.web_modeling_editor.backend.constants.constants import VISIBILITY_MAP
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.multiplicity_parser import (
    parse_multiplicity,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.text_parser import (
    resolve_type_name, split_top_level, type_before_name, unquote,
)

logger = logging.getLogger(__name__)

_NOTATION = "'name: type', for example 'price: float', 'email: str [0..1]' or '+ status: str = open'"
_MODIFIERS = re.compile(r"\{([^{}]*)\}\s*$")
#: The types that are no usual first word of a name of two words, as in "long description" or "time zone".
_TYPE_WORDS = {"str", "string", "int", "integer", "float", "bool", "boolean", "datetime", "timedelta"}
_BOUNDS = re.compile(r"\[([^\[\]]*)\]\s*$")


@dataclass
class AttributeText:
    """An attribute written in UML notation, ``[visibility] [/] name [: type] [[bounds]] [= default] [{modifiers}]``."""
    name: str
    type: str = "str"
    visibility: str = "public"
    is_derived: bool = False
    is_optional: bool = False
    is_id: bool = False
    is_read_only: bool = False
    default: Optional[str] = None
    left_out: str = ""  # a word before the name that means nothing


def user_type_names(domain_model, type_lookup):
    """The names of the classes and enumerations a typed text may use."""
    if type_lookup is not None:
        return type_lookup
    return {t.name for t in domain_model.types if isinstance(t, (Enumeration, Class))} if domain_model else ()


def parse_attribute_text(text: str, user_types=()) -> Optional[AttributeText]:
    """Read an attribute typed in UML notation; ``None`` for a text without a name.

    Args:
        text: The text, for example ``"+ email: str [0..1] = 'none'"``.
        user_types: The names of the classes and enumerations the type may be.

    Raises:
        ValueError: when a part of the text cannot be read; the message names the attribute and the notation.
    """
    head, *default = split_top_level(text, "=", 1)
    # The modifiers end the text; inside a default, braces are its own unless they name modifiers.
    tail = default[0] if default else head
    modifiers = _MODIFIERS.search(tail)
    words = {word.strip().lower() for word in modifiers.group(1).split(",")} if modifiers else set()
    if modifiers and words <= {"id", "readonly"}:
        tail = tail[:modifiers.start()]
    elif modifiers and not default:
        raise ValueError(f"Cannot read '{modifiers.group()}' in the attribute '{text.strip()}': "
                         f"the modifiers of an attribute are {{id}} and {{readOnly}}")
    else:
        words = set()
    if default:
        default = [tail]
    else:
        head = tail

    name, _, type_text = head.partition(":")
    name = name.strip()
    visibility, type_first, left_out = "public", None, ""
    has_visibility = name[:1] in VISIBILITY_MAP
    if has_visibility:
        visibility, name = VISIBILITY_MAP[name[0]], name[1:].strip()
    is_derived = name.startswith("/")
    name = name.removeprefix("/").strip()
    if not name:
        return None

    bounds = _BOUNDS.search(type_text if type_text else name)
    is_optional = False
    if bounds and re.fullmatch(r"\s*(\d+|\*|n|m)\s*(\.\.\s*(\d+|\*|n|m)\s*)?", bounds.group(1), re.IGNORECASE):
        multiplicity = parse_multiplicity(bounds.group(1))
        if multiplicity.max > 1:
            raise ValueError(
                f"Attribute '{name}' has multiplicity [{bounds.group(1).strip()}], but an attribute holds one value: "
                f"write '[0..1]' for an optional one, or draw an association with multiplicity "
                f"'{bounds.group(1).strip()}' to a class for the values"
            )
        is_optional = multiplicity.min == 0
        if type_text:
            type_text = type_text[:bounds.start()]
        else:
            name = name[:bounds.start()].strip()

    if len(name.split()) == 2 and not (has_visibility and type_text):
        # "int age". Any other first word is left out, so that a model saved with one still opens.
        if not type_text and name.split()[0].lower() in _TYPE_WORDS:
            type_first, last = type_before_name(name, user_types)
        if type_first is None:
            left_out, last = name.split()
        name = last

    attribute_type = type_first or "str"
    if ":" in head:
        type_text = type_text.strip()
        if not type_text:
            raise ValueError(f"Invalid type: the attribute '{name}' has a ':' but no type after it; write {_NOTATION}")
        if type_text.endswith("?"):
            is_optional, type_text = True, type_text[:-1]
        try:
            attribute_type = resolve_type_name(type_text, user_types)
        except ValueError as e:
            raise ValueError(f"Invalid type '{type_text}' for the attribute '{name}': {e}") from e
    return AttributeText(
        name=name, type=attribute_type, visibility=visibility, is_derived=is_derived, is_optional=is_optional,
        left_out=left_out,
        is_id="id" in words, is_read_only="readonly" in words, default=unquote(default[0]) if default else None,
    )


def parse_attribute(attribute_name, domain_model=None, type_lookup=None):
    """Parse an attribute string to extract visibility, name, and type.

    Args:
        attribute_name: The raw attribute string (e.g. "+ name: str").
        domain_model: Optional DomainModel for resolving user-defined types.
        type_lookup: Optional pre-built ``{name: type_obj}`` dict for O(1)
            type resolution, preferred over *domain_model*.

    Returns:
        ``(visibility, name, type)``, or ``(None, None, None)`` for a text without a name.
        :func:`parse_attribute_text` reads the rest of the notation as well.
    """
    attribute = parse_attribute_text(attribute_name, user_type_names(domain_model, type_lookup))
    if attribute is None:
        logger.warning("Skipping attribute with empty name from input: '%s'", attribute_name)
        return None, None, None
    return attribute.visibility, attribute.name, attribute.type
