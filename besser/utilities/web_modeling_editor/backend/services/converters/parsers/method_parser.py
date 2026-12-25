"""
Method parsing utilities for converting JSON to BUML format.
"""

import logging
import re

from besser.utilities.web_modeling_editor.backend.constants.constants import VISIBILITY_MAP
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.attribute_parser import user_type_names
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.text_parser import (
    resolve_type_name, split_top_level, type_before_name, unquote,
)

logger = logging.getLogger(__name__)

_NOTATION = "'name(parameter: type): type', for example 'findBook(title: str, year: int = 2020): Book'"
#: How a method without a return value is written.
_NO_RETURN = {"void", "none", "nothing"}


def parse_method(method_str, domain_model=None, type_lookup=None):
    """
    Parse a method string to extract visibility, name, parameters, and return type.

    Args:
        method_str: The raw method signature string.
        domain_model: Optional DomainModel for resolving user-defined types.
        type_lookup: Optional pre-built ``{name: type_obj}`` dict for O(1)
            type resolution.  When provided, *domain_model* is still accepted
            but the lookup dict is preferred.

    Examples:
    "+ notify(sms: str = 'message')" -> ("public", "notify", [{"name": "sms", "type": "str", "default": "message"}], None)
    "- findBook(title: str): Book" -> ("private", "findBook", [{"name": "title", "type": "str"}], "Book")
    "validate()" -> ("public", "validate", [], None)

    Raises:
        ValueError: when a part of the signature cannot be read; the message names it and the notation.
    """
    user_types = user_type_names(domain_model, type_lookup)
    visibility = "public"
    method_str = method_str.strip()
    if method_str[:1] in VISIBILITY_MAP and method_str:
        visibility = VISIBILITY_MAP[method_str[0]]
        method_str = method_str[1:].lstrip()

    # No parentheses: a bare name, or "name: returnType" as the editor saves
    # a method renamed in its popup.
    if '(' not in method_str:
        name, _, declared = method_str.partition(':')
        return visibility, name.strip(), [], declared.strip() or None

    method_name, _, after_name = method_str.partition('(')
    method_name = method_name.strip()
    # The first ')' outside quotes and brackets closes the parameters.
    params_str, *rest = split_top_level(after_name, ')', 1)
    if not rest:
        raise ValueError(f"The parameters of the method '{method_name}' have no closing ')': write {_NOTATION}")

    parameters = []
    for param in split_top_level(params_str, ','):
        if param.strip():
            parameters.append(_parse_parameter(param.strip(), method_name, user_types))

    # ": type" as in UML, or "-> type" as in Python. A property ({query}), a comment or another text has no
    # place in the model: it is left out, so that a model saved with one still opens.
    after = _without_last_note(rest[0].strip())
    declared = re.fullmatch(r"(?::|->)(.*)", after, re.DOTALL)
    if after and declared is None:
        logger.warning("The text '%s' after the parameters of the method '%s' is left out: write %s",
                       after, method_name, _NOTATION)
    return_text = declared.group(1).strip() if declared else ""
    return_type = None
    if not return_text:  # "int size()"
        return_type, method_name = type_before_name(re.sub(r"^void\s+", "", method_name), user_types)
    elif return_text.lower() not in _NO_RETURN:
        try:
            return_type = resolve_type_name(return_text, user_types)
        except ValueError as e:
            raise ValueError(f"Invalid return type '{return_text}' for the method '{method_name}': {e}") from e
    return visibility, method_name, parameters, return_type


def _without_last_note(text: str) -> str:
    """``text`` without the ``{property}`` or the ``// comment`` at its end."""
    starts = []
    comment = text.find("//", text.rfind("\n") + 1)
    if comment >= 0:
        starts.append(comment)
    opening = text.rfind("{")
    if text.endswith("}") and opening >= 0 and text.find("}", opening) == len(text) - 1:
        starts.append(opening)
    return text[:min(starts)].rstrip() if starts else text


def _parse_parameter(param: str, method_name: str, user_types) -> dict:
    """``name[: type][= default]`` as ``{"name", "type"}``, with ``"default"`` when there is one."""
    declaration, *default = split_top_level(param, '=', 1)
    name, colon, type_text = (part.strip() for part in declaration.partition(':'))
    if colon:
        try:
            type_name = resolve_type_name(type_text, user_types)
        except ValueError as e:
            raise ValueError(f"Invalid type '{type_text}' for the parameter '{name}' of the method "
                             f"'{method_name}': {e}") from e
    else:
        type_name, name = type_before_name(name, user_types)
        if type_name is None and not default:
            logger.warning("Parameter '%s' in method '%s' has no type annotation, defaulting to 'any'.",
                           name, method_name)
    parsed = {'name': name, 'type': type_name or 'any'}
    if default:
        parsed['default'] = unquote(default[0])
    return parsed
