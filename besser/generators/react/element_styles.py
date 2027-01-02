"""The styles of single elements as CSS rules of ``src/design.css``."""
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Properties whose bare number is not a length in pixels (as in a React style object).
_UNITLESS = {"opacity", "zIndex", "order", "flex", "flexGrow", "flexShrink", "fontWeight", "lineHeight"}

# The typefaces the editor's canvas serves itself: templates/src/fonts/<name>-Variable.woff2.
EMBEDDED_FONTS = ("Fraunces", "Inter")


def embedded_fonts(css: str) -> List[str]:
    """The embedded typefaces that a font declaration (or font variable) of ``css`` names."""
    return [family for family in EMBEDDED_FONTS if re.search(rf"font[\w-]*\s*:[^;{{}}]*\b{family}\b(?! \w)", css)]


def id_selector(element_id: str) -> str:
    """``#id``, escaped where the id is no CSS identifier: ``1a b`` gives ``#\\31 a\\ b``."""
    escaped = re.sub(r"([^\w-])", r"\\\1", element_id)
    return "#" + re.sub(r"^(-?)(\d)", r"\1\\3\2 ", escaped)


def _is_closed(value: str) -> bool:
    """Whether the value ends with its declaration: an open quote, bracket or comment would swallow the
    rules after it."""
    bare = re.sub(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', "", value)
    return not re.search(r"[{}\"'\n]|/\*", bare) and bare.count("(") == bare.count(")")


def element_rule(element_id: str, style: Dict[str, Any]) -> str:
    """The CSS rule of an element's style, whose keys are written as in a React style object."""
    declarations = []
    for key, value in style.items():
        if isinstance(value, (int, float)) and value and key not in _UNITLESS and not key.startswith("--"):
            value = f"{value}px"
        name = key if key.startswith("--") else re.sub(r"([A-Z])", r"-\1", key).lower()
        if _is_closed(str(value)):
            declarations.append(f"{name}:{value}")
        else:
            logger.warning("Element %r: the style %s: %r is not valid CSS and is left out.", element_id, name, value)
    return f"{id_selector(element_id)}{{{';'.join(declarations)}}}"


# A comment, or the selector and the declarations of a rule
_RULE = re.compile(r"/\*.*?\*/|((?:[^{};/]|/(?!\*))+)\{([^{}]*)\}", re.DOTALL)
# A separator, not one inside url(...) or :is(...)
_COMMA, _SEMICOLON = re.compile(r",(?![^(]*\))"), re.compile(r";(?![^(]*\))")
# Where a component stands in the page: about the whole of it, not only the part that has its style
_PLACE = re.compile(r"(display|visibility|order|flex|grid|(align|justify|place)-self|position|top|right|bottom|left"
                    r"|z-index)\b")


def over_inline_styles(stylesheet: str, inline_styled: Dict[str, str]) -> str:
    """``stylesheet`` with the rules of the elements that get their base style inline (id -> what leads from the
    element to the part with that style) marked ``!important``: their phone and hover rules had no effect."""
    def styled_part(selector: str) -> Optional[str]:
        element = re.search(r"#((?:[\w-]|\\.)+)[^\s>+~]*$", selector)
        return inline_styled.get(element[1].replace("\\", "")) if element and "::" not in selector else None

    def stronger(rule: re.Match) -> str:
        selectors = [one.strip() for one in _COMMA.split(rule[1] or "")]
        parts = {one: part for one in selectors if (part := styled_part(one)) is not None}
        if not parts:
            return rule[0]
        others = ", ".join(one for one in selectors if one not in parts)
        rules = [f"{others}{{{rule[2]}}}"] if others else []
        declarations = [one.strip() for one in _SEMICOLON.split(rule[2]) if one.strip()]
        for one, part in parts.items():
            place = [declaration for declaration in declarations if part and _PLACE.match(declaration)]
            style = [declaration if "!important" in declaration else f"{declaration} !important"
                     for declaration in declarations if declaration not in place]
            rules += [f"{target}{{{';'.join(found)}}}" for target, found in ((one, place), (one + part, style)) if found]
        return rule[1][:len(rule[1]) - len(rule[1].lstrip())] + "".join(rules)

    return _RULE.sub(stronger, stylesheet)
