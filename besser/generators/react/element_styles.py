"""The styles of single elements as CSS rules of ``src/design.css``."""
import logging
import re
from typing import Any, Dict, List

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
