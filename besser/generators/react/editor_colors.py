"""The colours the web editor writes into a design by itself follow the device's dark setting.

Nobody chose them: they come with a palette block, a default screen or the design system of a generated page. Each
becomes ``var(--bsr-<role>, <the colour>)``. Only the dark part of ``src/index.css`` sets the roles, so in the light the
colour is the one written there. A colour the user changed is not one of these any more, and stays as it is.
"""
from __future__ import annotations

import re
from typing import Any, Dict

from besser.BUML.metamodel.gui import ViewComponent

# By what a declaration colours ("background", "border" or "text"): colour -> role
Colors = Dict[str, Dict[str, str]]

# The default screens: the class rules of the editor's defaultScreens.ts, and the elements of the older screens, which
# carry the same colours inline (a heading and a text directly in the page's <main>).
_SCREEN_RULES: Dict[str, Colors] = {
    ".screen-content": {"background": {"rgb(245, 245, 245)": "page"}},
    ".screen-title": {"text": {"rgb(51, 51, 51)": "text"}},
    ".screen-intro": {"text": {"rgb(102, 102, 102)": "muted"}},
}
_SCREEN_ELEMENTS: Dict[str, Colors] = {
    "main": _SCREEN_RULES[".screen-content"],
    "main > h1": _SCREEN_RULES[".screen-title"],
    "main > p": _SCREEN_RULES[".screen-intro"],
}

# The design system (the editor's designSystem.ts, or a theme of the modeling agent) names its colours in --ds-* tokens
# of :root and writes them out in its ds-* rules. Token -> role: of the token itself, and of its colour in a rule.
_TOKEN_ROLES = {"background": "page", "surface": "surface", "text": "text", "muted": "muted", "border": "border"}
_RULE_ROLES = {
    "background": {"background": "raised", "surface": "surface"},
    "border": {"muted": "muted", "border": "border"},
    "text": {"muted": "muted", "text": "text"},
}

_TOKEN = re.compile(r"(--ds-(\w+)\s*:)([^;}]+)")
_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_HEX = re.compile(r"#([0-9a-f]{6}|[0-9a-f]{3})\b", re.IGNORECASE)


def _as_rgb(value: str) -> str:
    """``value`` with its hex colours as the editor's CSS parser writes them: ``rgb(245, 245, 245)``."""
    def rgb(match: re.Match) -> str:
        digits = match[1] if len(match[1]) == 6 else "".join(digit * 2 for digit in match[1])
        return "rgb({}, {}, {})".format(*(int(digits[i:i + 2], 16) for i in (0, 2, 4)))
    return _HEX.sub(rgb, value)


def _is_dark(color: str) -> bool:
    channels = [int(channel) for channel in re.findall(r"\d+", color)[:3]]
    return len(channels) == 3 and sum(channels) / 3 < 128


def _follow(property_name: str, value: str, colors: Colors) -> str:
    """The value of a CSS (or React style) property, each of ``colors`` in it naming its role."""
    name = property_name.strip()
    part = "text" if name == "color" else next((p for p in ("background", "border") if name.startswith(p)), None)
    roles = colors.get(part) if part else None
    if not roles:
        return value
    known = re.compile("|".join(map(re.escape, roles)))
    followed, count = known.subn(lambda color: f"var(--bsr-{roles[color[0]]}, {color[0]})", _as_rgb(value))
    return followed if count else value


def follow_dark_setting(stylesheet: str) -> str:
    """The design's stylesheet, the colours the editor wrote into it naming their dark role."""
    tokens = [(match[2], _as_rgb(match[3].strip())) for match in _TOKEN.finditer(stylesheet) if match[2] in _TOKEN_ROLES]
    if any(token == "background" and _is_dark(color) for token, color in tokens):
        tokens = []  # a theme that is dark by itself
    design_system: Colors = {
        part: {color: role for wanted, role in roles.items() for token, color in tokens if token == wanted}
        for part, roles in _RULE_ROLES.items()
    }
    # The page's own background is not a panel on it
    design_page = {**design_system, "background": dict.fromkeys(design_system["background"], "page")}

    def follow_token(match: re.Match) -> str:
        role = _TOKEN_ROLES.get(match[2])
        return f"{match[1]}var(--bsr-{role}, {match[3].strip()})" if role else match[0]

    def follow_rule(rule: re.Match) -> str:
        selector, body = rule.groups()
        if tokens and selector.strip() == ":root":
            # Again on a part that keeps the light look, where the roles are the light ones
            return f"{selector}, [data-surface]{{{_TOKEN.sub(follow_token, body)}}}"
        colors = _SCREEN_RULES.get(selector.strip()) or (
            design_page if ".ds-page" in selector else design_system if ".ds-" in selector else {})
        declarations = [declaration.partition(":") for declaration in body.split(";")]
        body = ";".join(f"{name}{colon}{_follow(name, value, colors)}" for name, colon, value in declarations)
        return f"{selector}{{{body}}}"

    return _RULE.sub(follow_rule, stylesheet)


def follow_dark_setting_inline(element: ViewComponent, style: Dict[str, Any]) -> Dict[str, Any]:
    """The inline style of ``element``, likewise: the older default screens have no class rules."""
    tag, parent = element.tag_name, getattr(element.owner, "tag_name", None)
    colors = _SCREEN_ELEMENTS.get(f"{parent} > {tag}") or _SCREEN_ELEMENTS.get(tag) or {}
    return {name: _follow(name, value, colors) if isinstance(value, str) else value for name, value in style.items()}
