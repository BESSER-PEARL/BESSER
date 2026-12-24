"""The colours the web editor writes into a design by itself follow the device's dark setting.

Nobody chose them: they come with a palette block, a default screen or the design system of a generated page. Each
becomes ``var(--bsr-<role>, <the colour>)``. Only the dark part of ``src/index.css`` sets the roles, so in the light the
colour is the one written there. A colour the user changed is not one of these any more, and stays as it is.

The design system's own colours (its hero, its main button) stay in the dark, only as dark as the text on them needs.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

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

# The tokens of its own colours: the hero is a gradient from one to another, with a text that is light on both.
_BRAND_TOKENS = ("primary", "secondary", "accent")
_READABLE = 4.5  # WCAG AA for text
_SHADE_STEP = 0.05

_TOKEN = re.compile(r"(--ds-(\w+)\s*:)([^;}]+)")
_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_HEX = re.compile(r"#([0-9a-f]{6}|[0-9a-f]{3})\b", re.IGNORECASE)
_RGB = re.compile(r"rgb\((\d+), (\d+), (\d+)\)")


def _as_rgb(value: str) -> str:
    """``value`` with its hex colours as the editor's CSS parser writes them: ``rgb(245, 245, 245)``."""
    def rgb(match: re.Match) -> str:
        digits = match[1] if len(match[1]) == 6 else "".join(digit * 2 for digit in match[1])
        return "rgb({}, {}, {})".format(*(int(digits[i:i + 2], 16) for i in (0, 2, 4)))
    return _HEX.sub(rgb, value)


def _is_dark(color: str) -> bool:
    channels = [int(channel) for channel in re.findall(r"\d+", color)[:3]]
    return len(channels) == 3 and sum(channels) / 3 < 128


def is_dark_background(value: Any) -> Optional[bool]:
    """Whether a background is dark, by the first opaque colour in it; ``None`` where it has none."""
    color = _RGB.search(_as_rgb(str(value or "")))
    return _is_dark(color[0]) if color else None


def _luminance(channels: Iterable[int]) -> float:
    """WCAG relative luminance of a colour: 0 is black, 1 is white."""
    red, green, blue = (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4
                        for part in (channel / 255 for channel in channels))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(one: Iterable[int], other: Iterable[int]) -> float:
    low, high = sorted((_luminance(one), _luminance(other)))
    return (high + 0.05) / (low + 0.05)


def _readable_under(text: str, background: str) -> str:
    """``background``, darker (under a dark text, lighter) by no more than ``text`` needs to read on it."""
    text_channels, channels = ([int(channel) for channel in _RGB.fullmatch(color).groups()]
                               for color in (text, background))
    black, white = (0, 0, 0), (255, 255, 255)
    end = black if _contrast(text_channels, black) > _contrast(text_channels, white) else white
    share, shade = 0.0, channels
    while _contrast(text_channels, shade) < _READABLE and share < 1:
        share += _SHADE_STEP
        shade = [round(channel + (target - channel) * share) for channel, target in zip(channels, end)]
    return "rgb({}, {}, {})".format(*shade)


def _dark_backgrounds(declarations: List[Tuple[str, str, str]], brand: List[str]) -> str:
    """The backgrounds of a rule in the dark, where its own text does not read on the ``brand`` colours in them."""
    text = next((_as_rgb(value.strip()) for name, _, value in declarations if name.strip() == "color"), "")
    if not _RGB.fullmatch(text):
        return ""
    changed = []
    for name, _, value in declarations:
        if name.strip().startswith("background"):
            value = _as_rgb(value.strip())
            readable = _RGB.sub(lambda color: _readable_under(text, color[0]) if color[0] in brand else color[0], value)
            if readable != value:
                changed.append(f"{name.strip()}:{readable}")
    return ";".join(changed)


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
    brand = [_as_rgb(match[3].strip()) for match in _TOKEN.finditer(stylesheet) if match[2] in _BRAND_TOKENS]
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
        backgrounds = _dark_backgrounds(declarations, brand) if ".ds-" in selector else ""
        # Right after the rule: a later or a more specific one of the user's wins over both
        in_the_dark = f"@media (prefers-color-scheme: dark){{{selector.strip()}{{{backgrounds}}}}}" if backgrounds else ""
        return f"{selector}{{{body}}}{in_the_dark}"

    return _RULE.sub(follow_rule, stylesheet)


def follow_dark_setting_inline(element: ViewComponent, style: Dict[str, Any]) -> Dict[str, Any]:
    """The inline style of ``element``, likewise: the older default screens have no class rules."""
    tag, parent = element.tag_name, getattr(element.owner, "tag_name", None)
    colors = _SCREEN_ELEMENTS.get(f"{parent} > {tag}") or _SCREEN_ELEMENTS.get(tag) or {}
    return {name: _follow(name, value, colors) if isinstance(value, str) else value for name, value in style.items()}
