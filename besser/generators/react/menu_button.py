"""The button that opens the menu of a page on a phone, where its links would fill the top of every page.

It is no element of the model, so every project gets it. The editor shows it at the same place on its canvas
(``menuButton.ts``): keep the two alike.
"""
from typing import Any, Dict, List

from besser.BUML.metamodel.gui.graphical_ui import LOOSE_TEXT_TAG

MIN_LINKS = 3
"""Fewer links fit a phone."""

_MENU_CLASSES = {"ds-nav", "assistant-nav-header"}
NO_MENU_TAGS = {"main", "footer", "details", "article"}
_BRAND = ("brand", "logo")

_Node = Dict[str, Any]


def _tag(node: _Node) -> str:
    return (node.get("tag") or "").lower()


def _classes(node: _Node) -> List[str]:
    return [name.lstrip(".").lower() for name in node.get("class_list") or []]


def _is_link(node: _Node) -> bool:
    return _tag(node) == "a" or node.get("type") in ("link", "link-button")


def is_menu(node: _Node) -> bool:
    return node.get("type") == "menu" or _tag(node) == "nav" or not _MENU_CLASSES.isdisjoint(_classes(node))


def _parts(node: _Node) -> List[_Node]:
    return [child for child in node.get("children") or [] if _tag(child) != LOOSE_TEXT_TAG]


def _content(node: _Node) -> List[_Node]:
    """The parts of a box and the text that stands between them."""
    return [child for child in node.get("children") or []
            if _tag(child) != LOOSE_TEXT_TAG or (child.get("content") or "").strip()]


def _is_entry(node: _Node) -> bool:
    """A link of a menu, alone or in a list item."""
    is_brand = any(word in name for word in _BRAND for name in _classes(node))
    return not is_brand and (_is_link(node) or (_tag(node) == "li" and any(map(_is_link, _parts(node)))))


def _path_to_links(node: _Node) -> List[_Node]:
    """The elements from ``node`` to the one in it that lists the most links."""
    paths = [[node]] + [[node, *_path_to_links(part)] for part in _parts(node) if not _is_link(part)]
    return max(paths, key=lambda path: sum(map(_is_entry, _parts(path[-1]))))


def _folds(node: _Node) -> bool:
    """Whether a menu may take this along: a link, a button ("Sign in") or a box of them, no title or text."""
    return _is_link(node) or node.get("type") == "button" or (bool(_content(node)) and all(map(_folds, _content(node))))


def _add_button(menu: _Node, around: List[_Node]) -> None:
    path = _path_to_links(menu)
    entries = [part for part in _parts(path[-1]) if _is_entry(part)]
    if len(entries) < MIN_LINKS:
        return
    path = [*around, *path, entries[0]]
    # The button folds all that follows it. It stands before the box that begins with the links, but it leaves the menu
    # only where nothing else follows that
    while len(path) > 2 and _content(path[-2])[0] is path[-1]:
        beside = _content(path[-3])
        if len(path) - 2 <= len(around) and not all(map(_folds, beside[beside.index(path[-2]) + 1:])):
            break
        path.pop()
    holder, first = path[-2:]
    at = next(index for index, child in enumerate(holder["children"]) if child is first)
    holder["children"] = [*holder["children"][:at], {"type": "menu-button"}, *holder["children"][at:]]


def add_menu_buttons(components: List[_Node], header: List[_Node] = ()) -> None:
    """Put a ``menu-button`` before the links of every menu of a serialized page. ``header`` are the elements from a page
    header to the one that holds ``components``: the button stands beside what the header shows before the menu."""
    for node in list(components):
        if _tag(node) in NO_MENU_TAGS or any("footer" in name for name in _classes(node)):
            continue
        if node.get("type") == "menu":
            node["menu_button"] = len(node.get("items") or []) >= MIN_LINKS
        elif is_menu(node):
            _add_button(node, list(header))
        else:
            add_menu_buttons(node.get("children") or [], [*header, node] if header or _tag(node) == "header" else ())
