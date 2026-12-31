"""A menu, header or footer that several pages show alike is written once, as a component each of them uses.

Every page of the model holds its own copy. Two copies are alike when they differ only in their ids, in names nobody
sees and in the link that is marked as the current page, which the page tells the component.
"""
import json
import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

from .current_link import mark_current_links

_NAMES = {"nav": "Navigation", "header": "Header", "footer": "Footer"}
# Nothing in them loads data, holds what somebody types or belongs to one page
_PLAIN_TYPES = {"container", "wrapper", "component", "text", "link", "link-button", "image", "menu", "menu-button"}
OWN_MENU = "own_menu"
"""Set on a menu that stays on its page: its owner edited the page while the menu was written there."""
_Node = Dict[str, Any]


def _nodes(node: _Node) -> Iterator[_Node]:
    yield node
    for child in node.get("children") or []:
        yield from _nodes(child)


def link_address(node: _Node) -> Optional[str]:
    """The address of a link as ``mark_current_links`` compares it with the route of a page."""
    return node.get("url") or (node.get("attributes") or {}).get("href")


def _name(node: _Node) -> Optional[str]:
    return _NAMES["nav"] if node.get("type") == "menu" else (
        _NAMES.get((node.get("tag") or "").lower()) if node.get("type") == "container" else None)


class SharedPart:
    """A part of several pages: the component's name and the copy it is written from."""

    def __init__(self, name: str, node: _Node):
        self.name = name
        self.node = node


def _candidates(components: List[_Node]) -> Iterator[_Node]:
    """The outermost menus, headers and footers that show only plain content."""
    for node in components:
        if _name(node) and all(
                part.get("type") in _PLAIN_TYPES and "data-besser-read-aloud" not in (part.get("attributes") or {})
                and OWN_MENU not in part for part in _nodes(node)):
            yield node
        else:
            yield from _candidates(node.get("children") or [])


def _marked_address(node: _Node) -> Optional[str]:
    return next((address for part in _nodes(node) for address in (
        link_address(part) if "aria-current" in (part.get("attributes") or {}) else None,
        *(item["url"] for item in part.get("items") or [] if item.get("current"))) if address), None)


def find_shared_parts(
    pages: List[_Node], style_of: Callable[[_Node], Dict[str, Any]], stylesheet: str,
    leads_to_record: Callable[[_Node], bool], taken: Set[str],
) -> Dict[int, SharedPart]:
    """The parts that two pages or more show alike, by the ``id()`` of each copy.

    Each copy gets ``current``, the address of the link it marks. ``style_of`` is the style a node has by its id;
    ``leads_to_record`` tells a link that opens the record of the page it is on; ``taken`` are names the components
    cannot have.
    """
    # An id that a rule of the design or a link names is more than the name of a copy
    named_ids = set(re.findall(r"#([\w-]+)", stylesheet + json.dumps(pages)))

    def alike(node: _Node) -> Any:
        kept = {key: value for key, value in node.items()
                if key not in ("id", "name", "display_order", "children", "current")
                and (key != "description" or node.get("type") == "image")}
        kept["attributes"] = {key: value for key, value in (node.get("attributes") or {}).items() if key != "id"}
        kept["id"] = node.get("id") if node.get("id") in named_ids else None
        kept["style"] = style_of(node)
        kept["children"] = [alike(child) for child in node.get("children") or []]
        return kept

    copies: Dict[str, List[_Node]] = {}
    for page in pages:
        for node in _candidates(page.get("components") or []):
            if any(map(leads_to_record, _nodes(node))):
                continue
            node["current"] = _marked_address(node)
            unmarked = json.loads(json.dumps(node))
            mark_current_links([unmarked], None)
            copies.setdefault(json.dumps(alike(unmarked), sort_keys=True), []).append(node)

    parts: Dict[int, SharedPart] = {}
    for nodes in copies.values():
        if len(nodes) < 2:
            continue
        base = name = _name(nodes[0])
        number = 1
        while name in taken:
            number += 1
            name = f"{base}{number}"
        taken.add(name)
        part = SharedPart(name, nodes[0])
        parts.update((id(node), part) for node in nodes)
    return parts
