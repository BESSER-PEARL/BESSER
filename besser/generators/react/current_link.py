"""The menu link to the open page.

Every page holds its own copy of the menu, so each copy marks the link to its own page. A mark stored in the model is
only what the menu was copied from: it is replaced.
"""
from typing import Any, Dict, List, Optional

_CURRENT_CLASS = "screen-link-current"
"""The look of the marked link in the menus of the default screens (``.screen-link``)."""

_SHELL_TAGS = {"nav", "header", "footer"}
_SHELL_CLASSES = {"ds-nav", "assistant-nav-header", "ds-footer", "assistant-footer"}


def mark_current_links(components: List[Dict[str, Any]], route: Optional[str], in_shell: bool = False) -> None:
    """Mark the links to ``route`` in the menus, headers and footers of a serialized page, and no other link."""
    for node in components:
        tag = (node.get("tag") or "").lower()
        classes = node.get("class_list") or []
        shell = in_shell or node.get("type") == "menu" or tag in _SHELL_TAGS or not _SHELL_CLASSES.isdisjoint(classes)
        if shell and (tag == "a" or node.get("type") in {"link", "link-button"}):
            attributes = {k: v for k, v in (node.get("attributes") or {}).items() if k != "aria-current"}
            is_current = bool(route) and (node.get("url") or attributes.get("href")) == route
            node["attributes"] = {**attributes, "aria-current": "page"} if is_current else attributes
            if "screen-link" in classes:
                others = [name for name in classes if name != _CURRENT_CLASS]
                node["class_list"] = others + [_CURRENT_CLASS] if is_current else others
        for item in node.get("items") or [] if node.get("type") == "menu" else []:
            item["current"] = bool(route) and item.get("url") == route
        mark_current_links(node.get("children") or [], route, shell)
