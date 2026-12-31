"""Which routes of the backend the pages of a web app call: ``extra_routes="auto"`` keeps those, and settings that leave
one out are refused, because the page would fail when somebody uses it."""

from __future__ import annotations

import re
from typing import Iterator, NamedTuple
from urllib.parse import urlsplit

from besser.BUML.metamodel.gui import ButtonActionType, Form, GUIModel
from besser.BUML.metamodel.gui.dashboard import Table
from besser.generators.backend.route_choice import RouteChoice, RouteKey, extra_group, route_key

_BUTTON_METHODS = {ButtonActionType.RunMethod: "POST", ButtonActionType.Create: "POST", ButtonActionType.Update: "PUT",
                   ButtonActionType.Delete: "DELETE"}


class Need(NamedTuple):
    """What a component of a page asks the backend for."""

    page: str
    component: str
    method: str
    #: The extra route it calls; None for the routes every class has.
    route: str | None = None
    #: How the page can do without.
    remedy: str = ""


def page_needs(gui_model: GUIModel | None, routes: list[dict]) -> list[Need]:
    """What the pages need of ``routes``, the routes of the model without any option."""
    extras = [route for route in routes if extra_group(route)]
    return [need for module in getattr(gui_model, "modules", None) or () for screen in module.screens
            for element in _elements(screen) for need in _needs(screen.name, element, extras)]


def _elements(container) -> Iterator:
    for element in [*(getattr(container, "view_elements", None) or ()), *(getattr(container, "series", None) or ())]:
        yield element
        yield from _elements(element)


def _needs(page: str, element, extras: list[dict]) -> Iterator[Need]:
    binding = getattr(element, "data_binding", None)
    changes = isinstance(element, Table) and element.action_buttons
    if changes:
        for method in ("POST", "PUT", "DELETE"):
            yield Need(page, element.name, method, remedy="turn the action_buttons of the table off")
    if isinstance(element, Form):
        yield Need(page, element.name, "GET", remedy="take the form off the page")
        yield Need(page, element.name, "PUT" if element.mode == "edit" else "POST", remedy="take the form off the page")
    method = _BUTTON_METHODS.get(getattr(element, "actionType", None))
    if method:
        yield Need(page, element.name, method, remedy="take the button off the page")
    if binding is None:
        return
    remedy = "take the component off the page"
    if binding.endpoint:
        path = urlsplit(binding.endpoint).path.rstrip("/") + "/"
        for route in extras:
            if route["method"] == "GET" and re.fullmatch(re.sub(r"\\\{.*?\\\}", "[^/]+", re.escape(route["path"])), path):
                yield Need(page, element.name, "GET", route["path"], remedy)
        return
    if binding.domain_concept is not None:
        yield Need(page, element.name, "GET", remedy=remedy)
    if binding.context_end is not None:
        owner = binding.context_end.opposite_end().type.name
        for route in extras:
            if (route["entity"], route.get("end")) == (owner, binding.context_end.name) and (
                    changes or route["op"] == "list"):
                yield Need(page, element.name, route["method"], route["path"], remedy)


def called_routes(needs: list[Need]) -> frozenset[RouteKey]:
    """The extra routes among ``needs``."""
    return frozenset(route_key(need.method, need.route) for need in needs if need.route)


def refuse_unserved(needs: list[Need], choice: RouteChoice, routes: list[dict]) -> None:
    """Refuse a choice of routes that a page cannot work with.

    Raises:
        ValueError: Naming the page, what it needs and what to change.
    """
    by_key = {route_key(route["method"], route["path"]): route for route in routes}
    for need in sorted(needs, key=lambda need: tuple(map(str, need))):
        where = f"The page {need.page} needs"
        if need.method not in choice.core_methods:
            raise ValueError(f"{where} {need.method} for {need.component}: add {need.method} to http_methods, or {need.remedy}")
        route = by_key[route_key(need.method, need.route)] if need.route else None
        if route and not choice.serves(route):
            raise ValueError(f"{where} {need.method} {need.route} for {need.component}: give extra_routes=auto, add "
                             f"{extra_group(route)} to extra_routes, or {need.remedy}")
