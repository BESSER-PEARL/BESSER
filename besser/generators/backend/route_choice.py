"""Which routes an app is generated with, and what the app that is generated over keeps.

The options ``http_methods`` and ``extra_routes`` leave routes out. The API contract asks :class:`RouteChoice` for each
route, and the routers, the typed client, ``API.md`` and the generated tests follow the contract.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Iterable, Optional

from besser.BUML.metamodel.structural import DomainModel
from besser.generators import regeneration
from besser.generators.registry import EXTRA_ROUTES

logger = logging.getLogger(__name__)

RouteKey = tuple[str, str]

_ROUTE_DECORATOR = re.compile(r'^@(?:app|router)\.(get|post|put|delete)\(\s*"([^"]+)"', re.MULTILINE)
_GROUP_OF_OP = {"bulkCreate": "bulk", "bulkDelete": "bulk", "page": "paginated"}
# The files that an option adds, by one that only BESSER's output has.
_FILE_OF = {"tests": "tests/test_generated_api.py", "docker": "Dockerfile", "docs": "API.md"}


def route_key(method: str, path: str) -> RouteKey:
    """A route without the names of its path parameters, which differ between versions."""
    return method.upper(), re.sub(r"\{[^}]*\}", "{}", path)


def extra_group(route: dict) -> Optional[str]:
    """The group of ``extra_routes`` that a route of the contract belongs to; None for one that is no extra."""
    return "links" if route["group"] == "relation" else _GROUP_OF_OP.get(route["op"]) if route["group"] == "crud" else None


@dataclass(frozen=True)
class RouteChoice:
    """The routes to generate."""

    #: The methods asked for: those of the extra routes.
    methods: frozenset[str]
    #: Those of the other routes; more than ``methods`` when an app keeps routes it had.
    core_methods: tuple[str, ...]
    groups: frozenset[str] = frozenset(EXTRA_ROUTES)
    #: Extra routes served besides those of the groups: a page calls them, or the app had them.
    also: frozenset[RouteKey] = frozenset()

    def serves(self, route: dict) -> bool:
        group = extra_group(route)
        if group is None:
            return route["method"] in self.core_methods
        return (group in self.groups and route["method"] in self.methods
                or route_key(route["method"], route["path"]) in self.also)


def choose_routes(all_routes: Iterable[dict], http_methods: list[str], extra_routes: Optional[list[str]],
                  had: frozenset[RouteKey] = frozenset(),
                  called: Optional[frozenset[RouteKey]] = None) -> tuple[RouteChoice, list[str]]:
    """The choice that the options make, and the routes that only stay because the app has them.

    Args:
        all_routes: The routes of the model without any option.
        had: The routes of the app that is generated over.
        called: The routes that the pages of the app call; None when its callers are not known, and
            ``extra_routes=["auto"]`` then keeps every route.
    """
    auto = extra_routes == ["auto"]
    everything = extra_routes is None or auto and called is None
    groups = frozenset(EXTRA_ROUTES if everything else extra_routes) & frozenset(EXTRA_ROUTES)
    asked = RouteChoice(frozenset(http_methods), tuple(http_methods), groups, called if auto and called else frozenset())
    kept = [route for route in all_routes if route["group"] != "system" and not asked.serves(route)
            and route_key(route["method"], route["path"]) in had]
    core = {route["method"] for route in kept if extra_group(route) is None}
    choice = RouteChoice(
        asked.methods, (*http_methods, *sorted(core - set(http_methods))), groups,
        asked.also | {route_key(route["method"], route["path"]) for route in kept})
    return choice, [f"{route['method']} {route['path']}" for route in kept]


class AppBefore:
    """The app in the folder that is generated into: what the settings leave out of it stays until ``agreed``.

    Args:
        folder: The output folder.
        inside: The folder of the backend in it, with a ``/`` at the end.
        agreed: The option ``remove_left_out``.
    """

    def __init__(self, folder: str, inside: str = "", agreed: bool = False):
        self.folder, self._inside, self._agreed = folder, inside, agreed
        self._files: list[str] = []
        self._turned_off: list[str] = []
        self._routes: list[str] = []

    def switch(self, option: str, value: Optional[bool], file: Optional[str] = None, at_once: bool = False) -> bool:
        """``value``, or True when the app keeps what the option writes. Only the record tells that it was on: a file
        of that name without one can be the user's. ``at_once``: None stands for an option that was left out, and one
        given as False is off, as it was before there was ``remove_left_out``."""
        file = file or self._inside + _FILE_OF[option]
        if value or regeneration.recorded_file(self.folder, file) is None:
            return bool(value)
        if at_once and value is False:
            self._turned_off.append(f"{file} ({option})")
            return False
        return self._stays(f"{file} ({option})")

    def starts_itself(self, value: bool) -> bool:
        """:meth:`switch` for ``launcher``: whether main_api.py has the lines that start it."""
        if value or '\nif __name__ == "__main__":' not in (self._read("main_api.py") or ""):
            return value
        return self._stays(f"the start of {self._inside}main_api.py (launcher)")

    def _stays(self, what: str) -> bool:
        self._files.append(what)
        return not self._agreed

    def choose(self, model: DomainModel, routes: list[dict], http_methods: list[str], extra_routes: Optional[list[str]],
               called: Optional[frozenset[RouteKey]] = None) -> RouteChoice:
        """:func:`choose_routes` for an app that keeps the routes it has."""
        had = self._routes_of(model)
        choice, self._routes = choose_routes(routes, http_methods, extra_routes, had, called)
        return choose_routes(routes, http_methods, extra_routes, called=called)[0] if self._agreed else choice

    def _routes_of(self, model: DomainModel) -> frozenset[RouteKey]:
        """The routes the app has: those of its contract, else of its routers (an older version wrote none)."""
        try:
            listed = json.loads(self._read("api_contract.json") or "")["routes"]
            return frozenset(route_key(route["method"], route["path"]) for route in listed)
        except (ValueError, KeyError, TypeError):
            files = ["main_api.py", *(f"routers/{cls.name.lower()}{end}.py" for cls in model.get_classes()
                                      for end in ("", "_methods"))]
            return frozenset(route_key(*found) for file in files
                             for found in _ROUTE_DECORATOR.findall(self._read(file) or ""))

    @property
    def kept(self) -> list[str]:
        """What stays although the settings leave it out."""
        return [] if self._agreed else [*self._routes, *self._files]

    @property
    def removed(self) -> list[str]:
        """What the user agreed to take out, or turned off by name."""
        return [*self._turned_off, *(self._routes + self._files if self._agreed else ())]

    def say(self, dry_run: bool) -> None:
        """One warning on what stays, if anything does."""
        if self.kept:
            logger.warning("%s: the settings leave out what this app has, so it %s: %s. To take it out, generate again "
                           "with the option remove_left_out=true", self.folder or ".",
                           "would stay" if dry_run else "stays", ", ".join(self.kept))

    def _read(self, rel: str) -> Optional[str]:
        found = regeneration.text_on_disk(self.folder, self._inside + rel)
        return found if found is not None else regeneration.recorded_file(self.folder, self._inside + rel)
