"""What the class diagram alone asks of an app: records of each class are created, listed, changed and deleted.

A request such as "an app for my library" states no requirement, so nothing in it can be judged.
The class diagram still says what the app is about. This reads, without a model call, which of
those operations ran against the delivered app and which only have a route in its code. It is
reported, never a blocker: an app may leave one out on purpose.
"""

from __future__ import annotations

import logging

from besser.spec_driven_agent.planning.requested_routes import _normalise, declared_routes
from besser.spec_driven_agent.validation.acceptance import _entity_forms
from besser.spec_driven_agent.validation.constructibility import CONSTRUCTED

logger = logging.getLogger(__name__)

RAN = "ran"
IN_CODE = "in_code"
ABSENT = "absent"
# operation: the methods that do it, and whether its path names one record (``/book/{id}``).
OPERATIONS = {
    "create": (frozenset({"POST"}), False),
    "list": (frozenset({"GET"}), False),
    "change": (frozenset({"PUT", "PATCH"}), True),
    "delete": (frozenset({"DELETE"}), True),
}


def _resource(path: str) -> tuple[str, bool] | None:
    """The records a declared path is about, without separators, and whether it names one of them;
    None for a path inside another record (``/book/{}/authors/{}`` unlinks, it deletes no author)."""
    parts = [part for part in path.lower().split("/") if part]
    one = parts[-1:] == ["{}"]
    parts = parts[:-1] if one else parts
    if not parts or "{}" in parts:
        return None
    return parts[-1].replace("_", "").replace("-", ""), one


def _served_by(path: str, declared: set[str]) -> str | None:
    """The declared path that serves a called one: the one with the fewest parameters."""
    called = _normalise(path.split("?", 1)[0]).split("/")
    fits = [route for route in declared if len(parts := route.split("/")) == len(called)
            and all(want in ("{}", got) for want, got in zip(parts, called))]
    return min(fits, key=lambda route: (route.count("{}"), route), default=None)


def class_operations(output_dir: str, domain_model, backends: list[dict], reports: list[dict]) -> dict | None:
    """``{class: {operation: RAN | IN_CODE | ABSENT}}`` for each class that is not abstract and of
    which a route is recognised: by the class's name, or by the path its create check called
    (``/people`` for ``Person``, ``/loans`` for ``BookLoan``).

    ``backends`` are the ones the runtime check started and ``reports`` the ``test_api``
    workflows, both on the delivered tree. A class with no recognised route is left out, and
    None is returned when that is every class: its routes may have another name or be in a
    language this cannot read, so nothing is known, not that all is missing.
    """
    classes = sorted(c.name for c in domain_model.get_classes() if not c.is_abstract) if domain_model else []
    if not classes:
        return None
    routes = {(method, path) for methods, paths in declared_routes(output_dir)
              for path in paths for method in methods or ()}
    declared = {(method, _resource(path)) for method, path in routes}
    ran = set()
    for response in (r for report in reports for r in report.get("responses") or [] if isinstance(r, dict)):
        status, method = response.get("status"), str(response.get("method") or "").upper()
        if isinstance(status, int) and 200 <= status < 300 and not response.get("failures"):
            served = _served_by(str(response.get("path") or ""), {path for verb, path in routes if verb == method})
            if served:
                ran.add((method, _resource(served)))
    created, called = set(), {}
    for name, entry in (item for backend in backends for item in (backend.get("entities") or {}).items()):
        if entry.get("verdict") in CONSTRUCTED:
            created.add(name)
        if resource := _resource(_normalise(str(entry.get("path") or ""))):
            called.setdefault(name, set()).add(resource[0])
    found = {}
    for name in classes:
        forms = {*_entity_forms(name.replace("_", "")), *called.get(name, ())}

        def among(calls: set, methods: frozenset, one: bool) -> bool:
            return any((method, (form, one)) in calls for method in methods for form in forms)
        states = {
            operation: (RAN if among(ran, *how) or (operation == "create" and name in created)
                        else IN_CODE if among(declared, *how) else ABSENT)
            for operation, how in OPERATIONS.items()}
        if set(states.values()) != {ABSENT}:
            found[name] = states
    return found or None
