"""What a B-UML model holds, in short: the data and the lines of ``besser info``."""

from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from besser.BUML.metamodel.gui import Button, Chart, Link, LookupColumn, Menu, MetricCard, Table
from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, AssociationClass, Class, DomainModel, Property, StringType,
)
from besser.cli.agent_text import agent_lines, describe_agent, describe_state_machine, state_lines
from besser.cli.element_edit import ELEMENT_KINDS, Inventory, class_name_of
from besser.cli.loading import LoadedModel
from besser.cli.model_edit import unique_key
from besser.cli.output import prints_terse
from besser.generators.regeneration import UNCHANGED
from besser.utilities import sort_by_timestamp
from besser.utilities.utils import display_order_key

if TYPE_CHECKING:  # imports the backend generator
    from besser.generators.backend.route_choice import RouteChoice


def _gui_counts(model: Any) -> dict[str, int]:
    return {"modules": len(model.modules), "screens": sum(len(module.screens) for module in model.modules)}


def _domain_counts(model: DomainModel) -> dict[str, int]:
    return {
        "classes": len(model.get_classes()),
        "enumerations": len(model.get_enumerations()),
        "associations": len(model.associations),
        "generalizations": len(model.generalizations),
        "constraints": len(model.constraints),
    }


# Model kind -> the collections of a model of that kind that are counted, and listed by name. Those of the kinds
# 'besser model add-element' edits are read from what the elements hold (``_held_elements``).
_COLLECTIONS: dict[str, tuple[str, ...]] = {"agent": ("states", "intents"), "state_machine": ("states",)}
# Model kind -> what is counted when it is not the collections above.
_COUNTS: dict[str, Callable[[Any], dict[str, int]]] = {"domain": _domain_counts, "gui": _gui_counts}
# A collection longer than this is counted and not listed (but with --all): a knowledge graph has thousands of nodes.
_MAX_ELEMENTS_LISTED = 50


def _counts(kind: str, model: Any) -> dict[str, int]:
    if kind in _COUNTS:
        return _COUNTS[kind](model)
    return {attribute: len(getattr(model, attribute)) for attribute in _COLLECTIONS.get(kind, ())}


def _elements(kind: str, model: Any) -> dict[str, list[str]]:
    """The names of what the model holds, per collection whose elements all have one."""
    if kind == "gui":
        collections = {"modules": list(model.modules),
                       "screens": [screen for module in model.modules for screen in module.screens]}
    else:
        collections = {attribute: list(getattr(model, attribute)) for attribute in _COLLECTIONS.get(kind, ())}
    elements = {}
    for attribute, items in collections.items():
        names = [getattr(item, "name", None) for item in items]
        if names and len(names) <= _MAX_ELEMENTS_LISTED and all(isinstance(name, str) and name for name in names):
            # A set has no order of its own: the names are sorted so that two runs print the same.
            elements[attribute] = names if isinstance(getattr(model, attribute, None), list) else sorted(names)
    return elements


def _held_elements(kind: str, model: Any, everything: bool) -> tuple[dict[str, int], dict[str, list[dict[str, Any]]]]:
    """The counts and the elements of a model ``besser model add-element`` edits, per collection of the model or of
    one of its elements: the path the operations take, the class, and the element that holds it."""
    inventory = Inventory(model, kind)
    held: dict[str, list[tuple[Any, list[Any]]]] = {}
    counts: dict[str, int] = {}
    for owner, slot, items in inventory.holdings():
        # A part without a name that an element holds alone (its resources) is an option of it: resources_limit.cpu.
        if items and (slot.many or owner is model or getattr(items[0], "name", None)):
            held.setdefault(slot.attribute, []).append((owner, items))
        if slot.many:
            counts.setdefault(slot.attribute, 0)
    elements = {}
    for collection, places in held.items():
        count = len({id(item) for _, items in places for item in items})
        if collection in counts or count > _MAX_ELEMENTS_LISTED:
            counts[collection] = count
        if everything or count <= _MAX_ELEMENTS_LISTED:
            elements[collection] = [
                {"path": inventory.listed_path(item), "class": class_name_of(item), "in": holder}
                for owner, items in places
                for holder in [None if owner is model else inventory.path_of(owner)] for item in items]
    return counts, elements


def _held_lines(entry: dict[str, Any]) -> list[str]:
    """The elements of such a model, a line per collection and holder; the class once when they share it."""
    lines = []
    for collection, items in entry["elements"].items():
        for holder in dict.fromkeys(item["in"] for item in items):
            held = [item for item in items if item["in"] == holder]
            classes = {item["class"] for item in held}
            names = [item["path"] if len(classes) == 1 or item["path"].startswith(item["class"])
                     else f"{item['path']} ({item['class']})" for item in held]
            shared = f" ({classes.pop()})" if len(classes) == 1 else ""
            lines.append(f"{collection.replace('_', ' ')}{f' of {holder}' if holder else ''}{shared}: "
                         f"{', '.join(names)}")
    lines += [f"{collection.replace('_', ' ')}: {count}, not listed (--all lists them)"
              for collection, count in entry["counts"].items() if count and collection not in entry["elements"]]
    return lines


# The singular of each counted name that is not the name without its "s".
_SINGULAR = {"classes": "class", "processes": "process", "children": "child"}


def _name(element: Any) -> str:
    """An element's name; a type given as text (an invalid model) is that text."""
    return getattr(element, "name", None) or str(element)


def _multiplicity(end: Any) -> str:
    """An end's multiplicity as ``besser model add-association`` takes it: 1, 0..1, *, 1..*."""
    low, high = end.multiplicity.min, end.multiplicity.max
    if high == UNLIMITED_MAX_MULTIPLICITY:
        return "*" if low == 0 else f"{low}..*"
    return str(low) if low == high else f"{low}..{high}"


def _plain(value: Any) -> Any:
    """``value`` as JSON holds it: a default that is a date or an enumeration literal becomes its text."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return getattr(value, "name", None) or str(value)


def _endpoints(model: DomainModel, choice: RouteChoice | None) -> dict[str, list[str]]:
    """Per class, the routes the backend generator writes for it with ``choice``."""
    # Imported here: the backend generator's templates are only needed for a domain model.
    from besser.generators.backend.endpoints import class_endpoints

    return {cls.name: class_endpoints(cls, model, choice=choice) for cls in sort_by_timestamp(model.get_classes())}


def _domain_details(model: DomainModel, choice: RouteChoice | None) -> dict[str, Any]:
    """The classes, enumerations, associations and constraints of a domain model, in the order they were
    defined, and the routes the backend generator writes for each class with ``choice``."""
    return {
        "classes": [
            {
                "name": cls.name,
                "is_abstract": cls.is_abstract,
                "parents": sorted(_name(parent) for parent in cls.parents()),
                "attributes": [
                    _attribute(attribute) for attribute in sort_by_timestamp(cls.attributes)
                ],
                "methods": [method.name for method in sort_by_timestamp(cls.methods)],
                **({"association": cls.association.name} if isinstance(cls, AssociationClass) else {}),
            }
            for cls in sort_by_timestamp(model.get_classes())
        ],
        "enumerations": [
            {"name": enumeration.name, "literals": [literal.name for literal in sort_by_timestamp(enumeration.literals)]}
            for enumeration in sort_by_timestamp(model.get_enumerations())
        ],
        "associations": [
            {
                "name": association.name,
                "ends": [
                    {"name": end.name, "type": _name(end.type), "multiplicity": _multiplicity(end)}
                    for end in sort_by_timestamp(association.ends)
                ],
            }
            for association in sort_by_timestamp(model.associations)
        ],
        "constraints": [
            {"name": constraint.name, "context": _name(constraint.context), "expression": constraint.expression}
            for constraint in sorted(model.constraints, key=lambda constraint: constraint.name)
        ],
        "backend_endpoints": _endpoints(model, choice),
    }


def view_elements(container: Any) -> list[Any]:
    """The view elements of a screen or container, at any depth, in name order."""
    found = []
    for element in sorted(getattr(container, "view_elements", None) or (), key=lambda e: e.name):
        found.append(element)
        found.extend(view_elements(element))
    return found


def _column(column: Any) -> str:
    """A table column as ``add-column`` takes it: an attribute, or ``end.attribute`` of a related object."""
    if getattr(column, "field", None) is None:
        return column.label
    path = getattr(column, "path", None) if isinstance(column, LookupColumn) else None
    return f"{_name(path)}.{_name(column.field)}" if path is not None else _name(column.field)


def _computed(element: Any) -> str:
    """What a card or chart shows, as ``add-card`` and ``add-chart`` take it: ``sum:Deal.amount by stage
    where stage == 'WON'``."""
    binding = getattr(element, "data_binding", None)
    if binding is None:
        return "unbound"
    aggregation = getattr(binding, "aggregation", None)
    text = f"{aggregation.name.lower()}:" if aggregation is not None else ""
    text += _name(binding.domain_concept) if binding.domain_concept is not None else "?"
    if getattr(binding, "data_field", None) is not None:
        text += f".{_name(binding.data_field)}"
    if getattr(binding, "label_field", None) is not None:
        text += f" by {_name(binding.label_field)}"
    elif getattr(binding, "label_field_path", None):
        text += f" by {binding.label_field_path}"
    if getattr(binding, "filter_expression", None):
        text += f" where {binding.filter_expression}"
    return text


def _gui_screens(model: Any) -> list[dict[str, Any]]:
    """Per screen of a GUI model, in the generators' order: its route, whether it is the main page, the
    tables it shows (the class each is bound to and what its columns show), its cards and charts in the
    page's order (their title and what they compute), whether it shows a menu, and the screens its
    buttons open. ``page``: its name in ``pageTops`` and ``pageSections`` of the web app's ``extensions.tsx``."""
    from besser.generators.react.react import ReactGenerator

    ordered = [screen for module in sorted(model.modules, key=lambda m: m.name)
               for screen in sorted(module.screens, key=lambda s: s.name)]
    screens = []
    for screen, page in zip(ordered, ReactGenerator.page_names_of(ordered)):
        elements = view_elements(screen)
        screens.append({
            "name": screen.name,
            "page": page,
            "route": screen.route_path,
            "main": bool(screen.is_main_page),
            "tables": [
                {"name": table.name,
                 "class": _name(getattr(table.data_binding, "domain_concept", None))
                 if getattr(table, "data_binding", None) else None,
                 "columns": [_column(column) for column in table.columns]}
                for table in elements if isinstance(table, Table)
            ],
            "cards": [{"title": card.metric_title, "shows": _computed(card)}
                      for card in sorted(elements, key=display_order_key) if isinstance(card, MetricCard)],
            "charts": [{"title": chart.title, "kind": type(chart).__name__.removesuffix("Chart").lower(),
                        "shows": _computed(chart)}
                       for chart in sorted(elements, key=display_order_key) if isinstance(chart, Chart)],
            "menu": any(isinstance(element, Menu) for element in elements),
            "links": [{"label": link.label, "url": link.url} for link in elements if isinstance(link, Link)],
            "opens": sorted({element.targetScreen.name for element in elements
                             if isinstance(element, Button) and element.targetScreen is not None}),
        })
    return screens


def describe_model(loaded: LoadedModel, current: bool = False, everything: bool = False,
                   choice: RouteChoice | None = None) -> dict[str, Any]:
    """One model as ``besser info --json`` shows it: what it is, what it holds, and a domain model's content.

    ``current``: the model is that of the diagram the editor project marks as current, among
    several of its kind; generators read it when ``--use`` names none. ``everything``: the long collections
    of a model ``besser model add-element`` edits are listed too. ``choice``: the routes the
    project's backend is generated with (None: all).
    """
    held = _held_elements(loaded.kind, loaded.model, everything) if loaded.kind in ELEMENT_KINDS else None
    entry = {
        "name": loaded.name,
        "kind": loaded.kind,
        "type": type(loaded.model).__name__,
        "model_name": getattr(loaded.model, "name", None),
        "current": current,
        "counts": held[0] if held else _counts(loaded.kind, loaded.model),
    }
    if loaded.kind == "domain":
        entry.update(_domain_details(loaded.model, choice))
    else:
        entry["elements"] = held[1] if held else _elements(loaded.kind, loaded.model)
    if loaded.kind == "gui":
        entry["screens"] = _gui_screens(loaded.model)
    if loaded.kind == "agent":
        entry["agent"] = describe_agent(loaded.model)
    if loaded.kind == "state_machine":
        entry["state_machine"] = describe_state_machine(loaded.model)
    return entry


def attribute_text(attribute: dict[str, Any]) -> str:
    """An attribute as ``besser model add-attribute`` takes it: ``name:type``, ``str(50)``, ``float(10,2)``,
    ``?`` when optional, ``=default``; one of several values, which only another tool or a script makes, as
    ``name:type[*]``."""
    several = attribute.get("multiplicity")
    text = f"{attribute['name']}:{attribute['type']}"
    text += f"({attribute['max_length']})" if attribute.get("max_length") is not None else ""
    text += f"({attribute['precision']},{attribute['scale']})" if attribute.get("precision") is not None else ""
    text += f"[{several}]" if several else "?" if attribute.get("optional") else ""
    text += f"={attribute['default']!r}" if attribute.get("default") is not None else ""
    text += (" (derived)" if attribute.get("derived") else "") + (" (read-only)" if attribute.get("read_only") else "")
    if attribute.get("unique"):
        others = [name for name in attribute["unique"] if name != attribute["name"]]
        text += f" (unique with {', '.join(others)})" if others else " (unique)"
    return text


def end_text(end: dict[str, Any]) -> str:
    """An association end as ``besser model add-association`` takes it: ``role:Class[multiplicity]``."""
    return f"{end['name']}:{end['type']}[{end['multiplicity']}]"


_OCL_HEADER = re.compile(r"^\s*context\s+\w+\s+inv\b[^:]*:\s*", re.IGNORECASE)


def invariant_body(expression: str) -> str:
    """An OCL invariant without its ``context X inv name:`` header, which ``info`` prints already."""
    return _OCL_HEADER.sub("", expression, count=1)


def _plain_routes(choice: RouteChoice | None) -> list[str]:
    """The routes of a plain class X; a class with other routes gets its own line."""
    x = Class("X", attributes={Property("name", StringType)})
    return _endpoints(DomainModel("Plain", types={x}), choice)["X"]


def _password_line(names: list[str], routes: Iterable[str]) -> str:
    """What the generated backend, which has ``routes``, does with the password attributes ``names``."""
    verbs = {route.split(" ", 1)[0] for route in routes if re.fullmatch(r"POST /\w+/|PUT .*", route)}
    return (f"backend passwords: {', '.join(names)}: {'set by POST, ' if 'POST' in verbs else ''}in no answer"
            f"{', not changed by PUT' if 'PUT' in verbs else ''}")


def compact_routes(routes: list[str]) -> list[str]:
    """``routes`` with the methods of one path joined, in first-seen order: ``POST|GET /book/``."""
    verbs: dict[str, list[str]] = {}
    for route in routes:
        verb, path = route.split(" ", 1)
        verbs.setdefault(path, []).append(verb)
    return [f"{'|'.join(methods)} {path}" for path, methods in verbs.items()]


def _class_routes(cls: str, routes: list[str], plain: list[str]) -> str:
    """The ``routes`` of the class ``cls``, by what they are more and less than the ``plain`` ones of a class X when that
    is shorter."""
    key = cls.lower()
    usual = [route.replace("/x/", f"/{key}/").replace("{x_id}", f"{{{key}_id}}") for route in plain]
    changes = (("with", [route for route in routes if route not in usual]),
               ("without", [route for route in usual if route not in routes]))
    difference = ", ".join(f"{word} {', '.join(compact_routes(changed))}" for word, changed in changes if changed)
    return min(", ".join(compact_routes(routes)) or "none", f"as X, {difference}".rstrip(", "), key=len)


def by_reason(noun: str, rows: Sequence[tuple[str, ...]]) -> list[str]:
    """The ``rows`` of ``besser plan`` (the files, routes or packages, the reason last) with each reason once. The
    files that stay as they are, most of them after the first build, are counted."""
    groups: dict[str, list[str]] = {}
    for *item, reason in rows:
        if noun == "file":
            state, path = item
            groups.setdefault(state if state == UNCHANGED else f"{state}, {reason}", []).append(path)
        else:
            groups.setdefault(reason, []).append(" ".join(item))
    return [f"{said}: " + (f"{len(items)} ('besser plan -v' lists them)" if said == UNCHANGED else
                           ", ".join(compact_routes(items) if noun == "route" else items))
            for said, items in groups.items()]


# A domain model with more classes than this is summarised by 'besser info' as an overview (names only):
# its full report grows with it, and whoever changes one class reads it all in every session.
OVERVIEW_OVER = 20


def _named(screen: dict[str, Any]) -> str:
    """The screen's name, and that of its page where it is another one: the page is named after the title."""
    return screen["name"] + (f" (page {screen['page']})" if screen["page"] != screen["name"] else "")


def screen_text(screen: dict[str, Any]) -> str:
    """What a screen shows, as the report says it: its tables, cards, charts, links, menu and buttons."""
    shown = [f"{table['class'] or 'unbound'} table {table['name']} ({', '.join(table['columns'])})"
             for table in screen["tables"]]
    shown += [f"card '{card['title']}' ({card['shows']})" for card in screen["cards"]]
    shown += [f"{chart['kind']} chart '{chart['title']}' ({chart['shows']})" for chart in screen["charts"]]
    shown += [f"link '{link['label']}' ({link['url']})" for link in screen["links"]]
    if screen["menu"]:
        shown.append("menu")
    if screen["opens"]:
        shown.append(f"buttons to {', '.join(screen['opens'])}")
    main = " (main page)" if screen["main"] else ""
    return f"screen {_named(screen)}{main}, {screen['route']}: {'; '.join(shown) or 'no table'}"


def summary_lines(entry: dict[str, Any], overview: bool = False, full: bool = False,
                  choice: RouteChoice | None = None) -> list[str]:
    """The lines of the text report for one ``describe_model`` entry. ``overview``: the names only (the
    classes and enumerations of a domain model, the screens of a GUI model with their routes).
    ``full``: the long texts of an agent whole. ``choice``: as ``describe_model`` got them."""
    counts = ", ".join(
        f"{count} {_SINGULAR.get(noun, noun.removesuffix('s')) if count == 1 else noun}".replace("_", " ")
        for noun, count in entry["counts"].items() if count
    )
    title = f"{entry['name']} ({entry['type']}"
    if entry.get("model_name") and entry["model_name"] != entry["name"]:
        title += f" '{entry['model_name']}'"
    title += ")"
    if entry.get("current"):
        title += " (current in the editor)"
    lines = [f"  {title}{': ' + counts if counts else ''}"]
    if overview and entry.get("kind") in ("domain", "gui"):
        for label, key in (("classes", "classes"), ("enumerations", "enumerations")):
            if entry.get(key):
                lines.append(f"    {label}: {', '.join(item['name'] for item in entry[key])}")
        if entry.get("screens"):
            lines.append("    screens: " + ", ".join(
                f"{_named(screen)} {screen['route']}{' (main page)' if screen['main'] else ''}"
                for screen in entry["screens"]))
        return lines
    if entry.get("kind") in ELEMENT_KINDS and "elements" in entry:
        return lines + [f"    {line}" for line in _held_lines(entry)]
    for collection, names in entry.get("elements", {}).items():
        if collection in entry or "agent" in entry or "state_machine" in entry:
            continue  # a line each, below
        lines.append(f"    {collection.replace('_', ' ')}: {', '.join(names)}")
    for screen in entry.get("screens", []):
        lines.append(f"    {screen_text(screen)}")
    if "agent" in entry:
        lines += [f"    {line}" for line in agent_lines(entry["agent"], full)]
    if "state_machine" in entry:
        lines += [f"    {line}" for line in state_lines(entry["state_machine"])]
    for cls in entry.get("classes", []):
        header = f"{'abstract ' if cls['is_abstract'] else ''}{'association ' if 'association' in cls else ''}" \
                 f"class {cls['name']}"
        if cls["parents"]:
            header += f"({', '.join(cls['parents'])})"
        members = [attribute_text(attribute) for attribute in cls["attributes"]]
        members.extend(f"{method}()" for method in cls["methods"])
        lines.append(f"    {header}{': ' + ', '.join(members) if members else ''}")
    for enumeration in entry.get("enumerations", []):
        lines.append(f"    enumeration {enumeration['name']}: {', '.join(enumeration['literals'])}")
    for association in entry.get("associations", []):
        lines.append(f"    association {association['name']}: {' '.join(map(end_text, association['ends']))}")
    for constraint in entry.get("constraints", []):
        lines.append(f"    constraint {constraint['name']} on {constraint['context']}: "
                     f"{invariant_body(constraint['expression'])}")
    if entry.get("backend_endpoints"):
        plain_routes = _plain_routes(choice)
        plain = ", ".join(compact_routes(plain_routes))
        lines.append(f"    backend routes per class X: {plain}")
        for cls, routes in entry["backend_endpoints"].items():
            own = [route for route in routes if "/methods/" not in route]
            crud = ", ".join(compact_routes(own))
            if crud != plain.replace("/x/", f"/{cls.lower()}/").replace("{x_id}", f"{{{cls.lower()}_id}}"):
                lines.append(f"    {cls} routes: {_class_routes(cls, own, plain_routes) if prints_terse() else crud or 'none'}")
            methods = [route for route in routes if "/methods/" in route]
            if methods:
                lines.append(f"    {cls} methods: {', '.join(methods)}")
        from besser.generators.structural_utils import is_password_field  # as _endpoints imports it

        passwords = [f"{cls['name']}.{attribute['name']}" for cls in entry["classes"] for attribute in cls["attributes"]
                     if is_password_field(attribute["name"], attribute["type"])]
        if passwords:
            lines.append(f"    {_password_line(passwords, itertools.chain(*entry['backend_endpoints'].values()))}")
    return lines


def _signature(method: Any) -> str:
    parameters = ", ".join(f"{parameter.name}:{_name(parameter.type)}" for parameter in method.parameters)
    returns = f" -> {_name(method.type)}" if method.type is not None else ""
    return f"{method.name}({parameters}){returns}"


def describe_class(model: DomainModel, cls: Any, backend: bool = True,
                   described: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
                   choice: RouteChoice | None = None, uniform_responses: bool = False) -> dict[str, Any]:
    """One class as ``besser info --class`` shows it: its members, inherited ones, association ends,
    constraints, and what is generated for it: the routes and names of BESSER's backend generator
    (``backend``; off for a project whose generators all describe their own output) with ``choice`` and
    ``uniform_responses``, and what the project's own generators say they write (``described``: generator id ->
    label -> texts, from ``GeneratorInterface.describe_class``)."""
    from besser.generators.backend.endpoints import class_answers, class_endpoints
    from besser.generators.structural_utils import is_password_field

    association_of = {id(end): association.name for association in model.associations for end in association.ends}
    parents = sort_by_timestamp(cls.all_parents())
    inherited = [attribute for parent in parents for attribute in sort_by_timestamp(parent.attributes)]
    passwords = [attribute.name for attribute in [*sort_by_timestamp(cls.attributes), *inherited]
                 if is_password_field(attribute.name, _name(attribute.type))]
    return {
        "name": cls.name,
        "is_abstract": cls.is_abstract,
        "parents": sorted(_name(parent) for parent in cls.parents()),
        "attributes": [attribute_text(_attribute(attribute)) for attribute in sort_by_timestamp(cls.attributes)],
        "inherited_attributes": [attribute_text(_attribute(attribute)) for attribute in inherited],
        "methods": [_signature(method) for method in sort_by_timestamp(cls.methods)],
        **({"association": f"{cls.association.name}: " + " ".join(
            end_text({"name": end.name, "type": _name(end.type), "multiplicity": _multiplicity(end)})
            for end in sorted(cls.association.ends, key=lambda end: end.name))}
           if isinstance(cls, AssociationClass) else {}),
        "ends": [f"{end_text({'name': end.name, 'type': _name(end.type), 'multiplicity': _multiplicity(end)})} "
                 f"({association_of.get(id(end), '?')})"
                 for end in sorted(cls.association_ends(), key=lambda end: end.name)],
        "inherited_ends": [f"{end_text({'name': end.name, 'type': _name(end.type), 'multiplicity': _multiplicity(end)})} "
                           f"({association_of.get(id(end), '?')}, from {parent.name})"
                           for parent in parents for end in sorted(parent.association_ends(), key=lambda end: end.name)],
        "constraints": [f"{constraint.name}: {invariant_body(constraint.expression)}"
                        for constraint in sorted(model.constraints, key=lambda c: c.name) if constraint.context is cls],
        "backend_endpoints": class_endpoints(cls, model, choice=choice) if backend else [],
        "backend_answers": class_answers(cls, model, uniform_responses=uniform_responses, choice=choice) if backend else [],
        **({"backend_links": links} if backend and (links := _link_bodies(model, cls)) else {}),
        "backend_code": [f"sql_alchemy.{cls.name} (table {cls.name.lower()})", f"pydantic_classes.{cls.name}Create",
                         "database.get_db"] if backend else [],
        **({"backend_passwords": passwords} if backend and passwords else {}),
        # Only in a project with such a generator: the entry of any other project is as it was.
        **({"generators": {generator: {label: list(texts) for label, texts in labels.items()}
                           for generator, labels in described.items()}} if described else {}),
    }


def _link_bodies(model: DomainModel, cls: Any) -> list[str]:
    """How a request gives the links of ``cls`` that carry attributes (an association class), and where a rule on
    them belongs: ``Order`` with items over ``Line``, and ``Line`` itself."""
    texts = []
    for link in sort_by_timestamp(model.types):
        if not isinstance(link, AssociationClass):
            continue
        values = "".join(f', "{attribute.name}": ...' for attribute in sort_by_timestamp(link.attributes))
        ends = sorted(link.association.ends, key=lambda end: end.name)
        texts += [f'{end.opposite_end().type.name} body: "{end.name}": [{{"target": <{end.type.name} id>{values}}}]'
                  for end in ends if cls is link or end.opposite_end().type in {cls, *cls.all_parents()}]
        if texts and (cls is link or any(end.type in {cls, *cls.all_parents()} for end in ends)):
            texts.append(f"a rule on these links listens to sql_alchemy.{link.name} ("
                         + ", ".join(f"{end.name}_id" for end in ends) + ")")
    return texts


def _attribute(attribute: Any) -> dict[str, Any]:
    return {"name": attribute.name, "type": _name(attribute.type), "optional": attribute.is_optional,
            "default": _plain(attribute.default_value), "derived": bool(attribute.is_derived),
            "read_only": bool(attribute.is_read_only),
            **({"max_length": attribute.max_length} if attribute.max_length is not None else {}),
            **({"precision": attribute.precision, "scale": attribute.scale} if attribute.precision is not None else {}),
            # The attributes unique together, itself included: alone, it is unique by itself.
            **({"unique": [attribute.name] if attribute.is_id else unique_key(attribute.owner)}
               if attribute.is_external_id else {}),
            **({"multiplicity": _multiplicity(attribute)} if attribute.multiplicity.max > 1 else {})}


def class_lines(entry: dict[str, Any]) -> list[str]:
    """The lines of ``besser info --class`` for one ``describe_class`` entry."""
    header = f"{'abstract ' if entry['is_abstract'] else ''}{'association ' if 'association' in entry else ''}" \
             f"class {entry['name']}"
    if entry["parents"]:
        header += f"({', '.join(entry['parents'])})"
    lines = [header]
    if "association" in entry:
        lines.append(f"  association {entry['association']}")
    for label, key in (("attributes", "attributes"), ("inherited", "inherited_attributes"), ("methods", "methods"),
                       ("ends", "ends"), ("inherited ends", "inherited_ends"), ("constraints", "constraints"),
                       ("backend routes", "backend_endpoints"), ("backend code", "backend_code")):
        values = compact_routes(entry[key]) if key == "backend_endpoints" else entry[key]
        if values:
            lines.append(f"  {label}: {', '.join(values)}")
    if entry["backend_answers"]:
        lines.append(f"  backend answers: {'; '.join(entry['backend_answers'])}")
    lines.extend(f"  backend links: {text}" for text in entry.get("backend_links", []))
    if entry.get("backend_passwords"):
        lines.append(f"  {_password_line(entry['backend_passwords'], entry['backend_endpoints'])}")
    for generator, labels in entry.get("generators", {}).items():
        for label, texts in labels.items():
            if texts:
                lines.append(f"  {generator} {label}: {', '.join(compact_routes(texts) if label == 'routes' else texts)}")
    lines.extend(f"  page: {page}" for page in entry.get("pages", []))
    return lines


def class_pages(gui_model: Any, class_name: str) -> list[str]:
    """The screens of a GUI model that show the class ``class_name`` in a table, as the report says them."""
    return [screen_text(screen) for screen in _gui_screens(gui_model)
            if any(table["class"] == class_name for table in screen["tables"])]
