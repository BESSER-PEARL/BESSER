"""Read a database or dump again and merge what changed into the model the user has been editing.

Three versions of the class diagram meet: ``base`` (what the last import left), ``ours`` (the editor now)
and ``theirs`` (a new recovery of the source). Elements carry the ids the importer derives from the
source (``db:table:order``), so the merge is item by item (``model_merge``). An element both sides
changed differently is a conflict: the user's version is kept and the element is reported.
"""

__all__ = ["merge_recovery", "resync_class_diagram"]

import logging
from typing import Any, Dict, List, Tuple

from besser.utilities.round_trip import Migration, migration_between
from besser.utilities.web_modeling_editor.backend.models.db_import import DbResyncRequest
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.converters import class_buml_to_json
from besser.utilities.web_modeling_editor.backend.services.deployment.model_merge import (
    _MISSING, OURS_WINS_KEYS, MergeConflict, merge_values,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_reverse import (
    import_outputs, recover, regenerated_schema,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_views import import_views

logger = logging.getLogger(__name__)

_SECTIONS = ("elements", "relationships")  # the id-keyed parts a class diagram is merged in (see ``flatten``)
# The rows a class node holds, each with its own id, and the type the change report names them by.
_ROW_TYPES = {"attributes": "ClassAttribute", "methods": "ClassMethod", "literals": "ClassEnumerationLiteral"}
_DIAGRAM_PARTS = ("nodes", "edges")
# Ids the importer derives from the source. Others (a comment box) get a new random id on every read.
SOURCE_ID_PREFIX = "db:"


def flatten(diagram: dict) -> dict:
    """A v4 class diagram as id-keyed ``elements`` (class nodes and their rows) and ``relationships`` (edges), the
    parts that are merged one by one, plus every other key as it is. A node keeps the ids of its rows in its data;
    a row becomes an element of its own, with its ``owner``."""
    elements: Dict[str, Any] = {}
    for node in diagram.get("nodes") or []:
        data = dict(node.get("data") or {})
        for kind, row_type in _ROW_TYPES.items():
            rows = data.get(kind)
            if not isinstance(rows, list):
                continue
            for row in rows:
                elements[row["id"]] = {"type": row_type, "name": row.get("name"), "owner": node["id"], "_row": kind, "row": row}
            data[kind] = [row["id"] for row in rows]
        elements[node["id"]] = {**node, "data": data}
    return {**{k: v for k, v in diagram.items() if k not in _DIAGRAM_PARTS},
            "elements": elements, "relationships": {e["id"]: e for e in diagram.get("edges") or []}}


def unflatten(flat: dict) -> dict:
    """The v4 class diagram of what ``flatten`` made."""
    elements = flat.get("elements") or {}
    nodes = []
    for node in (e for e in elements.values() if "_row" not in e):
        data = dict(node.get("data") or {})
        for kind in _ROW_TYPES:
            if kind in data:
                data[kind] = [elements[i]["row"] for i in data[kind] if i in elements]
        nodes.append({**node, "data": data})
    return {**{k: v for k, v in flat.items() if k not in _SECTIONS},
            "nodes": nodes, "edges": list((flat.get("relationships") or {}).values())}


def _merge_section(base: dict, ours: dict, theirs: dict, section: str, conflicts: List[str]) -> dict:
    merged: Dict[str, Any] = {}
    for key in [*theirs, *(k for k in ours if k not in theirs)]:
        b, o, t = base.get(key, _MISSING), ours.get(key, _MISSING), theirs.get(key, _MISSING)
        try:
            value = merge_values(b, o, t, f"{section}.{key}")
        except MergeConflict:
            conflicts.append(key)
            value = o  # the user's version stays; the conflict is reported
        if value is not _MISSING:
            merged[key] = value
    return merged


def merge_class_diagrams(base: dict, ours: dict, theirs: dict) -> Tuple[dict, List[str]]:
    """The merged diagram and the ids of the elements both sides changed differently."""
    conflicts: List[str] = []
    merged = {**theirs, **{k: v for k, v in ours.items() if k not in _SECTIONS and k not in theirs}}
    for section in _SECTIONS:
        merged[section] = _merge_section(base.get(section) or {}, ours.get(section) or {},
                                         theirs.get(section) or {}, section, conflicts)
    return merged, conflicts


def _content(value: Any) -> Any:
    """``value`` without the layout and timestamps that say nothing about the schema."""
    if isinstance(value, dict):
        return {k: _content(v) for k, v in value.items() if k not in OURS_WINS_KEYS}
    if isinstance(value, list):
        return [_content(v) for v in value]
    return value


# The editor drops this stereotype from an enumeration when it opens it: its type already says so.
_ENUMERATION_STEREOTYPE = "enumeration"


def _holds(imported: Any, current: Any) -> bool:
    """Whether ``current`` still says what the import said. The editor fills in defaults of its own on every
    element it opens (``code``, ``visibility``...); a value the import left empty claims nothing either."""
    if imported is None:
        return True
    if isinstance(imported, list):
        return isinstance(current, list) and len(imported) == len(current) and all(
            _holds(a, b) for a, b in zip(imported, current))
    if isinstance(imported, dict):
        now = current if isinstance(current, dict) else {}
        return all(_holds(v, now.get(k)) for k, v in imported.items()
                   if k not in OURS_WINS_KEYS and not (k == "stereotype" and v == _ENUMERATION_STEREOTYPE))
    return imported == current


def source_changes(base: dict, theirs: dict) -> List[Dict[str, Any]]:
    """What the source changed since the last import, by element id: added, removed or changed."""
    changes: List[Dict[str, Any]] = []
    for section in _SECTIONS:
        old, new = base.get(section) or {}, theirs.get(section) or {}
        for key in sorted(k for k in set(old) | set(new) if k.startswith(SOURCE_ID_PREFIX)):
            element = new.get(key) or old.get(key) or {}
            kind = ("added" if key not in old else "removed" if key not in new else
                    "changed" if _content(old[key]) != _content(new[key]) else None)
            if kind:
                name = element.get("name") or (element.get("data") or {}).get("name") or key
                changes.append({"kind": f"{str(element.get('type', section)).lower()}_{kind}", "elementId": key,
                                "name": name, "ownerId": element.get("owner")})
    return changes


def element_origins(base: dict, ours: dict) -> Dict[str, str]:
    """``source`` for an element the user left as the last import made it, ``manual`` for one they added or edited."""
    origins: Dict[str, str] = {}
    for section in _SECTIONS:
        old, mine = base.get(section) or {}, ours.get(section) or {}
        for key, element in mine.items():
            if key.startswith(SOURCE_ID_PREFIX) or key in old:
                same = key in old and _holds(old[key], element)
                origins[key] = "source" if same else "manual"
            else:
                origins[key] = "manual"  # drawn by the user
    return origins


def _sqlite_schema(diagram: dict, title: str):
    """The SQLite schema the SQL generator writes for a class diagram, read back."""
    try:
        model = process_class_diagram({"title": title, "model": unflatten(diagram)})
    except Exception as exc:
        logger.warning("Re-sync: a diagram could not be read (%s)", type(exc).__name__)
        raise ConversionError("The diagram to re-sync could not be read.") from exc
    return regenerated_schema(model)


def forward_migration(base: dict, merged: dict, title: str) -> Migration:
    """What changes in a SQLite database generated from ``base`` when it is regenerated from ``merged``."""
    return migration_between(_sqlite_schema(base, title), _sqlite_schema(merged, title))


def merge_recovery(base_diagram: dict, ours_diagram: dict, theirs_diagram: dict, title: str):
    """Merged diagram, the source's changes, conflicts, unchanged flag, origins and migration, for a source already
    read: ``theirs_diagram`` is its recovery, ``title`` names the model the migration is computed for."""
    base, ours, theirs = flatten(base_diagram), flatten(ours_diagram), flatten(theirs_diagram)
    changes = source_changes(base, theirs)
    origins = element_origins(base, ours)
    if not changes:  # nothing changed in the source: the user's diagram is the answer
        return ours_diagram, changes, [], True, origins, Migration()
    merged, conflicts = merge_class_diagrams(base, ours, theirs)
    if conflicts:
        logger.warning("Re-sync: %d element(s) changed on both sides; the user's version is kept", len(conflicts))
    return unflatten(merged), changes, conflicts, False, origins, forward_migration(base, merged, title)


def resync_class_diagram(request: DbResyncRequest):
    """Merged diagram, deviations of the new read, its trace, the source's changes, conflicts, unchanged flag, origins,
    migration, the new recovery (the next base) and the two component diagrams of the source (``pipelineDiagram``,
    ``componentDiagram``)."""
    result = recover(request)
    theirs_model, warnings, trace = import_outputs(result)
    components = import_views(result, request)
    theirs_diagram = {**class_buml_to_json(theirs_model), "type": "ClassDiagram"}
    merged, changes, conflicts, unchanged, origins, migration = merge_recovery(
        request.base, request.ours, theirs_diagram, theirs_model.name)
    return merged, warnings, trace, changes, conflicts, unchanged, origins, migration, theirs_diagram, components
