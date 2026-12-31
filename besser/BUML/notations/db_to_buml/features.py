"""The vendor features of a schema, and which part of the pipeline can carry each one.

A *feature* is a construct of a SQL schema that B-UML or a generator may or may not hold: ``AUTO_INCREMENT``,
``ENUM``, ``UNSIGNED``, ``CHECK``, views, triggers, procedures. The component diagrams show them as the
``vendor_features`` of the imported database.

What each part of the pipeline does with them is **observed, not declared** (:func:`assess`). A part is
``compatible`` only when every item of every feature the source holds survives through it, which a round trip shows:
the source, the class model and what the part wrote are read side by side (:mod:`~besser.BUML.notations.db_to_buml.attribution`).

A part is judged on what **reached it**. An item the importer or the metamodel lost never got to the later parts: it
is a loss of the part that dropped it (listed once, in that part's box), and the later parts are not charged with
it. They list it as ``not_reached``. A generator is judged on the files it writes itself; one that only includes
other generators (the REST API, the backend, the web application) is not charged with their files and says which it
``uses``.

* ``requires update``: a finding is the part's own (the importer's, the metamodel's, the generator that writes the
  file), or, for the traceability and the editor flow, an item that reached them and was not carried;
* ``untested``: the part's own output was not read for a feature that reached it, so nothing proves it;
* ``compatible``: every item that reached the part was read and survived.

The matrix (feature x part) and the status of a part come from the same cells.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from besser.BUML.metamodel.traceability import TraceModel
from besser.BUML.notations.db_to_buml.attribution import (
    GENERATOR, IMPORTER, METAMODEL, NOT_HELD, Attribution, Finding,
)
from besser.BUML.notations.db_to_buml.snapshot import SchemaSnapshot

__all__ = ["FEATURES", "AUTO_INCREMENT", "ENUM", "UNSIGNED", "CHECK", "VIEW", "TRIGGER", "PROCEDURE", "COMPATIBLE",
           "REQUIRES_UPDATE", "UNTESTED", "NOT_REACHED", "INCLUDES", "IMPORTER_PART", "MODEL_PART", "TRACE_PART", "EDITOR_PART", "Cell", "Part",
           "Assessment", "EditorEvidence", "schema_features", "count_routines", "feature_items", "assess"]

AUTO_INCREMENT, ENUM, UNSIGNED, CHECK = "AUTO_INCREMENT", "ENUM", "UNSIGNED", "CHECK"
VIEW, TRIGGER, PROCEDURE = "VIEW", "TRIGGER", "PROCEDURE"
#: Every feature, in the order the diagrams list them.
FEATURES: Tuple[str, ...] = (AUTO_INCREMENT, ENUM, UNSIGNED, CHECK, VIEW, TRIGGER, PROCEDURE)

COMPATIBLE, REQUIRES_UPDATE, UNTESTED = "compatible", "requires update", "untested"
#: The cell of a feature none of whose items reached the part: a loss of an earlier part, not a status of this one.
NOT_REACHED = "not reached"
INCLUDES = "includes others"  # a generator that runs others: what they write is judged in their own boxes
COMPOSITE_REASON = "its own files are not read; the files of the generators it includes are judged in their own boxes"
#: The keys of the parts that are not a generator (a generator is keyed by its registry id).
IMPORTER_PART, MODEL_PART, TRACE_PART, EDITOR_PART = "importer", "class-model", "traceability", "editor-flow"

# A routine (procedure or function) and a trigger are told apart by the keyword that opens the statement.
_ROUTINE_WORDS = ("PROCEDURE", "FUNCTION")
_CREATE_WORDS = {"CREATE", "OR", "REPLACE", "DEFINER", "TEMPORARY", "UNIQUE"}


def _statement_kind(text: str) -> Optional[str]:
    """``TRIGGER`` or ``PROCEDURE`` when ``text`` opens a ``CREATE TRIGGER`` / ``CREATE PROCEDURE|FUNCTION``."""
    for word in text.upper().replace("=", " ").split():
        if word == "TRIGGER":
            return TRIGGER
        if word in _ROUTINE_WORDS:
            return PROCEDURE
        if word not in _CREATE_WORDS and not word.startswith(("DEFINER", "`", "'")) and "@" not in word:
            return None
    return None


def count_routines(snapshot: SchemaSnapshot) -> Dict[str, int]:
    """How many triggers and procedures the dump holds. Only the unread statements say: a live read asks the
    database for tables and views only, so it reports none."""
    kinds = Counter(_statement_kind(reference.object) for reference in snapshot.unread)
    return {TRIGGER: kinds[TRIGGER], PROCEDURE: kinds[PROCEDURE]}


def schema_features(snapshot: SchemaSnapshot) -> Tuple[str, ...]:
    """The features ``snapshot`` holds, in :data:`FEATURES` order."""
    columns = [column for table in snapshot.tables for column in table.columns]
    routines = count_routines(snapshot)
    found = {
        AUTO_INCREMENT: any(column.autoincrement for column in columns),
        ENUM: any(column.enum_values for column in columns),
        UNSIGNED: any("UNSIGNED" in column.type.upper() for column in columns),
        CHECK: any(table.checks for table in snapshot.tables),
        VIEW: bool(snapshot.views),
        TRIGGER: routines[TRIGGER] > 0,
        PROCEDURE: routines[PROCEDURE] > 0,
    }
    return tuple(feature for feature in FEATURES if found[feature])


def feature_items(snapshot: SchemaSnapshot) -> Dict[str, Tuple[str, ...]]:
    """For each feature, the source items that hold it, named as :attr:`SourceRef.object` names them."""
    columns = [(column.source.object, column) for table in snapshot.tables for column in table.columns]
    statements: Dict[str, List[str]] = {TRIGGER: [], PROCEDURE: []}
    for reference in snapshot.unread:
        kind = _statement_kind(reference.object)
        if kind is not None:
            statements[kind].append(reference.object)
    return {
        AUTO_INCREMENT: tuple(name for name, column in columns if column.autoincrement),
        ENUM: tuple(name for name, column in columns if column.enum_values),
        UNSIGNED: tuple(name for name, column in columns if "UNSIGNED" in column.type.upper()),
        CHECK: tuple(check.source.object for table in snapshot.tables for check in table.checks),
        VIEW: tuple(view.object for view in snapshot.views),
        TRIGGER: tuple(statements[TRIGGER]),
        PROCEDURE: tuple(statements[PROCEDURE]),
    }


# --- what each part does with each feature --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """A part's status for one feature, with the reason."""
    status: str
    reason: str


@dataclass(frozen=True)
class Part:
    """A part of the pipeline: its status, why, and the features and other aspects it owns a loss of.

    ``cells`` has one entry per feature the source holds. ``requires`` are the aspects the part owns a loss of;
    ``not_reached`` the features some item of which never reached it (lost earlier, so not judged here); ``uses`` the
    generators whose files it includes and does not judge.
    """
    key: str
    status: str
    reason: str
    requires: Tuple[str, ...]
    cells: Dict[str, Cell]
    not_reached: Tuple[str, ...] = ()
    uses: Tuple[str, ...] = ()


@dataclass(frozen=True)
class EditorEvidence:
    """What the editor's import flow carries and the test that pins it."""
    carries: frozenset
    evidence: str


@dataclass(frozen=True)
class Assessment:
    """Every part of the pipeline assessed, and what the import lost, changed or left unproven.

    ``lost_features`` and ``transformed_features`` are what the importer and the metamodel dropped or changed, as
    ``ASPECT xN`` (a view, trigger or procedure the importer does not read is a skipped construct, not listed here);
    ``untested_features`` are the features some part's own output was not read for.
    """
    features: Tuple[str, ...]
    parts: Dict[str, Part]
    lost_features: Tuple[str, ...]
    transformed_features: Tuple[str, ...]
    untested_features: Tuple[str, ...]

    def status(self, key: str) -> str:
        return self.parts[key].status

    def matrix(self) -> List[Tuple[str, Dict[str, str]]]:
        """``(feature, {part key: status})`` for each feature the source holds."""
        return [(feature, {key: part.cells[feature].status for key, part in self.parts.items()})
                for feature in self.features]


_NOT_PROJECTED = (VIEW, TRIGGER, PROCEDURE)  # constructs the importer does not read: skipped, not lost


def _line(finding: Finding) -> str:
    return (f"{finding.object} {finding.aspect}: source {finding.source_value} -> model {finding.model_value} "
            f"-> output {finding.regenerated_value}")


def _counted(aspects: Sequence[str]) -> Tuple[str, ...]:
    counts = Counter(aspects)
    order = [aspect for aspect in (*FEATURES, *sorted(set(aspects) - set(FEATURES))) if aspect in counts]
    return tuple(f"{aspect} x{counts[aspect]}" for aspect in order)


def _ordered(aspects: Sequence[str]) -> Tuple[str, ...]:
    return tuple(aspect for aspect in (*FEATURES, *sorted(set(aspects) - set(FEATURES))) if aspect in set(aspects))


def _cell(feature: str, items: Sequence[str], arrive: Sequence[str], own: Sequence[str], known: bool,
          unknown_reason: str) -> Cell:
    """The status of a part for ``feature``: ``own`` are the lines of the losses that are the part's, ``arrive`` the
    items that reached it, ``known`` whether its output was read for the feature. A part is judged on the items that
    reached it; the others are an earlier part's loss."""
    total = len(items)
    if own:
        return Cell(REQUIRES_UPDATE, f"{len(own)} of the {len(arrive)} that reached it lost here: {own[0]}")
    if not arrive:
        return Cell(NOT_REACHED, f"none of the {total} item(s) reached it: lost before it (importer or metamodel)")
    if not known:
        return Cell(UNTESTED, unknown_reason)
    if len(arrive) < total:
        return Cell(COMPATIBLE, f"all {len(arrive)} item(s) that reached it survived; {total - len(arrive)} were lost "
                                f"before it")
    return Cell(COMPATIBLE, f"all {total} item(s) survived")


def _roll_up(key: str, cells: Dict[str, Cell], own: Sequence[Finding], aspects: Sequence[str], silent_reason: str,
             waiting: Sequence[str] = (), uses: Sequence[str] = ()) -> Part:
    """A part's status from its own findings and the cells of the features that reached it: ``requires update`` if it
    owns any loss (any aspect), else ``includes others`` for a part that runs other generators, else ``untested`` if
    some cell is, or if nothing reached it, else ``compatible``.
    ``waiting`` are the features some item of which never reached it."""
    requires, not_reached, uses = _ordered(aspects), tuple(waiting), tuple(uses)
    if own:
        counts = ", ".join(_counted([finding.aspect for finding in own]))
        return Part(key, REQUIRES_UPDATE, f"{len(own)} loss(es) are its own: {counts}. e.g. {_line(own[0])}", requires,
                    cells, not_reached, uses)
    judged = [feature for feature, cell in cells.items() if cell.status != NOT_REACHED]
    untested = [feature for feature in judged if cells[feature].status == UNTESTED]
    if uses and any(cells[feature].status == INCLUDES for feature in judged):
        return Part(key, INCLUDES, COMPOSITE_REASON, requires, cells, not_reached, uses)
    if untested:
        return Part(key, UNTESTED, f"{', '.join(untested)} not proven: {cells[untested[0]].reason}", requires, cells,
                    not_reached, uses)
    if cells and not judged:
        return Part(key, UNTESTED, "nothing to judge: no feature of the source reached it", requires, cells,
                    not_reached, uses)
    reason = f"{silent_reason}; judged on {', '.join(judged)}" if not_reached else silent_reason
    return Part(key, COMPATIBLE, reason, requires, cells, not_reached, uses)


def assess(snapshot: SchemaSnapshot, attribution: Attribution, generators: Sequence[str],
           trace: Optional[TraceModel] = None, editor: Optional[EditorEvidence] = None) -> Assessment:
    """Every part of the pipeline, assessed from the attribution of the round trip and nothing else.

    A part is ``requires update`` when a finding is its own (importer: ``importer``; class model: ``metamodel``; a
    generator: ``generator`` with its id). It is ``untested`` for a feature that reached it and that its output was
    not read for; an item lost before it is not its status (``not_reached``). The traceability and the editor flow own
    no finding: for an item that reached them they are judged by the trace and by ``editor``.
    """
    items = feature_items(snapshot)
    found = tuple(feature for feature in FEATURES if items[feature])
    by_owner = {owner: [f for f in attribution.findings if f.owner == owner] for owner in (IMPORTER, METAMODEL)}
    lost_early = {(f.object, f.aspect) for owner in by_owner.values() for f in owner}
    lost_by_importer = {(f.object, f.aspect) for f in by_owner[IMPORTER]}
    reaching_model = {feature: [item for item in items[feature] if (item, feature) not in lost_by_importer]
                      for feature in found}
    reaching = {feature: [item for item in items[feature] if (item, feature) not in lost_early] for feature in found}

    def own_lines(findings: Sequence[Finding], feature: str) -> List[str]:
        return [_line(f) for f in findings if f.aspect == feature]

    parts: Dict[str, Part] = {}

    def from_findings(key: str, findings: Sequence[Finding], arrive: Dict[str, List[str]], known, silent: str,
                      unknown=lambda feature: f"its output was not read for {feature}", uses=()) -> Part:
        cells = {feature: _cell(feature, items[feature], arrive[feature], own_lines(findings, feature),
                                known(feature), unknown(feature)) for feature in found}
        if uses:  # it proves no feature itself: what it includes is judged where that is written
            cells = {feature: Cell(INCLUDES, COMPOSITE_REASON) if cell.status == UNTESTED else cell
                     for feature, cell in cells.items()}
        waiting = [feature for feature in found if len(arrive[feature]) < len(items[feature])]
        return _roll_up(key, cells, findings, [f.aspect for f in findings], silent, waiting, uses)

    parts[IMPORTER_PART] = from_findings(
        IMPORTER_PART, by_owner[IMPORTER], {feature: list(items[feature]) for feature in found}, lambda _f: True,
        "the importer dropped nothing it could hold")
    parts[MODEL_PART] = from_findings(
        MODEL_PART, by_owner[METAMODEL], reaching_model, lambda _f: True,
        "the metamodel held everything that reached it")

    linked = frozenset(link.source.name for link in trace.trace_links) if trace is not None else frozenset()
    untraced = [Finding(item, feature, item, "no trace link", NOT_HELD, IMPORTER, "", None, "the recovery trace")
                for feature in found for item in reaching[feature] if trace is not None and item not in linked]
    parts[TRACE_PART] = from_findings(
        TRACE_PART, untraced, reaching, lambda _f: trace is not None,
        "every item that reached the model is linked to it")
    if trace is None:
        parts[TRACE_PART] = Part(TRACE_PART, UNTESTED, "no trace was built for this import", (),
                                 {feature: Cell(UNTESTED, "no trace was built") for feature in found})

    if editor is not None:
        unserved = [Finding(item, feature, item, "not in the editor JSON", NOT_HELD, IMPORTER, "", None, editor.evidence)
                    for feature in found if feature not in editor.carries for item in reaching[feature]]
        parts[EDITOR_PART] = from_findings(
            EDITOR_PART, unserved, reaching, lambda _f: True,
            "the editor's JSON carries every feature that reached the model")

    for generator in generators:
        observation = attribution.observed(generator)
        own = [f for f in attribution.findings if f.owner == GENERATOR and f.generator == generator]
        uses = observation.uses if observation is not None else ()
        part = from_findings(
            generator, own, reaching, lambda feature, o=observation: o is not None and feature in o.probed,
            "the output was read and nothing the model holds was lost",
            uses=uses)
        if observation is None:
            part = Part(generator, UNTESTED, "its output was not read for this import", part.requires,
                        {feature: Cell(UNTESTED, "its output was not read") for feature in found})
        parts[generator] = part

    return Assessment(
        features=found, parts=parts,
        lost_features=_counted([f.aspect for f in attribution.findings if f.owner in (IMPORTER, METAMODEL)
                                and f.model_value == NOT_HELD and f.aspect not in _NOT_PROJECTED]),
        transformed_features=_counted([f.aspect for f in attribution.findings if f.owner in (IMPORTER, METAMODEL)
                                       and f.model_value != NOT_HELD]),
        untested_features=tuple(feature for feature in found if any(
            part.cells[feature].status == UNTESTED for key, part in parts.items()
            if key != IMPORTER_PART and not part.uses)))
