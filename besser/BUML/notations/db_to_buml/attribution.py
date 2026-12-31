"""Who owns each difference between a source schema and the schema regenerated from its model.

A round trip loses things. This module says, for each loss, *which part of BESSER* lost it, from three values
read side by side: the **source** value, the value the **class model** holds, and the **regenerated** value.

* ``importer``: the model lacks it, though the metamodel has a place to hold it;
* ``metamodel``: the model has no place to store it;
* ``generator``: the model holds it, but the generated schema does not;
* ``cosmetic``: the two sides mean the same (``INT`` and ``INTEGER``, a constraint name, the key SQLite numbers
  itself). It is no loss, so it is listed apart and never counted.

The statuses of View A and the feature x part matrix are derived from these findings and from nothing else
(:mod:`~besser.BUML.notations.db_to_buml.features`): a part is ``requires update`` when a finding is its own.

Only :func:`attribute` reads the schema; :func:`classify` is the rule alone, so a generator that is observed some
other way (the files of a code generator) is attributed by the same rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from besser.BUML.metamodel.structural import DomainModel, Enumeration
from besser.BUML.notations.db_to_buml.fidelity import Difference, check_fidelity
from besser.BUML.notations.db_to_buml.mapping import Deviation, DeviationKind, element_id
from besser.BUML.notations.db_to_buml.snapshot import ColumnInfo, SchemaSnapshot, TableInfo

__all__ = ["IMPORTER", "METAMODEL", "GENERATOR", "COSMETIC", "OWNERS", "NOT_HELD", "Verdict", "Finding", "Carry",
           "Observation", "Attribution", "classify", "attribute"]

IMPORTER, METAMODEL, GENERATOR, COSMETIC = "importer", "metamodel", "generator", "cosmetic"
OWNERS = (IMPORTER, METAMODEL, GENERATOR, COSMETIC)
#: What a value column shows when the model, or the regenerated schema, has nothing there.
NOT_HELD = "—"

# What each owner means, for the reason of a finding.
_MEANING = {
    GENERATOR: "generator: the model holds it, but the generated output does not.",
    IMPORTER: "importer: the model lacks it, though the metamodel could hold it.",
    METAMODEL: "metamodel: the model has no place to store it.",
    COSMETIC: "cosmetic: equal in meaning, no loss.",
}

# The aspects of a schema the findings name. The first seven are the vendor features of
# :data:`~besser.BUML.notations.db_to_buml.features.FEATURES`.
TYPE, DEFAULT, COMMENT, NULLABLE, UNIQUE, INDEX, FK_ACTION, KEY, NAME, CONSTRAINT_NAME, FK, OTHER = (
    "TYPE", "DEFAULT", "COMMENT", "NULLABLE", "UNIQUE", "INDEX", "FK_ACTION", "KEY", "NAME", "CONSTRAINT_NAME", "FK",
    "OTHER")
AUTO_INCREMENT, ENUM, UNSIGNED, CHECK, VIEW, TRIGGER, PROCEDURE = (
    "AUTO_INCREMENT", "ENUM", "UNSIGNED", "CHECK", "VIEW", "TRIGGER", "PROCEDURE")

# The aspects the metamodel has a place for (Property.default_value, Metadata.description, an OCL constraint). The
# model lacking one of these is the importer's. The importer also owns a statement it did not read.
_METAMODEL_HOLDS = frozenset({DEFAULT, COMMENT, CHECK, OTHER})

_ASPECT_OF_KIND = {
    DeviationKind.DEFAULT: DEFAULT, DeviationKind.COMMENT: COMMENT, DeviationKind.CHECK: CHECK,
    DeviationKind.UNIQUE: UNIQUE, DeviationKind.INDEX: INDEX, DeviationKind.FK_ACTION: FK_ACTION,
    DeviationKind.VIEW: VIEW, DeviationKind.COMPOSITE_KEY: KEY, DeviationKind.NO_PRIMARY_KEY: KEY,
    DeviationKind.FK_SKIPPED: FK, DeviationKind.FK_TARGET: FK, DeviationKind.RENAMED: NAME,
    DeviationKind.GENERATED_NAME: NAME, DeviationKind.NULLABLE_LOST: NULLABLE,
}
_ASPECT_OF_DIFFERENCE = {
    "type_changed": TYPE, "type_spelling": TYPE, "autoincrement_changed": AUTO_INCREMENT, "default_changed": DEFAULT,
    "comment_changed": COMMENT, "nullable_changed": NULLABLE, "check_missing": CHECK, "unique_missing": UNIQUE,
    "index_missing": INDEX, "fk_action_changed": FK_ACTION, "view_missing": VIEW, "primary_key_changed": KEY,
}
# What the metamodel lacks, in a sentence, for each aspect the model cannot hold.
_NO_PLACE = {
    TYPE: "A B-UML type has no length, precision or width.",
    UNSIGNED: "A B-UML integer has no sign range.",
    UNIQUE: "A class holds one key.",
    INDEX: "B-UML has no index.",
    FK_ACTION: "An association end has no ON DELETE / ON UPDATE action.",
    KEY: "A class has one id attribute.",
    FK: "A foreign key to a column that is no key is not an association.",
    VIEW: "B-UML has no view.",
    TRIGGER: "B-UML has no trigger.",
    PROCEDURE: "B-UML has no stored procedure.",
    NULLABLE: "A unique attribute is mandatory.",
    NAME: "A B-UML name is an identifier.",
}


@dataclass(frozen=True)
class Verdict:
    """Which part owns a difference, and why."""
    owner: str
    reason: str


def classify(*, holds: bool, can_hold: bool, cosmetic: bool, note: str = "") -> Verdict:
    """The owner of a difference.

    Args:
        holds: Whether the model holds the source value.
        can_hold: Whether the metamodel has a place for it (what ``importer`` and ``metamodel`` tell apart).
        cosmetic: Whether the regenerated value means the same as the source one.
        note: What is specific to this difference, appended to the reason.
    """
    if cosmetic:
        owner = COSMETIC
    elif holds:
        owner = GENERATOR
    elif can_hold:
        owner = IMPORTER
    else:
        owner = METAMODEL
    return Verdict(owner, f"{_MEANING[owner]} {note}".strip())


@dataclass(frozen=True)
class Finding:
    """One thing of the source, followed through the model and the regenerated schema.

    Attributes:
        object: The item, as in :attr:`SourceRef.object` (``book.price``, ``loan.fk(book_id)``).
        aspect: What of it: a vendor feature (``AUTO_INCREMENT``, ``ENUM``, ``UNSIGNED``, ``CHECK``, ``VIEW``,
            ``TRIGGER``, ``PROCEDURE``) or another aspect (``TYPE``, ``DEFAULT``, ``INDEX``, ...).
        source_value: The value in the source.
        model_value: The value the class model holds (``—`` when none).
        regenerated_value: The value in the regenerated schema (``—`` when none).
        owner: ``importer``, ``metamodel``, ``generator`` or ``cosmetic``.
        reason: Why that owner.
        generator: For a ``generator`` finding, the generator whose output was read (``sql``); else None.
        evidence: Where it was observed.
    """
    object: str
    aspect: str
    source_value: str
    model_value: str
    regenerated_value: str
    owner: str
    reason: str
    generator: Optional[str] = None
    evidence: str = ""


@dataclass(frozen=True)
class Carry:
    """An item of the source that survived a generator: the model held it and the output shows it."""
    object: str
    aspect: str
    generator: str
    evidence: str


@dataclass(frozen=True)
class Observation:
    """What was read of one generator's output.

    Attributes:
        generator: The generator id.
        probed: The aspects the observation can tell (an aspect not in it was not looked at: ``untested``).
        carries: The items that survived. Its losses are findings of the :class:`Attribution`.
        evidence: How the output was read.
        uses: The generators whose output this one includes (it writes none of the files they write): their files are
            read, and their findings made, under their own id.
    """
    generator: str
    probed: frozenset
    carries: Tuple[Carry, ...]
    evidence: str
    uses: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Attribution:
    """The findings of a round trip: the losses, and the cosmetic differences, which are no loss.

    ``findings`` holds every owner's, a generator's included (``Finding.generator``); ``observations`` says, for each
    generator whose output was read, what it looked at and what survived.
    """
    findings: Tuple[Finding, ...]
    cosmetic: Tuple[Finding, ...]
    observations: Tuple[Observation, ...] = ()

    def owned_by(self, owner: str) -> Tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.owner == owner)

    def aspects_of(self, owner: str) -> Tuple[str, ...]:
        """The aspects ``owner`` owns a loss of, in order of first appearance."""
        return tuple(dict.fromkeys(finding.aspect for finding in self.owned_by(owner)))

    def observed(self, generator: str) -> Optional[Observation]:
        return next((observation for observation in self.observations if observation.generator == generator), None)

    def with_observation(self, observation: Observation, findings: Sequence[Finding]) -> "Attribution":
        """This attribution plus what was read of another generator's output."""
        return Attribution((*self.findings, *findings), self.cosmetic, (*self.observations, observation))


# --- reading the model -------------------------------------------------------------------------------------------

class _Model:
    """The class model, by the ids the mapping gives its elements."""

    def __init__(self, snapshot: SchemaSnapshot, model: DomainModel):
        self.columns: Dict[str, Tuple[TableInfo, ColumnInfo]] = {
            column.source.object: (table, column) for table in snapshot.tables for column in table.columns}
        self.tables: Dict[str, TableInfo] = {table.name: table for table in snapshot.tables}
        self.checks = {check.source.object: check for table in snapshot.tables for check in table.checks}
        self.uniques = {unique.source.object: unique for table in snapshot.tables
                        for unique in table.unique_constraints}
        self.indexes = {index.source.object: index for table in snapshot.tables for index in table.indexes}
        self.foreign_keys = {fk.source.object: fk for table in snapshot.tables for fk in table.foreign_keys}
        self.properties = {prop.id: prop for cls in model.get_classes() for prop in cls.attributes if prop.id}
        self.classes = {cls.id: cls for cls in model.get_classes() if cls.id}

    def property(self, table: TableInfo, column: ColumnInfo):
        return self.properties.get(element_id("column", table.name, column.name))

    def class_of(self, table: str):
        return self.classes.get(element_id("table", table))


def _enumeration_text(enumeration: Enumeration) -> str:
    return f"{enumeration.name}({', '.join(literal.name for literal in enumeration.literals)})"


def _shown(value: Optional[str]) -> str:
    return value if value else NOT_HELD


def _regenerated_text(differences: Sequence[Difference], obj: str) -> str:
    """What the regenerated schema shows for ``obj``: the differences of that item, else of the deviation."""
    own = [difference for difference in differences if difference.object == obj] or list(differences)
    values = dict.fromkeys(difference.regenerated_value for difference in own if difference.regenerated_value)
    return "; ".join(values) or NOT_HELD


# --- one finding per deviation, one per difference no deviation explains ------------------------------------------

@dataclass(frozen=True)
class _Fact:
    """What a deviation or a difference is about, before its owner is decided."""
    aspect: str
    source_value: str
    model_value: str
    holds: bool
    can_hold: bool
    note: str = ""


def _column_fact(known: _Model, deviation: Deviation) -> Optional[_Fact]:
    found = known.columns.get(deviation.source.object)
    if found is None:
        return None
    table, column = found
    prop = known.property(table, column)
    kind = deviation.kind
    if kind in (DeviationKind.TYPE_DETAIL, DeviationKind.TYPE_FALLBACK):
        if "UNSIGNED" in column.type.upper():
            aspect, note = UNSIGNED, _NO_PLACE[UNSIGNED]
        elif column.enum_values:
            aspect, note = ENUM, "The model holds the enumeration; the generator writes the column as a plain string."
        else:
            aspect = TYPE
            note = ("B-UML has no such type, so the value is kept as a string." if kind == DeviationKind.TYPE_FALLBACK
                    else _NO_PLACE[TYPE])
        enum_type = prop is not None and isinstance(prop.type, Enumeration)
        model = (_enumeration_text(prop.type) if enum_type else prop.type.name if prop is not None
                 else "association end")
        return _Fact(aspect, column.type, model, holds=aspect == ENUM and enum_type, can_hold=False, note=note)
    if kind == DeviationKind.DEFAULT:
        held = prop is not None and prop.default_value is not None
        note = ("Property.default_value holds it." if prop is not None
                else "A foreign key column is an association end, which holds no default.")
        return _Fact(DEFAULT, column.default or "", str(prop.default_value) if held else NOT_HELD, holds=held,
                     can_hold=prop is not None, note=note)
    if kind == DeviationKind.COMMENT:
        description = prop.metadata.description if prop is not None and prop.metadata else None
        return _Fact(COMMENT, column.comment or "", _shown(description), holds=bool(description), can_hold=True,
                     note="Metadata.description holds it; the generators write no comments.")
    if kind == DeviationKind.NULLABLE_LOST:
        return _Fact(NULLABLE, "NULL", "mandatory", holds=False, can_hold=False, note=_NO_PLACE[NULLABLE])
    if kind == DeviationKind.RENAMED:
        return _Fact(NAME, column.name, prop.name if prop is not None else NOT_HELD, holds=False, can_hold=False,
                     note=_NO_PLACE[NAME])
    return None


def _statement_aspect(text: str) -> str:
    from besser.BUML.notations.db_to_buml.features import _statement_kind  # the one reading of a CREATE statement
    return _statement_kind(text) or OTHER


def _deviation_fact(known: _Model, deviation: Deviation) -> _Fact:
    kind, obj = deviation.kind, deviation.source.object
    fact = _column_fact(known, deviation)
    if fact is not None:
        return fact
    if kind == DeviationKind.CHECK:
        check = known.checks.get(obj)
        return _Fact(CHECK, check.sqltext if check else obj, NOT_HELD, holds=False, can_hold=True,
                     note="An OCL constraint could hold it; the translator reads simple comparisons only.")
    if kind == DeviationKind.UNIQUE:
        unique = known.uniques.get(obj)
        return _Fact(UNIQUE, f"UNIQUE ({', '.join(unique.columns)})" if unique else obj, NOT_HELD, False, False,
                     _NO_PLACE[UNIQUE])
    if kind == DeviationKind.INDEX:
        index = known.indexes.get(obj)
        return _Fact(INDEX, f"INDEX ({', '.join(index.columns)})" if index else obj, NOT_HELD, False, False,
                     _NO_PLACE[INDEX])
    if kind == DeviationKind.FK_ACTION:
        fk = known.foreign_keys.get(obj)
        actions = " ".join(f"ON {verb} {action}" for verb, action in (("DELETE", fk.on_delete), ("UPDATE", fk.on_update))
                           if action and action.upper() not in ("NO ACTION", "RESTRICT")) if fk else obj
        return _Fact(FK_ACTION, actions, NOT_HELD, False, False, _NO_PLACE[FK_ACTION])
    if kind == DeviationKind.VIEW:
        return _Fact(VIEW, obj, NOT_HELD, False, False, _NO_PLACE[VIEW])
    if kind == DeviationKind.NOT_READ:
        aspect = _statement_aspect(obj)
        return _Fact(aspect, obj, NOT_HELD, False, aspect in _METAMODEL_HOLDS,
                     _NO_PLACE.get(aspect, "The importer does not read this statement."))
    if kind in (DeviationKind.COMPOSITE_KEY, DeviationKind.NO_PRIMARY_KEY):
        table = known.tables.get(obj)
        key = f"PRIMARY KEY ({', '.join(table.primary_key)})" if table and table.primary_key else "no primary key"
        return _Fact(KEY, key, NOT_HELD, False, False, _NO_PLACE[KEY])
    if kind in (DeviationKind.FK_SKIPPED, DeviationKind.FK_TARGET):
        return _Fact(FK, obj, NOT_HELD, False, False, _NO_PLACE[FK])
    if kind == DeviationKind.GENERATED_NAME:
        return _Fact(NAME, obj, "association", holds=True, can_hold=True,
                     note="The model holds the association; the generator names its columns after the ends.")
    if kind == DeviationKind.COMMENT:  # a table comment
        cls = known.class_of(obj)
        description = cls.metadata.description if cls is not None and cls.metadata else None
        table = known.tables.get(obj)
        return _Fact(COMMENT, (table.comment if table else "") or "", _shown(description), bool(description), True,
                     "Metadata.description holds it; the generators write no comments.")
    return _Fact(_ASPECT_OF_KIND.get(kind, OTHER), obj, NOT_HELD, False, True, deviation.detail)


def _finding(fact: _Fact, obj: str, regenerated: str, verdict: Verdict, evidence: str) -> Finding:
    return Finding(obj, fact.aspect, fact.source_value or NOT_HELD, fact.model_value, regenerated, verdict.owner,
                   verdict.reason, "sql" if verdict.owner == GENERATOR else None, evidence)


_EVIDENCE = "check_fidelity(source, regenerated): SQLGenerator output, read back as a schema"


def _difference_fact(known: _Model, difference: Difference) -> _Fact:
    """A difference no deviation explains: what it is about, so its owner can be told."""
    aspect = _ASPECT_OF_DIFFERENCE.get(difference.kind) or (
        NAME if difference.kind.endswith("name_changed") else OTHER)
    if difference.kind == "autoincrement_changed":
        found = known.columns.get(difference.object)
        prop = known.property(*found) if found else None
        is_id = prop is not None and prop.is_id
        return _Fact(AUTO_INCREMENT, difference.source_value, "id attribute" if is_id else NOT_HELD, holds=is_id,
                     can_hold=False, note="B-UML has no auto-numbering besides an id attribute.")
    return _Fact(aspect, difference.source_value, NOT_HELD, holds=False, can_hold=True,
                 note=f"No deviation records it ({difference.detail}).")


_COSMETIC_NOTE = {
    "autoincrement_changed": ("SQLite numbers an INTEGER primary key itself (a rowid alias): an insert without an "
                              "id still gets the next one."),
    "type_spelling": "The same type, spelled differently.",
}


def _cosmetic_finding(difference: Difference, model_value: str) -> Finding:
    aspect = _ASPECT_OF_DIFFERENCE.get(difference.kind) or CONSTRAINT_NAME
    note = _COSMETIC_NOTE.get(difference.kind, "The constraint is named differently; it is the same constraint.")
    verdict = classify(holds=True, can_hold=True, cosmetic=True, note=note)
    return Finding(difference.object, aspect, difference.source_value or NOT_HELD, model_value,
                   difference.regenerated_value or NOT_HELD, verdict.owner, verdict.reason, None, _EVIDENCE)


def attribute(snapshot: SchemaSnapshot, model: DomainModel, deviations: Sequence[Deviation],
              regenerated: SchemaSnapshot) -> Attribution:
    """The findings of the round trip ``snapshot`` -> ``model`` -> ``regenerated``.

    ``regenerated`` is the schema read back from what the SQL generator wrote for ``model``. Each deviation of the
    recovery becomes a finding (a deviation the regenerated schema shows no sign of, and that the model holds, was
    regenerated: no finding); each difference no deviation explains is cosmetic or, when it is not, the finding of
    whoever should have recorded it.
    """
    known = _Model(snapshot, model)
    differences = check_fidelity(snapshot, regenerated, deviations)
    explained: Dict[int, List[Difference]] = {}
    for difference in differences:
        if difference.deviation is not None:
            explained.setdefault(id(difference.deviation), []).append(difference)
    findings: List[Finding] = []
    cosmetic: List[Finding] = []
    for deviation in deviations:
        fact = _deviation_fact(known, deviation)
        observed = explained.get(id(deviation), [])
        if fact.holds and not observed and deviation.kind != DeviationKind.GENERATED_NAME:
            continue  # the model holds it and the regenerated schema shows it: nothing was lost
        verdict = classify(holds=fact.holds, can_hold=fact.can_hold or fact.aspect in _METAMODEL_HOLDS, cosmetic=False,
                           note=fact.note)
        findings.append(_finding(fact, deviation.source.object, _regenerated_text(observed, deviation.source.object), verdict, _EVIDENCE))
    for difference in differences:
        if difference.deviation is not None:
            continue
        if difference.cosmetic:
            found = known.columns.get(difference.object)
            prop = known.property(*found) if found else None
            cosmetic.append(_cosmetic_finding(difference, "id attribute" if prop is not None and prop.is_id
                                              else NOT_HELD))
            continue
        fact = _difference_fact(known, difference)
        verdict = classify(holds=fact.holds, can_hold=fact.can_hold, cosmetic=False, note=fact.note)
        findings.append(_finding(fact, difference.object, difference.regenerated_value or NOT_HELD, verdict,
                                 _EVIDENCE))
    return Attribution(tuple(findings), tuple(cosmetic), (_sql_observation(snapshot, findings),))


def _sql_observation(snapshot: SchemaSnapshot, findings: Sequence[Finding]) -> Observation:
    """The SQL generator's output was read back whole, so every aspect was looked at and every item of a feature the
    model holds that no finding names survived."""
    from besser.BUML.notations.db_to_buml.features import FEATURES, feature_items  # the one list of the items
    lost = {(finding.object, finding.aspect) for finding in findings}
    carries = tuple(Carry(obj, feature, "sql", f"{_EVIDENCE}: {obj} {feature} kept")
                    for feature, objects in feature_items(snapshot).items() for obj in objects
                    if (obj, feature) not in lost)
    return Observation("sql", frozenset(FEATURES), carries, _EVIDENCE)
