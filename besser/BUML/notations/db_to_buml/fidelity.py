"""Check that every difference between a source schema and the schema regenerated from its model is a deviation.

The rule of the reverse engineering: what is not listed as a :class:`~.mapping.Deviation` is identical in the
regenerated schema. :func:`check_fidelity` compares two snapshots (the source and the one read back from
the regenerated database) and pairs each difference with the deviation that explains it. A difference with
no deviation is a defect of the mapping, or a generator behaviour it does not record yet.

It compares snapshots only, so it imports no generator: the caller regenerates and reads the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from besser.BUML.notations.db_to_buml.mapping import Deviation, DeviationKind, _default_literal
from besser.BUML.notations.db_to_buml.snapshot import (
    ColumnInfo, ForeignKeyInfo, SchemaSnapshot, TableInfo,
)

__all__ = ["Difference", "check_fidelity", "unexplained"]

# A difference in the columns, keys or constraints of a table that these deviations explain.
_STRUCTURAL = frozenset({
    DeviationKind.GENERATED_NAME, DeviationKind.COMPOSITE_KEY, DeviationKind.RENAMED,
    DeviationKind.NO_PRIMARY_KEY, DeviationKind.FK_SKIPPED, DeviationKind.FK_TARGET,
})
_TYPE_DEVIATIONS = frozenset({DeviationKind.TYPE_DETAIL, DeviationKind.TYPE_FALLBACK})
_NO_ACTION = (None, "NO ACTION", "RESTRICT")
# Spellings of one type, so that INT and INTEGER (or MySQL's BOOLEAN and TINYINT(1)) are not a difference.
_TYPE_SPELLINGS = {"int": "integer", "tinyint(1)": "boolean", "bool": "boolean"}


@dataclass(frozen=True)
class Difference:
    """One difference between the source and the regenerated schema.

    Attributes:
        kind: What differs (``column_missing``, ``type_changed``, ``index_missing``, …).
        table: The source table it belongs to (the regenerated name when the table is not in the source).
        object: The item, in the form of :attr:`SourceRef.object` (``customer.email``).
        detail: The two sides, for the report.
        deviation: The deviation that explains it, None when nothing does.
        source_value: The value in the source (empty when the item exists on one side only).
        regenerated_value: The value in the regenerated schema.
        cosmetic: Whether the two sides mean the same (``INT`` and ``INTEGER``, a constraint name, the key SQLite
            numbers itself): no deviation is owed, and it is not counted as a loss.
    """
    kind: str
    table: str
    object: str
    detail: str
    deviation: Optional[Deviation] = None
    source_value: str = ""
    regenerated_value: str = ""
    cosmetic: bool = False


class _Found(NamedTuple):
    """A difference before the deviation that explains it is looked up."""
    kind: str
    table: str
    object: str
    detail: str
    rule: "_Rule"
    source_value: str = ""
    regenerated_value: str = ""
    cosmetic: bool = False


def unexplained(differences: Sequence[Difference]) -> List[Difference]:
    """The differences no deviation explains and that are not cosmetic."""
    return [difference for difference in differences if difference.deviation is None and not difference.cosmetic]


def check_fidelity(source: SchemaSnapshot, regenerated: SchemaSnapshot, deviations: Sequence[Deviation]) -> List[Difference]:
    """Every difference between ``source`` and ``regenerated``, each with the deviation that explains it (or None)."""
    found: List[_Found] = []
    source_tables = {table.name.lower(): table for table in source.tables}
    regenerated_tables = {table.name.lower(): table for table in regenerated.tables}
    for key in sorted(set(source_tables) | set(regenerated_tables)):
        table, other = source_tables.get(key), regenerated_tables.get(key)
        if table is None:
            found.append(_Found("table_extra", other.name, other.name, "only in the regenerated schema",
                                _on(other.name), "", other.name))
        elif other is None:
            found.append(_Found("table_missing", table.name, table.name, "not regenerated", _on(table.name),
                                table.name, ""))
        else:
            found.extend(_compare_tables(table, other, regenerated.dialect))
    regenerated_views = {view.object for view in regenerated.views}
    for view in source.views:
        if view.object not in regenerated_views:
            found.append(_Found("view_missing", view.object, view.object, "views are not regenerated",
                                _kinds(DeviationKind.VIEW, view.object), view.object, ""))
    return [Difference(f.kind, f.table, f.object, f.detail, None if f.cosmetic else _explaining(f.rule, deviations),
                       f.source_value, f.regenerated_value, f.cosmetic) for f in found]


# -- what explains a difference ----------------------------------------------------------------------------

@dataclass(frozen=True)
class _Rule:
    """A deviation explains a difference when its kind is in ``kinds`` and it is on ``object``
    (or, with ``within``, anywhere in that table)."""
    kinds: Optional[frozenset]
    object: str
    within: Optional[str] = None


def _on(obj: str) -> _Rule:
    return _Rule(None, obj)


def _kinds(kind, obj: str) -> _Rule:
    return _Rule(frozenset({kind}) if isinstance(kind, str) else frozenset(kind), obj)


def _structural(table: str) -> _Rule:
    return _Rule(_STRUCTURAL, table, within=table)


def _explaining(rule: _Rule, deviations: Sequence[Deviation]) -> Optional[Deviation]:
    for deviation in deviations:
        if rule.kinds is not None and deviation.kind not in rule.kinds:
            continue
        where = deviation.source.object
        if where == rule.object or (rule.within is not None and where.startswith(rule.within + ".")) \
                or (rule.within is not None and where == rule.within):
            return deviation
    return None


# -- comparing tables ---------------------------------------------------------------------------------------

def _compare_tables(table: TableInfo, other: TableInfo, dialect: str) -> Iterator[_Found]:
    structural = _structural(table.name)
    if table.name != other.name:
        yield _Found("table_renamed", table.name, table.name, f"{table.name} -> {other.name}", structural,
                     table.name, other.name)
    if (table.comment or None) != (other.comment or None):
        yield _Found("comment_changed", table.name, table.name, f"{table.comment!r} -> {other.comment!r}",
                     _kinds(DeviationKind.COMMENT, table.name), table.comment or "", other.comment or "")
    yield from _compare_columns(table, other, structural, dialect)
    yield from _compare_foreign_keys(table, other, structural)
    yield from _compare_named(table, other, structural, "unique", DeviationKind.UNIQUE,
                              lambda t: [(u.columns, u.source.object, u.name) for u in t.unique_constraints],
                              extra_is_cosmetic=_is_shared_key_unique)
    yield from _compare_named(table, other, structural, "index", DeviationKind.INDEX,
                              lambda t: [(i.columns, i.source.object, i.name) for i in t.indexes],
                              extra_is_cosmetic=_is_foreign_key_index)
    yield from _compare_named(table, other, structural, "check", DeviationKind.CHECK,
                              lambda t: [(_check_key(c.sqltext), c.source.object, c.name) for c in t.checks],
                              extra_is_cosmetic=_is_enumeration_check)


def _name_difference(table: str, obj: str, label: str, source_name: Optional[str], other_name: Optional[str]):
    """A constraint the generator names otherwise is the same constraint: cosmetic."""
    if source_name and source_name != other_name:
        yield _Found(f"{label}_name_changed", table, obj, f"{source_name} -> {other_name}", _on(obj),
                     source_name, other_name or "", cosmetic=True)


def _shared_key(table: TableInfo) -> Optional[str]:
    """The primary key column of ``table`` when it is also a foreign key column (a shared key, as in a 1:1 table).
    The model holds it as an association end, so the generated table has its own ``id`` key and a UNIQUE on it."""
    if len(table.primary_key) != 1:
        return None
    column = table.primary_key[0]
    return column if any(column in fk.columns for fk in table.foreign_keys) else None


def _is_shared_key_unique(table: TableInfo, other: TableInfo, columns) -> bool:
    return _shared_key(table) is not None and tuple(columns) == (_shared_key(table),)


def _is_foreign_key_index(table: TableInfo, other: TableInfo, columns) -> bool:
    """Whether ``columns`` are those of a foreign key of the regenerated table: the SQL generator indexes each one,
    whether or not the source did. An index the source lacked is an addition, not a loss."""
    return any(tuple(fk.columns) == tuple(columns) for fk in other.foreign_keys)


def _check_key(sqltext: str) -> str:
    """A check condition as the key two schemas are compared by: MySQL reads ``(`total` >= 0)`` back where the SQL
    generator writes ``total >= 0``. Identifier quotes, spacing and one pair of outer parentheses are no difference."""
    text = " ".join(sqltext.replace("`", "").replace('"', "").split())
    while text.startswith("(") and text.endswith(")") and _balanced(text[1:-1]):
        text = text[1:-1].strip()
    return text


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            return False
    return depth == 0


_ENUMERATION_CHECK = re.compile(r'\s*[`"]?(\w+)[`"]?\s+IN\s*\(.*\)\s*', re.IGNORECASE | re.DOTALL)


def _is_enumeration_check(table: TableInfo, other: TableInfo, sqltext: str) -> bool:
    """Whether ``sqltext`` is the ``column IN (...)`` the SQL generator writes for an enumeration: the enumeration is
    held by the model, and its own finding says the schema keeps it as text."""
    found = _ENUMERATION_CHECK.fullmatch(sqltext)
    return found is not None and found.group(1) in {column.name for column in other.columns}


def _compare_named(table, other, structural, label, deviation_kind, items, extra_is_cosmetic=None) -> Iterator[_Found]:
    """A unique constraint, index or check present on one side only. ``extra_is_cosmetic(table, other, key)`` says that an
    item only the regenerated schema has is no loss."""
    mine = {key: (obj, name) for key, obj, name in items(table)}
    theirs = {key: (obj, name) for key, obj, name in items(other)}
    for key, (obj, name) in mine.items():
        if key not in theirs:
            yield _Found(f"{label}_missing", table.name, obj, f"{key} is not regenerated",
                         _kinds(deviation_kind, obj), str(key), "")
        else:
            yield from _name_difference(table.name, obj, label, name, theirs[key][1])
    for key, (obj, _) in theirs.items():
        if key not in mine:
            cosmetic = extra_is_cosmetic is not None and extra_is_cosmetic(table, other, key)
            yield _Found(f"{label}_extra", table.name, obj, f"{key} only in the regenerated schema", structural,
                         "", str(key), cosmetic=cosmetic)


def _compare_columns(table: TableInfo, other: TableInfo, structural: _Rule, dialect: str) -> Iterator[_Found]:
    mine = {column.name: column for column in table.columns}
    theirs = {column.name: column for column in other.columns}
    for name, column in mine.items():
        if name not in theirs:
            yield _Found("column_missing", table.name, column.source.object, f"{name} is not regenerated", structural,
                         name, "")
    for name, column in theirs.items():
        if name not in mine:
            own_key = _shared_key(table) is not None and tuple(other.primary_key) == (name,)
            yield _Found("column_extra", table.name, column.source.object, f"{name} only in the regenerated schema",
                         structural, "", name, cosmetic=own_key)
    for name, column in mine.items():
        if name in theirs:
            yield from _compare_column(table, column, other, theirs[name], structural, dialect)


def _canonical_type(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return _TYPE_SPELLINGS.get(collapsed, collapsed)


def _same_default(source: Optional[str], regenerated: Optional[str]) -> bool:
    """Whether two server defaults are one value spelled twice: ``0.00`` and ``0.0``, or ``'7'`` and ``7``."""
    if not source or not regenerated:
        return False
    texts = [_default_literal(text)[0] for text in (source, regenerated)]
    if texts[0] == texts[1]:
        return True
    try:
        return float(texts[0]) == float(texts[1])
    except ValueError:
        return False


def _is_rowid_alias(table: TableInfo, column: ColumnInfo, dialect: str) -> bool:
    """Whether SQLite numbers ``column`` itself: an INTEGER that is the whole primary key is the row id."""
    return dialect == "sqlite" and table.primary_key == (column.name,) and column.type.strip().upper() == "INTEGER"



def _compare_column(table: TableInfo, column: ColumnInfo, other_table: TableInfo, other: ColumnInfo,
                    structural: _Rule, dialect: str) -> Iterator[_Found]:
    obj = column.source.object
    in_key, other_in_key = column.name in table.primary_key, other.primary_key
    # A key column that is also a foreign key is the association: the generated `id` is the key by design.
    is_foreign = any(column.name in fk.columns for fk in table.foreign_keys)
    if in_key != other_in_key and not is_foreign:
        yield _Found("primary_key_changed", table.name, obj, f"primary key: {in_key} -> {other_in_key}", structural,
                     str(in_key), str(other_in_key))
    if column.nullable != other.nullable:
        yield _Found("nullable_changed", table.name, obj, f"nullable: {column.nullable} -> {other.nullable}",
                     _kinds(DeviationKind.NULLABLE_LOST, obj), str(column.nullable), str(other.nullable))
    if _canonical_type(column.type) != _canonical_type(other.type):
        yield _Found("type_changed", table.name, obj, f"{column.type} -> {other.type}",
                     _kinds(_TYPE_DEVIATIONS, obj), column.type, other.type)
    elif column.type.strip().lower() != other.type.strip().lower():
        yield _Found("type_spelling", table.name, obj, f"{column.type} -> {other.type}", _on(obj),
                     column.type, other.type, cosmetic=True)
    if column.autoincrement and not other.autoincrement:
        yield _Found("autoincrement_changed", table.name, obj, "AUTO_INCREMENT -> none", _on(obj),
                     "AUTO_INCREMENT", "none", cosmetic=_is_rowid_alias(other_table, other, dialect))
    if (column.default or None) != (other.default or None):
        yield _Found("default_changed", table.name, obj, f"default: {column.default} -> {other.default}",
                     _kinds(DeviationKind.DEFAULT, obj), column.default or "", other.default or "",
                     cosmetic=_same_default(column.default, other.default))
    if (column.comment or None) != (other.comment or None):
        yield _Found("comment_changed", table.name, obj, f"{column.comment!r} -> {other.comment!r}",
                     _kinds(DeviationKind.COMMENT, obj), column.comment or "", other.comment or "")


def _compare_foreign_keys(table: TableInfo, other: TableInfo, structural: _Rule) -> Iterator[_Found]:
    """Pair each source foreign key with a regenerated one to the same table, in column order."""
    groups: Dict[str, Tuple[List[ForeignKeyInfo], List[ForeignKeyInfo]]] = {}
    for fk in sorted(table.foreign_keys, key=lambda f: f.columns):
        groups.setdefault(fk.referred_table.lower(), ([], []))[0].append(fk)
    for fk in sorted(other.foreign_keys, key=lambda f: f.columns):
        groups.setdefault(fk.referred_table.lower(), ([], []))[1].append(fk)
    for mine, theirs in groups.values():
        for fk, twin in zip(mine, theirs):
            if fk.columns != twin.columns:
                yield _Found("fk_columns_changed", table.name, fk.source.object, f"{fk.columns} -> {twin.columns}",
                             structural, ", ".join(fk.columns), ", ".join(twin.columns))
            yield from _name_difference(table.name, fk.source.object, "fk", fk.name, twin.name)
            for verb, a, b in (("DELETE", fk.on_delete, twin.on_delete), ("UPDATE", fk.on_update, twin.on_update)):
                if (a not in _NO_ACTION or b not in _NO_ACTION) and a != b:
                    yield _Found("fk_action_changed", table.name, fk.source.object, f"ON {verb} {a} -> {b}",
                                 _kinds(DeviationKind.FK_ACTION, fk.source.object), f"ON {verb} {a or 'NO ACTION'}", f"ON {verb} {b or 'NO ACTION'}")
        for fk in mine[len(theirs):]:
            yield _Found("fk_missing", table.name, fk.source.object, "not regenerated", structural,
                         ", ".join(fk.columns), "")
        for fk in theirs[len(mine):]:
            yield _Found("fk_extra", table.name, fk.source.object, "only in the regenerated schema", structural,
                         "", ", ".join(fk.columns))
