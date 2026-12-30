"""SQLite statements that bring a database from one generated schema to the next.

The two schemas are :class:`SchemaSnapshot`s read back from what a generator wrote for the previous and the
current model, so any generator's output can be compared and a database changes only by what changed. SQLite
can add and drop a table or a column in place; any other change (a type, nullability, a key) needs the table
rebuilt, which is reported as such and gets no statement. No Alembic: these are the plain statements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from besser.BUML.notations.db_to_buml.snapshot import ColumnInfo, SchemaSnapshot, TableInfo

__all__ = ["Migration", "migration_between"]


@dataclass
class Migration:
    """``statements`` run in order; ``rebuild`` lists the changes SQLite cannot make in place."""
    statements: List[str] = field(default_factory=list)
    rebuild: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.statements or self.rebuild)

    def script(self) -> str:
        lines = [*(f"-- needs the table rebuilt: {item}" for item in self.rebuild), *self.statements]
        return "\n".join(lines) + ("\n" if lines else "")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _column_sql(column: ColumnInfo) -> str:
    parts = [_q(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _create_table(table: TableInfo) -> str:
    items = [_column_sql(column) for column in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY ({', '.join(_q(c) for c in table.primary_key)})")
    for unique in table.unique_constraints:
        items.append(f"UNIQUE ({', '.join(_q(c) for c in unique.columns)})")
    for fk in table.foreign_keys:
        items.append(f"FOREIGN KEY ({', '.join(_q(c) for c in fk.columns)}) REFERENCES {_q(fk.referred_table)} "
                     f"({', '.join(_q(c) for c in fk.referred_columns)})")
    return f"CREATE TABLE {_q(table.name)} (\n  " + ",\n  ".join(items) + "\n);"


def _keys(table: TableInfo):
    return (table.primary_key, [(f.columns, f.referred_table, f.referred_columns) for f in table.foreign_keys],
            [u.columns for u in table.unique_constraints])


def migration_between(old: SchemaSnapshot, new: SchemaSnapshot) -> Migration:
    """What turns a database of ``old`` into one of ``new``."""
    before: Dict[str, TableInfo] = {t.name: t for t in old.tables}
    after: Dict[str, TableInfo] = {t.name: t for t in new.tables}
    result = Migration()
    for name in sorted(after.keys() - before.keys()):
        result.statements.append(_create_table(after[name]))
    drops: List[str] = []
    for name in sorted(before.keys() & after.keys()):
        old_columns = {c.name: c for c in before[name].columns}
        new_columns = {c.name: c for c in after[name].columns}
        for column in sorted(new_columns.keys() - old_columns.keys()):
            if not new_columns[column].nullable and new_columns[column].default is None:
                result.rebuild.append(f"{name}.{column} is a new NOT NULL column without a default")
            else:
                result.statements.append(f"ALTER TABLE {_q(name)} ADD COLUMN {_column_sql(new_columns[column])};")
        for column in sorted(old_columns.keys() - new_columns.keys()):
            result.statements.append(f"ALTER TABLE {_q(name)} DROP COLUMN {_q(column)};")
        for column in sorted(old_columns.keys() & new_columns.keys()):
            a, b = old_columns[column], new_columns[column]
            if (a.type.lower(), a.nullable, a.default) != (b.type.lower(), b.nullable, b.default):
                result.rebuild.append(f"{name}.{column}: {a.type}{'' if a.nullable else ' NOT NULL'} -> "
                                      f"{b.type}{'' if b.nullable else ' NOT NULL'}")
        if _keys(before[name]) != _keys(after[name]):
            result.rebuild.append(f"{name}: primary, foreign or unique keys changed")
    for name in sorted(before.keys() - after.keys()):
        drops.append(f"DROP TABLE {_q(name)};")
    result.statements.extend(drops)
    return result
