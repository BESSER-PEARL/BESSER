"""``besser migrate``: bring the database of a generated backend to its changed model, and keep the rows.

The generated ``sql_alchemy.py`` is executed to read its tables, and Alembic compares them with those of the
database. An SQLite file is copied beside itself, then changed in one transaction, which is committed only once
the database agrees with the model; anything else rolls back to the file as it was. A database server is only
read: ``--dry-run`` prints the SQL for it.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Sequence

from besser.BUML.metamodel.structural import fits_decimal
from besser.cli.config import CONFIG_FILENAME
from besser.cli.output import EXIT_FAILED, EXIT_USAGE, Result, failure, plural, stdout_to_stderr
from besser.cli.run_command import _CannotRun, _command_line, _find_output, _is_web_app, migration_in_docker

if TYPE_CHECKING:
    from sqlalchemy import Column, Connection, Engine, Table

MIGRATE_EXTRA = 'pip install "besser[migrate]"'
TABLES_FILE = "sql_alchemy.py"
# In the name of the copy made before a migration: Library.backup-1.db. It keeps the suffix, by which
# .gitignore and 'besser push' leave a database out.
BACKUP = ".backup-"
_MODULE = "_besser_migrate_tables"
# The column the generator adds to a class that others specialize: the class of each row, in lower case.
_CLASS_OF_ROW = "type_spec"
_LOCK_SECONDS = 5
# What the generated database_update.py (backend/templates/database_update.py.j2) leaves in a database: the mark of a
# column or table that the model does not have any more, and the view that names the columns with several values.
_LEFT_OVER = "Not in the model any more: database_update.py keeps its values"
_LISTS = "besser_lists"


class _Refused(Exception):
    """The database is not migrated; one message per problem."""

    def __init__(self, *messages: str, exit_code: int = EXIT_USAGE):
        super().__init__(*messages)
        self.exit_code = exit_code


@dataclass
class _Answers:
    """What ``--rename``, ``--drop`` and ``--set`` say; what a migration uses is taken out of ``unused``."""

    renames: dict[str, str]
    drops: list[str]
    values: dict[str, str]
    unused: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.unused = {*(f"--rename {old}={new}" for old, new in self.renames.items()),
                       *(f"--drop {path}" for path in self.drops), *(f"--set {path}" for path in self.values)}

    def drop(self, path: str) -> bool:
        """Whether ``path`` is to be dropped, in any case: a database has the name of a class in lower case."""
        given = [drop for drop in self.drops if drop.lower() == path.lower()]
        self.unused -= {f"--drop {drop}" for drop in given}
        return bool(given)

    def value(self, path: str) -> str | None:
        self.unused.discard(f"--set {path}")
        return self.values.get(path)


# ── what the generated code says ────────────────────────────────────────────

def _backend_folder(folder: Path) -> Path | None:
    """The folder of ``sql_alchemy.py``: an output, or the ``backend`` of a web app."""
    return next((path for path in (folder, folder / "backend") if (path / TABLES_FILE).is_file()), None)


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Without what SQLAlchemy warns of in the generated code: the application says it when it starts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@contextlib.contextmanager
def _generated_code(folder: Path) -> Iterator[types.ModuleType]:
    """The module ``sql_alchemy.py`` of ``folder``, EXECUTED."""
    file = folder / TABLES_FILE
    # In sys.modules while it is used: SQLAlchemy looks the names of its annotations up there.
    module = sys.modules[_MODULE] = types.ModuleType(_MODULE)
    try:
        try:
            with stdout_to_stderr():
                exec(compile(file.read_bytes(), str(file), "exec"), module.__dict__)
                module.Base.registry.configure()
        except ModuleNotFoundError as exc:
            raise _Refused(f"{file.as_posix()} needs the Python module '{exc.name}', which is not installed here "
                           '(database drivers: pip install "besser[db]")') from exc
        except Exception as exc:
            # DATABASE_URL can hold a password, and an error quote it.
            why = "" if "DATABASE_URL" in os.environ else f": {exc}"
            raise _Refused(f"{file.as_posix()} does not load ({type(exc).__name__}{why})") from None
        yield module
    finally:
        sys.modules.pop(_MODULE, None)


class _Model:
    """The tables of the generated code, by the names the model has for them."""

    def __init__(self, base: Any):
        from sqlalchemy import Table

        self.tables: dict[str, Table] = {table.name: table for table in base.metadata.sorted_tables}
        # An abstract class has no table of its own.
        self.mappers = {mapper.class_.__name__: mapper for mapper in base.registry.mappers}
        self.class_of = {mapper.local_table.name: mapper for mapper in base.registry.mappers
                         if isinstance(mapper.local_table, Table)}

    def label(self, table: str) -> str:
        """What the messages call a table: its class; for a table without one, its own name."""
        return self.class_of[table].class_.__name__ if table in self.class_of else table

    def paths(self, table: str, member: str) -> list[str]:
        """The paths that name ``member`` of ``table``: by its class, and by the abstract classes it is inherited from,
        which have no table of their own."""
        own = self.label(table)
        parents = self.class_of[table].class_.__mro__[1:] if table in self.class_of else ()
        with_table = {mapper.class_ for mapper in self.class_of.values()}
        return [f"{name}.{member}" for name in (own, *(cls.__name__ for cls in parents if cls not in with_table
                                                       and cls.__name__ in self.mappers))]

    def tables_named(self, name: str) -> list[str]:
        """The tables of the class ``name`` and of those that specialize it, or the table of that name."""
        if name in self.mappers:
            family = {mapper.class_ for mapper in self.mappers[name].self_and_descendants}
            family |= {mapper.class_ for mapper in self.mappers.values()
                       if issubclass(mapper.class_, self.mappers[name].class_)}
            return [table for table, mapper in self.class_of.items() if mapper.class_ in family]
        return [name] if name in self.tables else []

    def enum_columns(self) -> list[Column]:
        return [column for table in self.tables.values() for column in table.columns if _enumeration(column)]


def _described(url: Any) -> str:
    """A database server without its host, user and password."""
    return f"the {url.get_backend_name()} database {url.database or ''}".rstrip()


# ── what differs ────────────────────────────────────────────────────────────

class _Migration:
    """The migration of the database behind ``connection`` to ``model``."""

    def __init__(self, connection: Connection, model: _Model, metadata: Any, answers: _Answers, dry_run: bool = False):
        from alembic.migration import MigrationContext
        from alembic.operations import Operations

        from besser.generators.backend.api_generator import ACCOUNTS_TABLES, PROVIDERS_TABLES

        def is_compared(name: str | None, kind: str, _: Any) -> bool:
            """Not the tables of accounts.py, which are no part of the model: without them, anybody can sign up."""
            return kind != "table" or name not in ACCOUNTS_TABLES + PROVIDERS_TABLES or name in model.tables

        self.connection, self.model, self.metadata, self.answers = connection, model, metadata, answers
        self.done = "would be" if dry_run else "was"  # what the warnings say was dropped, or left
        self.context = MigrationContext.configure(connection, opts={
            "compare_type": True, "include_name": is_compared, "include_object": self._is_compared_object})
        self.op = Operations(self.context)
        self.changes: list[str] = []
        self.warnings: list[str] = []
        self.problems: list[str] = []
        # The arguments that answer the problems.
        self.asked: list[tuple[str, ...]] = []
        # (table, column) -> the value its empty rows get.
        self.values: dict[tuple[str, str], Any] = {}
        # Columns whose values have to be read back: their type changed.
        self.converted: list[Column] = []
        self.left_over_tables = self._left_over_tables()
        # The (table, column) that held several values when the application last started.
        self.lists = self._noted_lists()

    # Reading the database.

    def columns(self, table: str) -> list[str]:
        from sqlalchemy import inspect

        inspector = inspect(self.connection)
        return [column["name"] for column in inspector.get_columns(table)] if inspector.has_table(table) else []

    def count(self, table: str, column: str | None = None, empty: bool = False) -> int:
        """How many rows ``table`` has; with ``column``, how many hold a value there, or none (``empty``)."""
        import sqlalchemy as sa

        query = sa.select(sa.func.count()).select_from(sa.table(table))
        if column:
            holder = sa.column(column)
            query = query.where(holder.is_(None) if empty else holder.is_not(None))
        return self.connection.execute(query).scalar_one()

    def _left_over_tables(self) -> set[str]:
        from sqlalchemy import inspect

        inspector = inspect(self.connection)
        if self.connection.dialect.name == "sqlite":
            mark = f": {_LEFT_OVER}"
            return {view.removesuffix(mark) for view in inspector.get_view_names() if view.endswith(mark)}
        if self.connection.dialect.name != "postgresql":
            return set()  # database_update.py changes no other database
        return {name for (_, name), comment in inspector.get_multi_table_comment().items()
                if comment["text"] == _LEFT_OVER}

    def _noted_lists(self) -> set[tuple[str, str]]:
        import sqlalchemy as sa

        if _LISTS not in sa.inspect(self.connection).get_view_names():
            return set()
        return {tuple(row) for row in self.connection.exec_driver_sql(f"SELECT table_name, column_name FROM {_LISTS}")}

    def kept_columns(self, table: str) -> list[Any]:
        """The columns that the application left over when it started, as the inspector describes them: with values that
        no ``--drop`` names. They stay, without a question."""
        import sqlalchemy as sa

        if table not in self.model.tables:
            return []
        in_model = {column.name for column in self.model.tables[table].columns}
        return [column for column in sa.inspect(self.connection).get_columns(table) if column["name"] not in in_model
                and ((column["default"] or "").endswith(f"/* {_LEFT_OVER} */") or column.get("comment") == _LEFT_OVER)
                and not self._is_dropped(table, sa.Column(column["name"], column["type"]))
                and self.count(table, column["name"])]

    def _is_compared_object(self, item: Any, _name: str | None, kind: str, reflected: bool, _: Any) -> bool:
        """Not the columns that stay, nor their indexes."""
        if not reflected or kind == "table":
            return True
        kept = {column["name"] for column in self.kept_columns(item.table.name)}
        return kept.isdisjoint({item.name} if kind == "column" else {column.name for column in item.columns})

    def key(self, table: str) -> tuple[set[str], set[str]]:
        """The key columns of ``table`` in the database, and the table a key of one column refers to (its
        class's parent)."""
        from sqlalchemy import inspect

        inspector = inspect(self.connection)
        columns = inspector.get_pk_constraint(table)["constrained_columns"]
        parents = {key["referred_table"] for key in inspector.get_foreign_keys(table)
                   if key["constrained_columns"] == columns}
        return set(columns), parents

    def differences(self) -> list[tuple]:
        """What Alembic finds, one tuple per difference."""
        from alembic.autogenerate import compare_metadata

        found = []
        for entry in compare_metadata(self.context, self.metadata):
            found += entry if isinstance(entry, list) else [entry]
        return found

    def tables_that_differ(self, differences: Iterable[tuple]) -> set[str]:
        """The tables of the model, among those the database has, that are not as the model describes them."""
        names = {_table_of(entry) for entry in differences if entry[0] not in ("add_table", "remove_table")}
        return {name for name in self.model.tables if self.columns(name)
                and (name in names or self._checks_differ(name) or self._has_shorter_key(name))}

    def _has_shorter_key(self, table: str) -> bool:
        """Whether the key is a part of the one the database has, refers to the same parent and still tells the rows
        apart: BESSER 9.0 also had the identifier of a class below another in it. Only an SQLite table is made again."""
        import sqlalchemy as sa

        columns, now = self.key(table)[0], self.model.tables[table].primary_key.columns
        if self.connection.dialect.name != "sqlite" or not {column.name for column in now} < columns:
            return False
        refers = {key["constrained_columns"][0]: key["referred_table"]
                  for key in sa.inspect(self.connection).get_foreign_keys(table) if len(key["constrained_columns"]) == 1}
        if any({refers.get(column.name)} != ({key.column.table.name for key in column.foreign_keys} or {None})
               for column in now):
            return False
        keys = sa.select(*(sa.column(column.name) for column in now)).select_from(sa.table(table)).distinct().subquery()
        return self.connection.execute(sa.select(sa.func.count()).select_from(keys)).scalar_one() == self.count(table)

    def _checks_differ(self, table: str) -> bool:
        """Whether the CHECK constraints differ, which Alembic compares by their name only. A server writes them in
        its own words, so there they are not compared."""
        import sqlalchemy as sa

        if self.connection.dialect.name != "sqlite":
            return False
        in_model = {constraint.name: _plain(str(constraint.sqltext.compile(
            dialect=self.connection.dialect, compile_kwargs={"literal_binds": True})))
            for constraint in self.model.tables[table].constraints if isinstance(constraint, sa.CheckConstraint)}
        in_database = {check["name"]: _plain(check["sqltext"])
                       for check in sa.inspect(self.connection).get_check_constraints(table)}
        return in_model != in_database

    # What only the person can tell.

    def ask(self, problem: str, *arguments: str) -> None:
        self.problems.append(problem)
        if arguments not in self.asked:  # an enumeration two classes use is asked of each
            self.asked.append(arguments)

    def removed_tables(self, differences: Sequence[tuple]) -> list[Table]:
        return sorted((entry[1] for entry in differences if entry[0] == "remove_table"), key=lambda table: table.name)

    def ask_for_renamed_tables(self, differences: Sequence[tuple]) -> dict[str, str]:
        """Old table -> new table, for each table with rows the model does not have, when a table that is new
        holds much the same columns. A started application has made the new tables, empty."""
        compared = {_table_of(entry) for entry in differences if entry[0] != "add_table"}
        new = [table for name, table in self.model.tables.items()
               if not self.columns(name) or (name not in compared and not self.count(name))]
        renamed = {}
        for table in self.removed_tables(differences):
            label = self.old_label(table.name)
            if self.answers.drop(label) or not self.count(table.name) or table.name in self.left_over_tables:
                continue
            old_names = _own_columns(table)
            shared = {candidate.name: len(old_names & _own_columns(candidate)) for candidate in new
                      if candidate.name not in renamed.values()
                      and self._may_become(table.name, candidate)}
            likely = [name for name, common in sorted(shared.items(), key=lambda item: -item[1])
                      if 2 * common >= len(old_names) and (common or not _own_columns(self.model.tables[name]))]
            if likely:
                renamed[table.name] = likely[0]
                self.ask(f"{label} ({plural(self.count(table.name), 'row')}) is not in the model any more, and "
                         f"{' and '.join(map(self.model.label, likely))} is new: --rename {label}="
                         f"{self.model.label(likely[0])} if it was renamed, --drop {label} to delete its rows",
                         "--rename", f"{label}={self.model.label(likely[0])}")
        return renamed

    def old_label(self, table: str) -> str:
        """What the messages call a table the model does not have: the class name is not recorded, only its
        lower case. An association's table keeps its name: it has a key of several columns, and nothing else. So has
        the table of an association class without attributes, which cannot be told from it."""
        key = self.key(table)[0]
        return table if len(key) > 1 and key == set(self.columns(table)) else table[:1].upper() + table[1:]

    def _may_become(self, old: str, new: Table) -> bool:
        """Whether ``new`` can be ``old`` renamed: the table of a class if that was one, else of an association or
        of an association class."""
        is_class = new.name in self.model.class_of
        if self.old_label(old) != old:
            return is_class
        return not is_class or len(new.primary_key.columns) > 1

    def ask_for_columns(self, differences: Sequence[tuple]) -> list[tuple[str, str, str]]:
        """Check each column that is gone, new or required now; returns the renames that are likely, as
        (table, old, new)."""
        likely = []
        # In the order of the tables: Alembic's own differs from run to run.
        added = {(entry[2], entry[3].name) for entry in differences if entry[0] == "add_column"}
        new = {(name, column.name): column for name, table in self.model.tables.items() for column in table.columns
               if (name, column.name) in added}
        gone = {(entry[2], entry[3].name): entry[3] for entry in differences if entry[0] == "remove_column"}
        for (table, _), column in sorted(gone.items(), key=lambda item: (
                item[0][0], self.columns(item[0][0]).index(item[0][1]))):
            path = f"{self.model.label(table)}.{column.name}"
            filled = 0 if column.name == _CLASS_OF_ROW else self.count(table, column.name)
            if self._is_dropped(table, column) or not filled:
                self.changes.append(f"dropped {path}" + (f" ({plural(filled, 'value')})" if filled else ""))
                continue
            same = [name for (of, name), candidate in new.items() if of == table
                    and _refers_to(candidate) == _refers_to(column)
                    and (_is_list(candidate) or (table, column.name) not in self.lists)
                    and not self.context.impl.compare_type(column, candidate)]
            same.sort(key=lambda name: new[table, name].nullable != column.nullable)
            problem = f"{path} is not in the model any more, and {plural(filled, 'row')} " \
                      f"{'holds' if filled == 1 else 'hold'} a value: "
            if same:
                likely.append((table, column.name, same[0]))
                del new[table, same[0]]
                self.ask(f"{problem}--rename {path}={' or '.join(same)} if it was renamed, --drop {path} to delete "
                         "the values", "--rename", f"{path}={same[0]}")
            else:
                self.ask(f"{problem}--drop {path} deletes them", "--drop", path)
        for (table, name), column in new.items():
            self._give_value(table, column, is_new=True)
        for entry in differences:
            if entry[0] == "modify_nullable" and not entry[6]:
                self._give_value(entry[2], self.model.tables[entry[2]].columns[_key(self.model, entry[2], entry[3])],
                                 is_new=False)
        return likely

    def _is_dropped(self, table: str, column: Column) -> bool:
        """Whether ``--drop`` names the column, or the association end it stores as ``<end>_id``."""
        names = [column.name]
        end = column.name.removesuffix("_id")
        if column.foreign_keys and end.lower() not in {name.lower() for name in self.columns(table)}:
            names.append(end)
        return any([self.answers.drop(path) for name in names for path in self.model.paths(table, name)])

    def _give_value(self, table: str, column: Column, is_new: bool) -> None:
        """Find what the rows without a value for ``column`` get, or ask for it."""
        path, name = f"{self.model.label(table)}.{column.name}", column.name
        rows = self.count(table) if is_new else self.count(table, name, empty=True)
        text = next((value for given in self.model.paths(table, name)
                     if (value := self.answers.value(given)) is not None), None)
        mapper = self.model.class_of.get(table)
        why = ""
        if text is not None:
            self.values[table, name] = _parsed(path, text, column)
        elif name == _CLASS_OF_ROW and mapper is not None and mapper.polymorphic_identity:
            self.values[table, name] = mapper.polymorphic_identity
        elif rows and is_new and (default := self._default_for_rows(column, rows)) is not None:
            if problem := _misfit(default, column.type):
                self.ask(f"{path} is new, and its default in the model is {default}, which {problem}: correct the "
                         f"default, or give the {plural(rows, 'row')} another value: --set {path}=VALUE",
                         "--set", f"{path}=VALUE")
                return
            self.values[table, name] = default
            why = ", the default of the model"
        elif rows and not column.nullable:
            self.ask(f"{path} is {'new and ' if is_new else ''}required{'' if is_new else ' now'}, and "
                     f"{plural(rows, 'row')} {'has' if rows == 1 else 'have'} no value for it: --set {path}=VALUE",
                     "--set", f"{path}=VALUE")
            return
        value = self.values.get((table, name))
        filled = f" = {_shown(value, column)} in {plural(rows, 'row')}{why}" if rows and value is not None else ""
        if is_new:
            self.changes.append(f"added {path}{filled}")
        else:
            self.changes.append(f"{path} is required now{filled}")

    def _default_for_rows(self, column: Column, rows: int) -> Any:
        """The default of the model for the rows of before a new column; None when they get none."""
        import sqlalchemy as sa

        if column.default is None or not (column.default.is_scalar or _is_list(column)):
            return None
        # That of several values is a function.
        default = column.default.arg(None) if _is_list(column) else column.default.arg
        if column.nullable and (
                default == []  # read from an empty column, too
                or column.server_default is not None and self.connection.dialect.name != "sqlite"  # ADD COLUMN fills it
                or rows > 1 and any(column.name in rule.columns for rule in column.table.constraints
                                    if isinstance(rule, sa.UniqueConstraint))):
            return None
        return default

    def _values(self, table: str, column: str) -> list[tuple[Any, int]]:
        """The values ``column`` holds, each with its number of rows."""
        import sqlalchemy as sa

        holder = sa.column(column)
        return self.connection.execute(sa.select(holder, sa.func.count()).select_from(sa.table(table)).where(
            holder.is_not(None)).group_by(holder).order_by(holder)).all()

    def ask_for_literals(self) -> None:
        """An application fails to read a value its enumeration does not have; the tables do not show it."""
        for column in self.model.enum_columns():
            table, literals = column.table.name, list(_enumeration(column).__members__)
            if self._lists_in(table, column.name):
                continue  # check_lists asks
            found: dict[str, int] = {}
            for value, rows in self._values(table, column.name) if column.name in self.columns(table) else ():
                for literal in dict.fromkeys(_several(value) if _is_list(column) else [value]):
                    found[literal] = found.get(literal, 0) + rows
            for value, rows in found.items():
                if value not in literals:
                    path = f"{_enumeration(column).__name__}.{value}"
                    self.ask(f"{plural(rows, 'row')} of {self.model.label(table)} "
                             f"{'has' if rows == 1 else 'have'} {column.name} {value}, which is not in the model any "
                             f"more: --rename {path}=LITERAL, one of {', '.join(literals)}",
                             "--rename", f"{path}=LITERAL")

    def ask_for_classes_of_rows(self) -> None:
        """An application fails to load a row of a class it does not have, also as an object of the parent."""
        for table, mapper in self.model.class_of.items():
            if _CLASS_OF_ROW not in self.columns(table) or _CLASS_OF_ROW not in self.model.tables[table].columns:
                continue
            for value, rows in self._values(table, _CLASS_OF_ROW):
                if value not in mapper.base_mapper.polymorphic_map:
                    old, label = value[:1].upper() + value[1:], self.model.label(table)
                    self.ask(f"{plural(rows, 'row')} of {label} {'is' if rows == 1 else 'are'} of the class {old}, "
                             f"which is not in the model any more: --rename {old}=CLASS if it was renamed, --drop {old} "
                             f"to keep what they have as {label} only", "--drop", old)

    def check_keys(self) -> None:
        """Refuse what no value can answer: another identifier, or another parent, of a class with rows."""
        for name, table in self.model.tables.items():
            if not self.columns(name) or not self.count(name):
                continue
            columns, parents = self.key(name)
            new_columns = {column.name for column in table.primary_key.columns}
            new_parents = {key.column.table.name for column in table.primary_key.columns for key in column.foreign_keys
                           if len(new_columns) == 1}
            label, rows = self.model.label(name), plural(self.count(name), "row")
            if self._has_shorter_key(name):
                self.changes.append(f"{label} has a shorter identifier")
            elif columns != new_columns:
                self.ask(f"the identifier of {label} changed from {', '.join(sorted(columns))} to "
                         f"{', '.join(sorted(new_columns))}, and other rows refer to its {rows} by the old one: "
                         "'besser migrate' does not do that")
            elif parents != new_parents:
                # The attributes of a parent are in the parent's table.
                self.ask(f"{label} specialized {_names(self.model, parents)} and now specializes "
                         f"{_names(self.model, new_parents)}, which its {rows} would have to be split over or "
                         "collected from: 'besser migrate' does not do that")

            for column, old, new in self._other_targets(name):
                self.ask(f"{label}.{column} referred to {self._any_label(old)} and now refers to "
                         f"{self.model.label(new)}, and the values in {rows} are of the old one: "
                         "'besser migrate' does not do that")

    def check_lists(self) -> None:
        """Refuse to show the list of an attribute that had several values, and has one now, as a text."""
        for table, name in sorted(self.lists):
            if rows := self._lists_in(table, name):
                self.problems.append(  # with no argument that answers it
                    f"{self.model.label(table)}.{name} has one value now, and {plural(rows, 'row')} "
                    f"{'has' if rows == 1 else 'have'} a list from before, which 'besser migrate' does not change: let it "
                    "have several values again, or give the attribute with one value a new name")

    def _lists_in(self, table: str, name: str) -> int:
        """How many rows have a list in a column that has one value in the model, and held several before."""
        column = next((column for column in self.model.tables[table].columns if column.name == name),
                      None) if table in self.model.tables else None
        if (table, name) not in self.lists or column is None or _is_list(column) or name not in self.columns(table):
            return 0
        return sum(rows for value, rows in self._values(table, name) if str(value).startswith("["))

    def _other_targets(self, table: str) -> Iterator[tuple[str, str, str]]:
        """The columns with values that refer to rows of another table now, as (column, old table, new table)."""
        from sqlalchemy import inspect

        own_key, _ = self.key(table)
        referred = {key["constrained_columns"][0]: key["referred_table"]
                    for key in inspect(self.connection).get_foreign_keys(table)
                    if key["constrained_columns"] != list(own_key)}  # that is the parent, see check_keys
        for column in self.model.tables[table].columns:
            old, new = referred.get(column.name), next((key.column.table.name for key in column.foreign_keys), None)
            if old and new and old != new and self.count(table, column.name):
                family = [self.model.class_of[name].base_mapper for name in (old, new) if name in self.model.class_of]
                if len(family) < 2 or family[0] is not family[1]:  # else the same objects, with the same ids
                    yield column.name, old, new

    def rerun(self, base: Sequence[str]) -> str:
        """The command line that answers the problems, with what was given already and matched something."""
        given = [word for old, new in self.answers.renames.items() for word in ("--rename", f"{old}={new}")
                 if f"--rename {old}={new}" not in self.answers.unused]
        given += [word for path in self.answers.drops for word in ("--drop", path)
                  if f"--drop {path}" not in self.answers.unused]
        given += [word for path, value in self.answers.values.items() for word in ("--set", f"{path}={value}")
                  if f"--set {path}" not in self.answers.unused]
        return _command_line([*base, *given, *(word for answer in self.asked for word in answer)])

    def raise_problems(self, base: Sequence[str]) -> None:
        if self.problems:
            unused = ", ".join(sorted(self.answers.unused))
            left_out = f" (left out, as nothing matches: {unused})" if unused else ""
            command = [f"with these answers, after you checked them{left_out}: {self.rerun(base)}"] if self.asked else []
            raise _Refused(*self.problems, *command)
        if self.answers.unused:
            raise _Refused(*(f"{argument} matches nothing that changed in the database"
                             for argument in sorted(self.answers.unused)))

    # Changing an SQLite database.

    def rename(self) -> None:
        """Make the renames that were given: classes first, as the others name the new ones."""
        for old, new in sorted(self.answers.renames.items(), key=lambda pair: "." in pair[0]):
            owner, dot, member = old.partition(".")
            if not dot:
                self._rename_class(old, new)
            elif any(_enumeration(column).__name__ == owner for column in self.model.enum_columns()):
                continue  # a literal: a value, changed with the others
            else:
                self._rename_member(owner, member, new)

    def _rename_class(self, old: str, new: str) -> None:
        from sqlalchemy import inspect

        # The table of a class has its name in lower case; SQLite finds it in any case, so take it as it is written.
        table = next((name for name in inspect(self.connection).get_table_names() if name.lower() == old.lower()), None)
        tables = [name for name in self.model.tables if self.model.label(name) == new]
        if table is None or table in self.model.tables:
            raise _Refused(f"--rename {old}={new}: " + (f"{old} is still in the model" if table in self.model.tables
                                                        else f"the database has no table of {old}"))
        if not tables:
            raise _Refused(f"--rename {old}={new}: the model has no class {new} with a table")
        self.answers.unused.discard(f"--rename {old}={new}")
        self.rename_table(table, tables[0])
        self.changes.append(f"renamed {old} to {new}")

    def rename_table(self, old: str, new: str) -> None:
        if self.columns(new):
            if self.count(new):
                raise _Refused(f"both {self.old_label(old)} and {self.model.label(new)} have rows in the database: "
                               "'besser migrate' does not merge them")
            self.op.drop_table(new)  # empty: the application made it when it started
        self.op.rename_table(old, new)
        self.lists = {(new if table == old else table, column) for table, column in self.lists}
        self._change_class_of_rows(new, old, new)

    def _change_class_of_rows(self, table: str, old: str, new: str) -> None:
        """Rows of the class ``old`` become rows of ``new`` in the tables of the hierarchy of ``table``."""
        mapper = self.model.class_of.get(table)
        for relative in mapper.base_mapper.self_and_descendants if mapper is not None else ():
            name = getattr(relative.local_table, "name", None)
            if name in self.model.tables and _CLASS_OF_ROW in self.columns(name):
                self._replace(name, _CLASS_OF_ROW, old, new)

    def _replace(self, table: str, column: str, old: str, new: str) -> int:
        import sqlalchemy as sa

        holder = sa.column(column, sa.String)
        return self.connection.execute(sa.table(table, holder).update().where(holder == old).values(
            {holder: new})).rowcount

    def _replace_in_lists(self, table: str, column: str, old: str, new: str) -> int:
        return sum(self._replace(table, column, value, json.dumps(
            [new if one == old else one for one in _several(value)], ensure_ascii=False))
            for value, _ in self._values(table, column) if old in _several(value))

    def _rename_member(self, owner: str, member: str, new: str) -> None:
        owner = self.answers.renames.get(owner, owner)
        found = []
        for table in self.model.tables_named(owner):
            in_database, in_model = self.columns(table), [column.name for column in self.model.tables[table].columns]
            # An association end is stored as <end>_id.
            for old_name, new_name in ((member, new), (f"{member}_id", f"{new}_id")):
                if (old_name in in_database and old_name not in in_model and new_name in in_model
                        and new_name not in in_database):
                    found.append((table, old_name, new_name))
                    break
        if not found:
            raise _Refused(f"--rename {owner}.{member}={new}: there is no column {member} in the database that the "
                           f"model has as {new} (a class is named as the model names it now)")
        self.answers.unused -= {f"--rename {old}={new}" for old in self.answers.renames
                                if old.endswith(f".{member}") and self.answers.renames[old] == new}
        for table, old_name, new_name in found:
            self.op.alter_column(table, old_name, new_column_name=new_name)
            if (table, old_name) in self.lists:
                self.lists.add((table, new_name))
            self.changes.append(f"renamed {self.model.label(table)}.{old_name} to {new_name}")

    def apply(self, base: Sequence[str]) -> None:
        """Bring the tables to the model, or raise ``_Refused``."""
        import sqlalchemy as sa

        violations, unusable = self._broken_references()
        generated = self._generated_indexes()  # by their names of before a rename, which they keep
        self.rename()
        # A likely rename is made, too, so that one run finds every problem; with a problem nothing is kept.
        for old, new in self.ask_for_renamed_tables(self.differences()).items():
            self.rename_table(old, new)
        for table, old, new in self.ask_for_columns(self.differences()):
            self.op.alter_column(table, old, new_column_name=new)
        self.check_keys()
        self.check_lists()
        differences = self.differences()
        self._drop_tables(self.removed_tables(differences))
        self._rename_literals()
        self.ask_for_literals()
        self.ask_for_classes_of_rows()
        self.raise_problems(base)

        for entry in differences:
            if entry[0] == "add_column":
                self.op.add_column(entry[2], sa.Column(entry[3].name, entry[3].type, nullable=True))
        for (table, name), value in self.values.items():
            column = sa.column(name, self.model.tables[table].columns[_key(self.model, table, name)].type)
            self.connection.execute(sa.table(table, column).update().where(column.is_(None)).values({column: value}))
        self._describe(differences)
        self.converted += [column for table in self.model.tables.values() for column in table.columns
                           if _is_list(column) and column.name in self.columns(table.name)]
        self._warn_of_kept_columns()
        self._rebuild(self.tables_that_differ(differences), generated)
        self.metadata.create_all(self.connection)
        self._verify(violations, unusable)
        for column in self.converted:
            if _digits(column.type):  # 0.1 + 0.2 fits as 0.3, which a server stores; SQLite keeps all it is given
                stored = sa.column(column.name)
                self.connection.execute(sa.table(column.table.name, stored).update().where(
                    stored.is_not(None)).values({stored: sa.func.round(stored, column.type.scale)}))

    def _warn_of_kept_columns(self) -> None:
        for table in self.model.tables:
            for column in self.kept_columns(table) if self.columns(table) else ():
                path = f"{self.model.label(table)}.{column['name']}"
                self.warnings.append(f"{path} ({plural(self.count(table, column['name']), 'value')}) is not in the model, "
                                     f"and {self.done} left as it is: --drop {path} deletes it")

    def _describe(self, differences: Sequence[tuple]) -> None:
        """Say what differs besides the columns that are new or gone."""
        said = {entry[2] for entry in differences if entry[0] in ("add_column", "remove_column")}
        for entry in differences:
            if entry[0] == "add_table":
                self.changes.append(f"added {self.model.label(entry[1].name)}")
            elif entry[0] == "modify_type":
                column = self.model.tables[entry[2]].columns[_key(self.model, entry[2], entry[3])]
                self.converted.append(column)
                self.changes.append(f"changed {self.model.label(entry[2])}.{entry[3]} from {entry[5]} to "
                                    f"{column.type.compile(self.connection.dialect)}")
            elif entry[0] == "modify_nullable" and entry[6]:
                self.changes.append(f"{self.model.label(entry[2])}.{entry[3]} is optional now")
            else:
                continue
            said.add(_table_of(entry))
        for table in sorted(self.tables_that_differ(differences) - said):
            self.changes.append(f"updated the constraints and indexes of {self.model.label(table)}")

    def _rebuild(self, tables: Iterable[str], generated: set[str]) -> None:
        """Copy the rows of each table into one made as the generated code makes it; the indexes in ``generated``
        are not the user's.

        ``copy_from`` is that table, so Alembic's batch leaves nothing of the old one, neither its unnamed
        constraints nor a column that is gone; and the values are copied, not CAST, which turns 'abc' into 0.
        """
        import sqlalchemy as sa

        tables = sorted(tables)
        for name in tables:
            if self.connection.execute(sa.text("SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND "
                                               "lower(tbl_name) = lower(:name)"), {"name": name}).scalar():
                raise _Refused(f"the table {name} has a trigger, which 'besser migrate' would lose: drop it first, and "
                               "create it again after")
            for index in self._other_indexes(name):
                if index not in generated:
                    self.warnings.append(f"the index {index} of {self.model.label(name)} is not in the model, and "
                                         f"{self.done} dropped: create it again if you need it")
            table = self.model.tables[name].to_metadata(sa.MetaData())
            for column in self.kept_columns(name):
                table.append_column(sa.Column(column["name"], column["type"], nullable=column["nullable"], server_default=(
                    sa.text(f"({column['default']})".replace(":", "\\:")))))
            with self.op.batch_alter_table(name, recreate="always", copy_from=table):
                pass
        # Batch leaves out the indexes of a column with index=True. After every table is copied: a renamed table
        # keeps the names of its old indexes until then.
        for name in tables:
            for index in self.model.tables[name].indexes:
                index.create(self.connection)

    def _indexes(self, table: str) -> Iterator[tuple[str, tuple[str | None, ...], bool, bool]]:
        """The indexes of ``table`` made by a statement: name, columns (None for an expression), unique, partial."""
        import sqlalchemy as sa

        for name, unique, partial in self.connection.execute(sa.text(
                "SELECT name, \"unique\", partial FROM pragma_index_list(:table) WHERE origin = 'c' ORDER BY name"),
                {"table": table}).all():
            columns = self.connection.execute(
                sa.text("SELECT name FROM pragma_index_info(:name) ORDER BY seqno"), {"name": name}).scalars()
            yield name, tuple(columns), bool(unique), bool(partial)

    def _generated_indexes(self) -> set[str]:
        """The indexes the generated code made: one of each column that refers to another table, by its own name."""
        from sqlalchemy import inspect

        inspector = inspect(self.connection)
        return {name for table in inspector.get_table_names() for name, columns, unique, partial in self._indexes(table)
                if not unique and not partial and len(columns) == 1 and name == f"ix_{table}_{columns[0]}"
                and any(key["constrained_columns"] == [*columns] for key in inspector.get_foreign_keys(table))}

    def _other_indexes(self, table: str) -> list[str]:
        """The indexes of ``table`` in the database that the model has nothing like. One of a column that is gone is
        left out: the changes name the column."""
        model = self.model.tables[table]
        kept = {column.name for column in model.columns}
        same = {(tuple(column.name for column in index.columns), bool(index.unique)) for index in model.indexes}
        return [name for name, columns, unique, partial in self._indexes(table)
                if (partial or (columns, unique) not in same) and (len(columns) > 1 or columns[0] in {None, *kept})]

    def _drop_tables(self, removed: Sequence[Table]) -> None:
        for table in removed:
            label, rows, parents = self.old_label(table.name), self.count(table.name), self.key(table.name)[1]
            if self.answers.drop(label):
                for parent in parents & set(self.model.class_of):
                    # What the parent's table holds of these objects stays, as objects of the parent.
                    self._change_class_of_rows(parent, table.name,
                                               self.model.class_of[parent].polymorphic_identity or "")
                    self.changes.append(f"the objects of {label} are objects of {self.model.label(parent)} now")
                self.op.drop_table(table.name)
                self.changes.append(f"dropped {label} ({plural(rows, 'row')})")
            else:
                refers = {key.column.table.name for key in table.foreign_keys} & set(self.model.tables) if rows else ()
                self.warnings.append(
                    f"{table.name} ({plural(rows, 'row')}) is not a table of the model, and {self.done} left as it is"
                    + (f"; the application cannot delete what it refers to ({_names(self.model, refers)})"
                       if refers else "") + f": --drop {label} deletes it")

    def _rename_literals(self) -> None:
        """Change the values of an enumeration whose literal was renamed."""
        for path, new in self.answers.renames.items():
            owner, _, old = path.partition(".")
            columns = [column for column in self.model.enum_columns() if _enumeration(column).__name__ == owner]
            if not columns:
                continue
            literals = list(_enumeration(columns[0]).__members__)
            if new not in literals or old in literals:
                raise _Refused(f"--rename {path}={new}: " + (f"{owner} still has {old}" if old in literals else
                                                             f"{owner} has no literal {new}"))
            changed = sum((self._replace_in_lists if _is_list(column) else self._replace)(
                column.table.name, column.name, old, new) for column in columns if column.name in self.columns(column.table.name))
            if changed:
                self.answers.unused.discard(f"--rename {path}={new}")
                self.changes.append(f"renamed {path} to {new} in {plural(changed, 'row')}")

    # Checking the result.

    def _broken_references(self) -> tuple[list[tuple], set[str]]:
        """The rows that refer to a missing one, and the tables with a link to a column that is not unique, as BESSER 9.0
        made them for a class with an identifier below another: SQLite refuses to check these, and every row in them."""
        from sqlalchemy import inspect
        from sqlalchemy.exc import OperationalError

        broken, unusable = [], set()
        quote = self.connection.dialect.identifier_preparer.quote
        for name in inspect(self.connection).get_table_names():
            try:
                broken += self.connection.exec_driver_sql(f"PRAGMA foreign_key_check({quote(name)})").all()
            except OperationalError as exc:
                if "foreign key mismatch" not in str(exc):
                    raise
                unusable.add(name)
        return broken, unusable

    def _verify(self, violations: Sequence[tuple], unusable: set[str]) -> None:
        """Raise ``_Refused`` unless the tables are those of the model and every value can be read."""
        left = self.tables_that_differ(self.differences())
        if left:
            raise _Refused(f"the tables {', '.join(sorted(left))} still differ from {TABLES_FILE} after the changes",
                           exit_code=EXIT_FAILED)
        broken, unusable_now = self._broken_references()
        if unusable_now - unusable:
            raise _Refused(*(f"{self._any_label(table)} would refer to a column that is not unique"
                             for table in sorted(unusable_now - unusable)), exit_code=EXIT_FAILED)
        if len(broken) > len(violations):
            raise _Refused(*sorted({f"rows of {self._any_label(table)} would refer to {self._any_label(parent)} rows "
                                    "that do not exist" for table, _, parent, _ in broken}), exit_code=EXIT_FAILED)
        problems = [problem for column in self.converted if (problem := self._unreadable(column))]
        if problems:
            raise _Refused(*problems, exit_code=EXIT_FAILED)

    def _any_label(self, table: str) -> str:
        return self.model.label(table) if table in self.model.tables else self.old_label(table)

    def _unreadable(self, column: Column) -> str | None:
        """The first value of ``column`` the application could not read as its type, in words."""
        import sqlalchemy as sa

        raw = sa.type_coerce(column, sa.types.NullType())
        for value, in self.connection.execute(sa.select(raw).where(raw.is_not(None)).distinct()):
            if _is_list(column):
                if _as_list(value, column) is None:
                    return (f"{self.model.label(column.table.name)}.{column.name} holds {value!r}, which has a value that "
                            f"is no {column.type.of.__name__}: correct it in the database first, or keep the type")
                continue
            if (longest := _longest(column.type)) and len(str(value)) > longest:
                return (f"{self.model.label(column.table.name)}.{column.name} holds {value!r}, which has more than "
                        f"{longest} characters: correct the value in the database first, or keep the length")
            if not _fits(value, column.type, self.connection.dialect):
                return (f"{self.model.label(column.table.name)}.{column.name} holds {value!r}, which is no "
                        f"{column.type.python_type.__name__}: correct the value in the database first, or keep the type")
            if problem := _misfit(value, column.type):
                return self._too_many_digits(column, value, problem)
        return None

    def _too_many_digits(self, column: Column, value: Any, problem: str) -> str:
        return (f"{self.model.label(column.table.name)}.{column.name} holds {value}, which {problem}: correct the value "
                "in the database first, or keep the type")

    # Another database: the SQL.

    def sql(self, base: Sequence[str], dialect: str) -> list[str]:
        """The statements for a database server, which is only read."""
        import sqlalchemy as sa
        from alembic.autogenerate import produce_migrations
        from alembic.migration import MigrationContext
        from alembic.operations import Operations, ops

        printed = io.StringIO()
        context = MigrationContext.configure(dialect_name=dialect, opts={"as_sql": True, "output_buffer": printed})
        op = Operations(context)
        differences = self.differences()
        self.ask_for_renamed_tables(differences)
        self.ask_for_columns(differences)
        self.check_keys()
        for table in self.removed_tables(differences):
            self.answers.drop(self.old_label(table.name))
        if self.answers.renames or any("--rename" in answer for answer in self.asked):
            raise _Refused(*self.problems, "--rename is for an SQLite file: rename in the database first (ALTER TABLE "
                           "book RENAME TO volume; ALTER TABLE book RENAME COLUMN title TO name), then run this for "
                           "the rest")
        self.check_lists()
        for column in [self.model.tables[entry[2]].columns[_key(self.model, entry[2], entry[3])]
                       for entry in differences if entry[0] == "modify_type"]:
            if _digits(column.type):  # the server would round what does not fit, without a word
                self.problems += [self._too_many_digits(column, value, problem) for value, _ in self._values(
                    column.table.name, column.name) if (problem := _misfit(value, column.type))][:1]
        self.raise_problems(base)
        self._warn_of_kept_columns()

        def fill(table: str, column: str, type_: Any) -> None:
            filled = sa.column(column, type_)
            statement = sa.table(table, filled).update().where(filled.is_(None)).values(
                {filled: self.values[table, column]})
            literal = statement.compile(dialect=context.dialect, compile_kwargs={"literal_binds": True})
            printed.write(f"{literal};\n\n")

        def write(operation: Any) -> None:
            if isinstance(operation, ops.DropTableOp) and not self.answers.drop(self.old_label(operation.table_name)):
                self.warnings.append(f"{operation.table_name} is not a table of the model, and is left as it is: "
                                     f"--drop {self.old_label(operation.table_name)} deletes it")
            elif isinstance(operation, ops.ModifyTableOps) and operation.table_name not in self.model.tables:
                pass  # the indexes of a table that is left, or dropped with them
            elif hasattr(operation, "ops"):
                for inner in operation.ops:
                    write(inner)
            elif isinstance(operation, ops.AddColumnOp) and (operation.table_name, operation.column.name) in self.values:
                table, column = operation.table_name, operation.column
                op.add_column(table, sa.Column(column.name, column.type, nullable=True))
                fill(table, column.name, column.type)
                if not column.nullable:
                    op.alter_column(table, column.name, nullable=False, existing_type=column.type)
            else:
                if isinstance(operation, ops.AlterColumnOp) and (
                        operation.table_name, operation.column_name) in self.values:
                    key = operation.table_name, operation.column_name
                    fill(*key, self.model.tables[key[0]].columns[_key(self.model, *key)].type)
                op.invoke(operation)

        write(produce_migrations(self.context, self.metadata).upgrade_ops)
        self._describe(differences)
        return [statement for statement in printed.getvalue().split("\n\n") if statement.strip()]


def _table_of(entry: tuple) -> str:
    """The table a difference is about."""
    kind, subject = entry[0], entry[1]
    if kind.startswith("modify_") or kind in ("add_column", "remove_column"):
        return entry[2]
    return subject.name if kind in ("add_table", "remove_table") else subject.table.name


def _refers_to(column: Column) -> set[str]:
    return {key.target_fullname for key in column.foreign_keys}


def _own_columns(table: Table) -> set[str]:
    return {column.name for column in table.columns} - {"id", _CLASS_OF_ROW}


def _key(model: _Model, table: str, column: str) -> str:
    """The key SQLAlchemy has the column ``column`` under, which differs for a name that is reserved."""
    return next(candidate.key for candidate in model.tables[table].columns if candidate.name == column)


def _names(model: _Model, tables: Iterable[str]) -> str:
    return " and ".join(sorted(map(model.label, tables))) or "no class"


def _plain(condition: str) -> str:
    return "".join(condition.split()).replace('"', "")


def _is_list(column: Column) -> bool:
    """Whether an attribute holds several values: of the type _Several of sql_alchemy.py, a text with a JSON list."""
    return hasattr(column.type, "of")


def _several(value: Any) -> list:
    """The values in the text of a list; a text that is none is one value, saved while the attribute held one."""
    try:
        values = json.loads(value)
    except (TypeError, ValueError):
        return [value]
    return values if isinstance(values, list) else [value]


def _as_list(value: Any, column: Column) -> list | None:
    """The values that the application reads in ``value`` for an attribute with several; None when one is of another
    type."""
    try:
        values = column.type.process_result_value(value, None)
        column.type.process_bind_param(values, None)
    except (TypeError, ValueError, LookupError, OverflowError):
        return None
    return values


def _enumeration(column: Column) -> Any:
    """The enumeration of a column with one value of it, or with several; None for any other column."""
    of = getattr(column.type, "of", None)
    return of if hasattr(of, "__members__") else getattr(column.type, "enum_class", None)


def _shown(value: Any, column: Column) -> str:
    if _is_list(column):
        return column.type.process_bind_param(value, None)
    return repr(value.name if hasattr(value, "name") else value if isinstance(value, (int, float)) else str(value))


def _parsed(path: str, text: str, column: Column) -> Any:
    """The value ``--set`` gives ``column``, as its type."""
    from pydantic import TypeAdapter, ValidationError

    if _is_list(column):
        if (values := _as_list(text, column)) is None:
            raise _Refused(f"--set {path}={text}: not a value of {column.type.of.__name__}, nor a JSON list of them")
        return values
    kind = column.type.python_type
    if (longest := _longest(column.type)) and len(text) > longest:
        raise _Refused(f"--set {path}={text}: more than {longest} characters")
    try:
        value = TypeAdapter(kind).validate_strings(text)
    except ValidationError as exc:
        raise _Refused(f"--set {path}={text}: not a value of {kind.__name__} "
                       f"({exc.errors()[0]['msg'].lower()})") from exc
    if problem := _misfit(value, column.type):
        raise _Refused(f"--set {path}={text}: it {problem}")
    return value


def _digits(type_: Any) -> tuple[int, int] | None:
    """The precision and scale of a column of the type _Decimal of sql_alchemy.py; None for any other."""
    scale = getattr(type_, "scale", None)
    return None if scale is None else (type_.precision, scale)


def _misfit(value: Any, type_: Any) -> str | None:
    """What is wrong with ``value`` as a number with the digits of ``type_``; None when it fits."""
    digits = _digits(type_)
    try:
        if digits is None or fits_decimal(value, *digits):
            return None
    except ArithmeticError:  # a text that is no number
        pass
    return f"does not fit {digits[0]} digits with {digits[1]} after the point"


def _longest(type_: Any) -> int | None:
    """How many characters a text of ``type_`` can have. SQLite takes more, and the application would not."""
    import sqlalchemy as sa

    return type_.length if isinstance(type_, sa.String) and not isinstance(type_, sa.Enum) else None


def _fits(value: Any, type_: Any, dialect: Any) -> bool:
    """Whether the stored ``value`` is read as a value of ``type_``."""
    import sqlalchemy as sa

    if isinstance(type_, sa.Boolean):
        return value in (0, 1)  # any other number is read as true
    read = type_.dialect_impl(dialect).result_processor(dialect, None)
    try:
        return isinstance(read(value) if read else value, type_.python_type)
    except NotImplementedError:  # a type that takes any value
        return True
    except (TypeError, ValueError, LookupError):
        return False


# ── the command ─────────────────────────────────────────────────────────────

def _sqlite_file(folder: Path, url: Any) -> Path:
    """The file the application in ``folder`` reads; it can be missing."""
    if url.database in (None, "", ":memory:"):
        raise _Refused("DATABASE_URL names a database in memory, which there is nothing to keep of")
    file = folder / url.database
    if not file.is_file():
        others = [path.as_posix() for path in sorted(file.parent.glob(f"*{file.suffix}")) if BACKUP not in path.name]
        if others:
            raise _Refused(f"there is no {file.as_posix()}, and {', '.join(others)} is there: a renamed model reads "
                           "another file, so give it that name first")
    return file


def _sqlite_engine(file: Path) -> Engine:
    from sqlalchemy import NullPool, create_engine

    def connect() -> sqlite3.Connection:
        # No implicit transactions, and references checked at the end: a table is dropped and made again.
        connection = sqlite3.connect(file, isolation_level=None, timeout=_LOCK_SECONDS)
        connection.execute("PRAGMA foreign_keys = OFF")
        return connection

    return create_engine("sqlite://", creator=connect, poolclass=NullPool)


def _copy_database(source: Path, target: Path) -> None:
    """A copy through SQLite, which takes in what a journal beside the file holds."""
    target.touch(mode=0o600)
    with contextlib.closing(sqlite3.connect(source)) as read, contextlib.closing(sqlite3.connect(target)) as write:
        read.backup(write)
    shutil.copymode(source, target)


def _migrate_file(file: Path, module: types.ModuleType, answers: _Answers, base: Sequence[str],
                  dry_run_of: str = "") -> tuple[_Migration, Path | None]:
    """Migrate the SQLite ``file`` in one transaction. The copy made before it stays when anything changed;
    there is none when ``file`` is a copy itself, to try the change ``dry_run_of``."""
    from sqlalchemy.exc import DatabaseError

    backup = None
    engine = _sqlite_engine(file)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")  # nobody writes between the copy and the end
            if not dry_run_of:
                number = 1
                while (backup := file.with_name(f"{file.stem}{BACKUP}{number}{file.suffix}")).exists():
                    number += 1
                _copy_database(file, backup)
            migration = _Migration(connection, _Model(module.Base), module.Base.metadata, answers, bool(dry_run_of))
            migration.apply(base)
            connection.commit()
            changed = bool(migration.changes)
            if backup and not changed:
                backup.unlink()
            return migration, backup if changed else None
    except BaseException as exc:  # the connection was closed, which rolls back
        if backup:
            backup.unlink(missing_ok=True)
        if not isinstance(exc, DatabaseError):
            raise
        said = str(exc.orig).replace("_alembic_tmp_", "")
        if "not a database" in said:
            raise exc.orig
        if "locked" in said:
            raise _Refused(f"{file.as_posix()} is in use: stop the application first") from exc
        raise _Refused(f"{dry_run_of or file.as_posix()}: the database refuses the change ({said}); nothing was changed",
                       exit_code=EXIT_FAILED) from exc


def _migrate_server(module: types.ModuleType, answers: _Answers, base: Sequence[str],
                    dry_run: bool) -> tuple[_Migration, list[str]]:
    from sqlalchemy.exc import SQLAlchemyError

    name = _described(module.engine.url)
    if not dry_run:
        raise _Refused(f"'besser migrate' changes SQLite files only, and the application uses {name}: --dry-run prints "
                       "the SQL for it, to review and run yourself")
    try:
        with module.engine.connect() as connection:
            migration = _Migration(connection, _Model(module.Base), module.Base.metadata, answers)
            return migration, migration.sql(base, module.engine.url.get_backend_name())
    except SQLAlchemyError as exc:  # its message can name the host and the user
        raise _Refused(f"cannot read {name} ({type(exc).__name__})", exit_code=EXIT_FAILED) from None


def _pairs(name: str, words: Sequence[str]) -> dict[str, str]:
    pairs = {}
    for word in words:
        path, equals, value = word.partition("=")
        if not path or not equals or (name == "--rename" and not value) or (name == "--set" and "." not in path):
            raise _Refused(f"{name} {word}: write " + ("Book.title=name, or Book=Volume" if name == "--rename" else
                                                       "Book.pages=0"))
        # The new name alone, also when it is written with its class.
        pairs[path] = value.rpartition(".")[2] if name == "--rename" else value
    return pairs


def run(args: argparse.Namespace) -> Result:
    """Migrate the database of the output ``args`` names; see the module."""
    data: dict[str, Any] = {"dry_run": args.dry_run}
    base = ["besser", "migrate", *([args.output] if args.output else []),
            *(["-c", args.config] if args.config != CONFIG_FILENAME else [])]
    try:
        answers = _Answers(_pairs("--rename", args.rename), args.drop, _pairs("--set", args.set))
        output, _ = _find_output(args.output, args.config, "migrate",
                                 lambda entry: _backend_folder(Path(entry.output_dir)) is not None)
        folder = _backend_folder(output)
        if folder is None:
            raise _Refused(f"{output.as_posix()} has no {TABLES_FILE}: 'besser migrate' is for the database of a "
                           "'backend', or of the backend of a 'web_app'")
        data["output_dir"] = output.as_posix()
        try:
            import alembic  # noqa: F401
        except ImportError as exc:
            raise _Refused(f"besser migrate needs the alembic package, which is not installed: {MIGRATE_EXTRA}") from exc
        with _quiet(), _generated_code(folder) as module:
            url = module.engine.url
            if url.get_backend_name() != "sqlite":
                data["database"] = _described(url)
                migration, data["sql"] = _migrate_server(module, answers, base, args.dry_run)
                return _report(args, data, migration, None)
            file = _sqlite_file(folder, url)
            data["database"] = file.as_posix()
            app = folder.parent if folder.name == "backend" else folder.resolve().parent
            if not file.is_file():
                data.update(changes=[], backup=None)
                return Result(command="migrate", data=data, text=(
                    f"There is no {file.as_posix()}: nothing to migrate, the application makes it when it starts."),
                    warnings=[f"with Docker, this app has another database. {migration_in_docker(app)}"]
                    if _is_web_app(app) else [])
            if not args.dry_run:
                result = _report(args, data, *_migrate_file(file, module, answers, base))
                if _is_web_app(app):
                    result.warnings.append(
                        "with Docker, this app has its database in a volume, and not in this file. The volume gets this "
                        "change only if you copied the file out of it just before, and copy it back now, in "
                        f"{'this folder' if app == Path() else app.as_posix()}: docker compose cp backend/data/. "
                        "backend:/app/data")
                return result
            with tempfile.TemporaryDirectory(prefix="besser_migrate_") as scratch:
                copy = Path(scratch, file.name)
                _copy_database(file, copy)
                migration, _ = _migrate_file(copy, module, answers, base, dry_run_of=data["database"])
                return _report(args, data, migration, None)
    except _Refused as exc:
        return Result(command="migrate", exit_code=exc.exit_code, errors=list(exc.args), data=data)
    except _CannotRun as exc:
        return failure("migrate", str(exc), data=data, cause=exc)
    except sqlite3.DatabaseError as exc:
        return failure("migrate", f"{data['database']} is not a database SQLite can read ({exc})", data=data)


def _report(args: argparse.Namespace, data: dict[str, Any], migration: _Migration, backup: Path | None) -> Result:
    changes, database = migration.changes, data["database"]
    data.update(changes=changes, backup=backup.as_posix() if backup else None)
    result = Result(command="migrate", warnings=migration.warnings, data=data)
    if not changes:
        result.text = f"{database} has the tables of the model: nothing to migrate."
    elif "sql" in data:
        result.text = "\n".join([f"-- {database}: nothing was changed. Review this SQL, and run it on a copy first.",
                                 "-- Literals of enumerations and rules of the model (CHECK) are not compared here.",
                                 *data["sql"]])
        result.text_is_result = True
    else:
        head = (f"Dry run, nothing was changed. Migrating {database} would make "
                f"{plural(len(changes), 'change')}:" if args.dry_run else
                f"Migrated {database} ({plural(len(changes), 'change')}); as it was before: {backup.as_posix()}")
        result.text = "\n".join([head, *(f"  {change}" for change in changes)])
        result.brief = "" if args.dry_run else head
    if backup:
        result.files = [database, backup.as_posix()]
    return result


def add_parser(add_command: Callable[[str, str, str], argparse.ArgumentParser]) -> None:
    """Declare the arguments of ``besser migrate``."""
    parser = add_command(
        "migrate", "bring the database of a generated backend to the changed model, keeping its rows",
        "Change the tables of a generated backend's SQLite file (data/*.db, or the one DATABASE_URL names) to those\n"
        "of its model, and keep the rows. Run it after 'besser apply', with the application stopped. The file is\n"
        "copied beside itself first; when anything fails it stays as it was.\n\n"
        "A database does not tell a rename from a removal. When values would be lost, or are missing, nothing is\n"
        "changed and the error is the command to run:\n\n"
        "  besser migrate --rename Book=Volume --rename Volume.title=name --set Volume.pages=0 --drop Volume.note\n\n"
        "For another database than SQLite, --dry-run prints the SQL to run yourself.\n\n"
        f"Needs Alembic ({MIGRATE_EXTRA}).\n\n"
        "The generated sql_alchemy.py, and the code you added to it, is EXECUTED, with your permissions.",
    )
    parser.add_argument("output", nargs="?", metavar="OUTPUT",
                        help=f"an output folder, or the NAME of an [output.NAME] table of {CONFIG_FILENAME} "
                             "(default: its only output with a database)")
    parser.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                        help="what has a new name in the model: a class (Book=Volume), an attribute or association end "
                             "(Book.title=name), a literal (Genre.SCIFI=SCIENCE_FICTION), an association "
                             "(book_authors=book_writers); repeat it")
    parser.add_argument("--drop", action="append", default=[], metavar="PATH",
                        help="delete the values of an attribute or association end (Book.note) or the rows of a class "
                             "(Book) the model does not have any more; repeat it")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                        help="the value of a new or newly required attribute in the rows without one (Book.pages=0); "
                             "repeat it")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would change, tried on a copy, and change nothing")
    parser.add_argument("-c", "--config", default=CONFIG_FILENAME, metavar="FILE",
                        help=f"the configuration file (default: {CONFIG_FILENAME} in the current directory)")
