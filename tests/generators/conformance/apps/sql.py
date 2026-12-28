import json
import sqlite3

from besser.BUML.metamodel.structural import AssociationClass
from besser.generators.sql import SQLGenerator
from tests.generators.conformance.app import NotMeaningful, Refused, from_json, is_link, to_json
from tests.generators.conformance.records import StoredApp, check_column


def written(value):
    """Several values are the text of a JSON list."""
    return json.dumps(to_json(value)) if isinstance(value, list) else value


class SQLApp(StoredApp):
    """The tables, used with plain SQL: one INSERT per table a record has a row in."""

    def start(self):
        SQLGenerator(self.model, output_dir=str(self.folder)).generate()
        self.database = sqlite3.connect(":memory:")
        self.database.execute("PRAGMA foreign_keys=ON")
        self.database.executescript((self.folder / "tables_sqlite.sql").read_text(encoding="utf-8"))
        self.columns = {table: {row[1]: row[2] for row in self.database.execute(f'PRAGMA table_info("{table}")')}
                        for table, in self.database.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.keys = {table: [row[1] for row in self.database.execute(f'PRAGMA table_info("{table}")') if row[5]]
                     for table in self.columns}

    def stop(self):
        self.database.close()

    def tables(self, cls):
        """The tables that hold a record of the class, the outermost parent first."""
        class_ = self.class_(cls)
        lineage = sorted({class_, *class_.all_parents()}, key=lambda c: (len(c.all_parents()), c.name))
        return [c.name.lower() for c in lineage if c.name.lower() in self.columns]

    def execute(self, statement, values=()):
        try:
            with self.database:
                return self.database.execute(statement, values)
        except sqlite3.IntegrityError as error:
            raise Refused(str(error)) from None

    def insert(self, table, row):
        for column, value in row.items():
            check_column(self.columns[table][column], written(value))
        names = ", ".join(f'"{name}"' for name in row)
        statement = (f'INSERT INTO "{table}" ({names}) VALUES ({", ".join("?" * len(row))})' if row
                     else f'INSERT INTO "{table}" DEFAULT VALUES')
        return self.execute(statement, [to_json(written(value)) for value in row.values()]).lastrowid

    def make(self, cls, **values):
        class_ = self.class_(cls)
        if class_.is_abstract:
            raise Refused(f"nothing says which {cls} it is")
        tables, rest, key = self.tables(cls), dict(values), None
        for name, value in values.items():
            if is_link(self.member(cls, name)) and not isinstance(value, list):
                rest[f"{name}_id"] = rest.pop(name).key
        for table in tables:
            row = {name: rest.pop(name) for name in list(rest) if name in self.columns[table]}
            if "type_spec" in self.columns[table]:
                row["type_spec"] = cls.lower()
            if key is not None:
                row["id"] = key
            inserted = self.insert(table, row)
            keys = self.keys[table]
            if key is None:
                key = inserted if len(keys) == 1 and keys[0] not in row else (
                    row[keys[0]] if len(keys) == 1 else tuple(row[name] for name in keys))
        record = self.record(cls, key)
        for name, links in rest.items():
            for other in links:
                self.link(record, self.member(cls, name), other)
        return record

    def link(self, record, end, other):
        opposite, joined = end.opposite_end(), end.owner.name.lower()
        if joined in self.columns:
            self.insert(joined, {end.name: other.key, opposite.name: record.key})
        else:
            table = next(t for t in self.tables(other.cls) if f"{opposite.name}_id" in self.columns[t])
            self.execute(f'UPDATE "{table}" SET "{opposite.name}_id" = ? WHERE {self.where(table)}',
                         [record.key, other.key])

    def where(self, table):
        return " AND ".join(f'"{name}" = ?' for name in self.keys[table])

    @staticmethod
    def key_values(record):
        return record.key if isinstance(record.key, tuple) else (record.key,)

    def read(self, table, column, record):
        return self.database.execute(f'SELECT "{column}" FROM "{table}" WHERE {self.where(table)}',
                                     self.key_values(record)).fetchone()[0]

    def get(self, record, name):
        member, tables = self.member(record.cls, name), self.tables(record.cls)
        if not is_link(member):
            table = next(t for t in tables if name in self.columns[t])
            value = self.read(table, name, record)
            return from_json(member, json.loads(value or "[]") if member.multiplicity.max > 1 else value)
        column = f"{name}_id"
        table = next((t for t in tables if column in self.columns[t]), None)
        if table:
            key = self.read(table, column, record)
            return None if key is None else self.record(member.type.name, key)
        opposite, joined = member.opposite_end(), member.owner.name.lower()
        link_class = next((c for c in self.model.get_classes()
                           if isinstance(c, AssociationClass) and c.association is member.owner), None)
        if joined in self.columns and not link_class:
            query = f'SELECT "{name}" FROM "{joined}" WHERE "{opposite.name}" = ?'
        elif link_class:
            query = f'SELECT "{column}" FROM "{link_class.name.lower()}" WHERE "{opposite.name}_id" = ?'
        else:
            other = next(t for t in self.tables(member.type.name) if f"{opposite.name}_id" in self.columns[t])
            query = f'SELECT "{self.keys[other][0]}" FROM "{other}" WHERE "{opposite.name}_id" = ?'
        found = [self.record(member.type.name, key) for key, in self.database.execute(query, [record.key])]
        return found if member.multiplicity.max > 1 else next(iter(found), None)

    def delete(self, record):
        for table in reversed(self.tables(record.cls)):
            self.execute(f'DELETE FROM "{table}" WHERE {self.where(table)}', self.key_values(record))

    def exists(self, record):
        table = self.tables(record.cls)[0]
        return self.database.execute(f'SELECT 1 FROM "{table}" WHERE {self.where(table)}',
                                     self.key_values(record)).fetchone() is not None

    def all(self, cls):
        table = self.tables(cls)[-1]
        return [self.record(cls, key) for key, in
                self.database.execute(f'SELECT "{self.keys[table][0]}" FROM "{table}" ORDER BY rowid')]

    def change(self, record, **values):
        raise NotMeaningful  # who may change a column is a matter of grants

    def offers(self, cls, name):
        raise NotMeaningful  # a foreign key is followed either way, and a table has no methods

    def shows_publicly(self, record, name):
        raise NotMeaningful

    def keeps_link(self, association, ends):
        table = association.lower()
        if table not in self.columns:
            return False
        columns = {name if name in self.columns[table] else f"{name}_id": record.key for name, record in ends.items()}
        self.insert(table, columns)
        return self.database.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] == 1
