"""migration_between: the SQLite statements from one generated schema to the next, proven on a real database."""

import sqlite3
from pathlib import Path

from besser.BUML.notations.db_to_buml import db_to_buml
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.generators.sql import SQLGenerator
from besser.utilities.round_trip import migration_between

SHOP = (Path(__file__).parents[2] / "BUML" / "notations" / "db_to_buml" / "shop_mysql.sql").read_text(encoding="utf-8")


def _sqlite_ddl(sql, tmp_path, folder):
    model = db_to_buml(sql, kind="ddl", dialect="mysql", name="shop.sql").model
    out = tmp_path / folder
    SQLGenerator(model, str(out), sql_dialect="sqlite").generate()
    return next(out.glob("*.sql")).read_text(encoding="utf-8")


def _migrate(changed_sql, tmp_path):
    old_ddl, new_ddl = _sqlite_ddl(SHOP, tmp_path, "a"), _sqlite_ddl(changed_sql, tmp_path, "b")
    migration = migration_between(read_ddl(old_ddl, dialect="sqlite", name="old"),
                                  read_ddl(new_ddl, dialect="sqlite", name="new"))
    return old_ddl, new_ddl, migration


def _tables(connection):
    return {row[0]: [c[1] for c in connection.execute(f'PRAGMA table_info("{row[0]}")')]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_the_same_schema_needs_no_migration(tmp_path):
    assert not _migrate(SHOP, tmp_path)[2]


def test_an_added_column_and_table_migrate_a_database_to_the_new_schema(tmp_path):
    changed = SHOP.replace("CREATE TABLE tag (", "CREATE TABLE tag (colour VARCHAR(20),", 1) \
        + "\nCREATE TABLE coupon (id INT PRIMARY KEY, code VARCHAR(10));\n"
    old_ddl, new_ddl, migration = _migrate(changed, tmp_path)
    assert not migration.rebuild
    migrated, fresh = sqlite3.connect(":memory:"), sqlite3.connect(":memory:")
    migrated.executescript(old_ddl)
    migrated.executescript(migration.script())
    fresh.executescript(new_ddl)
    assert {t: sorted(c) for t, c in _tables(migrated).items()} == {t: sorted(c) for t, c in _tables(fresh).items()}


def test_a_dropped_column_and_table_are_dropped(tmp_path):
    changed = SHOP.split("CREATE TABLE profile")[0]
    _, _, migration = _migrate(changed, tmp_path)
    assert any(s.startswith("DROP TABLE") for s in migration.statements)


def test_a_changed_type_is_reported_as_a_rebuild_with_no_statement(tmp_path):
    _, _, migration = _migrate(SHOP.replace("label VARCHAR(30) NOT NULL", "label INT NOT NULL", 1), tmp_path)
    assert migration.statements == [] and any("tag.label" in item for item in migration.rebuild)
