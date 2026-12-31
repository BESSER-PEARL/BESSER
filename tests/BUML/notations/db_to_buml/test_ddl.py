"""db_to_buml: a schema read from a ``.sql`` dump, with sqlglot, gives the snapshot a live read gives."""

import dataclasses
import logging
import os
import sqlite3
from pathlib import Path

import pytest

from besser.BUML.notations.db_to_buml import DeviationKind, DeviationLimit, SchemaSnapshot, db_to_buml, read_ddl, read_live

SHOP_MYSQL = (Path(__file__).parent / "shop_mysql.sql").read_text(encoding="utf-8")
MYSQL_URL = os.environ.get("BESSER_TEST_MYSQL_URL")

SQLITE_SCHEMA = """
CREATE TABLE customer (
    id INTEGER PRIMARY KEY,
    name VARCHAR(50) NOT NULL,
    email TEXT UNIQUE,
    vip BOOLEAN DEFAULT 0
);
CREATE TABLE "order" (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    total DECIMAL(10, 2),
    FOREIGN KEY (customer_id) REFERENCES customer (id) ON DELETE CASCADE
);
CREATE TABLE order_product (
    order_id INTEGER, product_id INTEGER,
    PRIMARY KEY (order_id, product_id),
    FOREIGN KEY (order_id) REFERENCES "order" (id)
);
CREATE TABLE product (id INTEGER PRIMARY KEY, title TEXT, data JSON);
CREATE INDEX ix_product_title ON product (title);
CREATE VIEW vip_customer AS SELECT * FROM customer WHERE vip = 1;
"""


UNNAMED_IN_A_DUMP = ("ForeignKeyInfo", "UniqueInfo")


def _spelling(name, value):
    """The spellings MySQL itself changes when it stores a schema, which a dump cannot know: it reports a
    default as text (``'0'`` for ``0``) and a check with backticks and outer parentheses, and it names an
    unnamed unique constraint or foreign key (``email``, ``customer_tag_ibfk_1``)."""
    if name == "default" and isinstance(value, str):
        return value.strip("'")
    if name == "sqltext":
        value = value.replace("`", "").strip()
        return value[1:-1] if value.startswith("(") and value.endswith(")") else value
    return value


def _content(value):
    """A snapshot without where each item was read, the schema name (a dump names none, SQLite says
    ``main``) and the names MySQL gives to unnamed constraints; a dump and a database differ in nothing else."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        skipped = ("source", "views", "unread", "schema")
        if type(value).__name__ in UNNAMED_IN_A_DUMP:
            skipped += ("name",)
        return {f.name: _spelling(f.name, _content(getattr(value, f.name))) for f in dataclasses.fields(value)
                if f.name not in skipped}
    if isinstance(value, tuple):
        return [_content(item) for item in value]
    return value


def _table(snapshot: SchemaSnapshot, name: str):
    return next(t for t in snapshot.tables if t.name == name)


def test_a_mysql_dump_gives_tables_columns_and_constraints():
    snapshot = read_ddl(SHOP_MYSQL)
    assert snapshot.dialect == "mysql"
    assert [t.name for t in snapshot.tables] == [
        "customer", "customer_tag", "order", "order_line", "product", "profile", "tag"]
    customer = _table(snapshot, "customer")
    columns = {c.name: c for c in customer.columns}
    assert customer.primary_key == ("id",) and not columns["id"].nullable and columns["id"].type == "INTEGER UNSIGNED"
    assert columns["name"].comment == "full name" and customer.comment == "people who buy"
    assert columns["vip"].type == "TINYINT(1)" and columns["vip"].default == "0"
    assert columns["status"].enum_values == ("active", "on_hold", "closed") and columns["status"].default == "'active'"
    assert [u.columns for u in customer.unique_constraints] == [("email",)]
    (fk,) = customer.foreign_keys
    assert (fk.name, fk.columns, fk.referred_table, fk.referred_columns, fk.on_delete) == (
        "fk_customer_referrer", ("referred_by",), "customer", ("id",), "SET NULL")
    assert [(c.name, c.sqltext) for c in _table(snapshot, "order").checks] == [("chk_total", "total >= 0")]
    product = _table(snapshot, "product")
    assert product.primary_key == ("sku", "region") and [i.columns for i in product.indexes] == [("title",)]
    assert {fk.columns for fk in _table(snapshot, "order_line").foreign_keys} == {("order_id",), ("sku", "region")}
    assert [v.object for v in snapshot.views] == ["vip_customer"]


def test_every_item_records_the_line_of_the_dump_it_came_from():
    snapshot = read_ddl(SHOP_MYSQL, name="shop_mysql.sql")
    assert _table(snapshot, "customer").source.line == 4 and _table(snapshot, "order").source.line == 14
    status = next(c for c in _table(snapshot, "customer").columns if c.name == "status")
    assert (status.source.kind, status.source.uri, status.source.line) == ("ddl", "shop_mysql.sql", 9)
    assert _table(snapshot, "order").foreign_keys[0].source.line == 20
    assert snapshot.views[0].line == 58


def test_a_dump_gives_the_snapshot_a_live_sqlite_database_gives(tmp_path):
    path = tmp_path / "shop.db"
    connection = sqlite3.connect(path)
    connection.executescript(SQLITE_SCHEMA)
    connection.close()
    assert _content(read_ddl(SQLITE_SCHEMA, "sqlite")) == _content(read_live(path))


@pytest.mark.skipif(not MYSQL_URL, reason="set BESSER_TEST_MYSQL_URL to a MySQL holding shop_mysql.sql")
def test_a_dump_gives_the_snapshot_a_live_mysql_database_gives():
    assert _content(read_ddl(SHOP_MYSQL)) == _content(read_live(MYSQL_URL))


def test_a_mysql_dump_writes_a_columns_charset_and_collation_as_the_live_reader_does():
    from sqlalchemy.dialects import mysql
    from besser.BUML.notations.db_to_buml.extractors.live import _type_text
    snapshot = read_ddl("CREATE TABLE t (a VARCHAR(40) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin, "
                        "b CHAR(3) COLLATE latin1_swedish_ci, c VARCHAR(5));")
    dialect = mysql.dialect()
    assert [c.type for c in snapshot.tables[0].columns] == [
        _type_text(mysql.VARCHAR(40, charset="utf8mb4", collation="utf8mb4_bin"), dialect),
        _type_text(mysql.CHAR(3, collation="latin1_swedish_ci"), dialect),
        _type_text(mysql.VARCHAR(5), dialect),
    ]


def test_the_same_dump_gives_the_same_snapshot():
    assert read_ddl(SHOP_MYSQL) == read_ddl(SHOP_MYSQL)


def test_alter_table_and_create_index_add_to_the_table_they_name():
    snapshot = read_ddl("""
        CREATE TABLE parent (id INT PRIMARY KEY);
        CREATE TABLE child (id INT PRIMARY KEY, parent_id INT, code VARCHAR(5));
        ALTER TABLE child ADD CONSTRAINT fk_child_parent FOREIGN KEY (parent_id) REFERENCES parent (id)
            ON DELETE CASCADE ON UPDATE SET NULL;
        CREATE UNIQUE INDEX ux_code ON child (code);
        CREATE INDEX ix_pair ON child (code, parent_id);
    """)
    child = _table(snapshot, "child")
    (fk,) = child.foreign_keys
    assert (fk.name, fk.on_delete, fk.on_update) == ("fk_child_parent", "CASCADE", "SET NULL")
    assert [(u.name, u.columns) for u in child.unique_constraints] == [("ux_code", ("code",))]
    assert [(i.name, i.columns) for i in child.indexes] == [("ix_pair", ("code", "parent_id"))]


def test_a_reference_without_columns_points_at_the_primary_key():
    snapshot = read_ddl("CREATE TABLE p (a INT, b INT, PRIMARY KEY (a, b));"
                        "CREATE TABLE c (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p);", "postgresql")
    assert _table(snapshot, "c").foreign_keys[0].referred_columns == ("a", "b")
    assert snapshot.dialect == "postgresql"


def test_a_dump_with_session_setup_and_rows_reads_its_tables_without_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        snapshot = read_ddl("""
            /*!40101 SET NAMES utf8 */;
            DROP TABLE IF EXISTS `t`;
            CREATE TABLE `t` (`id` int NOT NULL, PRIMARY KEY (`id`)) ENGINE=InnoDB;
            INSERT INTO `t` VALUES (1);
            LOCK TABLES `t` WRITE;
            UNLOCK TABLES;
        """)
    assert [t.name for t in snapshot.tables] == ["t"]
    assert not [r for r in caplog.records if r.name.startswith("besser")]


def test_a_statement_that_is_not_read_is_logged(caplog):
    with caplog.at_level(logging.WARNING):
        read_ddl("CREATE TABLE t (id INT PRIMARY KEY);"
                 "CREATE TRIGGER trg BEFORE INSERT ON t FOR EACH ROW SET NEW.id = 1;")
    assert any("CREATE TRIGGER" in record.getMessage() for record in caplog.records)


def test_text_that_is_not_sql_and_an_unknown_dialect_are_refused():
    with pytest.raises(ValueError, match="could not be parsed"):
        read_ddl("CREATE TABLE (")
    with pytest.raises(ValueError, match="Unknown SQL dialect"):
        read_ddl("CREATE TABLE t (id INT);", "oracle")


def test_a_dump_is_recovered_to_a_valid_model_and_trace():
    result = db_to_buml(SHOP_MYSQL, kind="ddl", model_name="shop", name="shop_mysql.sql")
    assert result.model.validate(raise_exception=False)["success"]
    assert result.trace.validate(raise_exception=False)["success"]
    assert {(deviation.kind, deviation.source.object) for deviation in result.deviations} >= {
        (DeviationKind.TYPE_DETAIL, "customer.id"), (DeviationKind.VIEW, "vip_customer")}
    assert any(deviation.source.line == 58 for deviation in result.deviations)  # a deviation points at the line of the dump


@pytest.mark.parametrize("suffix", [".sqlite3", ".db3"])
def test_the_other_sqlite_suffixes_are_a_file(tmp_path, suffix):
    path = tmp_path / f"shop{suffix}"
    connection = sqlite3.connect(path)
    connection.executescript("CREATE TABLE a (id INTEGER PRIMARY KEY);")
    connection.close()
    assert [t.name for t in read_live(str(path)).tables] == ["a"]


def test_a_connection_string_can_come_from_an_environment_variable(tmp_path, monkeypatch):
    path = tmp_path / "shop.db"
    connection = sqlite3.connect(path)
    connection.executescript("CREATE TABLE a (id INTEGER PRIMARY KEY);")
    connection.close()
    monkeypatch.setenv("BESSER_TEST_DB_URL", f"sqlite:///{path}")
    assert [t.name for t in read_live("env:BESSER_TEST_DB_URL").tables] == ["a"]
    monkeypatch.delenv("BESSER_TEST_DB_URL")
    with pytest.raises(ValueError, match="BESSER_TEST_DB_URL' is not set"):
        read_live("env:BESSER_TEST_DB_URL")


def test_a_deviation_says_which_part_lacks_it():
    result = db_to_buml(SHOP_MYSQL, kind="ddl", model_name="shop")
    limit = {(deviation.kind, deviation.source.object): deviation.limit for deviation in result.deviations}
    assert limit[(DeviationKind.VIEW, "vip_customer")] == DeviationLimit.MODEL
    assert limit[(DeviationKind.COMMENT, "customer.name")] == DeviationLimit.GENERATOR
    assert limit[(DeviationKind.UNIQUE, "customer.unique(email)")] is None


def test_a_statement_that_is_not_read_is_a_deviation_with_its_line():
    result = db_to_buml(
        "CREATE TABLE t (id INT PRIMARY KEY);\n"
        "CREATE TRIGGER trg BEFORE INSERT ON t FOR EACH ROW SET NEW.id = 1;\n"
        "ALTER TABLE t ADD COLUMN extra INT;\n"
        "CREATE INDEX ix ON missing (a);\n", kind="ddl", model_name="m")
    unread = [deviation for deviation in result.deviations if deviation.kind == DeviationKind.NOT_READ]
    assert [(deviation.source.line, deviation.limit) for deviation in unread] == [(2, None), (3, None), (4, None)]
    assert "CREATE TRIGGER" in unread[0].source.object and "extra INT" in unread[1].source.object


def test_a_delimiter_block_is_kept_as_unread_and_the_tables_around_it_are_read():
    """A mysqldump holds triggers and routines in ``DELIMITER`` blocks, which sqlglot cannot split."""
    dump = (
        "CREATE TABLE a (id INT PRIMARY KEY);\n"
        "DELIMITER ;;\n"
        "CREATE TRIGGER t AFTER INSERT ON a FOR EACH ROW BEGIN\n"
        "  UPDATE a SET id = id; END ;;\n"
        "DELIMITER ;\n"
        "CREATE TABLE b (id INT PRIMARY KEY, a_id INT, FOREIGN KEY (a_id) REFERENCES a (id));\n"
        "DELIMITER //\n"
        "CREATE PROCEDURE p() BEGIN SELECT 1; END //\n"
        "DELIMITER ;\n"
    )
    snapshot = read_ddl(dump)
    assert [table.name for table in snapshot.tables] == ["a", "b"]
    assert [(ref.line, ref.object.split()[1]) for ref in snapshot.unread] == [(3, "TRIGGER"), (8, "PROCEDURE")]
    assert [table.source.line for table in snapshot.tables] == [1, 6]


def test_a_unique_with_a_foreign_key_column_says_so():
    result = db_to_buml(
        "CREATE TABLE p (id INT PRIMARY KEY);"
        "CREATE TABLE c (id INT PRIMARY KEY, d INT NOT NULL, p_id INT NOT NULL, UNIQUE (d, p_id), "
        "FOREIGN KEY (p_id) REFERENCES p (id));", kind="ddl", model_name="m")
    unique = [d for d in result.deviations if d.kind == DeviationKind.UNIQUE]
    assert len(unique) == 1 and "p_id is a foreign key column" in unique[0].detail


def test_a_nullable_column_that_becomes_mandatory_is_not_explained_by_an_unrelated_deviation():
    """The table has a renamed foreign key (a deviation of its own); that must not explain a changed nullability."""
    from besser.BUML.notations.db_to_buml.fidelity import check_fidelity, unexplained
    source = ("CREATE TABLE p (id INT PRIMARY KEY);"
              "CREATE TABLE c (id INT PRIMARY KEY, email TEXT UNIQUE, parent INT, "
              "FOREIGN KEY (parent) REFERENCES p (id));")
    regenerated = ("CREATE TABLE p (id INTEGER NOT NULL PRIMARY KEY);"
                   "CREATE TABLE c (id INTEGER NOT NULL PRIMARY KEY, email TEXT NOT NULL UNIQUE, "
                   "parent_id INTEGER, FOREIGN KEY (parent_id) REFERENCES p (id));")
    result = db_to_buml(source, kind="ddl", model_name="m")
    found = unexplained(check_fidelity(result.snapshot, read_ddl(regenerated, "sqlite"), result.deviations))
    assert [(d.kind, d.object) for d in found] == [("nullable_changed", "c.email")]


def test_a_check_read_back_with_other_quotes_and_parentheses_is_the_same_check():
    from besser.BUML.notations.db_to_buml.fidelity import check_fidelity
    source = read_ddl("CREATE TABLE t (id INT PRIMARY KEY, total INT, CONSTRAINT chk CHECK ((`total` >= 0)));", "mysql")
    regenerated = read_ddl("CREATE TABLE t (id INTEGER PRIMARY KEY, total INT, CHECK (total >= 0));", "sqlite")
    assert [d for d in check_fidelity(source, regenerated, []) if d.kind.startswith("check") and not d.cosmetic] == []


def test_a_different_check_is_still_a_difference():
    from besser.BUML.notations.db_to_buml.fidelity import check_fidelity
    source = read_ddl("CREATE TABLE t (id INT PRIMARY KEY, total INT, CHECK (total >= 0));", "mysql")
    regenerated = read_ddl("CREATE TABLE t (id INTEGER PRIMARY KEY, total INT, CHECK (total > 0));", "sqlite")
    assert {d.kind for d in check_fidelity(source, regenerated, [])} >= {"check_missing", "check_extra"}


def test_the_own_key_a_table_with_a_shared_primary_key_gets_is_cosmetic():
    """A primary key that is also a foreign key is held as an association end; the generated table has its own id."""
    from besser.BUML.notations.db_to_buml.fidelity import check_fidelity, unexplained
    source = read_ddl("CREATE TABLE a (id INT PRIMARY KEY);"
                      "CREATE TABLE b (a_id INT PRIMARY KEY, FOREIGN KEY (a_id) REFERENCES a (id));", "mysql")
    regenerated = read_ddl("CREATE TABLE a (id INTEGER PRIMARY KEY);"
                           "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER NOT NULL UNIQUE, "
                           "FOREIGN KEY (a_id) REFERENCES a (id));", "sqlite")
    assert unexplained(check_fidelity(source, regenerated, [])) == []
