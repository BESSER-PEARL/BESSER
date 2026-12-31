"""db_to_buml: a database schema read live, mapped to B-UML and traced back to its source."""

import inspect
import logging
import os
import sqlite3

import pytest
from sqlalchemy.engine import make_url

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, BooleanType, Class, Enumeration, FloatType, IntegerType, Property, StringType,
)
from besser.BUML.metamodel.traceability import CodeArtifact, ModelArtifact, ModelExtraction, RuleEvidence
from besser.generators.sql import SQLGenerator
from besser.BUML.notations.db_to_buml import (
    ColumnInfo, ForeignKeyInfo, DeviationKind, DeviationLimit, Rule, SchemaSnapshot, SourceRef, TableInfo, UniqueInfo, db_to_buml,
    element_id, map_column_type, public_uri, read_live, snapshot_to_buml,
)
from besser.BUML.notations.db_to_buml.fidelity import check_fidelity, unexplained
from besser.utilities.buml_code_builder.trace_model_builder import trace_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import (
    parse_trace_code, process_trace, trace_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import is_valid_element_id

SHOP_SCHEMA = """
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
CREATE TABLE profile (
    customer_id INTEGER PRIMARY KEY,
    bio TEXT,
    FOREIGN KEY (customer_id) REFERENCES customer (id)
);
CREATE TABLE product (id INTEGER PRIMARY KEY, title TEXT, data JSON);
CREATE TABLE order_product (
    order_id INTEGER, product_id INTEGER,
    PRIMARY KEY (order_id, product_id),
    FOREIGN KEY (order_id) REFERENCES "order" (id),
    FOREIGN KEY (product_id) REFERENCES product (id)
);
CREATE INDEX ix_product_title ON product (title);
CREATE VIEW vip_customer AS SELECT * FROM customer WHERE vip = 1;
"""


def _sqlite_file(path, script=SHOP_SCHEMA):
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.close()
    return path


@pytest.fixture
def shop_path(tmp_path):
    return _sqlite_file(tmp_path / "shop.db")


@pytest.fixture
def shop_url(shop_path):
    return f"sqlite:///{shop_path}"


@pytest.fixture
def shop(shop_url):
    return db_to_buml(shop_url, model_name="shop")


def _class(model, name) -> Class:
    return next(t for t in model.types if isinstance(t, Class) and t.name == name)


def _association(model, association_id):
    return next(a for a in model.associations if a.id == association_id)


def _end(association, end_id):
    return next(e for e in association.ends if e.id == end_id)


# --- reading a live database ---------------------------------------------------------------------

def test_live_read_gives_tables_constraints_and_views_in_a_fixed_order(shop_url):
    snapshot = read_live(shop_url)
    assert snapshot.dialect == "sqlite"
    assert [t.name for t in snapshot.tables] == ["customer", "order", "order_product", "product", "profile"]
    order = snapshot.tables[1]
    assert [c.name for c in order.columns] == ["id", "customer_id", "total"]
    assert order.primary_key == ("id",)
    (fk,) = order.foreign_keys
    assert (fk.columns, fk.referred_table, fk.referred_columns, fk.on_delete) == (
        ("customer_id",), "customer", ("id",), "CASCADE")
    assert fk.source.object == "order.fk(customer_id)"
    customer = snapshot.tables[0]
    assert [u.columns for u in customer.unique_constraints] == [("email",)]
    assert [i.columns for i in snapshot.tables[3].indexes] == [("title",)]
    assert [v.object for v in snapshot.views] == ["vip_customer"]
    assert read_live(shop_url) == snapshot  # an unchanged schema reads the same


def test_the_source_uri_holds_no_credential():
    url = make_url("mysql+pymysql://admin:s3cret-pw@db.example.org:3306/shop?password=other")
    assert public_uri(url) == "mysql+pymysql://db.example.org:3306/shop"


def test_a_failed_connection_reports_no_password(caplog):
    pytest.importorskip("pymysql")
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ValueError, match="Could not read the schema of mysql\\+pymysql://127.0.0.1:1/shop") as error:
        read_live("mysql+pymysql://admin:Sup3rS3cretPw@127.0.0.1:1/shop")
    assert "Sup3rS3cretPw" not in str(error.value)
    assert "Sup3rS3cretPw" not in caplog.text
    assert error.value.__cause__ is None and error.value.__suppress_context__


def test_a_url_that_is_not_one_is_refused_without_echoing_it():
    with pytest.raises(ValueError, match="Not a database URL") as error:
        read_live("not a url with secret-token")
    assert "secret-token" not in str(error.value)


def test_an_unknown_source_kind_is_refused(shop_url):
    with pytest.raises(ValueError, match="Unknown source kind"):
        db_to_buml(shop_url, kind="csv")


# --- the mapping ---------------------------------------------------------------------------------

def test_tables_become_classes_and_columns_typed_attributes(shop):
    model = shop.model
    assert model.name == "shop"
    assert {t.name for t in model.types if isinstance(t, Class)} == {"customer", "order", "profile", "product"}
    customer = _class(model, "customer")
    attributes = {a.name: a for a in customer.attributes}
    assert attributes["id"].is_id and attributes["id"].type == IntegerType and not attributes["id"].is_optional
    assert attributes["name"].type == StringType and not attributes["name"].is_optional
    assert attributes["email"].is_optional
    assert attributes["vip"].type == BooleanType
    assert {a.name: a.type for a in _class(model, "order").attributes} == {"id": IntegerType, "total": FloatType}


def test_a_foreign_key_becomes_an_association_with_multiplicities_from_the_key(shop):
    association = _association(shop.model, "db:fk:order:customer_id")
    to_customer = _end(association, "db:fk_end:order:customer_id:ref")
    to_orders = _end(association, "db:fk_end:order:customer_id:back")
    assert (to_customer.name, to_customer.type.name) == ("customer", "customer")
    assert (to_customer.multiplicity.min, to_customer.multiplicity.max) == (1, 1)  # NOT NULL key
    assert (to_orders.name, to_orders.type.name) == ("order_list", "order")
    assert (to_orders.multiplicity.min, to_orders.multiplicity.max) == (0, UNLIMITED_MAX_MULTIPLICITY)


def test_a_key_that_is_the_primary_key_is_one_to_one_and_the_association_holds_it(shop):
    profile = _class(shop.model, "profile")
    # Kept as an attribute too, a generated backend would define the column twice.
    assert {a.name for a in profile.attributes} == {"bio"}
    association = _association(shop.model, "db:fk:profile:customer_id")
    back = _end(association, "db:fk_end:profile:customer_id:back")
    assert (back.multiplicity.min, back.multiplicity.max) == (0, 1)


def test_a_link_table_becomes_a_many_to_many_association(shop):
    association = _association(shop.model, "db:link:order_product")
    assert association.name == "order_product"  # the link table's own name, so a generated one keeps it
    assert {(e.name, e.type.name) for e in association.ends} == {("product", "product"), ("order", "order")}
    assert all(e.multiplicity.max == UNLIMITED_MAX_MULTIPLICITY for e in association.ends)


def test_what_the_model_cannot_hold_is_listed_as_deviations(shop):
    deviations = {(deviation.kind, deviation.source.object): deviation for deviation in shop.deviations}
    # VARCHAR(50), DECIMAL(10, 2) and DEFAULT 0 are held by ``max_length``, ``precision``/``scale`` and
    # ``default_value``, so none is a deviation.
    assert (DeviationKind.TYPE_DETAIL, "customer.name") not in deviations
    assert next(a for a in _class(shop.model, "customer").attributes if a.name == "name").max_length == 50
    assert (DeviationKind.TYPE_DETAIL, "order.total") not in deviations
    total = next(a for a in _class(shop.model, "order").attributes if a.name == "total")
    assert (total.precision, total.scale) == (10, 2)
    assert (DeviationKind.DEFAULT, "customer.vip") not in deviations
    vip = next(a for a in _class(shop.model, "customer").attributes if a.name == "vip")
    assert vip.default_value is False
    assert deviations[(DeviationKind.TYPE_FALLBACK, "product.data")].detail == "JSON is typed str."
    assert (DeviationKind.UNIQUE, "customer.unique(email)") in deviations
    assert (DeviationKind.INDEX, "product.index(title)") in deviations
    assert deviations[(DeviationKind.FK_ACTION, "order.fk(customer_id)")].element_id == "db:fk:order:customer_id"
    assert (DeviationKind.VIEW, "vip_customer") in deviations
    # A primary key that is also a foreign key costs nothing: the generated `id` is the key, so it is no deviation.
    assert not any(deviation.element_id == "db:table:profile" for deviation in shop.deviations)


def _table(name, columns, primary_key=(), foreign_keys=(), unique=()):
    ref = SourceRef("db", "test://", name)
    cols = tuple(ColumnInfo(c[0], c[1], c[2], c[0] in primary_key, SourceRef("db", "test://", f"{name}.{c[0]}"),
                            **(c[3] if len(c) > 3 else {})) for c in columns)
    fks = tuple(ForeignKeyInfo(None, tuple(cols_), target, ("id",) * len(cols_),
                               SourceRef("db", "test://", f"{name}.fk({','.join(cols_)})"))
                for cols_, target in foreign_keys)
    uniques = tuple(UniqueInfo(None, tuple(u), SourceRef("db", "test://", f"{name}.unique")) for u in unique)
    return TableInfo(name, cols, ref, tuple(primary_key), fks, uniques)


def _snapshot(*tables):
    return SchemaSnapshot("postgresql", "public", tuple(tables), SourceRef("db", "test://", "public"))


def test_a_named_enum_type_is_one_enumeration_and_a_default_value_its_literal():
    status = {"enum_values": ("active", "on hold"), "enum_name": "status"}
    snapshot = _snapshot(
        _table("member", [("id", "INTEGER", False), ("state", "status", False,
                                                       {**status, "default": "'active'::status"})], ("id",)),
        _table("team", [("id", "INTEGER", False), ("state", "status", True, status)], ("id",)),
    )
    recovery = snapshot_to_buml(snapshot)
    (enumeration,) = [t for t in recovery.model.types if isinstance(t, Enumeration)]
    assert enumeration.id == "db:enum:status"
    assert [lit.name for lit in enumeration._ordered_literals] == ["active", "on_hold"]  # database order, renamed
    member_state = next(a for a in _class(recovery.model, "member").attributes if a.name == "state")
    assert member_state.type is enumeration and member_state.default_value == "active"  # the member name, as the generators read it
    assert any(deviation.kind == DeviationKind.RENAMED and "on hold" in deviation.detail for deviation in recovery.deviations)


@pytest.mark.parametrize("sql_type, default, expected", [
    ("BOOLEAN", "0", False), ("BOOLEAN", "b'1'", True), ("TINYINT(1)", "true", True),
    ("INTEGER", "5", 5), ("INTEGER", "'7'", 7), ("INTEGER", "(0)", 0),
    ("DOUBLE", "1.5", 1.5), ("DECIMAL(10, 2)", "'0.00'", 0.0),
    ("VARCHAR(20)", "'it''s'", "it's"), ("VARCHAR(20)", "'abc'::character varying", "abc"),
    ("TEXT", "('x')", "x"),
    ("DATE", "'2024-01-31'", "2024-01-31"), ("DATETIME", "'2024-01-31 10:00:00'", "2024-01-31 10:00:00"),
])
def test_a_server_default_becomes_the_typed_default_value(sql_type, default, expected):
    snapshot = _snapshot(_table("t", [("id", "INTEGER", False), ("c", sql_type, True, {"default": default})], ("id",)))
    recovery = snapshot_to_buml(snapshot)
    column = next(a for a in _class(recovery.model, "t").attributes if a.name == "c")
    assert column.default_value == expected and type(column.default_value) is type(expected)
    assert not [d for d in recovery.deviations if d.kind == DeviationKind.DEFAULT]


@pytest.mark.parametrize("sql_type, default", [
    ("DATETIME", "CURRENT_TIMESTAMP"), ("TIMESTAMP", "now()"), ("VARCHAR(20)", "lower('A')"), ("INTEGER", "nextval('s')"),
    ("INTEGER", "'abc'"), ("BOOLEAN", "'maybe'"), ("DATE", "'not a date'"),
])
def test_a_server_default_that_is_no_value_is_a_deviation(sql_type, default):
    snapshot = _snapshot(_table("t", [("id", "INTEGER", False), ("c", sql_type, True, {"default": default})], ("id",)))
    recovery = snapshot_to_buml(snapshot)
    column = next(a for a in _class(recovery.model, "t").attributes if a.name == "c")
    assert column.default_value is None
    (deviation,) = [d for d in recovery.deviations if d.kind == DeviationKind.DEFAULT]
    assert deviation.source.object == "t.c" and default in deviation.detail and deviation.limit == "model"


def test_decimal_digits_are_precision_and_scale_of_a_float():
    snapshot = _snapshot(_table("t", [("id", "INTEGER", False), ("a", "NUMERIC(8)", True), ("b", "DECIMAL(12, 4)", True),
                                      ("c", "DECIMAL", True), ("d", "DECIMAL(10, 2) UNSIGNED", True),
                                      ("e", "DECIMAL(2, 5)", True)], ("id",)))
    recovery = snapshot_to_buml(snapshot)
    by_name = {a.name: a for a in _class(recovery.model, "t").attributes}
    assert (by_name["a"].precision, by_name["a"].scale) == (8, 0)
    assert (by_name["b"].precision, by_name["b"].scale) == (12, 4)
    assert by_name["c"].precision is None
    assert (by_name["d"].precision, by_name["d"].scale) == (10, 2)  # UNSIGNED is the deviation
    assert by_name["e"].precision is None  # a scale above the precision is no valid pair
    flagged = {d.source.object for d in recovery.deviations if d.kind == DeviationKind.TYPE_DETAIL}
    assert flagged == {"t.d", "t.e"}


def test_self_references_and_two_keys_to_one_table_get_distinct_names():
    snapshot = _snapshot(
        _table("person", [("id", "INTEGER", False), ("manager_id", "INTEGER", True),
                          ("mentor_id", "INTEGER", True)], ("id",), [(["manager_id"], "person"),
                                                                     (["mentor_id"], "person")]),
    )
    model = snapshot_to_buml(snapshot).model
    ends = {e.name for a in model.associations for e in a.ends}
    assert ends == {"manager", "mentor", "person_list", "person_list_2"}
    assert {e.multiplicity.min for a in model.associations for e in a.ends if e.name in ("manager", "mentor")} == {0}


def test_composite_and_missing_keys_and_keys_to_unknown_tables_are_deviations():
    snapshot = _snapshot(
        _table("line", [("order_no", "INTEGER", False), ("pos", "INTEGER", False), ("sku", "TEXT", False)],
               ("order_no", "pos"), [(["sku"], "catalog")]),
        _table("log", [("message", "TEXT", True)]),
    )
    recovery = snapshot_to_buml(snapshot)
    kinds = {(deviation.kind, deviation.element_id) for deviation in recovery.deviations}
    assert (DeviationKind.COMPOSITE_KEY, "db:table:line") in kinds
    assert (DeviationKind.NO_PRIMARY_KEY, "db:table:log") in kinds
    assert (DeviationKind.FK_SKIPPED, "db:table:line") in kinds
    assert not any(a.is_id for a in _class(recovery.model, "line").attributes)


def test_a_composite_key_with_a_foreign_key_column_is_not_held_as_external_ids():
    recovery = snapshot_to_buml(_snapshot(
        _table("order", [("id", "INTEGER", False)], ("id",)),
        _table("order_line", [("order_id", "INTEGER", False), ("pos", "INTEGER", False)], ("order_id", "pos"),
               [(["order_id"], "order")])))
    assert not any(a.is_external_id for a in _class(recovery.model, "order_line").attributes)
    (deviation,) = [d for d in recovery.deviations if d.kind == DeviationKind.COMPOSITE_KEY]
    assert deviation.limit == DeviationLimit.MODEL


def test_a_composite_primary_key_is_held_as_external_ids():
    recovery = snapshot_to_buml(_snapshot(
        _table("product", [("sku", "TEXT", False), ("region", "TEXT", False), ("title", "TEXT", True)],
               ("sku", "region"))))
    product = _class(recovery.model, "product")
    assert {a.name for a in product.attributes if a.is_external_id} == {"sku", "region"}
    (deviation,) = [d for d in recovery.deviations if d.kind == DeviationKind.COMPOSITE_KEY]
    assert deviation.limit == DeviationLimit.GENERATOR


def test_a_mandatory_unique_column_is_an_external_id_and_a_nullable_one_stays_a_deviation():
    recovery = snapshot_to_buml(_snapshot(
        _table("account", [("id", "INTEGER", False), ("email", "TEXT", False)], ("id",), unique=[("email",)]),
        _table("person", [("id", "INTEGER", False), ("email", "TEXT", True)], ("id",), unique=[("email",)])))
    attribute = {cls: next(a for a in _class(recovery.model, cls).attributes if a.name == "email")
                 for cls in ("account", "person")}
    assert attribute["account"].is_external_id
    assert not attribute["person"].is_external_id and attribute["person"].is_optional
    (unique,) = [d for d in recovery.deviations if d.kind == DeviationKind.UNIQUE]
    assert unique.element_id == "db:table:person" and "accepts NULL" in unique.detail


def test_an_enumeration_is_a_deviation_for_sqlite_only():
    snapshot = _snapshot(_table(
        "t", [("id", "INTEGER", False), ("status", "TEXT", False, {"enum_values": ("a", "b")})], ("id",)))

    def enum_deviations(dialect):
        return [d for d in snapshot_to_buml(snapshot, target_dialect=dialect).deviations
                if d.kind == DeviationKind.TYPE_DETAIL]

    assert len(enum_deviations("sqlite")) == 1
    assert enum_deviations("postgresql") == [] and enum_deviations("mysql") == []


@pytest.mark.parametrize("type_text, expected, deviation", [
    ("INTEGER", IntegerType, None),
    ("int(11)", IntegerType, None),
    ("INTEGER UNSIGNED", IntegerType, DeviationKind.TYPE_DETAIL),
    ("TINYINT(1)", BooleanType, None),
    ("TINYINT", IntegerType, DeviationKind.TYPE_DETAIL),  # B-UML has one integer: the 8-bit range is not held
    ("BIGINT", IntegerType, DeviationKind.TYPE_DETAIL),
    ("smallint", IntegerType, DeviationKind.TYPE_DETAIL),
    ("VARCHAR(255)", StringType, DeviationKind.TYPE_DETAIL),
    ("VARCHAR(50) COLLATE utf8mb4_bin", StringType, DeviationKind.TYPE_DETAIL),
    ("DOUBLE PRECISION", FloatType, None),
    ("timestamp with time zone", "datetime", None),
    ("BLOB", StringType, DeviationKind.TYPE_FALLBACK),
    ("GEOMETRY", StringType, DeviationKind.TYPE_FALLBACK),
])
def test_column_types_map_to_primitive_types(type_text, expected, deviation):
    mapping = map_column_type(type_text, holds_length=False)
    assert (mapping.type.name if isinstance(expected, str) else mapping.type) == expected
    assert mapping.deviation_kind == deviation


@pytest.mark.parametrize("type_text, length, deviation", [
    ("VARCHAR(255)", 255, None),
    ("varchar(1)", 1, None),
    ("CHAR(20)", 20, DeviationKind.TYPE_DETAIL),  # written back as VARCHAR: the fixed length is not kept
    ("VARCHAR(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin", 50, DeviationKind.TYPE_DETAIL),  # charset not held
    ("VARCHAR(50) COLLATE utf8mb4_bin", 50, DeviationKind.TYPE_DETAIL),
    ("VARCHAR(0)", None, DeviationKind.TYPE_DETAIL),
    ("TEXT", None, None),
])
def test_a_metamodel_that_holds_a_length_gets_it_and_no_deviation_for_it(type_text, length, deviation):
    mapping = map_column_type(type_text, holds_length=True)
    assert (mapping.max_length, mapping.deviation_kind) == (length, deviation)


def test_a_metamodel_without_a_length_keeps_the_length_as_a_deviation():
    mapping = map_column_type("VARCHAR(255)", holds_length=False)
    assert (mapping.max_length, mapping.deviation_kind) == (None, DeviationKind.TYPE_DETAIL)


def test_a_metamodel_without_precision_keeps_the_digits_as_a_deviation():
    held = map_column_type("DECIMAL(5, 2)", holds_decimal=True)
    assert (held.precision, held.scale, held.deviation_kind) == (5, 2, None)
    lost = map_column_type("DECIMAL(5, 2)", holds_decimal=False)
    assert (lost.precision, lost.deviation_kind) == (None, DeviationKind.TYPE_DETAIL)


def test_the_importer_asks_the_metamodel_what_it_holds():
    from besser.BUML.notations.db_to_buml import mapping
    fields = inspect.signature(Property.__init__).parameters
    assert mapping.MODEL_HOLDS_DECIMAL == ("precision" in fields and "scale" in fields)


def test_the_importer_asks_the_metamodel_whether_it_holds_a_length():
    from besser.BUML.metamodel.structural import Property
    from besser.BUML.notations.db_to_buml.mapping import MODEL_HOLDS_LENGTH
    assert MODEL_HOLDS_LENGTH == hasattr(Property(name="x", type=StringType), "max_length")
    snapshot = _snapshot(_table("t", [("id", "INTEGER", False), ("name", "VARCHAR(40)", True)], ("id",)))
    attribute = next(a for c in snapshot_to_buml(snapshot).model.get_classes() for a in c.attributes if a.name == "name")
    assert getattr(attribute, "max_length", None) == (40 if MODEL_HOLDS_LENGTH else None)


# --- ids -----------------------------------------------------------------------------------------

def test_ids_are_the_same_on_every_read_and_valid_editor_ids(shop_url):
    def ids(result):
        model = result.model
        found = {t.id for t in model.types if t.id}
        found |= {a.id for t in model.types for a in getattr(t, "attributes", ())}
        found |= {a.id for a in model.associations} | {e.id for a in model.associations for e in a.ends}
        return found

    first, second = ids(db_to_buml(shop_url)), ids(db_to_buml(shop_url))
    assert first == second
    assert all(is_valid_element_id(i) for i in first)


def test_an_id_of_an_awkward_or_long_name_stays_unique_and_editor_valid():
    a, b = element_id("column", "my table", "x.y"), element_id("column", "my_table", "x_y")
    assert a != b and is_valid_element_id(a) and is_valid_element_id(b)
    long_one, long_two = element_id("table", "t" * 200), element_id("table", "t" * 201)
    assert len(long_one) <= 128 and long_one != long_two and is_valid_element_id(long_one)


def test_the_editor_class_diagram_keeps_the_recovered_ids(shop):
    """The trace refers to elements by these ids, so the diagram must keep them."""
    diagram = class_buml_to_json(shop.model)
    ids = {n["id"] for n in diagram["nodes"]} | {r["id"] for n in diagram["nodes"] for r in n["data"]["attributes"]}
    assert {"db:table:customer", "db:column:customer:name"} <= ids
    assert "db:fk:order:customer_id" in {e["id"] for e in diagram["edges"]}


# --- the trace -----------------------------------------------------------------------------------

def test_the_trace_is_one_valid_model_extraction(shop):
    trace = shop.trace
    assert trace.validate(raise_exception=False) == {"success": True, "errors": [], "warnings": []}
    (operation,) = trace.operations
    assert isinstance(operation, ModelExtraction)
    assert [call.tool.name for call in operation.tool_calls] == ["db_to_buml"]
    assert all(isinstance(a, CodeArtifact) for a in operation.reads)
    assert all(isinstance(a, ModelArtifact) for a in operation.writes)


def test_every_recovered_element_links_back_to_the_item_it_came_from(shop):
    links = shop.trace.trace_links
    by_target = {}
    for link in links:
        by_target.setdefault(link.target.element_id, []).append(link)
    linked = set(by_target)
    model = shop.model
    for element in [*(t for t in model.types if t.id), *model.associations,
                    *(a for t in model.types for a in getattr(t, "attributes", ())),
                    *(e for a in model.associations for e in a.ends)]:
        assert element.id in linked, element.id
    (column_link,) = by_target["db:column:customer:name"]
    assert column_link.source.content == "name VARCHAR(50) NOT NULL"
    assert column_link.source.parent.name == "customer"
    assert [e.rule for e in column_link.evidence] == [Rule.COLUMN]
    assert all(isinstance(e, RuleEvidence) for link in links for e in link.evidence)
    assert all(link.confidence.value == 1.0 for link in links)
    key_rules = {link.evidence[0].rule for link in by_target["db:fk_end:order:customer_id:ref"]}
    assert key_rules == {Rule.FK_END, Rule.FK_COLUMN}


def test_the_trace_round_trips_through_json_and_python(shop, tmp_path):
    data = trace_buml_to_json(shop.trace)
    assert next(op["type"] for op in data["operations"]) == "ModelExtraction"
    assert trace_buml_to_json(process_trace(data)) == data
    path = tmp_path / "trace.py"
    trace_model_to_code(shop.trace, str(path))
    loaded = parse_trace_code(path.read_text(encoding="utf-8"))
    assert isinstance(loaded.operations[0], ModelExtraction)
    assert len(loaded.trace_links) == len(shop.trace.trace_links)
    assert loaded.validate(raise_exception=False)["success"]


# --- SQLite files ----------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["shop.db", "my shop #1.sqlite", "SHOP.DB"])
def test_the_path_of_a_sqlite_file_is_read_as_a_url_is(tmp_path, name):
    path = _sqlite_file(tmp_path / name)
    from_path = read_live(str(path))
    assert [t.name for t in from_path.tables] == ["customer", "order", "order_product", "product", "profile"]
    assert read_live(path) == from_path  # a Path too
    assert [t.name for t in db_to_buml(str(path)).snapshot.tables] == [t.name for t in from_path.tables]


def test_a_sqlite_file_that_is_missing_is_an_error_and_is_not_created(tmp_path):
    missing = tmp_path / "typo.db"
    for source in (str(missing), f"sqlite:///{missing}"):
        with pytest.raises(ValueError, match="No SQLite database file"):
            read_live(source)
    assert not missing.exists()


def test_reading_a_sqlite_file_does_not_change_it(shop_path):
    before = (shop_path.read_bytes(), shop_path.stat().st_mtime_ns)
    db_to_buml(str(shop_path))
    assert (shop_path.read_bytes(), shop_path.stat().st_mtime_ns) == before
    assert [p.name for p in shop_path.parent.iterdir()] == ["shop.db"]  # no journal or copy left beside it


def test_a_file_that_is_not_a_database_is_refused(tmp_path):
    fake = tmp_path / "notes.db"
    fake.write_text("this is not sqlite", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read the schema"):
        read_live(str(fake))


def test_a_path_with_another_suffix_is_not_taken_for_a_database(tmp_path):
    with pytest.raises(ValueError, match="Not a database URL"):
        read_live(str(tmp_path / "shop.txt"))


# --- the recovered model, used forward ---------------------------------------------------------------

def _foreign_keys(snapshot):
    return {(t.name, fk.referred_table) for t in snapshot.tables for fk in t.foreign_keys}


def test_the_recovered_model_is_valid_and_generates_a_schema_with_the_same_foreign_keys(shop, shop_path, tmp_path):
    """A one-to-one key once came out reversed and a primary-key association defined its column twice."""
    assert shop.model.validate(raise_exception=False) == {"success": True, "errors": [], "warnings": []}
    SQLGenerator(shop.model, str(tmp_path / "gen"), sql_dialect="sqlite").generate()
    ddl = next((tmp_path / "gen").glob("*.sql")).read_text(encoding="utf-8")
    regenerated = _sqlite_file(tmp_path / "regenerated.db", ddl)
    assert _foreign_keys(read_live(regenerated)) == _foreign_keys(read_live(shop_path))


# --- more schemas ---------------------------------------------------------------------------------------

def test_a_composite_foreign_key_is_one_association(tmp_path):
    path = _sqlite_file(tmp_path / "c.db", """
        CREATE TABLE parent (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
        CREATE TABLE child (id INTEGER PRIMARY KEY, pa INTEGER NOT NULL, pb INTEGER NOT NULL,
                            FOREIGN KEY (pa, pb) REFERENCES parent (a, b));
    """)
    result = db_to_buml(str(path))
    (association,) = result.model.associations
    assert association.id == "db:fk:child:pa:pb"
    assert {a.name for a in _class(result.model, "child").attributes} == {"id"}
    assert any(deviation.kind == DeviationKind.COMPOSITE_KEY and deviation.element_id == "db:table:parent" for deviation in result.deviations)


def test_a_link_table_with_a_column_of_its_own_stays_a_class(tmp_path):
    path = _sqlite_file(tmp_path / "l.db", """
        CREATE TABLE student (id INTEGER PRIMARY KEY);
        CREATE TABLE course (id INTEGER PRIMARY KEY);
        CREATE TABLE enrolment (student_id INTEGER NOT NULL REFERENCES student (id),
                                course_id INTEGER NOT NULL REFERENCES course (id), grade INTEGER,
                                PRIMARY KEY (student_id, course_id));
    """)
    model = db_to_buml(str(path)).model
    assert {a.name for a in _class(model, "enrolment").attributes} == {"grade"}
    assert len(model.associations) == 2 and not any(a.id.startswith("db:link:") for a in model.associations)


def test_names_b_uml_does_not_accept_are_renamed_and_listed(tmp_path):
    path = _sqlite_file(tmp_path / "n.db", 'CREATE TABLE "my table" ("id" INTEGER PRIMARY KEY, "first-name" TEXT);')
    result = db_to_buml(str(path))
    (cls,) = [t for t in result.model.types if isinstance(t, Class)]
    assert cls.name == "my_table" and {a.name for a in cls.attributes} == {"first_name"} | {"id"}
    assert cls.id == element_id("table", "my table") and is_valid_element_id(cls.id)
    renamed = {deviation.source.object for deviation in result.deviations if deviation.kind == DeviationKind.RENAMED}
    assert renamed == {"my table", "my table.first-name"}


def test_a_check_constraint_the_model_cannot_hold_is_a_deviation(tmp_path):
    path = _sqlite_file(tmp_path / "k.db",
                        "CREATE TABLE t (id INTEGER PRIMARY KEY, age INTEGER CHECK (age > 0 OR age = -1));")
    assert any(deviation.kind == DeviationKind.CHECK and "age = -1" in deviation.detail
               for deviation in db_to_buml(str(path)).deviations)


def test_a_simple_check_constraint_is_held_as_ocl(tmp_path):
    path = _sqlite_file(tmp_path / "k.db", "CREATE TABLE t (id INTEGER PRIMARY KEY, age INTEGER CHECK (age > 0));")
    result = db_to_buml(str(path))
    assert [c.expression.split(": ")[1] for c in result.model.constraints] == ["self.age > 0"]
    assert not [d for d in result.deviations if d.kind == DeviationKind.CHECK]
    assert result.trace.validate(raise_exception=False)["success"]


def test_an_empty_database_gives_an_empty_valid_model(tmp_path):
    result = db_to_buml(str(_sqlite_file(tmp_path / "e.db", "")))
    assert not [t for t in result.model.types if isinstance(t, Class)] and not result.model.associations
    assert result.trace.validate(raise_exception=False)["success"]


def test_comments_become_descriptions():
    column = ColumnInfo("id", "INTEGER", False, True, SourceRef("db", "test://", "t.id"), comment="the key")
    table = TableInfo("t", (column,), SourceRef("db", "test://", "t"), ("id",), comment="a table")
    cls = _class(snapshot_to_buml(_snapshot(table)).model, "t")
    assert cls.metadata.description == "a table"
    assert next(iter(cls.attributes)).metadata.description == "the key"


# --- MySQL -----------------------------------------------------------------------------------------------

def test_mysql_types_keep_their_unsigned_and_display_width():
    """str() of a MySQL type drops both, so TINYINT(1) was read as an int and UNSIGNED was dropped unreported."""
    from sqlalchemy.dialects import mysql
    from besser.BUML.notations.db_to_buml.extractors.live import _type_text
    dialect = mysql.dialect()
    assert _type_text(mysql.TINYINT(display_width=1), dialect) == "TINYINT(1)"
    assert _type_text(mysql.INTEGER(unsigned=True), dialect) == "INTEGER UNSIGNED"
    assert map_column_type("TINYINT(1)").type is BooleanType
    assert map_column_type("INTEGER UNSIGNED").deviation_kind == DeviationKind.TYPE_DETAIL


MYSQL_URL = os.environ.get("BESSER_TEST_MYSQL_URL")


@pytest.mark.skipif(not MYSQL_URL, reason="set BESSER_TEST_MYSQL_URL to a MySQL holding shop_mysql.sql")
def test_a_live_mysql_database_is_recovered():
    """Run with: docker run -d -p 3307:3306 -e MYSQL_ROOT_PASSWORD=test123 -e MYSQL_DATABASE=shop mysql:8, load
    shop_mysql.sql into it, and BESSER_TEST_MYSQL_URL=mysql+pymysql://root:test123@localhost:3307/shop."""
    result = db_to_buml(MYSQL_URL)
    assert result.model.validate(raise_exception=False)["success"]
    assert result.trace.validate(raise_exception=False)["success"]
    customer = _class(result.model, "customer")
    attributes = {a.name: a for a in customer.attributes}
    assert attributes["vip"].type is BooleanType and attributes["status"].type.name == "customer_status"
    assert [lit.name for lit in attributes["status"].type._ordered_literals] == ["active", "on_hold", "closed"]
    assert customer.metadata.description == "people who buy" and attributes["name"].metadata.description == "full name"
    deviations = {(deviation.kind, deviation.source.object) for deviation in result.deviations}
    assert (DeviationKind.TYPE_DETAIL, "customer.id") in deviations  # UNSIGNED
    assert (DeviationKind.FK_ACTION, "order.fk(customer_id)") in deviations
    assert (DeviationKind.VIEW, "vip_customer") in deviations
    assert _association(result.model, "db:link:customer_tag")
    assert "test123" not in repr(result.snapshot) and "test123" not in result.trace.artifacts[0].path


def test_a_model_with_an_enum_default_generates_and_prints_as_code(tmp_path):
    """The default was once the literal object: the SQL generator refused it and the code builder printed it wrongly."""
    from besser.utilities.buml_code_builder import domain_model_to_code
    status = {"enum_values": ("active", "on hold"), "enum_name": "status"}
    snapshot = _snapshot(_table("member", [("id", "INTEGER", False),
                                           ("state", "status", False, {**status, "default": "'active'::status"})],
                                ("id",)))
    model = snapshot_to_buml(snapshot).model
    SQLGenerator(model, str(tmp_path / "gen"), sql_dialect="sqlite").generate()
    assert "CREATE TABLE member" in next((tmp_path / "gen").glob("*.sql")).read_text(encoding="utf-8")
    domain_model_to_code(model, str(tmp_path / "model.py"))
    code = (tmp_path / "model.py").read_text(encoding="utf-8")
    assert 'default_value="active"' in code


# --- generated names, guarded against the real generator ---------------------------------------------------

RENAMING_SCHEMA = """
    CREATE TABLE customer (id INTEGER PRIMARY KEY, referred_by INTEGER REFERENCES customer (id));
    CREATE TABLE tag (id INTEGER PRIMARY KEY);
    CREATE TABLE customer_tag (customer_id INTEGER NOT NULL REFERENCES customer (id),
                               tag_id INTEGER NOT NULL REFERENCES tag (id), PRIMARY KEY (customer_id, tag_id));
    CREATE TABLE ord (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customer (id));
"""


def _columns(snapshot):
    return {(t.name, c.name) for t in snapshot.tables for c in t.columns}


def test_a_column_the_generator_names_differently_is_a_deviation_and_a_kept_one_is_not(tmp_path):
    """The deviation says what the real generator does: the columns missing from its schema are the ones listed."""
    source = _sqlite_file(tmp_path / "r.db", RENAMING_SCHEMA)
    result = db_to_buml(str(source))
    SQLGenerator(result.model, str(tmp_path / "gen"), sql_dialect="sqlite").generate()
    ddl = next((tmp_path / "gen").glob("*.sql")).read_text(encoding="utf-8")
    regenerated = read_live(_sqlite_file(tmp_path / "g.db", ddl))

    missing = _columns(read_live(source)) - _columns(regenerated)
    assert missing == {("customer", "referred_by"), ("customer_tag", "customer_id"), ("customer_tag", "tag_id")}
    listed = {deviation.source.object for deviation in result.deviations if deviation.kind == DeviationKind.GENERATED_NAME}
    assert listed == {"customer.fk(referred_by)", "customer_tag.fk(customer_id)", "customer_tag.fk(tag_id)"}
    assert all("rename the column" in deviation.detail for deviation in result.deviations if deviation.kind == DeviationKind.GENERATED_NAME)
    # customer_id on `ord` ends in _id, so the generator keeps it and nothing is recorded for it.
    assert ("ord", "customer_id") in _columns(regenerated)
    assert not any("ord" in deviation.source.object for deviation in result.deviations if deviation.kind == DeviationKind.GENERATED_NAME)


def test_a_foreign_key_to_a_link_table_is_skipped_and_listed(tmp_path):
    path = _sqlite_file(tmp_path / "t.db", RENAMING_SCHEMA + """
        CREATE TABLE note (id INTEGER PRIMARY KEY, customer_id INTEGER, tag_id INTEGER,
                           FOREIGN KEY (customer_id, tag_id) REFERENCES customer_tag (customer_id, tag_id));
    """)
    result = db_to_buml(str(path))
    assert any(deviation.kind == DeviationKind.FK_SKIPPED and deviation.source.object.startswith("note") for deviation in result.deviations)
    assert result.model.validate(raise_exception=False)["success"]
    assert len(_class(result.model, "note").attributes) >= 1  # the class itself is kept


# --- two runs ----------------------------------------------------------------------------------------------

def _canonical(result):
    """A trace without what a run chooses afresh (trace ids and timestamps)."""
    trace = result.trace
    artifacts = sorted((type(a).__name__, a.name, getattr(a, "content_hash", None) or "") for a in trace.artifacts)
    links = sorted((link.source.name, link.target.name, type(link.evidence[0]).__name__, link.evidence[0].rule,
                    link.confidence.value)
                   for link in trace.trace_links)
    return artifacts, links, sorted(t.id or t.name for t in result.model.types), sorted(a.id or a.name for a in result.model.associations)


def test_two_runs_over_the_same_database_give_the_same_trace_apart_from_ids_and_times(shop_path):
    first, second = db_to_buml(str(shop_path)), db_to_buml(str(shop_path))
    assert _canonical(first) == _canonical(second)
    assert [(l.kind, l.source, l.element_id) for l in first.deviations] == [
        (l.kind, l.source, l.element_id) for l in second.deviations]


# --- fidelity: every difference is a deviation ------------------------------------------------------------------

def _regenerated(result, tmp_path):
    """The schema the SQL generator writes for the recovered model, read back."""
    SQLGenerator(result.model, str(tmp_path / "fidelity"), sql_dialect="sqlite").generate()
    ddl = next((tmp_path / "fidelity").glob("*.sql")).read_text(encoding="utf-8")
    return read_live(_sqlite_file(tmp_path / "fidelity.db", ddl))


FIDELITY_SCHEMA = RENAMING_SCHEMA + """
    CREATE TABLE note (id INTEGER PRIMARY KEY, body VARCHAR(40) NOT NULL DEFAULT 'x', ord_id INTEGER, code TEXT, weight DECIMAL(8, 2),
                       FOREIGN KEY (ord_id) REFERENCES ord (id) ON DELETE CASCADE, CHECK (length(body) > 0));
    CREATE UNIQUE INDEX ux_note_body ON note (body);
    CREATE UNIQUE INDEX ux_note_code ON note (code);
    CREATE INDEX ix_note_ord ON note (ord_id);
    CREATE INDEX ix_note_weight ON note (weight);
    CREATE VIEW note_view AS SELECT id FROM note;
"""


def test_every_difference_from_the_regenerated_schema_is_a_deviation(tmp_path):
    result = db_to_buml(str(_sqlite_file(tmp_path / "f.db", FIDELITY_SCHEMA)))
    differences = check_fidelity(result.snapshot, _regenerated(result, tmp_path), result.deviations)
    assert differences, "the schema was chosen to differ"
    assert unexplained(differences) == []


def test_the_index_the_generator_adds_on_a_foreign_key_is_cosmetic(tmp_path):
    """The SQL script indexes every foreign key; an index the source lacked is an addition, not a loss."""
    result = db_to_buml(str(_sqlite_file(
        tmp_path / "k.db", "CREATE TABLE a (id INTEGER PRIMARY KEY);"
        "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a (id));")))
    extra = [d for d in check_fidelity(result.snapshot, _regenerated(result, tmp_path), result.deviations)
             if d.kind == "index_extra"]
    assert extra and all(d.cosmetic for d in extra)


# The model holds a column's length and its server default, so no deviation of those kinds is left to drop here.
@pytest.mark.parametrize("dropped", [DeviationKind.FK_ACTION, DeviationKind.INDEX, DeviationKind.CHECK,
                                     DeviationKind.UNIQUE, DeviationKind.VIEW, DeviationKind.GENERATED_NAME])
def test_a_difference_with_no_deviation_is_found(tmp_path, dropped):
    """The check is not vacuous: without the deviation of that kind, the difference it explains is reported."""
    result = db_to_buml(str(_sqlite_file(tmp_path / "f.db", FIDELITY_SCHEMA)))
    kept = [deviation for deviation in result.deviations if deviation.kind != dropped]
    assert len(kept) < len(result.deviations), f"the schema has no {dropped} deviation"
    assert unexplained(check_fidelity(result.snapshot, _regenerated(result, tmp_path), kept))


def test_no_difference_when_a_schema_is_compared_with_itself(shop_path):
    snapshot = read_live(shop_path)
    assert check_fidelity(snapshot, snapshot, []) == []


@pytest.mark.skipif(not MYSQL_URL, reason="set BESSER_TEST_MYSQL_URL to a MySQL holding shop_mysql.sql")
def test_every_difference_for_a_mysql_database_is_a_deviation(tmp_path):
    result = db_to_buml(MYSQL_URL)
    differences = check_fidelity(result.snapshot, _regenerated(result, tmp_path), result.deviations)
    assert len(differences) > 40 and unexplained(differences) == []


def test_a_held_check_is_regenerated_and_is_no_difference(tmp_path):
    result = db_to_buml(str(_sqlite_file(
        tmp_path / "c.db", "CREATE TABLE t (id INTEGER PRIMARY KEY, age INTEGER, CHECK (age > 0));")))
    differences = check_fidelity(result.snapshot, _regenerated(result, tmp_path), result.deviations)
    assert [d for d in differences if d.kind.startswith("check")] == []


def test_an_index_on_a_foreign_key_column_is_read_unless_mysql_added_it(tmp_path):
    path = _sqlite_file(tmp_path / "i.db", "CREATE TABLE a (id INTEGER PRIMARY KEY);"
                        "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a (id));"
                        "CREATE INDEX ix_b_a ON b (a_id);")
    (table,) = [t for t in read_live(path).tables if t.name == "b"]
    assert [index.columns for index in table.indexes] == [("a_id",)]


def test_a_dump_is_kept_in_the_trace_with_the_lines_of_each_table():
    dump = "CREATE TABLE a (\n id INT PRIMARY KEY,\n n VARCHAR(5)\n);\nCREATE TABLE b (\n id INT PRIMARY KEY\n);\n"
    result = db_to_buml(dump, kind="ddl")
    code = {artifact.name: artifact for artifact in result.trace.artifacts if hasattr(artifact, "start_line")}
    assert code["dump.sql"].content == dump
    assert (code["a"].start_line, code["a"].end_line) == (1, 4)
    assert (code["b"].start_line, code["b"].end_line) == (5, 7)
    assert (code["a.n"].start_line, code["a.n"].end_line) == (3, 3)
