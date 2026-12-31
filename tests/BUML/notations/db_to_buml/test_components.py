"""db_to_buml.components: View A (the pipeline) and View B (the application) of an imported database."""

import tempfile
from pathlib import Path

import pytest

from besser.BUML.metamodel.uml_component import InterfaceProvided, Subsystem
from besser.BUML.notations.db_to_buml import db_to_buml
from besser.BUML.notations.db_to_buml.attribution import attribute
from besser.BUML.notations.db_to_buml.components import (
    EXPANDED, GeneratedOutput, GeneratorInfo, application_view, compare_planned_actual, database_info,
    database_info_from_model, fk_clusters, pipeline_view, round_trip_differences, wrap_fact,
)
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.BUML.notations.db_to_buml.features import EditorEvidence, assess
from besser.generators.registry import all_generators
from besser.generators.sql import SQLGenerator
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.component_diagram_converter import (
    component_object_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.component_diagram_processor import (
    process_component_diagram,
)

HERE = Path(__file__).parent
SIMPLE = (HERE / "simple_library.sql").read_text(encoding="utf-8")
SHOP = (HERE / "shop_mysql.sql").read_text(encoding="utf-8")
# A schema with a trigger, a procedure, a CHECK, an ENUM and an UNSIGNED column: what no generator carries yet.
RICH = """
CREATE TABLE account (
  id INT NOT NULL AUTO_INCREMENT,
  status ENUM('open','closed') NOT NULL,
  balance INT UNSIGNED NOT NULL,
  PRIMARY KEY (id),
  CONSTRAINT balance_ok CHECK (balance >= 0)
);
CREATE TABLE audit (
  id INT NOT NULL AUTO_INCREMENT,
  account_id INT NOT NULL,
  PRIMARY KEY (id),
  FOREIGN KEY (account_id) REFERENCES account (id)
);
DELIMITER //
CREATE TRIGGER audit_insert AFTER INSERT ON account FOR EACH ROW BEGIN INSERT INTO audit (account_id) VALUES (NEW.id); END//
CREATE PROCEDURE close_all() BEGIN UPDATE account SET status = 'closed'; END//
DELIMITER ;
"""
SQL_PATH = ("sql", "sqlalchemy", "pydantic", "rest_api", "backend", "web_app")
EVERYTHING = [GeneratedOutput(g, g.title()) for g in ("sql", "sqlalchemy", "pydantic", "rest_api", "backend", "web_app")]


def _generators():
    return [GeneratorInfo(spec.id, spec.class_path.partition(":")[2], spec.id in SQL_PATH)
            for spec in all_generators() if spec.required_diagram_type is None]


def _assessment(result, editor=None):
    """The assessment the SQL round trip gives (the code generators' files are read by the backend's probes)."""
    with tempfile.TemporaryDirectory(prefix="besser_") as scratch:
        SQLGenerator(result.model, scratch, sql_dialect="sqlite").generate()
        regenerated = read_ddl(next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8"), dialect="sqlite",
                               name="generated.sql")
    attribution = attribute(result.snapshot, result.model, result.deviations, regenerated)
    return assess(result.snapshot, attribution, SQL_PATH, result.trace, editor)


def _tables(clusters: int, size: int) -> str:
    """``clusters`` groups of ``size`` tables, each a hub with ``size - 1`` tables pointing at it."""
    ddl = []
    for c in range(clusters):
        hub = f"hub{c}_core"
        ddl.append(f"CREATE TABLE {hub} (id INTEGER PRIMARY KEY);")
        ddl += [f"CREATE TABLE t{c}_{i} (id INTEGER PRIMARY KEY, hub_id INTEGER REFERENCES {hub}(id));"
                for i in range(size - 1)]
    return "\n".join(ddl)


def _import(text: str, dialect: str = "mysql"):
    return db_to_buml(text, kind="ddl", dialect=dialect)


def _view_a(result, used=(), editor=None, **parts):
    return pipeline_view(result.snapshot, result.model, _assessment(result, editor), _generators(), used=used,
                         trace=result.trace, **parts)


def _view_b(result, generated=(), **options):
    return application_view(result.model if generated else None, database_info(result.snapshot), generated, **options)


def _by_name(model):
    return {component.name: component for component in model.components}


def _status(model, name):
    return _by_name(model)[name].stereotypes


def _interfaces(model):
    return {interface.name: interface for interface in model.interfaces}


def _labels(model):
    return [*(c.name for c in model.components), *(i.name for i in model.interfaces)]


# --- the five tests of the specification ----------------------------------------------------------------------------

def test_1_without_generators_view_a_ends_at_the_class_model_and_view_b_holds_the_imported_database():
    result = _import(SIMPLE)
    view_a, view_b = _view_a(result), _view_b(result)
    names = set(_by_name(view_a))
    assert "Class model (3 entities, 2 associations)" in names
    assert not any("planned" in component.stereotypes for component in view_a.components)
    assert not any(name in names for name in ("SQL schema", "ORM models", "Backend application"))
    assert [(c.name, c.stereotypes) for c in view_b.components] == [("db_model (3 tables)", ["imported", "mysql"])]
    assert "AUTO_INCREMENT" in _interfaces(view_b)["engine"].tags["vendor_features"]
    assert _by_name(view_a)["Source (mysql)"].tags["source"] == "sql_file"


def test_the_import_only_database_shows_its_facts_and_gives_each_interface_its_own_port():
    result = _import(SIMPLE)
    view_b = _view_b(result)
    database = _by_name(view_b)["db_model (3 tables)"]
    facts = {key: database.tags[key] for key in database.layout["shown_tags"]}
    assert facts == {"source": "sql_file", "dialect": "mysql", "vendor_features": ["AUTO_INCREMENT"], "tables": "3",
                     "foreign_keys": "2", "fk_clusters": "1", "skipped_constructs": []}
    assert database.tags["entities"] == ["author", "book", "publisher"]
    ports = {r.target.name: r.layout["source_direction"] for r in view_b.relationships
             if isinstance(r, InterfaceProvided)}
    assert ports == {"schema": "left-top", "engine": "left-bottom"}  # two handles of the left edge, never one point


def test_the_import_only_view_b_has_no_overlapping_boxes_and_each_fact_fits_the_box():
    rich = "CREATE TABLE t (id INT PRIMARY KEY, a INT UNSIGNED, KEY ix (a));\nCREATE VIEW v AS SELECT id FROM t;"
    for text in (SIMPLE, rich):
        view_b = _view_b(_import(text))
        elements = [*view_b.components, *view_b.interfaces]
        for index, first in enumerate(elements):
            for second in elements[index + 1:]:
                if getattr(first, "parent", None) is second or getattr(second, "parent", None) is first:
                    continue  # a subcomponent lies inside its database, by design
                a, b = first.layout["bounds"], second.layout["bounds"]
                assert (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                        or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"]), (first.name, second.name)
        database = next(c for c in view_b.components if isinstance(c, Subsystem))
        drawn = {key: database.tags[key] for key in database.layout["shown_tags"]}  # as the editor writes a list: [a, b]
        widest = max(len(f"{key} = " + (f"[{', '.join(v)}]" if isinstance(v, list) else v)) for key, v in drawn.items())
        assert widest * 7.4 + 40 <= database.layout["bounds"]["width"] + 1
        for child in database.children:  # the subcomponents sit under the compartment, inside the box
            assert child.layout["bounds"]["y"] >= 52 + 16 * len(database.layout["shown_tags"])
            assert child.layout["bounds"]["y"] + child.layout["bounds"]["height"] <= database.layout["bounds"]["height"]


def test_2_after_generation_view_b_follows_the_specification_and_matches_the_plan():
    result = _import(SIMPLE)
    view_a = _view_a(result, used=["sql", "backend", "web_app"])
    generated = [GeneratedOutput("sql", "SQLGenerator"), GeneratedOutput("backend", "BackendGenerator"),
                 GeneratedOutput("web_app", "WebAppGenerator")]
    view_b = _view_b(result, generated)
    parts = _by_name(view_b)
    assert {"Frontend", "Backend", "Pages (3 entities)", "API client", "REST routes (3 entities)",
            "Schemas (3 entities)", "Data layer (3 entities)", "DB connection", "db_model (3 tables)"} <= set(parts)
    # only the latest run is drawn: the web app ran after SQL and the Backend generator, so there is no schema script
    assert "Schema script (3 entities)" not in parts
    assert "generated_by" not in parts["db_model (3 tables)"].tags and "generated" not in parts["db_model (3 tables)"].stereotypes
    # the web app writes a backend too
    assert parts["REST routes (3 entities)"].tags["generated_by"] == "WebAppGenerator"
    assert parts["Pages (3 entities)"].tags["generated_by"] == "WebAppGenerator"
    assert not any("generator" in name.lower() for name in parts)  # a generator is never a box in View B
    assert {frozenset(p.stereotypes) for p in (parts["Data layer (3 entities)"],)} == {frozenset(["generated"])}
    # interfaces on the parts
    interfaces = _interfaces(view_b)
    assert {"schema", "engine", "REST API"} == set(interfaces)
    provided = {(r.source.name, r.target.name) for r in view_b.relationships if type(r).__name__ == "InterfaceProvided"}
    required = {(r.source.name, r.target.name) for r in view_b.relationships if type(r).__name__ == "InterfaceRequired"}
    assert provided == {("db_model (3 tables)", "schema"), ("db_model (3 tables)", "engine"),
                        ("REST routes (3 entities)", "REST API")}
    # Schemas requires `schema` too: the spec left it out, but every schema edit changes pydantic_classes.py
    # (evidence: the impact runs of test_impact.py / the observed regeneration diffs), so the impact walk needs the edge
    assert required == {("Data layer (3 entities)", "schema"), ("Schemas (3 entities)", "schema"),
                        ("DB connection", "engine"), ("API client", "REST API")}
    # dependencies, with no Schemas -> Data layer
    uses = {(r.source.name, r.target.name, tuple(r.stereotypes)) for r in view_b.relationships
            if type(r).__name__ == "ComponentDependency" and "trace" not in r.stereotypes}
    assert uses == {("Pages (3 entities)", "API client", ("use",)),
                    ("REST routes (3 entities)", "Schemas (3 entities)", ("validates with",)),
                    ("REST routes (3 entities)", "Data layer (3 entities)", ("persists via",)),
                    ("Data layer (3 entities)", "DB connection", ("use",))}
    # a trace from every part and the database to the class model, and never a box for the traceability itself
    traced = {r.source.name for r in view_b.relationships
              if type(r).__name__ == "ComponentDependency" and r.stereotypes == ["trace"]}
    assert traced == {"Pages (3 entities)", "API client", "REST routes (3 entities)", "Schemas (3 entities)",
                      "Data layer (3 entities)", "DB connection", "db_model (3 tables)"}
    comparison = compare_planned_actual(view_a, view_b, [g.class_name for g in generated])
    assert comparison.ok and comparison.planned == comparison.actual


def test_2_the_comparison_reports_what_is_missing_and_what_is_extra():
    result = _import(SIMPLE)
    view_a = _view_a(result, used=["sql", "backend"])
    ran = [GeneratedOutput("sql", "SQLGenerator"), GeneratedOutput("web_app", "WebAppGenerator")]
    comparison = compare_planned_actual(view_a, _view_b(result, ran), [g.class_name for g in ran])
    assert comparison.missing == ("BackendGenerator",) and comparison.extra == ("WebAppGenerator",)
    assert not comparison.ok


def test_3_a_part_that_lost_a_feature_requires_update_and_says_which():
    result = _import(RICH)
    view_a = _view_a(result, used=["sql", "backend"])
    info = database_info(result.snapshot)
    assert info.vendor_features == ("AUTO_INCREMENT", "ENUM", "UNSIGNED", "CHECK", "TRIGGER", "PROCEDURE")
    assert (info.triggers, info.procedures) == (1, 1)
    parts = _by_name(view_a)
    # the importer skips a trigger and a procedure and says so; it dropped nothing it could hold, so it is compatible
    assert parts["Importer"].tags["skipped_constructs"] == ["TRIGGER x1", "PROCEDURE x1"]
    assert "compatible" in parts["Importer"].stereotypes
    # the metamodel has no place for them (nor for UNSIGNED): the class model owns those losses
    model = parts["Class model (2 entities, 1 association)"]
    assert "requires update" in model.stereotypes and set(model.tags["requires"]) == {"UNSIGNED", "TRIGGER", "PROCEDURE"}
    sql = parts["SQLGenerator"]  # ENUM(...) was held by the model and came back as VARCHAR
    assert "requires update" in sql.stereotypes and sql.tags["requires"] == ["ENUM"]
    assert "ENUM" in sql.tags["reason"]


def test_3_a_generator_is_compatible_only_when_every_feature_found_survived_through_it():
    result = _import(SIMPLE)
    view_a = _view_a(result, used=["sql"])
    assert _status(view_a, "SQLGenerator") == ["used", "compatible"]  # AUTO_INCREMENT came back in the schema it wrote
    for name in ("SQLAlchemyGenerator", "PydanticGenerator", "RESTAPIGenerator", "BackendGenerator", "WebAppGenerator"):
        assert _status(view_a, name) == ["untested"], name  # its files were not read: running is not enough


def test_3_the_database_shows_its_views_triggers_and_procedures_as_subcomponents():
    result = _import(RICH)
    names = set(_by_name(_view_b(result)))
    assert {"Triggers (1)", "Procedures (1)", "db_model (2 tables)"} <= names
    assert "Views (1)" in set(_by_name(_view_b(_import(SHOP))))


def test_4_forty_tables_in_four_clusters_show_no_table_name_by_default_and_the_clusters_on_expand():
    result = _import(_tables(4, 10), dialect="sqlite")
    names = {table.name for table in result.snapshot.tables}
    assert len(names) == 40
    view_a = _view_a(result, used=["sql", "backend", "web_app"])
    view_b = _view_b(result, EVERYTHING)
    for view in (view_a, view_b):
        for label in _labels(view):
            assert not any(table in label for table in names), label
    assert "Data layer (40 entities)" in _by_name(view_b)
    assert "db_model (40 tables)" in _by_name(view_b)
    assert not any("cluster" in label for label in _labels(view_b))
    expanded = _view_b(result, EVERYTHING, detail=EXPANDED)
    clusters = sorted(name for name in _by_name(expanded) if name.startswith("hub"))
    assert len([n for n in clusters if n.endswith("cluster (10 tables)")]) == 4  # the database interior
    assert {f"hub{c}_core cluster (10 entities)" for c in range(4)} <= set(_by_name(expanded))  # inside Data layer
    data_layer = _by_name(expanded)["Data layer (40 entities)"]
    assert {child.name for child in data_layer.children} == {f"hub{c}_core cluster (10 entities)" for c in range(4)}
    assert len(data_layer.tags["entities"]) == 40  # each part's entity list is a tagged value


def test_4_a_part_at_or_under_the_threshold_does_not_split():
    result = _import(_tables(2, 4), dialect="sqlite")
    expanded = _view_b(result, EVERYTHING, detail=EXPANDED)
    assert not any(getattr(c, "children", None) and c.name.startswith("Data layer") for c in expanded.components)
    split = _view_b(result, EVERYTHING, detail=EXPANDED, split_threshold=4)
    assert {c.name for c in _by_name(split)["Data layer (8 entities)"].children} == {
        "hub0_core cluster (4 entities)", "hub1_core cluster (4 entities)"}


def _regenerated_database(result):
    with tempfile.TemporaryDirectory() as scratch:
        SQLGenerator(result.model, scratch, sql_dialect="mysql").generate()
        sql = next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8")
    return _import(sql)


def test_5_the_round_trip_keeps_the_database_and_both_interfaces():
    first = _import(SIMPLE)
    before = _view_b(first)
    after = _view_b(_regenerated_database(first))
    assert round_trip_differences(before, after) == []


def test_5_an_edit_is_reported_unless_it_is_intended():
    first = _import(SIMPLE)
    edited = _import(SIMPLE.replace("pages INT,", "pages INT, isbn VARCHAR(20),"))
    differences = round_trip_differences(_view_b(first), _view_b(edited))
    assert any(line.startswith("schema.columns") for line in differences)
    assert round_trip_differences(_view_b(first), _view_b(edited), intended=["schema.columns"]) == []


# --- View A: every part of BESSER on the path -----------------------------------------------------------------------

def _box_overlaps(first, second):
    a, b = first.layout["bounds"], second.layout["bounds"]
    return not (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])


def _dependencies(view):
    return {(r.source.name, r.target.name, r.stereotypes[0]) for r in view.relationships}


def test_view_a_shows_every_part_on_the_path_and_no_metadata_layer():
    result = _import(SIMPLE)
    view_a = _view_a(result, used=["sql"], editor=EditorEvidence(frozenset(), "a test"))
    names = set(_by_name(view_a))
    assert {"Source (mysql)", "Importer", "Class model (3 entities, 2 associations)", "Traceability",
            "Editor import flow", "SQLGenerator", "SQLAlchemyGenerator", "PydanticGenerator", "RESTAPIGenerator",
            "BackendGenerator", "WebAppGenerator", "SQL-path generators (6)"} <= names
    assert not any("metadata" in name.lower() for name in names)  # nothing in BESSER sits between source and importer
    boxes = [c for c in view_a.components if not isinstance(c, Subsystem)]
    members = {c.name for group in view_a.components if isinstance(group, Subsystem) for c in group.children}
    for index, first in enumerate(boxes):  # no two boxes overlap (a group holds its members by design)
        for second in boxes[index + 1:]:
            assert not _box_overlaps(first, second), (first.name, second.name)
    assert len(members) == 6


def test_every_part_states_its_status_and_its_reason_in_its_own_compartment_and_no_evidence():
    result = _import(RICH)
    view_a = _view_a(result, used=["sql"], editor=EditorEvidence(frozenset({"AUTO_INCREMENT"}), "a test"))
    parts = [c for c in view_a.components if "status" in c.tags and "planned" not in c.stereotypes]
    assert len(parts) >= 10
    for part in parts:
        assert part.tags["status"] in part.stereotypes or part.tags["status"] == "imported", part.name
        assert part.tags["reason"], part.name
        shown = part.layout["shown_tags"]
        assert shown[0] == "status" and "reason" in shown, part.name  # drawn in the box
        assert "evidence" not in part.tags and "evidence" not in shown, part.name  # the reason says what was seen
    for part in parts:  # a fact is one tag, drawn over as many lines as it needs, and the box is as high as they are
        bounds = part.layout["bounds"]
        shown = part.layout["shown_tags"]
        assert not any(key.endswith(("_1", "_2")) for key in shown), part.name  # no wrapped line is a tag of its own
        lines = sum(len(wrap_fact(key, part.tags[key], bounds["width"])) for key in shown)
        assert bounds["height"] >= 52 + 16 * lines, part.name


# The frontend wraps with the same rule (`wrapTaggedValue`, tested on these cases): the box height depends on it.
@pytest.mark.parametrize("key, value, width, expected", [
    ("reason", "one two three four five", 180, ["one two", "three four", "five"]),
    ("reason", "short", 440, ["short"]),
    ("reason", "", 440, [""]),
    ("lost_features", ["CHECK x", "DEFAULT y"], 260, ["[CHECK x,", "DEFAULT y]"]),
    ("k", "abcdefghijklmnopqrstuvwxyz", 140, ["abcdefghijkl", "mnopqrstuvwx", "yz"]),
])
def test_a_fact_wraps_under_its_key_without_repeating_it(key, value, width, expected):
    assert wrap_fact(key, value, width) == expected


def test_the_importer_records_what_it_dropped_and_what_it_changed_apart_from_what_it_skipped():
    importer = _by_name(_view_a(db_to_buml((HERE / "rich_library.sql").read_text(encoding="utf-8"), kind="ddl",
                                           dialect="mysql")))["Importer"]
    assert importer.tags["lost_features"] and any(line.startswith("CHECK") for line in importer.tags["lost_features"])
    assert any(line.startswith("UNSIGNED") for line in importer.tags["transformed_features"])
    shown = importer.layout["shown_tags"]
    assert "lost_features" in shown and "transformed_features" in shown
    assert "requires update" in importer.stereotypes and "CHECK" in importer.tags["reason"]  # the reason names a loss


def test_the_arrows_are_dependencies_from_client_to_supplier():
    result = _import(SIMPLE)
    arrows = _dependencies(_view_a(result, used=["sql"]))
    model = "Class model (3 entities, 2 associations)"
    assert {("Importer", "Source (mysql)", "reads"), ("Importer", "Traceability", "records"),
            ("Editor import flow", model, "use"), (model, "Source (mysql)", "trace"),
            (model, "Importer", "produced by"), ("SQL-path generators (6)", model, "use"),
            ("SQL schema", "SQLGenerator", "generated by"), ("SQL schema", model, "trace")} == arrows


def test_the_sql_path_generators_are_one_group_with_one_dependency_on_the_class_model():
    view_a = _view_a(_import(SIMPLE), used=["sql"])
    group = _by_name(view_a)["SQL-path generators (6)"]
    assert isinstance(group, Subsystem)
    assert {c.name for c in group.children} == {"SQLGenerator", "SQLAlchemyGenerator", "PydanticGenerator", "RESTAPIGenerator",
                                                "BackendGenerator", "WebAppGenerator"}
    assert not any(r.source in group.children and r.target.name.startswith("Class model") for r in view_a.relationships)
    assert [r.source.name for r in view_a.relationships if r.target.name.startswith("Class model") and r.source is group] == [group.name]
    other = _by_name(view_a)["Other generators (14)"]
    assert not getattr(other, "children", None) and len(other.tags["generators"]) == 14  # collapsed: one box, no members
    assert group.tags["status"] in ("requires update", "untested", "compatible")


def test_the_editor_flow_is_untested_when_no_evidence_pins_what_it_carries():
    view_a = _view_a(_import(SIMPLE))
    assert "Editor import flow" in _by_name(view_a)
    assert _status(view_a, "Editor import flow") == ["untested"] and _by_name(view_a)["Editor import flow"].tags["reason"]


def test_the_traceability_requires_update_for_an_item_that_reached_it_and_was_not_linked():
    text = ("CREATE TABLE t (id INT PRIMARY KEY, a INT, b INT, CONSTRAINT ab CHECK (a > b));\n"
            "CREATE VIEW v AS SELECT id FROM t;")
    result = _import(text)
    view_a = _view_a(result)
    trace = _by_name(view_a)["Traceability"]
    assert trace.tags["status"] in ("requires update", "untested") and trace.tags["reason"]
    assert _by_name(_view_a(_import(SIMPLE)))["Traceability"].stereotypes[0] == "used"


# --- the rest of the contract ---------------------------------------------------------------------------------------

def test_only_used_generators_have_a_planned_output_and_the_others_share_one_group():
    view_a = _view_a(_import(SIMPLE), used=["sql"])
    planned = [c.name for c in view_a.components if c.stereotypes == ["planned"]]
    assert planned == ["SQL schema"]
    others = [name for name in _by_name(view_a) if name.startswith("Other generators")]
    assert len(others) == 1 and _by_name(view_a)[others[0]].tags["generators"]


def test_view_a_has_trace_dependencies_from_the_model_to_the_source_and_from_each_output_to_the_model():
    view_a = _view_a(_import(SIMPLE), used=["sql"])
    traces = {(r.source.name, r.target.name) for r in view_a.relationships if r.stereotypes == ["trace"]}
    assert traces == {("Class model (3 entities, 2 associations)", "Source (mysql)"),
                      ("SQL schema", "Class model (3 entities, 2 associations)")}


def test_an_external_consumer_is_declared_never_generated_and_requires_the_rest_api():
    result = _import(SIMPLE)
    view_b = _view_b(result, [GeneratedOutput("backend", "BackendGenerator")], external=["Mobile app"])
    mobile = _by_name(view_b)["Mobile app"]
    assert mobile.stereotypes == ["external"]
    assert ("Mobile app", "REST API") in {(r.source.name, r.target.name) for r in view_b.relationships
                                          if type(r).__name__ == "InterfaceRequired"}


def test_a_customized_part_is_marked_and_its_generator_is_still_the_generator_tag():
    view_b = _view_b(_import(SIMPLE), [GeneratedOutput("backend", "BackendGenerator")], customized=["routes"])
    routes = _by_name(view_b)["REST routes (3 entities)"]
    assert routes.stereotypes == ["customized"] and routes.tags["customized"] == "true"
    assert _by_name(view_b)["Schemas (3 entities)"].tags["customized"] == "false"
    assert compare_planned_actual(_view_a(_import(SIMPLE), used=["backend"]), view_b).ok


def test_the_database_has_no_table_box_and_no_cluster_children_by_default():
    view_b = _view_b(_import(SHOP))
    assert [c.name for c in view_b.components if "shop" in c.name or "table" in c.name] == ["db_model (7 tables)"]


def test_every_part_carries_its_entity_list_and_the_database_its_dialect_and_features():
    result = _import(SIMPLE)
    view_b = _view_b(result, [GeneratedOutput("backend", "BackendGenerator")])
    assert _by_name(view_b)["REST routes (3 entities)"].tags["entities"] == ["author", "book", "publisher"]
    engine = _interfaces(view_b)["engine"]
    assert engine.tags["dialect"] == "mysql" and engine.tags["vendor_features"] == ["AUTO_INCREMENT"]
    assert _interfaces(view_b)["schema"].tags["entities"] == ["author", "book", "publisher"]


def test_the_ids_follow_the_elements_so_a_second_build_matches_the_first():
    result = _import(SIMPLE)
    first = sorted(c.id for c in _view_b(result, EVERYTHING).components)
    second = sorted(c.id for c in _view_b(result, EVERYTHING).components)
    assert first == second and all(i.startswith("db:") for i in first)


def test_the_views_survive_the_editor_json_with_their_tags_and_statuses():
    result = _import(RICH)
    for view in (_view_a(result, used=["sql"]), _view_b(result, EVERYTHING)):
        again = process_component_diagram({"title": view.name, "model": component_object_to_json(view)})
        def described(model):  # the editor shows a stereotype as one string, whatever words it holds
            return {c.name: (" ".join(c.stereotypes), c.tags) for c in model.components}
        assert described(again) == described(view)
        assert {c.name for c in again.components if isinstance(c, Subsystem)} == {
            c.name for c in view.components if isinstance(c, Subsystem)}
        assert {i.name: i.tags for i in again.interfaces} == {i.name: i.tags for i in view.interfaces}


def test_the_database_of_a_class_model_has_a_table_per_class_and_per_many_to_many_association():
    model = _import(SHOP).model
    info = database_info_from_model(model, "mysql")
    assert len(info.tables) == len(model.get_classes()) + sum(
        1 for a in model.associations if all(end.multiplicity.max > 1 for end in a.ends))


@pytest.mark.parametrize("links, hubs", [
    ([("a", "b"), ("c", "b")], ["b"]),
    ([("a", "b"), ("c", "d")], ["a", "c"]),
])
def test_a_cluster_is_named_after_the_table_with_the_most_foreign_keys(links, hubs):
    names = sorted({name for link in links for name in link})
    clusters = fk_clusters(names, links)
    assert sorted(cluster.hub for cluster in clusters) == hubs


def test_every_generated_part_draws_the_generator_that_wrote_it_on_one_line_above_its_children():
    result = _import(_tables(4, 10), dialect="sqlite")
    generated = [GeneratedOutput("web_app", "WebAppGenerator"), GeneratedOutput("sqlalchemy", "SQLAlchemyGenerator")]
    for detail in ("overview", EXPANDED):
        parts = _by_name(_view_b(result, generated, detail=detail))
        for name, generator in (("Data layer (40 entities)", "SQLAlchemyGenerator"), ("DB connection", "SQLAlchemyGenerator")):
            part = parts[name]
            assert part.tags["generated_by"] == generator and part.layout["shown_tags"] == ["generated_by"], name
            assert wrap_fact("generated_by", generator, part.layout["bounds"]["width"]) == [generator]  # no mid-word split
            below_header = part.layout["bounds"]["y"] + 52 + 16  # the compartment's top, and its one line
            for child in getattr(part, "children", ()):
                assert child.layout["bounds"]["y"] >= below_header, child.name
    script = _by_name(_view_b(result, [GeneratedOutput("sql", "SQLGenerator")]))["Schema script (40 entities)"]
    assert script.tags["generated_by"] == "SQLGenerator" and script.layout["shown_tags"] == ["generated_by"]


def test_only_the_latest_generator_that_writes_parts_is_drawn():
    result = _import(SIMPLE)
    backend, sqlalchemy = GeneratedOutput("backend", "BackendGenerator"), GeneratedOutput("sqlalchemy", "SQLAlchemyGenerator")
    for generated, writer, drawn in (
            ([backend, sqlalchemy], "SQLAlchemyGenerator", {"Data layer (3 entities)", "DB connection"}),
            ([sqlalchemy, backend], "BackendGenerator", {"REST routes (3 entities)", "Schemas (3 entities)",
                                                         "Data layer (3 entities)", "DB connection"})):
        parts = _by_name(_view_b(result, generated))
        assert {name for name, part in parts.items() if "generated_by" in part.tags} == drawn
        assert {part.tags["generated_by"] for part in parts.values() if "generated_by" in part.tags} == {writer}
        assert parts["Data layer (3 entities)"].layout["shown_tags"] == ["generated_by"]


def test_a_schema_script_stays_only_until_an_application_generator_runs_and_a_generator_without_parts_changes_nothing():
    result = _import(SIMPLE)
    names = lambda *generated: set(_by_name(_view_b(result, [GeneratedOutput(*g) for g in generated])))  # noqa: E731
    sql, django, supabase = ("sql", "SQLGenerator"), ("django", "DjangoGenerator"), ("supabase", "SupabaseGenerator")
    assert "Schema script (3 entities)" in names(sql)
    assert "Schema script (3 entities)" not in names(sql, django)  # the app does not use it
    assert names(django, supabase) == names(supabase)  # the schema script alone: Django's parts are not what runs now
    assert names(django, ("jsonschema", "JSONSchemaGenerator")) == names(django)


@pytest.mark.parametrize("generator, class_name, parts", [
    ("django", "DjangoGenerator", {"Pages (3 entities)", "REST routes (3 entities)", "Data layer (3 entities)", "DB connection"}),
    ("spring", "SpringBackendGenerator", {"REST routes (3 entities)", "Data layer (3 entities)", "DB connection"}),
    ("react", "ReactGenerator", {"Pages (3 entities)", "API client"}),
    ("flutter", "FlutterGenerator", {"Pages (3 entities)"}),
])
def test_django_spring_react_and_flutter_each_add_the_parts_they_write_and_tag_them(generator, class_name, parts):
    view_b = _view_b(_import(SIMPLE), [GeneratedOutput(generator, class_name)])
    names = _by_name(view_b)
    written = {name for name, component in names.items() if component.tags.get("generated_by") == class_name}
    assert written == parts


def test_a_generator_that_writes_the_schema_gets_a_box_of_its_own_and_the_later_of_two_replaces_the_earlier():
    result = _import(SIMPLE)

    def view(*generated):
        return _by_name(_view_b(result, [GeneratedOutput(*g) for g in generated]))

    assert view(("supabase", "SupabaseGenerator"))["Schema script (3 entities)"].tags["generated_by"] == "SupabaseGenerator"
    assert view(("sql", "SQLGenerator"), ("supabase", "SupabaseGenerator"))["Schema script (3 entities)"].tags[
        "generated_by"] == "SupabaseGenerator"
    assert view(("supabase", "SupabaseGenerator"), ("sql", "SQLGenerator"))["Schema script (3 entities)"].tags[
        "generated_by"] == "SQLGenerator"


def test_the_imported_database_never_names_a_generator_and_the_application_parts_never_name_the_schema_script_writer():
    parts = _by_name(_view_b(_import(SIMPLE), [GeneratedOutput("sql", "SQLGenerator"), GeneratedOutput("django", "DjangoGenerator")]))
    database = parts["db_model (3 tables)"]
    assert "generated_by" not in database.tags and "generated_by" not in database.layout["shown_tags"]
    assert database.stereotypes == ["imported", "mysql"]
    assert {c.tags["generated_by"] for n, c in parts.items() if n != "Schema script (3 entities)" and "generated_by" in c.tags} \
        == {"DjangoGenerator"}


def test_a_generator_outside_the_parts_adds_nothing_to_the_application():
    view_b = _view_b(_import(SIMPLE), [GeneratedOutput("jsonschema", "JSONSchemaGenerator")])
    assert [c.name for c in view_b.components if c.stereotypes != ["imported", "mysql"]] == ["Class model (3 entities)"]


def test_the_web_app_writes_a_backend_too():
    names = _by_name(_view_b(_import(SIMPLE), [GeneratedOutput("web_app", "WebAppGenerator")]))
    assert {"Pages (3 entities)", "API client", "REST routes (3 entities)", "Schemas (3 entities)",
            "Data layer (3 entities)", "DB connection"} <= set(names)
    assert {c.tags["generated_by"] for c in names.values() if "generated_by" in c.tags} == {"WebAppGenerator"}


def test_a_generator_every_part_of_which_a_later_one_replaced_still_counts_as_run():
    result = _import(SIMPLE)
    view_a = _view_a(result, used=["sql", "backend", "web_app"])
    generated = [GeneratedOutput("sql", "SQLGenerator"), GeneratedOutput("backend", "BackendGenerator"),
                 GeneratedOutput("web_app", "WebAppGenerator")]
    view_b = _view_b(result, generated)
    assert not compare_planned_actual(view_a, view_b).ok
    assert compare_planned_actual(view_a, view_b, [g.class_name for g in generated]).ok
