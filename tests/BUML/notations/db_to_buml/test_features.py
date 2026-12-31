"""db_to_buml.features: the vendor features of a schema, and what each part of the pipeline does with them."""

from pathlib import Path

from sqlalchemy import Integer
from sqlalchemy.dialects import mysql

from besser.BUML.notations.db_to_buml import db_to_buml
from besser.BUML.notations.db_to_buml.extractors.live import _column
from besser.BUML.notations.db_to_buml.features import (
    AUTO_INCREMENT, CHECK, COMPATIBLE, FEATURES, IMPORTER_PART, MODEL_PART, NOT_REACHED, PROCEDURE,
    REQUIRES_UPDATE, TRACE_PART, TRIGGER, UNTESTED, VIEW, EditorEvidence, count_routines, feature_items, schema_features,
)

HERE = Path(__file__).parent
RICH_LIBRARY = (HERE / "rich_library.sql").read_text(encoding="utf-8")
SIMPLE = (HERE / "simple_library.sql").read_text(encoding="utf-8")
RICH = """
CREATE TABLE account (
  id INT NOT NULL AUTO_INCREMENT,
  status ENUM('open','closed') NOT NULL,
  balance INT UNSIGNED NOT NULL,
  PRIMARY KEY (id),
  CONSTRAINT balance_ok CHECK (balance >= 0)
);
CREATE VIEW open_accounts AS SELECT id FROM account;
DELIMITER //
CREATE TRIGGER audit_insert AFTER INSERT ON account FOR EACH ROW BEGIN SET @x = 1; END//
CREATE PROCEDURE close_all() BEGIN UPDATE account SET status = 'closed'; END//
DELIMITER ;
"""


def test_a_schema_lists_the_features_it_holds_in_the_order_of_the_vocabulary():
    result = db_to_buml(RICH, kind="ddl", dialect="mysql")
    assert schema_features(result.snapshot) == FEATURES
    assert count_routines(result.snapshot) == {TRIGGER: 1, PROCEDURE: 1}
    assert len(feature_items(result.snapshot)[CHECK]) == 1


def test_a_plain_schema_holds_only_what_it_uses():
    result = db_to_buml(SIMPLE, kind="ddl", dialect="mysql")
    assert schema_features(result.snapshot) == (AUTO_INCREMENT,)



def test_autoincrement_is_read_from_a_dump_and_from_what_the_live_inspector_reports():
    ddl = db_to_buml("CREATE TABLE a (id INT NOT NULL AUTO_INCREMENT, n INT, PRIMARY KEY (id));", kind="ddl",
                     dialect="mysql").snapshot
    assert [c.name for c in ddl.tables[0].columns if c.autoincrement] == ["id"]
    # The inspector sets ``autoincrement`` on MySQL and MSSQL; on SQLite it is absent, so it reads as not set.
    dialect = mysql.dialect()
    keyed = {"name": "id", "type": Integer(), "nullable": False, "autoincrement": True}
    plain = {"name": "n", "type": Integer(), "nullable": True}
    assert _column(keyed, "a", ("id",), "mysql://h/db", dialect).autoincrement
    assert not _column(plain, "a", ("id",), "mysql://h/db", dialect).autoincrement


# --- assess: the status of each part comes from the round trip, never from a declaration ---------------------------

def test_a_part_that_lost_nothing_but_was_never_read_is_untested_not_compatible(assessed):
    assessment = assessed(db_to_buml(SIMPLE, kind="ddl", dialect="mysql"))
    assert assessment.status("sql") == COMPATIBLE  # regenerates AUTO_INCREMENT: proved by the schema read back
    for generator in ("sqlalchemy", "pydantic", "rest_api", "backend", "web_app"):
        assert assessment.status(generator) == UNTESTED, generator
        assert "not read" in assessment.parts[generator].reason


def test_every_status_has_a_reason_and_a_part_that_requires_update_names_a_loss(assessed):
    assessment = assessed(db_to_buml(RICH_LIBRARY, kind="ddl", dialect="mysql"))
    for key, part in assessment.parts.items():
        assert part.reason, key
    assert assessment.status("sql") == REQUIRES_UPDATE
    assert "ENUM x1" in assessment.parts["sql"].reason  # the source ENUM(...) came back as VARCHAR


def test_the_importer_requires_update_for_a_feature_it_dropped_and_says_which(assessed):
    assessment = assessed(db_to_buml(RICH_LIBRARY, kind="ddl", dialect="mysql"))
    importer = assessment.parts[IMPORTER_PART]
    assert importer.status == REQUIRES_UPDATE
    assert any(line.startswith("CHECK") for line in assessment.lost_features)  # a check the model has no place for
    assert "CHECK" in importer.requires and "CHECK x1" in importer.reason


def test_a_transformed_feature_is_recorded_apart_from_a_lost_one(assessed):
    assessment = assessed(db_to_buml(RICH_LIBRARY, kind="ddl", dialect="mysql"))
    assert any(line.startswith("UNSIGNED") for line in assessment.transformed_features)
    assert not any(line.startswith("UNSIGNED") for line in assessment.lost_features)


def test_the_matrix_and_the_part_statuses_come_from_the_same_cells(assessed):
    assessment = assessed(db_to_buml(RICH_LIBRARY, kind="ddl", dialect="mysql"))
    matrix = dict(assessment.matrix())
    assert tuple(matrix) == assessment.features
    for feature, row in matrix.items():
        for key, status in row.items():
            assert assessment.parts[key].cells[feature].status == status
            if status == REQUIRES_UPDATE:  # one cell lost here, so the part cannot be better than that
                assert assessment.status(key) == REQUIRES_UPDATE
    for key, part in assessment.parts.items():  # a compatible part has no cell that is neither compatible nor unreached
        if part.status == COMPATIBLE:
            assert {cell.status for cell in part.cells.values()} <= {COMPATIBLE, NOT_REACHED}, key


def test_a_feature_that_never_reached_a_part_is_not_that_parts_status_but_the_loss_of_the_part_that_dropped_it(assessed):
    assessment = assessed(db_to_buml(RICH_LIBRARY, kind="ddl", dialect="mysql"))
    row = dict(assessment.matrix())
    assert VIEW in row  # the metamodel has no place for a view: nothing after it ever saw one
    assert row[VIEW][MODEL_PART] == REQUIRES_UPDATE
    assert row[VIEW]["sql"] == row[VIEW][TRACE_PART] == NOT_REACHED
    assert row[VIEW]["pydantic"] == UNTESTED  # a generator whose files were never read is untested for everything
    trace = assessment.parts[TRACE_PART]
    assert trace.status == COMPATIBLE  # judged on what reached it: every item that did is linked
    assert VIEW in trace.not_reached and "judged on" in trace.reason


def test_a_part_nothing_reached_has_nothing_to_judge_and_says_so(assessed):
    dump = "CREATE TABLE t (id INT PRIMARY KEY, n INT UNSIGNED); CREATE VIEW v AS SELECT id FROM t;"
    assessment = assessed(db_to_buml(dump, kind="ddl", dialect="mysql"))
    part = assessment.parts[TRACE_PART]
    assert part.cells and all(cell.status == NOT_REACHED for cell in part.cells.values())
    assert part.status == UNTESTED and "nothing to judge" in part.reason


def test_the_editor_flow_requires_update_for_an_item_it_does_not_carry(assessed):
    result = db_to_buml(SIMPLE, kind="ddl", dialect="mysql")
    carried = assessed(result, EditorEvidence(frozenset({AUTO_INCREMENT}), "a test"))
    assert carried.status("editor-flow") == COMPATIBLE
    dropped = assessed(result, EditorEvidence(frozenset(), "a test"))
    assert dropped.status("editor-flow") == REQUIRES_UPDATE
    assert AUTO_INCREMENT in dropped.parts["editor-flow"].requires
    assert assessed(result).parts.get("editor-flow") is None  # no evidence given: the flow is not assessed here


def test_the_traceability_is_judged_by_the_links_it_holds(assessed):
    result = db_to_buml(SIMPLE, kind="ddl", dialect="mysql")
    assert assessed(result).status(TRACE_PART) in (COMPATIBLE, UNTESTED)
