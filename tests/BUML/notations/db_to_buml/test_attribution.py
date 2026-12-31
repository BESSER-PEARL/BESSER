"""Who owns each difference between a source schema and the schema regenerated from its model.

The four owners, and the rule that sets them: the importer (the model lacks it, though the metamodel could hold it),
the metamodel (the model has no place for it), a generator (the model holds it, the generated schema does not) and
cosmetic (semantically equal). Each is derived from three values: the source, the model and the regenerated schema.
"""
import sqlite3
import tempfile
from pathlib import Path

import pytest

from besser.BUML.notations.db_to_buml import db_to_buml, read_live
from besser.BUML.notations.db_to_buml.attribution import (
    COSMETIC, GENERATOR, IMPORTER, METAMODEL, attribute, classify,
)
from besser.BUML.notations.db_to_buml.fidelity import check_fidelity, unexplained
from besser.generators.sql import SQLGenerator

HERE = Path(__file__).parent


def _round_trip(name):
    result = db_to_buml((HERE / name).read_text(encoding="utf-8"), kind="ddl", dialect="mysql")
    with tempfile.TemporaryDirectory(prefix="besser_") as scratch:
        SQLGenerator(result.model, scratch, sql_dialect="sqlite").generate()
        database = Path(scratch) / "regenerated.db"
        connection = sqlite3.connect(database)
        connection.executescript(next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8"))
        connection.close()
        regenerated = read_live(str(database))
    return result, regenerated


@pytest.fixture(scope="module")
def simple():
    result, regenerated = _round_trip("simple_library.sql")
    return result, regenerated, attribute(result.snapshot, result.model, result.deviations, regenerated)


@pytest.fixture(scope="module")
def rich():
    result, regenerated = _round_trip("rich_library.sql")
    return result, regenerated, attribute(result.snapshot, result.model, result.deviations, regenerated)


def _one(attribution, object_, aspect):
    found = [f for f in (*attribution.findings, *attribution.cosmetic) if f.object == object_ and f.aspect == aspect]
    assert len(found) == 1, (object_, aspect, found)
    return found[0]


# --- the rule ---------------------------------------------------------------------------------------------------

def test_classify_follows_the_four_owners():
    assert classify(holds=True, can_hold=True, cosmetic=False).owner == GENERATOR
    assert classify(holds=False, can_hold=True, cosmetic=False).owner == IMPORTER
    assert classify(holds=False, can_hold=False, cosmetic=False).owner == METAMODEL
    assert classify(holds=False, can_hold=False, cosmetic=True).owner == COSMETIC  # equal in meaning: nobody owns a loss


def test_classify_says_why():
    assert "metamodel" in classify(holds=False, can_hold=False, cosmetic=False).reason
    assert "importer" in classify(holds=False, can_hold=True, cosmetic=False).reason
    assert "generator" in classify(holds=True, can_hold=True, cosmetic=False).reason


# --- simple_library: the model holds every column length, so nothing is lost ------------------------------------------

def test_the_simple_schema_loses_nothing(simple):
    _, _, attribution = simple
    assert attribution.findings == ()
    assert {f.aspect for f in attribution.cosmetic} == {"AUTO_INCREMENT", "CONSTRAINT_NAME"}


def test_a_finding_shows_the_source_the_model_and_the_regenerated_value(rich):
    finding = _one(rich[2], "book.isbn", "TYPE")
    assert (finding.source_value, finding.model_value, finding.regenerated_value) == ("CHAR(13)", "str", "VARCHAR(13)")
    assert finding.owner == METAMODEL


def test_an_auto_increment_a_sqlite_key_gets_back_is_cosmetic_and_listed_apart(simple):
    attribution = simple[2]
    ids = [f for f in attribution.cosmetic if f.aspect == "AUTO_INCREMENT"]
    assert {f.object for f in ids} == {"author.id", "book.id", "publisher.id"}
    assert all(f.owner == COSMETIC and "rowid" in f.reason for f in ids)
    assert not [f for f in attribution.findings if f.aspect == "AUTO_INCREMENT"]


def test_every_difference_is_owned(simple, rich):
    for result, regenerated, _ in (simple, rich):
        assert unexplained(check_fidelity(result.snapshot, regenerated, result.deviations)) == []


# --- rich_library: one finding of each owner ---------------------------------------------------------------------

def test_an_unsigned_type_is_the_metamodels(rich):
    finding = _one(rich[2], "book.pages", "UNSIGNED")
    assert (finding.owner, finding.source_value, finding.regenerated_value) == (METAMODEL, "INTEGER UNSIGNED", "INTEGER")


def test_a_default_the_model_holds_and_the_script_writes_back_is_no_finding(rich):
    attribution = rich[2]
    assert not [f for f in attribution.findings if f.aspect == "DEFAULT"]
    finding = _one(attribution, "book.price", "DEFAULT")
    assert (finding.owner, finding.source_value) == (COSMETIC, "0.00")  # written back as (0.0): the same number


def test_an_enumeration_the_model_holds_and_the_sql_does_not_is_the_generators(rich):
    finding = _one(rich[2], "book.status", "ENUM")
    assert finding.owner == GENERATOR and finding.generator == "sql"
    assert finding.source_value.startswith("ENUM(") and "draft" in finding.model_value
    assert finding.regenerated_value.startswith("VARCHAR")


def test_a_check_the_translator_could_not_read_is_the_importers_and_a_held_one_is_no_finding(rich):
    attribution = rich[2]
    lost = _one(attribution, "loan.check(ck_loan_dates)", "CHECK")
    assert (lost.owner, lost.model_value) == (IMPORTER, "—") and "OCL" in lost.reason
    assert not [f for f in attribution.findings if f.object == "book.check(ck_book_price)"]  # held: no loss
    renamed = _one(attribution, "book.check(ck_book_price)", "CONSTRAINT_NAME")  # only the name differs
    assert renamed.owner == COSMETIC


def test_a_foreign_key_action_and_an_index_are_the_metamodels(rich):
    attribution = rich[2]
    assert _one(attribution, "loan.fk(book_id)", "FK_ACTION").owner == METAMODEL
    assert _one(attribution, "author.index(name)", "INDEX").owner == METAMODEL


def test_a_view_a_trigger_and_a_procedure_never_reach_the_model(rich):
    attribution = rich[2]
    view = _one(attribution, "available_books", "VIEW")
    assert (view.owner, view.model_value, view.regenerated_value) == (METAMODEL, "—", "—")
    aspects = {f.aspect for f in attribution.findings}
    assert {"TRIGGER", "PROCEDURE"} <= aspects


def test_a_column_the_generator_names_differently_is_the_generators(rich):
    finding = _one(rich[2], "book_author.fk(book_id)", "NAME")
    assert (finding.owner, finding.generator) == (GENERATOR, "sql")


def test_the_cosmetic_ones_are_not_counted_among_the_findings(rich):
    attribution = rich[2]
    assert attribution.cosmetic and all(f.owner == COSMETIC for f in attribution.cosmetic)
    assert not any(f.owner == COSMETIC for f in attribution.findings)


def test_the_importer_is_owed_only_what_the_model_could_hold(rich):
    owned = {f.aspect for f in rich[2].findings if f.owner == IMPORTER}
    assert owned <= {"DEFAULT", "CHECK", "COMMENT"}
