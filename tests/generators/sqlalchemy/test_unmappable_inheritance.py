"""A class whose table cannot extend that of its parents is refused.

``class Both(Driver, Singer)`` was written with two ``id`` columns: importing the module raised
"Class Both has multiple mapped bases", and the SQL generator passed that traceback on. Two abstract
parents fail when the classes are first used, but give a valid table.
"""
import sqlite3

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Generalization, Property, StringType
from besser.generators.python_names import UnusableModelError
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _two_parents(are_abstract: bool) -> DomainModel:
    driver = Class("Driver", attributes={Property("licence", StringType)}, is_abstract=are_abstract)
    singer = Class("Singer", attributes={Property("voice", StringType)}, is_abstract=are_abstract)
    both = Class("Both", attributes={Property("nick", StringType)})
    return DomainModel("M", types={driver, singer, both},
                       generalizations={Generalization(driver, both), Generalization(singer, both)})


@pytest.mark.parametrize("generator, are_abstract", [
    (SQLAlchemyGenerator, False), (SQLAlchemyGenerator, True), (SQLGenerator, False)])
def test_two_parents_of_a_kind_are_refused(generator, are_abstract, tmp_path):
    with pytest.raises(UnusableModelError, match="'Both' specializes 'Driver' and 'Singer'.*Keep one generalization"):
        generator(_two_parents(are_abstract), output_dir=str(tmp_path)).generate()
    assert not list(tmp_path.iterdir())


def test_the_table_of_a_class_with_two_abstract_parents_has_the_columns_of_both(tmp_path):
    SQLGenerator(_two_parents(are_abstract=True), output_dir=str(tmp_path)).generate()

    connection = sqlite3.connect(":memory:")
    connection.executescript((tmp_path / "tables_sqlite.sql").read_text(encoding="utf-8"))
    assert {column[1] for column in connection.execute("PRAGMA table_info(both)")} == {"id", "nick", "licence", "voice"}
