"""A class whose table cannot extend that of its parents is refused.

``class Both(Driver, Singer)`` was written with two ``id`` columns: importing the module raised
"Class Both has multiple mapped bases", and the SQL generator passed that traceback on. The backend
generator already refused such a model.
"""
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


@pytest.mark.parametrize("are_abstract", [False, True])
@pytest.mark.parametrize("generator", [SQLAlchemyGenerator, SQLGenerator])
def test_two_parents_of_a_kind_are_refused(generator, are_abstract, tmp_path):
    with pytest.raises(UnusableModelError, match="'Both' specializes 'Driver' and 'Singer'.*Keep one generalization"):
        generator(_two_parents(are_abstract), output_dir=str(tmp_path)).generate()
    assert not list(tmp_path.iterdir())
