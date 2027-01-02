"""The generated module imports every type its annotations use."""
import runpy

from besser.BUML.metamodel.structural import Class, DateType, DomainModel, Property, TimeDeltaType
from besser.generators.python_classes import PythonGenerator


def _classes(model, folder):
    PythonGenerator(model, output_dir=str(folder)).generate()
    return runpy.run_path(str(folder / "classes.py"))


def test_module_with_a_timedelta_attribute_can_be_imported(tmp_path):
    loan = Class("Loan", attributes={Property("duration", TimeDeltaType), Property("due", DateType)})
    assert "Loan" in _classes(DomainModel("Library", types={loan}), tmp_path)


def test_timedelta_is_imported_only_when_used(tmp_path):
    loan = Class("Loan", attributes={Property("due", DateType)})
    assert "timedelta" not in _classes(DomainModel("Library", types={loan}), tmp_path)
