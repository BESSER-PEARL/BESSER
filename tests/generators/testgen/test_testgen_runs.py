"""The generated tests pass on the classes generated from the same model."""

import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property,
    StringType,
)
from besser.generators.python_classes import PythonGenerator
from besser.generators.testgen import TestCaseGenerator

MANY = Multiplicity(0, "*")


@pytest.fixture
def model():
    """An association class, a link read from one side only, and an abstract class with and without a subclass."""
    party = Class("Party", {Property("name", StringType)}, is_abstract=True)
    person, idea, course, tag = Class("Person"), Class("Idea", is_abstract=True), Class("Course"), Class("Tag")
    takes = BinaryAssociation("takes", {Property("students", party, multiplicity=MANY),
                                        Property("courses", course, multiplicity=MANY)})
    enrollment = AssociationClass("Enrollment", {Property("grade", IntegerType)}, takes)
    tagged = BinaryAssociation("tagged", {Property("tags", tag, multiplicity=MANY),
                                          Property("courses_with", course, multiplicity=MANY, is_navigable=False)})
    return DomainModel("School", types={party, person, idea, course, tag, enrollment}, associations={takes, tagged},
                       generalizations={Generalization(general=party, specific=person)})


def _generate(model, folder):
    PythonGenerator(model, output_dir=str(folder)).generate()
    TestCaseGenerator(model, output_dir=str(folder)).generate()
    return (folder / "test_hypothesis.py").read_text(encoding="utf-8")


def test_objects_are_built_as_the_classes_allow(model, tmp_path):
    source = _generate(model, tmp_path)
    assert "grade=\n        st.integers(),\n    courses=st.deferred(lambda: Course_strategy)," in source
    assert "Party_strategy = st.deferred(lambda: st.one_of(Person_strategy))" in source
    assert "def test_course_tags_multiplicity(" in source and "courses_with" not in source


def test_the_generated_tests_pass(model, tmp_path):
    pytest.importorskip("hypothesis")
    _generate(model, tmp_path)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hypothesis.py"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout
