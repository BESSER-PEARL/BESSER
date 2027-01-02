"""Translation of Alloy instances (XML) of the genealogy model into B-UML object models.

The instances in ``alloy_instances/genealogy`` were generated from ``genealogy_model`` with
``AlloySolver.generate_object_models_to_files(scope=4, num_models=8)``: they are the solutions 2, 5 and 7,
as the others repeat them or have only Adam and Eve.
"""
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_genealogy_model import genealogy_model  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "genealogy"


@pytest.fixture
def object_models(genealogy_model, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(genealogy_model, output_dir=str(tmp_path))
    solver.generate_specification(scope=4)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_a_son_and_a_grandson(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 4
    assert len(object_model.links) == 6

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    adam = objects["Adam_0"]
    eve = objects["Eve_0"]
    man_0 = objects["Man_0"]
    man_1 = objects["Man_1"]
    assert adam.classifier.name == "Adam"
    assert eve.classifier.name == "Eve"
    assert man_0.classifier.name == "Man"
    assert man_1.classifier.name == "Man"

    # parents field
    assert len(man_0.parents) == 2
    assert eve in man_0.parents
    assert adam in man_0.parents
    assert len(man_1.parents) == 2
    assert man_0 in man_1.parents
    assert eve in man_1.parents

    # children field
    assert len(eve.children) == 2
    assert man_0 in eve.children
    assert man_1 in eve.children
    assert adam.children == man_0
    assert man_0.children == man_1

    # spouse field
    assert eve.spouse == adam
    assert adam.spouse == eve

    # spouse_of field
    assert adam.spouse_of == eve
    assert eve.spouse_of == adam


def test_a_daughter_and_a_grandson(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 4
    assert len(object_model.links) == 6

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    adam = objects["Adam_0"]
    eve = objects["Eve_0"]
    man_0 = objects["Man_0"]
    woman_0 = objects["Woman_0"]
    assert adam.classifier.name == "Adam"
    assert eve.classifier.name == "Eve"
    assert man_0.classifier.name == "Man"
    assert woman_0.classifier.name == "Woman"

    # parents field
    assert len(woman_0.parents) == 2
    assert eve in woman_0.parents
    assert adam in woman_0.parents
    assert len(man_0.parents) == 2
    assert woman_0 in man_0.parents
    assert adam in man_0.parents

    # children field
    assert len(adam.children) == 2
    assert woman_0 in adam.children
    assert man_0 in adam.children
    assert eve.children == woman_0
    assert woman_0.children == man_0

    # spouse field
    assert eve.spouse == adam
    assert adam.spouse == eve

    # spouse_of field
    assert adam.spouse_of == eve
    assert eve.spouse_of == adam


def test_a_daughter_and_a_granddaughter(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 4
    assert len(object_model.links) == 6

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    adam = objects["Adam_0"]
    eve = objects["Eve_0"]
    woman_0 = objects["Woman_0"]
    woman_1 = objects["Woman_1"]
    assert adam.classifier.name == "Adam"
    assert eve.classifier.name == "Eve"
    assert woman_0.classifier.name == "Woman"
    assert woman_1.classifier.name == "Woman"

    # parents field
    assert len(woman_0.parents) == 2
    assert eve in woman_0.parents
    assert adam in woman_0.parents
    assert len(woman_1.parents) == 2
    assert woman_0 in woman_1.parents
    assert adam in woman_1.parents

    # children field
    assert len(adam.children) == 2
    assert woman_0 in adam.children
    assert woman_1 in adam.children
    assert eve.children == woman_0
    assert woman_0.children == woman_1

    # spouse field
    assert eve.spouse == adam
    assert adam.spouse == eve

    # spouse_of field
    assert adam.spouse_of == eve
    assert eve.spouse_of == adam
