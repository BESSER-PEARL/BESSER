"""Translation of Alloy instances (XML) of the node caching list model into B-UML object models.

The instances in ``alloy_instances/node_caching_list`` were generated from ``node_caching_list_model`` with
``AlloySolver.generate_object_models_to_files(scope=3, num_models=1500)``: they are the solutions 1, 9 and 1041.
The value of a node is optional, and its invariants require the cached nodes to have none.
"""
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_node_caching_list_model import node_caching_list_model  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "node_caching_list"


@pytest.fixture
def object_models(node_caching_list_model, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(node_caching_list_model, output_dir=str(tmp_path))
    solver.generate_specification(scope=3)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_empty_list_and_two_unlinked_nodes(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 4
    assert len(object_model.links) == 3

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    list_0 = objects["NodeCachingLinkedList_0"]
    node_0 = objects["LinkedListNode_0"]
    node_1 = objects["LinkedListNode_1"]
    node_2 = objects["LinkedListNode_2"]
    assert list_0.classifier.name == "NodeCachingLinkedList"
    assert node_0.classifier.name == "LinkedListNode"
    assert node_1.classifier.name == "LinkedListNode"
    assert node_2.classifier.name == "LinkedListNode"

    # NodeCachingLinkedList attributes
    assert len(list_0.slots) == 5
    assert list_0.DEFAULT_MAXIMUM_CACHE_SIZE == 6
    assert list_0.cacheSize == 0
    assert list_0.maximumCacheSize == 2
    assert list_0.modCount == 7
    assert list_0.size == 0

    # LinkedListNode attributes
    assert len(node_0.slots) == 1
    assert node_0.value == 0

    assert len(node_1.slots) == 1
    assert node_1.value == -7

    assert len(node_2.slots) == 1
    assert node_2.value == -8

    # NodeCachingLinkedList.header field
    assert list_0.header == node_2

    # LinkedListNode.header_of field
    assert node_2.header_of == list_0

    # LinkedListNode.next field
    assert node_2.next == node_2

    # LinkedListNode.next_of field
    assert node_2.next_of == node_2

    # LinkedListNode.previous field
    assert node_2.previous == node_2

    # LinkedListNode.previous_of field
    assert node_2.previous_of == node_2


def test_list_of_two_nodes_and_a_header_without_value(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 4
    assert len(object_model.links) == 7

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    list_0 = objects["NodeCachingLinkedList_0"]
    node_0 = objects["LinkedListNode_0"]
    node_1 = objects["LinkedListNode_1"]
    node_2 = objects["LinkedListNode_2"]
    assert list_0.classifier.name == "NodeCachingLinkedList"
    assert node_0.classifier.name == "LinkedListNode"
    assert node_1.classifier.name == "LinkedListNode"
    assert node_2.classifier.name == "LinkedListNode"

    # NodeCachingLinkedList attributes
    assert len(list_0.slots) == 5
    assert list_0.DEFAULT_MAXIMUM_CACHE_SIZE == 6
    assert list_0.cacheSize == 0
    assert list_0.maximumCacheSize == 6
    assert list_0.modCount == 7
    assert list_0.size == 2

    # LinkedListNode attributes
    assert len(node_0.slots) == 1
    assert node_0.value == 2

    assert len(node_1.slots) == 1
    assert node_1.value == 4

    assert len(node_2.slots) == 0

    # NodeCachingLinkedList.header field
    assert list_0.header == node_2

    # LinkedListNode.header_of field
    assert node_2.header_of == list_0

    # LinkedListNode.next field
    assert node_0.next == node_2
    assert node_1.next == node_0
    assert node_2.next == node_1

    # LinkedListNode.next_of field
    assert node_0.next_of == node_1
    assert node_1.next_of == node_2
    assert node_2.next_of == node_0

    # LinkedListNode.previous field
    assert node_0.previous == node_1
    assert node_1.previous == node_2
    assert node_2.previous == node_0

    # LinkedListNode.previous_of field
    assert node_0.previous_of == node_2
    assert node_1.previous_of == node_0
    assert node_2.previous_of == node_1


def test_empty_list_and_a_cached_node(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 3
    assert len(object_model.links) == 4

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    list_0 = objects["NodeCachingLinkedList_0"]
    node_0 = objects["LinkedListNode_0"]
    node_1 = objects["LinkedListNode_1"]
    assert list_0.classifier.name == "NodeCachingLinkedList"
    assert node_0.classifier.name == "LinkedListNode"
    assert node_1.classifier.name == "LinkedListNode"

    # NodeCachingLinkedList attributes
    assert len(list_0.slots) == 5
    assert list_0.DEFAULT_MAXIMUM_CACHE_SIZE == 6
    assert list_0.cacheSize == 1
    assert list_0.maximumCacheSize == 7
    assert list_0.modCount == -2
    assert list_0.size == 0

    # LinkedListNode attributes
    assert len(node_0.slots) == 0

    assert len(node_1.slots) == 0

    # NodeCachingLinkedList.header field
    assert list_0.header == node_1

    # LinkedListNode.header_of field
    assert node_1.header_of == list_0

    # NodeCachingLinkedList.firstCachedNode field
    assert list_0.firstCachedNode == node_0

    # LinkedListNode.cache_of field
    assert node_0.cache_of == list_0

    # LinkedListNode.next field
    assert node_1.next == node_1

    # LinkedListNode.next_of field
    assert node_1.next_of == node_1

    # LinkedListNode.previous field
    assert node_1.previous == node_1

    # LinkedListNode.previous_of field
    assert node_1.previous_of == node_1
