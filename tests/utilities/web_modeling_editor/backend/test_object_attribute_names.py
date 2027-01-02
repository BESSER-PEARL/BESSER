"""An attribute may be called like a property of ``Object``: ``slots``, ``classifier``, ``name_``, ``id``.

``ObjectBuilder`` set the values with ``setattr``, so ``slots=120`` replaced the object's list of
slots ("'int' object is not iterable"), ``classifier`` its class (an internal error) and ``name_``
its name (the object was exported under another name).
"""

import pytest

from besser.BUML.metamodel.object.builder import ObjectBuilder
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.utilities.buml_code_builder.domain_model_builder import object_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    process_object_diagram,
)

NAMES = ["slots", "classifier", "name_", "id", "name", "links", "timestamp"]


def _slots(obj):
    return {slot.attribute.name: slot.value.value for slot in obj.slots}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("type_, value", [(IntegerType, 120), (StringType, "Esch")], ids=["int", "str"])
def test_the_value_is_a_slot_and_the_object_keeps_its_own(name, type_, value):
    lot = Class("ParkingLot", attributes={Property(name, type_), Property("city", StringType)})

    north = ObjectBuilder(lot).name("north").attributes(**{name: value, "city": "Esch"}).build()

    assert _slots(north) == {name: value, "city": "Esch"}
    assert north.classifier is lot and north.name_ == "north"


@pytest.mark.parametrize("name", ["slots", "classifier"])
def test_an_association_end_of_that_name_is_a_link(name):
    lot, place = Class("ParkingLot"), Class("Place", attributes={Property("number", IntegerType)})
    BinaryAssociation("Has", ends={Property(name, place, multiplicity=Multiplicity(0, "*")), Property("lot", lot)})
    first = ObjectBuilder(place).name("first").attributes(number=1).build()

    north = ObjectBuilder(lot).name("north").link(first, name).build()

    assert [end.object for end in north.link_ends()] == [first]
    assert north.slots == [] and north.classifier is lot


def test_an_unknown_name_is_still_refused():
    with pytest.raises(AttributeError, match="has no attribute or link 'color'"):
        ObjectBuilder(Class("ParkingLot")).name("north").attributes(color="red").build()


@pytest.mark.parametrize("name", ["slots", "classifier", "name_"])
def test_an_object_diagram_with_that_attribute_is_converted_and_exported(tmp_path, name):
    lot = Class("ParkingLot", attributes={Property(name, StringType)})
    lot.id = "c-lot"
    domain = DomainModel("City", types={lot})
    payload = {"title": "City objects", "model": {"version": "4.0.0", "type": "ObjectDiagram", "edges": [], "nodes": [{
        "id": "o-north", "type": "objectName", "position": {"x": 0, "y": 0}, "width": 160, "height": 60,
        "data": {"name": "north", "classId": "c-lot", "methods": [],
                 "attributes": [{"id": "s", "name": name, "value": "Esch"}]},
    }]}}

    model = process_object_diagram(payload, domain)

    [north] = model.objects
    assert north.name_ == "north" and _slots(north) == {name: "Esch"}
    assert model.validate()["success"]
    path = tmp_path / "objects.py"
    object_model_to_code(model, str(path))
    source = path.read_text(encoding="utf-8")
    assert "north" in source and f"{name}=" in source
