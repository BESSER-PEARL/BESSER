"""A value range on an optional attribute lets null through and still refuses a value outside it."""
from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType

SCRIPT = """
    with client:
        answers = {
            "inside": client.post("/person/", json={"name": "a", "bonus": 5}).status_code,
            "null": client.post("/person/", json={"name": "b", "bonus": None}).status_code,
            "omitted": client.post("/person/", json={"name": "c"}).status_code,
            "outside": client.post("/person/", json={"name": "d", "bonus": 11}).status_code,
            "update_to_null": client.put("/person/1/", json={"name": "a", "bonus": None}).status_code,
            "update_outside": client.put("/person/1/", json={"name": "a", "bonus": -1}).status_code,
        }
    print(json.dumps(answers))
"""


def test_null_is_accepted_and_an_out_of_range_value_is_refused(run_generated_backend):
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType),
        Property(name="bonus", type=IntegerType, is_optional=True, min_value=0, max_value=10),
    })
    answers = run_generated_backend(DomainModel(name="People", types={person}), SCRIPT)
    assert answers == {"inside": 200, "null": 200, "omitted": 200, "outside": 422,
                       "update_to_null": 200, "update_outside": 422}
