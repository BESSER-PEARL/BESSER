"""A str attribute with a max_length makes the generated API refuse a longer value."""
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

SCRIPT = """
    with client:
        answers = {
            "inside": client.post("/person/", json={"name": "abcde", "note": "x" * 500}).status_code,
            "outside": client.post("/person/", json={"name": "abcdef", "note": "n"}).status_code,
            "update_outside": client.put("/person/1/", json={"name": "abcdefg", "note": "n"}).status_code,
        }
    print(json.dumps(answers))
"""


def test_a_value_longer_than_max_length_is_refused(run_generated_backend):
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=5),
        Property(name="note", type=StringType),
    })
    answers = run_generated_backend(DomainModel(name="People", types={person}), SCRIPT)
    assert answers == {"inside": 200, "outside": 422, "update_outside": 422}
