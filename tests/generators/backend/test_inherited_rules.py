"""A class keeps the rules of its parents when it has rules of its own on the same attributes."""
from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, Generalization, IntegerType, Property, StringType,
)


def test_a_child_with_its_own_rules_is_refused_for_the_parents_too(run_generated_backend):
    person = Class("Person", attributes={Property("name", StringType), Property("points", IntegerType, min_value=0),
                                         Property("low", IntegerType), Property("high", IntegerType)})
    student, teacher = Class("Student"), Class("Teacher")
    model = DomainModel(
        "School", types={person, student, teacher},
        generalizations={Generalization(person, student), Generalization(person, teacher)},
        constraints={
            Constraint("capped", student, "context Student inv capped: self.points <= 100", "OCL"),
            Constraint("ordered", person, "context Person inv ordered: self.low <= self.high", "OCL"),
            Constraint("close", student, "context Student inv close: self.high <= self.low + 10", "OCL"),
        })
    answers = run_generated_backend(model, """
        def status(path, **values):
            return client.post(path, json={"name": "Ann", "points": 1, "low": 1, "high": 2, **values}).status_code
        print(json.dumps({path: [status(path), status(path, points=-5), status(path, points=101),
                                 status(path, low=3), status(path, high=50)]
                          for path in ("/person/", "/student/", "/teacher/")}))
    """)
    assert answers == {"/person/": [200, 422, 200, 422, 200], "/student/": [200, 422, 422, 422, 422],
                       "/teacher/": [200, 422, 200, 422, 200]}
