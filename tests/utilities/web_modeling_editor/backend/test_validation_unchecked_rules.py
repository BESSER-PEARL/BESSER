"""/validate-diagram does not call a rule valid that no generated application checks, and says which of them
leaves out a rule that others check."""
import pytest

RULES = {
    "simple": "self.pages > 0",
    "unique": "Book.allInstances()->isUnique(title)",
    "across": "self.library.capacity > self.pages",
    "nowhere": "Book.allInstances()->size() < 100",
}


@pytest.fixture
def validate(client):
    def post(generator=None, rules=RULES):
        nodes = [{"id": f"c-{cls}", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                  "data": {"name": cls, "methods": [], "attributes": [
                      {"id": f"{cls}-{name}", "name": name, "attributeType": kind, "visibility": "public"}
                      for name, kind in attributes]}}
                 for cls, attributes in (("Book", [("title", "str"), ("pages", "int")]), ("Library", [("capacity", "int")]))]
        link = {"id": "holds", "type": "ClassBidirectional", "source": "c-Book", "target": "c-Library",
                "data": {"name": "holds", "sourceRole": "books", "sourceMultiplicity": "0..*",
                         "targetRole": "library", "targetMultiplicity": "1", "points": []}}
        nodes += [{"id": name, "type": "ClassOCLConstraint", "position": {"x": 0, "y": 200}, "width": 200, "height": 80,
                   "data": {"name": "", "expression": f"context Book inv {name}: {rule}"}} for name, rule in rules.items()]
        response = client.post("/besser_api/validate-diagram", json={
            "title": "Library", "generator": generator,
            "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes, "edges": [link]}})
        assert response.status_code == 200
        body = response.json()
        assert body["isValid"] is True and body["invalid_constraints"] == []
        named = lambda messages: {name: message for name in rules for message in messages if f"inv {name}]" in message}
        return named(body["valid_constraints"]), named(body["warnings"])
    return post


def test_a_rule_no_application_checks_is_a_warning_and_not_valid(validate):
    valid, warned = validate()
    assert set(warned) == {"nowhere"}
    assert "is not checked by a FastAPI backend or a web application or a Django project" in warned["nowhere"]
    assert set(valid) == {"simple", "unique", "across"}
    assert "ot checked" not in valid["simple"] + valid["unique"]
    assert "Not checked by a Django project: " in valid["across"]


@pytest.mark.parametrize("generator, left_out", [
    ("django", {"across", "nowhere"}), ("backend", {"nowhere"}), ("web_app", {"nowhere"}), ("python", set()),
])
def test_the_generator_about_to_run_decides(validate, generator, left_out):
    valid, warned = validate(generator)
    assert set(warned) == left_out and set(valid) == set(RULES) - left_out


def test_rules_every_application_checks_add_nothing(validate):
    valid, warned = validate(rules={"simple": RULES["simple"]})
    assert warned == {} and valid["simple"] == "✅ [Book inv simple] 'context Book inv simple: self.pages > 0'"
