"""/validate-diagram points each finding at the diagram elements it is about (issue #896).

``findings`` repeats every message of ``errors``, ``invalid_constraints``, ``warnings`` and
``valid_constraints`` with its severity and the ids of the elements it names, most specific first,
so the editor can select and centre them. Only ids of the submitted diagram are sent.
"""

import asyncio

import pytest

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram


def _class(node_id, name, attributes=(), stereotype=None):
    data = {"name": name, "methods": [], "attributes": [
        {"id": row_id, "name": row_name, "attributeType": row_type, "visibility": "public"}
        for row_id, row_name, row_type in attributes
    ]}
    if stereotype:
        data["stereotype"] = stereotype
    return {"id": node_id, "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": data}


def _constraint(node_id, expression):
    return {"id": node_id, "type": "ClassOCLConstraint", "position": {"x": 0, "y": 200}, "width": 200,
            "height": 80, "data": {"name": "", "expression": expression}}


def _diagram(diagram_type, nodes, edges=(), **extra):
    return {"title": "Findings", "model": {"version": "4.0.0", "type": diagram_type, "nodes": list(nodes),
                                           "edges": list(edges), **extra}}


def _class_diagram(*nodes, edges=()):
    return _diagram("ClassDiagram", nodes, edges)


def _state(node_id, name):
    return {"id": node_id, "type": "State", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
            "data": {"name": name, "bodies": [], "fallbackBodies": []}}


def _object_diagram(object_rows, constraint=None):
    reference_nodes = [_class("c1", "Book", [("a1", "title", "str")])]
    if constraint:
        reference_nodes.append(_constraint("k1", constraint))
    obj = {"id": "o1", "type": "objectName", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
           "data": {"name": "b1", "classId": "c1", "className": "Book", "methods": [], "attributes": object_rows}}
    return _diagram("ObjectDiagram", [obj], referenceDiagramData={
        "version": "4.0.0", "type": "ClassDiagram", "nodes": reference_nodes, "edges": []})


@pytest.fixture
def validate(client):
    def post(payload):
        response = client.post("/besser_api/validate-diagram", json=payload)
        assert response.status_code == 200
        return response.json()
    return post


def _finding(body, starts_with):
    """The one finding whose message starts with ``starts_with``."""
    [finding] = [f for f in body["findings"] if f["message"].startswith(starts_with)]
    return finding


def _assert_mirrors_lists(body):
    """One finding per message of the string lists, in their order, with the matching severity."""
    expected = (
        [(m, "error") for m in body["errors"]]
        + [(m, "error") for m in body.get("invalid_constraints", [])]
        + [(m, "warning") for m in body["warnings"]]
        + [(m, "info") for m in body.get("valid_constraints", [])]
    )
    assert [(f["message"], f["severity"]) for f in body["findings"]] == expected


# --- Construction errors: the processor knows the node --------------------------------------------

def test_a_duplicate_attribute_points_at_the_attribute_and_its_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str"), ("a2", "title", "int")])))

    finding = _finding(body, "Duplicate attribute name 'title'")
    assert finding == {"message": finding["message"], "severity": "error", "elementIds": ["a2", "c1"]}
    assert body["errors"] == [finding["message"]]


def test_an_unknown_attribute_type_points_at_the_attribute_and_its_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "author", "Autor")])))

    assert _finding(body, "Unknown type 'Autor'")["elementIds"] == ["a1", "c1"]


def test_a_duplicate_class_name_points_at_the_second_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str")]),
                                   _class("c2", "Book", [("a2", "isbn", "str")])))

    [finding] = body["findings"]
    assert finding["severity"] == "error"
    assert finding["elementIds"] == ["c2"]


# --- Metamodel checks: validate() names the elements ----------------------------------------------

def test_an_isolated_class_warning_points_at_the_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str")]), _class("c2", "Empty")))

    assert _finding(body, "Isolated class: 'Empty'") == {
        "message": _finding(body, "Isolated class")["message"], "severity": "warning", "elementIds": ["c2"]}


def test_an_empty_enumeration_points_at_the_enumeration(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str")]),
                                   _class("e1", "Genre", stereotype="Enumeration")))

    assert _finding(body, "Empty enumeration: 'Genre'")["elementIds"] == ["e1"]


def test_an_id_attribute_warning_points_at_the_attribute_then_the_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "id", "int"), ("a2", "title", "str")])))

    assert _finding(body, "Attribute 'id' is not the identifier")["elementIds"] == ["a1", "c1"]


def test_validate_names_its_elements_in_the_metamodel():
    """The message is the plain text it always was; the elements ride along on it."""
    from besser.BUML.metamodel.structural import Class, DomainModel, ValidationIssue

    empty = Class(name="Empty", id="c-empty")
    result = DomainModel(name="M", types={empty}).validate(raise_exception=False)

    [warning] = [w for w in result["warnings"] if w.startswith("Isolated class")]
    assert isinstance(warning, ValidationIssue)
    assert warning.element_ids == ("c-empty",)
    assert type(str(warning)) is str and str(warning) == warning


# --- OCL ------------------------------------------------------------------------------------------

def test_an_ocl_parse_error_points_at_the_constraint_box(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str")]),
                                   _constraint("k1", "context Book inv b: self.titel <> 'x'")))

    finding = _finding(body, "Warning:")
    assert "titel" in finding["message"]
    assert finding["elementIds"] == ["k1"]


def test_a_checked_constraint_points_at_the_constraint_and_its_context_class(validate):
    body = validate(_class_diagram(_class("c1", "Book", [("a1", "title", "str")]),
                                   _constraint("k1", "context Book inv a: self.title <> 'x'")))

    [entry] = body["valid_constraints"]
    assert _finding(body, entry) == {"message": entry, "severity": "info", "elementIds": ["k1", "c1"]}


def test_a_violated_invariant_is_an_error_whose_ids_on_the_class_diagram_are_left_out(validate, route_settings):
    """The constraint lives on the reference class diagram, not on the object diagram being checked."""
    route_settings.ocl_evaluation_enabled = True

    body = validate(_object_diagram([{"id": "oa1", "name": "title", "attributeType": "str", "value": "x"}],
                                    constraint="context Book inv NotX: self.title <> 'x'"))

    [violation] = body["invalid_constraints"]
    assert _finding(body, violation) == {"message": violation, "severity": "error", "elementIds": []}


# --- Other diagram types --------------------------------------------------------------------------

def test_a_duplicate_state_name_points_at_the_duplicate_then_the_first_state(validate):
    initial = {"id": "init", "type": "StateInitialNode", "position": {"x": 0, "y": 0}, "width": 45,
               "height": 45, "data": {"name": ""}}
    edge = {"id": "t0", "source": "init", "target": "s1", "type": "StateTransition", "data": {"name": ""}}
    body = validate(_diagram("StateMachineDiagram", [initial, _state("s1", "Idle"), _state("s2", "Idle")], [edge]))

    # The metamodel refuses the second state when it is built: "Duplicated state in StateMachine (Idle)".
    assert _finding(body, "Duplicated state")["elementIds"] == ["s2", "s1"]


def test_an_object_without_values_points_at_the_object(validate):
    body = validate(_object_diagram([]))

    finding = _finding(body, "Object 'b1'")
    assert finding["severity"] == "warning"
    assert finding["elementIds"] == ["o1"]


def test_an_unnamed_user_profile_points_at_the_profile():
    model = {"version": "4.0.0", "type": "UserDiagram", "nodes": [
        {"id": "u1", "type": "UserModelName", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
         "data": {"name": "user_1", "className": "User", "attributes": []}},
    ], "edges": []}

    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))

    [finding] = [f for f in result["findings"] if "no name" in f["message"]]
    assert finding["severity"] == "warning"
    assert finding["elementIds"] == ["u1"]


# --- Contract -------------------------------------------------------------------------------------

@pytest.mark.parametrize("payload", [
    _class_diagram(_class("c1", "Book", [("a1", "title", "str"), ("a2", "title", "int")])),
    _class_diagram(_class("c1", "Book", [("a1", "id", "int")]), _class("c2", "Empty"),
                   _constraint("k1", "context Book inv a: self.id > 0")),
    _object_diagram([]),
    _diagram("ObjectDiagram", []),                      # no reference diagram: early return
    _diagram("GUINoCodeDiagram", []),                   # always valid: early return
    _diagram("NoSuchDiagram", []),                      # unsupported: early return
], ids=["construction-error", "warnings-and-ocl", "object", "no-reference", "gui", "unsupported"])
def test_findings_mirror_the_string_lists(validate, payload):
    _assert_mirrors_lists(validate(payload))


def test_an_id_that_is_not_on_the_submitted_diagram_is_left_out(validate):
    """Ids are only sent when the editor can find them on the canvas that was checked."""
    body = validate(_object_diagram([], constraint="context Book inv a: self.title <> 'x'"))

    assert body["findings"]
    assert {i for f in body["findings"] for i in f["elementIds"]} <= {"o1"}


def test_the_openapi_schema_declares_the_finding_shape():
    schemas = app.openapi()["components"]["schemas"]

    finding = schemas["ValidationFinding"]
    assert finding["properties"]["severity"]["enum"] == ["error", "warning", "info"]
    assert set(finding["required"]) == {"message", "severity", "elementIds"}
    assert schemas["ValidationResponse"]["properties"]["findings"]["items"] == {
        "$ref": "#/components/schemas/ValidationFinding"}


# ---------------------------------------------------------------------------
# Every problem of a class diagram in one answer
# ---------------------------------------------------------------------------

def _line(edge_id, source, target, kind="ClassBidirectional", **data):
    return {"id": edge_id, "type": kind, "source": source, "target": target,
            "data": {"sourceMultiplicity": "1", "targetMultiplicity": "0..*", **data}}


def _errors(body):
    return {tuple(f["elementIds"]): f["message"] for f in body["findings"] if f["severity"] == "error"}


def test_all_problems_of_a_first_drawing_come_together_each_at_its_element(validate):
    body = validate(_class_diagram(
        _class("c1", "Member", [("a1", "email", "picture"), ("a2", "level", "Levl"), ("a3", "name", "str")]),
        _class("c2", "Team", [("a4", "name", "str"), ("a5", "name", "str")]),
        _class("e1", "Level", [("l1", "18plus", ""), ("l2", "adult", ""), ("l3", "adult", "")], "enumeration"),
        edges=[_line("r1", "c1", "c2", name="plays in"), _line("r2", "c2", "c1", sourceMultiplicity="many")],
    ))
    errors = _errors(body)
    assert set(errors) == {("a1", "c1"), ("a2", "c1"), ("a5", "c2"), ("l1", "e1"), ("l3", "e1"), ("r1",), ("r2",)}
    assert errors["a1", "c1"].startswith("Unknown type 'picture' of attribute 'Member.email'")
    assert "did you mean 'Level'?" in errors["a2", "c1"]
    assert errors["r1",].startswith("Relationship between 'Member' and 'Team': 'plays in' is invalid.")
    assert errors["r2",].startswith("Relationship between 'Team' and 'Member': ")
    _assert_mirrors_lists(body)


def test_what_refers_to_a_refused_class_is_no_second_problem(validate):
    body = validate(_class_diagram(
        _class("c1", "Mem ber", [("a1", "since", "dat")]),
        _class("c2", "Team", [("a2", "captain", "Mem ber"), ("a3", "level", "Lev el")]),
        _class("e1", "Lev el", [("l1", "low", "")], "enumeration"),
        edges=[_line("r1", "c1", "c2"), _line("r2", "c1", "c2", "ClassInheritance")],
    ))
    assert set(_errors(body)) == {("c1",), ("a1", "c1"), ("e1",)}


def test_generation_answers_with_the_same_list(client):
    diagram = _class_diagram(_class("c1", "Member", [("a1", "email", "picture"), ("a2", "photo", "image")]))
    response = client.post("/besser_api/generate-output", json={**diagram, "generator": "python"})
    assert response.status_code == 400
    lines = response.json()["detail"].splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "Unknown type 'picture' of attribute 'Member.email'", "Unknown type 'image' of attribute 'Member.photo'"]
