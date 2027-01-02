"""A B-UML file the backend exports is read back by both import endpoints as what it was."""

import sys
import types

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters import (
    detect_diagram_type, single_diagram_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json import (
    _safe_buml_loader, class_diagram_converter,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import fold_hidden_containers

IMPORTS = ["get-json-model", "get-project-json-model"]


def _node(node_id, node_type, **data):
    return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
            "data": data}


def _class(node_id, name, attributes=(), methods=()):
    return _node(node_id, "class", name=name, attributes=list(attributes), methods=list(methods))


def _model(diagram_type, nodes, edges=()):
    return {"version": "4.0.0", "type": diagram_type, "nodes": list(nodes), "edges": list(edges)}


def _project(**diagrams):
    return {
        "id": "p", "type": "Project", "name": "Demo", "createdAt": "2026-01-01T00:00:00Z",
        "diagrams": {
            key: [{"id": f"{key}-{i}", "title": f"{key} {i}", "model": model} for i, model in enumerate(models)]
            for key, models in diagrams.items()
        },
    }


def _export(client, model, endpoint="export-buml", **fields):
    body = model if endpoint == "export-project-as-buml" else {"title": "Demo", "model": model, **fields}
    response = client.post(f"/besser_api/{endpoint}", json=body)
    assert response.status_code == 200, response.text
    return response.text


def _import(client, endpoint, source):
    """``({diagram type: [model with content, ...]}, warnings)`` of an import."""
    response = client.post(f"/besser_api/{endpoint}", files={"buml_file": ("demo.py", source.encode(), "text/plain")})
    assert response.status_code == 200, response.text
    body = response.json()
    if endpoint == "get-json-model":
        return {body["diagramType"]: [body["model"]]}, body["warnings"]
    found = {}
    for key, entries in body["project"]["diagrams"].items():
        for model in (entry["model"] for entry in entries):
            if model.get("nodes") or model.get("pages"):
                # The type of the model, "BPMNDiagram" in the bucket "BPMN"; a GUI model names none.
                found.setdefault(model.get("type", key), []).append(model)
    return found, body["warnings"]


def _size(model):
    return len(model["nodes"]), len(model.get("edges") or [])


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("as_project", [False, True], ids=["diagram file", "project file"])
def test_a_large_class_diagram_can_be_imported_again(client, endpoint, as_project):
    """200 classes with 8 attributes each were exported without a word and refused on import
    ("BUML AST too complex (27247 nodes > 20000)"), so the file was useless as a backup."""
    model = _model("ClassDiagram", [
        _class(f"c{i}", f"Class{i}", [
            {"id": f"c{i}a{k}", "name": f"attribute{k}", "attributeType": "str", "visibility": "public"}
            for k in range(8)
        ]) for i in range(220)
    ])
    source = (_export(client, _project(ClassDiagram=[model]), "export-project-as-buml") if as_project
              else _export(client, model))
    found, _ = _import(client, endpoint, source)
    [imported] = found["ClassDiagram"]
    assert len(imported["nodes"]) == 220
    assert all(len(node["data"]["attributes"]) == 8 for node in imported["nodes"])


def _edge(edge_id, edge_type, source, target, **data):
    return {"id": edge_id, "type": edge_type, "source": source, "target": target, "data": data}


def _method(name, code):
    return {"id": f"m-{name}", "name": name, "code": code, "implementationType": "code"}


# The body mentions what the old detection looked for in the text of the file.
_STATE_MACHINE = _model("StateMachineDiagram", [
    _node("start", "StateInitialNode", name=""),
    _node("red", "State", name="Red", bodies=[{"id": "b", "name": "stop"}], fallbackBodies=[]),
    _node("green", "State", name="Green", bodies=[], fallbackBodies=[]),
    _node("code", "StateCodeBlock", name="stop", language="python",
          code="def stop(session):\n    session.reply('stop')\n    call_agent(Agent())"),
], [
    _edge("t0", "StateTransition", "start", "red", name=""),
    _edge("t1", "StateTransition", "red", "green", name="timer"),
])

_AGENT = _model("AgentDiagram", [
    _node("hello", "AgentState", name="hello", initial=True, fallbackBodies=[],
          bodies=[{"id": "b", "name": "Hi", "replyType": "text"}]),
])

_COMPONENT = _model("ComponentDiagram", [_node("shop", "component", name="Shop")])
_AGENTIC_COMPONENT = _model("ComponentDiagram", [
    _node("helper", "component", name="Helper", stereotype="agent", agentCategory="llmAgent"),
])
_DEPLOYMENT = _model("DeploymentDiagram", [
    _node("host", "deploymentNode", name="Host"), _node("backup", "deploymentNode", name="Backup"),
], [_edge("path", "DeploymentAssociation", "host", "backup")])
_BPMN = _model("BPMNDiagram", [_node("task", "bpmnTask", name="Pack", taskType="default")])
_KNOWLEDGE_GRAPH = {
    "version": "1.0.0", "type": "KnowledgeGraphDiagram", "edges": [],
    "nodes": [{"id": "k1", "nodeType": "class", "label": "Product", "iri": "http://example.org/Product"}],
}

_CLASS_DIAGRAMS = {
    "method that names an agent": _model("ClassDiagram", [_class("t", "Ticket", methods=[
        _method("assign_agent", "def assign_agent(self):\n    self.contact_agent(1)\n    return Agent()"),
    ])]),
    "method that names a transition": _model("ClassDiagram", [_class("t", "Ticket", methods=[
        _method("add_transition", "def add_transition(self):\n    self.log.add_transition(Project())"),
    ])]),
    "classes named like models": _model("ClassDiagram", [
        _class("a", "Agent"), _class("p", "Project"), _class("s", "StateMachine"), _class("n", "NN"),
    ]),
}


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("model", [
    pytest.param(_STATE_MACHINE, id="state machine"),
    pytest.param(_AGENT, id="agent"),
    pytest.param(_COMPONENT, id="component"),
    pytest.param(_AGENTIC_COMPONENT, id="agentic component"),
    pytest.param(_DEPLOYMENT, id="deployment"),
    pytest.param(_BPMN, id="bpmn"),
    pytest.param(_KNOWLEDGE_GRAPH, id="knowledge graph"),
    *(pytest.param(model, id=name) for name, model in _CLASS_DIAGRAMS.items()),
])
def test_an_exported_diagram_comes_back_as_its_own_type(client, endpoint, model):
    """The type was guessed from words in the file: every state machine (``.new_state(``) and each
    class diagram with ``agent(`` in a method came back as an agent, often empty and without a
    warning; the project import also refused deployment diagrams and knowledge graphs."""
    found, warnings = _import(client, endpoint, _export(client, model))
    assert {diagram_type: [_size(m) for m in models] for diagram_type, models in found.items()} == {
        model["type"]: [_size(model)]}
    assert not warnings


_ORDER_CLASSES = [_class("s", "SupportAgent"), _class("a", "Agent"), _class("p", "Project")]
_ORDER_LINK = _edge("serves", "ClassBidirectional", "s", "p", name="serves", sourceRole="helper", targetRole="work",
                    sourceMultiplicity="1", targetMultiplicity="0..*")
_OBJECTS = _model("ObjectDiagram", [
    _node("joe", "objectName", name="joe", classId="s", attributes=[]),
    _node("smith", "objectName", name="smith", classId="a", attributes=[]),
    _node("move", "objectName", name="move", classId="p", attributes=[]),
], [_edge("l", "ObjectLink", "joe", "move", name="work", associationId="serves")])


def _export_objects(client):
    return _export(client, _OBJECTS, referenceDiagramData=_model("ClassDiagram", _ORDER_CLASSES, [_ORDER_LINK]))


def test_an_exported_object_diagram_comes_back_with_its_classes(client):
    """The objects were left out ("ObjectModel is not part of B-UML"), and with a class called
    ``SupportAgent`` the file came back as an empty agent."""
    found, warnings = _import(client, "get-project-json-model", _export_objects(client))
    assert {t: [_size(m) for m in models] for t, models in found.items()} == {
        "ClassDiagram": [(3, 1)], "ObjectDiagram": [(3, 1)]}
    assert warnings is None
    class_ids = {node["id"]: node["data"]["name"] for node in found["ClassDiagram"][0]["nodes"]}
    objects = {node["data"]["name"]: class_ids[node["data"]["classId"]] for node in found["ObjectDiagram"][0]["nodes"]}
    assert objects == {"joe": "SupportAgent", "smith": "Agent", "move": "Project"}


def test_a_one_diagram_import_of_objects_says_the_classes_are_separate(client):
    found, warnings = _import(client, "get-json-model", _export_objects(client))
    [objects] = found["ObjectDiagram"]
    assert _size(objects) == (3, 1)
    assert _size(objects["referenceDiagramData"]) == (3, 1)
    assert [w["code"] for w in warnings] == ["buml-import-partial"]


def test_object_values_and_links_survive_the_round_trip(client):
    """An int, an enumeration literal, a date, a quoted text and a link end that holds several objects."""
    rows = [("title", "str", "It's \"Dune\""), ("pages", "int", "412"), ("genre", "Genre", "NOVEL"),
            ("bought", "date", "2026-01-31")]
    classes = _model("ClassDiagram", [
        _class("b", "Book", [{"id": f"b-{name}", "name": name, "attributeType": type_, "visibility": "public"}
                             for name, type_, _ in rows]),
        _class("s", "Shelf"),
        _node("g", "class", name="Genre", stereotype="enumeration", methods=[],
              attributes=[{"id": "g1", "name": "NOVEL"}, {"id": "g2", "name": "ESSAY"}]),
    ], [_edge("holds", "ClassBidirectional", "s", "b", name="holds", sourceRole="shelf", targetRole="books",
              sourceMultiplicity="0..1", targetMultiplicity="0..*")])
    objects = _model("ObjectDiagram", [
        _node("dune", "objectName", name="dune", classId="b", attributes=[
            {"id": f"d-{name}", "name": name, "value": value, "attributeId": f"b-{name}"} for name, _, value in rows]),
        _node("solaris", "objectName", name="solaris", classId="b", attributes=[]),
        _node("top", "objectName", name="top", classId="s", attributes=[]),
    ], [_edge("l1", "ObjectLink", "top", "dune", name="l1", associationId="holds"),
        _edge("l2", "ObjectLink", "top", "solaris", name="l2", associationId="holds")])
    source = _export(client, objects, referenceDiagramData=classes)
    for endpoint in IMPORTS:
        found, warnings = _import(client, endpoint, source)
        [imported] = found["ObjectDiagram"]
        names = {node["id"]: node["data"]["name"] for node in imported["nodes"]}
        values = {node["data"]["name"]: {row["name"]: row["value"] for row in node["data"]["attributes"]}
                  for node in imported["nodes"]}
        assert values == {"dune": {name: value for name, _, value in rows}, "solaris": {}, "top": {}}
        assert {frozenset((names[e["source"]], names[e["target"]])) for e in imported["edges"]} == {
            frozenset(("top", "dune")), frozenset(("top", "solaris"))}
        assert [w["code"] for w in warnings or []] == (
            ["buml-import-partial"] if endpoint == "get-json-model" else [])


_PERSON_AND_DOG = """from besser.BUML.metamodel.structural import *
from besser.BUML.metamodel.object import *
name = Property(name="name", type=StringType)
person = Class(name="Person", attributes={name})
dog = Class(name="Dog")
owner = Property(name="owner", type=person, multiplicity=Multiplicity(1, 1))
dogs = Property(name="dogs", type=dog, multiplicity=Multiplicity(0, "*"))
owns = BinaryAssociation(name="owns", ends={owner, dogs})
domain_model = DomainModel(name="D", types={person, dog}, associations={owns})
"""


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("code", [
    pytest.param("""
john = Object(name="john", classifier=person, slots=[
    AttributeLink(attribute=name, value=DataValue(classifier=StringType, value="John"))])
rex = Object(name="rex", classifier=dog)
link = Link(name="l", association=owns, connections=[
    LinkEnd(name="o", association_end=owner, object=john), LinkEnd(name="d", association_end=dogs, object=rex)])
object_model = ObjectModel(name="M", objects={john, rex})
""", id="constructors"),
    pytest.param("""
john: Object = Object(name="john", classifier=person)
john.add_slot(AttributeLink(attribute=name, value=DataValue(classifier=StringType, value="John")))
rex = Object(name="rex", classifier=dog)
john.dogs = rex
object_model = ObjectModel(name="M")
object_model.add_object(john)
object_model.add_object(rex)
""", id="add_slot and add_object"),
    pytest.param("""
rex = dog("rex").build()
john = person("john").attributes(name="John").link(rex, "dogs").build()
object_model = ObjectModel(name="M", objects={john, rex})
""", id="variables not named like the class"),
    pytest.param("""
from besser.BUML.metamodel.object import ObjectModel as Objects
def build():
    rex = dog("rex").build()
    john = person("john").attributes(name="John").build()
    john.dogs = {rex}
    return Objects(name="M", objects={john, rex})
object_model = build()
""", id="helper function and import alias"),
])
def test_objects_are_read_however_the_file_builds_them(client, endpoint, code):
    """Only ``Person("john")...build()`` with a variable named like the class was read. A file with ``Object(...)``,
    the style of the documentation, was refused with its classes, and ``person("john")`` gave an empty diagram."""
    found, warnings = _import(client, endpoint, _PERSON_AND_DOG + code)
    [objects] = found["ObjectDiagram"]
    assert {n["data"]["name"]: (n["data"]["className"], [(row["name"], row["value"]) for row in n["data"]["attributes"]])
            for n in objects["nodes"]} == {"john": ("Person", [("name", "John")]), "rex": ("Dog", [])}
    names = {n["id"]: n["data"]["name"] for n in objects["nodes"]}
    [link] = objects["edges"]
    assert (names[link["source"]], names[link["target"]], link["data"]["name"]) == (
        "john", "rex", "l" if 'Link(name="l"' in code else "dogs")
    if endpoint == "get-project-json-model":
        assert [_size(m) for m in found["ClassDiagram"]] == [(2, 1)] and warnings is None


_AUTHORS_AND_BOOKS = """from besser.BUML.metamodel.structural import *
from besser.BUML.metamodel.object import ObjectModel
Author = Class(name="Author")
Book = Class(name="Book")
wrote = BinaryAssociation(name="wrote", ends={
    Property(name="author", type=Author, multiplicity=Multiplicity(0, 9999)),
    Property(name="books", type=Book, multiplicity=Multiplicity(0, 9999))})
domain_model = DomainModel(name="D", types={Author, Book}, associations={wrote})
b0_obj = Book("b0").build()
b1_obj = Book("b1").build()
b2_obj = Book("b2").build()
x_obj = Author("x").build()
y_obj = Author("y").build()
%s
object_model: ObjectModel = ObjectModel(name="O", objects={b0_obj, b1_obj, b2_obj, x_obj, y_obj})
"""


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("statements, expected", [
    # As version 9.0 exported links drawn from both sides: the last line takes b2 from x when the file runs.
    ("b1_obj.author = y_obj\nb2_obj.author = x_obj\nx_obj.books = {b0_obj, b1_obj}", "b0x b1x b1y b2x"),
    ('x_obj.add_link(b0_obj, "books")\nx_obj.add_link(b1_obj, "books")\ny_obj.add_link(b0_obj, "books")',
     "b0x b0y b1x"),
    # A script that moves b0 reads the same as such an export: b0 keeps both authors.
    ("x_obj.books = {b0_obj, b1_obj}\nb0_obj.author = y_obj", "b0x b0y b1x"),
], ids=["set at both ends", "added", "moved"])
def test_every_link_of_an_exported_file_is_imported_once(client, endpoint, statements, expected):
    found, _ = _import(client, endpoint, _AUTHORS_AND_BOOKS % statements)
    [objects] = found["ObjectDiagram"]
    names = {node["id"]: node["data"]["name"] for node in objects["nodes"]}
    assert " ".join(sorted("".join(sorted((names[edge["source"]], names[edge["target"]])))
                           for edge in objects["edges"])) == expected
    assert all(edge["data"]["associationId"] for edge in objects["edges"])


_BUILD = """def build():
    x = Author("x").build()
    b0 = Book("b0").build()
    b1 = Book("b1").build()
    b0.author = x
    x.books = {b1}
    return ObjectModel(name="P", objects={x, b0, b1})
built = build()"""


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("statements", [
    "found = {b1_obj}\nb0_obj.author = x_obj\nx_obj.books = found",
    "b0_obj.author = x_obj\nx_obj.books = {b1_obj}\ny_obj.books = b2_obj\ny_obj.books = None",
    "b0_obj.author: set = {x_obj}\nx_obj.books: set = {b1_obj}",
    'if __name__ == "__main__":\n    b0_obj.author = x_obj\n    x_obj.books = {b1_obj}',
    _BUILD,
    "x_obj = Author('x').link(b0_obj, 'books').build()\nx_obj.books = {b1_obj}",
    "b0_obj.author = x_obj\nb0_obj.author = y_obj",
    "b0_obj.author = x_obj\nx_obj = Author('z').build()",
], ids=["from a variable", "beside an emptied end", "annotated", "in the main block", "in a function", "by the builder",
        "on purpose", "of an object that is gone"])
def test_a_link_the_file_replaces_is_reported(client, endpoint, statements):
    """The import left the link out without a word."""
    _, warnings = _import(client, endpoint, _AUTHORS_AND_BOOKS % statements)
    messages = [warning["message"] for warning in warnings if warning["code"] == "buml-import-repaired"]
    [message] = messages
    assert "b0.author = x" in message or "x.books = b0" in message
    assert "b1" not in message


def test_only_the_first_missing_links_are_listed(client):
    authors = "".join(f"b0_obj.author = Author('a{number}').build()\n" for number in range(8))
    _, warnings = _import(client, "get-json-model", _AUTHORS_AND_BOOKS % authors)
    [message] = [warning["message"] for warning in warnings if warning["code"] == "buml-import-repaired"]
    assert "b0.author = a4 and 3 more." in message


def test_a_file_that_keeps_its_links_has_nothing_to_report(client):
    statements = "x_obj.books = {b0_obj}\nx_obj.books = {b0_obj, b1_obj}\nb2_obj.author = y_obj"
    _, warnings = _import(client, "get-json-model", _AUTHORS_AND_BOOKS % statements)
    assert [warning["code"] for warning in warnings] == ["buml-import-partial"]  # the classes are separate


@pytest.mark.parametrize("as_project", [False, True], ids=["diagram file", "project file"])
def test_links_the_multiplicity_forbids_survive_the_round_trip(client, as_project):
    """Two men with the same two wives: no assignment can give these four links, so the export adds each."""
    classes = _model("ClassDiagram", [_class("m", "Man"), _class("w", "Woman")], [
        _edge("marriage", "ClassBidirectional", "m", "w", name="marriage", sourceRole="husband", targetRole="wife",
              sourceMultiplicity="0..1", targetMultiplicity="0..1")])
    people = {"al": "m", "bo": "m", "cy": "w", "di": "w"}
    pairs = [("al", "cy"), ("al", "di"), ("bo", "cy"), ("bo", "di")]
    objects = _model("ObjectDiagram", [_node(name, "objectName", name=name, classId=cls, attributes=[])
                                       for name, cls in people.items()],
                     [_edge("-".join(pair), "ObjectLink", *pair, name="l", associationId="marriage") for pair in pairs])
    if as_project:
        source = _export(client, _project(ClassDiagram=[classes], ObjectDiagram=[objects]), "export-project-as-buml")
    else:
        source = _export(client, objects, referenceDiagramData=classes)
    found, _ = _import(client, "get-project-json-model", source)
    [imported] = found["ObjectDiagram"]
    names = {node["id"]: node["data"]["name"] for node in imported["nodes"]}
    assert sorted((names[edge["source"]], names[edge["target"]]) for edge in imported["edges"]) == pairs


@pytest.mark.parametrize("statements, expected", [
    ("b0_obj.author = x_obj\nb0_obj.author = y_obj", "b0y"),
    ("b0_obj.author = x_obj\nx_obj.books = {b1_obj}\nb0_obj.author = None", "b1x"),
    ("b0_obj.author = x_obj\nfound = {b1_obj}\nx_obj.books = found", "b1x"),
    ("b0_obj.author = x_obj\nb0_obj = Book('b3').build()\nb0_obj.author = y_obj", "b3y"),
], ids=["set again", "emptied", "set in a variable", "variable used again"])
def test_a_script_that_changes_its_links_is_imported_as_it_ends(client, statements, expected):
    found, _ = _import(client, "get-json-model", _AUTHORS_AND_BOOKS % statements)
    [objects] = found["ObjectDiagram"]
    names = {node["id"]: node["data"]["name"] for node in objects["nodes"]}
    assert ["".join(sorted((names[edge["source"]], names[edge["target"]])))
            for edge in objects["edges"]] == [expected]


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("code, message", [
    ('john = Object(name="john", classifier=person)\nobject_model = ObjectModel(name="M", instances={john})\n',
     "unexpected keyword argument 'instances'"),
    ('john = Object(name="john", classifier=Class(name="Cat"))\nobject_model = ObjectModel(name="M", objects={john})\n',
     "the class of object 'john' is not one of the classes of the file"),
    ('object_model = ObjectModel(name="M")\n', "has no objects"),
], ids=["wrong argument", "class outside the model", "no objects"])
def test_a_file_without_readable_objects_gives_its_class_diagram(client, endpoint, code, message):
    """The classes were lost: the import answered 400, or 200 with an empty object diagram."""
    found, warnings = _import(client, endpoint, _PERSON_AND_DOG + code)
    assert {t: [_size(m) for m in models] for t, models in found.items()} == {"ClassDiagram": [(2, 1)]}
    assert message in warnings[-1]["message"]


def test_a_file_that_takes_too_long_is_not_loaded_a_second_time(monkeypatch):
    loads = []

    def load(*args, **kwargs):
        loads.append(args)
        return safe_load_buml(*args, **kwargs)

    safe_load_buml = class_diagram_converter.safe_load_buml
    monkeypatch.setattr(class_diagram_converter, "safe_load_buml", load)
    monkeypatch.setattr(_safe_buml_loader, "_MAX_RUN_SECONDS", -1)
    with pytest.raises(ValueError, match="seconds to build its model"):
        single_diagram_to_json(_PERSON_AND_DOG + 'object_model = ObjectModel(name="M")\n', "ObjectDiagram")
    assert len(loads) == 1


def test_a_class_may_have_the_name_of_an_object_metaclass(client):
    classes = _model("ClassDiagram", [
        _class(name, name, [{"id": f"{name}-a", "name": "size", "attributeType": "int", "visibility": "public"}])
        for name in ("Link", "Object")])
    objects = _model("ObjectDiagram", [_node("l1", "objectName", name="l1", classId="Link", attributes=[])])
    found, _ = _import(client, "get-project-json-model", _export(client, objects, referenceDiagramData=classes))
    assert {t: [_size(m) for m in models] for t, models in found.items()} == {
        "ClassDiagram": [(2, 0)], "ObjectDiagram": [(1, 0)]}


def test_imported_objects_work_with_the_class_diagram_already_in_the_project(client):
    """The export holds no ids, so the imported ``classId`` and ``associationId`` are new and match nothing in the
    project. The editor does not keep ``referenceDiagramData``: with the project's own class diagram the import
    answered "Could not find class for object 'joe'" on validation and on every B-UML export."""
    classes = _model("ClassDiagram", [_class("p", "Party"), _class("o", "Class")], [
        _edge(name, "ClassBidirectional", "p", "o", name=name, sourceRole=f"{name}_by", targetRole=role,
              sourceMultiplicity="0..1", targetMultiplicity="0..*")
        for name, role in (("cancels", "cancelled"), ("places", "orders"))])
    objects = _model("ObjectDiagram", [
        _node("joe", "objectName", name="joe", classId="p", attributes=[]),
        _node("o1", "objectName", name="o1", classId="o", attributes=[]),
    ], [_edge("l", "ObjectLink", "joe", "o1", name="l", associationId="places")])
    found, _ = _import(client, "get-json-model", _export(client, objects, referenceDiagramData=classes))
    [imported] = found["ObjectDiagram"]
    assert {n["data"]["name"]: n["data"]["className"] for n in imported["nodes"]} == {"joe": "Party", "o1": "Class"}
    del imported["referenceDiagramData"]

    body = {"title": "Demo", "model": {**imported, "referenceDiagramData": classes}}
    assert client.post("/besser_api/validate-diagram", json=body).json()["isValid"]
    project = _project(ClassDiagram=[classes], ObjectDiagram=[imported])
    for source in (_export(client, imported, referenceDiagramData=classes),
                   _export(client, project, "export-project-as-buml")):
        # The association comes back from the end the imported link leads to, and the link keeps its name.
        assert 'joe_obj.add_link(o1_obj, "orders", name="l")' in source


@pytest.mark.parametrize("endpoint", IMPORTS)
def test_an_exported_quantum_circuit_comes_back(client, endpoint):
    circuit = {"type": "QuantumCircuitDiagram", "cols": [["H", 1], ["\u2022", "X"]]}
    source = _export(client, _project(QuantumCircuitDiagram=[circuit]), "export-project-as-buml")
    response = client.post(f"/besser_api/{endpoint}", files={"buml_file": ("demo.py", source.encode(), "text/plain")})
    assert response.status_code == 200, response.text
    body = response.json()
    model = body["model"] if endpoint == "get-json-model" else (
        body["project"]["diagrams"]["QuantumCircuitDiagram"][0]["model"])
    assert model["cols"] == circuit["cols"]


def test_an_empty_class_diagram_comes_back_empty(client):
    response = client.post("/besser_api/get-json-model", files={
        "buml_file": ("demo.py", _export(client, _model("ClassDiagram", [])).encode(), "text/plain")})
    assert response.status_code == 200, response.text
    assert (response.json()["diagramType"], response.json()["model"]["nodes"]) == ("ClassDiagram", [])


def test_a_file_that_is_nested_too_deeply_is_refused():
    source = "if 1:\n x = 1\n" + "elif 1:\n x = 1\n" * 3000
    with pytest.raises(ConversionError, match="nested too deeply"):
        detect_diagram_type(source)


@pytest.mark.parametrize("source, expected", [
    ("def build():\n    return DomainModel(name='D')\nmodel = build()\n", "ClassDiagram"),
    ("def build():\n    return StateMachine(name='S')\n", "StateMachineDiagram"),
    ("if __name__ == '__main__':\n    agent = Agent('a')\n", "AgentDiagram"),
    ("from besser.BUML.metamodel.state_machine.state_machine import StateMachine as Machine\nm = Machine('m')\n",
     "StateMachineDiagram"),
    ("import besser.BUML.metamodel.structural as uml\nm = uml.DomainModel(name='D')\n", "ClassDiagram"),
    ("def body(session):\n    Agent('x')\nsm = StateMachine('s')\ns = sm.new_state('a')\ns.set_body(body)\n",
     "StateMachineDiagram"),
    ("Agent = Class(name='Agent')\nmodel = DomainModel(name='D', types={Agent})\njoe = Agent('joe')\n",
     "ClassDiagram"),
    ("Book = Class(name='Book')\nBook.add_attribute(Property(name='t', type=StringType))\n", "ClassDiagram"),
    ("# DomainModel(\nx = 'Agent('\n", ""),
])
def test_the_type_comes_from_the_constructor_the_file_calls(source, expected):
    assert detect_diagram_type(source) == expected


@pytest.mark.parametrize("source, expected", [
    ("def a():\n    Agent = 1\n    DomainModel()\na()\nAgent('x')\n", "AgentDiagram"),
    ("def c():\n    Agent()\ndef a():\n    def c():\n        pass\na()\nc()\nDomainModel()\n", "AgentDiagram"),
    ("import besser as uml\ndef a():\n    uml = 1\na()\numl.StateMachine('s')\n", "StateMachineDiagram"),
    ("def a():\n    from besser import Agent as Class\na()\nClass('x')\n", "ClassDiagram"),
])
def test_what_a_function_binds_ends_with_the_function(source, expected):
    assert detect_diagram_type(source) == expected


@pytest.mark.parametrize("source", [
    lambda count: "DomainModel()\n" + _functions(count) + "".join(f"f{i}()\n" for i in range(count)),
    lambda count: _functions(count),
], ids=["called", "only defined"])
def test_the_type_of_a_file_with_many_functions_is_found_in_linear_time(assert_scales_linearly, source):
    """Every function a file calls copied all names: 40,000 small ones took 35 s of CPU, before the time limit of
    the loader applies. Eight times the functions took about 60 times as long."""
    assert_scales_linearly(lambda count: lambda text=source(count): detect_diagram_type(text), 5_000)


def _functions(count):
    return "".join(f"def f{i}():0\n" for i in range(count))


def _box(node_id, class_name, **values):
    return _node(node_id, "UserModelName", name=node_id, className=class_name, methods=[], attributes=[
        {"id": f"{node_id}-{key}", "name": key, "value": value, "attributeOperator": "=="}
        for key, value in values.items()
    ])


def _user_link(edge_id, source, target):
    return _edge(edge_id, "ObjectLink", source, target, name="", points=[])


_TEENAGER = _model("UserDiagram", [
    _box("user_1", "User", name="Teenager"), _box("info_1", "Personal_Information", age="17"),
], [_user_link("l", "user_1", "info_1")])
# The canvas links a User to these directly; the metamodel puts Accessibility and Competence in between.
_PARAPLEGIC = _model("UserDiagram", [
    _box("user_1", "User", name="Paraplegic"),
    _box("disability_1", "Disability", name="Paraplegia", affects="Mobility"),
    _box("disability_2", "Disability", name="Myopia", affects="Vision"),
    _box("skill_1", "Skill", name="Chess"),
], [_user_link("l1", "user_1", "disability_1"), _user_link("l2", "disability_2", "user_1"),
    _user_link("l3", "user_1", "skill_1")])


def _profile(model):
    """The boxes with their values, and which boxes are linked."""
    names = {node["id"]: node["data"]["name"] for node in model["nodes"]}
    boxes = {node["data"]["name"]: (node["data"]["className"],
                                    {row["name"]: row["value"] for row in node["data"]["attributes"]})
             for node in model["nodes"]}
    return boxes, sorted(sorted((names[edge["source"]], names[edge["target"]])) for edge in model["edges"])


@pytest.mark.parametrize("endpoint", IMPORTS)
@pytest.mark.parametrize("model", [_TEENAGER, _PARAPLEGIC], ids=["teenager", "paraplegic"])
def test_an_exported_user_diagram_comes_back_the_same(client, endpoint, model):
    """"Export as B-UML" on a user diagram answered "Unsupported or missing diagram type"."""
    found, warnings = _import(client, endpoint, _export(client, model))
    assert list(found) == ["UserDiagram"] and not warnings
    assert _profile(found["UserDiagram"][0]) == _profile(model)
    # And once more: what was imported can be exported.
    assert _export(client, found["UserDiagram"][0])


def test_a_project_with_user_profiles_comes_back_without_extra_boxes(client):
    """A User box linked to a Disability, Skill or Education stopped the whole project export ("Could
    not find association for link ''"): the hidden grouping classes were not put back in between."""
    source = _export(client, _project(UserDiagram=[_TEENAGER, _PARAPLEGIC]), "export-project-as-buml")
    found, _ = _import(client, "get-project-json-model", source)
    assert [_profile(model) for model in found["UserDiagram"]] == [_profile(_TEENAGER), _profile(_PARAPLEGIC)]

    found, _ = _import(client, "get-json-model", source)
    assert _profile(found["UserDiagram"][0]) == _profile(_TEENAGER)


def test_a_grouping_box_that_holds_something_stays():
    box = _box("accessibility_1", "Accessibility")
    nodes = [_box("u", "User"), box, _box("d", "Disability")]
    edges = [_user_link("l1", "u", "accessibility_1"), _user_link("l2", "accessibility_1", "d")]
    assert [node["id"] for node in fold_hidden_containers(nodes, edges)[0]] == ["u", "d"]

    named = {**box, "data": {**box["data"], "name": "My aids"}}
    assert fold_hidden_containers([nodes[0], named, nodes[2]], edges)[0][1] is named
    # Not linked to a user: nothing to link its children to.
    assert fold_hidden_containers(nodes, edges[1:]) == (nodes, edges[1:])


_GUI = {"type": "GUINoCodeDiagram", "styles": [], "pages": [
    {"id": f"page-{name}", "name": name, "frames": [{"component": {"type": "wrapper", "components": [
        {"tagName": "h1", "attributes": {"id": f"title-{name}"}, "components": [
            {"type": "textnode", "content": f"Welcome to {name}"}]},
    ]}}]} for name in ("Home", "Orders")
]}


@pytest.mark.parametrize("endpoint", IMPORTS)
def test_a_gui_is_exported_without_a_class_diagram(client, endpoint):
    """The export left the screens out and answered 200 with ``models=[]``: a backup without them."""
    source = _export(client, _project(GUINoCodeDiagram=[_GUI, _GUI]), "export-project-as-buml")
    found, _ = _import(client, endpoint, source)
    # One diagram, or both with their ids; and no class diagram made up for them.
    assert list(found) == ["GUINoCodeDiagram"]
    assert len(found["GUINoCodeDiagram"]) == (1 if endpoint == "get-json-model" else 2)
    for gui in found["GUINoCodeDiagram"]:
        assert [page["name"] for page in gui["pages"]] == ["Home", "Orders"]
        assert "Welcome to Orders" in str(gui["pages"][1])


def test_objects_without_their_class_diagram_are_not_left_out_silently(client):
    """They cannot be written without their classes; the export dropped them and answered 200."""
    response = client.post("/besser_api/export-project-as-buml", json=_project(ObjectDiagram=[_OBJECTS]))
    assert response.status_code == 400
    assert "The object diagram 'ObjectDiagram 0' cannot be exported without the class diagram" in response.text


def test_the_export_of_an_agent_does_not_translate_it(client, monkeypatch):
    """The language of its configuration is the one it is generated in."""
    monkeypatch.setitem(sys.modules, "deep_translator", types.SimpleNamespace(
        GoogleTranslator=lambda source, target: types.SimpleNamespace(translate=lambda text: f"[{target}] {text}")))
    exported = _export(client, _AGENT, config={"language": "french"})
    assert "Hi" in exported and "[fr]" not in exported
