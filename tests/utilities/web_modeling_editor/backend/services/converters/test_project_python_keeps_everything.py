"""A project saved as Python and opened again holds what it held: one round trip per element that used to be lost.

Every test goes the way of a user: the project JSON of the editor, ``project_to_code``, ``project_to_json``.
"""

import copy
import json
import runpy
import sys
import types

import pytest

from besser.BUML.metamodel.structural import MethodImplementationType
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    class_buml_to_json,
    parse_buml_content,
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import project_to_json
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.project_converter import (
    json_to_buml_project,
)
from besser.utilities.web_modeling_editor.backend.services.converters.layout_adoption import adopt_layout


def node(node_id, type_, name="", parent=None, **data):
    result = {"id": node_id, "type": type_, "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
              "data": {"name": name, **data}}
    return {**result, "parentId": parent} if parent else result


def edge(edge_id, type_, source, target, **data):
    return {"id": edge_id, "type": type_, "source": source, "target": target, "data": {"points": [], **data}}


def attribute(row_id, name, type_="str"):
    return {"id": row_id, "name": name, "attributeType": type_, "visibility": "public"}


def class_node(node_id, name, attributes=(), methods=(), **data):
    return node(node_id, "class", name, attributes=list(attributes), methods=list(methods), **data)


def diagram(type_, nodes, edges=(), title="Diagram", diagram_id="d1", **extra):
    model = {"version": "4.0.0", "type": type_, "nodes": nodes, "edges": list(edges)}
    return {"id": diagram_id, "title": title, "model": model, **extra}


def to_python(tmp_path, diagrams, **project):
    data = {"id": "p", "type": "Project", "name": "P", "description": "About it", "owner": "Ada",
            "createdAt": "2026-01-01T00:00:00Z", "diagrams": copy.deepcopy(diagrams), **project}
    path = tmp_path / "project.py"
    project_to_code(project=json_to_buml_project(ProjectInput(**data)), file_path=str(path))
    return path.read_text(encoding="utf-8")


def _state_machine(nodes=(), edges=(), **options):
    """A state machine with the initial state "idle" and what else is given."""
    return diagram("StateMachineDiagram", [node("i", "StateInitialNode"), node("s", "State", "idle"), *nodes],
                   [edge("e0", "StateTransition", "i", "s"), *edges], **options)


def reopened(tmp_path, diagrams, **project):
    """The project's JSON after an export to Python and an import."""
    return project_to_json(to_python(tmp_path, diagrams, **project))


def run(tmp_path):
    """What the file ``to_python`` wrote defines when Python runs it."""
    return runpy.run_path(str(tmp_path / "project.py"))


def of_type(model, *types):
    return [item for item in [*model["nodes"], *model["edges"]] if item["type"] in types]


def notes(model):
    """Each sticky note: its text and the names of the elements it is linked to."""
    names = {n["id"]: n["data"].get("name") or n["data"].get("text") for n in model["nodes"]}
    links = of_type(model, "CommentLink")
    return sorted(
        (note["data"]["name"], sorted(
            names[end] for link in links if note["id"] in (link["source"], link["target"])
            for end in (link["source"], link["target"]) if end != note["id"]))
        for note in of_type(model, "comment"))


# --- Quantum circuits -------------------------------------------------------------------------------------------

STATES = ["|1⟩", "|0⟩", "|+⟩", "|−⟩", "|i⟩", "|−i⟩"]


def test_the_start_state_of_a_quantum_wire_is_kept(tmp_path):
    circuit = {"id": "q", "title": "Circuit", "model": {
        "cols": [["H"]], "gates": [], "gateMetadata": {}, "classicalBitCount": 0, "initialStates": STATES}}

    (back,) = reopened(tmp_path, {"QuantumCircuitDiagram": [circuit]})["diagrams"]["QuantumCircuitDiagram"]

    assert back["model"]["initialStates"] == STATES


def test_a_wire_without_a_start_state_starts_in_the_default_one(tmp_path):
    """A gate dropped below the last wire adds wires without an entry, which the editor saves as null."""
    circuit = {"id": "q", "title": "Circuit", "model": {
        "cols": [["H", 1, 1], [1, 1, "Measure"]], "gates": [], "gateMetadata": {}, "classicalBitCount": 0,
        "initialStates": ["|0⟩", None, "|1⟩"]}}

    (back,) = reopened(tmp_path, {"QuantumCircuitDiagram": [circuit]})["diagrams"]["QuantumCircuitDiagram"]

    assert back["model"]["initialStates"] == ["|0⟩", "|0⟩", "|1⟩"]


def test_start_states_that_are_the_default_leave_the_python_file_as_it_was(tmp_path):
    circuit = {"id": "q", "title": "Circuit", "model": {"cols": [["H"]], "gates": [], "classicalBitCount": 0}}
    drawn = copy.deepcopy(circuit)
    drawn["model"]["initialStates"] = ["|0⟩"] * 5

    assert (to_python(tmp_path, {"QuantumCircuitDiagram": [drawn]})
            == to_python(tmp_path, {"QuantumCircuitDiagram": [circuit]}))


# --- Titles and project settings --------------------------------------------------------------------------------

@pytest.mark.parametrize("bucket, type_, content", [
    ("ClassDiagram", "ClassDiagram", class_node("n", "Book")),
    ("StateMachineDiagram", "StateMachineDiagram", node("n", "StateCodeBlock", "check", code="def check(session):\n    pass")),
    ("BPMN", "BPMNDiagram", node("n", "bpmnTask", "Pay")),
    ("ComponentDiagram", "ComponentDiagram", node("n", "component", "Shop")),
    ("DeploymentDiagram", "DeploymentDiagram", node("n", "deploymentNode", "Server")),
    ("NNDiagram", "NNDiagram", node("n", "NNContainer", "Net")),
])
def test_quotes_in_a_title_keep_the_diagram(tmp_path, bucket, type_, content):
    diagrams = [diagram(type_, [content], title="First", diagram_id="d1"),
                diagram(type_, [content], title='Shop "v2"', diagram_id="d2")]

    back = reopened(tmp_path, {bucket: diagrams})["diagrams"][bucket]

    assert [(d["id"], d["title"], len(of_type(d["model"], content["type"]))) for d in back] == [
        ("d1", "First", 1), ("d2", 'Shop "v2"', 1)]


def test_quotes_in_the_title_of_an_agent_keep_it(tmp_path):
    nodes, edges = [node("i", "StateInitialNode"), node("n", "AgentState", "hello")], [
        edge("e", "AgentStateTransitionInit", "i", "n")]
    agents = [diagram("AgentDiagram", nodes, edges, title=title, diagram_id=title) for title in ("First", 'Shop "v2"')]

    back = reopened(tmp_path, {"AgentDiagram": agents})["diagrams"]["AgentDiagram"]

    assert [d["title"] for d in back] == ["First", 'Shop "v2"']


def test_a_hyphen_in_the_title_of_a_state_machine_is_exported(tmp_path):
    machine = _state_machine(title="order-flow")

    (back,) = reopened(tmp_path, {"StateMachineDiagram": [machine]})["diagrams"]["StateMachineDiagram"]

    assert back["title"] == "order-flow"


def test_an_empty_description_and_owner_stay_empty(tmp_path):
    classes = {"ClassDiagram": [diagram("ClassDiagram", [class_node("n", "Book")])]}

    back = reopened(tmp_path, classes, description="", owner="")

    assert (back["description"], back["owner"]) == ("", "")
    filled = reopened(tmp_path, classes)
    assert (filled["description"], filled["owner"]) == ("About it", "Ada")


# --- Class diagrams ---------------------------------------------------------------------------------------------

def _rule(row_id, expression):
    return {"id": row_id, "name": row_id, "expression": expression}


RULES = [_rule("r-good", "context Book inv many: self.pages > 0"),
         _rule("r-typo", 'context Book inv typo: self.pages > -- "half" done'),
         _rule("r-gone", "context Book::renamed() pre: self.pages > 0")]


def _rules(model):
    """Every rule of a class diagram, wherever it is shown: on its class or in a box of its own."""
    on_classes = [rule for n in of_type(model, "class") for rule in n["data"].get("oclConstraints") or []]
    boxes = [n["data"] for n in of_type(model, "ClassOCLConstraint")]
    return sorted(rule.get("expression") or rule.get("constraint") for rule in on_classes + boxes)


def test_an_ocl_rule_that_cannot_be_read_is_kept(tmp_path):
    book = class_node("n", "Book", [attribute("a", "pages", "int")], oclConstraints=RULES)
    code = to_python(tmp_path, {"ClassDiagram": [diagram("ClassDiagram", [book])]})
    run(tmp_path)

    (back,) = project_to_json(code)["diagrams"]["ClassDiagram"]

    assert _rules(back["model"]) == sorted(rule["expression"] for rule in RULES)
    # A second save keeps it too.
    (again,) = reopened(tmp_path, {"ClassDiagram": [back]})["diagrams"]["ClassDiagram"]
    assert _rules(again["model"]) == _rules(back["model"])


def test_an_ocl_rule_that_cannot_be_read_is_kept_in_the_file_of_one_diagram(tmp_path):
    book = class_node("n", "Book", [attribute("a", "pages", "int")], oclConstraints=RULES)
    model = process_class_diagram(diagram("ClassDiagram", [book]))
    path = tmp_path / "domain_model.py"
    domain_model_to_code(model=model, file_path=str(path))

    assert _rules(class_buml_to_json(parse_buml_content(path.read_text(encoding="utf-8")))) == sorted(r["expression"] for r in RULES)


def _method(name, kind, **link):
    return {"id": f"m-{name}", "name": name, "attributeType": "any", "parameters": [], "implementationType": kind, **link}


LINKED = [_method("lend", "state_machine", stateMachineId="sm-1"),
          _method("search", "quantum_circuit", quantumCircuitId="qc-1"),
          _method("rank", "neural_network", neuralNetworkId="nn-1")]


def _links(model):
    keys = ("implementationType", "stateMachineId", "quantumCircuitId", "neuralNetworkId")
    return {row["name"]: {key: row[key] for key in keys if row.get(key)}
            for n in of_type(model, "class") for row in n["data"]["methods"]}


def test_a_method_keeps_the_diagram_it_is_implemented_by(tmp_path):
    diagrams = {
        "ClassDiagram": [diagram("ClassDiagram", [class_node("n", "Book", methods=LINKED)], diagram_id="c-1"),
                         diagram("ClassDiagram", [class_node("n2", "Book", methods=[_method("lend", "none")])],
                                 diagram_id="c-2")],
        "StateMachineDiagram": [_state_machine(diagram_id="sm-1")],
        "NNDiagram": [diagram("NNDiagram", [node("c", "NNContainer", "Net")], title="Net", diagram_id="nn-1")],
    }

    first, second = reopened(tmp_path, diagrams)["diagrams"]["ClassDiagram"]

    assert _links(first["model"]) == {
        "lend": {"implementationType": "state_machine", "stateMachineId": "sm-1"},
        "search": {"implementationType": "quantum_circuit", "quantumCircuitId": "qc-1"},
        "rank": {"implementationType": "neural_network", "neuralNetworkId": "nn-1"},
    }
    assert _links(second["model"]) == {"lend": {"implementationType": "none"}}


def test_updating_a_diagram_from_its_file_keeps_colours_and_method_links(tmp_path):
    colours = {"fillColor": "#ffeeaa", "strokeColor": "#112233", "textColor": "#445566"}
    old = diagram("ClassDiagram", [class_node("n", "Book", methods=LINKED, **colours), class_node("n2", "Shelf")])
    model = process_class_diagram(copy.deepcopy(old))
    next(m for m in model.get_class_by_name("Book").methods if m.name == "rank").implementation_type = MethodImplementationType.CODE
    path = tmp_path / "domain_model.py"
    domain_model_to_code(model=model, file_path=str(path))

    updated, _ = adopt_layout(old["model"], class_buml_to_json(parse_buml_content(path.read_text(encoding="utf-8"))))

    book, shelf = of_type(updated, "class")
    assert {key: book["data"].get(key) for key in colours} == colours
    assert not set(colours) & set(shelf["data"])
    links = _links(updated)
    assert links["lend"]["stateMachineId"] == "sm-1" and links["search"]["quantumCircuitId"] == "qc-1"
    assert "neuralNetworkId" not in links["rank"]  # the file says it is written as code now


# --- Object diagrams --------------------------------------------------------------------------------------------

def _library(prefix, extra=(), diagram_id="c-1", title="Library"):
    book = class_node(f"{prefix}-book", "Book", [attribute(f"{prefix}-name", "name"), *extra])
    member = class_node(f"{prefix}-member", "Member", [attribute(f"{prefix}-mname", "name")])
    loans = edge(f"{prefix}-loans", "ClassBidirectional", f"{prefix}-member", f"{prefix}-book", name="loans",
                 sourceRole="borrower", targetRole="borrowed", sourceMultiplicity="0..*", targetMultiplicity="0..*")
    return diagram("ClassDiagram", [book, member], [loans], title=title, diagram_id=diagram_id)


def _object(node_id, name, class_id, class_name, **values):
    rows = [{"id": f"{node_id}-{key}", "name": key, "value": value} for key, value in values.items()]
    return node(node_id, "objectName", name, classId=class_id, className=class_name, attributes=rows, methods=[])


def _loan(edge_id, target, **data):
    return edge(edge_id, "ObjectLink", "o-ada", target, associationId="c-loans", **data)


def test_the_name_of_an_object_link_is_kept(tmp_path):
    objects = diagram("ObjectDiagram", [
        _object("o-ada", "ada", "c-member", "Member"), _object("o-1", "dune", "c-book", "Book"),
        _object("o-2", "emma", "c-book", "Book"), _object("o-3", "ulysses", "c-book", "Book"),
    ], [_loan("l-1", "o-1", name="firstLoan"), _loan("l-2", "o-2", name="secondLoan"), _loan("l-3", "o-3")],
        diagram_id="o")
    code = to_python(tmp_path, {"ClassDiagram": [_library("c")], "ObjectDiagram": [objects]})
    run(tmp_path)

    (back,) = project_to_json(code)["diagrams"]["ObjectDiagram"]

    names = {n["id"]: n["data"]["name"] for n in back["model"]["nodes"]}
    assert {frozenset((names[link["source"]], names[link["target"]])): link["data"]["name"]
            for link in of_type(back["model"], "ObjectLink")} == {
        frozenset(("ada", "dune")): "firstLoan", frozenset(("ada", "emma")): "secondLoan",
        frozenset(("ada", "ulysses")): "borrowed"}


def test_a_note_on_an_object_stays_with_the_object(tmp_path):
    objects = diagram("ObjectDiagram", [
        _object("o-ada", "ada", "c-member", "Member"), _object("o-1", "dune", "c-book", "Book"),
        _object("o-2", "emma", "c-book", "Book"), node("t", "comment", "Signed copy"), node("t2", "comment", "Our data"),
    ], [edge("k", "CommentLink", "t", "o-1")], diagram_id="o")
    code = to_python(tmp_path, {"ClassDiagram": [_library("c")], "ObjectDiagram": [objects]})
    run(tmp_path)

    back = project_to_json(code)["diagrams"]

    assert notes(back["ObjectDiagram"][0]["model"]) == [("Our data", []), ("Signed copy", ["dune"])]
    assert "Signed copy" not in str(back["ClassDiagram"])


def test_objects_and_columns_belong_to_the_class_of_their_own_diagram(tmp_path):
    """Two class diagrams with a class of the same name: the file binds each reference to the right one."""
    first = _library("c", extra=[attribute("c-title", "title")])
    second = _library("k", extra=[attribute("k-price", "price")], diagram_id="c-2", title="Shop")
    objects = diagram("ObjectDiagram", [_object("o-1", "dune", "c-book", "Book", title="Dune"),
                                        _object("o-ada", "ada", "c-member", "Member")], [_loan("l", "o-1")],
                      diagram_id="o", references={"ClassDiagram": "c-1"})
    table = {"type": "table", "attributes": {"id": "t", "chart-title": "Books", "data-source": "c-book", "columns": [
        {"field": "title", "fieldId": "c-title", "label": "Title", "columnType": "field"},
        {"field": "name", "fieldId": "c-name", "label": "Name", "columnType": "field"}]}}
    gui = {"id": "g", "title": "Screens", "references": {"ClassDiagram": "c-1"}, "model": {"styles": [], "pages": [
        {"id": "p", "name": "Books", "route_path": "/books",
         "frames": [{"component": {"type": "wrapper", "components": [table]}}]}]}}
    code = to_python(tmp_path, {"ClassDiagram": [first, second], "ObjectDiagram": [objects], "GUINoCodeDiagram": [gui]})

    names = run(tmp_path)
    dune = next(value for value in names.values() if getattr(value, "name_", None) == "dune")
    assert dune.title == "Dune"
    library = names["domain_model_1"]
    assert library.name == "Library" and dune.classifier in library.types
    columns = [value for name, value in names.items() if "_col_" in name]
    assert len(columns) == 2 and all(column.field.owner in library.types for column in columns)

    back = project_to_json(code)["diagrams"]
    assert [(n["data"]["name"], n["data"]["classId"]) for n in of_type(back["ObjectDiagram"][0]["model"], "objectName")
            if n["data"]["name"] == "dune"] == [("dune", "c-book")]
    (book,) = [n for n in of_type(back["ClassDiagram"][0]["model"], "class") if n["data"]["name"] == "Book"]
    screens = json.dumps(back["GUINoCodeDiagram"][0]["model"])
    assert all(row["id"] in screens for row in book["data"]["attributes"])


# --- Notes on the other diagrams --------------------------------------------------------------------------------

NOTED = [
    ("BPMN", "BPMNDiagram", [node("a", "bpmnPool", "Shop"), node("b", "bpmnTask", "Pay", parent="a")], []),
    ("ComponentDiagram", "ComponentDiagram", [node("a", "component", "Shop"), node("b", "component", "Bank")], []),
    ("DeploymentDiagram", "DeploymentDiagram",
     [node("a", "deploymentNode", "Server"), node("b", "deploymentArtifact", "app.jar", parent="a")], []),
    ("NNDiagram", "NNDiagram",
     [node("a", "NNContainer", "Block"), node("main", "NNContainer", "Net"),
      node("r", "NNReference", "Block", parent="main", referenceTarget="a"),
      node("b", "LinearLayer", "fc", parent="main",
           attributes={"name": "fc", "in_features": "4", "out_features": "2"})], [edge("n", "NNNext", "r", "b")]),
]


@pytest.mark.parametrize("bucket, type_, nodes, edges", NOTED, ids=[case[0] for case in NOTED])
def test_sticky_notes_are_kept(tmp_path, bucket, type_, nodes, edges):
    texts = [node("t1", "comment", "Ask \"Ada\"\nabout it"), node("t2", "comment", "On the first"),
             node("t3", "comment", "On the second")]
    links = [edge("k2", "CommentLink", "t2", "a"), edge("k3", "CommentLink", "b", "t3")]
    code = to_python(tmp_path, {bucket: [diagram(type_, nodes + texts, edges + links, title="Plan")]})
    run(tmp_path)

    (back,) = project_to_json(code)["diagrams"][bucket]

    first, second = nodes[0]["data"]["name"], nodes[-1]["data"]["name"]
    assert notes(back["model"]) == [
        ("Ask \"Ada\"\nabout it", []), ("On the first", [first]), ("On the second", [second])]


# --- State machines ---------------------------------------------------------------------------------------------

def _machine(tmp_path, nodes, edges=()):
    code = to_python(tmp_path, {"StateMachineDiagram": [_state_machine(nodes, edges)]})
    run(tmp_path)
    return project_to_json(code)["diagrams"]["StateMachineDiagram"][0]["model"]


def test_a_code_block_nothing_uses_yet_is_kept(tmp_path):
    source = "def later(session):\n    session.reply('later')"
    back = _machine(tmp_path, [node("b", "StateCodeBlock", "later", code=source, language="python"),
                               node("b2", "StateCodeBlock", "plain", code="x = 'one'", language="python")])

    assert {n["data"]["name"]: n["data"]["code"] for n in of_type(back, "StateCodeBlock")} == {
        "later": source, "plain": "x = 'one'"}


@pytest.mark.parametrize("name, code", [
    ("", "print('Hello World')"), ("my code", "def my_code(session):\n\n    pass"), ("on-enter", "x = 1"), ("  ", "x = 1"),
    ("", "def later(session):\n    pass"), ("todo", ""),
])
def test_an_unused_code_block_can_have_any_name_or_none(tmp_path, name, code):
    used = "def my_code(session):\n    session.reply('used')"
    machine = _state_machine([node("s2", "State", "busy", bodies=[{"id": "b", "name": "my_code"}]),
                              node("c", "StateCodeBlock", "my_code", code=used, language="python"),
                              node("b", "StateCodeBlock", name, code=code, language="python")])

    python = to_python(tmp_path, {"StateMachineDiagram": [machine]})
    run(tmp_path)
    (back,) = project_to_json(python)["diagrams"]["StateMachineDiagram"]

    assert [(n["data"]["name"], n["data"]["code"]) for n in of_type(back["model"], "StateCodeBlock")] == [
        ("my_code", used), (name, code)]


def test_what_is_written_on_the_arrow_into_the_final_node_is_kept(tmp_path):
    arrow = {"name": "done", "guard": "count > '1'", "params": "a, b"}
    back = _machine(tmp_path, [node("f", "StateFinalNode"), node("s2", "State", "busy")], [
        edge("e1", "StateTransition", "s", "f", **arrow), edge("e2", "StateTransition", "s", "s2", name="go"),
        edge("e3", "StateTransition", "s2", "f")])

    names = {n["id"]: n["data"]["name"] for n in back["nodes"]}
    finals = {n["id"] for n in of_type(back, "StateFinalNode")}
    arrows = {names[e["source"]]: {k: v for k, v in e["data"].items() if v and k != "points"}
              for e in of_type(back, "StateTransition") if e["target"] in finals}
    assert arrows == {"idle": arrow, "busy": {}}


def test_a_code_block_only_the_final_arrow_names_is_kept(tmp_path):
    source = "def ready(session):\n    return True"
    back = _machine(tmp_path, [node("f", "StateFinalNode"), node("b", "StateCodeBlock", "ready", code=source)],
                    [edge("e1", "StateTransition", "s", "f", guard="ready")])

    assert [n["data"]["code"] for n in of_type(back, "StateCodeBlock")] == [source]


def test_every_note_of_a_state_machine_is_kept(tmp_path):
    back = _machine(tmp_path, [node(f"t{i}", "comment", text) for i, text in enumerate(["one", "two", "three", "four"])],
                    [edge("k1", "CommentLink", "t2", "s"), edge("k2", "CommentLink", "t3", "s")])

    assert notes(back) == [("one\ntwo", []), ("three\nfour", ["idle"])]


# --- BPMN, neural networks, screens -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["Report Generator(daily)", "call model.generate(now)", "bpmn_model.validate("])
def test_a_bpmn_name_that_looks_like_code_is_opened(tmp_path, name):
    model = diagram("BPMNDiagram", [node("a", "bpmnTask", name), node("b", "bpmnTask", "Send")],
                    [edge("e", "BPMNSequenceFlow", "a", "b")])

    (back,) = reopened(tmp_path, {"BPMN": [model]})["diagrams"]["BPMN"]

    assert sorted(n["data"]["name"] for n in of_type(back["model"], "bpmnTask")) == sorted([name, "Send"])


@pytest.mark.parametrize("kind", ["transpose", "split", "interpolate", "pad"])
def test_the_inputs_of_a_tensor_op_are_kept(tmp_path, kind):
    attributes = {"name": "op", "tns_type": kind, "layers_of_tensors": "[fc]", "transpose_dim": "[0, 1]",
                  "split_sizes": "2", "split_dim": "1", "interpolate_size": "[2, 2]", "interpolate_mode": "nearest",
                  "pad_amount": "[[1, 1]]", "pad_mode": "constant"}
    net = diagram("NNDiagram", [
        node("c", "NNContainer", "Net"),
        node("l", "LinearLayer", "fc", parent="c", attributes={"name": "fc", "in_features": "4", "out_features": "2"}),
        node("o", "TensorOp", "op", parent="c", attributes=attributes),
    ], [edge("e", "NNNext", "l", "o")])

    (back,) = reopened(tmp_path, {"NNDiagram": [net]})["diagrams"]["NNDiagram"]

    (op,) = of_type(back["model"], "TensorOp")
    assert "fc" in str(op["data"]["attributes"].get("layers_of_tensors"))


def test_two_sub_networks_of_one_name_keep_their_own_layers(tmp_path):
    def linear(node_id, parent, out):
        return node(node_id, "LinearLayer", node_id, parent=parent,
                    attributes={"name": node_id, "in_features": "4", "out_features": out})
    net = diagram("NNDiagram", [
        node("main", "NNContainer", "Net"), node("mid", "NNContainer", "Middle"),
        node("b1", "NNContainer", "Block"), node("b2", "NNContainer", "Block"),
        linear("one", "b1", "8"), linear("two", "b2", "16"),
        node("r1", "NNReference", "Block", parent="main", referenceTarget="b1"),
        node("r2", "NNReference", "Middle", parent="main", referenceTarget="mid"),
        node("r3", "NNReference", "Block", parent="mid", referenceTarget="b2"),
    ], [edge("e", "NNNext", "r1", "r2")])
    code = to_python(tmp_path, {"NNDiagram": [net]})
    run(tmp_path)

    def layer_of_the_block_in(model):
        """Container name -> the layer of the "Block" it refers to."""
        nodes = {n["id"]: n for n in model["nodes"]}
        layers = {n["parentId"]: n["data"]["name"] for n in of_type(model, "LinearLayer")}
        return {nodes[n["parentId"]]["data"]["name"]: layers[n["data"]["referenceTarget"]]
                for n in of_type(model, "NNReference") if n["data"]["name"] == "Block"}

    (back,) = project_to_json(code)["diagrams"]["NNDiagram"]
    assert layer_of_the_block_in(back["model"]) == {"Net": "one", "Middle": "two"}
    # And once more, from what the import gave.
    (again,) = reopened(tmp_path, {"NNDiagram": [back]})["diagrams"]["NNDiagram"]
    assert layer_of_the_block_in(again["model"]) == {"Net": "one", "Middle": "two"}


def test_the_length_limits_and_the_pattern_of_an_input_are_kept(tmp_path):
    def field(name, kind="text", **attributes):
        return {"type": "gui-input-text", "tagName": "div", "attributes": {
            "id": f"f-{name}", "data-gui-type": kind, "data-label": name, "data-field-name": name, **attributes}}
    plain = {"type": "input", "tagName": "input", "attributes": {
        "id": "f-plain", "type": "text", "name": "plain", "maxlength": "12", "pattern": "[a-z]{2,3}"}}
    form = {"type": "gui-form", "tagName": "form", "attributes": {"id": "form", "data-gui-type": "Form"}, "components": [
        field("Notes", "TextArea", **{"data-max-length": "20", "minlength": "3", "data-required": "true"}), plain]}
    gui = {"id": "g", "title": "Screens", "model": {"styles": [], "pages": [
        {"id": "p", "name": "Books", "route_path": "/books",
         "frames": [{"component": {"type": "wrapper", "components": [form]}}]}]}}

    (back,) = reopened(tmp_path, {"GUINoCodeDiagram": [gui]})["diagrams"]["GUINoCodeDiagram"]

    found = {}

    def collect(value):
        if isinstance(value, dict):
            attributes = value.get("attributes")
            if isinstance(attributes, dict) and str(attributes.get("id", "")).startswith("f-"):
                found[attributes["id"]] = attributes
        for child in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
            collect(child)
    collect(back["model"])
    notes_field, plain_field = found["f-Notes"], found["f-plain"]
    assert (notes_field["data-max-length"], notes_field["minlength"]) == ("20", "3")
    assert (plain_field["maxlength"], plain_field["pattern"]) == ("12", "[a-z]{2,3}")


def test_the_texts_of_an_agent_stay_as_written(tmp_path, monkeypatch):
    """Its configuration names the language it is generated in, and only generating translates."""
    class Translator:
        def __init__(self, source, target):
            self.target = target

        def translate(self, text):
            return f"[{self.target}] {text}"

    monkeypatch.setitem(sys.modules, "deep_translator", types.SimpleNamespace(GoogleTranslator=Translator))
    body = {"id": "b", "name": "Good morning", "replyType": "text"}
    agent = diagram("AgentDiagram", [node("i", "StateInitialNode"), node("n", "AgentState", "hello", bodies=[body])],
                    [edge("e", "AgentStateTransitionInit", "i", "n")], config={"language": "french"})

    code = to_python(tmp_path, {"AgentDiagram": [agent]})

    assert "Good morning" in code and "[fr]" not in code
