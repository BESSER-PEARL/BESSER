"""``besser model`` on the kinds without operations of their own (object, bpmn, feature, component, uml_deployment,
deployment, kg, nn, quantum), on the two ways a file is written.

``besser new`` writes sets of variables; ``besser convert`` adds each element with a statement. The model left is
read back by running the file, and the text compared with what it was.
"""

import difflib
import functools
import io
import json

import pytest

from besser.cli.element_edit import ELEMENT_KINDS, Inventory, class_name_of
from besser.cli.loading import load_python_text
from besser.cli.main import main
from besser.cli.starters import starter_source

# The editor has no diagram of these: besser convert writes no .py of them.
STARTER_ONLY = ("feature", "deployment")


@functools.lru_cache(maxsize=None)
def source_of(kind, style, folder):
    """The starter of ``kind``, or what ``besser convert`` makes of it through the editor's JSON."""
    if style == "starter":
        return starter_source(kind, "model.py")
    script, export, back = (folder / f"{kind}{suffix}" for suffix in (".py", ".json", "_back.py"))
    script.write_text(starter_source(kind, script.name), encoding="utf-8")
    assert main(["convert", str(script), "-o", str(export)]) == 0
    assert main(["convert", str(export), "-o", str(back)]) == 0
    return back.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("converted")


@pytest.fixture
def edit(tmp_path, monkeypatch, capsys):
    """Write ``source`` to model.py and run the operations on it as a batch: the exit status, what was printed on
    standard output and error, and the new text."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BESSER_OUTPUT", raising=False)

    def run(source, *operations):
        (tmp_path / "model.py").write_text(source, encoding="utf-8")
        monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(operations)))
        capsys.readouterr()
        code = main(["model", "batch", "-"])
        out, err = capsys.readouterr()
        return code, out, err, (tmp_path / "model.py").read_text(encoding="utf-8")
    return run


@pytest.fixture
def refused(edit):
    """Run an operation that is refused: returns its message; the file is as it was."""
    def run(source, operation, status=2):
        code, _, err, text = edit(source, operation)
        assert (code, text) == (status, source), err
        return err
    return run


def model_of(text, kind, tmp_path):
    return load_python_text(tmp_path / "model.py", text)[0].of_kind(kind)[0].model


def changed_lines(before, after):
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return [line[2:].strip() for line in diff if line.startswith("- ")], \
        [line[2:].strip() for line in diff if line.startswith("+ ")]


def named(elements):
    return {element.name: element for element in elements}


def edges(elements):
    return {(edge.source.name, edge.target.name) for edge in elements}


def bpmn(model):
    process = next(iter(model.processes))
    task = named(process.flow_nodes)["Wrap order"]
    assert task.task_type.name == "USER"
    assert ("Ship order", "Wrap order") in edges(process.sequence_flows)


def component(model):
    assert named(model.components)["Notifier"].locality.name == "HYBRID"
    assert ("LoanService", "Notifier") in edges(model.relationships)


def uml_deployment(model):
    node = named(model.nodes)["RedisServer"]
    assert [artifact.name for artifact in node.nested_artifacts] == ["redis"]
    assert next(iter(node.nested_artifacts)).locality.name == "EXTERNAL"
    assert ("AppServer", "RedisServer") in edges(model.relationships)


def kg(model):
    node = next(node for node in model.nodes if node.id == "House")
    assert (node.label, node.iri) == ("House", "http://x.org/House")
    assert [(edge.label, edge.target.id) for edge in model.edges if edge.source is node] == [("publishes", "Book")]


def nn(model):
    names = [layer.name for layer in model.layers]
    assert names[-2:] == ["middle", "output"]
    assert (model.layers[-2].in_features, model.layers[-2].actv_func) == (32, "relu")


def quantum(model):
    assert [(type(gate).__name__, gate.target_qubits) for gate in model.operations][:3] == [
        ("HadamardGate", [0]), ("PauliXGate", [1]), ("PauliZGate", [0])]
    assert [(register.name, register.size) for register in model.qregs] == [("q", 2), ("helper", 1)]


def objects(model):
    book = next(item for item in model.objects if item.name_ == "novel")
    assert {slot.attribute.name: slot.value.value for slot in book.slots}["pages"] == 250
    assert len(book.links) == 1


def feature(model):
    reader = model.root_feature
    group = next(group for group in reader.children_groups if group.features[0].name == "Sound")
    sound = group.features[0]
    assert (group.kind, sound.max, sound.value.values) == ("optional", 2, [1, 2])
    assert [(g.kind, g.features[0].name) for g in sound.children_groups] == [("mandatory", "FrontLight")]


def deployment(model):
    cluster = next(iter(model.clusters))
    service = named(cluster.services)["billing_service"]
    assert (service.port, service.application.name, service.application.required_resources.memory) == (
        82, "invoicing", 128)


# Kind -> operations that add, set, connect and rename, what the model then holds, and those that undo them.
CHANGES = {
    "bpmn": (['add-element Task "Pack order" task_type=manual', 'connect "Ship order" "Pack order"',
              'set-element "Pack order" task_type=user', 'rename "Pack order" "Wrap order"'],
             bpmn, ['remove "Wrap order"']),
    "component": (["add-element Component Mailer locality=external", "connect LoanService Mailer name=loans_mail",
                   "set-element Mailer locality=hybrid", "rename Mailer Notifier"],
                  component, ["remove Notifier"]),
    "uml_deployment": (["add-element Node CacheServer kind=device", "connect AppServer CacheServer",
                        "add-element Artifact redis --in CacheServer", "set-element redis locality=external",
                        "rename CacheServer RedisServer"],
                       uml_deployment, ["remove RedisServer"]),
    "kg": (["add-element KGClass Publisher", "connect Publisher Book label=publishes",
            "set-element Publisher iri=http://x.org/House", "rename Publisher House"], kg, ["remove House"]),
    "nn": (["add-element LinearLayer extra in_features=64 out_features=32 actv_func=relu --before output",
            "set-element extra in_features=32", "rename extra middle"], nn, ["remove middle"]),
    "quantum": (["add-element PauliZGate target_qubit=1 --before Measurement.1",
                 "set-element PauliZGate target_qubit=0", "add-element QuantumRegister ancilla size=1",
                 "rename ancilla helper"], quantum, ["remove PauliZGate", "remove helper"]),
    "object": (["add-element Book persuasion title=Persuasion pages=249 release=1817-12-20 library=city_library",
                "set-element persuasion pages=250", "rename persuasion novel"], objects, ["remove novel"]),
    "feature": (["add-element Feature Audio --in EReader", "set-element Audio max=2 value.t=int value.values=1,2",
                 "connect Audio FrontLight --as mandatory", "rename Audio Sound"], feature,
                ["connect EReader FrontLight", "remove Sound"]),
    "deployment": (["add-element Application billing image_repo=x/y:1 port=9000 required_resources.cpu=100 "
                    "required_resources.memory=128",
                    "add-element Service billing_service port=81 target_port=9000 type=lb protocol=tcp "
                    "application=billing", "set-element billing_service port=82", "rename billing invoicing"],
                   deployment, ["remove billing_service", "remove invoicing"]),
}
EVERY = pytest.mark.parametrize("kind, style", [
    (kind, style) for kind in ELEMENT_KINDS for style in ("starter", "converted")
    if style == "starter" or kind not in STARTER_ONLY])


@EVERY
def test_an_element_is_added_set_connected_renamed_and_removed(edit, folder, tmp_path, kind, style):
    source = source_of(kind, style, folder)
    operations, check, undo = CHANGES[kind]

    code, out, err, text = edit(source, *operations)
    assert code == 0, err
    assert out.startswith("model.py: ") and out.count("\n") == 1  # one line off a terminal
    check(model_of(text, kind, tmp_path))
    assert main(["validate", "model.py"]) == 0

    code, _, err, back = edit(text, *undo)
    assert code == 0, err
    if (kind, style) == ("quantum", "converted"):  # it imports every class: those of what is removed go too
        (imports, body), (left, same) = (text.split("# Quantum Circuit: ") for text in (source, back))
        assert body == same
        assert left.split() == imports.replace(" PauliZGate,", "").replace(" QuantumRegister,", "").split()
    else:
        assert back == source  # not a character of the rest has changed


def test_every_kind_is_tested():
    assert set(CHANGES) == set(ELEMENT_KINDS)


@pytest.mark.parametrize("kind", [kind for kind in ELEMENT_KINDS if kind not in STARTER_ONLY])
def test_an_edited_file_still_converts_to_the_editor(edit, folder, tmp_path, kind):
    code, _, err, _ = edit(source_of(kind, "converted", folder), *CHANGES[kind][0])
    assert code == 0, err
    assert main(["convert", "model.py", "-o", "model.json"]) == 0
    text = (tmp_path / "model.json").read_text(encoding="utf-8")
    added = {"bpmn": "Wrap order", "component": "Notifier", "uml_deployment": "RedisServer", "kg": "House",
             "nn": "middle", "quantum": "Z", "object": "novel"}[kind]
    assert added in json.dumps(json.loads(text), ensure_ascii=False)


# ── removing leaves nothing behind ───────────────────────────────────────────


@pytest.mark.parametrize("style", ["starter", "converted"])
def test_removing_an_element_takes_its_edges_along(edit, folder, tmp_path, style):
    code, out, _, text = edit(source_of("bpmn", style, folder), 'remove "Ship order"')
    process = next(iter(model_of(text, "bpmn", tmp_path).processes))

    assert code == 0
    assert "removed Task 'Ship order' and SequenceFlow 'yes', SequenceFlow Ship order:Order shipped" in out
    assert not any("Ship order" in pair for pair in edges(process.sequence_flows))
    assert "ship_order" not in text


@pytest.mark.parametrize("kind, operation, message", [
    ("deployment", "remove library", "Container 'web' uses Application 'library' (application): "
     "give it another with 'besser model set-element web application=...'"),
    ("uml_deployment", "remove Database", "the artifact 'postgres' of library_deployment packages it"),
    ("feature", "remove EReader", "'EReader' is the root of the feature model"),
    ("quantum", "remove q", "Measurement would act on qubit 0, and the circuit has none"),
    ("quantum", "set-element q size=1", "Measurement would act on qubit 1, and the circuit has qubits 0 to 0"),
    ("quantum", "add-element PauliXGate target_qubit=1 control_qubits=1", "qubit 1 as target and control"),
    ("quantum", "add-element Measurement target_qubit=0 output_bit=7", "classical bit 7"),
    ("quantum", "add-element QuantumRegister r size=0", "the register 'r' needs a size of 1 or more"),
    ("quantum", "add-element SwapGate qubit1=0 qubit2=0", "SwapGate would act on a qubit twice"),
    ("quantum", "set-element PauliXGate control_states=control,control", "2 control_states for 1 control_qubits"),
    ("nn", "remove train_data.image", "unset it with 'besser model set-element train_data image=none'"),
])
def test_what_would_leave_a_dangling_reference_is_refused(refused, kind, operation, message):
    assert message in refused(starter_source(kind, "model.py"), operation)


def test_a_change_the_model_does_not_allow_is_not_written(refused):
    assert "references input module 'ghost'" in refused(
        starter_source("nn", "model.py"),
        "add-element LinearLayer x in_features=1 out_features=1 name_module_input=ghost", status=1)


def test_a_group_of_alternatives_left_with_one_feature_makes_it_mandatory(edit, tmp_path):
    code, _, err, text = edit(starter_source("feature", "model.py"), "remove LCD")
    screen = named(model_of(text, "feature", tmp_path).root_feature.children_groups[0].features)["Screen"]

    assert code == 0 and "warning: 'e_ink' is the one feature left of its group: it is mandatory now" in err
    assert [(group.kind, [item.name for item in group.features]) for group in screen.children_groups] == [
        ("mandatory", ["EInk"])]


def test_removing_a_feature_removes_what_is_below_it(edit, tmp_path):
    _, _, _, text = edit(starter_source("feature", "model.py"), "remove Screen")
    assert not {"Screen", "EInk", "LCD"} & {word for word in text.replace('"', " ").split()}
    assert model_of(text, "feature", tmp_path).root_feature.name == "EReader"


def test_removing_the_last_name_of_a_line_leaves_the_lines_as_they_are(edit):
    source = TWO_POOLS.replace("Process, SequenceFlow, StartEvent, Task,\n", "Process, SequenceFlow, StartEvent, Task,\n"
                               "    Lane, DataObject,  # who, what\n    TextAnnotation,\n").replace(
        "buyer = Process(", 'form = DataObject(name="Form")\nbuyer = Process(data_objects={form}, ')
    code, _, err, text = edit(source, "remove Form")
    assert code == 0, err
    assert "    Lane,  # who, what\n    TextAnnotation,\n" in text


def test_removing_the_first_names_of_a_line_leaves_the_lines_as_they_are(edit):
    source = TWO_POOLS.replace("StartEvent, Task,\n", "StartEvent, Task,\n    DataObject, DataAssociation, Lane,\n").replace(
        "buyer = Process(", 'form = DataObject(name="Form")\n'
                            "buyer = Process(data_objects={form}, data_associations={DataAssociation(form, ask)}, ")
    code, _, err, text = edit(source, "remove Form")
    assert code == 0, err
    assert "StartEvent, Task,\n    Lane,\n)" in text


# ── what refers to an element by name follows it ─────────────────────────────


def test_a_layer_named_by_a_tensor_operation_is_renamed_there_too(edit, tmp_path):
    code, _, err, text = edit(
        starter_source("nn", "model.py"),
        "add-element TensorOp cat tns_type=concatenate layers_of_tensors=hidden,dropout concatenate_dim=1",
        "rename hidden dense")

    assert code == 0, err
    assert model_of(text, "nn", tmp_path).tensor_ops[0].layers_of_tensors == ["dense", "dropout"]


def test_an_axiom_follows_the_node_it_names(edit, refused, tmp_path):
    code, _, err, text = edit(starter_source("kg", "model.py"),
                              "add-element EquivalentClassesAxiom class_ids=Author,Person", "rename Author Writer")
    assert code == 0, err
    assert model_of(text, "kg", tmp_path).axioms[0].class_ids == ["Writer", "Person"]
    assert "references 'Writer', which is not a node in the graph" in refused(text, "remove Writer", status=1)


# ── finding an element ───────────────────────────────────────────────────────

TWO_POOLS = '''\
from besser.BUML.metamodel.bpmn import (
    BPMNModel, Collaboration, MessageFlow, Participant, Process, SequenceFlow, StartEvent, Task,
)

ask = Task(name="Ask")
answer = Task(name="Answer")
s1 = StartEvent(name="Start")
s2 = StartEvent(name="Start")
buyer = Process(name="Buyer", flow_nodes={ask, s1}, sequence_flows={SequenceFlow(s1, ask)})
seller = Process(name="Seller", flow_nodes={answer, s2}, sequence_flows={SequenceFlow(s2, answer)})
buyer_pool = Participant(name="Buyer pool", process=buyer)
seller_pool = Participant(name="Seller pool", process=seller)
talk = Collaboration(name="Talk", participants={buyer_pool, seller_pool}, message_flows={MessageFlow(ask, answer)})
trade = BPMNModel(name="Trade", processes={buyer, seller}, collaboration=talk)
'''


@pytest.mark.parametrize("operation, message", [
    ("rename Start Go", "'Start' names 2 elements: write Buyer.Start or Seller.Start"),
    ("add-element Task Pay", "several elements can hold a Task: name one with --in (Buyer, Seller)"),
    ("remove Seller", "Participant 'Seller pool' uses Process 'Seller' (process)"),
    ("remove Nobody", "Trade has no element 'Nobody' (it has: Ask, Answer, Buyer.Start, Seller.Start,"),
])
def test_an_ambiguous_or_unknown_element_lists_what_to_write(refused, operation, message):
    assert message in refused(TWO_POOLS, operation)


def test_one_of_two_elements_with_a_name_is_renamed(edit):
    code, _, err, text = edit(TWO_POOLS, "rename Buyer.Start Go")
    assert code == 0, err
    assert changed_lines(TWO_POOLS, text) == (['s1 = StartEvent(name="Start")'], ['s1 = StartEvent(name="Go")'])


def test_a_flow_between_two_pools_is_a_message_flow(edit, tmp_path):
    code, out, _, text = edit(TWO_POOLS, "connect Buyer.Start Answer")
    assert code == 0 and "(MessageFlow)" in out
    assert ("Start", "Answer") in edges(model_of(text, "bpmn", tmp_path).collaboration.message_flows)


def test_a_node_of_a_lane_is_a_node_of_its_process_too(edit, tmp_path):
    code, _, err, text = edit(starter_source("bpmn", "model.py"), "add-element Lane Staff", "add-element Task Sort --in Staff")
    process = next(iter(model_of(text, "bpmn", tmp_path).processes))

    assert code == 0, err
    assert [node.name for node in next(iter(process.lanes)).flow_nodes] == ["Sort"]
    assert "Sort" in named(process.flow_nodes)


def test_the_elements_of_a_set_are_replaced(edit, folder, tmp_path):
    for style in ("starter", "converted"):
        code, _, err, text = edit(source_of("component", style, folder), "set-element Backend children=CatalogService,WebUI")
        assert code == 0, err
        backend = named(model_of(text, "component", tmp_path).components)["Backend"]
        assert set(named(backend.children)) == {"CatalogService", "WebUI"}


def test_a_file_with_two_kinds_finds_the_model_an_operation_is_for(edit, tmp_path):
    source = starter_source("uml_deployment", "model.py")
    code, out, err, _ = edit(source, "add-element Component Mailer", "add-element Node Edge", "connect WebUI Mailer",
                             "rename AppServer Web")
    assert code == 0, err
    assert "added Component 'Mailer' to the model 'LibraryComponents'" in out
    assert "added Node 'Edge' to the model 'LibraryDeployment'" in out

    source = starter_source("object", "model.py")
    code, out, err, text = edit(source, "rename Book Volume", "rename dune novel")
    assert code == 0, err
    assert 'novel = volume("novel")' in text


# ── values ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind, operation, message", [
    ("bpmn", "add-element Tsk x", "Tsk is not a class of a bpmn model; it takes "),
    ("bpmn", "add-element FlowNode x", "FlowNode is abstract; it takes "),
    ("bpmn", "add-element Task", "a Task needs a name"),
    ("bpmn", 'add-element Task ""', "a Task needs a name"),
    ("bpmn", 'add-element Task "Ship order"', "Task 'Ship order' exists already"),
    ("bpmn", "add-element Task x colour=red", "no option 'colour'; a Task has the options task_type, loop_characteristics"),
    ("bpmn", "add-element Task x task_type=robot", "task_type=robot: write one of DEFAULT, USER, SERVICE,"),
    ("bpmn", 'add-element SequenceFlow x', "is made with 'besser model connect FROM TO --as SequenceFlow'"),
    ("bpmn", 'connect "Ship order" "Order shipped"', "connects them already"),
    ("component", "connect WebUI CatalogAPI", "say with --as what connects a Component to an Interface: "
                                              "InterfaceProvided or InterfaceRequired"),
    ("nn", "add-element Layer x", "Layer is abstract"),
    ("nn", "add-element DropoutLayer x", "a DropoutLayer needs rate=VALUE"),
    ("nn", "add-element DropoutLayer x rate=lots", "rate=lots: write a number"),
    ("nn", "set-element conv1 kernel_dim=5,x", "kernel_dim=x: write a whole number"),
    ("nn", "set-element train_data image.normalize=maybe", "write true or false"),
    ("nn", "set-element conv1 name=c", "'conv1' is renamed with 'besser model rename conv1 NEW'"),
    ("nn", "connect conv1 pool1", "a nn model has no edges"),
    ("quantum", "connect HadamardGate PauliXGate", "a quantum model has no edges"),
    ("deployment", "connect frontend library", "e.g. set-element SERVICE application=NAME"),
    ("object", "add-element Book x pages=many", "pages=many: write a whole number"),
    ("object", "add-element Book x release=soon", "release=soon: write a date, e.g. 2026-01-31"),
    ("object", "add-element Shelf x", "'Shelf' is not a class of the domain model (it has: Book, Library)"),
    ("object", "set-element dune colour=red", "no attribute 'colour'; a Book has the attributes pages, release, title"),
    ("object", "set-element dune pages=1 pages=2", "'pages=2': given twice"),
    ("feature", "set-element UserProfile max=0", "min=1 max=0"),
    ("feature", "set-element Storage value=none value.t=int", "'value.t=int': given twice"),
    ("kg", "connect Author Book id=austen_wrote_emma", "KGEdge 'austen_wrote_emma' exists already"),
    ("feature", "connect WiFi Connectivity", "'Connectivity' is above 'WiFi' in the tree"),
])
def test_a_wrong_class_option_or_value_lists_the_right_ones(refused, kind, operation, message):
    assert message in refused(starter_source(kind, "model.py"), operation)


@pytest.mark.parametrize("name", ['it\'s "x"', 'a\\', 'x"); import os; ("', "日本", "class", "two  spaces"])
def test_a_name_is_written_as_a_text_whatever_is_in_it(edit, tmp_path, name):
    quoted = "'" + name.replace("'", "'\"'\"'") + "'"
    code, _, err, text = edit(starter_source("bpmn", "model.py"), f"add-element Task {quoted}",
                              f'connect "Ship order" {quoted}', f'set-element "Ship order:{name}" name=n'
                              if '"' not in name and "\\" not in name else f"rename 'Check stock' {quoted}x")
    assert code == 0, err
    process = next(iter(model_of(text, "bpmn", tmp_path).processes))
    assert ("Ship order", name) in edges(process.sequence_flows)


def test_a_class_name_two_metamodels_have_is_imported_under_another(edit, tmp_path):
    code, _, err, text = edit(starter_source("uml_deployment", "model.py"),
                              "add-element Component Mailer locality=external")
    assert code == 0, err
    assert "    Locality as ComponentLocality,\n" in text
    mailer = named(model_of(text, "component", tmp_path).components)["Mailer"]
    assert type(mailer.locality).__module__.startswith("besser.BUML.metamodel.uml_component")


def test_an_option_may_follow_in_and_as(edit):
    code, out, err, _ = edit(starter_source("uml_deployment", "model.py"),
                             "add-element Artifact redis --in DatabaseServer locality=external",
                             "connect library_api redis --as DeploymentDependency name=api_needs_redis")
    assert code == 0, err
    assert "(DeploymentDependency api_needs_redis)" in out


def test_none_unsets_an_option(edit, tmp_path):
    code, _, err, text = edit(starter_source("nn", "model.py"), "set-element conv1 actv_func=none")
    assert code == 0, err
    assert model_of(text, "nn", tmp_path).layers[0].actv_func is None


@pytest.mark.parametrize("kind, operation, change", [
    ("bpmn", "set-element yes name=none", (['SequenceFlow(in_stock, ship_order, name="yes"),'],
                                           ["SequenceFlow(in_stock, ship_order),"])),
    ("feature", "set-element UserProfile max=none", (['user_profile = Feature(name="UserProfile", min=1, max=5)'],
                                                     ['user_profile = Feature(name="UserProfile", min=1)'])),
])
def test_none_gives_an_option_its_default_back(edit, kind, operation, change):
    source = starter_source(kind, "model.py")
    code, _, err, text = edit(source, operation)
    assert code == 0, err
    assert changed_lines(source, text) == change


def test_none_replaces_an_argument_given_by_position(edit, tmp_path):
    source = TWO_POOLS.replace("SequenceFlow(s1, ask)", 'SequenceFlow(s1, ask, "go")')
    code, _, err, text = edit(source, "set-element go name=none")
    assert code == 0, err
    assert 'SequenceFlow(s1, ask, "")' in text


def test_an_argument_that_is_no_text_is_an_error(edit, tmp_path, capsys):
    """A byte of the command line that is not UTF-8 arrives as a lone surrogate."""
    source = starter_source("bpmn", "model.py")
    edit(source)
    assert main(["model", "add-element", "Task", "a\udcffb"]) == 2
    err = capsys.readouterr().err
    assert "an argument is not valid UTF-8 text" in err and "Traceback" not in err
    assert (tmp_path / "model.py").read_text(encoding="utf-8") == source


# ── files with code of their own ─────────────────────────────────────────────

BUILT_BY_A_LOOP = '''\
from besser.BUML.metamodel.bpmn import BPMNModel, EndEvent, Process, SequenceFlow, Task


def make(name):
    return Task(name=name)


tasks = [make(name) for name in ("Check", "Pack")]
end = EndEvent(name="End")
plain = Task(name="Plain")  # the only one with a variable
order = Process(name="Order")
for node in [*tasks, plain, end]:
    order.add_flow_node(node)
order.add_sequence_flow(SequenceFlow(tasks[0], end))
orders = BPMNModel(name="Orders", processes={order})
'''


@pytest.mark.parametrize("operation, line", [
    ("set-element Check task_type=user", 5), ("rename Check Look", 5), ("remove Check", 5), ("remove Plain", 12),
])
def test_what_a_loop_or_a_function_builds_is_refused_with_its_line(refused, operation, line):
    assert f"line {line} of model.py" in refused(BUILT_BY_A_LOOP, operation)


def test_the_rest_of_a_file_with_a_loop_is_edited(edit, tmp_path):
    code, _, err, text = edit(BUILT_BY_A_LOOP, "add-element Task Extra", "connect Plain End", "rename Plain Fancy")
    process = next(iter(model_of(text, "bpmn", tmp_path).processes))

    assert code == 0, err
    assert 'fancy = Task(name="Fancy")  # the only one with a variable' in text
    assert {"Extra", "Fancy", "Check"} <= set(named(process.flow_nodes))
    assert ("Fancy", "End") in edges(process.sequence_flows)


SHARED = '''\
from besser.BUML.metamodel.bpmn import BPMNModel, Process, Task

nodes = {Task(name="Ask")}
first, second = Task(name="One"), Task(name="Two")
buyer = Process(name="Buyer", flow_nodes=nodes)
seller = Process(name="Seller", flow_nodes=nodes)
other = Process(name="Other", flow_nodes={first, second})
trade = BPMNModel(name="Trade", processes={buyer, seller, other})
'''


@pytest.mark.parametrize("operation, message", [
    ("add-element Task Pay --in Buyer", "line 6 of model.py gives 'nodes' to Process 'Seller' too"),
    ("set-element Buyer flow_nodes=", "line 6 of model.py gives 'nodes' to Process 'Seller' too"),
    ("remove One", "line 4 of model.py builds Task 'One' together with others"),
])
def test_what_two_elements_share_is_not_changed_for_one(refused, operation, message):
    assert message in refused(SHARED, operation)


def test_a_layer_goes_before_one_that_starts_its_line(edit, refused, tmp_path):
    source = starter_source("nn", "model.py").replace('"flatten"))\n', '"flatten")); ', 1).replace(
        "; # in_features is what the layers above deliver: 8 channels of 13x13 values\n", "; ")
    assert '"flatten")); digit_classifier' in source
    operation = "add-element DropoutLayer extra rate=0.1 --before "
    assert "holds other code too" in refused(source, operation + "hidden")

    code, _, err, text = edit(source, operation + "flatten")
    assert code == 0, err
    assert [layer.name for layer in model_of(text, "nn", tmp_path).layers][2:5] == ["extra", "flatten", "hidden"]


def test_a_file_with_a_dataclass_its_own_path_and_a_byte_order_mark_is_edited(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = "\ufeff" + starter_source("bpmn", "model.py") + (
        "\nimport dataclasses\nimport pathlib\n\nHERE = pathlib.Path(__file__).name\n\n\n"
        "@dataclasses.dataclass\nclass Row:\n    name: str\n")
    (tmp_path / "model.py").write_bytes(source.encode("utf-8"))
    assert main(["model", "rename", "Ship order", "Send order"]) == 0, capsys.readouterr().err
    assert (tmp_path / "model.py").read_bytes() == source.replace(
        "Ship order", "Send order").replace("ship_order", "send_order").encode("utf-8")


def test_controls_added_to_a_gate_in_place_are_edited_there(refused, folder):
    message = refused(source_of("quantum", "converted", folder), "set-element PauliXGate control_qubits=1")
    assert "changes control_qubits of PauliXGate in place; edit it there" in message


def test_the_register_a_circuit_makes_itself_is_sized_on_the_circuit(edit, folder, refused, tmp_path):
    source = source_of("quantum", "converted", folder)
    for operation in ("remove q", "set-element q size=3"):
        assert "is made by the model 'BellState' itself" in refused(source, operation)
    code, _, err, text = edit(source, "set-element BellState qubits=3", "add-element HadamardGate target_qubit=2")
    assert code == 0, err
    assert model_of(text, "quantum", tmp_path).num_qubits == 3


def test_what_the_metamodel_refuses_is_a_wrong_value(refused):
    message = refused(starter_source("nn", "model.py"), "set-element pool1 pooling_type=median")
    assert "the metamodel refuses it: Invalid pooling type" in message


# ── nodes and networks of a cluster ──────────────────────────────────────────


def test_an_on_premises_cluster_holds_the_nodes_it_is_given(edit, tmp_path):
    code, _, err, text = edit(
        starter_source("deployment", "model.py"),
        "add-element OnPremises own regions=europe-west1 hypervisor=kvm",
        "add-element EdgeNode n1 public_ip=1.1.1.1 private_ip=10.0.0.1 os=linux storage=5 processor=x64 "
        "resources.cpu=1 resources.memory=2 --in own")
    assert code == 0, err
    cluster = named(model_of(text, "deployment", tmp_path).clusters)["own"]
    assert [node.name for node in cluster.nodes] == ["n1"]
    assert [region.name for region in cluster.regions] == ["europe-west1"]
    assert (cluster.networks, cluster.subnets) == (set(), set())


def test_a_network_is_added_to_a_cluster(edit, tmp_path):
    code, _, err, text = edit(starter_source("deployment", "model.py"), "add-element Network private",
                              "add-element Subnetwork front network=private")
    assert code == 0, err
    cluster = next(iter(model_of(text, "deployment", tmp_path).clusters))
    assert ([network.name for network in cluster.networks], [subnet.name for subnet in cluster.subnets]) == (
        ["private"], ["front"])


# ── the listing ──────────────────────────────────────────────────────────────


def test_the_listing_says_which_kinds_the_operations_are_for(capsys):
    assert main(["schema", "operations"]) == 0
    text = capsys.readouterr().out
    title = next(line for line in text.splitlines() if line.startswith("the other kinds"))
    row = next(line for line in text.splitlines() if line.strip().startswith("add-element "))
    assert all(kind in row for kind in ELEMENT_KINDS)
    assert [line.split()[0] for line in text.split(title)[1].splitlines() if line.strip()] == [
        "add-element", "set-element", "connect"]


# ── what is added can be connected ───────────────────────────────────────────

# Kind -> the classes its starter has no element of, and an element to connect one to.
NEW_CLASSES = [(kind, cls, options, other) for kind, other, classes in (
    ("bpmn", "Ship order", ("IntermediateEvent", "SubProcess", "CallActivity", "Transaction", "DataObject", "DataStore",
                            "TextAnnotation")),
    ("kg", "Book", ("KGBlank",)),
    ("component", "WebUI", ("Interface", "Tool")),
    ("uml_deployment", "AppServer", ("DeploymentComponent",)),
) for cls in classes for options in [" --as InterfaceProvided" if cls == "Interface" else ""]]


@pytest.mark.parametrize("style", ["starter", "converted"])
@pytest.mark.parametrize("kind, cls, options, other", NEW_CLASSES)
def test_the_first_element_of_a_class_can_be_connected(edit, folder, kind, cls, options, other, style):
    """It was defined below the set of edges of a starter: connect answered "move that definition up"."""
    add, connect = f"add-element {cls} fresh", f'connect "{other}" fresh{options}'
    code, _, err, text = edit(source_of(kind, style, folder), add)
    assert code == 0, err
    code, _, err, one_by_one = edit(text, connect)
    assert code == 0, err
    code, _, err, together = edit(source_of(kind, style, folder), add, connect)
    assert (code, together) == (0, one_by_one), err


def test_an_element_is_defined_above_the_edges_whatever_the_file_has_below_them(edit):
    source = starter_source("bpmn", "model.py").replace(
        "# Process: the flow", 'wait = IntermediateEvent(name="Wait")\n\n# Process: the flow').replace(
        "    Gateway,\n", "    Gateway,\n    IntermediateEvent,\n").replace("order_rejected},", "order_rejected, wait},")
    code, _, err, _ = edit(source, "add-element IntermediateEvent Remind", 'connect "Ship order" Remind')
    assert code == 0, err


def test_the_only_literal_of_a_graph_is_replaced(edit):
    code, _, err, _ = edit(starter_source("kg", "model.py"), "remove emma_pages",
                           "add-element KGLiteral pages value=480", "connect emma pages label=pages")
    assert code == 0, err


def test_the_pools_of_a_process_are_added_below_it(edit, tmp_path):
    code, _, err, text = edit(starter_source("bpmn", "model.py"), "add-element Collaboration Shop",
                              'add-element Participant Seller "process=Order handling"')
    assert code == 0, err
    assert [pool.process.name for pool in model_of(text, "bpmn", tmp_path).collaboration.participants] == ["Order handling"]


# ── the groups of a feature model ────────────────────────────────────────────


def groups_of(text, name, tmp_path):
    features = [model_of(text, "feature", tmp_path).root_feature]
    for feature in features:
        features += [child for group in feature.children_groups for child in group.features]
    return [(group.kind, [child.name for child in group.features]) for group in named(features)[name].children_groups]


def test_a_group_starts_with_the_features_named_together(edit, tmp_path):
    code, out, err, text = edit(
        starter_source("feature", "model.py"), "add-element Feature Audio --in EReader",
        "add-element Feature MP3 FLAC max=2 --in Audio --as alternative",
        "add-element Feature OGG --in Audio --as alternative", "connect EReader FrontLight Storage --as or")
    assert code == 0, err
    assert "added Feature 'MP3', 'FLAC' to 'Audio' (alternative)" in out
    assert "made 'FrontLight', 'Storage' the 'or' children of 'EReader'" in out
    assert groups_of(text, "Audio", tmp_path) == [("alternative", ["MP3", "FLAC", "OGG"])]
    assert ("or", ["FrontLight", "Storage"]) in groups_of(text, "EReader", tmp_path)
    assert 'flac = Feature(name="FLAC", max=2)\n' in text


@pytest.mark.parametrize("operation, message", [
    ("add-element Feature MP3 --in Storage --as or",
     "name them all, add-element Feature MP3 OTHER --in Storage --as or"),
    ("connect Storage WiFi --as alternative", "name them all, connect Storage WiFi OTHER --as alternative"),
    ("add-element Feature MP3 FLAC --in Storage", "several features at once are a group"),
    ("add-element Feature MP3 MP3 --in Storage --as or", "'MP3': given twice"),
    ("connect Storage WiFi WiFi --as or", "'WiFi': given twice"),
    ("connect Storage WiFi EReader --as or", "'EReader' is above 'Storage' in the tree"),
])
def test_a_group_that_cannot_be_is_refused(refused, operation, message):
    assert message in refused(starter_source("feature", "model.py"), operation)


@pytest.mark.parametrize("operation", [
    "add-element Task Pack --in Nowhere --as flow_nodes", 'connect "Ship order" Nowhere --as MessageFlow',
    'rename Nowhere "Pack order"'])
def test_an_error_repeats_the_operation_as_it_was_typed(refused, operation):
    assert refused(starter_source("bpmn", "model.py"), operation).startswith(f"error: {operation}: ")


# ── info gives the names ─────────────────────────────────────────────────────


@EVERY
def test_info_lists_each_element_under_a_name_the_operations_take(folder, tmp_path, capsys, kind, style):
    path = tmp_path / "model.py"
    path.write_text(source_of(kind, style, folder), encoding="utf-8")
    inventory = Inventory(model_of(path.read_text(encoding="utf-8"), kind, tmp_path), kind)
    capsys.readouterr()
    assert main(["info", str(path), "--json"]) == 0
    entry = next(model for model in json.loads(capsys.readouterr().out)["models"] if model["kind"] == kind)
    listed = [element for elements in entry["elements"].values() for element in elements]

    for element in listed:
        found = inventory.find(element["path"])
        assert class_name_of(found) == element["class"]
        assert element["in"] is None or any(owner is inventory.find(element["in"]) for owner, _, held in
                                            inventory.holdings() if any(item is found for item in held))
    # All but the nameless parts of an element (its resources), which are options of it.
    assert {id(inventory.find(element["path"])) for element in listed} >= {
        id(element) for element in inventory.counted() if element is not inventory.model}


@pytest.mark.parametrize("kind, lines", [
    ("quantum", ["operations: HadamardGate, PauliXGate, Measurement.1, Measurement.2"]),
    ("feature", ["alternative of Screen (Feature): EInk, LCD", "or of Connectivity (Feature): WiFi, Cellular"]),
    ("uml_deployment", ["nested artifacts of AppServer (Artifact): web_ui"]),
    ("kg", ["nodes: Person (KGClass), "]),
    ("bpmn", ["In stock? (Gateway)", "Order received:Check stock, Check stock:In stock?, "]),
])
def test_info_says_what_holds_an_element(tmp_path, capsys, kind, lines):
    path = tmp_path / "model.py"
    path.write_text(starter_source(kind, "model.py"), encoding="utf-8")
    assert main(["info", str(path)]) == 0
    out = capsys.readouterr().out
    assert [line for line in lines if line not in out] == []


def test_info_counts_a_long_collection_and_lists_it_when_asked(tmp_path, capsys):
    path = tmp_path / "model.py"
    path.write_text("from besser.BUML.metamodel.kg import KGIndividual, KnowledgeGraph\n"
                    "graph = KnowledgeGraph(name='G', nodes={KGIndividual(id=f'n{n}', label='x') for n in range(51)})\n",
                    encoding="utf-8")
    assert main(["info", str(path)]) == 0
    assert "    nodes: 51, not listed (--all lists them)\n" in capsys.readouterr().out
    assert main(["info", str(path), "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["models"][0]
    assert (entry["counts"]["nodes"], "nodes" in entry["elements"]) == (51, False)
    assert main(["info", str(path), "--all"]) == 0
    assert "nodes (KGIndividual): n0, n1, " in capsys.readouterr().out


# ── what the editor cannot hold ──────────────────────────────────────────────


@pytest.mark.parametrize("kind", [kind for kind in ELEMENT_KINDS if kind not in STARTER_ONLY])
def test_a_starter_converts_without_a_warning(tmp_path, monkeypatch, capsys, kind):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.py").write_text(starter_source(kind, "model.py"), encoding="utf-8")
    assert main(["convert", "model.py", "-o", "model.json"]) == 0
    # The editor names the pool of a process, not the process.
    said = capsys.readouterr().err
    assert said == "" or kind == "bpmn" and said.endswith(": the name of the process 'Order handling'\n")


@pytest.mark.parametrize("kind, operations, lost", [
    ("quantum", ["add-element QuantumRegister r size=2"], "the editor's diagram has no place for it: QuantumRegister r\n"),
    ("quantum", ["add-element ClassicalRegister d size=1"], "ClassicalRegister d\n"),
    ("bpmn", ["add-element Lane Warehouse", "add-element Task Pack --in Warehouse"],
     "Lane Warehouse; a lane is drawn in a pool: add-element Collaboration NAME"),
])
def test_converting_names_what_the_editor_does_not_hold(edit, capsys, kind, operations, lost):
    code, _, err, _ = edit(starter_source(kind, "model.py"), *operations)
    assert code == 0, err
    assert main(["convert", "model.py", "-o", "model.json"]) == 0
    assert lost in capsys.readouterr().err


def test_a_lane_in_a_pool_is_converted(edit, capsys):
    code, _, err, _ = edit(starter_source("bpmn", "model.py"), "add-element Lane Warehouse",
                           "add-element Collaboration Shop", 'add-element Participant Seller "process=Order handling"')
    assert code == 0, err
    assert main(["convert", "model.py", "-o", "model.json"]) == 0
    assert "Lane" not in capsys.readouterr().err
