"""Every gate of the quantum editor, from its circuit file to B-UML and back, and to B-UML code and Qiskit.

``fixtures/quantum_editor_circuits.json`` is written by the editor's own serializer (its
``circuitFormat.test.ts`` keeps it current): per gate type, a circuit with the gate under a control at its palette
height, and once more, a wire taller if the editor can resize it; and the editor's example circuits.
"""

import ast
import builtins
import inspect
import json
import math
from pathlib import Path

import pytest

import besser.BUML.metamodel.quantum.quantum as quantum
from besser.BUML.metamodel.quantum.quantum import (
    ArithmeticGate, ComparisonGate, ControlState, CustomGate, CXGate, FunctionGate, GateDefinition, HadamardGate, InputGate,
    Measurement, ModularArithmeticGate, OrderGate, PauliXGate, QFTGate, QuantumCircuit, ScalarGate, SwapGate,
    TimeDependentGate,
)
from besser.generators.qiskit import QiskitGenerator
from besser.utilities.buml_code_builder.quantum_model_builder import quantum_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import process_quantum_diagram
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json import (
    quantum_buml_to_json, quantum_circuit_to_editor_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.quantum_symbols import EDITOR_GATES
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

CIRCUITS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "quantum_editor_circuits.json").read_text(encoding="utf-8"))
GATE_TYPES = [gate_type for gate_type in CIRCUITS["gates"] if gate_type not in ("CONTROL", "ANTI_CONTROL")]
ALL_CIRCUITS = {**CIRCUITS["gates"], **CIRCUITS["examples"]}

# Gates that act on one wire whatever their height, and scalars, which are on none.
ONE_WIRE = (quantum.SingleBitGate, Measurement)


def _circuit(model):
    return process_quantum_diagram({"title": "Circuit", "model": model})


def _describe(op):
    """An operation without what a new one always has for itself (creation time, id)."""
    values = {
        name: value for name, value in vars(op).items()
        if name in ("theta", "parameter", "operation_type", "operation", "order_type", "scalar_type", "type_name",
                    "parameter_expr", "inverse", "modulo", "input_type", "value", "basis", "output_bit",
                    "display_type", "input_qubits")
    }
    nested = getattr(op, "definition", None) and op.definition.circuit.operations or getattr(op, "gates", [])
    return (type(op).__name__, op.name, op.target_qubits, op.control_qubits, op.control_states, values,
            [_describe(gate) for gate in nested])


def test_the_symbol_table_is_the_editors():
    """The backend kept its own list of the editor's symbols, which missed about thirty of them."""
    written = {
        gate_type: (model["cols"][0][1], model["gateMetadata"].get("0_1", {}).get("height", 1))
        for gate_type, model in CIRCUITS["gates"].items() if gate_type != "FUNCTION"
    }
    assert written == EDITOR_GATES


@pytest.mark.parametrize("gate_type", GATE_TYPES)
def test_a_gate_is_read_with_its_wires_and_controls(gate_type):
    """A drawn SWAP was dropped, a QFT raised TypeError, gates like '+=1' became custom gates and every gate was
    built on its first wire only."""
    model = CIRCUITS["gates"][gate_type]
    controlled, taller = _circuit(model).operations
    height, new_height = (model["gateMetadata"].get(key, {}).get("height", 1) for key in ("0_1", "1_1"))

    assert isinstance(controlled, CustomGate) == (gate_type == "FUNCTION")
    if not isinstance(controlled, (ScalarGate, *ONE_WIRE)):
        ends = isinstance(controlled, SwapGate)
        assert controlled.target_qubits == ([1, height] if ends else list(range(1, height + 1)))
        assert taller.target_qubits == ([1, new_height] if ends else list(range(1, new_height + 1)))
    # A measurement and a spacer have no controls.
    assert controlled.control_qubits == ([] if gate_type in ("MEASURE", "MEASURE_X", "MEASURE_Y", "SPACER") else [0])


@pytest.mark.parametrize("name", ALL_CIRCUITS)
def test_a_circuit_comes_back_as_the_editor_wrote_it(name):
    """An import wrote type names such as COUNT_1S that the editor shows as function boxes, and no heights."""
    model = ALL_CIRCUITS[name]
    back = quantum_circuit_to_editor_json(_circuit(model))

    assert back["qubitCount"] == max((len(col) for col in model["cols"]), default=0)
    assert back["classicalBitCount"] == model["classicalBitCount"]
    # B-UML has one operation per column; what matters is that each reads back as the same operation.
    assert [_describe(op) for op in _circuit(back).operations] == [_describe(op) for op in _circuit(model).operations]
    if name in EDITOR_GATES and name not in ("CONTROL", "ANTI_CONTROL"):
        # The same operation has one type: an inverse gradient's dagger is a gradient.
        name = {"PHASE_GRADIENT_INV": "PHASE_GRADIENT_DAG", "PHASE_GRADIENT_INV_DAG": "PHASE_GRADIENT"}.get(name, name)
        assert {cell for col in back["cols"] for cell in col} - {1, "•"} == {EDITOR_GATES[name][0]}
        assert "FUNCTION" not in str(back["gateMetadata"])


def test_a_file_with_the_old_argument_name_can_be_imported():
    """Files exported before hold ``ArithmeticGate(operation=...)``, which the class never had."""
    code = "qc = QuantumCircuit(name='c', qubits=2)\nqc.add_operation(ArithmeticGate(operation='Increment', target_qubits=[0, 1]))\n"
    assert quantum_buml_to_json(code)["cols"] == [["+=1", 1]]


def test_function_gates_come_back_with_height_and_content():
    """A nested list of gates was written in a format the editor cannot open, and the height was lost."""
    circuit = QuantumCircuit("Circuit", qubits=3)
    circuit.add_operation(FunctionGate("f(x)", [1, 2], gates=[HadamardGate(0), PauliXGate(1, [0]), SwapGate(0, 1)]))
    nested = QuantumCircuit("g", qubits=2)
    nested.add_operation(QFTGate([0, 1]))
    circuit.add_operation(FunctionGate("g", [0, 1], definition=GateDefinition("g", nested)))
    back = quantum_circuit_to_editor_json(circuit)

    assert back["cols"] == [[1, "__FUNC__f(x)", 1], ["__FUNC__g", 1, 1]]
    metadata = back["gateMetadata"]["0_1"]
    assert (metadata["height"], metadata["nestedCircuit"]["cols"]) == (2, [["H", 1], ["•", "X"], ["Swap", 1]])
    assert [_describe(op)[2:] for op in _circuit(back).operations] == [_describe(op)[2:] for op in circuit.operations]


def _import(*operations, qubits=4):
    circuit = QuantumCircuit("Circuit", qubits=qubits)
    for operation in operations:
        circuit.add_operation(operation)
    return quantum_circuit_to_editor_json(circuit)


def test_imported_metadata_names_the_editors_gate_type():
    """A SWAP over other wires was written with the type 'Swap', which the editor does not know: it drew the gate on
    two adjacent wires and saved it so."""
    back = _import(SwapGate(0, 2), SwapGate(3, 1, [0]), quantum.ParametricGate("V", [1, 2], 1.5), qubits=4)
    assert back["gateMetadata"] == {
        "0_0": {"type": "SWAP", "height": 3}, "1_1": {"type": "SWAP", "height": 3}, "2_1": {"type": "X^½", "height": 2}}


@pytest.mark.parametrize("operation", [
    ComparisonGate("LessThan", [1]), OrderGate("Reverse", [1]), ArithmeticGate("Add", [1]), ArithmeticGate("AddAB", [0]),
    QFTGate([0]), ModularArithmeticGate("Add", [2], 0),
], ids=lambda op: op.name)
def test_a_one_wire_gate_stays_on_one_wire(operation):
    """The import left out a height of 1, and a gate without a height gets the one of the palette."""
    [back] = _circuit(_import(operation)).operations
    assert back.target_qubits == operation.target_qubits


@pytest.mark.parametrize("operation", [
    QFTGate([0, 2]), QFTGate([1, 2, 3]), QFTGate([2, 1, 0]), FunctionGate("F", [2, 1]), quantum.RZXGate(2, 1, 0.5),
    quantum.BellGate(1, 0),
], ids=repr)
def test_a_gate_the_editor_cannot_draw_is_an_error(operation):
    """A gate on wires that are not adjacent became one gate per wire, and one on wires in reverse order was imported
    in ascending order, which is another operation."""
    with pytest.raises(ConversionError, match=operation.name):
        _import(operation, qubits=3)


def test_wires_in_any_order_when_the_gate_is_the_same():
    """These gates do the same with their wires exchanged."""
    back = _import(SwapGate(2, 0), quantum.RXXGate(1, 0, 0.0), quantum.iSwapGate(2, 0), qubits=3)
    assert [op.target_qubits for op in _circuit(back).operations] == [[0, 2], [0, 1], [0, 2]]


def test_a_circuit_the_editor_cannot_draw_does_not_stop_the_project_import(client):
    """One such gate answered HTTP 400 for the whole project, its class diagram included."""
    response = client.post("/besser_api/get-project-json-model", files={"buml_file": ("project.py", b"""
# STRUCTURAL MODEL #
from besser.BUML.metamodel.structural import *
Book = Class(name="Book")
domain_model = DomainModel(name="Library", types={Book})

# QUANTUM MODEL #
from besser.BUML.metamodel.quantum.quantum import *
quantum_model = QuantumCircuit(name="Oracle", qubits=3)
quantum_model.add_operation(CustomGate(name="Oracle", target_qubits=[0, 2]))

# PROJECT DEFINITION #
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural.structural import Metadata
project = Project(name="P", models=[domain_model, quantum_model], owner="o", metadata=Metadata(description="d"))
""", "text/plain")})
    assert response.status_code == 200, response.text
    [warning] = response.json()["warnings"]
    assert "Skipped the quantum circuit" in warning["message"] and "Oracle is on [0, 2]" in warning["message"]
    assert "Book" in json.dumps(response.json())


# --- Circuits written by the assistant, by older editors, or by hand ---


def _wires(*col, metadata=None):
    return [(type(op).__name__, op.target_qubits)
            for op in _circuit({"cols": [list(col)], "gateMetadata": metadata or {}}).operations]


def test_circuits_without_heights():
    """A lone Swap cell, which is how the editor saves a swap, was dropped."""
    assert _wires("Swap", "•", "Swap") == [("SwapGate", [0, 2])]
    assert _wires("Swap", 1, "H") == [("SwapGate", [0, 1]), ("HadamardGate", [2])]
    assert _wires("Swap", "Swap", "Swap", "Swap") == [("SwapGate", [0, 1]), ("SwapGate", [2, 3])]
    assert _wires("QFT", 1, "H") == [("QFTGate", [0, 1]), ("HadamardGate", [2])]
    assert _wires("H", "QFT") == [("HadamardGate", [0]), ("QFTGate", [1])]
    assert _wires("<<4", 1, 1, 1) == [("OrderGate", [0, 1, 2, 3])]


def test_the_metadata_of_a_replaced_gate_is_ignored():
    """The assistant can put another gate in a cell and leave the metadata of the old one."""
    assert _wires("H", 1, metadata={"0_0": {"type": "QFT", "height": 2}}) == [("HadamardGate", [0])]


@pytest.mark.parametrize("col, metadata, message", [
    ([{"type": "H"}, 1], {}, "Column 1, wire 1"),
    ([1, None], {}, "Column 1, wire 2"),
    (["RXX", 1], {}, "RXX gate in column 1, wire 1"),
    (["RXX(0.5)", 1], {}, r"RXX\(0.5\) gate in column 1, wire 1"),
    (["Swap"], {}, "Swap gate in column 1, wire 1"),
    (["Swap", "H"], {}, "Swap gate in column 1, wire 1"),
    (["QFT", 1], {"0_0": {"type": "QFT", "height": 3 * 10 ** 5}}, "height 300000"),
    (["QFT", "H"], {"0_0": {"type": "QFT", "height": 2}}, "needs 2 free wires"),
    (["__FUNC__f", 1], {"0_0": {"isFunctionGate": True, "height": "2"}}, "height '2'"),
    (["__FUNC__f", 1], {"0_0": {"isFunctionGate": True, "nestedCircuit": {"cols": []}, "height": 3 * 10 ** 5}}, "height 300000"),
    (["H"], {"0_0": "H"}, "metadata of column 1, wire 1"),
    (["H"], ["H"], "not a list of columns"),
    (5, {}, "not a list of columns"),
    ("HX", {}, "not a list of columns"),
])
def test_a_column_that_is_no_circuit_is_refused(col, metadata, message):
    """A half-written pair was dropped, and an object as a cell ended in HTTP 500."""
    with pytest.raises(ConversionError, match=message):
        _circuit({"cols": [col], "gateMetadata": metadata})


def _replaced(value, junk):
    """Each copy of ``value`` with one of its parts replaced by ``junk``."""
    yield junk
    for key, part in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
        for new in _replaced(part, junk):
            copy = value.copy()
            copy[key] = new
            yield copy


@pytest.mark.parametrize("junk", [None, 5, 3 * 10 ** 5, 1.5, "2", "", [], ["H"], {}, {"type": "H"}, True], ids=repr)
def test_a_malformed_part_is_no_internal_error(junk):
    """Text as a height, a list as a type or as a nested circuit and the like raised TypeError or AttributeError
    (HTTP 500), and a height or number of bits of some millions took gigabytes of memory."""
    gate = {"type": "QFT", "label": "QFT", "height": 2}
    model = {
        "cols": [["•", "QFT", 1], ["__FUNC__f", 1, 1], ["__FUNC__g", 1, 1], ["Swap", 1, 1]],
        "gateMetadata": {
            "0_1": {"type": "QFT", "height": 2},
            "1_0": {"type": "FUNCTION", "isFunctionGate": True, "label": "f", "height": 2,
                    "nestedCircuit": {"columns": [{"gates": [None, gate, {"type": "OCCUPIED"}]}], "qubitCount": 3}},
            "2_0": {"type": "FUNCTION", "label": "g", "height": 2, "nestedCircuit": {"title": "g", "cols": [["H", 1]]}},
            "3_0": {"type": "SWAP", "height": 2},
        },
        "qubitCount": 3, "classicalBitCount": 2, "initialStates": ["|0⟩"] * 3,
    }
    assert len(_circuit(model).operations) == 4
    for malformed in _replaced(model, junk):
        if not isinstance(malformed, dict):
            continue  # the API takes no other model
        try:
            circuit = _circuit(malformed)
        except ConversionError:
            continue
        assert circuit.num_qubits <= 16 and circuit.num_clbits <= 1024
        for operation in circuit.operations:
            for gate_or_nested in (operation, *getattr(operation, "gates", [])):
                assert len(gate_or_nested.target_qubits) <= 16


@pytest.mark.parametrize("symbol, metadata", [
    ("__FUNC__f", {"type": "FUNCTION", "isFunctionGate": True, "label": "f", "height": 2}),
    ("__FUNC__f", {"type": "FUNCTION", "label": "f", "height": 2, "nestedCircuit": {"cols": [["H", "X"]]}}),
    ("QFT", {"type": "QFT", "height": 2}),
])
def test_a_gate_below_the_last_wire_adds_the_wires_it_needs(symbol, metadata):
    """The assistant puts a function of two wires on the last wire of a circuit; the export of the whole project then
    failed with HTTP 400."""
    circuit = _circuit({"cols": [["H", 1], [1, symbol]], "gateMetadata": {"1_1": metadata}, "qubitCount": 2})
    assert circuit.num_qubits == 3
    assert circuit.operations[1].target_qubits == [1, 2]


def test_the_api_answers_400_for_a_cell_that_is_no_gate(client):
    """An object as a cell raised AttributeError, HTTP 500."""
    response = client.post("/besser_api/generate-output", json={
        "title": "Circuit", "model": {"cols": [[{"type": "H"}]], "gateMetadata": {}}, "generator": "qiskit",
        "config": {"backend": "aer_simulator", "shots": 10},
    })
    assert response.status_code == 400, response.text
    assert "Column 1, wire 1" in response.text


# --- B-UML code ---


def _from_code(circuit, path):
    quantum_model_to_code(circuit, str(path))
    namespace = {}
    exec(path.read_text(encoding="utf-8"), namespace)  # the builder's own output
    return namespace["qc"]


@pytest.mark.parametrize("name", ALL_CIRCUITS)
def test_exported_code_builds_the_same_circuit(name, tmp_path):
    """The exported file named the argument of ArithmeticGate wrongly and could not be run."""
    circuit = _circuit(ALL_CIRCUITS[name])
    assert [_describe(op) for op in _from_code(circuit, tmp_path / "qc.py").operations] == [
        _describe(op) for op in circuit.operations]


def _example_operations():
    """One operation of every class of the metamodel, with an anti-control where the class takes controls."""
    values = {
        "target_qubit": 1, "target_qubits": [1, 2], "control_qubit": 0, "qubit1": 1, "qubit2": 2, "theta": 0.5,
        "angle": 0.5, "parameter": 0.5, "parameter_expr": "t", "operation": "Add", "operation_type": "Add",
        "modulo": 5, "type_name": "T1", "order_type": "Reverse", "scalar_type": "-i", "display_type": "Bloch",
        "input_type": "InputA", "name": "f(x)", "value": 1, "control_qubits": [0],
        "control_states": [ControlState.ANTI_CONTROL], "input_qubits": [3, 4], "inverse": True, "basis": "X",
    }
    for cls in vars(quantum).values():
        if inspect.isclass(cls) and issubclass(cls, quantum.QuantumOperation) and cls not in (
                quantum.QuantumOperation, quantum.Gate, quantum.SingleBitGate, quantum.MultiBitGate):
            parameters = inspect.signature(cls).parameters
            yield cls(**{name: values[name] for name in parameters if name in values})


@pytest.mark.parametrize("operation", _example_operations(), ids=lambda op: type(op).__name__)
def test_every_operation_has_code(operation, tmp_path):
    """About twenty classes, CNOT and IdentityGate among them, were written as a comment and lost."""
    circuit = QuantumCircuit("Circuit", qubits=5)
    circuit.add_operation(operation)
    assert [_describe(op) for op in _from_code(circuit, tmp_path / "qc.py").operations] == [_describe(operation)]


def test_an_operation_without_code_is_an_error(tmp_path):
    """A class the builder does not know was left out of the exported file without a word."""
    class NewGate(quantum.Gate):
        """A gate added to the metamodel later."""

    circuit = QuantumCircuit("Circuit", qubits=1)
    circuit.add_operation(NewGate("New", [0]))
    with pytest.raises(ValueError, match="NewGate"):
        quantum_model_to_code(circuit, str(tmp_path / "qc.py"))


def test_an_anti_controlled_cnot_keeps_its_one_control(tmp_path):
    """The control of a CX gate is in its constructor and in its list of controls."""
    circuit = QuantumCircuit("Circuit", qubits=3)
    gate = CXGate(0, 1)
    gate.control_states = [ControlState.ANTI_CONTROL]
    circuit.add_operation(gate)
    [back] = _from_code(circuit, tmp_path / "qc.py").operations
    assert (back.control_qubits, back.control_states) == ([0], [ControlState.ANTI_CONTROL])


# --- Qiskit ---


def _generate(circuit, tmp_path) -> str:
    QiskitGenerator(circuit, output_dir=str(tmp_path)).generate()
    return (tmp_path / "qiskit_circuit.py").read_text(encoding="utf-8")


def _run(code: str):
    """The Qiskit circuit of a generated script; needs qiskit and qiskit-aer, which BESSER does not."""
    pytest.importorskip("qiskit_aer")
    namespace = {}
    exec(code, namespace)  # the generator's own output
    return namespace


def _undefined_names(code: str) -> set:
    tree = ast.parse(code)
    names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
    defined = {node.id for node in names if isinstance(node.ctx, ast.Store)} | set(dir(builtins))
    defined |= {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    defined |= {arg.arg for node in ast.walk(tree) if isinstance(node, ast.arguments) for arg in node.args}
    defined |= {alias.asname or alias.name for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    return {node.id for node in names if node.id not in defined and not node.id.endswith("Gate")
            and node.id not in ("QFT", "DraperQFTAdder", "RGQFTMultiplier")}


@pytest.mark.parametrize("name", ALL_CIRCUITS)
def test_the_generated_script_defines_what_it_uses(name, tmp_path):
    """X^t was generated as RXGate(np.pi*t) with no t, and a controlled helper as Instruction.control()."""
    code = _generate(_circuit(ALL_CIRCUITS[name]), tmp_path)
    assert _undefined_names(code) == set()
    assert ".to_instruction().control(" not in code
    assert "append(#" not in code


@pytest.mark.parametrize("name", ALL_CIRCUITS)
def test_the_generated_script_runs(name, tmp_path):
    """Adders without their second register, placeholders under controls and the like stopped the script, and so did
    the editor's Empty Circuit."""
    code = _generate(_circuit(ALL_CIRCUITS[name]), tmp_path)
    if ALL_CIRCUITS[name]["cols"] and "measure" not in code:
        code = code.replace("# Draw\n", "qc.measure_all()\n# Draw\n")
    counts = _run(code).get("counts", {})
    assert sum(counts.values()) == (1024 if ALL_CIRCUITS[name]["cols"] else 0)


@pytest.mark.parametrize("operation", _example_operations(), ids=lambda op: type(op).__name__)
def test_every_operation_runs_in_qiskit(operation, tmp_path):
    """CNOT, RXX, iSwap and others were generated as ``qc.append(# Unsupported Gate Type``, a syntax error."""
    circuit = QuantumCircuit("Circuit", qubits=5)
    circuit.add_operation(operation)
    code = _generate(circuit, tmp_path)
    assert _undefined_names(code) == set()
    if "measure(" not in code:
        code = code.replace("# Draw\n", "qc.measure_all()\n# Draw\n")
    assert sum(_run(code)["counts"].values()) == 1024


def _operations(circuit, tmp_path):
    code = _generate(circuit, tmp_path)
    return [line for line in code.split("# Operations\n")[1].split("\n# Draw")[0].split("\n") if line]


def test_the_operations_of_multi_wire_and_time_gates(tmp_path):
    """The heights and the controls of a drawn circuit reach the Qiskit code."""
    circuit = QuantumCircuit("Circuit", qubits=4)
    for operation in (
        SwapGate(1, 3, [0]), QFTGate([1, 2, 3], control_qubits=[0]), TimeDependentGate("X^t", [0], "t"),
        TimeDependentGate("EXP_Y", [0], "t"), ModularArithmeticGate("Add", [0, 1], 3), ArithmeticGate("Add", [0, 1]),
        ArithmeticGate("Add", [2, 3], [0, 1]), ScalarGate("√-i"), ScalarGate("-1", [0]),
        CustomGate("it's", [1], control_qubits=[0]), InputGate("InputA", [0, 1], 2),
    ):
        circuit.add_operation(operation)
    assert _operations(circuit, tmp_path) == [
        "qc.append(SwapGate().control(1, ctrl_state='1'), [q[0], q[1], q[3]])",
        "qc.append(QFT(3).to_gate().control(1, ctrl_state='1'), [q[0], q[1], q[2], q[3]])",
        "qc.append(RXGate(np.pi*t), [q[0]])",
        "qc.append(RYGate(2*t), [q[0]])",
        "qc.append(create_placeholder('Add_mod_3', 2), [q[0], q[1]])",
        "qc.append(create_placeholder('Add', 2), [q[0], q[1]])",
        "qc.append(DraperQFTAdder(2, kind='fixed').to_instruction(), [q[0], q[1], q[2], q[3]])",
        "qc.append(GlobalPhaseGate(-np.pi/4), [])",
        "qc.append(PhaseGate(np.pi), [q[0]])",
        "qc.append(create_placeholder(\"it's\", 2), [q[0], q[1]])",
        "qc.x(q[1])",
    ]


def test_t_is_only_defined_when_a_gate_uses_it(tmp_path):
    """A script without time-dependent gates is as before."""
    assert "\nt = " not in _generate(_circuit({"cols": [["H", "QFT", 1]]}), tmp_path)
    assert "\nt = 0.5\n" in _generate(_circuit({"cols": [["Exp(-iXt)"]]}), tmp_path)


def test_function_gates_with_any_name_and_nested_controls(tmp_path):
    """A name like f(x) or it's gave a script that does not compile, and a nested gate other than the common ones
    was left out, as were the controls of a nested H."""
    circuit = QuantumCircuit("Circuit", qubits=4)
    inner = FunctionGate("inner", [0, 1], gates=[QFTGate([0, 1]), CustomGate("box", [0])])
    gates = [HadamardGate(1, [0]), OrderGate("Reverse", [0, 1, 2]), inner, Measurement(0)]
    circuit.add_operation(FunctionGate("f(x)_it's_\"\"\"", [1, 2, 3], gates=gates, control_qubits=[0]))
    code = _generate(circuit, tmp_path)

    assert _undefined_names(code) == set()
    assert not any(isinstance(node, ast.Import) and node.names[0].name == "os" for node in ast.parse(code).body[2:])
    assert "qc_func.append(HGate().control(1, ctrl_state='1'), [0, 1])" in code
    assert "qc_func.append(ReverseBits(3).to_gate(), [0, 1, 2])" in code
    assert "# No operation: box" in code
    assert sum(_run(code.replace("# Draw\n", "qc.measure_all()\n# Draw\n"))["counts"].values()) == 1024


@pytest.mark.parametrize("gate, wires, permute", [
    ("Increment", 3, lambda x: (x + 1) % 8),
    ("Decrement", 3, lambda x: (x - 1) % 8),
    ("Interleave", 6, lambda x: sum(((x >> i) & 1) << (2 * i) | ((x >> (3 + i)) & 1) << (2 * i + 1) for i in range(3))),
    ("Deinterleave", 6, lambda x: sum(((x >> 2 * i) & 1) << i | ((x >> (2 * i + 1)) & 1) << (3 + i) for i in range(3))),
])
def test_the_helper_gates_compute_what_they_say(gate, wires, permute, tmp_path):
    """Decrement was wrong for more than one wire, and Interleave and Deinterleave for more than four."""
    circuit = QuantumCircuit("Circuit", qubits=wires)
    operation = ArithmeticGate if gate in ("Increment", "Decrement") else OrderGate
    circuit.add_operation(operation(gate, list(range(wires))))
    namespace = _run(_generate(circuit, tmp_path).replace("# Draw\n", "qc.measure_all()\n# Draw\n"))
    from qiskit.quantum_info import Operator
    matrix = Operator(namespace[gate](wires)).data
    assert [int(abs(matrix[:, x]).argmax()) for x in range(2 ** wires)] == [permute(x) for x in range(2 ** wires)]


@pytest.mark.parametrize("root, times, whole", [
    (quantum.ParametricGate("X^1_4", [1], math.pi / 4, [0]), 2, quantum.ParametricGate("V", [1], math.pi / 2, [0])),
    (quantum.ParametricGate("X^1_4", [1], math.pi / 4, [0]), 4, PauliXGate(1, [0])),
    (quantum.ParametricGate("X^_1_4", [1], -math.pi / 4, [0]), 4, PauliXGate(1, [0])),
    (quantum.ParametricGate("SQRT_Y", [1], math.pi / 2, [0]), 2, quantum.PauliYGate(1, [0])),
    (quantum.ParametricGate("SQRT_Y_DAG", [1], -math.pi / 2, [0]), 2, quantum.PauliYGate(1, [0])),
    (quantum.ParametricGate("Y^1_4", [1], math.pi / 4, [0], [ControlState.ANTI_CONTROL]), 4,
     quantum.PauliYGate(1, [0], [ControlState.ANTI_CONTROL])),
    (quantum.ParametricGate("Y^_1_4", [2], -math.pi / 4, [0, 1]), 4, quantum.PauliYGate(2, [0, 1])),
    # t is 0.5
    (TimeDependentGate("X^t", [1], "t", [0]), 2, PauliXGate(1, [0])),
    (TimeDependentGate("Y^-t", [1], "-t", [0]), 2, quantum.PauliYGate(1, [0])),
    (TimeDependentGate("Z^t", [1], "t", [0]), 2, quantum.PauliZGate(1, [0])),
    (FunctionGate("f", [1], gates=[quantum.ParametricGate("X^1_4", [0], math.pi / 4)], control_qubits=[0]), 4,
     PauliXGate(1, [0])),
], ids=lambda value: value.name if hasattr(value, "name") else str(value))
def test_controlled_roots_multiply_to_the_controlled_gate(root, times, whole, tmp_path):
    """A root of X or Y was generated as a rotation, which leaves out a phase; under a control the phase counts, so
    four controlled X^1/4 were no controlled X."""
    pytest.importorskip("qiskit_aer")
    from qiskit.quantum_info import Operator

    def unitary(operations):
        circuit = QuantumCircuit("Circuit", qubits=3)
        for operation in operations:
            circuit.add_operation(operation)
        script = _generate(circuit, tmp_path).split("# Draw")[0]
        return Operator(_run(script)["qc"])

    assert unitary([root] * times).equiv(unitary([whole]))


def test_a_root_without_a_control_is_one_rotation(tmp_path):
    """Its phase is the phase of the whole circuit, which has no effect."""
    circuit = QuantumCircuit("Circuit", qubits=1)
    circuit.add_operation(quantum.ParametricGate("X^1_4", [0], 0.5))
    assert _operations(circuit, tmp_path) == ["qc.append(RXGate(0.5), [q[0]])"]


@pytest.mark.parametrize("stored, bits", [(1, 3), (3, 3), (5, 5)])
def test_a_measurement_added_after_the_bits_were_counted_has_its_bit(stored, bits, tmp_path):
    """The editor keeps the stored count, and a measurement on a higher wire was refused for a bit it does not have."""
    circuit = _circuit({"cols": [["H", 1, 1], [1, 1, "Measure"]], "classicalBitCount": stored})
    assert circuit.num_clbits == bits
    assert "qc.measure(q[2], c[2])" in _generate(circuit, tmp_path)
