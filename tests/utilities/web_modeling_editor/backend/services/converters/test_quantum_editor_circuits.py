"""Every gate of the quantum editor, from its circuit file to B-UML and back, and to B-UML code.

``fixtures/quantum_editor_circuits.json`` is written by the editor's own serializer (its
``circuitFormat.test.ts`` keeps it current): per gate type, a circuit with the gate under a control at its palette
height, and once more, a wire taller if the editor can resize it; and the editor's example circuits.
"""

import inspect
import json
from pathlib import Path

import pytest

import besser.BUML.metamodel.quantum.quantum as quantum
from besser.BUML.metamodel.quantum.quantum import (
    ControlState, CustomGate, CXGate, FunctionGate, GateDefinition, HadamardGate, Measurement, PauliXGate, QFTGate, QuantumCircuit, ScalarGate, SwapGate,
)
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


@pytest.mark.parametrize("operation", [QFTGate([0, 2]), QFTGate([1, 2, 3])])
def test_a_gate_the_editor_cannot_draw_is_an_error(operation):
    """A gate on wires that are not adjacent became one gate per wire."""
    circuit = QuantumCircuit("Circuit", qubits=3)
    circuit.add_operation(operation)
    with pytest.raises(ValueError, match="QFT"):
        quantum_circuit_to_editor_json(circuit)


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
    (["Swap"], {}, "Swap gate in column 1, wire 1"),
    (["Swap", "H"], {}, "Swap gate in column 1, wire 1"),
    (["QFT", 1], {"0_0": {"type": "QFT", "height": 3}}, "needs 3 free wires"),
    (["QFT", "H"], {"0_0": {"type": "QFT", "height": 2}}, "needs 2 free wires"),
])
def test_a_column_that_is_no_circuit_is_refused(col, metadata, message):
    """A half-written pair was dropped, and an object as a cell ended in HTTP 500."""
    with pytest.raises(ConversionError, match=message):
        _circuit({"cols": [col], "gateMetadata": metadata})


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
