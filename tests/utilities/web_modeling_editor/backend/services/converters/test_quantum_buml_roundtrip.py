"""Quantum B-UML export -> import through the safe loader gives back the circuit.

``quantum_buml_to_json`` moved from ``exec`` to ``safe_load_buml`` with fewer
builtins, and nothing round-tripped a builder-emitted file through it.
"""
import math
import os
import tempfile

import pytest

import besser.BUML.metamodel.quantum.quantum as quantum
from besser.BUML.metamodel.quantum.quantum import (
    CNOT,
    ClassicalRegister,
    ControlState,
    FunctionGate,
    GateDefinition,
    HadamardGate,
    InputGate,
    Measurement,
    PauliXGate,
    QFTGate,
    QuantumCircuit,
    RXGate,
    SwapGate,
)
from besser.utilities.buml_code_builder.quantum_model_builder import quantum_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.quantum_diagram_converter import (
    quantum_buml_to_json,
    quantum_circuit_to_editor_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters import process_quantum_diagram


def _export(circuit):
    path = os.path.join(tempfile.mkdtemp(), "qc.py")
    quantum_model_to_code(circuit, path)
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _strip_imports(code):
    """The builder's only import is one parenthesised block at the top."""
    return code.split(")\n", 1)[1]


def _quantum_names():
    import besser.BUML.metamodel.quantum.quantum as quantum_module

    return {n: getattr(quantum_module, n) for n in dir(quantum_module) if not n.startswith("_")}


def _without_ids(value):
    """Nested-gate ids embed ``id(gate)``, which differs per load."""
    if isinstance(value, dict):
        return {k: _without_ids(v) for k, v in value.items() if k != "id"}
    if isinstance(value, list):
        return [_without_ids(v) for v in value]
    return value


def _circuit():
    qc = QuantumCircuit(name="Bell's", qubits=3)
    qc.add_operation(HadamardGate(target_qubit=0))
    qc.add_operation(PauliXGate(target_qubit=1, control_qubits=[0], control_states=[ControlState.CONTROL]))
    qc.add_operation(PauliXGate(target_qubit=2, control_qubits=[0], control_states=[ControlState.ANTI_CONTROL]))
    qc.add_operation(SwapGate(qubit1=1, qubit2=2))
    qc.add_operation(QFTGate(target_qubits=[0, 1, 2], inverse=True))
    qc.add_operation(Measurement(target_qubit=0, output_bit=0))

    inner = QuantumCircuit(name="inner", qubits=1)
    inner.add_operation(HadamardGate(target_qubit=0))
    qc.add_operation(FunctionGate(name="Oracle", target_qubits=[0, 1],
                                  definition=GateDefinition(name="Oracle", circuit=inner)))
    qc.add_operation(FunctionGate(name="Mix", target_qubits=[1], gates=[HadamardGate(target_qubit=0)]))
    return qc


def test_a_builder_emitted_circuit_reimports_to_the_same_editor_json():
    circuit = _circuit()

    out = quantum_buml_to_json(_export(circuit))

    expected = quantum_circuit_to_editor_json(circuit)
    assert _without_ids(out) == _without_ids(expected)
    assert len(out["cols"]) == 8
    assert out["title"] == "Bell's"


def test_the_classical_bits_reach_the_editor():
    """The count the editor draws the classical wires from was left out, so the register was lost."""
    qc = QuantumCircuit(name="bell", qubits=2)
    qc.add_creg(ClassicalRegister("c", 2))
    qc.add_operation(Measurement(target_qubit=1, output_bit=1))

    out = quantum_buml_to_json(_export(qc))
    back = process_quantum_diagram({"title": "bell", "model": out})

    assert out["classicalBitCount"] == 2
    assert [(register.name, register.size) for register in back.cregs] == [("c", 2)]


def test_a_rotation_gate_reimports():
    """The builder wrote ``angle=``; the gate's parameter is ``theta``."""
    qc = QuantumCircuit(name="rot", qubits=1)
    qc.add_operation(RXGate(target_qubit=0, theta=0.5))

    out = quantum_buml_to_json(_export(qc))

    assert out["cols"] == [["Rx(0.5)"]]


@pytest.mark.parametrize("gate", [
    quantum.RXGate(0, 0.5), quantum.RYGate(1, -1e-07), quantum.RZGate(0, math.pi / 4), quantum.PhaseGate(0, 2),
    quantum.RXXGate(0, 1, 0.5), quantum.RYYGate(0, 1, 0.5), quantum.RZZGate(0, 1, 0.5), quantum.RZXGate(0, 1, 0.5),
    quantum.CRXGate(0, 1, 0.5), quantum.CRYGate(0, 1, 0.5), quantum.CRZGate(0, 1, 0.5), quantum.CPhaseGate(0, 1, 0.5),
    quantum.RXGate(0, 0.0), quantum.RZZGate(0, 1),
], ids=repr)
def test_a_rotation_keeps_its_angle(gate):
    """The angle was in neither direction: a rotation by 0.5 came back as one by 0."""
    def angle_of(operation):
        return operation.parameter if isinstance(operation, quantum.PhaseGate) else operation.theta

    circuit = QuantumCircuit(name="rot", qubits=2)
    circuit.add_operation(gate)

    model = quantum_circuit_to_editor_json(circuit)
    (back,) = process_quantum_diagram({"title": "rot", "model": model}).operations

    assert angle_of(back) == (angle_of(gate) or 0.0)
    assert (back.target_qubits, back.control_qubits) == (gate.target_qubits, gate.control_qubits)
    assert quantum_circuit_to_editor_json(process_quantum_diagram({"title": "rot", "model": model})) == model


def test_two_wire_rotations_of_one_column_keep_their_own_angle():
    model = {"cols": [["RXX(0.5)", "RXX(0.25)", "RXX(0.5)", "RXX(0.25)"]]}

    gates = process_quantum_diagram({"title": "rot", "model": model}).operations

    assert [(gate.target_qubits, gate.theta) for gate in gates] == [([0, 2], 0.5), ([1, 3], 0.25)]


@pytest.mark.parametrize("symbol, stored_type", [
    ("RXX(0.5)", "RXX"), ("RXX(0.5)", "RXX(0.5)"), ("RYY(0.5)", "RYY"), ("RZZ(-0.5)", "RZZ"), ("RZX(1e-07)", "RZX"),
    ("RXX", "RXX"),
])
def test_a_two_wire_rotation_keeps_its_stored_height(symbol, stored_type):
    """The type in the metadata has no angle, so the height was taken for that of another gate."""
    name, _, angle = symbol.partition("(")
    model = {"cols": [[symbol, 1, "•"]], "gateMetadata": {"0_0": {"type": stored_type, "height": 2}}}
    [gate] = process_quantum_diagram(model).operations

    assert type(gate).__name__ == f"{name}Gate" and (gate.target_qubits, gate.theta) == ([0, 1], float(angle.rstrip(")") or 0))
    assert gate.control_qubits == [2]


def test_the_height_of_another_gate_is_still_ignored():
    model = {"cols": [["Rx(0.5)", 1]], "gateMetadata": {"0_0": {"type": "RXX", "height": 2}}}
    [gate] = process_quantum_diagram(model).operations

    assert type(gate).__name__ == "RXGate" and (gate.target_qubits, gate.theta) == ([0], 0.5)


@pytest.mark.parametrize("stored_type, gate_class, angle", [
    ("RXX(0.5)", quantum.RXXGate, 0.5), ("RXX", quantum.RXXGate, 0.0), ("BELL", quantum.BellGate, None),
    ("iSwap", quantum.iSwapGate, None), ("SWAP", quantum.SwapGate, None),
])
def test_a_two_wire_gate_in_a_function_gate_is_that_gate(stored_type, gate_class, angle):
    """All but the Swap became a custom gate, and ``RXX(0.5)`` lost its angle."""
    nested = {"columns": [{"gates": [{"type": stored_type, "height": 2}, {"type": "OCCUPIED"}, {"type": "CONTROL"}]}]}
    metadata = {"type": "FUNCTION", "isFunctionGate": True, "label": "Oracle", "height": 3, "nestedCircuit": nested}
    model = {"cols": [["__FUNC__Oracle", 1, 1]], "gateMetadata": {"0_0": metadata}}
    [oracle] = process_quantum_diagram(model).operations

    [gate] = oracle.gates
    assert isinstance(gate, gate_class)
    assert (gate.target_qubits, getattr(gate, "theta", None), gate.control_qubits) == ([0, 1], angle, [2])


@pytest.mark.parametrize("angle", ["theta", float("inf")])
def test_an_angle_that_is_no_number_is_left_out_and_said_so(angle, caplog):
    circuit = QuantumCircuit(name="rot", qubits=1)
    circuit.add_operation(RXGate(target_qubit=0, theta=angle))

    assert quantum_circuit_to_editor_json(circuit)["cols"] == [["Rx"]]
    assert f"The angle {angle!r} of the gate" in caplog.text


@pytest.mark.parametrize("value", ["A", "a'b", "3"])
def test_an_input_gate_value_reimports_as_the_same_string(value):
    """``InputGate.value`` is a string; the builder wrote it unquoted."""
    qc = QuantumCircuit(name="inp", qubits=1)
    qc.add_operation(InputGate(input_type="INPUT_A", target_qubits=[0], value=value))
    code = _export(qc)

    out = quantum_buml_to_json(code)

    assert out["cols"] == [["INPUT_A"]]
    namespace = safe_load_buml(_strip_imports(code), _quantum_names())
    gate = next(v for v in namespace.values() if isinstance(v, InputGate))
    assert gate.value == value


@pytest.mark.parametrize("gate_name",["U^2", "f(x)", "a.b"])
def test_a_function_gate_whose_name_is_not_an_identifier_reimports(gate_name):
    """The editor keeps ``^`` / ``(`` in gate names; the builder used the raw name
    inside the emitted variable names, which is a syntax error on re-import."""
    qc = QuantumCircuit(name="fn", qubits=1)
    inner = QuantumCircuit(name="inner", qubits=1)
    inner.add_operation(HadamardGate(target_qubit=0))
    qc.add_operation(FunctionGate(name=gate_name, target_qubits=[0],
                                  definition=GateDefinition(name=gate_name, circuit=inner)))
    qc.add_operation(FunctionGate(name=gate_name, target_qubits=[0], gates=[HadamardGate(target_qubit=0)]))

    out = quantum_buml_to_json(_export(qc))

    assert [meta["label"] for meta in out["gateMetadata"].values()] == [gate_name, gate_name]


def test_a_cnot_is_written_as_the_editor_draws_it_and_reads_back_as_a_controlled_x():
    circuit = QuantumCircuit("Bell", 2)
    circuit.add_operation(HadamardGate(0))
    circuit.add_operation(CNOT(0, 1))
    data = quantum_circuit_to_editor_json(circuit)
    assert data["cols"] == [["H", 1], ["•", "X"]]
    operations = process_quantum_diagram({"title": "Bell", "model": data}).operations
    assert [type(op).__name__ for op in operations][1] != "CustomGate"
    assert (operations[1].control_qubits, operations[1].target_qubits) == ([0], [1])
