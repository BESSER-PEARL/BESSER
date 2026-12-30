"""The script of every operation class of the quantum metamodel: valid Python, on the right qubits.

``besser model add-element`` offers every class, and the script of 19 of them was a syntax error
(``qc.append(# Unsupported Gate Type: CNOT...``) that ``besser generate`` reported as a success. The registers were
written as ``q`` and ``c`` whatever their names, and a second register was never reached.

Where qiskit and qiskit-aer are installed the scripts also run, and their matrix is compared with Qiskit's own gate.
"""

import inspect

import pytest

import besser.BUML.metamodel.quantum.quantum as metamodel
from besser.BUML.metamodel.quantum.quantum import (
    CNOT, ArithmeticGate, BellGate, CHGate, ClassicalRegister, ComparisonGate, ControlState, CPhaseGate, CRXGate,
    CRYGate, CRZGate, CustomGate, CXGate, CYGate, CZGate, DisplayOperation, FunctionGate, Gate, GateDefinition,
    HadamardGate, IdentityGate, InputGate, Measurement, ModularArithmeticGate, MultiBitGate, OrderGate, ParametricGate,
    PauliXGate, PauliYGate, PauliZGate, PhaseGate, PhaseGateZ, PhaseGradientGate, PostSelection, PrimitiveGate,
    QFTGate, QuantumCircuit, QuantumOperation, QuantumRegister, RXGate, RXXGate, RYGate, RYYGate, RZGate, RZXGate,
    RZZGate, ScalarGate, SGate, SingleBitGate, SpacerGate, SqrtSwapGate, SwapGate, TGate, TimeDependentGate, iSwapGate,
)
from besser.BUML.metamodel.structural import Metadata
from besser.generators.qiskit import QiskitGenerator

ANTI = ControlState.ANTI_CONTROL


def _nested():
    circuit = QuantumCircuit("nested", qubits=2)
    for operation in (HadamardGate(0), CNOT(0, 1), HadamardGate(1, [0]), PauliYGate(1, [0], [ANTI])):
        circuit.add_operation(operation)
    return circuit


def _reference_nested(qc, a, b):
    qc.h(a)
    qc.cx(a, b)
    qc.ch(a, b)
    qc.cy(a, b, ctrl_state=0)


# (the operation, what it does in Qiskit's own words, or None when only running it is checked)
OPERATIONS = [
    (HadamardGate(1), lambda qc: qc.h(1)),
    (HadamardGate(1, [0]), lambda qc: qc.ch(0, 1)),
    (PauliXGate(1), lambda qc: qc.x(1)),
    (PauliXGate(1, [0, 2], [ControlState.CONTROL, ANTI]), lambda qc: qc.ccx(0, 2, 1, ctrl_state="01")),
    (PauliYGate(1), lambda qc: qc.y(1)),
    (PauliZGate(1), lambda qc: qc.z(1)),
    (PhaseGateZ(1), lambda qc: qc.z(1)),
    (SGate(1), lambda qc: qc.s(1)),
    (TGate(1), lambda qc: qc.t(1)),
    (IdentityGate(1), lambda qc: qc.id(1)),
    (RXGate(1, 0.7), lambda qc: qc.rx(0.7, 1)),
    (RYGate(1, 0.7), lambda qc: qc.ry(0.7, 1)),
    (RZGate(1, 0.7), lambda qc: qc.rz(0.7, 1)),
    (PhaseGate(1, 0.7), lambda qc: qc.p(0.7, 1)),
    (CNOT(2, 0), lambda qc: qc.cx(2, 0)),
    (CXGate(2, 0), lambda qc: qc.cx(2, 0)),
    (CYGate(2, 0), lambda qc: qc.cy(2, 0)),
    (CZGate(2, 0), lambda qc: qc.cz(2, 0)),
    (CHGate(2, 0), lambda qc: qc.ch(2, 0)),
    (CPhaseGate(2, 0, 0.7), lambda qc: qc.cp(0.7, 2, 0)),
    (CRXGate(2, 0, 0.7), lambda qc: qc.crx(0.7, 2, 0)),
    (CRYGate(2, 0, 0.7), lambda qc: qc.cry(0.7, 2, 0)),
    (CRZGate(2, 0, 0.7), lambda qc: qc.crz(0.7, 2, 0)),
    (RXXGate(2, 0, 0.7), lambda qc: qc.rxx(0.7, 2, 0)),
    (RYYGate(2, 0, 0.7), lambda qc: qc.ryy(0.7, 2, 0)),
    (RZZGate(2, 0, 0.7), lambda qc: qc.rzz(0.7, 2, 0)),
    (RZXGate(2, 0, 0.7), lambda qc: qc.rzx(0.7, 2, 0)),
    (SwapGate(2, 0, [1]), lambda qc: qc.cswap(1, 2, 0)),
    (iSwapGate(2, 0), lambda qc: qc.iswap(2, 0)),
    (BellGate(2, 0), lambda qc: (qc.h(2), qc.cx(2, 0))),
    (SqrtSwapGate(2, 0), None),
    (PrimitiveGate("SWAP", [2, 0]), lambda qc: qc.swap(2, 0)),
    (ParametricGate("V", [0], 0.7, [1]), lambda qc: qc.csx(1, 0)),
    (FunctionGate("fn", [2, 0], gates=_nested().operations), lambda qc: _reference_nested(qc, 2, 0)),
    (FunctionGate("fn", [0, 1], GateDefinition("fn", _nested()), control_qubits=[2]), None),
    (FunctionGate("outer", [2, 0], gates=[FunctionGate("inner", [1, 0], gates=[CNOT(0, 1)])]), lambda qc: qc.cx(0, 2)),
    (CustomGate("custom", [0, 1], control_qubits=[2]), lambda qc: None),
    (QFTGate([0, 1, 2]), None),
    (PhaseGradientGate([0, 1, 2], inverse=True), None),
    (ArithmeticGate("Add", [0, 1], [2, 3]), None),
    (ArithmeticGate("Add", [0, 1]), lambda qc: None),  # nothing to add
    (ArithmeticGate("Increment", [0, 1], control_qubits=[2]), lambda qc: (qc.ccx(2, 0, 1), qc.cx(2, 0))),
    (ArithmeticGate("XOR", [0, 1], [2, 3]), lambda qc: None),
    (ModularArithmeticGate("Increment", [0, 1], modulo=4), lambda qc: (qc.cx(0, 1), qc.x(0))),
    (ModularArithmeticGate("Increment", [0, 1], modulo=3), lambda qc: None),
    (ComparisonGate("LessThan", [0], [1, 2], control_qubits=[3]), lambda qc: None),
    (InputGate("InputA", [0, 1], value="2"), lambda qc: qc.x(1)),
    (InputGate("InputA", [0, 1], value=1), lambda qc: qc.x(0)),
    (SpacerGate([0, 1]), lambda qc: None),
    (TimeDependentGate("Exp(iXt)", [0], "0.5"), lambda qc: qc.rx(1.0, 0)),
    (TimeDependentGate("Z^t", [0], "0.25 + 0.25"), lambda qc: qc.rz(1.5707963267948966, 0)),
    (TimeDependentGate("Z^t", [0], "t", [1]), lambda qc: qc.cs(1, 0)),  # the script sets t to 0.5
    (OrderGate("Reverse", [0, 1, 2]), lambda qc: qc.swap(0, 2)),
    (OrderGate("CycleBits", [0, 1, 2]), lambda qc: None),
    (ScalarGate("i"), None),
    (PostSelection(0, 1), lambda qc: None),
    (DisplayOperation("Bloch", [0]), lambda qc: None),
    (Measurement(0, 1, "X"), None),
]
_IDS = [f"{number}-{operation!r}" if type(operation).__repr__ is not object.__repr__ else str(number)
        for number, (operation, _) in enumerate(OPERATIONS)]


def _circuit(*operations, qregs=(("q", 4),), cregs=(("c", 4),)):
    circuit = QuantumCircuit("Circuit")
    for name, size in qregs:
        circuit.add_qreg(QuantumRegister(name, size))
    for name, size in cregs:
        circuit.add_creg(ClassicalRegister(name, size))
    for operation in operations:
        circuit.add_operation(operation)
    return circuit


def _script(circuit, folder, **options):
    QiskitGenerator(circuit, output_dir=str(folder), **options).generate()
    text = (folder / "qiskit_circuit.py").read_text(encoding="utf-8")
    compile(text, "qiskit_circuit.py", "exec")
    return text


def _run(text):
    """The circuit and counts of a script, run by Qiskit."""
    pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_aer")
    namespace = {"__name__": "__main__"}
    exec(compile(text, "qiskit_circuit.py", "exec"), namespace)
    return namespace["qc"], namespace["counts"]


def test_every_operation_class_is_tried():
    abstract = (QuantumOperation, Gate, SingleBitGate, MultiBitGate)
    classes = {cls for _, cls in inspect.getmembers(metamodel, inspect.isclass)
               if issubclass(cls, QuantumOperation) and cls not in abstract}
    assert classes == {type(operation) for operation, _ in OPERATIONS}


@pytest.mark.parametrize("operation", [operation for operation, _ in OPERATIONS], ids=_IDS)
def test_every_operation_gives_a_script_that_is_valid_python(operation, tmp_path):
    assert "Unsupported" not in _script(_circuit(operation, Measurement(3, 3)), tmp_path)


@pytest.mark.parametrize("operation, reference", OPERATIONS, ids=_IDS)
def test_every_script_runs_and_does_what_the_gate_means(operation, reference, tmp_path):
    qc, counts = _run(_script(_circuit(operation, Measurement(3, 3)), tmp_path, shots=8))
    assert sum(counts.values()) == 8
    if reference is not None:
        import qiskit
        from qiskit.quantum_info import Operator

        # The saves of a display and the measurements have no matrix
        gates = qiskit.QuantumCircuit(4)
        for item in qc.data:
            if item.operation.name not in ("measure", "save_statevector"):
                gates.append(item.operation, [qc.find_bit(qubit).index for qubit in item.qubits])
        expected = qiskit.QuantumCircuit(4)
        reference(expected)
        assert Operator(gates) == Operator(expected)


def test_a_sqrt_swap_applied_twice_is_a_swap(tmp_path):
    qc, _ = _run(_script(_circuit(PauliXGate(0), SqrtSwapGate(0, 1), SqrtSwapGate(0, 1), Measurement(1, 0)), tmp_path))
    assert "power" in (tmp_path / "qiskit_circuit.py").read_text(encoding="utf-8")
    _, counts = _run((tmp_path / "qiskit_circuit.py").read_text(encoding="utf-8"))
    assert set(counts) == {"0001"}


def test_the_controlled_gates_are_their_gate_with_a_control(tmp_path):
    text = _script(_circuit(CNOT(2, 0), CPhaseGate(1, 3, 0.7), RXXGate(0, 1, 0.2)), tmp_path)
    assert "qc.append(XGate().control(1, ctrl_state='1'), [q[2], q[0]])" in text
    assert "qc.append(PhaseGate(0.7).control(1, ctrl_state='1'), [q[1], q[3]])" in text
    assert "qc.append(RXXGate(0.2), [q[0], q[1]])" in text


@pytest.mark.parametrize("operation, message", [
    (RZZGate(0, 1), "RZZGate on qubits .* has no angle: set its theta"),
    (InputGate("InputA", [0], value="high"), "the value 'high' of InputA is not a whole number"),
    (HadamardGate(4), "an operation uses qubit 4, and the circuit has qubits 0 to 3"),
    (Measurement(0, 4), "uses classical bit 4, and the circuit has classical bits 0 to 3"),
    # A function has the qubits of its target_qubits, numbered from 0.
    (FunctionGate("fn", [0], gates=[HadamardGate(1)]), "uses qubit 1, and the function 'fn' has qubits 0 to 0"),
    (FunctionGate("fn", [2, 3], gates=[PauliXGate(0, [2])]), "uses qubit 2, and the function 'fn' has qubits 0 to 1"),
    (FunctionGate("fn", [0, 1], gates=[ArithmeticGate("Add", [0, 1], input_qubits=[2, 3])]),
     "uses qubit 2, and the function 'fn' has qubits 0 to 1"),
    (FunctionGate("out", [0, 1], gates=[FunctionGate("fn", [1], gates=[CNOT(0, 1)])]),
     "uses qubit 1, and the function 'fn' has qubits 0 to 0"),
    (FunctionGate("fn", [0], definition=GateDefinition("fn", _nested()), control_qubits=[2]),
     "uses qubit 1, and the function 'fn' has qubits 0 to 0"),
])
def test_what_qiskit_cannot_run_is_refused_and_nothing_is_written(operation, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        QiskitGenerator(_circuit(operation), output_dir=str(tmp_path)).generate()
    assert not (tmp_path / "qiskit_circuit.py").exists()


@pytest.mark.parametrize("operation, message", [
    (ComparisonGate("LessThan", [0], [1]), "ComparisonGate 'LessThan' does nothing in the script"),
    (CustomGate("custom", [0]), "CustomGate 'custom' does nothing in the script"),
    (PrimitiveGate("W", [0]), "PrimitiveGate 'W' does nothing in the script"),
    (ParametricGate("other", [0], 0.7), "ParametricGate 'other' does nothing in the script"),
    (ScalarGate("k"), "ScalarGate 'k' does nothing in the script"),
    (PostSelection(0, 1), "PostSelection 'PostSelect_1' does nothing in the script"),
    (FunctionGate("fn", [0], gates=[Measurement(0)]), "Measurement 'Measure_Z' does nothing in the script"),
    (FunctionGate("fn", [0], gates=[PrimitiveGate("W", [0])], control_qubits=[1]), "PrimitiveGate 'W' does nothing"),
])
def test_what_the_script_does_not_do_is_said(operation, message, tmp_path, caplog):
    _script(_circuit(operation), tmp_path)
    assert message in caplog.text


_BELL = (HadamardGate(0), PauliXGate(2, control_qubits=[0]), Measurement(0, 0), Measurement(2, 1))


@pytest.mark.parametrize("qregs, cregs, lines", [
    ([("qr", 3)], [("cr", 2)], ["qr = QuantumRegister(3, 'qr')", "[qr[0], qr[2]]", "qc.measure(qr[2], cr[1])"]),
    # numbered across the registers: qubit 2 is the first of the second one
    ([("q", 2), ("anc", 1)], [("c", 1), ("d", 1)], ["[q[0], anc[0]]", "qc.measure(anc[0], d[0])"]),
    ([("qc", 3)], [("np", 2)], ["qc_ = QuantumRegister(3, 'qc')", "qc = QuantumCircuit(qc_, np_)", "[qc_[0], qc_[2]]"]),
    ([("in", 3)], [("in_", 2)], ["in_ = QuantumRegister(3, 'in')", "in__ = ClassicalRegister(2, 'in_')"]),
    ([("c", 3)], [], ["c = QuantumRegister(3, 'c')", "c_ = ClassicalRegister(3, 'c_')", "qc.measure(c[2], c_[1])"]),
])
def test_the_operations_use_the_registers_of_the_circuit(qregs, cregs, lines, tmp_path):
    text = _script(_circuit(*_BELL, qregs=qregs, cregs=cregs), tmp_path)
    for line in lines:
        assert line in text
    _, counts = _run(text)
    assert {(bits.replace(" ", "")[-2:]) for bits in counts} == {"00", "11"}


def test_two_registers_of_one_name_are_refused(tmp_path):
    with pytest.raises(ValueError, match="two registers of the circuit are called 'q'"):
        _script(_circuit(qregs=[("q", 1)], cregs=[("q", 1)]), tmp_path)


def test_two_displays_are_two_results(tmp_path):
    text = _script(_circuit(DisplayOperation("Bloch", [0]), DisplayOperation("Bloch", [1]), Measurement(0, 0)), tmp_path)
    assert "qc.save_statevector()" in text and "qc.save_statevector(label='display_1')" in text
    assert _run(text)[1]


def test_the_description_of_an_operation_is_a_comment_above_it(tmp_path):
    """The editor's converter describes what a gate has lost."""
    operations = [RXGate(0, 0.0), DisplayOperation("Bloch", [0]), DisplayOperation("Bloch", [1]), Measurement(0, 0)]
    for operation in operations[:3]:
        operation.metadata = Metadata(description="the angle\nqc.x(0)")
    text = _script(_circuit(*operations), tmp_path)
    assert text.count("\n# the angle qc.x(0)\nqc.") == 3
    assert "qc.save_statevector()" in text and "qc.save_statevector(label='display_2')" in text
    assert set(_run(text)[1]) == {"0000"}


def test_a_function_gate_has_the_same_script_every_time(tmp_path):
    texts = [_script(_circuit(FunctionGate("fn", [0, 1], gates=_nested().operations)), tmp_path / str(n)) for n in range(2)]
    assert texts[0] == texts[1]


def test_the_ibm_script_counts_over_the_registers_of_the_circuit(tmp_path):
    """It read ``data.meas``, a register that only ``measure_all`` makes."""
    text = _script(_circuit(*_BELL, cregs=[("a", 1), ("b", 1)]), tmp_path, backend_type="ibm_quantum")
    assert "counts = result[0].join_data().get_counts()" in text
    primitives = pytest.importorskip("qiskit.primitives")
    code = text[:text.index("# Execution")].replace("from qiskit_ibm_runtime", "# from qiskit_ibm_runtime")
    namespace = {}
    exec(compile(code, "qiskit_circuit.py", "exec"), namespace)
    namespace["result"] = primitives.StatevectorSampler().run([namespace["qc"]], shots=20).result()
    exec("counts = result[0].join_data().get_counts()", namespace)
    assert set(namespace["counts"]) <= {"00", "11"} and sum(namespace["counts"].values()) == 20


@pytest.mark.parametrize("backend_type", ["aer_simulator", "fake_backend"])
def test_a_circuit_without_a_measurement_runs_to_its_end(backend_type, tmp_path, capsys):
    """Every example of the editor without one, such as its Bell state, ended in "No counts for experiment"."""
    if backend_type == "fake_backend":
        pytest.importorskip("qiskit_ibm_runtime")
    _, counts = _run(_script(_circuit(HadamardGate(0), CNOT(0, 1), qregs=[("q", 2)], cregs=[]), tmp_path,
                             backend_type=backend_type))
    assert sum(counts.values()) == 1024
    assert counts["00"] + counts["11"] > 900  # all of them without noise
    drawing, said = capsys.readouterr().out.split("The circuit has no measurement: all its qubits are measured")
    assert "┤ H ├" in drawing and "┤M├" not in drawing
    assert "Counts:" in said


@pytest.mark.parametrize("measured", [True, False])
@pytest.mark.parametrize("display", ["Bloch", "State", "Density", "Probability"])
@pytest.mark.parametrize("backend_type", ["aer_simulator", "fake_backend"])
def test_a_circuit_with_a_display_runs_to_its_counts(backend_type, display, measured, tmp_path):
    """The fake backend stopped with a TranspilerError: it has no save_statevector and the like."""
    if backend_type == "fake_backend":
        pytest.importorskip("qiskit_ibm_runtime")
    operations = [HadamardGate(0), DisplayOperation(display, [0]), DisplayOperation(display, [1])]
    circuit = _circuit(*operations, *([Measurement(0, 0)] if measured else []), qregs=[("q", 2)], cregs=[])
    _, counts = _run(_script(circuit, tmp_path, backend_type=backend_type))
    assert sum(counts.values()) == 1024


@pytest.mark.parametrize("options", [
    {"backend_type": "fake_backend"}, {"backend_type": "ibm_quantum"}, {"provider": "quobly"},
    {"provider": "quobly", "backend_type": "fake_backend"},
], ids=str)
def test_a_display_is_left_out_where_no_state_can_be_saved(options, tmp_path, caplog):
    circuit = _circuit(HadamardGate(0), DisplayOperation("Bloch", [0]), DisplayOperation("Bloch", [1]))
    text = _script(circuit, tmp_path, **options)
    assert "qc.save_" not in text and text.count("\n# Not saved on this backend: Bloch\n") == 2
    assert "DisplayOperation 'Bloch' does nothing in the script: only aer_simulator saves" in caplog.text


@pytest.mark.parametrize("cregs", [[("c", 2)], [("c", 1)], [("c", 3), ("meas", 2)]], ids=str)
@pytest.mark.parametrize("backend_type", ["aer_simulator", "fake_backend"])
def test_an_unused_classical_register_is_no_group_in_the_counts(backend_type, cregs, tmp_path, capsys):
    """The counts were {'11 00': 512, '00 00': 512}: the second group is the register nothing was measured into."""
    if backend_type == "fake_backend":
        pytest.importorskip("qiskit_ibm_runtime")
    circuit = _circuit(HadamardGate(0), CNOT(0, 1), qregs=[("q", 1), ("r", 1)], cregs=cregs)
    _, counts = _run(_script(circuit, tmp_path, backend_type=backend_type))
    assert {"00", "11"} <= set(counts) <= {"00", "01", "10", "11"}
    assert "c: " in capsys.readouterr().out.split("The circuit has no measurement")[0]  # it is still drawn


@pytest.mark.parametrize("cregs", [[], [("c", 2)]], ids=str)
@pytest.mark.parametrize("options", [
    {}, {"backend_type": "fake_backend"}, {"backend_type": "ibm_quantum"}, {"provider": "quobly"}], ids=str)
def test_a_circuit_without_qubits_ends_with_a_sentence(options, cregs, tmp_path, capsys):
    """It ended in the traceback "No counts for experiment"."""
    pytest.importorskip("qiskit_aer")
    text = _script(_circuit(ScalarGate("i"), qregs=[], cregs=cregs), tmp_path, **options)
    # The packages of the other backends are only imported
    namespace = {}
    exec("\n".join(line for line in text.split("\n") if not line.startswith(("from quobly", "from qiskit_ibm"))), namespace)
    assert "counts" not in namespace
    assert capsys.readouterr().out.endswith("The circuit has no gate on a qubit, so there is nothing to run.\n")


def test_a_circuit_with_a_measurement_is_measured_only_there(tmp_path):
    text = _script(_circuit(HadamardGate(0), CNOT(0, 1), Measurement(1, 0), qregs=[("q", 2)], cregs=[("c", 1)]), tmp_path)
    assert "measure_all" not in text and "has no measurement" not in text
    assert set(_run(text)[1]) == {"0", "1"}


def test_a_circuit_starts_in_the_states_of_the_model(tmp_path):
    circuit = _circuit(qregs=[("q", 7)], cregs=[])
    circuit.initial_states = ["|1⟩", "|+⟩", "|−⟩", "|i⟩", "|−i⟩", "|0⟩"]
    text = _script(circuit, tmp_path)
    prepared = text.split("# Start states\n")[1].split("\n\n")[0].splitlines()
    assert prepared == ["qc.x(q[0])", "qc.h(q[1])", "qc.x(q[2])", "qc.h(q[2])",
                        "qc.h(q[3])", "qc.s(q[3])", "qc.h(q[4])", "qc.sdg(q[4])"]
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector

    qc = qiskit.QuantumCircuit(7)
    exec("\n".join(prepared), {"qc": qc, "q": range(7)})
    assert Statevector(qc).equiv(Statevector.from_label("00lr-+1"))


def test_a_circuit_without_start_states_has_no_lines_for_them(tmp_path):
    assert "# Start states" not in _script(_circuit(HadamardGate(0)), tmp_path)


@pytest.mark.parametrize("qubits, device", [(5, "FakeManilaV2"), (6, "FakeSherbrooke")])
def test_the_noisy_simulation_uses_a_device_with_enough_qubits(qubits, device, tmp_path):
    """It always used a device of 5 qubits, which refuses a larger circuit."""
    circuit = _circuit(HadamardGate(0), *(CNOT(0, i) for i in range(1, qubits)), qregs=[("q", qubits)], cregs=[])
    text = _script(circuit, tmp_path, backend_type="fake_backend")
    assert f"import {device}\n" in text and f"fake_backend = {device}()" in text


def test_a_circuit_of_six_qubits_runs_with_noise(tmp_path):
    pytest.importorskip("qiskit_ibm_runtime")
    circuit = _circuit(HadamardGate(0), *(CNOT(0, i) for i in range(1, 6)), qregs=[("q", 6)], cregs=[])
    _, counts = _run(_script(circuit, tmp_path, backend_type="fake_backend"))
    assert sum(counts.values()) == 1024
