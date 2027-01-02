"""
Quantum Model Builder: Generates Python code for BESSER QuantumCircuit models.
"""

import itertools

from besser.utilities.buml_code_builder.common import _comment_safe, _escape_python_string, buml_header, safe_var_name
from besser.BUML.metamodel.quantum.quantum import (
    QuantumCircuit, HadamardGate, PauliXGate, PauliYGate, PauliZGate,
    SGate, TGate, SwapGate, RXGate, RYGate, RZGate, PhaseGate,
    ControlState, Measurement, InputGate, QFTGate, PhaseGradientGate,
    ArithmeticGate, ModularArithmeticGate, ComparisonGate, CustomGate,
    DisplayOperation, TimeDependentGate, SpacerGate, PostSelection,
    PrimitiveGate, ParametricGate, OrderGate, ScalarGate, FunctionGate,
    PhaseGateZ, IdentityGate, CNOT, CXGate, CYGate, CZGate, CHGate, CPhaseGate, CRXGate, CRYGate, CRZGate,
    RXXGate, RYYGate, RZZGate, RZXGate, BellGate, iSwapGate, SqrtSwapGate
)

# Gates whose constructor takes their control qubit
_CONTROLLED_GATES = (CNOT, CXGate, CYGate, CZGate, CHGate)
_CONTROLLED_ROTATIONS = (CPhaseGate, CRXGate, CRYGate, CRZGate)


def quantum_model_to_code(model: QuantumCircuit, file_path: str, model_var_name: str = "qc"):
    """
    Generates Python code for a QuantumCircuit model.

    Args:
        model (QuantumCircuit): The quantum circuit model.
        file_path (str): The path to save the generated code.
        model_var_name (str, optional): Name of the QuantumCircuit variable in the generated code.
            Defaults to "qc".
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(buml_header())
        # Imports
        f.write("from besser.BUML.metamodel.quantum.quantum import (\n")
        f.write("    QuantumCircuit, QuantumRegister, ClassicalRegister,\n")
        f.write("    HadamardGate, PauliXGate, PauliYGate, PauliZGate,\n")
        f.write("    SGate, TGate, SwapGate, RXGate, RYGate, RZGate, PhaseGate,\n")
        f.write("    ControlState, Measurement, InputGate, QFTGate, PhaseGradientGate,\n")
        f.write("    ArithmeticGate, ModularArithmeticGate, ComparisonGate, CustomGate,\n")
        f.write("    DisplayOperation, TimeDependentGate, SpacerGate, PostSelection,\n")
        f.write("    PrimitiveGate, ParametricGate, OrderGate, ScalarGate, FunctionGate,\n")
        f.write("    GateDefinition, PhaseGateZ, IdentityGate, CNOT, CXGate, CYGate, CZGate, CHGate,\n")
        f.write("    CPhaseGate, CRXGate, CRYGate, CRZGate, RXXGate, RYYGate, RZZGate, RZXGate,\n")
        f.write("    BellGate, iSwapGate, SqrtSwapGate\n")
        f.write(")\n\n")

        # Gate variables are numbered in writing order, so the same model gives the same code.
        _write_circuit(f, model, model_var_name, itertools.count(1))

def _write_circuit(f, model: QuantumCircuit, var_name: str, numbers):
    """Helper to write a circuit definition; ``numbers`` numbers its gate variables."""
    f.write(f"# Quantum Circuit: {_comment_safe(model.name)}\n")
    total_qubits = sum(reg.size for reg in model.qregs)
    f.write(f"{var_name} = QuantumCircuit(name='{_escape_python_string(model.name)}', qubits={total_qubits})\n")
    if model.initial_states:
        states = ", ".join(f"'{_escape_python_string(state)}'" for state in model.initial_states)
        f.write(f"{var_name}.initial_states = [{states}]\n")
    f.write("\n")

    # Add classical registers if any
    if model.cregs:
        for creg in model.cregs:
            f.write(f"{var_name}.add_creg(ClassicalRegister('{_escape_python_string(creg.name)}', {creg.size}))\n")
        f.write("\n")

    # Operations
    for op in model.operations:
        _write_operation(f, op, numbers, var_name)

    f.write("\n")

def _write_operation(f, op, numbers, qc_var="qc", target_list=None):
    """
    Helper to write a single operation.

    Args:
        f: File handle
        op: The operation object
        numbers: The iterator that numbers the file's gate variables
        qc_var: Name of the QuantumCircuit variable to add to (if target_list is None)
        target_list: Name of the list variable to append to (if not None)

    Raises:
        ValueError: When the operation is of a type that has no code here.
    """

    # Generate a unique variable name for this gate instance
    number = next(numbers)
    gate_var = f"gate_{type(op).__name__}_{number}"
    if op.metadata and op.metadata.description:
        f.write(f"# {_comment_safe(op.metadata.description)}\n")

    # === Specific Gate Classes (check these first as they're subclasses) ===
    if isinstance(op, HadamardGate):
        f.write(f"{gate_var} = HadamardGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, PauliXGate):
        f.write(f"{gate_var} = PauliXGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, PauliYGate):
        f.write(f"{gate_var} = PauliYGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, PauliZGate):
        f.write(f"{gate_var} = PauliZGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, SGate):
        f.write(f"{gate_var} = SGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, TGate):
        f.write(f"{gate_var} = TGate(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, SwapGate):
        f.write(f"{gate_var} = SwapGate(qubit1={op.target_qubits[0]}, qubit2={op.target_qubits[1]})\n")

    elif isinstance(op, (PhaseGateZ, IdentityGate)):
        f.write(f"{gate_var} = {type(op).__name__}(target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, (BellGate, iSwapGate, SqrtSwapGate)):
        f.write(f"{gate_var} = {type(op).__name__}(qubit1={op.target_qubits[0]}, qubit2={op.target_qubits[1]})\n")
    elif isinstance(op, (RXXGate, RYYGate, RZZGate, RZXGate)):
        f.write(f"{gate_var} = {type(op).__name__}(qubit1={op.target_qubits[0]}, qubit2={op.target_qubits[1]}, theta={op.theta})\n")
    elif isinstance(op, _CONTROLLED_GATES):
        f.write(f"{gate_var} = {type(op).__name__}(control_qubit={op.control_qubits[0]}, target_qubit={op.target_qubits[0]})\n")
    elif isinstance(op, _CONTROLLED_ROTATIONS):
        f.write(f"{gate_var} = {type(op).__name__}(control_qubit={op.control_qubits[0]}, target_qubit={op.target_qubits[0]}, theta={op.theta})\n")

    # === Parametric Gates (specific subclasses first) ===
    elif isinstance(op, RXGate):
        f.write(f"{gate_var} = RXGate(target_qubit={op.target_qubits[0]}, theta={op.theta})\n")
    elif isinstance(op, RYGate):
        f.write(f"{gate_var} = RYGate(target_qubit={op.target_qubits[0]}, theta={op.theta})\n")
    elif isinstance(op, RZGate):
        f.write(f"{gate_var} = RZGate(target_qubit={op.target_qubits[0]}, theta={op.theta})\n")
    elif isinstance(op, PhaseGate):
        f.write(f"{gate_var} = PhaseGate(target_qubit={op.target_qubits[0]}, angle={op.parameter})\n")
    elif isinstance(op, ParametricGate):
        f.write(f"{gate_var} = ParametricGate(type_name='{_escape_python_string(op.type_name)}', target_qubits={op.target_qubits}, parameter={op.parameter})\n")

    # === Frequency Gates ===
    elif isinstance(op, QFTGate):
        f.write(f"{gate_var} = QFTGate(target_qubits={op.target_qubits}, inverse={op.inverse})\n")
    elif isinstance(op, PhaseGradientGate):
        f.write(f"{gate_var} = PhaseGradientGate(target_qubits={op.target_qubits}, inverse={op.inverse})\n")

    # === Arithmetic Gates ===
    elif isinstance(op, ModularArithmeticGate):
        input_qubits_str = f", input_qubits={op.input_qubits}" if op.input_qubits else ""
        f.write(f"{gate_var} = ModularArithmeticGate(operation='{_escape_python_string(op.operation_type)}', target_qubits={op.target_qubits}, modulo={op.modulo}{input_qubits_str})\n")
    elif isinstance(op, ArithmeticGate):
        input_qubits_str = f", input_qubits={op.input_qubits}" if op.input_qubits else ""
        f.write(f"{gate_var} = ArithmeticGate(operation_type='{_escape_python_string(op.operation_type)}', target_qubits={op.target_qubits}{input_qubits_str})\n")
    elif isinstance(op, ComparisonGate):
        input_qubits_str = f", input_qubits={op.input_qubits}" if op.input_qubits else ""
        f.write(f"{gate_var} = ComparisonGate(operation='{_escape_python_string(op.operation)}', target_qubits={op.target_qubits}{input_qubits_str})\n")

    # === Order Gates ===
    elif isinstance(op, OrderGate):
        f.write(f"{gate_var} = OrderGate(order_type='{_escape_python_string(op.order_type)}', target_qubits={op.target_qubits})\n")

    # === Scalar Gates ===
    elif isinstance(op, ScalarGate):
        f.write(f"{gate_var} = ScalarGate(scalar_type='{_escape_python_string(op.scalar_type)}')\n")

    # === Time-Dependent Gates ===
    elif isinstance(op, TimeDependentGate):
        f.write(f"{gate_var} = TimeDependentGate(type_name='{_escape_python_string(op.type_name)}', target_qubits={op.target_qubits}, parameter_expr='{_escape_python_string(op.parameter_expr)}')\n")

    # === Spacer Gate ===
    elif isinstance(op, SpacerGate):
        f.write(f"{gate_var} = SpacerGate(target_qubits={op.target_qubits})\n")

    # === Measurement ===
    elif isinstance(op, Measurement):
        f.write(f"{gate_var} = Measurement(target_qubit={op.target_qubits[0]}, output_bit={op.output_bit}, basis='{_escape_python_string(op.basis)}')\n")

    # === Post-Selection ===
    elif isinstance(op, PostSelection):
        f.write(f"{gate_var} = PostSelection(target_qubit={op.target_qubits[0]}, value={op.value}, basis='{_escape_python_string(op.basis)}')\n")

    # === Display Operations ===
    elif isinstance(op, DisplayOperation):
        f.write(f"{gate_var} = DisplayOperation(display_type='{_escape_python_string(op.display_type)}', target_qubits={op.target_qubits})\n")

    # === Input Gates ===
    elif isinstance(op, InputGate):
        value_str = f", value={op.value!r}" if op.value is not None else ""
        f.write(f"{gate_var} = InputGate(input_type='{_escape_python_string(op.input_type)}', target_qubits={op.target_qubits}{value_str})\n")

    # === Custom/User-Defined Gates ===
    elif isinstance(op, (CustomGate, FunctionGate)):
        # Handle nested circuit definition
        # Gate names may hold ``^`` or ``(`` (the editor allows them).
        name_part = safe_var_name(op.name)
        if op.definition and op.definition.circuit:
            # Generate nested circuit code
            nested_qc_var = f"qc_{name_part}_{number}"
            _write_circuit(f, op.definition.circuit, nested_qc_var, numbers)

            # Create GateDefinition
            def_var = f"def_{name_part}_{number}"
            f.write(f"{def_var} = GateDefinition(name='{_escape_python_string(op.name)}', circuit={nested_qc_var})\n")

            f.write(f"{gate_var} = {type(op).__name__}(name='{_escape_python_string(op.name)}', target_qubits={op.target_qubits}, definition={def_var})\n")

        elif op.gates:
            # Handle explicit gates list
            gates_list_var = f"gates_{name_part}_{number}"
            f.write(f"{gates_list_var} = []\n")

            # Recursively write each gate in the list
            for g in op.gates:
                _write_operation(f, g, numbers, qc_var=None, target_list=gates_list_var)

            f.write(f"{gate_var} = {type(op).__name__}(name='{_escape_python_string(op.name)}', target_qubits={op.target_qubits}, gates={gates_list_var})\n")
        else:
            f.write(f"{gate_var} = {type(op).__name__}(name='{_escape_python_string(op.name)}', target_qubits={op.target_qubits})\n")

    # === Generic PrimitiveGate (fallback) ===
    elif isinstance(op, PrimitiveGate):
        f.write(f"{gate_var} = PrimitiveGate(type_name='{_escape_python_string(op.type_name)}', target_qubits={op.target_qubits})\n")

    else:
        raise ValueError(f"No B-UML code for a quantum operation of type {type(op).__name__}.")

    # Add controls (for gates that support them)
    if hasattr(op, 'control_qubits') and op.control_qubits:
        # The constructor set the first control of a CXGate and the like, as a full control
        in_constructor = isinstance(op, _CONTROLLED_GATES + _CONTROLLED_ROTATIONS)
        if in_constructor and op.control_states[:1] == [ControlState.ANTI_CONTROL]:
            f.write(f"{gate_var}.control_states[0] = ControlState.ANTI_CONTROL\n")
        for i, control_qubit in enumerate(op.control_qubits):
            if in_constructor and i == 0:
                continue
            state = op.control_states[i] if op.control_states and i < len(op.control_states) else ControlState.CONTROL
            state_str = "ControlState.CONTROL" if state == ControlState.CONTROL else "ControlState.ANTI_CONTROL"
            f.write(f"{gate_var}.control_qubits.append({control_qubit})\n")
            f.write(f"{gate_var}.control_states.append({state_str})\n")

    if target_list:
        f.write(f"{target_list}.append({gate_var})\n")
    else:
        f.write(f"{qc_var}.add_operation({gate_var})\n\n")
