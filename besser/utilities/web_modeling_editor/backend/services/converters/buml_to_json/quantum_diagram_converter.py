"""
Quantum diagram conversion from BUML to JSON format.
"""

import logging
import math
from typing import Dict, Any

from besser.BUML.metamodel.quantum.quantum import (
    QuantumCircuit, QuantumOperation, PrimitiveGate, ParametricGate,
    ArithmeticGate, ModularArithmeticGate, ComparisonGate, QFTGate,
    PhaseGradientGate, DisplayOperation, Measurement, PostSelection,
    InputGate, OrderGate, ScalarGate, CustomGate, TimeDependentGate,
    SpacerGate, HadamardGate, PauliXGate, PauliYGate, PauliZGate,
    SwapGate, SGate, TGate, RXGate, RYGate, RZGate, PhaseGate,
    ControlState, RXXGate, RZZGate, RZXGate, RYYGate, BellGate, iSwapGate, SqrtSwapGate,
    CXGate, CYGate, CZGate, CHGate, CRXGate, CRYGate, CRZGate, CPhaseGate,
    FunctionGate, CNOT, IdentityGate,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.quantum_symbols import (
    EDITOR_GATES, editor_gate_type, editor_symbol, rotation_symbol,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

logger = logging.getLogger(__name__)

# Gates with an angle of their own.
_ROTATIONS = (RXGate, RYGate, RZGate, PhaseGate, CRXGate, CRYGate, CRZGate, CPhaseGate,
              RXXGate, RYYGate, RZZGate, RZXGate)

# Gates written as one cell on each of their wires.
_ONE_CELL_PER_WIRE = (RXXGate, RYYGate, RZZGate, RZXGate, BellGate, iSwapGate, SqrtSwapGate)

# Operations that are the same whatever the order of their wires.
_ANY_WIRE_ORDER = (SwapGate, RXXGate, RYYGate, RZZGate, iSwapGate, SqrtSwapGate, SpacerGate, DisplayOperation)


def quantum_circuit_to_json(circuit: QuantumCircuit) -> dict:
    """
    Convert a BUML QuantumCircuit to JSON format matching the frontend structure.

    Args:
        circuit: The QuantumCircuit model to convert.

    Returns:
        A dictionary in the Quirk-compatible JSON format.
    """
    cols = []

    # Get total number of qubits
    num_qubits = sum(qreg.size for qreg in circuit.qregs) if circuit.qregs else 0

    # Get total number of classical bits
    num_clbits = sum(creg.size for creg in circuit.cregs) if circuit.cregs else 0

    # Group operations by column (we'll need to infer columns from operation order)
    # For simplicity, each operation gets its own column unless it shares qubits with controls

    gate_metadata = {}

    for op in circuit.operations:
        col = _operation_to_column(op, num_qubits, gate_metadata, len(cols))
        if col:
            cols.append(col)

    return {
        "title": circuit.name,
        "model": {
            "cols": cols,
            "gateMetadata": gate_metadata,
            "qubitCount": num_qubits,
            "classicalBitCount": num_clbits
        }
    }


def _operation_to_column(op: QuantumOperation, num_qubits: int, gate_metadata: dict, col_index: int) -> list:
    """
    Convert a single operation to a column array.

    Args:
        op: The quantum operation to convert.
        num_qubits: Total number of qubits in the circuit.
        gate_metadata: The circuit's gate metadata, which gets the gate's height and nested circuit.
        col_index: The number of the column.

    Returns:
        A list representing a column in the circuit.

    Raises:
        ConversionError: When a column cannot hold the operation.
    """
    # Initialize column with identity (1) for all qubits
    col = [1] * num_qubits

    # Get the gate symbol
    symbol = editor_symbol(_get_gate_symbol(op))
    gate_type = editor_gate_type(symbol)
    if isinstance(op, _ROTATIONS):
        symbol = rotation_symbol(symbol, _angle(op))

    # Place controls
    for i, ctrl_qubit in enumerate(op.control_qubits):
        if ctrl_qubit < num_qubits:
            ctrl_state = op.control_states[i] if i < len(op.control_states) else ControlState.CONTROL
            if ctrl_state == ControlState.CONTROL:
                col[ctrl_qubit] = "•"  # Filled circle for control
            else:
                col[ctrl_qubit] = "◦"  # Empty circle for anti-control

    targets = sorted(op.target_qubits)
    if isinstance(op, ScalarGate):
        # A global phase is on no wire: the editor draws it on any free one
        targets = [col.index(1)] if 1 in col else []
    if not targets or targets[-1] >= num_qubits:
        raise ConversionError(f"The quantum editor has no wire for the gate {op.name}.")
    if not isinstance(op, (ScalarGate, *_ANY_WIRE_ORDER)) and targets != op.target_qubits:
        raise ConversionError(
            f"The quantum editor draws a gate from its first wire down; {op.name} is on {op.target_qubits}.")

    if isinstance(op, _ONE_CELL_PER_WIRE):
        for target in targets:
            col[target] = symbol
        return col

    # Any other gate is one cell at its first wire, with its height in the metadata
    first = targets[0]
    height = targets[-1] - first + 1
    if not isinstance(op, SwapGate) and len(targets) != height:
        raise ConversionError(
            f"The quantum editor draws a gate on adjacent wires; {op.name} is on {op.target_qubits}.")
    metadata = {"type": gate_type, "height": height}

    if isinstance(op, (CustomGate, FunctionGate)):
        symbol = f"__FUNC__{op.name}"
        metadata = {"label": op.name, "type": "FUNCTION", "isFunctionGate": True, "height": height}
        circuit = op.definition.circuit if op.definition else None
        if circuit is None and op.gates:
            nested_qubits = [qubit for gate in op.gates for qubit in gate.target_qubits + gate.control_qubits]
            circuit = QuantumCircuit(op.name, qubits=max([height, *(qubit + 1 for qubit in nested_qubits)]))
            circuit.operations.extend(op.gates)
        if circuit:
            metadata["nestedCircuit"] = quantum_circuit_to_json(circuit)["model"]

    col[first] = symbol
    # Without a stored height a gate gets the one of the palette
    palette_height = EDITOR_GATES[gate_type][1] if gate_type in EDITOR_GATES else 1
    if height > 1 or height != palette_height or "isFunctionGate" in metadata:
        gate_metadata[f"{col_index}_{first}"] = metadata

    return col


def _angle(op: QuantumOperation) -> float:
    """The angle of a rotation; 0 when it has none, as RZZGate allows."""
    angle = op.parameter if isinstance(op, PhaseGate) else op.theta
    if angle is not None and not (isinstance(angle, (int, float)) and math.isfinite(angle)):
        logger.warning("The angle %r of the gate %s is left out: the quantum editor needs a number.", angle, op.name)
        return 0.0
    return angle or 0.0


def _get_gate_symbol(op: QuantumOperation) -> str:
    """
    Get the editor's gate type for a quantum operation, or the symbol of one that the editor has no gate for.

    Args:
        op: The quantum operation.

    Returns:
        The gate type or symbol string.
    """
    # === Primitive Gates ===
    if isinstance(op, HadamardGate):
        return "H"
    if isinstance(op, PauliXGate):
        return "X"
    if isinstance(op, PauliYGate):
        return "Y"
    if isinstance(op, PauliZGate):
        return "Z"
    if isinstance(op, SGate):
        return "S"
    if isinstance(op, TGate):
        return "T"
    if isinstance(op, SwapGate):
        return "Swap"
    if isinstance(op, SqrtSwapGate):
        return "SqrtSwap"
    if isinstance(op, iSwapGate):
        return "iSwap"
    if isinstance(op, BellGate):
        return "Bell"

    # === Controlled Gates (Map to base symbol) ===
    # A CNOT is an X with a control, as the editor draws it (• and X); "CNOT" would read back as a custom gate.
    if isinstance(op, (CXGate, CNOT)):
        return "X"
    if isinstance(op, CYGate):
        return "Y"
    if isinstance(op, CZGate):
        return "Z"
    if isinstance(op, CHGate):
        return "H"
    if isinstance(op, CRXGate):
        return "Rx"
    if isinstance(op, CRYGate):
        return "Ry"
    if isinstance(op, CRZGate):
        return "Rz"
    if isinstance(op, CPhaseGate):
        return "Phase"

    # === Parametric Gates ===
    if isinstance(op, RXGate):
        return "Rx"
    if isinstance(op, RYGate):
        return "Ry"
    if isinstance(op, RZGate):
        return "Rz"
    if isinstance(op, PhaseGate):
        return "Phase"
    if isinstance(op, RXXGate):
        return "RXX"
    if isinstance(op, RZZGate):
        return "RZZ"
    if isinstance(op, RZXGate):
        return "RZX"
    if isinstance(op, RYYGate):
        return "RYY"

    if isinstance(op, ParametricGate):
        type_name = op.type_name
        # Quarter turns
        if type_name == 'S_DAG':
            return "S_DAG"
        if type_name == 'V':
            return "V"
        if type_name == 'V_DAG':
            return "V_DAG"
        if type_name in ('SQRT_Y', 'Y^1/2'):
            return "SQRT_Y"
        if type_name in ('SQRT_Y_DAG', 'Y^-1/2'):
            return "SQRT_Y_DAG"
        # Eighth turns
        if type_name == 'T_DAG':
            return "T_DAG"
        if type_name in ('X^1_4', 'X^1/4', 'SQRT_SQRT_X'):
            return "SQRT_SQRT_X"
        if type_name in ('X^_1_4', 'X^-1/4', 'SQRT_SQRT_X_DAG'):
            return "SQRT_SQRT_X_DAG"
        if type_name in ('Y^1_4', 'Y^1/4', 'SQRT_SQRT_Y'):
            return "SQRT_SQRT_Y"
        if type_name in ('Y^_1_4', 'Y^-1/4', 'SQRT_SQRT_Y_DAG'):
            return "SQRT_SQRT_Y_DAG"
        logger.warning("The quantum editor has no gate %s: its angle %s is left out.", type_name, op.parameter)
        return type_name

    if isinstance(op, PrimitiveGate):
        return op.type_name

    # === Frequency Gates ===
    if isinstance(op, QFTGate):
        return "QFT_DAG" if op.inverse else "QFT"

    if isinstance(op, PhaseGradientGate):
        return "PHASE_GRADIENT_DAG" if op.inverse else "PHASE_GRADIENT"

    # === Modular Arithmetic Gates ===
    if isinstance(op, ModularArithmeticGate):
        op_map = {
            'Increment': 'MOD_INC',
            'Decrement': 'MOD_DEC',
            'Add': 'MOD_ADD',
            'Subtract': 'MOD_SUB',
            'Multiply': 'MOD_MUL',
            'MultiplyInverse': 'MOD_INV_MUL',
            'MultiplyB': 'MOD_MUL_B',
            'MultiplyBInverse': 'MOD_MUL_B_INV',
        }
        return op_map.get(op.operation_type, f"MOD_{op.operation_type}")

    # === Arithmetic Gates ===
    if isinstance(op, ArithmeticGate):
        op_map = {
            'Increment': 'INC',
            'Decrement': 'DEC',
            'Add': 'ADD',
            'Subtract': 'SUB',
            'Multiply': 'MUL',
            'AddAB': 'ADD_AB',
            'SubtractAB': 'SUB_AB',
            'MultiplyInverse': 'MUL_INV',
            'CountOnes': 'COUNT_1S',
            'XOR': 'XOR',
        }
        return op_map.get(op.operation_type, op.operation_type)

    # === Comparison Gates ===
    if isinstance(op, ComparisonGate):
        op_map = {
            'LessThan': 'COMPARE',
            'GreaterThan': 'GREATER_THAN',
            'LessEqual': 'LESS_EQUAL',
            'GreaterEqual': 'GREATER_EQUAL',
            'Equal': 'EQUAL',
            'NotEqual': 'NOT_EQUAL',
            'ALessThan': 'COMPARE_A_LT',
            'AGreaterThan': 'COMPARE_A_GT',
            'AEqual': 'COMPARE_A_EQ',
        }
        return op_map.get(op.operation, op.operation)

    # === Order Gates ===
    if isinstance(op, OrderGate):
        op_map = {
            'Interleave': 'INTERLEAVE',
            'Deinterleave': 'DEINTERLEAVE',
            'Reverse': 'REVERSE_BITS',
            'RotateLeft': 'ROTATE_BITS_LEFT',
            'RotateRight': 'ROTATE_BITS_RIGHT',
            'CycleBits': 'CYCLE_BITS',
            'TimeShift': 'TIME_SHIFT',
            'TimeShiftInv': 'TIME_SHIFT_INV',
        }
        return op_map.get(op.order_type, op.order_type)

    # === Scalar Gates ===
    if isinstance(op, ScalarGate):
        op_map = {
            '1': 'ONE',
            '-1': 'MINUS_ONE',
            'i': 'PHASE_I',
            '-i': 'PHASE_MINUS_I',
            '√i': 'PHASE_SQRT_I',
            '√-i': 'PHASE_SQRT_MINUS_I',
            '-√i': 'PHASE_SQRT_MINUS_I',
        }
        return op_map.get(op.scalar_type, op.scalar_type)

    # === Time-Dependent Gates ===
    if isinstance(op, TimeDependentGate):
        type_map = {
            'Z^t': 'Z_POW_T',
            'Z^-t': 'Z_POW_NEG_T',
            'Y^t': 'Y_POW_T',
            'Y^-t': 'Y_POW_NEG_T',
            'X^t': 'X_POW_T',
            'X^-t': 'X_POW_NEG_T',
            'EXP_X': 'EXP_X',
            'EXP_Y': 'EXP_Y',
            'EXP_Z': 'EXP_Z',
            'Z_FUNC': 'Z_FUNC_T',
            'Y_FUNC': 'Y_FUNC_T',
            'X_FUNC': 'X_FUNC_T',
        }
        return type_map.get(op.type_name, op.type_name)

    # === Display Operations ===
    if isinstance(op, DisplayOperation):
        type_map = {
            'Bloch': 'Bloch',
            'Density': 'Density',
            'Amplitude': 'Amps',
            'Chance': 'Chance',
            'Sample': 'SAMPLE',
            'Detect': 'DETECT',
            'AxisSample': 'AXIS_SAMPLE',
        }
        return type_map.get(op.display_type, op.display_type)

    # === Measurement ===
    if isinstance(op, Measurement):
        if op.basis == 'X':
            return 'MEASURE_X'
        elif op.basis == 'Y':
            return 'MEASURE_Y'
        else:
            return 'Measure'

    # === Post-Selection ===
    if isinstance(op, PostSelection):
        if op.basis == 'Z':
            return 'POST_SELECT_ON' if op.value == 1 else 'POST_SELECT_OFF'
        elif op.basis == 'X':
            return 'POST_SELECT_X_ON' if op.value == 1 else 'POST_SELECT_X_OFF'
        elif op.basis == 'Y':
            return 'POST_SELECT_Y_ON' if op.value == 1 else 'POST_SELECT_Y_OFF'
        return f'POST_SELECT_{op.basis}_{op.value}'

    # === Input Gates ===
    if isinstance(op, InputGate):
        return op.input_type

    # === Spacer ===
    if isinstance(op, (SpacerGate, IdentityGate)):
        return 'SPACER'

    # === Custom Gate ===
    if isinstance(op, CustomGate):
        return op.name

    # === Fallback ===
    return op.name if hasattr(op, 'name') else 'Unknown'


def quantum_circuit_to_editor_json(circuit: QuantumCircuit) -> dict:
    """
    Convert a BUML QuantumCircuit to the editor JSON format (Quirk-compatible).

    This is the format expected by the web modeling editor's quantum canvas.
    It uses the Quirk cols format where each column is an array of gate symbols.

    Args:
        circuit: The QuantumCircuit model to convert.

    Returns:
        A dictionary in the Quirk-compatible format with version info.
    """
    # Get the basic Quirk format
    quirk_data = quantum_circuit_to_json(circuit)

    # Add editor metadata
    return {
        "version": "1.0.0",
        "title": circuit.name,
        "cols": quirk_data["model"]["cols"],
        "gateMetadata": quirk_data["model"].get("gateMetadata", {}),
        "qubitCount": quirk_data["model"]["qubitCount"],
        "classicalBitCount": quirk_data["model"]["classicalBitCount"],
        **({"initialStates": circuit.initial_states} if circuit.initial_states else {}),
        "gates": []  # Custom gates would go here
    }


def quantum_buml_to_json(content: str) -> Dict[str, Any]:
    """
    Convert quantum model Python code to the editor JSON format.

    Executes the BUML code, finds the QuantumCircuit instance, and converts
    it to JSON using quantum_circuit_to_editor_json.

    Args:
        content: Quantum model Python code as string

    Returns:
        Dictionary representing the quantum circuit diagram in JSON format

    Raises:
        ConversionError: When the editor cannot draw one of the circuit's gates.
        ValueError: When the code cannot be read.
    """
    import besser.BUML.metamodel.quantum.quantum as quantum_module

    allowed_names: dict = {
        "set": set,
        "list": list,
        "dict": dict,
        "tuple": tuple,
    }
    # Expose all public quantum module members so the BUML file can reference
    # any of the gate classes it constructed (safe_load_buml drops any module
    # among them).
    for name in dir(quantum_module):
        if not name.startswith("_"):
            allowed_names[name] = getattr(quantum_module, name)

    # Files exported before the argument was corrected name it ``operation``
    allowed_names["ArithmeticGate"] = lambda *args, **kwargs: ArithmeticGate(
        *args, **{"operation_type" if name == "operation" else name: value for name, value in kwargs.items()})

    try:
        # Imports are stripped: all required types are in allowed_names already.
        local_vars = safe_load_buml(content, allowed_names)
    except Exception as exc:
        raise ValueError(f"Failed to execute quantum BUML content: {exc}") from exc

    # Find the QuantumCircuit instance
    circuit = None
    for var_value in local_vars.values():
        if isinstance(var_value, QuantumCircuit):
            circuit = var_value
            break

    if circuit is None:
        raise ValueError("No QuantumCircuit instance found in the quantum BUML content")

    return quantum_circuit_to_editor_json(circuit)
