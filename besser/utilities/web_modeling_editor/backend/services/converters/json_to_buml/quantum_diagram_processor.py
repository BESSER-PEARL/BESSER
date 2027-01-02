"""
Quantum diagram processing for converting JSON to BUML format.
"""

from besser.BUML.metamodel.quantum.quantum import (
    INITIAL_STATES, QuantumCircuit, GateDefinition,
    HadamardGate, PauliXGate, PauliYGate, PauliZGate,
    SGate, TGate, SwapGate, RXGate, RYGate, RZGate,
    ControlState, Measurement, InputGate, QFTGate, PhaseGradientGate,
    ArithmeticGate, ModularArithmeticGate, ComparisonGate, CustomGate,
    DisplayOperation, TimeDependentGate, SpacerGate, PostSelection,
    ParametricGate, OrderGate, ScalarGate, FunctionGate,
    RXXGate, RZZGate, RZXGate, RYYGate, BellGate, iSwapGate, SqrtSwapGate, PhaseGate
)
from besser.BUML.metamodel.structural import Metadata
import logging
import math
import re

from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import EditorIds
from besser.utilities.web_modeling_editor.backend.services.converters.quantum_symbols import (
    EDITOR_GATES,
    editor_gate_type,
    editor_symbol,
    has_unread_angle,
    split_rotation,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

from .utils import sanitize_name

logger = logging.getLogger(__name__)

# Gates between two wires, written as one cell on each of them (the editor writes a Swap as one cell and its height).
_TWO_WIRE_GATES = {
    "Swap": SwapGate,
    "RXX": RXXGate, "rxx": RXXGate,
    "RZZ": RZZGate, "rzz": RZZGate,
    "RZX": RZXGate, "rzx": RZXGate,
    "RYY": RYYGate, "ryy": RYYGate,
    "Bell": BellGate, "BELL": BellGate,
    "iSwap": iSwapGate, "ISWAP": iSwapGate,
    "SqrtSwap": SqrtSwapGate, "SQRT_SWAP": SqrtSwapGate,
}


# A two-wire gate whatever is stored with it: a name, with or without a plain number. ``RXX(pi/2)`` or ``RXX(.5)`` was the
# name of a function or custom gate before its angle was read, and still is one as a function or on a single wire.
_PLAIN_TWO_WIRE = re.compile(r"\w+(?:\(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?\))?")

# The editor adds wires for a gate that needs more than there are, up to this many.
_EDITOR_WIRES = 16

# More classical bits than any circuit of the editor has; each one takes memory.
_MAX_CLASSICAL_BITS = 1024


def _cell(col_idx, wire):
    return f"column {col_idx + 1}, wire {wire + 1} of the quantum circuit"


def _checked_height(gate, free_wires, place):
    """The height stored with a gate, None when there is none. Checked before anything is built from it: a list of
    some billion wires takes all the memory."""
    height = gate.get("height") or None
    if height is not None and (not isinstance(height, int) or not 1 <= height <= free_wires):
        raise ConversionError(
            f"The gate in {place} has the height {height!r}; it can be 1 to {free_wires} wires high.")
    return height


def _checked_metadata(metadata, place):
    """A cell's metadata, an empty dictionary when there is none."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ConversionError(f"The metadata of {place} is no object.")
    for key, expected in (("type", str), ("label", str), ("nestedCircuit", dict)):
        if metadata.get(key) is not None and not isinstance(metadata[key], expected):
            raise ConversionError(f"The {key} in the metadata of {place} is {metadata[key]!r}.")
    return metadata


def _is_function(symbol, metadata):
    return bool(symbol.startswith("__FUNC__") or metadata.get("isFunctionGate") or metadata.get("nestedCircuit"))


def _is_two_wire(symbol, metadata):
    return split_rotation(symbol)[0] in _TWO_WIRE_GATES and (
        _PLAIN_TWO_WIRE.fullmatch(symbol) is not None or not _is_function(symbol, metadata))


def _stored_heights(cols, gate_metadata, num_qubits):
    """The wires the editor saved for each gate, by (column, wire). They can reach below the last wire: the
    assistant puts a function gate of two wires on the last one."""
    num_qubits = max(num_qubits, _EDITOR_WIRES)
    heights = {}
    for col_idx, col in enumerate(cols):
        for wire, symbol in enumerate(col):
            if symbol in (1, "1"):
                continue
            if not isinstance(symbol, str):
                raise ConversionError(
                    f"{_cell(col_idx, wire).capitalize()} holds {symbol!r}, which is not a gate symbol.")
            place = _cell(col_idx, wire)
            metadata = _checked_metadata(gate_metadata.get(f"{col_idx}_{wire}"), place)
            two_wire = _is_two_wire(symbol, metadata)
            is_function = not two_wire and _is_function(symbol, metadata)
            # The assistant can put another gate in a cell and leave the metadata of the old one. The angle is no
            # part of the gate's type, but a height stored with another angle only counts where its wires are free.
            stored = editor_symbol(metadata.get("type") or "")
            if is_function or split_rotation(stored)[0] == split_rotation(symbol)[0]:
                height = _checked_height(metadata, num_qubits - wire, place)
                below = range(wire + 1, wire + (height or 1))
                if two_wire:
                    below = below[-1:]
                if height is not None and (is_function or stored == symbol or all(
                        _is_free(col, other, num_qubits) for other in below)):
                    heights[col_idx, wire] = height
    return heights


def _is_free(col, wire, num_qubits):
    return wire < num_qubits and (wire >= len(col) or col[wire] in (1, "1"))


def _gate_wires(symbol, wire, height, col, num_qubits, col_idx):
    """The wires a gate covers, from its cell down. ``height`` is the stored one, None without."""
    if height is not None:
        wires = list(range(wire, wire + height))
        if not all(_is_free(col, other, num_qubits) for other in wires[1:]):
            raise ConversionError(
                f"The {symbol} gate in {_cell(col_idx, wire)} needs {height} free wires.")
        return wires
    # A circuit saved without heights: the height the editor shows it with, on the wires that are free.
    if re.fullmatch(r"<<\d+", symbol):
        height = int(symbol[2:])
    else:
        height = EDITOR_GATES.get(editor_gate_type(symbol), (symbol, 1))[1]
    wires = [wire]
    while len(wires) < height and _is_free(col, wires[-1] + 1, num_qubits):
        wires.append(wires[-1] + 1)
    return wires


def _wire_pairs(gate_class, cells, heights, col, num_qubits, col_idx):
    """The two wires of each two-wire gate of a column, the same one twice for a custom gate. ``cells`` lists the wires
    that hold its symbol."""
    pairs, unpaired = [], []
    for wire in cells:
        height = heights.get((col_idx, wire))
        if height is None:
            unpaired.append(wire)
        else:
            pairs.append((wire, wire + height - 1))
    pairs += zip(unpaired[::2], unpaired[1::2])
    if len(unpaired) % 2:
        # A circuit saved without heights: the editor shows a Swap on its wire and the next one.
        pairs.append((unpaired[-1], unpaired[-1] + (1 if gate_class is SwapGate else 0)))
    for first, second in pairs:
        if first == second and not _PLAIN_TWO_WIRE.fullmatch(col[first]):
            continue
        if first == second or (second not in cells and not _is_free(col, second, num_qubits)):
            raise ConversionError(
                f"The {col[first]} gate in {_cell(col_idx, first)} has no second wire.")
    return pairs


def _two_wire_gate(gate_class, first, second, theta, controls):
    angle = {"theta": theta} if gate_class in (RXXGate, RYYGate, RZZGate, RZXGate) else {}
    gate = gate_class(first, second, **angle)
    gate.control_qubits = [c[0] for c in controls]
    gate.control_states = [c[1] for c in controls]
    return gate


def _initial_states(states) -> list:
    """The start state of each wire, up to the last one that is not the default."""
    if not states:
        return []
    if isinstance(states, list):  # the editor saves no entry (null) for a wire that a gate added
        states = [state or INITIAL_STATES[0] for state in states]
    unknown = [state for state in states if state not in INITIAL_STATES] if isinstance(states, list) else [states]
    if unknown:
        raise ConversionError(f"A wire of the quantum circuit starts in {unknown[0]!r}; "
                              f"it can start in {', '.join(INITIAL_STATES)}.")
    return states[:max((wire for wire, state in enumerate(states, 1) if state != INITIAL_STATES[0]), default=0)]


def process_quantum_diagram(json_data):
    model_data = json_data.get('model', {})
    if not model_data:
        model_data = json_data

    if not isinstance(model_data, dict):
        raise ConversionError("The quantum circuit is no object.")

    gate_metadata = model_data.get('gateMetadata') or {}

    cols = model_data.get('cols') or []
    if not isinstance(gate_metadata, dict) or not isinstance(cols, list) or not all(
            isinstance(col, list) for col in cols):
        raise ConversionError("The quantum circuit is not a list of columns with their gate metadata.")

    # Get classical bit count from the model data
    classical_bit_count = model_data.get('classicalBitCount') or 0
    if not isinstance(classical_bit_count, int) or not 0 <= classical_bit_count <= _MAX_CLASSICAL_BITS:
        raise ConversionError(
            f"The quantum circuit has {classical_bit_count!r} classical bits; it can have 0 to {_MAX_CLASSICAL_BITS}.")

    raw_title = json_data.get('title') or 'Quantum_Circuit'
    if not isinstance(raw_title, str):
        raise ConversionError(f"The title of the quantum circuit is {raw_title!r}, which is no text.")
    title = raw_title.replace(' ', '_').replace('-', '_')
    title = ''.join(c for c in title if c.isalnum() or c == '_')
    if not title:
        title = 'Quantum_Circuit'

    num_qubits = 0
    for col in cols:
        if len(col) > num_qubits:
            num_qubits = len(col)
    heights = _stored_heights(cols, gate_metadata, num_qubits)
    initial_states = _initial_states(model_data.get('initialStates'))
    num_qubits = max([num_qubits, len(initial_states), *(wire + height for (_, wire), height in heights.items())])

    qc = QuantumCircuit(name=title, qubits=num_qubits)
    qc.initial_states = initial_states

    # A circuit's cells have no ids: the editor's trace knows a gate by its cell, its column and
    # wire under the diagram id (``<diagram id>:gate:<column>:<wire>``), and so does the gate here
    # (a gate over several wires by its first one), so a trace can refer to it.
    diagram_id = json_data.get('id') if isinstance(json_data.get('id'), str) else None
    editor_ids = EditorIds()

    def add_gate(gate, column, wire):
        if diagram_id:
            editor_ids.assign(gate, f"{diagram_id}:gate:{column}:{wire}")
        qc.add_operation(gate)

    for col_idx, col in enumerate(cols):
        col_gates = {}
        controls = []
        two_wire_cells = {}

        for q_idx, symbol in enumerate(col):
            if symbol == 1 or symbol == "1":
                continue
            if symbol == "\u2022":  # • (bullet/control)
                controls.append((q_idx, ControlState.CONTROL))
            elif symbol == "\u25e6":  # ◦ (anti-control)
                controls.append((q_idx, ControlState.ANTI_CONTROL))
            elif _is_two_wire(symbol, gate_metadata.get(f"{col_idx}_{q_idx}") or {}):
                name, angle = split_rotation(symbol)
                two_wire_cells.setdefault((_TWO_WIRE_GATES[name], angle), []).append(q_idx)
            else:
                col_gates[q_idx] = symbol

        # Check for metadata-defined custom gates (nested circuits)
        # We need to do this BEFORE creating standard gates because a symbol might be a placeholder
        # for a custom gate defined in metadata.
        # However, the loop below iterates over col_gates items.
        # We should check metadata for each gate we are about to create.

        for (gate_class, theta), cells in two_wire_cells.items():
            for first, second in _wire_pairs(gate_class, cells, heights, col, num_qubits, col_idx):
                if first == second:
                    col_gates[first] = col[first]
                else:
                    add_gate(_two_wire_gate(gate_class, first, second, theta, controls), col_idx, first)

        # Track qubits already processed (for multi-qubit custom gates)
        processed_qubits = set()

        for q_idx, symbol in sorted(col_gates.items()):
            if q_idx in processed_qubits:
                continue  # Skip already processed qubits

            # Check for metadata
            metadata_key = f"{col_idx}_{q_idx}"
            metadata = gate_metadata.get(metadata_key)
            height = heights.get((col_idx, q_idx))

            gate = None

            # Check if this is a function gate:
            # - Old format: symbol starts with __FUNC__
            # - New format: metadata indicates isFunctionGate=true
            is_func_gate = (isinstance(symbol, str) and symbol.startswith('__FUNC__')) or \
                          (metadata and metadata.get('isFunctionGate'))

            if metadata and metadata.get('nestedCircuit'):
                # This is a custom function gate with a nested circuit
                nested_circuit_data = metadata['nestedCircuit']

                # Determine target qubits based on metadata height
                # Function gates span from q_idx to q_idx + height - 1
                target_qubits = list(range(q_idx, q_idx + (height or 1)))

                # Mark other qubits as processed to avoid duplicate processing
                for other_q_idx in target_qubits:
                    if other_q_idx != q_idx:
                        processed_qubits.add(other_q_idx)

                # Check if nested circuit uses new format (columns with gates) or old format (cols)
                if 'columns' in nested_circuit_data:
                    # New format: parse gates from columns array
                    gate_name = sanitize_name(metadata.get('label', symbol))
                    nested_gates = _parse_nested_columns(nested_circuit_data)
                    gate = FunctionGate(
                        name=gate_name,
                        target_qubits=target_qubits,
                        gates=nested_gates,
                        control_qubits=[c[0] for c in controls],
                        control_states=[c[1] for c in controls]
                    )
                else:
                    # Old format: recursively process as QuantumCircuit
                    gate_name = sanitize_name(metadata.get('label', symbol))
                    nested_qc = process_quantum_diagram(nested_circuit_data)
                    gate_def = GateDefinition(name=gate_name, circuit=nested_qc)
                    gate = FunctionGate(
                        name=gate_name,
                        target_qubits=target_qubits,
                        definition=gate_def,
                        control_qubits=[c[0] for c in controls],
                        control_states=[c[1] for c in controls]
                    )

            elif metadata and metadata.get('isFunctionGate'):
                 # Function gate without explicit nested circuit (maybe just a label/type)
                 # Determine target qubits based on metadata height
                 target_qubits = list(range(q_idx, q_idx + (height or 1)))

                 # Mark other qubits as processed
                 for other_q_idx in target_qubits:
                     if other_q_idx != q_idx:
                         processed_qubits.add(other_q_idx)

                 gate = CustomGate(name=sanitize_name(metadata.get('label', symbol)), target_qubits=target_qubits, control_qubits=[c[0] for c in controls], control_states=[c[1] for c in controls])

            elif is_func_gate:
                # Symbol starts with __FUNC__ but no metadata found yet
                # Search for metadata with this column and any row that matches this function
                # Extract function name from symbol (e.g., __FUNC__FUNCTION -> FUNCTION)
                func_name = symbol[8:] if len(symbol) > 8 else symbol

                # Try to find metadata for this gate
                found_metadata = gate_metadata.get(metadata_key)

                # Determine target qubits based on metadata height if available
                if found_metadata and 'height' in found_metadata:
                    target_qubits = list(range(q_idx, q_idx + (height or 1)))

                    # Mark other qubits as processed
                    for other_q_idx in target_qubits:
                        if other_q_idx != q_idx:
                            processed_qubits.add(other_q_idx)
                else:
                    # Fallback: Find all qubits with the same symbol
                    target_qubits = [q_idx]
                    for other_q_idx, other_symbol in col_gates.items():
                        if other_q_idx != q_idx and other_symbol == symbol:
                            target_qubits.append(other_q_idx)
                            processed_qubits.add(other_q_idx)
                    target_qubits.sort()

                if found_metadata and found_metadata.get('nestedCircuit'):
                    nested_circuit_data = found_metadata['nestedCircuit']
                    gate_name = sanitize_name(found_metadata.get('label', func_name))

                    # Check format: 'columns' (old internal format) or 'cols' (Quirk format)
                    if 'columns' in nested_circuit_data:
                        # Old internal format with full gate objects
                        nested_gates = _parse_nested_columns(nested_circuit_data)
                        gate = FunctionGate(
                            name=gate_name,
                            target_qubits=target_qubits,
                            gates=nested_gates,
                            control_qubits=[c[0] for c in controls],
                            control_states=[c[1] for c in controls]
                        )
                    else:
                        # New Quirk format - recursively process as a circuit
                        nested_qc = process_quantum_diagram(nested_circuit_data)
                        # Extract gates from nested circuit and create FunctionGate
                        nested_gates = nested_qc.operations
                        gate = FunctionGate(
                            name=gate_name,
                            target_qubits=target_qubits,
                            gates=nested_gates,
                            control_qubits=[c[0] for c in controls],
                            control_states=[c[1] for c in controls]
                        )
                else:
                    # No nested circuit found, create basic CustomGate
                    gate_name = sanitize_name(found_metadata.get('label', func_name) if found_metadata else func_name)
                    gate = CustomGate(
                        name=gate_name,
                        target_qubits=target_qubits,
                        control_qubits=[c[0] for c in controls],
                        control_states=[c[1] for c in controls]
                    )

            else:
                wires = _gate_wires(symbol, q_idx, height, col, num_qubits, col_idx)
                gate = _create_gate(symbol, wires, controls)

            if gate:
                add_gate(gate, col_idx, q_idx)

    # Add classical register if there are classical bits. A wire is measured into the bit of its number, and the
    # stored count can be from before a measurement was added.
    if classical_bit_count > 0:
        from besser.BUML.metamodel.quantum.quantum import ClassicalRegister
        measured = [op.output_bit + 1 for op in qc.operations if isinstance(op, Measurement)]
        qc.add_creg(ClassicalRegister("c", max([classical_bit_count, *measured])))

    return qc


def _parse_nested_columns(nested_data):
    """
    Parse nested circuit data in the new columns/gates format.

    The format is:
    {
        "columns": [
            { "gates": [null, {"type": "H", "label": "H", ...}, ...] },
            ...
        ],
        "qubitCount": 2,
        "initialStates": [...]
    }

    Returns a list of Gate objects.
    """
    gates_list = []
    columns = nested_data.get('columns') or []
    if not isinstance(columns, list) or not all(
            isinstance(col, dict) and isinstance(col.get('gates') or [], list) for col in columns):
        raise ConversionError("The circuit of a function gate is not a list of columns with their gates.")
    num_qubits = max([_EDITOR_WIRES, *(len(col.get('gates') or []) for col in columns)])

    for col_idx, col in enumerate(columns):
        col_gates = col.get('gates') or []
        for qubit_idx, gate_data in enumerate(col_gates):
            if gate_data is not None and not (
                    isinstance(gate_data, dict) and isinstance(gate_data.get('type', ''), str)):
                raise ConversionError(
                    f"Column {col_idx + 1}, wire {qubit_idx + 1} of the circuit of a function gate holds "
                    f"{gate_data!r}, which is no gate.")

        # First pass: collect control qubits in this column
        controls = []
        for qubit_idx, gate_data in enumerate(col_gates):
            if gate_data is None:
                continue
            gate_type = gate_data.get('type', '')
            if gate_type == 'CONTROL':
                controls.append((qubit_idx, ControlState.CONTROL))
            elif gate_type == 'ANTI_CONTROL':
                controls.append((qubit_idx, ControlState.ANTI_CONTROL))

        # Second pass: create gates with control information
        for qubit_idx, gate_data in enumerate(col_gates):
            if gate_data is None:
                continue

            gate_type = gate_data.get('type', '')

            # Skip control gates as they've been processed, and the further cells of a gate over several wires
            if gate_type in ('CONTROL', 'ANTI_CONTROL', 'OCCUPIED'):
                continue

            height = _checked_height(
                gate_data, num_qubits - qubit_idx,
                f"column {col_idx + 1}, wire {qubit_idx + 1} of the circuit of a function gate")
            wires = list(range(qubit_idx, qubit_idx + (height or 1)))
            name, theta = split_rotation(editor_symbol(gate_type))
            if name == 'Swap' and len(wires) < 2:
                raise ConversionError(f"The Swap gate on wire {qubit_idx + 1} of a function gate has no second wire.")
            if name in _TWO_WIRE_GATES and len(wires) > 1:
                gates_list.append(_two_wire_gate(_TWO_WIRE_GATES[name], wires[0], wires[-1], theta, controls))
            else:
                gates_list.append(_create_gate(editor_symbol(gate_type), wires, controls))

    return gates_list


def _with_loss(gate, loss):
    """The gate with what its cell says and the gate cannot hold, None for nothing: as its description, which the
    generated script repeats above the gate, and in the log."""
    if loss:
        logger.warning(loss)
        gate.metadata = Metadata(description=loss)
    return gate


def circuit_losses(operations):
    """What ``process_quantum_diagram`` could not keep of the gates of a circuit, those in its function gates included."""
    losses = []
    for gate in operations:
        if gate.metadata and gate.metadata.description:
            losses.append(gate.metadata.description)
        definition = getattr(gate, "definition", None)
        losses += circuit_losses(definition.circuit.operations if definition else getattr(gate, "gates", []))
    return losses


def _create_gate(symbol, wires, controls):
    """The gate a symbol stands for, over ``wires``; a symbol that is no gate's is the name of a custom gate."""
    if re.fullmatch(r"<<\d+", symbol):
        symbol = 'INTERLEAVE'  # how the editor saved both Interleave and Deinterleave
    whole_symbol = editor_gate_type(symbol)
    symbol, angle = split_rotation(whole_symbol)
    target_qubit = wires[0]
    control_qubits = [c[0] for c in controls] if controls else []
    control_states = [c[1] for c in controls] if controls else []

    # === Half Turns ===
    if symbol == 'H':
        return HadamardGate(target_qubit, control_qubits=control_qubits, control_states=control_states)
    if symbol == 'X':
        return PauliXGate(target_qubit, control_qubits=control_qubits, control_states=control_states)
    if symbol == 'Y':
        return PauliYGate(target_qubit, control_qubits=control_qubits, control_states=control_states)
    if symbol == 'Z':
        return PauliZGate(target_qubit, control_qubits=control_qubits, control_states=control_states)

    # === Quarter Turns ===
    if symbol in ('S', 'Z^½'):
        return SGate(target_qubit, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('S_DAG', 'Z^-½'):
        return ParametricGate('S_DAG', wires, -math.pi/2, control_qubits, control_states)
    if symbol in ('V', 'X^½'):
        return ParametricGate('V', wires, math.pi/2, control_qubits, control_states)
    if symbol in ('V_DAG', 'X^-½'):
        return ParametricGate('V_DAG', wires, -math.pi/2, control_qubits, control_states)
    if symbol in ('SQRT_Y', 'Y^½'):
        return ParametricGate('SQRT_Y', wires, math.pi/2, control_qubits, control_states)
    if symbol in ('SQRT_Y_DAG', 'Y^-½'):
        return ParametricGate('SQRT_Y_DAG', wires, -math.pi/2, control_qubits, control_states)

    # === Eighth Turns ===
    if symbol in ('T', 'Z^¼'):
        return TGate(target_qubit, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('T_DAG', 'Z^-¼'):
        return ParametricGate('T_DAG', wires, -math.pi/4, control_qubits, control_states)
    if symbol in ('SQRT_SQRT_X', 'X^¼'):
        return ParametricGate('X^1_4', wires, math.pi/4, control_qubits, control_states)
    if symbol in ('SQRT_SQRT_X_DAG', 'X^-¼'):
        return ParametricGate('X^_1_4', wires, -math.pi/4, control_qubits, control_states)
    if symbol in ('SQRT_SQRT_Y', 'Y^¼'):
        return ParametricGate('Y^1_4', wires, math.pi/4, control_qubits, control_states)
    if symbol in ('SQRT_SQRT_Y_DAG', 'Y^-¼'):
        return ParametricGate('Y^_1_4', wires, -math.pi/4, control_qubits, control_states)

    # === Phase Gate ===
    if symbol in ('Phase', 'PHASE'):
        return PhaseGate(target_qubit, angle, control_qubits=control_qubits, control_states=control_states)

    # === Formulaic Gates ===
    if symbol in ('Z_FUNC_T', 'RZ_FUNC_T', 'Z(f(t))', 'Rz(f(t))'):
        return TimeDependentGate('Z_FUNC', wires, 'f(t)', control_qubits, control_states)
    if symbol in ('Y_FUNC_T', 'RY_FUNC_T', 'Y(f(t))', 'Ry(f(t))'):
        return TimeDependentGate('Y_FUNC', wires, 'f(t)', control_qubits, control_states)
    if symbol in ('X_FUNC_T', 'RX_FUNC_T', 'X(f(t))', 'Rx(f(t))'):
        return TimeDependentGate('X_FUNC', wires, 'f(t)', control_qubits, control_states)

    loss = None
    if has_unread_angle(symbol):
        loss = (f"The angle of the gate {symbol!r} on wire {target_qubit + 1} cannot be read and is left out: write it "
                "with numbers and pi, as in Rx(3*pi/4).")

    # === Parametric Rotations ===
    if symbol.startswith('Rx') or symbol == 'X_POW':
        gate = RXGate(target_qubit, angle, control_qubits=control_qubits, control_states=control_states)
        return _with_loss(gate, loss)
    if symbol.startswith('Ry') or symbol == 'Y_POW':
        gate = RYGate(target_qubit, angle, control_qubits=control_qubits, control_states=control_states)
        return _with_loss(gate, loss)
    if symbol.startswith('Rz') or symbol == 'Z_POW':
        gate = RZGate(target_qubit, angle, control_qubits=control_qubits, control_states=control_states)
        return _with_loss(gate, loss)
    if symbol in ('EXP_X', 'exp(iXt)'):
        return TimeDependentGate('EXP_X', wires, 't', control_qubits, control_states)
    if symbol in ('EXP_Y', 'exp(iYt)'):
        return TimeDependentGate('EXP_Y', wires, 't', control_qubits, control_states)
    if symbol in ('EXP_Z', 'exp(iZt)'):
        return TimeDependentGate('EXP_Z', wires, 't', control_qubits, control_states)

    # === Time-Dependent (Spinning) Gates ===
    if symbol in ('Z_POW_T', 'Z^t'):
        return TimeDependentGate('Z^t', wires, 't', control_qubits, control_states)
    if symbol in ('Z_POW_NEG_T', 'Z^-t'):
        return TimeDependentGate('Z^-t', wires, '-t', control_qubits, control_states)
    if symbol in ('Y_POW_T', 'Y^t'):
        return TimeDependentGate('Y^t', wires, 't', control_qubits, control_states)
    if symbol in ('Y_POW_NEG_T', 'Y^-t'):
        return TimeDependentGate('Y^-t', wires, '-t', control_qubits, control_states)
    if symbol in ('X_POW_T', 'X^t'):
        return TimeDependentGate('X^t', wires, 't', control_qubits, control_states)
    if symbol in ('X_POW_NEG_T', 'X^-t'):
        return TimeDependentGate('X^-t', wires, '-t', control_qubits, control_states)

    # === Time Shifts ===
    if symbol in ('TIME_SHIFT', 'TimeShift'):
        return OrderGate('TimeShift', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('TIME_SHIFT_INV', 'TimeShiftInv'):
        return OrderGate('TimeShiftInv', wires, control_qubits=control_qubits, control_states=control_states)

    # === Display Operations ===
    if symbol in ('Bloch', 'BLOCH'):
        return DisplayOperation('Bloch', wires)
    if symbol in ('Density', 'DENSITY'):
        return DisplayOperation('Density', wires)
    if symbol in ('Amps', 'Amplitude', 'AMPLITUDE', 'AMP'):
        return DisplayOperation('Amplitude', wires)
    if symbol in ('Chance', 'CHANCE'):
        return DisplayOperation('Chance', wires)

    # === Sampling Gates ===
    if symbol in ('SAMPLE', 'Sample'):
        return DisplayOperation('Sample', wires)
    if symbol in ('DETECT', 'Detect'):
        return DisplayOperation('Detect', wires)
    if symbol in ('AXIS_SAMPLE', 'AxisSample'):
        return DisplayOperation('AxisSample', wires)

    # === Measurement ===
    if symbol in ('Measure', 'MEASURE'):
        return Measurement(target_qubit, target_qubit, basis='Z')
    if symbol in ('MEASURE_X', 'MeasureX', 'Measure X'):
        return Measurement(target_qubit, target_qubit, basis='X')
    if symbol in ('MEASURE_Y', 'MeasureY', 'Measure Y'):
        return Measurement(target_qubit, target_qubit, basis='Y')

    # === Post-Selection ===
    if symbol in ('POST_SELECT_OFF', '|0⟩'):
        return PostSelection(target_qubit, 0, 'Z')
    if symbol in ('POST_SELECT_ON', '|1⟩'):
        return PostSelection(target_qubit, 1, 'Z')
    if symbol in ('POST_SELECT_X_OFF', '|+⟩'):
        return PostSelection(target_qubit, 0, 'X')
    if symbol in ('POST_SELECT_X_ON', '|−⟩'):
        return PostSelection(target_qubit, 1, 'X')
    if symbol in ('POST_SELECT_Y_OFF', '|i⟩'):
        return PostSelection(target_qubit, 0, 'Y')
    if symbol in ('POST_SELECT_Y_ON', '|-i⟩'):
        return PostSelection(target_qubit, 1, 'Y')

    # === Input Gates ===
    if symbol.startswith('input') or symbol.startswith('Input') or symbol.startswith('INPUT'):
        return InputGate(sanitize_name(symbol), wires)
    if symbol in ('RANDOM', 'Random'):
        return InputGate('Random', wires)

    # === Frequency Gates ===
    if symbol in ('QFT', 'qft'):
        return QFTGate(wires, inverse=False, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('QFT_DAG', 'qft†', 'QFT†'):
        return QFTGate(wires, inverse=True, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PhaseGradient', 'PHASE_GRADIENT'):
        return PhaseGradientGate(wires, inverse=False, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_GRADIENT_DAG', 'PhaseGradient†'):
        return PhaseGradientGate(wires, inverse=True, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_GRADIENT_INV', 'PhaseGradientInv'):
        return PhaseGradientGate(wires, inverse=True, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_GRADIENT_INV_DAG', 'PhaseGradientInv†'):
        return PhaseGradientGate(wires, inverse=False, control_qubits=control_qubits, control_states=control_states)

    # === Arithmetic Gates ===
    if symbol in ('+1', 'INC', 'inc'):
        return ArithmeticGate('Increment', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('DEC', 'dec'):
        return ArithmeticGate('Decrement', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('+A', 'ADD', 'add'):
        return ArithmeticGate('Add', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('-A', 'SUB', 'sub'):
        return ArithmeticGate('Subtract', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('×A', 'MUL', 'mul'):
        return ArithmeticGate('Multiply', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('+AB', 'ADD_AB'):
        return ArithmeticGate('AddAB', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('-AB', 'SUB_AB'):
        return ArithmeticGate('SubtractAB', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('×A⁻¹', 'MUL_INV'):
        return ArithmeticGate('MultiplyInverse', wires, control_qubits=control_qubits, control_states=control_states)

    # === Modular Arithmetic Gates ===
    if symbol in ('MOD_INC', 'ModInc'):
        return ModularArithmeticGate('Increment', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_DEC', 'ModDec'):
        return ModularArithmeticGate('Decrement', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_ADD', 'ModAdd'):
        return ModularArithmeticGate('Add', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_SUB', 'ModSub'):
        return ModularArithmeticGate('Subtract', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_MUL', 'ModMul'):
        return ModularArithmeticGate('Multiply', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_INV_MUL', 'ModInvMul'):
        return ModularArithmeticGate('MultiplyInverse', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_MUL_B', 'ModMulB'):
        return ModularArithmeticGate('MultiplyB', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('MOD_MUL_B_INV', 'ModMulBInv'):
        return ModularArithmeticGate('MultiplyBInverse', wires, modulo=0, control_qubits=control_qubits, control_states=control_states)

    # === Comparison Gates ===
    if symbol in ('COMPARE', 'compare', '<'):
        return ComparisonGate('LessThan', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('GREATER_THAN', '>'):
        return ComparisonGate('GreaterThan', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('LESS_EQUAL', '<=', '≤'):
        return ComparisonGate('LessEqual', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('GREATER_EQUAL', '>=', '≥'):
        return ComparisonGate('GreaterEqual', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('EQUAL', '==', '='):
        return ComparisonGate('Equal', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('NOT_EQUAL', '!=', '≠'):
        return ComparisonGate('NotEqual', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('COMPARE_A_LT', 'A<'):
        return ComparisonGate('ALessThan', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('COMPARE_A_GT', 'A>'):
        return ComparisonGate('AGreaterThan', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('COMPARE_A_EQ', 'A='):
        return ComparisonGate('AEqual', wires, control_qubits=control_qubits, control_states=control_states)

    # === Logic Gates ===
    if symbol in ('COUNT_1S', 'Count'):
        return ArithmeticGate('CountOnes', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('CYCLE_BITS', 'Cycle'):
        return OrderGate('CycleBits', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('XOR', 'Xor'):
        return ArithmeticGate('XOR', wires, control_qubits=control_qubits, control_states=control_states)

    # === Order Gates ===
    if symbol in ('INTERLEAVE', 'Interleave'):
        return OrderGate('Interleave', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('DEINTERLEAVE', 'Deinterleave'):
        return OrderGate('Deinterleave', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('REVERSE_BITS', 'Reverse'):
        return OrderGate('Reverse', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('ROTATE_BITS_LEFT', 'RotateLeft'):
        return OrderGate('RotateLeft', wires, control_qubits=control_qubits, control_states=control_states)
    if symbol in ('ROTATE_BITS_RIGHT', 'RotateRight'):
        return OrderGate('RotateRight', wires, control_qubits=control_qubits, control_states=control_states)

    # === Scalar (Global Phase) Gates ===
    if symbol in ('ONE', '1'):
        return ScalarGate('1', control_qubits=control_qubits, control_states=control_states)
    if symbol == 'MINUS_ONE':
        return ScalarGate('-1', control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_I', 'i'):
        return ScalarGate('i', control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_MINUS_I', '-i'):
        return ScalarGate('-i', control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_SQRT_I', '√i'):
        return ScalarGate('√i', control_qubits=control_qubits, control_states=control_states)
    if symbol in ('PHASE_SQRT_MINUS_I', '√-i'):
        return ScalarGate('√-i', control_qubits=control_qubits, control_states=control_states)

    # === Spacer ===
    if symbol in ('SPACER', '…', 'spacer'):
        return SpacerGate(wires)

    # === Custom/Unknown - fallback ===
    if symbol in _TWO_WIRE_GATES:
        loss = f"The gate {whole_symbol!r} on wire {target_qubit + 1} has no second wire and does nothing."
    gate = CustomGate(sanitize_name(whole_symbol), wires, control_qubits=control_qubits, control_states=control_states)
    return _with_loss(gate, loss)
