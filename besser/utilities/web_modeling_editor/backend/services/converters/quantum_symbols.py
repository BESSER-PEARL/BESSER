"""The quantum editor's gates as its circuit files hold them, for both quantum converters.

A column cell holds the gate's symbol; a gate over several wires is one cell at its first wire, with
``gateMetadata["<column>_<wire>"] = {"type", "height"}``. The editor writes both in ``editors/quantum/utils.ts``;
``tests/.../fixtures/quantum_editor_circuits.json`` is that code's output.
"""

import re

# Gate type: (symbol in a column cell, wires it covers when it is dropped on the canvas).
EDITOR_GATES = {
    "MEASURE": ("Measure", 1),
    "MEASURE_X": ("Measure X", 1),
    "MEASURE_Y": ("Measure Y", 1),
    "CONTROL": ("•", 1),
    "ANTI_CONTROL": ("◦", 1),
    "H": ("H", 1),
    "X": ("X", 1),
    "Y": ("Y", 1),
    "Z": ("Z", 1),
    "SWAP": ("Swap", 2),
    "Z^½": ("S", 1),
    "S_DAG": ("Z^-½", 1),
    "X^½": ("V", 1),
    "V_DAG": ("X^-½", 1),
    "SQRT_Y": ("Y^½", 1),
    "SQRT_Y_DAG": ("Y^-½", 1),
    "T": ("Z^¼", 1),
    "T_DAG": ("Z^-¼", 1),
    "SQRT_SQRT_X": ("X^¼", 1),
    "SQRT_SQRT_X_DAG": ("X^-¼", 1),
    "SQRT_SQRT_Y": ("Y^¼", 1),
    "SQRT_SQRT_Y_DAG": ("Y^-¼", 1),
    "Z_POW_T": ("Z^t", 1),
    "Z_POW_NEG_T": ("Z^-t", 1),
    "Y_POW_T": ("Y^t", 1),
    "Y_POW_NEG_T": ("Y^-t", 1),
    "X_POW_T": ("X^t", 1),
    "X_POW_NEG_T": ("X^-t", 1),
    "X_POW": ("X^t", 1),
    "Y_POW": ("Y^t", 1),
    "Z_POW": ("Z^t", 1),
    "EXP_X": ("Exp(-iXt)", 1),
    "EXP_Y": ("Exp(-iYt)", 1),
    "EXP_Z": ("Exp(-iZt)", 1),
    "QFT": ("QFT", 2),
    "QFT_DAG": ("QFT†", 2),
    "PHASE_GRADIENT": ("Grad", 2),
    "PHASE_GRADIENT_DAG": ("Grad†", 2),
    "PHASE_GRADIENT_INV": ("Grad⁻¹", 2),
    "PHASE_GRADIENT_INV_DAG": ("Grad⁻¹†", 2),
    "INC": ("+=1", 1),
    "DEC": ("-=1", 1),
    "ADD": ("+=A", 2),
    "SUB": ("-=A", 2),
    "MUL": ("*=A", 2),
    "ADD_AB": ("+AB", 3),
    "SUB_AB": ("-AB", 3),
    "MUL_INV": ("×A⁻¹", 2),
    "MOD_INC": ("+1 mod R", 2),
    "MOD_DEC": ("-1 mod R", 2),
    "MOD_ADD": ("+A mod R", 2),
    "MOD_SUB": ("-A mod R", 2),
    "MOD_MUL": ("*A mod R", 2),
    "MOD_INV_MUL": ("/A mod R", 2),
    "MOD_MUL_B": ("*B mod R", 3),
    "MOD_MUL_B_INV": ("*B A⁻¹ mod R", 3),
    "COMPARE": ("A < B", 2),
    "GREATER_THAN": ("A > B", 2),
    "LESS_EQUAL": ("A ≤ B", 2),
    "GREATER_EQUAL": ("A ≥ B", 2),
    "EQUAL": ("A = B", 2),
    "NOT_EQUAL": ("A ≠ B", 2),
    "COMPARE_A_LT": ("Input < A", 1),
    "COMPARE_A_GT": ("Input > A", 1),
    "COMPARE_A_EQ": ("Input = A", 1),
    "COUNT_1S": ("Count 1s", 2),
    "CYCLE_BITS": ("Cycle", 2),
    "REVERSE_BITS": ("Reverse", 2),
    "XOR": ("⊕", 2),
    "INTERLEAVE": ("Interleave", 6),
    "DEINTERLEAVE": ("Deinterleave", 6),
    "ROTATE_BITS_LEFT": ("<<", 2),
    "ROTATE_BITS_RIGHT": (">>", 2),
    "PHASE_I": ("i", 1),
    "PHASE_MINUS_I": ("-i", 1),
    "PHASE_SQRT_I": ("√i", 1),
    "PHASE_SQRT_MINUS_I": ("√-i", 1),
    "ONE": ("ONE", 1),
    "MINUS_ONE": ("-1", 1),
    "SPACER": ("…", 1),
}

_TYPE_OF_SYMBOL: dict[str, str] = {}
for _gate_type, (_symbol, _) in EDITOR_GATES.items():
    _TYPE_OF_SYMBOL.setdefault(_symbol, _gate_type)


def editor_gate_type(symbol: str) -> str:
    """The editor's gate type for a cell's symbol; a symbol that is not the editor's stays as it is."""
    return _TYPE_OF_SYMBOL.get(symbol, symbol)


def editor_symbol(gate_type: str) -> str:
    """The symbol the editor writes for a gate type; any other name stays as it is."""
    return EDITOR_GATES[gate_type][0] if gate_type in EDITOR_GATES else gate_type


# A rotation and its angle in radians: ``Rx(0.5)``. The editor has no field for the angle, and keeps a symbol it
# does not know as it is. Without an angle, ``Rx``, it is 0.
_ROTATION = re.compile(r"(Rx|Ry|Rz|Phase|RXX|RYY|RZZ|RZX|PHASE|rxx|ryy|rzz|rzx)"
                       r"\((-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\)")


def rotation_symbol(symbol: str, angle: float) -> str:
    """The symbol of a rotation with its angle."""
    return f"{symbol}({float(angle)})" if angle else symbol


def split_rotation(symbol: str) -> tuple[str, float]:
    """A gate symbol without its angle, and the angle (0.0 when it has none)."""
    match = _ROTATION.fullmatch(symbol)
    return (match.group(1), float(match.group(2))) if match else (symbol, 0.0)
