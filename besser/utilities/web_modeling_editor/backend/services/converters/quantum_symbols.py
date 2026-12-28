"""The quantum editor's gates as its circuit files hold them, for both quantum converters.

A column cell holds the gate's symbol; a gate over several wires is one cell at its first wire, with
``gateMetadata["<column>_<wire>"] = {"type", "height"}``. The editor writes both in ``editors/quantum/utils.ts``;
``tests/.../fixtures/quantum_editor_circuits.json`` is that code's output.
"""

import math
import re
from fractions import Fraction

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


# A rotation and its angle in radians, as numbers and pi, multiplied and divided: ``Rx(0.5)``, ``Rx(-3*pi/4)``. The
# editor has no field for the angle, and keeps a symbol it does not know as it is. Without an angle, ``Rx``, it is 0.
_FACTOR = r"(?:([-+])\s*)?((?i:pi|\u03c0|(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?))"
_NAMES = "Rx|Ry|Rz|Phase|RXX|RYY|RZZ|RZX|PHASE|rxx|ryy|rzz|rzx"
_ROTATION = re.compile(rf"({_NAMES})\(\s*({_FACTOR}(?:\s*[*/]\s*{_FACTOR})*)\s*\)")
_UNREAD_ANGLE = re.compile(rf"R[xyz].|(?:{_NAMES})\(")


def _read_angle(text: str) -> float:
    """The value of the angle of a symbol; infinite or no number when it has none, as for ``pi/0``."""
    angle = 1.0
    for operator, sign, factor in re.findall(rf"([*/]?)\s*{_FACTOR}", text):
        value = math.pi if factor.lower() in ("pi", "\u03c0") else float(factor)
        if sign == "-":
            value = -value
        if operator == "/":
            angle = angle / value if value else math.nan
        else:
            angle *= value
    return angle


def rotation_symbol(symbol: str, angle: float) -> str:
    """The symbol of a rotation with its angle. A fraction of pi is written as one, because the editor shows a symbol
    of more than 20 characters, such as ``Rx(1.5707963267948966)``, as an unknown gate."""
    if not angle:
        return symbol
    text = str(float(angle))
    fraction = Fraction(angle / math.pi).limit_denominator(64)
    times, over = fraction.numerator, fraction.denominator
    pi_text = {1: "pi", -1: "-pi"}.get(times, f"{times}*pi") + (f"/{over}" if over > 1 else "")
    if len(pi_text) < len(text) and _read_angle(pi_text) == angle:
        text = pi_text
    return f"{symbol}({text})"


def split_rotation(symbol: str) -> tuple[str, float]:
    """A gate symbol without its angle, and the angle (0.0 when it has none). A symbol whose angle cannot be read
    stays whole."""
    match = _ROTATION.fullmatch(symbol)
    angle = _read_angle(match.group(2)) if match else 0.0
    return (match.group(1), angle) if match and math.isfinite(angle) else (symbol, 0.0)


def has_unread_angle(symbol: str) -> bool:
    """Whether ``split_rotation`` left something after the name of a rotation, as in ``Rx(theta)``."""
    return _UNREAD_ANGLE.match(symbol) is not None
