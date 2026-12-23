import ast
import logging
import os
import re

from besser.generators import GeneratorInterface
from besser.utilities.generation_trace import trace_source, traced_environment
from besser.utilities.identifiers import sanitize_identifier
from besser.BUML.metamodel.quantum import (
    CNOT, ArithmeticGate, BellGate, CHGate, ClassicalRegister, ComparisonGate, ControlState, CPhaseGate, CRXGate,
    CRYGate, CRZGate, CustomGate, CXGate, CYGate, CZGate, DisplayOperation, FunctionGate, HadamardGate, IdentityGate,
    InputGate, Measurement, ModularArithmeticGate, OrderGate, ParametricGate, PauliXGate, PauliYGate, PauliZGate,
    PhaseGate, PhaseGateZ, PhaseGradientGate, PostSelection, PrimitiveGate, QFTGate, QuantumCircuit, QuantumOperation,
    RXGate, RXXGate, RYGate, RYYGate, RZGate, RZXGate, RZZGate, ScalarGate, SGate, SpacerGate, SqrtSwapGate, SwapGate,
    TGate, TimeDependentGate, iSwapGate,
)

logger = logging.getLogger(__name__)

VALID_BACKENDS = {"aer_simulator", "fake_backend", "ibm_quantum"}
# Who runs the circuit: IBM (Qiskit Aer, IBM Quantum) or Quobly's Pioneer emulator (``quobly-alloy``).
VALID_PROVIDERS = {"ibm", "quobly"}

# Operation class -> its Qiskit gate, without the controls: ``control_qubits`` adds those (a CNOT is an X with one).
# ``{angle}`` is the ``theta`` or ``parameter`` of the operation.
_GATES = {
    HadamardGate: "HGate()", CHGate: "HGate()",
    PauliXGate: "XGate()", CNOT: "XGate()", CXGate: "XGate()",
    PauliYGate: "YGate()", CYGate: "YGate()",
    PauliZGate: "ZGate()", CZGate: "ZGate()", PhaseGateZ: "ZGate()",
    SGate: "SGate()", TGate: "TGate()", IdentityGate: "IGate()", SpacerGate: "IGate()",
    RXGate: "RXGate({angle})", CRXGate: "RXGate({angle})",
    RYGate: "RYGate({angle})", CRYGate: "RYGate({angle})",
    RZGate: "RZGate({angle})", CRZGate: "RZGate({angle})",
    PhaseGate: "PhaseGate({angle})", CPhaseGate: "PhaseGate({angle})",
    RXXGate: "RXXGate({angle})", RYYGate: "RYYGate({angle})",
    RZZGate: "RZZGate({angle})", RZXGate: "RZXGate({angle})",
    SwapGate: "SwapGate()", iSwapGate: "iSwapGate()", SqrtSwapGate: "SwapGate().power(1/2)",
    BellGate: "Bell().to_gate()",
}
_PRIMITIVES = {"H": "HGate()", "X": "XGate()", "Y": "YGate()", "Z": "ZGate()", "S": "SGate()", "T": "TGate()",
               "SWAP": "SwapGate()"}
# What the template defines when the script uses it.
_HELPERS = ("create_placeholder", "Bell", "PhaseGradient", "ReverseBits", "Interleave", "Deinterleave",
            "RotateBitsLeft", "RotateBitsRight", "Increment", "Decrement")
# The names the script itself uses once its registers are defined.
_SCRIPT_NAMES = ("qc", "np", "transpile", "print", "range", "list", "super", *_HELPERS)


def _described(op: QuantumOperation) -> str:
    """``op`` in a message: ``ComparisonGate 'LessThan' on qubits [0, 1]``."""
    qubits = [*op.control_qubits, *_inputs(op), *op.target_qubits]
    return f"{type(op).__name__} '{op.name}'" + (f" on qubits {qubits}" if qubits else "")


def _inputs(op: QuantumOperation) -> list[int]:
    """The qubits an arithmetic or comparison gate reads."""
    return getattr(op, "input_qubits", None) or []


class QiskitGenerator(GeneratorInterface):
    """
    Generates Qiskit code from a BESSER QuantumCircuit model.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, ``qiskit_circuit.py`` with the circuit as
            source and the lines rendered from each quantum register, classical register, function gate
            definition and operation (gate, measurement, ...) that has an ``id``.

    ``generate()`` raises ``ValueError`` for an operation Qiskit has no gate for, or that acts on a qubit or
    classical bit the circuit does not have. One it only marks in the script is named in a logged warning.
    """
    regenerable = True

    def __init__(self, model: QuantumCircuit, output_dir: str = None,
                 backend_type: str = "aer_simulator", shots: int = 1024, provider: str = "ibm"):
        super().__init__(model, output_dir)
        if backend_type not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend: '{backend_type}'. Valid backends are: {VALID_BACKENDS}"
            )
        if provider not in VALID_PROVIDERS:
            raise ValueError(
                f"Invalid provider: '{provider}'. Valid providers are: {VALID_PROVIDERS}"
            )
        if provider == "quobly" and backend_type == "ibm_quantum":
            raise ValueError("Quobly runs the circuit on its emulator only: use aer_simulator or fake_backend.")
        self.backend_type = backend_type
        self.shots = shots
        self.provider = provider

    def generate(self):
        """
        Generates the Qiskit Python script.
        """
        file_path = self.build_generation_path(file_name="qiskit_circuit.py")
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

        env = traced_environment(templates_path)
        template = env.get_template('qiskit_circuit.py.j2')

        # Check if circuit needs classical registers for measurements
        has_measurements = any(isinstance(op, Measurement) for op in self.model.operations)
        if has_measurements and not self.model.cregs:
            # Add a classical register with same size as qubits
            name = "c"
            while name in {register.name for register in self.model.qregs}:
                name += "_"
            self.model.add_creg(ClassicalRegister(name, self.model.num_qubits))

        variables = self._register_variables()
        self._qubits = [f"{variables[register.name]}[{i}]" for register in self.model.qregs for i in range(register.size)]
        self._bits = [f"{variables[register.name]}[{i}]" for register in self.model.cregs for i in range(register.size)]
        # The function gates of the circuit and of their own circuits -> the name of the function that defines each
        self._functions: dict[int, tuple[FunctionGate, str]] = {}
        self._collect_functions(self.model.operations)

        function_gates_code = [self._function_code(gate, name) for gate, name in self._functions.values()]
        operations_code = self._generate_operations_code()
        code = "\n".join(function_gates_code + operations_code)
        helper_classes = {name for name in _HELPERS if re.search(rf"\b{name}\(", code)}

        rendered = template.render(
            circuit=self.model,
            variables=variables,
            function_gates=[gate for gate, _ in self._functions.values()],
            function_gates_code=function_gates_code,
            operations=self.model.operations,
            operations_code=operations_code,
            provider=self.provider,
            backend_type=self.backend_type,
            shots=self.shots,
            helper_classes=helper_classes
        )
        self._write_traced("qiskit_circuit.py", rendered, trace_source(self.model, "qiskit_circuit.py.j2#circuit"))

        print(f"Qiskit code generated at: {file_path}")

    def _register_variables(self) -> dict[str, str]:
        """Register name -> its variable in the script: the name, unless Python or the script needs that name."""
        variables: dict[str, str] = {}
        for register in [*self.model.qregs, *self.model.cregs]:
            if register.name in variables:
                raise ValueError(f"two registers of the circuit are called '{register.name}': Qiskit needs a name for each")
            variable = sanitize_identifier(register.name, escape_keywords=True)
            while variable in _SCRIPT_NAMES or variable in variables.values():
                variable += "_"
            variables[register.name] = variable
        return variables

    def _collect_functions(self, operations: list[QuantumOperation]) -> None:
        for op in operations:
            if isinstance(op, FunctionGate) and id(op) not in self._functions:
                # Numbered: two gates of one name can have different circuits.
                name = f"_function_gate_{re.sub(r'[^0-9A-Za-z_]', '_', op.name)}_{len(self._functions) + 1}"
                self._functions[id(op)] = (op, name)
                self._collect_functions(self._nested_operations(op))

    @staticmethod
    def _nested_operations(gate: FunctionGate) -> list[QuantumOperation]:
        return gate.definition.circuit.operations if gate.definition and gate.definition.circuit else gate.gates

    def _function_code(self, gate: FunctionGate, name: str) -> str:
        """The Python function that returns ``gate``."""
        lines = [f"def {name}(num_qubits):",
                 f"    \"\"\"Custom gate: {gate.name}\"\"\"",
                 f"    qc_func = QuantumCircuit(num_qubits, name={gate.name!r})"]
        qubits = [str(i) for i in range(len(gate.target_qubits))]
        for op in self._nested_operations(gate):
            if isinstance(op, (Measurement, DisplayOperation)):  # a gate cannot hold one
                logger.warning("%s in the function gate '%s' was left out: a Qiskit gate holds gates only",
                               _described(op), gate.name)
                lines.append(f"    # Left out: {_described(op)}")
            else:
                lines.extend(f"    {line}" for line in self._map_operation(op, "qc_func", qubits).split("\n"))
        return "\n".join([*lines, "    return qc_func.to_gate()", ""])

    def _generate_operations_code(self) -> list[str]:
        """
        Generates the list of Qiskit code lines for the circuit operations.
        """
        lines = []
        for op in self.model.operations:
            line = self._map_operation(op, "qc", self._qubits)
            if isinstance(op, DisplayOperation) and line.startswith("qc.save_") and line in lines:
                line = f"{line[:-1]}label='display_{len(lines)}')"  # Aer refuses two results of one name
            lines.append(line)
        return lines

    @staticmethod
    def _at(positions: list[str], index: int, op: QuantumOperation, noun: str = "qubit") -> str:
        """The code of the qubit or bit ``index``, which is numbered across the registers."""
        if not 0 <= index < len(positions):
            has = f"{noun}s 0 to {len(positions) - 1}" if positions else f"no {noun}"
            raise ValueError(f"{_described(op)} uses {noun} {index}, and the circuit has {has}")
        return positions[index]

    def _map_operation(self, op: QuantumOperation, circuit: str, qubits: list[str]) -> str:
        """
        Maps a single QuantumOperation to a line (or more) of Qiskit code.

        Args:
            op: The operation.
            circuit: The variable of the Qiskit circuit it is added to.
            qubits: The code of each qubit of that circuit.
        """
        targets = [self._at(qubits, index, op) for index in op.target_qubits]

        if isinstance(op, Measurement):
            target = targets[0]
            output = self._at(self._bits, op.output_bit if op.output_bit is not None else op.target_qubits[0], op,
                              "classical bit")
            # The other bases are turned into the standard one (Z): H for X, S†H for Y
            turn = {"X": f"{circuit}.h({target}); ", "Y": f"{circuit}.sdg({target}); {circuit}.h({target}); "}
            return f"{turn.get(op.basis, '')}{circuit}.measure({target}, {output})"

        # State initialization: an X on each qubit whose bit of the value is 1
        if isinstance(op, InputGate):
            if op.value is None:
                return f"# Input {op.input_type} (No value set)"
            try:
                value = int(str(op.value), 0)
            except ValueError:
                raise ValueError(f"the value {op.value!r} of {_described(op)} is not a whole number (5, or 0b101)") from None
            flips = [f"{circuit}.x({target})" for i, target in enumerate(targets) if (value >> i) & 1]
            return "\n".join(flips) or f"# Input {op.input_type} (No value set)"

        if isinstance(op, DisplayOperation):
            return self._get_display_code(op)

        if isinstance(op, PostSelection):
            logger.warning("%s is only a comment in the script: Qiskit has no post-selection", _described(op))
            return f"# PostSelection: measure qubit in basis {op.basis}, expect value {op.value}"

        gate_code = self._get_base_gate_code(op)
        if op.control_qubits:
            ctrl_state = self._get_control_state_string(op.control_states)
            gate_code = f"{gate_code}.control({len(op.control_qubits)}, ctrl_state='{ctrl_state}')"

        # qc.append(gate, [controls, inputs, targets])
        arguments = ", ".join([*(self._at(qubits, index, op) for index in op.control_qubits + _inputs(op)), *targets])
        if isinstance(op, SpacerGate) and len(targets) > 1:
            arguments = f"[{arguments}]"  # Qiskit applies a gate of one qubit to each of them
        return f"{circuit}.append({gate_code}, [{arguments}])"

    @staticmethod
    def _get_display_code(op: DisplayOperation) -> str:
        """For AerSimulator, a display is a save instruction."""
        if "Bloch" in op.display_type or "State" in op.display_type:
            return "qc.save_statevector()"
        if "Density" in op.display_type:
            return "qc.save_density_matrix()"
        if "Prob" in op.display_type:
            return "qc.save_probabilities()"
        return f"# Display: {op.display_type}"

    def _placeholder(self, op: QuantumOperation, label: str) -> str:
        """A named gate that does nothing, for an operation Qiskit has no gate for."""
        logger.warning("%s does nothing in the script, which holds a placeholder for it: the generator has no Qiskit "
                       "gate for it", _described(op))
        return f"create_placeholder({label!r}, {len(_inputs(op)) + len(op.target_qubits)})"

    def _get_base_gate_code(self, gate) -> str:
        """
        Returns the Qiskit object creation code for the base gate (without controls).

        Raises:
            ValueError: Qiskit has no gate for it.
        """
        if type(gate) in _GATES:
            code = _GATES[type(gate)]
            if "{angle}" not in code:
                return code
            angle = gate.parameter if isinstance(gate, PhaseGate) else gate.theta
            if angle is None:
                raise ValueError(f"{_described(gate)} has no angle: set its theta")
            return code.format(angle=angle)

        elif isinstance(gate, FunctionGate):
            return f"{self._functions[id(gate)][1]}({len(gate.target_qubits)})"

        elif isinstance(gate, PrimitiveGate) and gate.type_name in _PRIMITIVES:
            return _PRIMITIVES[gate.type_name]

        elif isinstance(gate, ParametricGate):
            param = gate.parameter
            if gate.type_name == 'RX':
                return f"RXGate({param})"
            if gate.type_name == 'RY':
                return f"RYGate({param})"
            if gate.type_name == 'RZ':
                return f"RZGate({param})"
            if gate.type_name == 'PHASE':
                return f"PhaseGate({param})"
            # Quarter turns
            if gate.type_name == 'S_DAG':
                return "SdgGate()"
            if gate.type_name == 'V':
                return "SXGate()"
            if gate.type_name == 'V_DAG':
                return "SXdgGate()"
            if gate.type_name in ('SQRT_Y', 'Y^1/2'):
                return f"RYGate({param})"
            if gate.type_name in ('SQRT_Y_DAG', 'Y^-1/2'):
                return f"RYGate({param})"
            # Eighth turns
            if gate.type_name == 'T_DAG':
                return "TdgGate()"
            if gate.type_name in ('X^1_4', 'X^1/4', 'SQRT_SQRT_X'):
                return f"PhaseGate({param})"
            if gate.type_name in ('X^_1_4', 'X^-1/4', 'SQRT_SQRT_X_DAG'):
                return f"PhaseGate({param})"
            if gate.type_name in ('Y^1_4', 'Y^1/4', 'SQRT_SQRT_Y'):
                return f"RYGate({param})"
            if gate.type_name in ('Y^_1_4', 'Y^-1/4', 'SQRT_SQRT_Y_DAG'):
                return f"RYGate({param})"

        elif isinstance(gate, QFTGate):
            # QFT(num_qubits, approximation_degree=0, do_swaps=True, inverse=False, insert_barriers=False, name='qft')
            inverse_str = ", inverse=True" if gate.inverse else ""
            return f"QFT({len(gate.target_qubits)}{inverse_str}).to_gate()"

        elif isinstance(gate, PhaseGradientGate):
            # Use the class defined in the template
            inverse_str = ", inverse=True" if gate.inverse else ""
            return f"PhaseGradient({len(gate.target_qubits)}{inverse_str}).to_gate()"

        elif isinstance(gate, ArithmeticGate):
            n_qubits = len(gate.target_qubits)
            op_type = gate.operation_type
            if isinstance(gate, ModularArithmeticGate) and gate.modulo != 2 ** n_qubits:
                return self._placeholder(gate, f"{op_type}_mod_{gate.modulo}")
            # Operation -> its gate modulo 2**n, and how many qubits that one acts on
            known = {
                "Add": (f"DraperQFTAdder({n_qubits}, kind='fixed').to_gate()", 2 * n_qubits),
                "Subtract": (f"DraperQFTAdder({n_qubits}, kind='fixed').inverse().to_gate()", 2 * n_qubits),
                "Multiply": (f"HRSCumulativeMultiplier({n_qubits}).to_gate()", 4 * n_qubits + 1),
                "Increment": (f"Increment({n_qubits}).to_gate()", n_qubits),
                "Decrement": (f"Decrement({n_qubits}).to_gate()", n_qubits),
            }
            code, size = known.get(op_type, (None, 0))
            return code if size == len(_inputs(gate)) + n_qubits else self._placeholder(gate, op_type)

        elif isinstance(gate, ComparisonGate):
            return self._placeholder(gate, gate.operation)

        elif isinstance(gate, CustomGate):
            return self._placeholder(gate, gate.name)

        elif isinstance(gate, TimeDependentGate):
            type_name, expr = gate.type_name, str(gate.parameter_expr)
            axis = next((axis for axis in "XYZ" if axis in type_name), None)
            # Exp(iAt) -> R_A(2t), and A^t -> R_A(π*t), for a time that has a value
            factor = "2" if "Exp" in type_name else "np.pi" if "^" in type_name else None
            if axis and factor and self._is_number(expr):
                return f"R{axis}Gate({factor}*{expr if re.fullmatch(r'-?[0-9.]+', expr) else f'({expr})'})"
            return self._placeholder(gate, f"{type_name}({expr})")

        elif isinstance(gate, OrderGate):
            # OrderGate represents order manipulation (Interleave, Reverse, bit shifts, etc.)
            n_qubits = len(gate.target_qubits) if gate.target_qubits else 1
            order_type = gate.order_type
            if order_type == 'Reverse':
                return f"ReverseBits({n_qubits}).to_gate()"
            elif order_type == 'Interleave':
                return f"Interleave({n_qubits}).to_gate()"
            elif order_type == 'Deinterleave':
                return f"Deinterleave({n_qubits}).to_gate()"
            elif order_type == 'RotateLeft':
                return f"RotateBitsLeft({n_qubits}).to_gate()"
            elif order_type == 'RotateRight':
                return f"RotateBitsRight({n_qubits}).to_gate()"
            return self._placeholder(gate, gate.order_type)

        elif isinstance(gate, ScalarGate):
            # A global phase
            phases = {"i": "np.pi/2", "-i": "-np.pi/2", "√i": "np.pi/4", "√-i": "-np.pi/4", "-√i": "-np.pi/4",
                      "-1": "np.pi", "1": "0"}
            if gate.scalar_type in phases:
                return f"GlobalPhaseGate({phases[gate.scalar_type]})"

        raise ValueError(f"the generator has no Qiskit gate for {_described(gate)}")

    @staticmethod
    def _is_number(expression: str) -> bool:
        """Whether ``expression`` has a value in the script: numbers and ``np.pi``, not ``t``."""
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            return False
        return all(isinstance(node, (ast.Expression, ast.Constant, ast.UnaryOp, ast.BinOp, ast.operator, ast.unaryop,
                                     ast.expr_context))
                   or (isinstance(node, ast.Attribute) and ast.unparse(node) == "np.pi")
                   or (isinstance(node, ast.Name) and node.id == "np") for node in ast.walk(tree))

    def _get_control_state_string(self, control_states: list[ControlState]) -> str:
        """
        Constructs the control state string (e.g., '101') for Qiskit.
        Note: Qiskit expects the control state string to be in the order of the control qubits.
        """
        # Map CONTROL -> '1', ANTI_CONTROL -> '0'
        # Qiskit's ctrl_state string corresponds to the control qubits.
        # If we pass [c0, c1], string '10' means c0 is 1, c1 is 0?
        # Actually Qiskit docs say: "The string is ordered such that the right-most character corresponds to the first control qubit."
        # So we might need to reverse it depending on how we order the list.
        # Let's assume standard order for now and refine if needed.

        chars = []
        for state in control_states:
            if state == ControlState.CONTROL:
                chars.append('1')
            else:
                chars.append('0')

        # If Qiskit expects right-most = first control, and our list is [c_first, ..., c_last]
        # Then we should reverse the string.
        # Example: controls=[q0, q1], states=[1, 0]. q0 is 1, q1 is 0.
        # Qiskit expects '01' where rightmost '1' is for q0.
        return "".join(reversed(chars))
