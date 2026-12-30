import logging
import os
import re
from typing import Callable, Optional

from besser.generators import GeneratorInterface
from besser.utilities.buml_code_builder.common import _comment_safe, safe_var_name
from besser.utilities.generation_trace import trace_source, traced_environment
from besser.utilities.identifiers import sanitize_identifier
from besser.BUML.metamodel.quantum import (
    QuantumCircuit, ClassicalRegister, PrimitiveGate, ParametricGate, Measurement,
    ControlState, SwapGate, PauliXGate, PauliYGate, PauliZGate,
    HadamardGate, RXGate, RYGate, RZGate, PhaseGate, SGate, TGate,
    QFTGate, SpacerGate, ArithmeticGate, ModularArithmeticGate,
    ComparisonGate, DisplayOperation, InputGate, CustomGate, FunctionGate,
    TimeDependentGate, PhaseGradientGate, OrderGate, ScalarGate, PostSelection,
    PhaseGateZ, IdentityGate, CNOT, CXGate, CYGate, CZGate, CHGate, CPhaseGate, CRXGate, CRYGate, CRZGate,
    RXXGate, RYYGate, RZZGate, RZXGate, BellGate, iSwapGate, SqrtSwapGate
)

logger = logging.getLogger(__name__)

VALID_BACKENDS = {"aer_simulator", "fake_backend", "ibm_quantum"}
# Who runs the circuit: IBM (Qiskit Aer, IBM Quantum) or Quobly's Pioneer emulator (``quobly-alloy``).
VALID_PROVIDERS = {"ibm", "quobly"}

# The functions and classes of the template that a circuit gets when its code uses them.
_HELPERS = ("create_placeholder", "PhaseGradient", "ReverseBits", "Interleave", "Deinterleave", "RotateBitsLeft",
            "RotateBitsRight", "Increment", "Decrement")
# The names the script itself uses once its registers are defined.
_SCRIPT_NAMES = ("qc", "np", "t", "transpile", "print", "range", "list", "super", *_HELPERS)

# Gates whose Qiskit gate is always the same. A gate that controls another one by its class (CXGate) maps to
# that gate: its control qubit is in ``control_qubits`` like any other.
_FIXED_GATES = {
    HadamardGate: "HGate()", CHGate: "HGate()",
    PauliXGate: "XGate()", CNOT: "XGate()", CXGate: "XGate()",
    PauliYGate: "YGate()", CYGate: "YGate()",
    PauliZGate: "ZGate()", CZGate: "ZGate()", PhaseGateZ: "ZGate()",
    SGate: "SGate()", TGate: "TGate()",
    SwapGate: "SwapGate()", iSwapGate: "iSwapGate()", SqrtSwapGate: "SwapGate().power(1/2)",
    SpacerGate: "IGate()", IdentityGate: "IGate()",
}

# Gates whose Qiskit gate takes the angle ``theta``.
_ANGLE_GATES = {
    RXGate: "RXGate", CRXGate: "RXGate", RYGate: "RYGate", CRYGate: "RYGate", RZGate: "RZGate", CRZGate: "RZGate",
    CPhaseGate: "PhaseGate", RXXGate: "RXXGate", RYYGate: "RYYGate", RZZGate: "RZZGate", RZXGate: "RZXGate",
}

# The roots of X and Y that are generated as a rotation by the gate's parameter.
_ROTATION_OF_ROOT = {
    **dict.fromkeys(('X^1_4', 'X^1/4', 'SQRT_SQRT_X', 'X^_1_4', 'X^-1/4', 'SQRT_SQRT_X_DAG'), "RXGate"),
    **dict.fromkeys(('SQRT_Y', 'Y^1/2', 'SQRT_Y_DAG', 'Y^-1/2',
                     'Y^1_4', 'Y^1/4', 'SQRT_SQRT_Y', 'Y^_1_4', 'Y^-1/4', 'SQRT_SQRT_Y_DAG'), "RYGate"),
}

# The global phase of each scalar gate
_SCALAR_PHASES = {
    '1': "0", '-1': "np.pi", 'i': "np.pi/2", '-i': "-np.pi/2", '√i': "np.pi/4", '√-i': "-np.pi/4", '-√i': "-np.pi/4",
}

# The gates that make each start state of a qubit from |0⟩
_PREPARATIONS = {"|0⟩": (), "|1⟩": ("x",), "|+⟩": ("h",), "|−⟩": ("x", "h"), "|i⟩": ("h", "s"), "|−i⟩": ("h", "sdg")}


def _factor(expression: str) -> str:
    """``expression`` as a factor of a product: in parentheses unless it is one number or name."""
    return expression if re.fullmatch(r"-?[\w.]+", expression) else f"({expression})"


class QiskitGenerator(GeneratorInterface):
    """
    Generates Qiskit code from a BESSER QuantumCircuit model.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, ``qiskit_circuit.py`` with the circuit as
            source and the lines rendered from each quantum register, classical register, function gate
            definition and operation (gate, measurement, ...) that has an ``id``.

    ``generate()`` raises ``ValueError`` for an operation on a qubit or classical bit the circuit does not have, and
    names one that does nothing in the script in a logged warning.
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
        self._qubits, self._bits = ([f"{variables[register.name]}[{i}]" for register in registers
                                     for i in range(register.size)] for registers in (self.model.qregs, self.model.cregs))
        # Numbered in order, so that a circuit gives the same script every time
        self._function_numbers = {id(gate): number for number, gate in enumerate(self._function_gates().values(), 1)}

        # Collect function gates to generate their definitions
        function_gates_code = self._generate_function_gates_code()
        operations_code = self._generate_operations_code()

        # Determine which helper classes are needed
        code = "\n".join(function_gates_code + operations_code)
        helper_classes = {helper for helper in _HELPERS if f"{helper}(" in code}

        rendered = template.render(
            circuit=self.model,
            preparation=self._preparation_code(),
            variables=variables,
            function_gates=list(self._function_gates().values()),
            function_gates_code=function_gates_code,
            operations=self.model.operations,
            operations_code=operations_code,
            provider=self.provider,
            backend_type=self.backend_type,
            # The noise of an IBM device that is large enough
            fake_backend="FakeManilaV2" if self.model.num_qubits <= 5 else "FakeSherbrooke",
            shots=self.shots,
            helper_classes=helper_classes,
            has_measurements=has_measurements,
            uses_time=re.search(r"R[XYZ]Gate\((?:2|np\.pi)\*.*\bt\b", code) is not None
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

    @staticmethod
    def _at(positions: list[str], index: int, noun: str, owner: str = "the circuit") -> str:
        """The code of the qubit or classical bit ``index``, which is numbered across the registers."""
        if not 0 <= index < len(positions):
            has = f"{noun}s 0 to {len(positions) - 1}" if positions else f"no {noun}"
            raise ValueError(f"an operation uses {noun} {index}, and {owner} has {has}")
        return positions[index]

    def _qubit(self, index: int) -> str:
        return self._at(self._qubits, index, "qubit")

    def _function_gates(self) -> dict:
        """The unique FunctionGates of the circuit, by key, in the order their definitions are generated:
        one that is nested in another comes first."""
        function_gates = {}

        def collect(operations):
            for op in operations:
                if isinstance(op, FunctionGate):
                    # By id(): gates with the same name can have different implementations.
                    gate_key = f"{op.name}_{id(op)}"
                    if gate_key not in function_gates:
                        collect(self._nested_operations(op))
                        function_gates[gate_key] = op

        collect(self.model.operations)
        return function_gates

    @staticmethod
    def _nested_operations(gate) -> list:
        """The operations a FunctionGate is defined by."""
        if gate.definition and gate.definition.circuit:
            return gate.definition.circuit.operations
        return gate.gates

    def _function_name(self, gate) -> str:
        """The name of the generated function that builds a FunctionGate."""
        return f"_function_gate_{safe_var_name(gate.name, lowercase=False)}_{self._function_numbers[id(gate)]}"

    def _is_empty_function(self, gate) -> bool:
        """Whether nothing in a FunctionGate acts on its qubits. Qiskit cannot control such a gate."""
        return all(self._has_no_effect(nested) for nested in self._nested_operations(gate))

    def _has_no_effect(self, op) -> bool:
        if isinstance(op, FunctionGate):
            return self._is_empty_function(op)
        code = self._get_nested_gate_code(op)
        return code.startswith("#") or "create_placeholder(" in code or "IGate()" in code

    def _generate_function_gates_code(self) -> list[str]:
        """
        Generates function definitions for all FunctionGates in the circuit.
        Returns a list of Python function definitions.
        """
        function_gates = self._function_gates()

        # A gate that is controlled, or part of one that is, must be a Qiskit Gate: only a Gate has control().
        controlled = set()
        for gate in reversed(list(function_gates.values())):
            if gate.control_qubits or id(gate) in controlled:
                controlled.add(id(gate))
                controlled.update(id(nested) for nested in self._nested_operations(gate))

        # Generate function definitions
        functions = []
        for gate in function_gates.values():
            own_qubits = [str(index) for index in range(len(gate.target_qubits))]
            as_gate = id(gate) in controlled
            func_lines = [
                f"def {self._function_name(gate)}(num_qubits):",
                f"    {f'Custom gate: {gate.name}'!r}",
                f"    qc_func = QuantumCircuit(num_qubits, name={gate.name!r})"
            ]

            # Add nested gates
            for nested_gate in self._nested_operations(gate):
                func_lines += [f"    {line}" for line in self._description(nested_gate)]
                if as_gate and self._has_no_effect(nested_gate):
                    self._warn_left_out(nested_gate, self._get_nested_gate_code(nested_gate))
                    func_lines.append(f"    # No operation: {_comment_safe(nested_gate.name)}")
                    continue
                code = self._get_nested_gate_code(nested_gate)
                self._warn_left_out(nested_gate, code)
                if not code.startswith("#"):
                    for index in (*nested_gate.control_qubits, *getattr(nested_gate, "input_qubits", []),
                                  *nested_gate.target_qubits):
                        self._at(own_qubits, index, "qubit", f"the function '{gate.name}'")
                if as_gate:
                    code = code.replace(".to_instruction()", ".to_gate()")
                for line in code.split("\n"):
                    func_lines.append(f"    {line}")

            func_lines.append(f"    return qc_func.{'to_gate' if as_gate else 'to_instruction'}()")
            func_lines.append("")  # Empty line after function

            functions.append("\n".join(func_lines))

        return functions

    def _get_nested_gate_code(self, gate) -> str:
        """Generate Qiskit code for gates inside a FunctionGate."""
        if isinstance(gate, (Measurement, DisplayOperation, PostSelection)):
            return f"# Not possible inside a gate: {_comment_safe(gate.name)}"
        # The short form of the common gates
        method = {
            HadamardGate: "h", PauliXGate: "x", PauliYGate: "y", PauliZGate: "z", SGate: "s", TGate: "t",
            SwapGate: "swap", RXGate: "rx", RYGate: "ry", RZGate: "rz", PhaseGate: "p",
        }.get(type(gate))
        qubits = ", ".join(str(qubit) for qubit in gate.control_qubits + gate.target_qubits)
        if method and not gate.control_qubits:
            angle = gate.parameter if method == "p" else getattr(gate, "theta", None)
            return f"qc_func.{method}({qubits})" if angle is None else f"qc_func.{method}({angle}, {qubits})"
        if method in ("x", "y", "z") and gate.control_states == [ControlState.CONTROL]:
            return f"qc_func.c{method}({qubits})"
        return self._map_operation(gate, "qc_func", str)

    def _preparation_code(self) -> list[str]:
        """The lines that bring each qubit from ``|0⟩``, where Qiskit starts, to its start state."""
        return [f"qc.{gate}({self._qubit(index)})" for index, state in enumerate(self.model.initial_states)
                for gate in _PREPARATIONS[state]]

    def _generate_operations_code(self) -> list[str]:
        """
        Generates the list of Qiskit code lines for the circuit operations.
        """
        lines = []
        for op in self.model.operations:
            line = self._map_operation(op)
            if line.startswith("qc.save_") and line in lines:
                line = f"{line[:-1]}label='display_{len(lines)}')"  # Aer refuses two results of one name
            self._warn_left_out(op, line)
            lines.append(line)
        return ["\n".join([*self._description(op), line]) for op, line in zip(self.model.operations, lines)]

    @staticmethod
    def _description(op) -> list[str]:
        """The description of an operation as a comment line, none without one. The editor's converter describes a gate
        that has lost something, such as an angle it cannot read."""
        description = op.metadata.description if op.metadata else None
        return [f"# {_comment_safe(description)}"] if description else []

    @staticmethod
    def _warn_left_out(op, line: str) -> None:
        if line.startswith("# Not saved"):
            reason = "only aer_simulator saves the state of the qubits"
        elif line.startswith(("# Unsupported", "# Not possible", "# PostSelection")) or "create_placeholder(" in line:
            reason = "the generator has no Qiskit gate for it"
        else:
            return
        logger.warning("%s '%s' does nothing in the script: %s", type(op).__name__, op.name, reason)

    def _map_operation(self, op, circuit: str = "qc",
                       qubit: Optional[Callable[[int], str]] = None) -> str:
        """
        Maps a single QuantumOperation to a Qiskit code line.

        Args:
            op: The operation.
            circuit: The variable of the Qiskit circuit it is added to.
            qubit: How the qubit of a number is written in that circuit, by default with its register.
        """
        qubit = qubit or self._qubit

        # Handle Measurement
        if isinstance(op, Measurement):
            target = self._qubit(op.target_qubits[0])
            output = self._at(self._bits, op.output_bit if op.output_bit is not None else op.target_qubits[0],
                              "classical bit")
            # The other bases are turned into the standard one (Z): H for X, S†H for Y
            turn = {"X": f"qc.h({target}); ", "Y": f"qc.sdg({target}); qc.h({target}); "}
            return f"{turn.get(op.basis, '')}qc.measure({target}, {output})"

        # Handle InputGate (State Initialization)
        if isinstance(op, InputGate):
            cmds = []
            if op.value is not None:
                try:
                    val = int(op.value)
                except ValueError:
                    raise ValueError(f"the value {op.value!r} of {op.input_type} is not a whole number") from None
                for i, target in enumerate(op.target_qubits):
                    if (val >> i) & 1:
                        cmds.append(f"{circuit}.x({qubit(target)})")
            if not cmds:
                return f"# Input {_comment_safe(op.input_type)} (No value set)"
            return "\n".join(cmds)

        # Handle DisplayOperation (Direct call on qc)
        if isinstance(op, DisplayOperation):
            return self._get_base_gate_code(op)

        if isinstance(op, BellGate):
            # The Bell state is prepared by two gates
            first, second = op.target_qubits
            return "\n".join(self._map_operation(gate, circuit, qubit) for gate in (
                HadamardGate(first, op.control_qubits, op.control_states),
                PauliXGate(second, [*op.control_qubits, first], [*op.control_states, ControlState.CONTROL]),
            ))

        if isinstance(op, ScalarGate) and op.control_qubits and op.scalar_type in _SCALAR_PHASES:
            return self._controlled_phase(op, _SCALAR_PHASES[op.scalar_type], circuit, qubit)

        # Handle Gates
        # Some gates have input_qubits (Arithmetic, Comparison, etc.)
        gate_qubits = [*getattr(op, 'input_qubits', []), *op.target_qubits]
        gate_code = self._get_base_gate_code(op)

        # A comment stands for an operation that Qiskit has no gate for
        if gate_code.startswith("#"):
            return gate_code

        # Construct qubit list: controls + inputs + targets
        qubit_indices = [*op.control_qubits, *gate_qubits]

        # Apply Controls
        if op.control_qubits:
            placeholder = re.fullmatch(r"(create_placeholder\(.*), \d+\)", gate_code)
            if placeholder or (isinstance(op, FunctionGate) and self._is_empty_function(op)):
                # Nothing to control: the box covers the controls too
                name = placeholder.group(1) if placeholder else f"create_placeholder({op.name!r}"
                gate_code = f"{name}, {len(qubit_indices)})"
            elif gate_code == "IGate()":
                qubit_indices = gate_qubits
            else:
                ctrl_state = self._get_control_state_string(op.control_states)
                # .control(num_ctrl_qubits, label=None, ctrl_state=None), which only a Gate has
                gate_code = gate_code.replace(".to_instruction()", ".to_gate()")
                gate_code = f"{gate_code}.control({len(op.control_qubits)}, ctrl_state='{ctrl_state}')"

        # Append to circuit
        # qc.append(gate, [q[c1], q[c2], ..., q[t1], ...])
        qubit_args = ", ".join(qubit(i) for i in qubit_indices)
        if gate_code == "IGate()" and len(qubit_indices) > 1:
            qubit_args = f"[{qubit_args}]"  # The gate on each of the qubits

        line = f"{circuit}.append({gate_code}, [{qubit_args}])"
        phase = self._left_out_phase(op)
        if phase and op.control_qubits:
            return f"{line}\n{self._controlled_phase(op, phase, circuit, qubit)}"
        if phase and circuit != "qc":
            # The function that holds the gate can be controlled
            return f"{line}\n{circuit}.append(GlobalPhaseGate({phase}), [])"
        return line

    def _controlled_phase(self, op, phase, circuit, qubit) -> str:
        """The code of a global phase under the controls of ``op``: a phase gate on one of them (an anti-control
        between two X gates)."""
        controls = sorted(zip(op.control_qubits, op.control_states), key=lambda c: c[1] == ControlState.CONTROL)
        others, (target, state) = controls[:-1], controls[-1]
        gate = PhaseGate(target, phase, [c[0] for c in others], [c[1] for c in others])
        flip = [] if state == ControlState.CONTROL else [PauliXGate(target)]
        return "\n".join(self._map_operation(part, circuit, qubit) for part in [*flip, gate, *flip])

    @staticmethod
    def _left_out_phase(op):
        """The phase between a root or power of a Pauli gate and the rotation it is generated as, None for other
        gates: X^t is RX(pi*t) times exp(i*pi*t/2). It only has an effect under a control."""
        if isinstance(op, ParametricGate) and op.type_name in _ROTATION_OF_ROOT:
            return op.parameter / 2
        if isinstance(op, TimeDependentGate) and re.match(r"[XYZ]\^", op.type_name):
            return f"np.pi*{_factor(op.parameter_expr)}/2"
        return None

    def _get_base_gate_code(self, gate) -> str:
        """
        Returns the Qiskit object creation code for the base gate (without controls).
        """
        n_qubits = len(gate.target_qubits)

        # Handle specific gate classes first
        if type(gate) in _FIXED_GATES:
            return _FIXED_GATES[type(gate)]
        elif type(gate) in _ANGLE_GATES:
            if gate.theta is None:
                raise ValueError(f"{type(gate).__name__} on qubits {gate.target_qubits} has no angle: set its theta")
            return f"{_ANGLE_GATES[type(gate)]}({gate.theta})"
        elif isinstance(gate, PhaseGate):
            return f"PhaseGate({gate.parameter})"

        # Handle FunctionGate by creating a custom gate from nested circuit
        elif isinstance(gate, FunctionGate):
            return f"{self._function_name(gate)}({n_qubits})"

        elif isinstance(gate, PrimitiveGate):
            if gate.type_name == 'H':
                return "HGate()"
            if gate.type_name == 'X':
                return "XGate()"
            if gate.type_name == 'Y':
                return "YGate()"
            if gate.type_name == 'Z':
                return "ZGate()"
            if gate.type_name == 'S':
                return "SGate()"
            if gate.type_name == 'T':
                return "TGate()"
            if gate.type_name == 'SWAP':
                return "SwapGate()"
            # Add more primitives as needed
            return f"# Unsupported Primitive: {_comment_safe(gate.type_name)}"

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
            # Eighth turns
            if gate.type_name == 'T_DAG':
                return "TdgGate()"
            if gate.type_name in _ROTATION_OF_ROOT:
                return f"{_ROTATION_OF_ROOT[gate.type_name]}({param})"
            return f"# Unsupported Parametric: {_comment_safe(gate.type_name)}"

        elif isinstance(gate, QFTGate):
            # QFT(num_qubits, approximation_degree=0, do_swaps=True, inverse=False, insert_barriers=False, name='qft')
            inverse_str = ", inverse=True" if gate.inverse else ""
            return f"QFT({len(gate.target_qubits)}{inverse_str}).to_instruction()"

        elif isinstance(gate, PhaseGradientGate):
            # Use the class defined in the template
            inverse_str = ", inverse=True" if gate.inverse else ""
            return f"PhaseGradient({len(gate.target_qubits)}{inverse_str}).to_instruction()"

        elif isinstance(gate, ModularArithmeticGate) and gate.modulo != 2 ** n_qubits:
            name = f"{gate.operation_type}_mod_{gate.modulo}"
            return f"create_placeholder({name!r}, {len(gate.input_qubits) + n_qubits})"

        elif isinstance(gate, ArithmeticGate):
            # Map to known arithmetic gate implementations
            op_type = gate.operation_type
            n_inputs = len(gate.input_qubits)
            if op_type == 'Increment' and not n_inputs:
                return f"Increment({n_qubits}).to_instruction()"
            elif op_type == 'Decrement' and not n_inputs:
                return f"Decrement({n_qubits}).to_instruction()"
            # Qiskit's adder has two registers of n qubits, its multiplier two of n and one of 2n for the product
            elif op_type == 'Add' and n_inputs == n_qubits:
                return f"DraperQFTAdder({n_qubits}, kind='fixed').to_instruction()"
            elif op_type == 'Subtract' and n_inputs == n_qubits:
                # Subtraction can be done with inverse adder
                return f"DraperQFTAdder({n_qubits}, kind='fixed').inverse().to_instruction()"
            elif op_type == 'Multiply' and n_inputs == n_qubits and n_qubits % 2 == 0:
                return f"RGQFTMultiplier({n_qubits // 2}).to_instruction()"
            return f"create_placeholder({op_type!r}, {n_inputs + n_qubits})"

        elif isinstance(gate, ComparisonGate):
            # Qiskit's IntegerComparator needs a fixed value, which the gate does not have
            return f"create_placeholder({gate.operation!r}, {len(gate.input_qubits) + n_qubits})"

        elif isinstance(gate, CustomGate):
            # In a full implementation, we would generate the definition as a Gate/Instruction
            # For now, we create an opaque instruction with the name
            return f"create_placeholder({gate.name!r}, {n_qubits})"

        elif isinstance(gate, TimeDependentGate):
            # Map time-dependent gates to parametric rotations where possible
            type_name = gate.type_name
            expr = _factor(gate.parameter_expr)
            # Exp(-iXt), also named EXP_X, is RX(2t), and X^t is RX(π*t)
            exponential = re.fullmatch(r"(?:EXP_|Exp\(-?i)([XYZ])(?:t\))?", type_name)
            power = re.match(r"([XYZ])\^", type_name)
            if exponential:
                # Older exported models hold the whole formula, exp(iXt), as the expression
                angle = "t" if gate.parameter_expr.startswith("exp(") else expr
                return f"R{exponential.group(1)}Gate(2*{angle})"
            elif power:
                return f"R{power.group(1)}Gate(np.pi*{expr})"
            return f"create_placeholder({f'{type_name}({gate.parameter_expr})'!r}, {n_qubits})"

        elif isinstance(gate, DisplayOperation):
            if "Bloch" in gate.display_type or "State" in gate.display_type:
                save = "qc.save_statevector()"
            elif "Density" in gate.display_type:
                save = "qc.save_density_matrix()"
            elif "Prob" in gate.display_type:
                save = "qc.save_probabilities()"
            else:
                return f"# Display: {_comment_safe(gate.display_type)}"
            # Only the plain AerSimulator has the save functions, and they need a qubit
            if self.provider == "ibm" and self.backend_type == "aer_simulator" and self.model.num_qubits:
                return save
            return f"# Not saved on this backend: {_comment_safe(gate.display_type)}"

        elif isinstance(gate, InputGate):
            # InputGate logic is handled in _map_operation because it might involve multiple gates (X)
            # Here we return a marker or pass
            return "IGate()"

        elif isinstance(gate, OrderGate):
            # OrderGate represents order manipulation (Interleave, Reverse, bit shifts, etc.)
            order_type = gate.order_type
            if order_type == 'Reverse':
                return f"ReverseBits({n_qubits}).to_instruction()"
            elif order_type == 'Interleave':
                return f"Interleave({n_qubits}).to_instruction()"
            elif order_type == 'Deinterleave':
                return f"Deinterleave({n_qubits}).to_instruction()"
            elif order_type == 'RotateLeft':
                return f"RotateBitsLeft({n_qubits}).to_instruction()"
            elif order_type == 'RotateRight':
                return f"RotateBitsRight({n_qubits}).to_instruction()"
            return f"create_placeholder({gate.order_type!r}, {n_qubits})"

        elif isinstance(gate, ScalarGate):
            # In Qiskit, a global phase is a gate on no qubits
            if gate.scalar_type in _SCALAR_PHASES:
                return f"GlobalPhaseGate({_SCALAR_PHASES[gate.scalar_type]})"
            return f"# Unsupported scalar: {_comment_safe(gate.scalar_type)}"

        elif isinstance(gate, PostSelection):
            # PostSelection is a measurement-based selection, not a standard gate
            # Create a comment with the expected state information
            return f"# PostSelection: measure qubit in basis {gate.basis}, expect value {gate.value}"

        # Fallback for other types
        return f"# Unsupported Gate Type: {type(gate).__name__}"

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
