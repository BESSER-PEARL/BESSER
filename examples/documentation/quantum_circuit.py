"""The quantum circuit of the quantum metamodel page: a Bell state on two qubits."""

from besser.BUML.metamodel.quantum import CNOT, ClassicalRegister, HadamardGate, Measurement, QuantumCircuit

# Create a quantum circuit with 2 qubits and 2 classical bits
circuit = QuantumCircuit(name="BellState", qubits=2)
circuit.add_creg(ClassicalRegister(name="c", size=2))

# Add gates; qubits and classical bits are given by their index in the circuit
circuit.add_operation(HadamardGate(target_qubit=0))
circuit.add_operation(CNOT(control_qubit=0, target_qubit=1))

# Measure
circuit.add_operation(Measurement(target_qubit=0, output_bit=0))
circuit.add_operation(Measurement(target_qubit=1, output_bit=1))
