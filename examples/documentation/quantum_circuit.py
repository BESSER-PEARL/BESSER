"""The quantum circuit of the quantum metamodel page: a Bell state on two qubits."""

from besser.BUML.metamodel.quantum import ClassicalRegister, HadamardGate, Measurement, PauliXGate, QuantumCircuit

# Create a quantum circuit with 2 qubits and 2 classical bits
circuit = QuantumCircuit(name="BellState", qubits=2)
circuit.add_creg(ClassicalRegister(name="c", size=2))

# Add gates; qubits and classical bits are given by their index in the circuit
circuit.add_operation(HadamardGate(target_qubit=0))
circuit.add_operation(PauliXGate(target_qubit=1, control_qubits=[0]))  # controlled NOT

# Measure
circuit.add_operation(Measurement(target_qubit=0, output_bit=0))
circuit.add_operation(Measurement(target_qubit=1, output_bit=1))
