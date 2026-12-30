Quantum Metamodel
=================

The Quantum Metamodel allows for the definition of quantum circuits, including quantum registers, classical registers, and a comprehensive set of quantum gates. This metamodel serves as the foundation for modeling quantum algorithms and generating code for quantum computing frameworks like Qiskit.

.. image:: ../../img/quantum_mm.png
  :width: 800
  :alt: Quantum Metamodel
  :align: center

Core Concepts
-------------

* **QuantumCircuit**: The main container for quantum operations. It manages quantum and classical registers and the sequence of operations.
* **QuantumRegister**: A named collection of qubits.
* **ClassicalRegister**: A named collection of classical bits used for storing measurement results.
* **Qubit**: The fundamental unit of quantum information. It starts in ``|0⟩`` unless ``circuit.initial_states`` gives
  its position another state: ``|1⟩``, ``|+⟩``, ``|−⟩``, ``|i⟩`` or ``|−i⟩`` (``INITIAL_STATES``).
* **ClassicalBit**: A unit of classical information.

Supported Gates
---------------

The metamodel supports a wide range of quantum gates, categorized as follows:

Single-Qubit Gates
~~~~~~~~~~~~~~~~~~

* **Pauli Gates**: ``PauliXGate`` (NOT), ``PauliYGate``, ``PauliZGate``
* **Hadamard Gate**: ``HadamardGate`` (Superposition)
* **Phase Gates**: ``SGate`` (Phase $\pi/2$), ``TGate`` (Phase $\pi/4$), ``PhaseGate`` (Arbitrary phase)
* **Rotation Gates**: ``RXGate``, ``RYGate``, ``RZGate`` (Rotation around X, Y, Z axes)
* **Identity**: ``IdentityGate``

Multi-Qubit Gates
~~~~~~~~~~~~~~~~~

* **Controlled Gates**: ``CNOT`` (Controlled-NOT), ``CXGate``, ``CYGate``, ``CZGate``, ``CHGate`` (Controlled-Hadamard), ``CPhaseGate``, ``CRXGate``, ``CRYGate``, ``CRZGate``
* **Swap Gates**: ``SwapGate``, ``iSwapGate``, ``SqrtSwapGate``
* **Two-Qubit Rotations**: ``RXXGate``, ``RYYGate``, ``RZZGate``, ``RZXGate``
* **Bell State**: ``BellGate`` (Bell state preparation)

In the web editor a rotation is shown with its angle, in radians: ``Rx(0.5)``. Without one (``Rx``) the angle is 0.

Advanced Operations
~~~~~~~~~~~~~~~~~~~

* **QFT**: ``QFTGate`` (Quantum Fourier Transform)
* **Arithmetic**: ``ArithmeticGate``, ``ModularArithmeticGate``
* **Comparison**: ``ComparisonGate``
* **Function Gates**: ``FunctionGate`` (Encapsulates a nested quantum circuit as a single gate)
* **Custom Gates**: ``CustomGate`` (User-defined gates)
* **Time-Dependent**: ``TimeDependentGate`` (Gates with time-varying parameters)
* **Display**: ``DisplayOperation`` (Bloch sphere, Density matrix, Probabilities)
* **Measurement**: ``Measurement`` (Measure qubit state into classical bit)
* **Post-Selection**: ``PostSelection``

Example Usage
-------------

.. literalinclude:: ../../../../examples/documentation/quantum_circuit.py
   :language: python

Most gates also take ``control_qubits`` and ``control_states`` (``ControlState.CONTROL`` or
``ControlState.ANTI_CONTROL``), for example ``QFTGate([1, 2, 3], control_qubits=[0])``.
