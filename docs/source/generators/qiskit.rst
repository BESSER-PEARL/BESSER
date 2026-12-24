Qiskit Generator
================

The Qiskit Generator transforms a :doc:`Quantum Metamodel <../buml_language/model_types/quantum>` into executable Qiskit Python code. This allows you to design quantum circuits using BESSER and then run them on simulators or real quantum hardware via Qiskit.

Supported Backends
------------------

The generator supports the following backends:

* ``aer_simulator`` (Default): Uses the local Qiskit Aer simulator.
* ``fake_backend``: Uses a fake backend for testing.
* ``ibm_quantum``: Targets IBM Quantum hardware (requires credentials).

Providers
---------

``provider`` says who runs the circuit:

* ``ibm`` (default): the backends above.
* ``quobly``: Quobly's Pioneer P10 emulator from the ``quobly-alloy`` package (``pip install quobly-alloy``).
  ``aer_simulator`` runs it without noise and ``fake_backend`` with the noise model of the Pioneer P10.
  Quobly has no hardware backend here: ``ibm_quantum`` with ``quobly`` raises ``ValueError`` (HTTP 400 from
  the editor backend).

In the web editor the Qiskit dialog offers the provider above the backend.

Gate Mapping
------------

The generator automatically maps BESSER quantum gates to their Qiskit equivalents:

* **Standard Gates**: ``H``, ``X``, ``Y``, ``Z``, ``S``, ``T``, ``RX``, ``RY``, ``RZ``, ``Phase``, ``Swap`` map directly to Qiskit gates.
* **Controlled Gates**: Controlled versions (e.g., ``CX``, ``CY``, ``CZ``, ``CRX``) are generated using Qiskit's control mechanism.
* **Function Gates**: Nested circuits defined in ``FunctionGate`` are generated as separate Python functions that return a Qiskit instruction, which is then appended to the main circuit.
* **Time-Dependent Gates**: ``X^t`` becomes ``RXGate(np.pi*t)`` and ``Exp(-iXt)`` becomes ``RXGate(2*t)``. The script defines ``t`` (0.5) once, above the circuit; change it there to simulate another time.
* **Controlled Roots and Powers**: ``X^t`` and roots such as ``X^(1/4)`` differ from the rotation by a phase, which matters under a control. The controlled gate is therefore followed by a ``PhaseGate`` on a control wire.
* **Arithmetic & Custom**: Complex gates like ``ArithmeticGate`` or ``CustomGate`` are currently generated as placeholders or specific library calls if supported. An addition or subtraction with as many ``input_qubits`` as target qubits uses ``DraperQFTAdder``; without them (as in the web editor, which draws one register) it is a placeholder.

An operation that does nothing in the script (a placeholder, a comment) is named in a warning.

Qubits and classical bits are numbered across the registers of the circuit, whatever the registers are called: with
registers ``q`` of 2 qubits and ``anc`` of 1, qubit 2 is ``anc[0]``. An operation on a qubit or bit the circuit does
not have raises ``ValueError``.

Web Modeling Editor Support
---------------------------

Quantum circuits can also be designed visually in the :doc:`BESSER Web Modeling Editor <../web_editor>`
using the ``QuantumCircuitDiagram`` type. The backend converts the editor JSON to a
``QuantumCircuit`` metamodel instance and passes it to the Qiskit generator. You can generate
Qiskit code directly from the editor by selecting the **Qiskit** generator.

A gate acts on all the wires it covers in the editor, and the controls of its column apply to it. A column that is no
circuit, such as a gate drawn over another one, is refused with HTTP 400 and a message naming the column and the wire.
A gate that reaches below the last wire adds the wires it needs, up to 16 in all.


Usage
-----

To use the Qiskit Generator, you need a populated ``QuantumCircuit`` model.

.. code-block:: python

    from besser.generators.qiskit import QiskitGenerator

    # Assuming 'quantum_circuit_model' is your BESSER QuantumCircuit object
    generator = QiskitGenerator(
        model=quantum_circuit_model,
        backend_type="aer_simulator",
        shots=1024,
        provider="ibm",  # or "quobly"
    )
    generator.generate()

Output
------

The generator produces a Python file (default: ``qiskit_circuit.py``) containing:

1.  **Imports**: Necessary Qiskit modules.
2.  **Function Definitions**: Helper functions for any ``FunctionGate`` used in the circuit.
3.  **Circuit Construction**: Code to initialize registers and apply gates.
4.  **Measurement**: The measurements of the circuit. Without one, the script draws the circuit as it is, says so, and
    measures every qubit at the end, because only measured qubits give counts.
5.  **Execution**: (Optional) Code to execute the circuit on the specified backend.

Trace Links
-----------

After ``generate()``, ``generator.traced_files["qiskit_circuit.py"]`` names the circuit as the source of the file and
lists the line ranges rendered from each quantum register (``quantum_register``), classical register
(``classical_register``), function gate definition (``function_gate``) and operation (``operation``: a gate, a
measurement, an input or a display operation; an operation that expands to several lines, such as an input value,
covers them all) that has an ``id``. A classical register the generator adds for measurements has no region. Elements
without an ``id`` are rendered untraced, and recording the trace does not change the generated file. A circuit drawn
in the web editor has no element ids (its cells have none), so its processor gives each gate the id the editor's
trace knows its cell by, ``<diagram id>:gate:<column>:<wire>`` (a gate over several wires by its first); a circuit
is traced by operation. Its registers get none (the editor draws wires, not registers), so they render untraced. See
:doc:`traceable_generator`.
