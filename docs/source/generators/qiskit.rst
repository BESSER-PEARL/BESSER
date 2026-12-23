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

* **Standard Gates**: ``H``, ``X``, ``Y``, ``Z``, ``S``, ``T``, ``I``, ``RX``, ``RY``, ``RZ``, ``Phase``, ``Swap``, ``iSwap``, ``RXX``, ``RYY``, ``RZZ``, ``RZX`` map directly to Qiskit gates; a square root of Swap and a Bell pair are built from them.
* **Controlled Gates**: Controlled versions (``CNOT``, ``CX``, ``CY``, ``CZ``, ``CH``, ``CPhase``, ``CRX``, ``CRY``, ``CRZ``, and any gate with ``control_qubits``) are generated using Qiskit's control mechanism.
* **Function Gates**: Nested circuits defined in ``FunctionGate`` are generated as separate Python functions that return a Qiskit gate, which is then appended to the main circuit. A measurement or display inside one is left out, with a warning.
* **Arithmetic Gates**: ``Add`` and ``Subtract`` (with as many ``input_qubits`` as targets), ``Increment`` and ``Decrement`` add modulo 2\ :sup:`n`. A ``ModularArithmeticGate`` does the same when its ``modulo`` is that number.
* **Placeholders**: The other arithmetic and comparison gates, a ``CustomGate``, and a time-dependent gate whose expression has no value (``t``) become a named gate that does nothing. A post-selection becomes a comment. The generator logs a warning for each, which ``besser generate`` prints.

Qubits and classical bits are numbered across the registers of the circuit, whatever the registers are called: with
registers ``q`` of 2 qubits and ``anc`` of 1, qubit 2 is ``anc[0]``. An operation on a qubit or bit the circuit does
not have, and one with no Qiskit gate (an unknown ``type_name``, a rotation without an angle), raise ``ValueError``
and nothing is written.

Web Modeling Editor Support
---------------------------

Quantum circuits can also be designed visually in the :doc:`BESSER Web Modeling Editor <../web_editor>`
using the ``QuantumCircuitDiagram`` type. The backend converts the editor JSON to a
``QuantumCircuit`` metamodel instance and passes it to the Qiskit generator. You can generate
Qiskit code directly from the editor by selecting the **Qiskit** generator.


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
4.  **Measurement**: Measurement operations if defined.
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
