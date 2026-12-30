Qiskit Generator
================

A `Qiskit <https://www.ibm.com/quantum/qiskit>`_ script for a :doc:`quantum circuit <../buml_language/model_types/quantum>`, which runs the circuit on a simulator or on a
quantum computer.

What you get
------------

One file that builds the circuit, draws it, runs it and prints the counts. A circuit without a measurement is drawn as it is,
and the script then measures every qubit, because only measured qubits give counts.

.. code-block:: python
    :caption: output/qiskit_circuit.py

    qc.append(HGate(), [q[0]])

    qc.append(XGate().control(1, ctrl_state='1'), [q[0], q[1]])

    qc.measure(q[0], c[0])

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.quantum import ClassicalRegister, HadamardGate, Measurement, PauliXGate, QuantumCircuit
    from besser.generators.qiskit import QiskitGenerator

    circuit = QuantumCircuit(name="BellState", qubits=2)
    circuit.add_creg(ClassicalRegister(name="c", size=2))
    circuit.add_operation(HadamardGate(target_qubit=0))
    circuit.add_operation(PauliXGate(target_qubit=1, control_qubits=[0]))   # controlled NOT
    circuit.add_operation(Measurement(target_qubit=0, output_bit=0))
    circuit.add_operation(Measurement(target_qubit=1, output_bit=1))

    QiskitGenerator(circuit).generate()

Run it with ``pip install qiskit qiskit-aer`` and ``python output/qiskit_circuit.py``.

In the editor, open a quantum circuit diagram and choose **Generate > Qiskit Code**. In a terminal:
``besser generate qiskit model.py -o out``.

Options
-------

- ``model``: the circuit.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``backend_type``: where the circuit runs. ``aer_simulator`` (default) is the simulator on your computer, ``fake_backend``
  imitates a real device (of 5 qubits, or of 127 for a larger circuit), and ``ibm_quantum`` is a quantum computer of IBM, for which you need an account.
- ``shots``: how often the circuit runs. Default: 1024.
- ``provider``: ``ibm`` (default) or ``quobly``, see `Providers`_.

What it does not do
-------------------

- **Write every gate.** An arithmetic or custom gate it does not know becomes a comment in the script, and a warning names it.

Providers
---------

``provider`` says who runs the circuit:

* ``ibm`` (default): the backends above.
* ``quobly``: Quobly's Pioneer P10 emulator from the ``quobly-alloy`` package (``pip install quobly-alloy``).
  ``aer_simulator`` runs it without noise and ``fake_backend`` with the noise model of the Pioneer P10.
  Quobly has no hardware backend here: ``ibm_quantum`` with ``quobly`` raises ``ValueError`` (HTTP 400 from
  the editor backend).

Gate Mapping
------------

The generator automatically maps BESSER quantum gates to their Qiskit equivalents:

* **Standard Gates**: ``H``, ``X``, ``Y``, ``Z``, ``S``, ``T``, ``RX``, ``RY``, ``RZ``, ``Phase``, ``Swap`` map directly to Qiskit gates.
* **Controlled Gates**: Controlled versions (e.g., ``CX``, ``CY``, ``CZ``, ``CRX``) are generated using Qiskit's control mechanism.
* **Function Gates**: Nested circuits defined in ``FunctionGate`` are generated as separate Python functions that return a Qiskit instruction, which is then appended to the main circuit.
* **Time-Dependent Gates**: ``X^t`` becomes ``RXGate(np.pi*t)`` and ``Exp(-iXt)`` becomes ``RXGate(2*t)``. The script defines ``t`` (0.5) once, above the circuit; change it there to simulate another time.
* **Controlled Roots and Powers**: ``X^t`` and roots such as ``X^(1/4)`` differ from the rotation by a phase, which matters under a control. The controlled gate is therefore followed by a ``PhaseGate`` on a control wire.
* **Arithmetic & Custom**: Complex gates like ``ArithmeticGate`` or ``CustomGate`` are currently generated as placeholders or specific library calls if supported. An addition or subtraction with as many ``input_qubits`` as target qubits uses ``DraperQFTAdder``; without them (as in the web editor, which draws one register) it is a placeholder.

A qubit that starts in another state than ``|0⟩`` (``circuit.initial_states``, the state in front of a wire in the editor)
is brought there by the gates under ``# Start states``.

An operation that does nothing in the script (a placeholder, a comment) is named in a warning.

Qubits and classical bits are numbered across the registers of the circuit, whatever the registers are called: with
registers ``q`` of 2 qubits and ``anc`` of 1, qubit 2 is ``anc[0]``. An operation on a qubit or bit the circuit does
not have raises ``ValueError``.

Circuits from the editor
------------------------

A gate acts on all the wires it covers in the editor, and the controls of its column apply to it. A column that is no
circuit, such as a gate drawn over another one, is refused with HTTP 400 and a message naming the column and the wire.
A gate that reaches below the last wire adds the wires it needs, up to 16 in all.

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
