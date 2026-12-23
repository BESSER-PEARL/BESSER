Editing a process, a network, a circuit, ...
============================================

``besser model`` changes a ``.py`` model file in place, one command per change. Domain models, screens and agents
have operations of their own (see :doc:`../cli`). The kinds ``object``, ``bpmn``, ``feature``, ``component``,
``uml_deployment``, ``deployment``, ``kg``, ``nn`` and ``quantum`` share five:

.. code-block:: text

    add-element CLASS [NAME] [OPTION=VALUE...] [--in ELEMENT] [--as ROLE] [--before ELEMENT]
    set-element ELEMENT OPTION=VALUE...
    connect FROM TO [OPTION=VALUE...] [--as KIND]
    rename ELEMENT NEW_NAME
    remove ELEMENT

``CLASS`` is a class of the metamodel and the options are its constructor's arguments: ``besser schema bpmn``
lists both.

.. code-block:: console

    $ besser new order.py --kind bpmn
    $ besser model add-element Task "Pack order" task_type=manual -f order.py
    order.py: added Task 'Pack order' to Process 'Order handling'
    $ besser model connect "Ship order" "Pack order" name=paid -f order.py
    order.py: connected Ship order to Pack order (SequenceFlow paid)
    $ besser model set-element "Pack order" task_type=user -f order.py
    order.py: Task 'Pack order': task_type=user
    $ besser model rename "Pack order" "Wrap order" -f order.py
    order.py: renamed Task 'Pack order' to 'Wrap order'
    $ besser model remove "Ship order" -f order.py
    order.py: removed Task 'Ship order' and SequenceFlow 'yes', SequenceFlow Ship order:Order shipped, SequenceFlow 'paid'

Only the lines of the change are written, in the style of the file: comments and layout stay. The file is written
when the result loads, holds exactly the change and is as valid as before; otherwise the exit status is 1 or 2 and
the file is as it was. Several changes are written together with ``besser model batch``.

Naming an element
-----------------

- its name (in a knowledge graph its id, or a label that only one node has);
- ``FROM:TO`` for an edge: ``remove "Ship order:Order shipped"``;
- ``CLASS`` for an element without a name, ``CLASS.2`` for the second one: ``Configuration``, ``Measurement.1``;
- ``CLASS.NAME`` or ``OWNER.NAME`` when several elements have the name. The error lists what to write.

``besser info`` lists the elements under these names, with their class and what holds them:

.. code-block:: console

    $ besser info circuit.py
    circuit.py: 1 model
      bell_state (QuantumCircuit 'BellState'): 1 creg, 4 operations, 1 qreg
        cregs (ClassicalRegister): c
        operations: HadamardGate, PauliXGate, Measurement.1, Measurement.2
        qregs (QuantumRegister): q
    $ besser info features.py
    features.py: 1 model
      e_reader_features (FeatureModel 'EReaderFeatures'): 3 mandatory, 2 optional, 2 or, 2 alternative
        root feature (Feature): EReader
        mandatory of EReader (Feature): Screen, Storage, UserProfile
        optional of EReader (Feature): Connectivity, FrontLight
        alternative of Screen (Feature): EInk, LCD
        or of Connectivity (Feature): WiFi, Cellular

Of a collection of more than 50 elements it gives the number; ``--all`` lists them (with ``--json`` too).

Values
------

Numbers, ``true`` and ``false``, the literals of an enumeration and the names of other elements are written as they
are; several are separated by commas (``metrics=accuracy,f1-score``); a part of a value takes a dot
(``resources_limit.cpu=700``); ``none`` leaves an option out, so that it has its default again. An unknown option or
value is an error with the valid ones:

.. code-block:: console

    $ besser model add-element Task Weigh task_type=robot -f order.py
    error: add-element Task Weigh task_type=robot: task_type=robot: write one of DEFAULT, USER, SERVICE, SEND, RECEIVE, MANUAL, BUSINESS_RULE, SCRIPT (order.py not changed)

By kind
-------

Each on the starter of its kind (``besser new model.py --kind nn``); without ``-f`` the file is ``model.py``, or the
model of the project's ``besser.toml``.

.. code-block:: console

    $ besser model add-element LinearLayer extra in_features=64 out_features=32 actv_func=relu --before output
    $ besser model set-element Configuration epochs=20 metrics=accuracy,f1-score
    $ besser model add-element PauliZGate target_qubit=1 --before Measurement.1
    $ besser model add-element Artifact redis locality=external --in DatabaseServer
    $ besser model connect PaymentGateway LoanAPI --as InterfaceRequired
    $ besser model connect jane_austen Person label=type
    $ besser model add-element Feature Audio --in EReader --as mandatory
    $ besser model connect Screen Storage --as alternative
    $ besser model add-element Feature MP3 FLAC --in Audio --as or
    $ besser model add-element Book persuasion title=Persuasion pages=249 release=1817-12-20 library=city_library

- ``bpmn``: a flow between two processes is a message flow and needs a collaboration. A node added ``--in`` a lane is
  a node of the process too.
- ``feature``: ``connect PARENT CHILD`` moves a feature; ``--as`` is ``mandatory``, ``optional`` (the default), ``or``
  or ``alternative``. A group has two features or more, so the first operation on one names them together:
  ``add-element Feature MP3 FLAC --in Audio --as or`` for new features, ``connect Audio FrontLight WiFi --as or`` for
  features the model has. Later ones join the group.
- ``object``: ``CLASS`` is a class of the domain model, the options are its attributes and association ends. A link
  the class requires is given with ``add-element``.
- ``deployment``, ``nn`` and ``quantum`` have no edges: an option refers to the other element
  (``set-element library_service application=billing``), a layer follows the one above it (``--before``), a gate acts
  on the qubits of its options.

Removing
--------

``remove`` takes the edges of an element and what only it holds along. It refuses to leave a reference to nothing:

.. code-block:: console

    $ besser model remove library_app -f cloud.py
    error: remove library_app: Container 'library_container' uses Application 'library_app' (application): give it another with 'besser model set-element library_container application=...', or remove it first (cloud.py not changed)

What a loop or a function of the file builds is not edited: the error names its line.
