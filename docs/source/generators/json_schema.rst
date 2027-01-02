JSON Schema Generator
=====================

A `JSON Schema <https://json-schema.org/>`_ of a :doc:`class diagram <../buml_language/model_types/structural>`, to check
JSON data in any language, or the files of a `Smart Data Model <https://smartdatamodels.org/>`_.

What you get
------------

One file, ``json_schema.json``, with a definition for each class and enumeration.

.. code-block:: json
    :force:
    :caption: output/json_schema.json

    "Book": {
        "allOf": [
            {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string"
                    },
                    "pages": {
                        "type": "integer"
                    }
                },
                "required": [
                    "title",
                    "pages"
                ]
            }
        ]
    }

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.json import JSONSchemaGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    JSONSchemaGenerator(library_model).generate()

In the editor: **Generate > Schema > JSON Schema** or **Schema > Smart Data Models**. In a terminal: ``besser generate jsonschema model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``mode``: ``regular`` (default) or ``smart_data``. See `Smart Data Models Generation`_.

What it does not do
-------------------

- **Check OCL constraints.** They are not part of the schema.
- **Require a link.** Association ends are optional whatever their multiplicity, except in an association class.
- **Produce data.** For the objects of an object diagram, see :doc:`json_object`.

From model to schema
--------------------

In the schema of a class:

- **Types**: ``int``, ``float``, ``bool`` and ``str`` are ``integer``, ``number``, ``boolean`` and ``string``. The other
  types are strings with a ``format``: ``date``, ``date-time`` (``datetime``), ``time`` and ``duration`` (``timedelta``,
  such as ``PT1H30M``). Most validators check a format only when asked to. An attribute of type ``any`` accepts every value.
- **Mandatory attributes** are listed in ``required``, except those with a default value and derived ones. Association
  ends are never required, whatever their multiplicity: an end holds the whole other object, so two classes that require
  each other would describe an object that never ends. The exception is an **association class**: ``Enrollment`` requires
  the ``student`` and the ``course`` it links, which need not list their ``enrollments`` in turn.
- **Value ranges** (``min_value`` and ``max_value``) become ``minimum`` and ``maximum``.
- **Multiplicities**: an attribute or an end with several values is an array. Bounds such as ``2..5`` become ``minItems``
  and ``maxItems``.
- **Read-only** attributes have ``readOnly``, and the description of a class or an attribute is its ``description``.
- **Default values** become ``default``. A default that is no value of the attribute's type stops the generation with a message.
  The ``date-time`` and ``time`` formats require a UTC offset: a default without one is written as UTC
  (``2024-01-31T08:30:00Z``).

A larger model, of a mobile network, with a schema for seven classes:

.. literalinclude:: ../../../examples/documentation/json_schema.py
   :language: python

Smart Data Models Generation
-----------------------------

The generator also supports **Smart Data Models** mode, which creates schemas compliant with the `Smart Data Models initiative <https://smartdatamodels.org/>`_. This format is particularly useful for IoT, smart cities, and data interoperability scenarios.

With the ``network_model`` of the example above:

.. code-block:: python
    
    from besser.generators.json import JSONSchemaGenerator

    # Output directory for generated schemas
    output_dir = "output_directory"

    # Create the generator in Smart Data mode
    generator = JSONSchemaGenerator(network_model, output_dir, mode='smart_data')

    # Generate the schemas
    generator.generate()

In Smart Data Models mode, the generator will:

- Create a separate schema file for each class in your model
- Generate schemas that reference the `GSMA-Commons <https://smart-data-models.github.io/data-models/common-schema.json#/definitions/GSMA-Commons>`_ and `Location-Commons <https://smart-data-models.github.io/data-models/common-schema.json#/definitions/Location-Commons>`_ definitions
- Include standard fields like ``id``, ``type``, ``dateCreated``, ``dateModified``, ``location``, and ``address``
- Create example JSON files for each schema
- Generate the required ``ADOPTERS.yaml`` and ``notes.yaml`` files

The output structure for Smart Data Models will be:

.. code-block::

    output/
    ├── NRCellCU/
    │   ├── schema.json
    │   ├── ADOPTERS.yaml
    │   ├── notes.yaml
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    ├── NRCellDU/
    │   ├── schema.json
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    ├── BWP/
    │   ├── schema.json
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    ├── UE/
    │   ├── schema.json
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    ├── PDUSession/
    │   ├── schema.json
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    ├── SynchronizationSignal/
    │   ├── schema.json
    │   └── examples/
    │       ├── example.json
    │       ├── example-normalized.json
    │       ├── example.jsonld
    │       └── example-normalized.jsonld
    └── TDD/
        ├── schema.json
        └── examples/
            ├── example.json
            ├── example-normalized.json
            ├── example.jsonld
            └── example-normalized.jsonld

Each class directory contains:

- **schema.json**: The JSON Schema for the class.
- **ADOPTERS.yaml**: A file listing adopters of that data model.
- **notes.yaml**: A file containing notes about that data model.
- **examples/**: A folder with example files in various formats:
  - `example.json`: A key-value representation of the schema.
  - `example-normalized.json`: An NGSI v2 normalized example.
  - `example.jsonld`: A JSON-LD example with context.
  - `example-normalized.jsonld`: An NGSI-LD normalized example.

The schema and the examples of a class include the attributes and links of its parents.

Note that ``ADOPTERS.yaml`` and ``notes.yaml`` are written **per class**, inside each
class directory — nothing is written to the output root in ``smart_data`` mode.

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) gets ``"maxLength": n`` in
both modes; without one the property has no ``maxLength``.

A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) gets ``"exclusiveMinimum"`` and
``"exclusiveMaximum"`` of minus and plus ``10^(precision - scale)`` in both modes: a number with more digits
before the decimal point does not fit its ``DECIMAL(precision, scale)`` column. Without digits after the point it also gets
``"multipleOf": 1``. A larger ``scale`` is not in the schema: validators compute ``multipleOf`` in binary, where
``19.99 / 0.01`` is not a whole number, so they would refuse ``19.99``. The ``smart_data`` example of such
an attribute is ``3.14`` cut to what the pair holds.

Generator Parameters
--------------------

The ``JSONSchemaGenerator`` constructor accepts the following parameters:

- ``model`` (DomainModel): An instance of the DomainModel class representing the B-UML model.
- ``output_dir`` (str, optional): The output directory where the generated code will be saved. Defaults to ``<<current_directory>>/output`` in ``regular`` mode. In ``smart_data`` mode it is **required** — the per-class directories are created from it directly, so leaving it unset raises a ``TypeError``.
- ``mode`` (str, optional): The generation mode, either ``'regular'`` or ``'smart_data'``. Defaults to ``'regular'``.


Trace Links
-----------

The generator records which lines of its files come from which model element: after ``generate()``,
``generator.traced_files`` lists, per written file, the line ranges rendered from every element that has an
``id`` (as every element drawn in the web editor does). The schema is dumped from a Python structure rather than a
template block, so the ranges are derived from the structure (``besser.generators.json.json_trace``), and the files
are not changed.

- ``regular`` mode, ``json_schema.json``: each class (``class``; it is dumped under both ``properties`` and
  ``definitions``, so it has two ranges), its attributes (``attribute``), navigable association ends
  (``association_end``) with their association (``association``), the generalizations (``generalization``), and each
  enumeration (``enumeration``) with its literals (``literal``). An element's lines lie within its class's.
- ``smart_data`` mode: ``<Class>/schema.json`` and the four ``<Class>/examples/*`` files record the class they were
  generated from as a whole (``sources``), and the ranges of its attributes and association ends. The constant
  ``ADOPTERS.yaml`` and ``notes.yaml`` are left untraced.

``build_generation_trace`` in ``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.
