JSON Object Generator
=====================

The objects of an :doc:`object model <../buml_language/model_types/object>` as a JSON file, for test data, a first set of records or an example
for another tool. The :doc:`json_schema` describes the shape of such data; this one writes the data.

What you get
------------

One file, named after the object model, with a flat list of objects and the links between them.

.. code-block:: json
    :force:
    :caption: output/LibraryObjects.json

    {
      "id": "alice",
      "class": "Author",
      "attributes": {
        "name": "Alice",
        "age": 30
      },

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import (
        Class, DomainModel, Property, StringType, IntegerType,
        BinaryAssociation, Multiplicity
    )
    from besser.BUML.metamodel.object import (
        ObjectModel, Object, DataValue, AttributeLink, LinkEnd, Link
    )
    from besser.generators.json import JSONObjectGenerator

    # --- Structural model ------------------------------------------------
    name_prop = Property(name="name", type=StringType)
    age_prop = Property(name="age", type=IntegerType)
    author_cls = Class(name="Author", attributes={name_prop, age_prop})

    title_prop = Property(name="title", type=StringType)
    book_cls = Class(name="Book", attributes={title_prop})

    author_end = Property(name="author", type=author_cls, multiplicity=Multiplicity(1, 1))
    book_end = Property(name="books", type=book_cls, multiplicity=Multiplicity(0, "*"))
    writes = BinaryAssociation(name="writes", ends={author_end, book_end})

    domain_model = DomainModel(
        name="Library", types={author_cls, book_cls}, associations={writes}
    )

    # --- Object model (the instances) ------------------------------------
    alice = Object(name="alice", classifier=author_cls, slots=[
        AttributeLink(
            value=DataValue(classifier=StringType, value="Alice", name="v1"),
            attribute=name_prop,
        ),
        AttributeLink(
            value=DataValue(classifier=IntegerType, value=30, name="v2"),
            attribute=age_prop,
        ),
    ])
    book1 = Object(name="book1", classifier=book_cls, slots=[
        AttributeLink(
            value=DataValue(classifier=StringType, value="Python 101", name="v3"),
            attribute=title_prop,
        ),
    ])
    link = Link(name="writes_link", association=writes, connections=[
        LinkEnd(name="author", association_end=author_end, object=alice),
        LinkEnd(name="books", association_end=book_end, object=book1),
    ])

    object_model = ObjectModel(name="LibraryObjects", objects={alice, book1})

    # --- Generate ---------------------------------------------------------
    JSONObjectGenerator(object_model).generate()

In the editor, open an object diagram and choose **Generate >
Data > JSON Object Export**, which downloads ``object_model.json``. In a terminal: ``besser generate jsonobject model.py -o out``.

Options
-------

- ``model``: the object model. A class diagram raises ``TypeError``.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

What it does not do
-------------------

- **Nest objects.** A link is the ``id`` of the other object, so objects that refer to each other in a circle are no problem.
- **Check the objects.** Run ``besser validate``, or **Quality Check** in the editor, before you generate.

Output format
-------------

.. code-block:: json

    {
      "name": "LibraryObjects",
      "objects": [
        {
          "id": "alice",
          "class": "Author",
          "attributes": {
            "name": "Alice",
            "age": 30
          },
          "relationships": {
            "author": [
              "book1"
            ]
          }
        },
        {
          "id": "book1",
          "class": "Book",
          "attributes": {
            "title": "Python 101"
          },
          "relationships": {
            "books": [
              "alice"
            ]
          }
        }
      ]
    }

The document is a flat list rather than a nested tree, so a cycle in your
instance graph cannot produce infinite output:

- ``name`` — the object model's name. A ``description`` key is added when the
  model carries one in its metadata.
- ``objects`` — every object, sorted case-insensitively by name.
- ``id`` — the object's name, and the key other objects reference it by.
- ``class`` — the name of the object's classifier.
- ``attributes`` — one entry per attribute slot. Omitted when the object has
  none.
- ``relationships`` — links to other objects, by ``id``. Omitted when the
  object participates in no link.

.. note::
   Each entry under ``relationships`` is keyed by the name of the **object's
   own** association end (falling back to the association's name when the end
   is unnamed), not by the name of the end it points at. In the example above,
   ``alice`` is attached to the ``author`` end of the ``writes`` association,
   so her link to ``book1`` is listed under ``"author"``.

Value serialisation
-------------------

Attribute values are converted to JSON-native types:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - B-UML value
     - JSON
   * - ``date`` / ``datetime`` / ``time``
     - ISO-8601 string
   * - ``timedelta``
     - number of seconds (float)
   * - Enumeration literal
     - the literal's name, as a string
   * - ``set`` / ``list`` / ``tuple``
     - JSON array (sets are sorted for determinism)
   * - Any other object with a ``name_``
     - that name, as a string
   * - Everything else
     - passed through to ``json.dump`` unchanged

Output is written with ``indent=2`` and ``ensure_ascii=False``, so non-ASCII
text stays readable rather than being escaped.

Trace Links
-----------

The generator is traced at file level only: the traced endpoints link the object diagram to the ``.json`` file it
wrote, but ``traced_files`` stays empty. An ``Object`` of the object metamodel cannot carry an ``id`` (it rejects
attributes that are not slots), so there is no element id to record for the lines of each object.
