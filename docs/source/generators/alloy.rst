Alloy Specifications Generator
==============================

An `Alloy specification <https://alloytools.org/>`_ of a :doc:`class diagram <../buml_language/model_types/structural>` and its
OCL invariants, to find out whether objects that respect all the rules can exist.

What you get
------------

``model.als``, with the modules it opens (``strings.als`` here) beside it. Each class is a signature with a field for each
attribute and association end; multiplicities and invariants are facts; the ``run`` command searches for an example.

.. code-block:: alloy
    :caption: output/model.als

    sig Book {
      Book_pages: Int,
      Book_title: Str
    }

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.alloy import AlloyGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    AlloyGenerator(library_model).generate(scope=3)

With ``scope=3`` Alloy searches with up to 3 objects of each class. Most readers do not need this file itself: the
:doc:`object diagram generator <../utilities/object_diagram_generator>` runs it for you and draws the example it finds, and in the
editor **Quality Check > Semantic check** does the same. :doc:`../examples/semantic_check_example` is a complete walk.

In the editor: **Generate > Formal Methods > Alloy Specification**. In a terminal: ``besser generate alloy model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

``generate()`` takes:

- ``scope``: the number of objects of each class to search for. Default: 5.
- ``seed``: the seed of the random dates in the specification. Default: 0.

After ``generate``, ``get_specification_path()`` returns the path of ``model.als``, and
``get_scopes()`` describes the bounds, e.g. "5 objects per class, integers in [-16, 15] and 5 strings".

What it does not do
-------------------

- **Prove that a model is right.** It looks for an example with the number of objects you give; a larger one may
  exist when it finds none.
- **Translate every model.** It raises an ``AlloyTranslationError`` instead of writing something inexact: see
  `Unsupported Features`_.

OCL Invariants
--------------

For each OCL invariant, the generator adds a ``fact`` to the Alloy specification. For example, in our
:doc:`../examples/library_example` we can define an OCL invariant on ``Book`` to enforce that the
number of pages on any book is greater than 10:

.. code-block:: python

    from besser.BUML.metamodel.structural import Constraint

    inv1: Constraint = Constraint(
        name="inv1",
        context=book,
        expression="context Book inv inv1: self.pages > 10",
        language="OCL"
    )

    library_model.constraints = {inv1}

The specification then includes the following fact:

.. code-block:: alloy

    fact { all self:this/Book|(self.Book_pages > 10) }

Unsupported Features
--------------------

Supported attribute types are ``bool``, enumerations, integers with a relatively small bitwidth, and ``date`` and
``str``, which are uninterpreted: they can only be compared with ``=`` and ``<>``.

The following features are not supported yet:

- Association classes.
- Multiple inheritance.
- Associations with more than two ends.
- Attributes with several values (a multiplicity upper bound above 1).
- Attributes of type ``float``, ``datetime``, ``time``, ``timedelta`` or ``any``, and reals in OCL.
- OCL operations on strings and dates other than ``=`` and ``<>``.
- Enumeration literals in OCL (``Enum::Literal``).
- OCL type operations (``oclIsKindOf``, ``oclIsTypeOf``, ``oclAsType``) on collections.
- OCL iterators without iterator variables (except ``closure``), and ``select``, ``reject`` or ``collect`` with
  several.
- ``size()``, ``=`` and ``<>`` on OCL Bags: use ``asSet()`` first.
- ``includes``, ``excludes`` and ``collect`` of arithmetic on optional values.
- Negations of comparisons on optional values: a missing value makes them true.
