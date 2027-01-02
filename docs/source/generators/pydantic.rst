Pydantic Classes Generator
==========================

`Pydantic <https://docs.pydantic.dev/>`_ classes that check data against a :doc:`class diagram
<../buml_language/model_types/structural>`: types, required values, value ranges and OCL constraints.

What you get
------------

One file, ``pydantic_classes.py``. The :doc:`rest_api` and :doc:`backend` generators use the same classes to check what a
client sends.

.. code-block:: python
    :caption: output/pydantic_classes.py

    class Book(BaseModel):
        pages: int
        title: str
        id: int  # id created

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.pydantic_classes import PydanticGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    PydanticGenerator(library_model).generate()

In the editor: **Generate > Schema > Pydantic Models**. In a terminal: ``besser generate pydantic model.py -o out``.

A constraint of the model becomes a check. With ``context Book inv: self.pages > 10``, a book of 3 pages is refused with
*pages must be > 10*: see `OCL Constraint Validation`_.

Options
-------

- ``model``: the class diagram.
- ``backend``: write ``<Class>Create`` classes for the body of an API request, without the fields the server sets. Default:
  ``False``. See `Classes for an API`_.
- ``nested_creations``: with ``backend=True``, a many-to-many end takes a new object as well as the id of an existing one.
  Default: ``False``.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

``rules_checked_at_commit`` is for the :doc:`backend` generator, which checks more rules itself.

What it does not do
-------------------

- **Hold linked objects.** A link is the id of the other object, or a list of ids.
- **Check rules over several objects**, such as *a library has at most 100 books*. The file has a ``# TODO`` comment instead.
  The :doc:`backend` generator checks many of them before it saves.
- **Store data.** See :doc:`alchemy` and :doc:`backend`.

Classes for an API
------------------

.. versionchanged:: 8.0.0
   With ``backend=True``, the ``<Class>Create`` schemas no longer contain
   fields the server owns: an attribute named ``id`` that is not a declared
   primary key, the ``createdAt`` / ``updatedAt`` timestamps (of type ``date`` or
   ``datetime``; one of another type is sent by the client), and attributes
   marked ``is_derived``. A declared primary key (``is_id=True``) is
   client-supplied and always stays in the schema. On the non-owning side of a
   one-to-one association the Create schema has no field for the link, and
   relationship fields are typed after the referenced primary key rather than
   always ``int``.

   A ``default_value`` is now coerced to the attribute's type and emitted as a
   literal. A default that cannot be coerced (for example ``"abc"`` for an
   ``int``), an empty default for a non-string type, or an enumeration default
   that names none of its literals raises ``InvalidDefaultValueError`` at
   generation time. See the :doc:`release notes </releases/v8/v8.0.0>`.

   A ``date``, ``datetime`` or ``time`` default that is not ISO text (``now``, ``31/01/2026``) is left out with
   a warning in the log; see :doc:`alchemy`.

With ``backend=True``, a required ``str`` attribute (one that is not optional) rejects an empty or
whitespace-only value: each ``<Class>Create`` schema has a ``field_validator`` named
``validate_<Class>_text_not_blank`` for its own required ``str`` fields, and so does the
``<AssociationClass>LinkCreate`` payload of a link created from an association end. The value is kept as sent,
not stripped. Optional ``str`` attributes accept any value, and the classes generated without
``backend`` are unchanged.

With ``backend=True``, ``<AssociationClass>LinkCreate`` also has the defaults of the association class's attributes
and the validators of its rules and value ranges, except a rule that reads an association end: a link payload
carries the attributes and the id of the linked record.

With ``backend=True``, ``nested_creations=True`` (off by default) lets the many-to-many association
ends of a ``<Class>Create`` schema take a new object as well as the id of an existing one. The generated backend does not store
such an object in every request: see the known limits in :doc:`backend`.

An attribute with several values (``tags: str [1..3]``) is a list that holds between one and three values. A list of
linked records checks its multiplicity the same way; with ``backend=True`` it checks the most, and the router the least.
Without ``backend``, creating an object of an abstract class raises ``TypeError``.

.. versionchanged:: 9.1.0
   An attribute with several values took one, and the number of links was not checked.

Association Classes
-------------------

Without ``backend``, an association class such as ``Enrollment`` on the association between ``Student`` and ``Course``
has a required field for each of the two objects it links, named after the ends (``student: "Student"``), and each
linked class an optional list of its links (``enrollments``). The names follow the rules of the
:ref:`Python classes <python_association_classes>`. That two objects are linked once is not checked: a schema sees one
object at a time. With ``backend=True`` the links are ids and ``<AssociationClass>LinkCreate`` payloads, as before.

.. versionchanged:: 9.1.0
   The two required fields and the list of links are new.

OCL Constraint Validation
-------------------------

The Pydantic generator automatically generates field validators from OCL (Object Constraint Language) invariant 
constraints defined in your B-UML model. This provides automatic validation of data at the API level.

Defining OCL Constraints
^^^^^^^^^^^^^^^^^^^^^^^^

You can define OCL constraints on your domain model classes:

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, Constraint, DomainModel, IntegerType, Property

    Player = Class(name="Player", attributes={Property(name="age", type=IntegerType)})

    age_constraint = Constraint(
        name="min_age",
        context=Player,
        expression="context Player inv: self.age > 10",
        language="OCL",
    )
    domain_model = DomainModel(name="Club", types={Player}, constraints={age_constraint})

Supported Operators
^^^^^^^^^^^^^^^^^^^

The following OCL comparison operators are supported:

.. list-table::
   :header-rows: 1
   :widths: 20 20 40

   * - OCL Operator
     - Python Equivalent
     - Example
   * - ``>``
     - ``>``
     - ``self.age > 18``
   * - ``<``
     - ``<``
     - ``self.age < 65``
   * - ``>=``
     - ``>=``
     - ``self.score >= 0``
   * - ``<=``
     - ``<=``
     - ``self.price <= 100``
   * - ``=``
     - ``==``
     - ``self.status = 'active'``
   * - ``<>``
     - ``!=``
     - ``self.name <> ''``

A rule on the attributes of one object may also use ``and``, ``or``, ``xor``, ``not``, ``implies``, ``if``, ``let``,
``null``, enumeration literals (``self.status = Status::OPEN``), dates (``self.placed <= Date::today()``), arithmetic with
``mod``, ``div``, ``abs``, ``max`` and ``min``, and the text operations ``size``, ``toUpper``, ``toLower``, ``concat``,
``indexOf`` and ``matches``. Any other rule keeps a ``# TODO:`` comment in the generated file that holds the rule and says
it is not enforced. A FastAPI :doc:`backend <backend>` checks more rules when it saves a record.

Generated Validators
^^^^^^^^^^^^^^^^^^^^

For each OCL constraint, the generator produces a Pydantic ``field_validator``:

.. code-block:: python

    class PlayerCreate(BaseModel):
        age: int
        name: str
        
        @field_validator('age')
        @classmethod
        def validate_Player_age_1(cls, v):
            """OCL Constraint: min_age"""
            if v is not None:
                if not (v > 10):
                    raise ValueError('age must be > 10')
            return v

These validators automatically enforce constraints when creating or updating entities via the REST API, 
and the error messages are displayed in the frontend web application.

.. _pydantic-rule-messages:

The message of a rule is its **description**, when the rule has one of its own: write it for the people who use
the application. A description that several rules of a class share is not used. Without one, a comparison is said
as such (*age must be > 10*), any other rule by the name you gave it, and a rule without a name by the attributes
it reads (*ends and starts do not go together*). Django and the check a backend makes at each commit use the
description as well.

The value range of an ``int`` or ``float`` attribute (``min_value`` / ``max_value``, see
:ref:`buml-property-value-range`) is enforced the same way, as if the model had the invariant
``self.age >= 0 and self.age <= 130``: ``age`` in ``[0..130]`` gives a validator that rejects
``-1`` and ``131`` and accepts both bounds. The FastAPI :doc:`backend <backend>` generator uses these
schemas, so its POST and PUT endpoints answer 422 for a value outside the range.

A validator of one attribute, written as an invariant or derived from a range, lets ``None`` through:
an optional attribute left empty has no value to check.
In a rule over several attributes, an ordering comparison, a calculation or a ``matches`` that meets an
empty value leaves the rule undefined, so it is not applied; ``=`` and ``<>`` treat an empty value as
``null``.

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) is typed
``Annotated[str, Field(max_length=n)]``, so a longer value is refused by Pydantic (HTTP 422 in the FastAPI
:doc:`backend <backend>`). An optional attribute left empty (``None``) passes.

A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) is typed
``Annotated[float, AfterValidator(_fits_decimal(p, s))]``: with 10 and 2, ``19.99`` is accepted, and ``19.999`` is refused
with "must have at most 8 digits before the decimal point and 2 after it" (HTTP 422 in the FastAPI backend). The value
stays a Python ``float``, and the 15 digits a ``float`` keeps are what counts: the sum ``0.1 + 0.2`` is accepted as ``0.3``.

OCL constraint support details
------------------------------

- ``self.<attr>.matches('<regex>')`` becomes a ``re.fullmatch(...)`` field validator
  (the module imports ``re`` automatically).
- Constraints comparing two attributes of the same class (e.g.
  ``self.check_in <= self.check_out``) become ``@model_validator(mode='after')``
  validators.
- Constraints that involve collections or relationships (``->size()``,
  ``->collect()``, ``->sum()``, an attribute of a linked record such as
  ``self.parent.age``, …) cannot be enforced on a Create payload; the
  generator emits an explanatory ``# TODO:`` comment instead of broken code, and
  every emitted validator is syntax-checked before it is written. Under the
  :doc:`backend` generator, the ``database.py`` it generates checks many of these
  rules before each commit, and the comment says so instead (see "Model Rules
  Across Associations" there), and those of the rules on one object that the schema leaves to it, such as
  ``self.placed > '2026-01-01'``.
