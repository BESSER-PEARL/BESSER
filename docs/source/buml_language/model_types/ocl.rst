OCL specification
=================

We have added support for defining OCL constraints (e.g. to specify invariants or business rules) on the B-UML models.
OCL expressions can be written in plain text and then automatically parsed to create the abstract syntax tree (AST)
for expression according to the OCL metamodel shown below.

.. image:: ../../img/ocl_mm.png
  :width: 800
  :alt: OCL metamodel
  :align: center


.. note::

  The classes highlighted in green originate from the :doc:`structural metamodel <structural>`.

BOCL supports four constraint kinds. Each has its own header shape — the
parser routes on the keyword that follows ``context``:

.. list-table::
  :header-rows: 1
  :widths: 12 88

  * - Kind
    - Header form (and a one-line example)
  * - ``inv``
    - ``context Class inv [name]: expression``
      — e.g. ``context Library inv at_least_one_book: self.books->size() > 0``
  * - ``pre``
    - ``context Class::method(p: Type) [: Type] pre [name]: expression``
      — e.g. ``context Account::deposit(amount: Integer) pre: amount > 0``
  * - ``post``
    - ``context Class::method(p: Type) [: Type] post [name]: expression``
      — e.g. ``context Account::deposit(amount: Integer) post: self.balance >= 0``
  * - ``init``
    - ``context Class::attribute : Type init: expression``
      — e.g. ``context Account::balance : Integer init: 0``

New to OCL? Start with the common patterns in :doc:`../../examples/ocl` and
`The Ultimate Object Constraint Language (OCL) tutorial
<https://modeling-languages.com/ocl-tutorial/>`_.

Invariants attach to the :class:`DomainModel`'s constraint set. Preconditions
and postconditions attach to a specific :class:`Method` via ``add_pre`` /
``add_post`` (see below). Initialisation constraints attach to a specific
attribute.

.. note::

  B-OCL Interpreter is available at https://github.com/BESSER-PEARL/B-OCL-Interpreter. With this interpreter you can validate your OCL constraints defined on B-UML models.

Authoring constraints in the Web Modeling Editor
------------------------------------------------

Inside the editor's OCL constraint box, type the **complete** BOCL block —
header plus body. The editor renders an italic stereotype badge above the
body derived from the header keyword:

* ``«inv»`` — invariant
* ``«pre» <method-name>`` — precondition (the box draws a link to the method it constrains)
* ``«post» <method-name>`` — postcondition

One header may hold several invariants; each becomes a constraint of its own:

.. code-block:: text

  context Account
  inv not_negative: self.balance >= 0
  inv limited: self.balance < 100000

The header of a method may hold several ``pre`` and ``post`` in the same way.

The optional **description** field next to the textbox accepts a plain-language
explanation; the validator surfaces that text as the violation reason instead
of the raw OCL when the constraint fails.
Generated applications answer with it too (:ref:`rule messages <pydantic-rule-messages>`).

Not every application checks every rule. Validating a class diagram names the rules that a FastAPI backend, a web
application or a Django project leaves out: a rule that none of them checks is a warning.

Navigation uses the names of attributes and association ends exactly as they
appear in the diagram, and names are case-sensitive. An association end drawn
without a role name is named after its class **in lower case**: the end towards
``ScheduleSlot`` is ``scheduleslot``, so ``s.scheduleSlot`` only resolves once
that role is named ``scheduleSlot``. When a name differs only in case, the
editor's warning suggests the existing one.
Each name is looked up on the class it is navigated from: ``self.dept.age``
needs an ``age`` in the class of ``dept``, whatever the class of ``self`` has.
To reach an attribute of a subclass, cast first:
``self.oclAsType(Manager).bonus > 0``.

Both ``Session::allInstances()`` and ``Session.allInstances()`` are accepted.
An enumeration value is written ``Enumeration::LITERAL``, with the names of the
enumeration and of its literal as they appear in the diagram:
``self.activity = ExerciseType::OTHER``. A name that matches no enumeration, or
no literal of it, is reported as an error.
Iterators may declare several variables (``forAll(s1, s2 | ...)``), and
``Date``, ``DateTime`` and ``Time`` attributes can be compared with ``=``,
``<>``, ``<``, ``<=``, ``>`` and ``>=``. For example, this invariant forbids two
sessions in the same room at overlapping times:

.. code-block:: text

  context Session
  inv NoRoomTimeOverlap:
    Session.allInstances()->forAll(s1, s2 |
      s1 <> s2 implies
        s1.room <> s2.room or
        s1.scheduleSlot.endTime <= s2.scheduleSlot.startTime or
        s1.scheduleSlot.startTime >= s2.scheduleSlot.endTime
    )

What a rule can use
~~~~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 24 76

  * - For
    - Write
  * - Logic
    - ``and``, ``or``, ``xor``, ``not``, ``implies``, ``if <condition> then <value> else <value> endif``.
      As in the OCL standard, ``<``, ``<=``, ``>`` and ``>=`` are read before ``=`` and ``<>``, then ``and``, ``or``,
      ``xor`` and last ``implies``:
      ``self.express = self.price > 100`` says that ``express`` is true exactly when the price is above 100.
  * - A name for a value
    - ``let total : Real = self.price * self.quantity in total > 10 and total < 100``. The type is optional, and one
      ``let`` may name several values, with a comma between them.
  * - An empty value
    - ``self.note <> null``, ``self.note = null or self.note.size() > 3``, ``self.note.oclIsUndefined()``
  * - Numbers
    - ``+``, ``-``, ``*``, ``/``, ``.mod(n)``, ``.div(n)``, ``.abs()``, ``.floor()``, ``.round()``, ``.max(n)``,
      ``.min(n)``
  * - Text
    - ``.size()``, ``.toUpper()``, ``.toLower()``, ``.concat(text)`` or ``+``, ``.substring(first, last)`` (counted from
      1), ``.at(position)``, ``.indexOf(text)``, ``.startsWith(text)``, ``.endsWith(text)``, ``.contains(text)``,
      ``.matches('<regular expression>')``. Text is written in single or double quotes.
  * - Dates
    - Text in the form ``'2026-01-31'``, ``Date::today()``, ``Date::now()``, ``.addDays(n)``
  * - Enumerations
    - ``self.status = Status::OPEN``. ``Status.OPEN`` and ``'OPEN'`` are read as the same literal.
  * - Every or some element
    - ``->forAll(x | ...)``, ``->exists(x | ...)``, ``->one(x | ...)``, ``->isUnique(x | ...)``. The type of the variable
      may be given: ``forAll(x : Line | ...)``.
  * - Part of a collection
    - ``->select(x | ...)``, ``->reject(x | ...)``, ``->any(x | ...)``, ``->first()``, ``->last()``, ``->at(position)``
  * - A value of each element
    - ``->collect(x | ...)``, or the short form ``self.lines.price``; ``->sortedBy(x | ...)``, ``->closure(x | ...)``
  * - A collection as a whole
    - ``->size()``, ``->isEmpty()``, ``->notEmpty()``, ``->sum()``, ``->max()``, ``->min()``, ``->count(x)``,
      ``->includes(x)``, ``->excludes(x)``, ``->includesAll(c)``, ``->excludesAll(c)``, ``->including(x)``,
      ``->excluding(x)``, ``->union(c)``, ``->intersection(c)``, ``->flatten()``, ``->asSet()``, ``->asSequence()``,
      ``->asBag()``, ``->asOrderedSet()``
  * - A collection written out
    - ``Set{1, 2, 3}``, ``Sequence{1..5}``, ``Bag{...}``, ``OrderedSet{...}``
  * - Types
    - ``self.oclIsKindOf(Manager)``, ``self.oclIsTypeOf(Manager)``, ``self.oclAsType(Manager).bonus``
  * - The value before a method ran
    - ``self.balance = self.balance@pre + amount``, in a ``post`` only

In the rules of an association class, ``self.<role>`` is the linked object of each end: for a ``Wish`` between ``fan``
and ``wanted``, ``context Wish inv: self.fan.age > 3``. An association class cannot be navigated to from the classes it
links.

Not read: ``iterate`` (use ``collect`` with ``sum``, ``forAll`` or ``exists``), tuples, ``def`` and ``derive``. The message
says what to write instead.

.. _ocl-object-diagram-validation:

Validating constraints against an object diagram
------------------------------------------------

On a class diagram, ``/validate-diagram`` checks that each constraint parses.
On an object (or user) diagram a server with ``BESSER_ENABLE_OCL_EVALUATION``
on also evaluates each invariant on the objects with the
`B-OCL Interpreter <https://github.com/BESSER-PEARL/B-OCL-Interpreter>`_
(the ``bocl`` package). The setting is off by default: invariants are then
checked for syntax only, each is listed as *Syntax valid; not evaluated against
the object diagram: evaluation is disabled on this server*, and an object
diagram gets a warning saying so (see :doc:`/web_editor_backend`).
The :ref:`value ranges <buml-property-value-range>` of the attributes are
compared with the objects' values in both cases.
Preconditions and postconditions are only syntax-checked.

The interpreter cannot yet evaluate the following constructs. They parse, but
the interpreter would crash on them or return a wrong result:

* a loop with several iterator variables (``forAll(s1, s2 | ...)``), or a
  nested loop whose body refers to an outer iterator variable;
* ``self`` inside a loop body;
* comparisons between objects (``s1 <> s2``, ``s1.room = s2.room``);
* comparisons of ``Date``, ``DateTime`` or ``Time`` values;
* comparisons of enumeration values (``self.activity = ExerciseType::OTHER``);
* comparisons with ``null``, and collections written out (``Set{1, 2}``);
* the iterators ``closure``, ``one``, ``any``, ``sortedBy`` and ``isUnique``;
* the operations on numbers and text that are written after a dot (``self.name.size()``), and every operation on
  a collection except ``size``, ``isEmpty``, ``notEmpty``, ``sum``, ``includes`` and ``excludes``.

An invariant that uses any of them is listed as *Syntax valid; not evaluated
against the object diagram*, and a warning names the construct. It is not
reported as violated. The ``NoRoomTimeOverlap`` example above uses several of them, so it is checked on the class diagram only.

Anchoring preconditions and postconditions on a method (Python API)
-------------------------------------------------------------------

Preconditions and postconditions are first-class fields on :class:`Method` —
``method.pre`` and ``method.post``. Use ``add_pre`` / ``add_post`` to attach
parsed OCL constraints to the operation they govern, instead of relying on
naming conventions:

.. code-block:: python

  from besser.BUML.metamodel.structural import (
      DomainModel, Class, Property, Method, Parameter, IntegerType, BooleanType,
  )
  from besser.BUML.notations.ocl.api import parse_ocl

  account = Class("Account", attributes={
      Property("balance", IntegerType),
      Property("is_active", BooleanType),
  })
  model = DomainModel("BankingModel", types={account})

  deposit = Method(
      name="deposit",
      parameters=[Parameter("amount", IntegerType)],
      type=IntegerType,
  )

  pre  = parse_ocl(
      "context Account::deposit(amount: Integer) pre: self.is_active and amount > 0",
      model, context_class=account,
  )
  post = parse_ocl(
      "context Account::deposit(amount: Integer) post: self.balance >= 0",
      model, context_class=account,
  )
  pre.name, post.name = "deposit_pre_active_and_positive", "deposit_post_nonneg"

  deposit.add_pre(pre)
  deposit.add_post(post)

Without ``context_class``, ``parse_ocl`` takes the class from the header.


Working with parsed constraints
-------------------------------

If you are writing a tool that walks the OCL AST — to evaluate
constraints, encode them into another formalism, or transform them —
the following sub-pages cover the public surface:

.. toctree::
   :maxdepth: 1

   ocl/parsing
   ocl/ast
   ocl/normalization

For a runnable end-to-end example, see :doc:`../../examples/ocl`.

Supported notations
-------------------

To create an object model, you can use any of these notations:

* :doc:`Coding in Python Using the B-UML python library <../model_building/buml_core>`
* :doc:`Using the grammar to create the OCL specification <../model_building/ocl_grammar>`
