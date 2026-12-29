PlantUML: import and export
===========================

``besser convert`` reads a `PlantUML <https://plantuml.com/class-diagram>`_ class diagram as a domain
model, and writes a domain model as one. The extension says which: ``.puml``, ``.plantuml`` or ``.pu``.

.. code-block:: console

   $ besser new library.py
   $ besser convert library.py -o library.puml
   Converted library.py (1 model) to library.puml
   $ besser convert library.puml -o model.py
   Converted library.puml (1 model) to model.py

.. code-block:: text

   @startuml Library
   class Library {
     + name : str
     + address : str
   }
   class Book {
     + title : str
     + pages : int
     + release : date
   }
   class Author {
     + name : str
     + email : str
   }
   Library "1 library" -- "0..* books" Book : library_books
   Book "0..* books" -- "1..* authors" Author : book_authors
   @enduml

The text depends on the model alone, so it can be kept under version control beside the model.

How each part is written
------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - B-UML
     - PlantUML
   * - The model's name
     - ``@startuml Library`` (``DomainModel`` when the file gives none)
   * - Attribute
     - ``- code : int [0..1] = 3 {readOnly, min=0, max=9}``, ``+ name : str {maxLength=50}``; a derived one starts with ``/``. The
        properties are ``id``, ``externalId``, ``readOnly``, ``min``, ``max``, ``maxLength``, ``precision`` and ``scale``
        (``+ price : float {precision=10, scale=2}``).
   * - Method
     - ``+ {abstract} greet(name : str = "you") : str``
   * - Association
     - ``Order "1 order" -- "0..* lines" Line : order_lines``: at each end its multiplicity, then its role
   * - Navigability
     - ``-->`` when one end is navigable, ``--`` when both are
   * - Composition
     - ``Order "1 order" *-- "1..* lines" Line``, the diamond at the whole
   * - Generalization
     - ``Person <|-- Customer``
   * - Association class
     - ``(Student, Course) .. Enrollment``

What PlantUML has no place for is a warning that names it: a method's code, metadata, packages, read-only
classes. A constraint is written as a note, which PlantUML shows and an import leaves out.

A file is written from one domain model: a model file with none or several is refused (exit status 2),
and its models of other kinds are left out with a warning. Object diagrams are neither read nor written.

What an import reads
--------------------

Besides the spelling above, what people usually write: classes without a body, ``interface`` and
``entity``, ``extends`` and ``implements``, quoted names and ``as``, ``String name`` as well as
``name : String``, ``List<Book>`` or ``List[Book]``, ``str?`` or ``str | None``, ``class Color <<enumeration>>``,
arrows with a direction or a colour, ``Book : title : str``, several attributes or literals on one line, and
classes that appear only in a relationship. ``"many"`` at an end is ``0..*``, as ``"*"`` is.

Members can be written as in Java or TypeScript: ``private``, ``public`` and ``protected`` are the visibility,
``final`` and ``readonly`` make an attribute read-only, ``abstract`` is ``{abstract}`` and ``static`` is ``{static}``.
Crow's foot ends are multiplicities: ``||`` is 1, ``|o`` 0..1, ``}o`` 0..* and ``}|`` 1..* (``o|``, ``o{`` and ``|{``
at the right). A multiplicity in quotes at the same end comes first.

What B-UML cannot hold is left out or read as something close, and a warning says which with its line:

.. code-block:: console

   $ besser convert shop.puml -o shop.py
   warning: only about how the diagram is drawn, left out: skinparam (line 2)
   warning: read as classes: entity Order (line 3)
   warning: stereotypes were left out: <<entity>> of Order (line 3)
   warning: aggregations were read as plain associations: Order and Customer (line 5)
   warning: declared nowhere, added as classes with no attribute: Customer (line 5)
   warning: associations without a name were named: Order_Customer (line 5)
   Converted shop.puml (1 model) to shop.py

The type parameters of a class (``class Page<T>``) are left out so too, and a member of the type ``T`` is read as
``any``.

So is what stands around a member whose name and type are read: a stereotype, ``(10,2)``, ``NOT NULL``, a
``// comment``, a ``# comment`` outside a class, or a ``...`` for members that are not shown:

.. code-block:: console

   $ besser convert book.puml -o book.py
   warning: stereotypes were left out: <<PK>> of Book.id (line 3)
   warning: the text after a member was left out: '(10,2)' of Book.price (line 4)
   warning: read as comments, left out: // mobile (line 5)
   warning: what an ellipsis stands for is not in the model: ... (line 6)
   Converted book.puml (1 model) to book.py

Packages are left out and their classes kept: two classes of one name in two packages are read as one class,
with a warning. The file is UTF-8 text.

PlantUML's own comments, colours and the direction of an arrow are left out without a warning. An end without a
multiplicity is read as 1, and an end without a role is named after its class.

Anything else is an error with its line, and nothing is written (exit status 2):

.. code-block:: console

   $ besser convert broken.puml -o broken.py
   error: broken.puml: line 3: the type 'UUID' of 'Order.id' is neither a primitive type nor a class or enumeration of the diagram

A member whose name or type cannot be read is such an error: ``first name : str``, ``born : java.util.Date``,
``prices : Map<str, float>``. Not read either: PlantUML's preprocessor (``!define``, ``!if``). ``!include`` is a
warning: the other file is not read.
