.. Written by ``python -m tests.generators.conformance.support``: change that file, not this one.

What the Generators Do With a Class Diagram
===========================================

The table says whether the generated code does what the diagram says. Each cell is proven by a test that
generates a small model, runs the result and uses it: it stores a record, reads it, links it, deletes it.

- **yes**: the code does what the diagram says.
- **gap**: a part of it is missing. The notes below the table say which.
- **refused**: the generator stops and says what to change.
- **–**: the question has no answer there. A schema does not know which records exist.

SQL is proven with SQLite. The Java, Spring, Supabase, RDF and Flutter generators are not in the table, and
neither are the pages of a web app: this test does not run them.

Attributes
----------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - Primitive types, ``any`` included
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Default value
     - yes
     - yes
     - yes
     - gap
     - yes
     - yes
     - yes
   * - Optional (``0..1``)
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Several values (``0..*``)
     - yes
     - yes
     - yes
     - gap
     - yes
     - yes
     - gap
   * - Several values with bounds (``1..3``)
     - gap
     - yes
     - gap
     - gap
     - yes
     - yes
     - yes
   * - Enumeration, also with a default or optional
     - yes
     - yes
     - gap
     - yes
     - yes
     - yes
     - yes
   * - Several literals of an enumeration
     - yes
     - yes
     - yes
     - gap
     - yes
     - yes
     - yes
   * - Maximum length
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Value range
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Read-only
     - gap
     - gap
     - gap
     - yes
     - yes
     - gap
     - yes
   * - Derived
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Private
     - gap
     - gap
     - yes
     - yes
     - gap
     - gap
     - gap

- Default value. SQL: the default of a duration is not in the script, since no form of it works in every database.
- Several values (``0..*``). SQL: the column is text and does not check the values.
- Several values (``0..*``). JSON Schema: a list left out is absent, not empty.
- Several values with bounds (``1..3``). Python, SQLAlchemy, SQL: the number of values is not checked.
- Enumeration, also with a default or optional. SQLAlchemy: SQLite takes any text; PostgreSQL, MySQL and MariaDB have a type for it.
- Several literals of an enumeration. SQL: the column is text and does not check the values.
- Maximum length. Python: the length is not checked.
- Value range. Python: the range is not checked.
- Read-only. Python, Pydantic, SQLAlchemy, Django: the value can be changed.
- Private. Python, Pydantic, FastAPI, web app, Django, JSON Schema: a private attribute is written like a public one. An API leaves out passwords and secrets, by their name.

Identity
--------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - Identifier (number or text)
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - External id, alone or several together
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes

Classes
-------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - Abstract class
     - yes
     - yes
     - yes
     - yes
     - yes
     - gap
     - gap
   * - Inheritance, over several levels too
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Two parents
     - yes
     - yes
     - refused
     - yes
     - refused
     - yes
     - yes

- Abstract class. Django, JSON Schema: a record of the class itself is accepted.

Associations
------------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - One to many
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - gap
   * - One to many, at least one (``1..*``)
     - gap
     - yes
     - gap
     - gap
     - gap
     - gap
     - yes
   * - Many to many
     - gap
     - yes
     - gap
     - gap
     - yes
     - yes
     - yes
   * - One to one
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - gap
   * - Bounds of a link (``2..3``)
     - gap
     - yes
     - gap
     - gap
     - yes
     - gap
     - yes
   * - Navigable one way
     - yes
     - yes
     - gap
     - –
     - gap
     - gap
     - yes
   * - Composition
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - –
   * - Aggregation
     - yes
     - –
     - yes
     - yes
     - yes
     - yes
     - –
   * - Association class
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
     - yes
   * - Three or more ends
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
   * - A class linked to itself
     - yes
     - –
     - yes
     - yes
     - yes
     - yes
     - –
   * - Two associations between the same classes
     - yes
     - –
     - yes
     - yes
     - yes
     - yes
     - –

- One to many. Python, JSON Schema: a required link can be missing.
- One to many, at least one (``1..*``). Python, SQLAlchemy, SQL, FastAPI, web app, Django: a record can be saved before its first link.
- Many to many. Python, SQLAlchemy, SQL: the least number of links is not checked.
- One to one. Python, JSON Schema: a required link can be missing.
- Bounds of a link (``2..3``). Python, SQLAlchemy, SQL, Django: the number of links is not checked.
- Navigable one way. SQLAlchemy, FastAPI, web app, Django: the link can be followed both ways.
- Three or more ends. Python, Pydantic, SQLAlchemy, SQL, FastAPI, web app, Django, JSON Schema: the association is left out. Replace it with a class for the link and an association to each of the others.

Behaviour
---------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - Method with code
     - yes
     - –
     - yes
     - –
     - yes
     - yes
     - –
   * - Method without code
     - yes
     - gap
     - gap
     - –
     - yes
     - yes
     - gap
   * - OCL invariant
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - gap
   * - OCL invariant that compares two attributes
     - gap
     - yes
     - yes
     - yes
     - yes
     - yes
     - gap

- Method without code. Pydantic, SQLAlchemy, JSON Schema: the method is left out.
- OCL invariant. Python, JSON Schema: the rule is not checked.
- OCL invariant that compares two attributes. Python, JSON Schema: the rule is not checked.

Description
-----------

.. list-table::
   :header-rows: 1

   * - Concept
     - Python
     - Pydantic
     - SQLAlchemy
     - SQL
     - FastAPI, web app
     - Django
     - JSON Schema
   * - Description
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
     - yes
   * - Synonyms
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
   * - Package
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap
     - gap

- Description. Python, Pydantic, SQLAlchemy, SQL, FastAPI, web app, Django: the text is left out.
- Synonyms. Python, Pydantic, SQLAlchemy, SQL, FastAPI, web app, Django, JSON Schema: they are left out.
- Package. Python, Pydantic, SQLAlchemy, SQL, FastAPI, web app, Django, JSON Schema: the classes are generated as if there were no package.

Not in the Table
----------------

- Two parents are tested with abstract ones. SQL refuses a class with two parents that both have a table, as
  SQLAlchemy and FastAPI do.
- SQLAlchemy checks OCL invariants and value ranges with the option ``ocl_check_constraints=True``. It is off by
  default.
- An OCL invariant or a value range on an attribute with several values is not checked as if it held one value.
- An association with three or more ends is left out by every generator. ``validate()`` and the web editor warn
  about it.
- Whether the subclasses of a class are disjoint and complete (``GeneralizationSet``) is kept in the model, and no
  generator reads it.
- The metamodel has no static attribute, and one identifier per class. A key of several attributes is written as
  several external ids.
