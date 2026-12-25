SQLAlchemy Generator
====================

BESSER provides a code generator that creates `SQLAlchemy <https://www.sqlalchemy.org/>`_ models to 
define the structure of a relational database. This structure (known as 
`Declarative Mapping <https://docs.sqlalchemy.org/en/20/orm/mapping_styles.html#orm-declarative-mapping>`_) 
defines the database metadata (using a Python object model) that will represent the input structural B-UML model.

Now, let's generate the code for SQLAlchemy of our :doc:`../examples/library_example`. 
For this, you should create the generator, provide the :doc:`../buml_language/model_types/structural`, and use 
the ``generate`` method as follows:

.. code-block:: python
    
    from besser.generators.sql_alchemy import SQLAlchemyGenerator
    
    generator: SQLAlchemyGenerator = SQLAlchemyGenerator(model=library_model)
    generator.generate(dbms="sqlite")

The ``dbms`` parameter specifies the target database management system. 
In this example, we use ``sqlite``, but you can also specify ``postgresql``, ``mysql``, ``mssql``, ``mariadb``, or ``oracle``.
With ``sqlite`` the generator refuses a model whose name holds a slash (``Orders/Invoices``), since the database file is
named after the model. The other databases take such a name.

A ``str`` attribute becomes a long-text ``Text`` column: ``TEXT`` on
PostgreSQL and SQLite (unbounded), ``TEXT`` on MySQL and MariaDB (up to 64 KB), ``VARCHAR(max)`` on
SQL Server 2012 and later, and ``VARCHAR2(4000)`` on Oracle, where ``TEXT`` would be a ``CLOB`` that CHECK constraints,
equality filters and sorting cannot compare. A ``str`` attribute that is the primary key or part of an
external-id key or unique through an OCL invariant (below) becomes ``String(255)`` instead, because MySQL, SQL Server and Oracle cannot index
these long types; foreign keys that reference it get the same type. To index or constrain another
``str`` column as unique, give it ``String(255)`` first.

A ``float`` attribute keeps all digits of a Python ``float``: the column is ``DOUBLE`` on MySQL and MariaDB, whose
``FLOAT`` rounds ``199999.99`` to ``200000``. ``create_all`` does not change a column that exists:
``ALTER TABLE bill MODIFY total DOUBLE NOT NULL;``.

An attribute with several values (``tags: str [0..*]``) is one ``Text`` column with a JSON list. In Python it is a list,
and a change inside it (``post.tags.append("new")``) is saved. How many values it holds is not checked here; the
:doc:`backend` does. A column that an earlier version made for one value is read as a list with that value on SQLite; on
the other databases, change a column of another type, such as ``INTEGER``, to text yourself.

The primary key of a table is the ``is_id`` attribute of its class, else an attribute named ``id``, else a
surrogate integer ``id``. An abstract class without parents or associations has no table: its columns are
copied into the table of each direct subclass, and it is read as the union of these tables, which therefore
share one primary key. That is the identifier of the abstract class when it has one, else the surrogate
``id``. An ``is_id`` attribute of such a subclass is then a ``unique=True`` column beside that key; the
routes of the :doc:`backend` and the foreign keys to the subclass use it, unless the abstract class has an
identifier too.

SQLAlchemy makes that union from the subclasses it knows when it configures its mappers. Call ``configure_mappers()`` of
``sqlalchemy.orm`` after the import of ``sql_alchemy.py`` and of your own subclasses: before that, a query for the
abstract class fails. The :doc:`backend` does it when it starts.

The table of a class below one with a table is keyed by ``id``, the foreign key to the parent's table. An
``is_id`` attribute of that class is a ``unique=True`` column beside it, which the routes and the foreign keys
to the class use. A class can extend one class with a table only: the generator refuses a second one, two
abstract classes without a table, and an abstract class with an identifier beside one with a table, unless that is
an ``id`` of the type of its key. When a class extends a class with a table and an
abstract one without, a query for the abstract class gives its record as a plain object of the abstract class.

The table of an association class holds the foreign keys to the two objects it links, and each linked class lists its
links under the lower-case class name and an ``s`` (``student.enrollments``). When one object can be at both ends,
because the association is from a class to itself or to its parent, it has a list for each end:
``course.requirements_as_prerequisite``. An association class can extend abstract classes without a table: their
attributes and OCL rules become its own, and its records are not among those of the abstract class. One that extends a
class with a table, or gets a second identifier, is refused: remove the generalization and give the association class
the attributes it needs.

The external ids (``is_external_id``) a class declares together form its key; an external id that is
also the primary key is left out of it. One alone is a ``unique=True`` column; two or more are unique
together, as one ``UniqueConstraint`` named ``uq_<table>_<columns>`` (capped at 30 characters) in the
table's ``__table_args__``: two records may share some of the values, not all of them. Inherited
external ids are the parent's key, enforced on the parent's table, or on each child's table for an
abstract parent that has none. An external id named like a to-one association end of the class is its
foreign-key column in the key; when there is no such column, the key gets no constraint rather than a
stricter one over its other members.

A foreign-key column gets an index (``index=True``) unless it is unique or comes first in the primary key,
which index it already. ``create_all`` adds no index to a table that exists: create it there yourself.

An attribute that must be unique on its own, besides the key, is written as an OCL invariant of this
exact form, and becomes a ``unique=True`` column whatever ``ocl_check_constraints`` says:

.. code-block:: text

    context Customer inv uniqueLogin: Customer.allInstances()->isUnique(login)

The class before ``allInstances()`` is the context class, and it has a table of its own: the rule of
an abstract parent without one is not enforced, since its instances are spread over its children's
tables. The attribute is declared on that class (not inherited), single-valued and not derived. A
primary key or a one-column key is unique already and gets nothing more. The OCL parser accepts
neither the iterator form ``isUnique(c | c.login)`` nor a tuple of attributes: several attributes
unique together are a key of external ids. The :doc:`django` generator reads the same rule as a
``unique=True`` field, and under the :doc:`backend` generator a request that would store a duplicate
value is refused with HTTP 409.

Pass ``ocl_check_constraints=True`` to ``generate`` to turn the simple OCL invariants of the model
into ``CheckConstraint`` entries in each table's ``__table_args__`` (off by default). Which invariants
are translated is described in :ref:`sql-ocl-check-constraints`. The value range of an ``int`` or ``float``
attribute (``min_value`` / ``max_value``) becomes an inclusive ``CheckConstraint`` as well, under the same flag.

Both can also be given to the generator when you create it, which is how
:doc:`regenerating` gets them, as it calls ``generate`` with no arguments.

A default value of an attribute is written twice: as ``default=`` (the ORM applies it) and as
``server_default=`` (the ``DEFAULT`` clause of ``CREATE TABLE``, which the database applies). Without the
second, a row inserted by plain SQL leaves the column empty. The value is always written as a literal of the
attribute's type: a number as ``text("42")``, a ``bool`` as ``true()`` / ``false()`` (each database spells it
its own way), a date or an enumeration member as a quoted string, and a ``str`` as a quoted string in parentheses,
which MySQL requires for a ``TEXT`` column. Oracle gets typed date
literals. A ``timedelta`` attribute, an ``any`` attribute and a multi-valued attribute keep ``default=``
only, with a warning in the log. See the :doc:`sql` generator for the resulting DDL.

A default of a ``date``, ``datetime`` or ``time`` attribute is read as ISO text (``2026-01-31``,
``2026-01-31T10:30:00``, ``10:30:00``). Any other text, such as ``now`` or ``31/01/2026``, is no value the
column can take: the attribute is generated without a default, here and in the Pydantic classes, and the log
names it. An attribute named ``createdAt`` or ``updatedAt`` then gets the server's clock, as it does without a
default; another required one must be sent by the client.

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) is a ``String(n)`` column
(``VARCHAR(n)``) on every database, Oracle included, instead of the unbounded ``Text`` type. A primary key,
unique or foreign-key ``str`` column uses its own ``max_length`` when it has one, and ``String(255)`` otherwise;
a foreign key keeps the length of the key it references.

A length a database cannot hold is not used there. Above 4000 characters on MySQL and MariaDB, and above 8000 on
SQL Server, the column gets the type of a ``str`` without a length, so only the application checks it; Oracle holds
4000 characters at most. A key or unique column gets the longest length the database can index: 768 characters on
MySQL and MariaDB, 900 on SQL Server, 4000 on Oracle. These limits are written in the column type
(``with_variant``), so they hold for every database the module is used with, and the generator logs a warning when
the one given as ``dbms`` has to shorten a length.

An attribute named ``metadata``, ``registry`` or ``_sa_registry`` keeps that column name, but its
mapped attribute takes a trailing underscore (``metadata_``, another one while the model already
uses that name): SQLAlchemy's declarative base keeps these names for itself (2.0 refuses
``metadata``, 2.1 warns on ``metadata`` and ``registry``). Code that reads the record writes
``question.metadata_``; ``Question.metadata`` is the ``MetaData`` of every table, not the column.
The :doc:`backend` generator reads and writes the attribute under its mapped name and answers with
the model's.

Generated Output
----------------

The ``sql_alchemy.py`` file will be generated inside the ``<<current_directory>>/output`` 
folder and it will look as follows.

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/output/sql_alchemy.py
   :language: python
   :linenos:

Trace Links
-----------

The generator records which lines of ``sql_alchemy.py`` come from which model element: after ``generate()``,
``generator.traced_files["sql_alchemy.py"].regions`` lists, for every class, enumeration, association,
attribute, method and OCL constraint that has an ``id`` (as every element drawn in the web editor does), the line
ranges rendered from it and the template block that rendered them (``class``, ``enumeration``,
``association_table``, ``association_class``, ``foreign_key``, ``relationship``, ``attribute``, ``method``,
``check_constraint``). An attribute's or method's lines lie within its class's and record the class as their
owner. Recording them does not change the generated file. ``build_generation_trace`` in
``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.

Creating the Database
---------------------

The generated code contains the SQLAlchemy classes that represent the database metadata. If you are using SQLite as DBMS,
you can create the database and the tables by running the file as follows:

.. code-block:: bash

    python sql_alchemy.py

This will create a SQLite database named ``Librarymodel.db`` in the same directory where the file is executed. The database
looks like this:

.. image:: ../img/library_db.png
   :width: 100%

.. note::

  Note that for DBMS different to SQLite, such as ``postgresql`` or ``mysql``, you should change the connection string in the 
  generated code, providing the necessary information to connect to the database: username, password, host, port, and database name.

.. warning::

  By default, inheritance is implemented using the `Joined Table Inheritance <https://docs.sqlalchemy.org/en/20/orm/inheritance.html#joined-table-inheritance>`_.
  Other strategies like `Concrete Table Inheritance <https://docs.sqlalchemy.org/en/20/orm/inheritance.html#concrete-table-inheritance>`_ is implemented only when you
  mark a parent class as abstract in the B-UML model, but there are limitations in Concrete inheritance, for example: the definition of relationships
  involving abstract classes are not supported. So only if the abstract class does not have relationships, it will be treated as a concrete parent class, otherwise,
  it will be treated as a parent class using Joined Table Inheritance.