SQL Schema Generator
====================

The ``CREATE TABLE`` statements of a :doc:`class diagram <../buml_language/model_types/structural>`, for six databases.

What you get
------------

One file, ``tables_<dialect>.sql``: a table for each class, foreign keys for the links, a table for each many-to-many
association, and the simple rules of the model as ``CHECK`` constraints.

.. code-block:: sql
    :caption: output/tables_sqlite.sql

    CREATE TABLE book (
        id INTEGER NOT NULL,
        title TEXT NOT NULL,
        pages INTEGER NOT NULL,
        PRIMARY KEY (id)
    );

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.sql import SQLGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    SQLGenerator(library_model).generate()

Add ``sql_dialect="postgresql"`` for PostgreSQL.

In the editor: **Generate > Database > SQL DDL**. In a terminal: ``besser generate sql model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``sql_dialect``: ``sqlite`` (default), ``postgresql``, ``mysql``, ``mssql``, ``mariadb`` or ``oracle``. See `Supported Dialects`_.
- ``ocl_check_constraints``: turn simple OCL constraints and value ranges into ``CHECK`` constraints. Default: ``True``. See
  :ref:`sql-ocl-check-constraints`.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.

What it does not do
-------------------

- **Change an existing database.** The file creates tables; it has no ``ALTER TABLE`` for a later version of the model.
- **Check complex rules.** A constraint over several objects, or with a calculation, is left out of the file.
- **Need or use a database.** No driver has to be installed, and nothing is executed. An unknown dialect raises
  ``ValueError``; when the statements cannot be produced, a ``RuntimeError`` gives the reason.

Supported Dialects
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Dialect
     - Description
   * - ``sqlite``
     - Default. Generates SQLite-compatible DDL statements. SQLite matches names
       case-insensitively, so only reserved words (``"order"``) and names with special
       characters are quoted; ``createdAt`` is written as is.
   * - ``postgresql``
     - PostgreSQL DDL with ``CREATE TYPE`` for enumerations.
   * - ``mysql``
     - MySQL DDL with ``ENUM()`` column types.
   * - ``mssql``
     - Microsoft SQL Server DDL. The link of an optional one-to-one association is unique
       through an index that leaves out empty values: a ``UNIQUE`` column takes only one there.
       Such a script sets ``QUOTED_IDENTIFIER ON``, which the index needs; ``sqlcmd`` starts with it off, so
       run ``sqlcmd`` with ``-I`` when you add rows to these tables with it.
   * - ``mariadb``
     - MariaDB DDL (similar to MySQL).
   * - ``oracle``
     - Oracle DDL with ``CHECK`` constraints for enumeration values.

The generator handles enumeration types differently depending on the dialect: PostgreSQL
uses ``CREATE TYPE ... AS ENUM``, MySQL/MariaDB use inline ``ENUM()`` column types, and
SQLite, SQL Server and Oracle use ``CHECK`` constraints.

Deleting the whole of a composition deletes its parts: the key of the part has ``ON DELETE CASCADE``. SQL Server gets
none, since it refuses a table that two such keys can reach; delete the parts there first. An attribute with several
values is a text column with a JSON list. A comment beside its type names what the list holds
(``tags TEXT /* several values of str */``), and :doc:`the SQL import </buml_language/model_building/sql_structural>`
makes it an attribute with several values again.

Every link has its foreign key. Where tables refer to each other, or a class needs itself (an employee with a required
manager), an ``ALTER TABLE`` after the tables adds the key that closes the circle; SQLite takes it within the table.

The script creates the same indexes on foreign keys as the :doc:`SQLAlchemy models <alchemy>`, after each table.

.. _sql-ocl-check-constraints:

OCL Constraints as CHECK Constraints
------------------------------------

Simple OCL invariants of the model are emitted as table-level ``CHECK`` constraints on the
table of their context class. An invariant is translated when its body is a comparison
between an attribute of the context class and a literal or another attribute of the class, or several such
comparisons joined by ``and``:

.. code-block:: text

    context Book inv minPages: self.pages > 0
    context Book inv pagesRange: self.pages >= 1 and self.pages <= 5000
    context Book inv hasTitle: self.title <> ''
    context Book inv inPrint: self.inPrint = true

.. code-block:: sql

    CONSTRAINT ck_book_minpages CHECK (pages > 0),
    CONSTRAINT ck_book_pagesrange CHECK (pages >= 1 AND pages <= 5000),
    CONSTRAINT ck_book_hastitle CHECK (title != ''),
    CONSTRAINT ck_book_inprint CHECK ("inPrint" = true)

The rules are deliberately conservative:

- the operators are ``=``, ``<>``, ``<``, ``<=``, ``>`` and ``>=``; the literal may be on either side;
- ``Integer`` and ``Real`` attributes compare with numeric literals, ``String`` attributes with string
  literals (``=`` and ``<>`` only, since string ordering depends on the database collation), and
  ``Boolean`` attributes with ``true`` / ``false`` (``=`` and ``<>`` only);
- two attributes compare when both are numbers, or both of the same type of date or time
  (``self.start <= self.finish``);
- the attribute must be declared on the context class itself (not inherited), single-valued and
  not derived, and the context class must have its own table.

Anything else (``or``, ``not``, ``implies``, navigation through associations, collection operations
such as ``size()``, enumeration literals, ...) is skipped
without an error; it is still enforced by the application-level validators of the other
generators. Constraint names are ``ck_<class>_<constraint name>``, lower-cased and kept to
30 characters. Column quoting and literal rendering follow the dialect (for example
``[inPrint] = 1`` on SQL Server). Pass ``ocl_check_constraints=False`` to leave them out.
An invariant ``<Class>.allInstances()->isUnique(<attribute>)`` is a ``UNIQUE`` column instead, with
or without this option (see :doc:`alchemy`).

The value range of an ``int`` or ``float`` attribute (``min_value`` / ``max_value``, see
:ref:`buml-property-value-range`) is emitted the same way, as an inclusive check named
``ck_<class>_<class>_<attribute>_range`` (shortened with a hash when it exceeds 30 characters). An attribute
with ``min_value=0`` and ``max_value=130`` gives ``CHECK (age >= 0 AND age <= 130)``; with one bound only,
one comparison. Negative bounds are supported. The same rules apply as above: the attribute must be declared
on the class itself, stored and single-valued, and the class must have its own table; the check follows
the ``ocl_check_constraints`` flag.

A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) is written
``DECIMAL(precision, scale)`` on every dialect, for example ``DECIMAL(10, 2)``; a ``precision`` alone gives
``DECIMAL(5, 0)``. SQLite does not round to the scale; the other databases do. More digits than a column of the dialect
can have are refused, see :doc:`alchemy`. Without a precision the column stays
``FLOAT`` (``DOUBLE`` on MySQL and MariaDB). The ``DEFAULT`` clause and the value range check
of the attribute are written as for any other number.

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) is written ``VARCHAR(n)``
(``VARCHAR2(n)`` on Oracle), for example ``VARCHAR(50)`` or ``VARCHAR(100)``. Without a length the column
stays ``TEXT`` (or ``VARCHAR(255)`` on a key column, as before). A foreign key that references a key column
takes the same length as the key. :doc:`alchemy` lists the longest length written for each database.

Default values
~~~~~~~~~~~~~~

A default value of an attribute is written into the column as a ``DEFAULT`` clause, so the database applies
it to a row that leaves the column out, for example ``stock INTEGER DEFAULT 0 NOT NULL``. This covers ``int``,
``float``, ``bool``, ``str``, ``date``, ``datetime``, ``time`` and enumeration attributes. A ``bool`` is
written the way the dialect spells it (``true`` / ``false``, or ``1`` / ``0`` on SQLite, SQL Server and
Oracle). A ``str`` is written in parentheses, ``DEFAULT ('Untitled')``, because MySQL (8.0.13 or later) takes no
other default for a ``TEXT`` column, and a quote in it is doubled. Oracle takes no ISO text for a date, so it gets
typed literals (``DATE '2024-01-02'``, ``TIMESTAMP '2024-01-02 03:04:05'``); it has no type for a time, so a time
is written on 1970-01-01. On SQLite a time has its microseconds (``'03:04:05.000000'``), as SQLAlchemy stores it. A ``timedelta`` attribute, an ``any`` attribute and an attribute that holds several
values get no ``DEFAULT`` clause, since SQL has no portable spelling for them; the generator logs a warning
for each. It does the same for a date or time that is not in ISO format, such as ``now``. Any other value that is not
valid for the type of the attribute stops the generation.

Output
------
The generated SQL script, ``tables_sqlite.sql``, will be saved in the ``output/`` folder inside your current working directory.
You can customize the output directory by setting the ``output_dir`` parameter in the generator
(see the :doc:`API docs <../api/generators/api_sql>` for details).
The generated output for this example is shown below.

.. literalinclude:: ../../../tests/BUML/metamodel/structural/library/output/tables_sqlite.sql
   :language: sql
   :linenos:

Trace Links
-----------

The DDL is produced by running the SQLAlchemy module that :doc:`alchemy` generates, so it has no template of its
own. After ``generate()``, ``generator.traced_files["tables_<dialect>.sql"].regions`` still maps each statement back
to its element: every ``CREATE TABLE`` (rule ``sql_generator.py#create_table``) of a class, association class or
many-to-many association that has an ``id``, and every ``CREATE TYPE`` (``sql_generator.py#create_type``, PostgreSQL
only) of an enumeration that has an ``id``. An abstract class with no table of its own (no parent and no
association) is linked to the ``CREATE TABLE`` of each direct subclass, which holds its columns
(``sql_generator.py#inherited_columns``), so editing it marks those links out of date. A statement is matched by the table or type name the SQLAlchemy
generator gave it (the lower-cased class, association or enumeration name); a statement matching no traced element
is left untraced, and the columns inside a statement are not traced individually. The SQL file itself is not
changed. ``build_generation_trace`` in ``besser.utilities.generation_trace`` turns the regions into a
:doc:`traceability model <../buml_language/model_types/traceability>`; the web editor shows them on its
*Traceability* page.
