SQL Schema Generator
=====================

The SQL generator produces the code or set of SQL statements used to define and modify the structure of the tables 
in a database.

Let's generate the SQL code for the :doc:`../examples/library_example`. You should create a 
``SQLGenerator`` object, provide the :doc:`../buml_language/model_types/structural`, and use the ``generate`` method as follows:

.. code-block:: python
    
    from besser.generators.sql import SQLGenerator
    
    generator: SQLGenerator = SQLGenerator(model=library_model, sql_dialect="sqlite")
    generator.generate()

Parameters
----------

- ``model``: The input B-UML structural model.
- ``sql_dialect``: The target SQL dialect for the generated statements (default: ``"sqlite"``).
- ``output_dir``: Optional output directory (default: ``output/`` in the current directory).
- ``ocl_check_constraints``: Translate simple OCL invariants into ``CHECK`` constraints
  (default: ``True``). See :ref:`sql-ocl-check-constraints`.

No database driver is needed: the statements are compiled against the SQLAlchemy dialect
only, so generating, for example, ``mssql`` DDL does not require ``pyodbc``. SQL Server DDL
targets a current server version (``DATE`` and ``TIME`` columns, not the pre-2008 ``DATETIME``
fallback). An unknown dialect raises ``ValueError``; if the DDL cannot be produced, a
``RuntimeError`` carrying the underlying error is raised.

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
     - Microsoft SQL Server DDL.
   * - ``mariadb``
     - MariaDB DDL (similar to MySQL).
   * - ``oracle``
     - Oracle DDL with ``CHECK`` constraints for enumeration values.

The generator handles enumeration types differently depending on the dialect: PostgreSQL
uses ``CREATE TYPE ... AS ENUM``, MySQL/MariaDB use inline ``ENUM()`` column types, and
SQLite, SQL Server and Oracle use ``CHECK`` constraints.

Deleting the whole of a composition deletes its parts: the key of the part has ``ON DELETE CASCADE``. SQL Server gets
none, since it refuses a table that two such keys can reach; delete the parts there first. An attribute with several
values is a text column with a JSON list.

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
