From SQL to B-UML
=================

A B-UML model can be generated from the tables of a database: a script with ``CREATE TABLE`` statements, such as the
schema file of a project or a dump made with ``pg_dump --schema-only`` or ``mysqldump --no-data``. The script is
parsed with `sqlglot <https://sqlglot.com>`_ and never executed. PostgreSQL, MySQL, SQLite, SQL Server and Oracle
scripts are read; you do not have to say which one it is.

.. code-block:: python

    from besser.BUML.notations.sql import read_sql

    with open("shop.sql", encoding="utf-8") as script:
        model, left_out = read_sql(script.read(), name="Shop")

    for message in left_out:
        print(message)

The import needs the ``sql`` extra: ``pip install "besser[sql]"``. In the web editor it is under **File > Import**, see
:ref:`import_sql_plantuml_drawio`.

What a script becomes
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the script
     - In the model
   * - A table
     - A class. Its name is in camel case (``order_items`` becomes ``OrderItems``)
   * - A column
     - An attribute, optional unless the column is ``NOT NULL``. ``VARCHAR(80)`` gives the maximum length,
       ``NUMERIC(10,2)`` the precision and scale of a ``float`` (without digits after the point it is an ``int``),
       ``DEFAULT 5`` the default value
   * - A text column with the comment ``/* several values of int */``, as the :doc:`SQL generator </generators/sql>`
       writes it
     - An attribute with several values of that type
   * - A key that the database numbers (``SERIAL``, ``IDENTITY``, ``AUTO_INCREMENT``), or an integer key called ``id``
     - Nothing: the generated code has an ``id`` of its own
   * - Another primary key of one column
     - The identifier of the class (``is_id``)
   * - A key of several columns, or the only unique column
     - External identifiers (``is_external_id``). Of several unique columns, each becomes an OCL constraint
   * - A foreign key
     - An association, with multiplicity 1 when the column is ``NOT NULL`` and 0..1 when it is not. The other end is 0..1
       when the column is unique, and 0..* when it is not
   * - A foreign key that is part of the primary key, or that deletes with ``ON DELETE CASCADE``
     - A composition
   * - A table that only links two others
     - A many-to-many association; an association class when the table has more columns
   * - A primary key that refers to the key of the same name in another table, or ``INHERITS``
     - A generalization
   * - ``ENUM`` types, and ``CHECK (state IN ('open', 'closed'))``
     - An enumeration, with the values ``ALTER TYPE ... ADD VALUE`` adds later
   * - ``CHECK (price >= 0)``
     - The minimum or maximum value of the attribute
   * - Comments on tables and columns
     - The description of the class

``left_out`` names what the model does not hold: views, functions and triggers, types without an equivalent (they become
text), values the database computes (``now()``), rules over several columns, a unique index of an
expression (``lower(email)``) or of the beginning of a text, a column that the table it extends has too, a unique column that OCL cannot name (in a
table called ``date`` or ``set``, for example), and links to tables that are not in the
script. Of a column or a constraint, only the words that cannot be read are left out, and named with their line. Data in the
script is ignored. The model is what the script leaves at its end: a table or column it drops is not there, and a renamed one
has its last name. A change of a table that is not applied, such as ``DROP CONSTRAINT``, is named. Of a migration file
with both directions (``-- +goose Down``, ``-- migrate:down``), the part that undoes it is not read; a script without
such a mark that drops every table keeps them and says so.

A text without a table is an ``SQLImportError``, which is a ``ValueError``. So is a script with more than 500 tables.
