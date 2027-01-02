``besser migrate``
==================

Changes the database of a generated backend to the changed model, and keeps its rows. A generated FastAPI
backend makes most changes itself when it starts, such as a new optional attribute. It does not start when only you
can say what to do with the rows, as after a rename by hand: this command asks, and makes the change. What
``besser model rename`` renamed, a class, an attribute or an association end, the backend renames itself when it starts.

.. code-block:: console

   $ pip install "besser[migrate]"
   $ besser model batch changes.txt && besser apply
   $ besser migrate
   error: Book (3 rows) is not in the model any more, and Volume is new: --rename Book=Volume if it was renamed, --drop Book to delete its rows
   error: Volume.title is not in the model any more, and 3 rows hold a value: --rename Volume.title=name if it was renamed, --drop Volume.title to delete the values
   error: Volume.pages is new and required, and 3 rows have no value for it: --set Volume.pages=VALUE
   error: with these answers, after you checked them: besser migrate --rename Book=Volume --rename Volume.title=name --set Volume.pages=VALUE
   $ besser migrate --rename Book=Volume --rename Volume.title=name --set Volume.pages=0
   Migrated backend/data/Library.db (3 changes); as it was before: backend/data/Library.backup-1.db
     renamed Book to Volume
     renamed Volume.title to name
     added Volume.pages = 0 in 3 rows

``besser migrate [OUTPUT]`` takes a ``backend`` or ``web_app`` output folder, or the ``NAME`` of an
``[output.NAME]`` table of ``besser.toml``. Without it, the only such output of ``besser.toml`` is used. The
database is the SQLite file the application reads: ``data/<model name>.db`` in the backend's folder, or the one
``DATABASE_URL`` names. Stop the application first, and generate the changed model (``besser apply``) before.

`Alembic <https://alembic.sqlalchemy.org>`_ compares the tables with the generated ``sql_alchemy.py`` and changes
them. The file is copied beside itself, everything happens in one transaction, and the result is checked against
``sql_alchemy.py`` before it is kept: when anything fails, the file is as it was, byte for byte.

What it asks
------------

A database does not tell a rename from a removal, and this command does not read the renames that the model file notes.
When values would be lost
or are missing, nothing is changed, and the error ends with the command to run. It proposes the likely renames:
check them. An answer of yours that matches nothing is left out of it, and named.

``--rename OLD=NEW``
   What has a new name in the model: a class (``Book=Volume``), an attribute or an association end
   (``Volume.title=name``), a literal of an enumeration (``Genre.SCIFI=SCIENCE_FICTION``) or a many-to-many
   association (``book_authors=book_writers``). A class is named as the model names it now.

``--drop PATH``
   Deletes the values of an attribute or an association end (``Volume.note``) or the rows of a class (``Loan``) the
   model does not have any more. A column without a value is removed without asking. The objects of a removed subclass become objects
   of its parent. To keep the values of an attribute that you removed, start the application once without it: it marks
   them, and from then on this command leaves them, with a warning, unless ``--drop`` names them.

``--set PATH=VALUE``
   The value of a new attribute, or of one that is required now, in the rows that have none. An attribute with a
   default in the model gets that one, also when it is optional (not if it is unique and there are several rows). For an attribute with several values, give one value (``Book.tags=new``) or a
   JSON list (``'Book.tags=["new", "old"]'``).

An attribute or an association end that an abstract class without a table of its own gives its subclasses is named
once, by that class: ``--set Item.note=none`` answers for every subclass of ``Item``.

``--dry-run``
   Prints what would change, tried on a temporary copy, and leaves the database alone.

``-c FILE``, ``--config FILE``
   The configuration file, ``besser.toml`` by default.

What it refuses
---------------

- a value the new type cannot hold (``'abc'`` for an ``int``, a text longer than the new ``str(3)``, ``19.999`` for
  a ``float(10,2)``): correct it in the database first. A ``--dry-run`` for a database server refuses such a number
  too, as the server would round it. Of a ``float``, 15 digits count, as everywhere in the generated code: the sum
  ``0.1 + 0.2`` fits, and is stored as ``0.3``;
- a ``--set``, or the default of a new attribute, with more digits than the attribute has;
- another identifier or another parent of a class that has rows, and an association that leads to another class. The key
  ``(id, <identifier>)`` that BESSER 9.0 gave a class below another becomes ``id`` in SQLite, with its rows;
- a renamed class whose old and new tables both have rows, and a table with a trigger;
- an attribute that had several values and has one now, in rows with a list: give the new attribute another name;
- a file another program is writing to.

A table the model does not have, such as one of your own, is left as it is with a warning, unless ``--drop`` names
it. The tables of an app's accounts, such as ``besser_account`` and ``besser_session``, always stay, and are not named.

Do not count on an index you added to a table of the model: a table that differs from ``sql_alchemy.py`` is made
anew without it, also when the model did not change, as the index can be the difference. Warnings name such indexes,
in a ``--dry-run`` too, but not one on a removed column alone, nor a plain one (not unique, without a ``WHERE``) on
the same columns as an index of BESSER's own. The copy of the database still has them: create those you need again.

A renamed *model* reads another file: rename the old one first.

.. _migrate-docker:

A web app in Docker
-------------------

Started with Docker, a web app keeps its database in a volume, which this command does not reach. Copy it out, migrate it
and copy it back. Stop the app, and run in the folder of ``docker-compose.yml``:

.. code-block:: console

   $ docker compose create backend
   $ docker compose cp backend:/app/data/. backend/data
   $ besser migrate backend
   error: Book.title is not in the model any more, and 3 rows hold a value: --rename Book.title=name if it was renamed, --drop Book.title to delete the values
   error: with these answers, after you checked them: besser migrate backend --rename Book.title=name
   $ besser migrate backend --rename Book.title=name
   $ docker compose cp backend/data/. backend:/app/data

Then start the app again, with ``besser run`` or ``docker compose up --build``. The first command makes the container
that the copies need, and starts nothing. The second replaces files of the same name in ``backend/data``: that is where
the app has its database without Docker, so move one you need first. Copy the database out again before each migration,
since the app does not write to the copy: an older copy lacks what was saved meanwhile. The command cannot tell whether
the copy is a new one, and warns of it for every web app.

Another database than SQLite
----------------------------

PostgreSQL, MySQL and the others are only read. ``--dry-run`` prints the SQL to review and run yourself; make
renames in the database first. The literals of enumerations and the rules of the model (``CHECK``) are not
compared there. Messages name the database, never its host, user or password.

Exit status: 0, migrated, or nothing to migrate; 1, the change failed; 2, an answer is needed, or it is refused.

With ``--json``, the keys are ``output_dir``, ``database``, ``dry_run``, ``changes``, ``backup`` (the copy) and, for
another database than SQLite, ``sql``.

.. warning::

   The generated ``sql_alchemy.py``, and the code you added to it, is executed with your permissions, as
   ``besser run`` does. ``besser mcp`` does not offer this command.
