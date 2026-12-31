From an existing database to B-UML
==================================

BESSER can recover a :doc:`../model_types/structural` from the schema of a database it did not
generate, and record where each recovered element came from as a
:doc:`../model_types/traceability`. No LLM is involved: the mapping is deterministic, and the same
schema always gives the same model, with the same element ids.

.. code-block:: python

    from besser.BUML.notations.db_to_buml import db_to_buml

    result = db_to_buml("mysql+pymysql://user:password@localhost:3306/shop")
    result.model      # the DomainModel
    result.trace      # a TraceModel: one ModelExtraction, a link per recovered element
    result.deviations     # the features not covered yet: what the model cannot hold, each with where it was read

The source is a SQLAlchemy database URL, or the path of a SQLite file (``.db``, ``.sqlite``,
``.sqlite3`` or ``.db3``). ``env:NAME`` as the source reads the URL from the environment variable
``NAME``, so that a password is not typed into a command line or a form.
MySQL and SQLite are the databases this is written and tested for; another database that
SQLAlchemy has a dialect and a driver for is read the same way, but is not tested. SQLite
needs nothing more; MySQL needs ``pymysql``, installed with ``pip install besser[db]``. Only the
default schema is read. A SQLite file is opened read-only: reading never creates or changes
it, and a path that does not exist is an error, not an empty model.

The URL is a credential: it is never logged or stored. The trace and the snapshot keep it
without user name, password or query, and a driver error is redacted before it is logged or
raised.

A ``.sql`` dump
---------------

A dump is read with ``kind="ddl"``: the text is parsed (with `sqlglot <https://sqlglot.com>`_), never
run, so no database is needed. It gives the same snapshot as a live read, so the mapping, the
trace and the features not covered yet are the same; each item records the line of the dump it was read from.

.. code-block:: python

    result = db_to_buml(open("shop.sql").read(), kind="ddl", dialect="mysql", name="shop.sql")

``CREATE TABLE`` (columns, keys, indexes, checks, comments, enumerations), ``CREATE [UNIQUE] INDEX``,
``ALTER TABLE ... ADD`` of a constraint and ``CREATE VIEW`` are read. ``INSERT``, ``SET``, ``DROP``
and the like are skipped; any other statement that could change the schema (a trigger, an
``ALTER TABLE ... ADD COLUMN``) is logged at warning level and not read. The dialects are
``mysql`` (tested), ``sqlite`` and ``postgresql``. A dump has no schema name, so the model is
named by ``model_name``.

A ``.sql`` file in a GitHub repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

"Continue from GitHub" on a repository without a BESSER model reads the repository's own ``.sql`` file before it reads
any code: such a file is the exact source of the data model. The first file that creates tables is read as a ``ddl``
dump (shallowest first, then by name; ``node_modules``, ``venv``, ``vendor``, ``build`` and the like are skipped, and
a file over five million characters is not read). The dialect is taken from the text (``SERIAL``, ``CREATE TYPE`` or
``::type`` means PostgreSQL, ``AUTOINCREMENT`` or ``PRAGMA`` SQLite, otherwise MySQL). A file that cannot be parsed is
logged and skipped, and the other schema files, if any, are named in the response. The project opens with the
proposed class diagram, the features not covered yet and, when recording is on, the trace, as for an import from a dump, and it can
be re-synced from the file.

Opening the repository again, in the project made from its file, is that re-sync: the file is read again and merged into
the class diagram being edited, so the user's edits stay and only what the file changed arrives. The editor shows the
changes, the conflicts (the user's version is kept) and the SQLite migration first, and nothing is applied until the user
accepts (``POST /besser_api/reverse/resync-recovery``, the merge of ``/reverse/resync`` for a source the import already
read). A project whose class diagram is still empty, opened before the file could be read, is merged the same
way: everything the file holds arrives as new. With *Record a trace of this import* ticked, accepting also turns trace recording on. If the repository has a
BESSER model by then, that model is pulled as usual, and the user is asked before unsaved changes are replaced.

Component diagrams
------------------

The web editor draws two component diagrams of an import. They answer different questions and are never merged:
generators are components in the first and never in the second. Both are built by
``besser.BUML.notations.db_to_buml.components``; the status words below are stereotypes of the boxes.

**View A, the pipeline** (``pipeline_view``), built right after the import.

Every status comes from one source, the *attribution* of the round trip (``attribution.py``). The schema is read,
imported, and the model is written back as SQLite and read again; each difference is a ``Finding`` with the value in
the source, in the class model and in the regenerated schema, and one owner:

* ``importer``: the model lacks it though the metamodel could hold it;
* ``metamodel``: the model has no place to store it;
* ``generator``: the model has it, but the generated output does not;
* ``cosmetic``: semantically equal (``INT`` and ``INTEGER``, a constraint name, quoting, column order). X and is listed apart.

A part is judged on what **reached it**. An item the importer or the metamodel lost never got to the later parts: it is
a loss of the part that dropped it, shown once in that part's box, and the later parts are not charged with it. They
list the feature as ``not_reached`` (the cell of the matrix reads ``not reached``).

* ``requires update``: the part owns a finding;
* ``untested``: a feature reached it and its own output was not read for it (a generator is never ``compatible`` for
  what it was not shown), or nothing of the source reached it at all;
* ``compatible``: every item that reached it was read and survived; the reason says which features it was judged on.

``unknown`` no longer exists. The feature x part matrix (``Assessment.matrix()``) and the box statuses are two views of
the same cells.

A finding belongs to the generator that **writes** the file it was read in. The REST API, the backend and the web
application include other generators (the REST API runs Pydantic, the backend runs SQLAlchemy, Pydantic and the REST
API, the web application runs the backend): they are not run again and not charged with those files. Each lists the
generators it ``uses`` and has the status ``includes others``, not ``untested``: its own files are not read, and the
reason names no feature. The group box counts such parts apart ("3 include other generators") and they do not set its
status, so fixing Pydantic clears the
``AUTO_INCREMENT`` finding once, in the Pydantic box.

* Each box has a compartment with ``status`` and ``reason``, then ``not_reached`` (the features lost before it) and
  ``uses`` (the generators it includes) when it has any. A long value is one tagged value drawn over several lines, wrapped under its key at the width of the box.
* The source is an «imported» component with the dialect, the ``vendor_features`` of the schema
  (``AUTO_INCREMENT``, ``ENUM``, ``UNSIGNED``, ``CHECK``, ``VIEW``, ``TRIGGER``, ``PROCEDURE``) and
  ``skipped_constructs`` (never read).
* The importer lists ``lost_features`` (read, then dropped: ``CHECK x1, DEFAULT x5``) and ``transformed_features``
  (read, then changed: ``TYPE x5``) apart from the constructs it skipped, so a part is not "requires update" without a
  stated reason.
* The class model shows its entity and association counts and owns what the metamodel cannot store.
* The generators of the SQL path (SQL, SQLAlchemy, Pydantic, REST API, Backend, Web app) are one «group» (a
  ``Subsystem``) with a single dependency on the class model. The SQL generator's output is read back as a schema; the
  others' files are read as text by the backend (``generator_probes.py``) and never run. Only Pydantic and
  SQLAlchemy write a probed file; the REST API, the backend and the Web app include them (the frontend and the routes
  are not read). Every other generator is in one collapsed "Other generators (N)" box, not assessed.
* The editor import flow and the traceability are parts too, each with its own cells.
* A «planned» output exists only for a generator the user means to run.

Arrows are UML dependencies, drawn from the client to the supplier, with one label each: Importer to Source
«reads»; Importer to Traceability «records»; Editor import flow to Class model «use»; the SQL-path group to Class model
«use»; Class model to Importer «produced by»; Class model to Source «trace»; a planned output to its generator
«generated by» and to the Class model «trace». The label is «use», not «uses»: the editor reads «uses» on an edge as an
agentic edge.

**View B, the application** (``application_view``), built from the import and again after generation.

* Top level, deployable units only: Frontend, Backend, the database and the external consumers. The database
  is «imported» with its source (``sql_file`` or ``live_db``) and provides a «schema» and an «engine» interface
  (dialect and vendor features), so the table list never shows as boxes. After an import it also lists ``lost_features`` and ``transformed_features``.
* One part per generator output: Backend = REST routes, Schemas, Data layer, DB connection; Frontend = Pages,
  API client. A part is «generated» (with the generator class as a tag), «customized» (generated, then edited:
  passed in by the caller, since no source detects it yet) or «external» (declared by the user). Each generated part
  draws its ``generated_by`` tag in a compartment (``generated_by = SQLAlchemyGenerator``), so the picture says what produced each box. The imported database never names a
  generator: the schema file SQL or Supabase writes is a sibling output of the class model, not something the application
  runs on, so it is a box of its own, *Schema script*, beside the database. (View A's planned outputs keep the ``generator`` tag: there it names the generator that will write them.) The layout of View B is otherwise fixed: it shows which parts exist, not how they differ between generators.
  Which parts a generator writes is the table ``PARTS_OF`` in ``components.py``:

  ======================  ==========================================================
  Generator               Parts
  ======================  ==========================================================
  ``sql``, ``supabase``   Schema script (a box beside the database)
  ``sqlalchemy``          Data layer, DB connection
  ``pydantic``            Schemas
  ``rest_api``            REST routes
  ``backend``             REST routes, Schemas, Data layer, DB connection
  ``spring``              REST routes, Data layer, DB connection
  ``django``              Pages (the admin panel), REST routes, Data layer, DB connection
  ``react``               Pages, API client
  ``flutter``             Pages (its data stays on the phone, so no API client)
  ``web_app``             Pages, API client, and the backend it writes in ``backend/`` (REST routes, Schemas, Data layer, DB connection)
  ======================  ==========================================================

  Any other generator (Python, Java, JSON Schema, RDF, Terraform, ...) writes code or files that are none of these parts
  and adds no box. The caller lists the generators that ran, oldest first, and View B draws only the latest one that
  writes parts. An application mixed from several runs (Django's routes over SQLAlchemy's data layer) is one no generator
  wrote, and a generator never uses another's output: the web app writes its own schema code, so a SQL script generated
  earlier is not part of it. The list still feeds the planned-versus-actual comparison. A generator that writes no
  parts leaves the view as it was, and the editor offers *Clear generated parts* (Project settings, source import) to go
  back to the database alone.
* Dependencies: Pages «use» API client; REST routes «validates with» Schemas; REST routes «persists via» Data
  layer; Data layer «use» DB connection. The Data layer and the Schemas (their validation classes are written from the same
  entities) require «schema», the DB connection requires «engine»,
  REST routes provide the REST API and the API client requires it. «trace» dependencies point from each part to
  the model; traceability is never a box. (The label is «use», not «uses»: the editor reads «uses» on an edge as an
  agentic edge and refuses it between plain components.)
* Labels carry counts, never names (``Data layer (42 entities)``); the entity list is a tagged value. In the
  ``expanded`` detail, a part or the database with more entities than ``clusterSplit`` (default 8) splits by
  foreign-key cluster, each cluster named after its hub, the table with the most foreign-key links.

Two automated comparisons use the views. ``compare_planned_actual`` checks that every «planned» output of
View A appears in View B with the same generator tag and lists what is ``missing`` or ``extra``. A generator that
``ran`` is never missing, even when a later generator replaced every part it wrote.
``round_trip_differences`` compares the database and both interfaces of an import with those of the schema
generated from it and re-imported; they must be equal except for edits the user meant.

Ids are ``db:component:...``, so a re-sync matches the same element again. Limits: a live read reports no
triggers or procedures, a generator outside the table above adds no part to View B, and the editor shows View B's
detail through the request flag, not an in-diagram expand.

Mapping rules
-------------

* A table becomes a class and a column an attribute of the matching primitive type
  (``VARCHAR`` → ``str``, ``DECIMAL`` → ``float``, MySQL's ``TINYINT(1)`` → ``bool``). A
  nullable column is an optional attribute, and the column of a single-column primary key is
  the ``is_id`` attribute.
* The length of a ``VARCHAR(n)`` is the attribute's ``max_length`` when the metamodel in use has that field
  (it is read from ``Property``, so nothing in the importer changes when the field arrives), and is then
  not listed. A ``CHAR(n)`` keeps its length too, but is still listed: the generators write it as
  ``VARCHAR``: ``CHAR(2)`` and ``VARCHAR(2)`` are both a string of at most 2 characters in the model, and the
  difference (fixed length, padding) is the database's, so it is recorded. A column's character set and collation are not held and stay a type detail. With a metamodel
  that has no ``max_length``, every length is a type detail, as before.
* The digits of a ``DECIMAL(p, s)`` or ``NUMERIC(p, s)`` are the ``precision`` and ``scale`` of a ``float`` attribute
  when the metamodel in use has those fields (a ``NUMERIC(p)`` has scale 0), and are then not listed; the
  SQL generator writes them back as ``DECIMAL(p, s)``. A pair that is no valid one (a scale above the precision)
  or a bare ``DECIMAL`` stays as it was.
* A server default becomes the attribute's ``default_value``, typed as the generators read it: ``DEFAULT 0`` of a
  boolean column is ``False``, ``'7'`` of an integer column is ``7``, a number of a ``DECIMAL`` is a ``float``,
  a date or time is its ISO text and a string is its text (parentheses and a cast such as ``::character varying`` are
  taken off). The SQL generator writes it back as a ``DEFAULT`` clause. A default that is no value of the column's
  type, such as ``CURRENT_TIMESTAMP``, ``now()`` or ``nextval('s')``, is listed as a ``default`` feature not covered yet, and so is any
  default of a foreign key column (the generators write that column from the association).
* A column of an enumerated type is typed by an enumeration: one per named database type,
  else one per column. A default naming one of its values becomes the attribute's default (the literal's name).
* A foreign key becomes a binary association, and its columns are not attributes, a primary key
  column that is also a foreign key included (a generated table gets its own ``id`` primary key, and the
  key column stays unique: the round-trip check counts that as the same schema). The end on the referencing class is ``0..1`` when the key
  columns are nullable, else ``1..1``. The end on the referenced class is ``0..1`` when the key
  columns are unique or are the primary key (one-to-one), else ``0..*``.
* A link table (exactly two foreign keys and no other column) becomes a many-to-many
  association named after the table, instead of a class.
* A ``CHECK`` that compares one column with a literal (``price > 0``, ``qty >= 1 AND qty <= 100``,
  ``status = 'open'``) becomes an OCL invariant on the class (``context product inv price_ok: self.price > 0``),
  the form the SQL generator writes back as a ``CHECK``. A check the reader cannot express this way (``OR``, ``IN``,
  functions, two columns) stays listed as a ``check`` feature not covered yet, with the reason.

Element ids
-----------

Each element gets an id derived from its source, so a later read of the same schema matches
elements by id: ``db:table:order``, ``db:column:order:customer_id``,
``db:fk:order:customer_id`` (an association) and ``db:fk_end:order:customer_id:ref`` (its end),
``db:link:order_product``, ``db:enum:status``. The ids use only the characters the web editor
keeps (``[A-Za-z0-9_:-]``, at most 128): a name with other characters has them replaced and a
hash of it appended.

Features not covered yet
------------------------

Following aspects may be lost due to limited support. What the model cannot hold is not dropped silently:
each item is a ``Deviation`` of the result (the editor lists them as "Features not covered yet"),
with its kind, the source item and the id of the element it concerns, and a warning is logged.
The kinds (``DeviationKind``) are a type detail (a length or precision the metamodel cannot hold, ``UNSIGNED``, a character set, the fixed length of a ``CHAR``), a type typed
as a string (``JSON``, ``BLOB``, an unknown type), a server default that is an expression, not a value, a composite or missing
primary key, a primary key that is also a foreign key, a unique constraint, an index, a check, an ``ON DELETE`` / ``ON UPDATE`` action,
a foreign key to a table that is not a class, a foreign key to a column that is not the
primary key (``fk_target``), a comment the generators do not write (``comment``), a view, a nullable column the model can only hold as mandatory (``nullable_lost``: an attribute that is unique through
``is_external_id`` cannot be optional in the editor), an identifier renamed to be a valid B-UML name,
and a statement of a dump the reader does not understand, such as a trigger or a procedure (``not_read``, with its line).
A live read reports none of the last kind: it asks the database for tables, views and their constraints only.
A ``generated_name`` item is a table or column the generators would name differently: they
name a foreign key column after its association end plus ``_id``, make it one column, name a
link table after the association in lower case and its columns after the association ends. A
database migrated from the source to the generated schema would rename these columns.

Each item also has a ``limit``: ``model`` when B-UML cannot hold the item (a composite key, a nullable unique column, an index, an
``ON DELETE`` action, a view), ``generator`` when the model can hold it or could, but the SQL generator does not write it (the check is made with that generator; other generators were not compared)
(a comment, a generated name), and ``None`` when the cause is not decided (a unique constraint).

Checking the round trip
-----------------------

Nothing missing from the list of features not covered yet differs. ``fidelity.check_fidelity(source, regenerated,
deviations)`` compares the source snapshot with a snapshot read back from the schema a generator wrote for the
recovered model, and pairs each difference (a column, a type, a default, a key, a constraint, a view) with the
``Deviation`` that explains it. ``unexplained(...)`` returns those with none: each is a defect of the mapping, or a
generator behaviour it does not record. The check imports no generator, so the caller regenerates (the SQL generator,
SQLite) and reads the result back. A SQLite file's foreign key actions (``ON DELETE``) are read only from table-level
``FOREIGN KEY`` clauses, which is what SQLAlchemy reflects.

Some differences are *cosmetic*: the two sides mean the same, so no feature is owed and nothing is counted as lost.
They are a type spelled twice (``INT``, ``INTEGER``), a constraint the generator names itself, a server default
written back as another literal of the same value (``0.00`` and ``0.0``), a check that is the same condition with other
quotes or parentheses, the index the SQL script adds on each foreign key, the ``id`` key a table with a shared primary
key gets, and SQLite numbering an ``INTEGER`` primary key itself.

Who owns what is lost
~~~~~~~~~~~~~~~~~~~~~

``attribution.attribute(snapshot, model, deviations, regenerated)`` turns the same comparison into ``Finding``
objects. A finding holds the value in the source, in the class model and in the regenerated schema, and one owner:

* ``importer``: the model lacks it though the metamodel could hold it;
* ``metamodel``: the model has no place to store it;
* ``generator``: the model has it, but the generated output does not;
* ``cosmetic``: equal in meaning, listed apart and not counted as a feature not covered yet.

The owner follows from three facts (the model holds it, the metamodel could hold it, it is cosmetic), so
``classify(...)`` is the one rule and every finding states its reason. A feature the model holds and the regenerated
schema shows again (a column length, a server default, a check the importer turned into an OCL constraint) is no
finding.

``features.py`` lists the SQL features a schema can use (``AUTO_INCREMENT``, ``ENUM``, ``UNSIGNED``, ``CHECK``, ``VIEW``,
``TRIGGER``, ``PROCEDURE``, ...) and assesses each part of the round trip against them. A part has one of these
statuses:

* ``requires update``: the part owns a finding;
* ``untested``: a feature reached it and its own output was not read for it, or nothing of the source reached it;
* ``compatible``: every item that reached it was read and survived;
* ``not reached``: the feature was lost before it, so the part is not charged with it;
* ``includes others``: the part runs other generators and its own files are not read.

The SQL generator is observed by reading its schema back. The generators that write code are observed by the
backend (``generator_probes.observe_generators``): each runs on the class model into a scratch folder and its files
are read **as text**, never imported or run. Three features are looked for, the ones such a generator can carry from
an imported schema:

* ``AUTO_INCREMENT``: in ``sql_alchemy.py`` a single integer primary key SQLAlchemy numbers itself; in
  ``pydantic_classes.py`` an ``id`` the caller does not have to supply;
* ``ENUM``: a column declared with ``Enum(...)``, or a field typed by an ``Enum`` class;
* ``CHECK``: a ``CheckConstraint`` of that name, or a validator whose docstring names the constraint.

Only items that reached the class model are looked for, and a feature the files do not show is a ``generator``
finding with the file and line that was read. The REST API, the backend and the web application include other
generators and write none of those files themselves: they are not run and are not charged with the files they include
(``includes others``).

The trace
---------

``result.trace`` is a ``TraceModel`` with one ``ModelExtraction`` operation, performed by
``actor_name`` (``"user"`` by default) with the ``db_to_buml`` ``ModelGenerator``. It reads one
``CodeArtifact`` per database item (the schema, then each table and, under it, its columns,
foreign keys, unique constraints, indexes and checks), whose content is the item as one line
(``name VARCHAR(50) NOT NULL``). A table's artifact spans its statement's lines. For a dump, the schema's artifact
keeps the dump text (``source_text``, up to one million characters; a larger dump keeps none and a warning is
logged), so the editor can show the lines each table was read from. It writes one ``ModelArtifact`` per recovered element. Each
trace link goes from a database item to an element recovered from it, with the mapping rule as
``RuleEvidence`` (``db_to_buml:column->attribute``, ``db_to_buml:fk->association``...) and a
confidence of 1.

The three steps can also be run separately: ``read_live`` reads a schema into a
``SchemaSnapshot``, ``snapshot_to_buml`` maps a snapshot, and ``recovery_trace`` builds the
trace of a mapping.

The web editor's import returns this trace (as the trace file JSON) with the diagram. Recording is off by default:
the import dialog has a *Record a trace of this import* box (so do the GitHub steps that open a repository, which
keep it for a ``.sql`` file they read), and only when it is ticked does the new project turn
trace recording on and start its trace with this one. The project's trace then starts with this operation.

The editor's Traceability page shows it in the *Timeline* (as a recovery) and in the *Lineage* graph, which starts from
a *Source file* card: picking a table, or the class it became, shows the lines it was read from, with the features not
covered yet on them marked.

Reading the source again (re-sync)
----------------------------------

The database goes on changing after the import, and the user goes on editing the model. A re-sync reads the source
again and merges what changed into the model being edited, without overwriting the edits. Three versions of the class
diagram meet: ``base`` (what the last import or re-sync recovered), ``ours`` (the editor now) and ``theirs`` (the new
recovery). The ids the importer derives from the source (``db:table:order``, ``db:column:order:total``) match an
element in all three, so the merge is element by element: what only the source changed arrives, what only the user
changed stays, and an element both sides changed differently is a conflict, reported with the user's version kept.
When the source gave the same diagram as the last import, the user's diagram comes back untouched.

Each element of the answer carries an origin: ``source`` when it is as the last import made it, ``manual`` when the
user added or edited it since. ``besser.utilities.round_trip`` holds the two comparisons the re-sync builds on:

- ``model_delta(old, new)`` compares two ``DomainModel`` objects by element id and lists the classes, attributes,
  associations and enumerations added, removed or changed (a column that moved from ``VARCHAR`` to ``TEXT`` is one
  change, not a removal and an addition).
- ``migration_between(old, new)`` compares two ``SchemaSnapshot`` objects and gives the SQLite statements that bring a
  database from one to the other (``CREATE TABLE``, ``ALTER TABLE ... ADD COLUMN`` / ``DROP COLUMN``, ``DROP TABLE``).
  SQLite cannot change a column's type or a key in place, so each such change is a comment saying the table needs a
  rebuild. The web editor computes it between the schemas the SQL generator writes for ``base`` and for the merged
  diagram.

The editor offers it as *Re-sync from source* (``POST /besser_api/reverse/resync``, see :doc:`../../web_editor_backend`).
A source that was read already, such as a repository's ``.sql`` file, is merged the same way by
``POST /besser_api/reverse/resync-recovery``, which takes the recovery instead of the source text.

