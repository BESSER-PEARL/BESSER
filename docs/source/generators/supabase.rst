Supabase Schema Generator
=========================

.. warning::

   **Experimental.** The generator covers the common Supabase patterns (UUID keys, a table of users, rows that belong to a
   user) and has :ref:`known limitations <supabase-limitations>`.

The database of a :doc:`class diagram <../buml_language/model_types/structural>` as a migration for `Supabase
<https://supabase.com/>`_, closed by default: a user reaches only what a policy allows.

What you get
------------

One file, ``<YYYYMMDDHHMMSS>_<model>.sql``, that you can run again. Next to the tables it has a trigger that adds a new
user to your table of users, a ``user_id`` on the tables that belong to a user, and row level security policies.

.. code-block:: sql
    :caption: output/\*_library.sql

    CREATE TABLE IF NOT EXISTS public."book" (
        "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        "title" TEXT NOT NULL,
        "pages" INTEGER NOT NULL
    );

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.supabase import SupabaseGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    SupabaseGenerator(library_model).generate()

This model has no class for the users, so every signed-in user can read the books and nobody can change them through the
API. The generator says so in a warning. Name your user class ``User``, or set ``user_root``, and link the other classes to
it: each user then owns their rows.

In the editor: **Generate > Database > Supabase**. In a terminal: ``besser generate supabase model.py -o out``.

Apply it
~~~~~~~~

The generator writes a migration-ready filename like
``20260511132351_supplementassistant.sql``. You have two ways to apply it:

**Cloud (Supabase dashboard):**
Open https://supabase.com/dashboard -> your project ->
**SQL Editor** -> **New query** -> paste the file -> **Run**.

**Local (with the Supabase CLI):**

.. code-block:: bash

    # one-time setup, in your project root:
    supabase init                       # creates supabase/
    supabase start                      # spins up local Postgres/Auth/Studio via Docker

    # apply the generated schema:
    mv output/<generated-file>.sql supabase/migrations/
    supabase db reset                   # wipes local DB, replays all migrations

    # later, push the same schema to your cloud project:
    supabase link --project-ref <your-project-ref>
    supabase db push

Requires `Docker Desktop <https://www.docker.com/products/docker-desktop/>`_
and the `Supabase CLI <https://supabase.com/docs/guides/cli/getting-started>`_
(``npm install -g supabase`` or ``scoop install supabase``).

The same SQL works in both places; only the apply mechanism differs. The
generated file's header comment summarizes both paths so you don't need to
keep this doc open.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``user_root``: the class of the users, tied to Supabase's ``auth.users``. Default: ``"User"``. With ``None``, or when the
  model has no class of this name, every table is a shared table: the generator logs a warning and writes it at the top of
  the file.

What it does not do
-------------------

- **Decide who may write to shared data.** A table without an owner is read-only through the API until you
  :ref:`add a policy <supabase-shared-tables>`.
- **Store association classes.** Only the plain link is written: the generator logs a warning, which is in the file too.
- **Create the application.** It writes the database only.

:ref:`supabase-limitations` has the full list.

What gets generated
-------------------

Three terms used throughout:

- **user-root**: the class that mirrors ``auth.users`` (set via the
  ``user_root`` parameter; default name ``"User"``).
- **per-user table**: any class reachable from the user-root by following
  associations. The generator denormalizes a ``user_id`` column onto each one
  so a single RLS predicate (``user_id = auth.uid()``) covers it.
- **shared table**: every other table, junction tables included. Signed-in users
  can read it and nobody can write to it through the API, see
  :ref:`supabase-shared-tables`.

A ``str`` attribute with a ``max_length`` (see :ref:`buml-property-max-length`) becomes ``VARCHAR(n)``;
without one it stays ``TEXT``.
A ``float`` attribute with a ``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) becomes ``NUMERIC(p, s)``;
without one it stays ``DOUBLE PRECISION``. PostgreSQL rounds further digits after the point.

The rules of the class diagram are part of the tables, as the browser writes to them directly:

- The **default** of an attribute is the ``DEFAULT`` of its column. A date and time without a time zone is in UTC. A
  default that is no value of the type stops the generation; "now" for a date gives a warning and no ``DEFAULT``.
- A **value range** (``min_value``, ``max_value``) is a ``CHECK``.
- An **external id** is ``UNIQUE``, and several of one class are unique together. In a per-user table each user has
  values of their own (``UNIQUE ("user_id", "ref")``): two users can both store an order ``A-1``.
- The foreign key of a **one-to-one** association is ``UNIQUE``.
- A record links only **records its user can read**. A trigger, ``check_linked_rows``, refuses the others with
  ``invoice.customer_id refers to a row of customer that you cannot read``: without it a user could attach an invoice to
  the customer of somebody else, who could then not delete that customer. It looks at new and changed links only, not at
  links to the user class, and lets the secret key of the project store what it wants. To let a user link a record of
  others, let them read it: add a ``SELECT`` policy to its table.

**For the user-root class:**

- Its ``is_id`` attribute, under its own name, as ``UUID PRIMARY KEY REFERENCES
  auth.users(id) ON DELETE CASCADE`` (no ``gen_random_uuid()`` default -- the id
  comes from ``auth.users``). If the modeler forgot to mark any attribute with
  ``is_id``, an ``id`` column is injected automatically so the auth integration
  doesn't silently break.
- A ``handle_new_user()`` trigger function with ``SECURITY DEFINER`` and
  ``SET search_path = ''`` (defense in depth against search-path injection).
  The insert uses ``ON CONFLICT (<key>) DO NOTHING`` so re-runs and admin
  pre-seeding don't break signup.
- Every other column, foreign keys included, is nullable, also for a required
  attribute: the trigger creates the row with only its key, and the app fills
  in the profile after the sign-up.
- RLS enabled with all four policies (``SELECT`` / ``INSERT`` / ``UPDATE`` /
  ``DELETE``), each ``TO authenticated`` and keyed on
  ``(SELECT auth.uid()) = <key>``.

**For every other class:**

- ``UUID PRIMARY KEY DEFAULT gen_random_uuid()`` for the attribute with
  ``is_id=True``, under its own name (``isbn``, ``authorId``). If the modeler
  marked no attribute with ``is_id``, an attribute named ``id`` becomes this key;
  without one, an ``id`` column is injected automatically. Foreign keys
  reference the key by its name.
- A denormalized ``user_id UUID NOT NULL REFERENCES public.<user_root>(<key>)
  ON DELETE CASCADE`` column *if* the class is reachable from the user-root via
  associations.
- For a per-user table, an index on ``user_id``.
- For a per-user table, RLS enabled with all four policies, each ``TO authenticated`` and keyed on
  ``(SELECT auth.uid()) = user_id``. ``UPDATE`` policies include a ``WITH
  CHECK`` clause so authenticated users can't transfer rows to another user by
  rewriting ``user_id``.
- For a shared table, RLS enabled with one policy, ``<table>_select_shared``:
  ``SELECT`` for ``authenticated``.

**For each 1:1 / 1:N association:**

- FK column added via ``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``
  (so table order doesn't matter), plus a ``CREATE INDEX IF NOT EXISTS`` for
  the FK column. An attribute that has the name of the column already
  (``customer_id``) keeps it, and the FK column becomes ``customer_id_fk``.
- One link of a class to the user-root is its ``user_id``: the owner of the row.
  With several, that is the end called ``user``, or else a required one before
  an optional one, or else the first by name. The others have a column of their
  own (``reviewer_id``), and so has a link from a user to a user
  (``manager_id``). A warning names the owner, as the other users cannot reach
  the row: for that, add a policy such as ``USING ((SELECT auth.uid()) =
  "reviewer_id")``.
- When two classes need each other (a department its head, an employee their
  department), one of the two columns accepts an empty value, or no first row
  could be stored. A comment above it says so. A column of an older file stays as it is:
  ``ALTER TABLE public."employee" ALTER COLUMN "department_id" DROP NOT NULL;``.
- What deleting the referenced row does: it deletes the parts of a composition
  (``ON DELETE CASCADE``), empties an optional reference (``ON DELETE SET NULL``),
  and is refused while a required one points at the row. Deleting an account still
  deletes all rows of that user, and the rows with a required link to that user.

**For each M:N association:**

- A junction table named after the association, with two UUID FK columns
  (one per endpoint, derived from the end names) and a composite
  ``PRIMARY KEY`` over them. Both FKs use ``ON DELETE CASCADE``. If either
  endpoint is per-user, the junction itself becomes per-user: it gets a
  denormalized ``user_id`` column, an index, and the full RLS policy set
  (unless one end is called ``user`` and is the user-root: its FK column
  ``user_id`` does double duty). An end ``user`` to another class, here or in
  a 1:N association, gives ``user_<class>_id``.

**For each enumeration:**

- A ``CREATE TYPE ... AS ENUM``. When the type exists, the file adds the
  literals it does not have; one that is no longer in the model stays, as rows
  may use it. Enumerations with no literals are skipped (an empty ``ENUM ()``
  is not valid Postgres).

**Grants:**

- ``GRANT SELECT, INSERT, UPDATE, DELETE`` ``TO authenticated`` on each table the
  file creates. A table that exists keeps the grants it has, see
  :ref:`supabase-existing-tables`.
- ``GRANT USAGE ON SCHEMA public`` when the schema is empty or has no privileges
  at all, like one that was dropped and created again. PostgreSQL and Supabase
  give it by default. See :ref:`supabase-existing-tables`.

**Idempotency:**

- The script can run again on an existing schema: it creates what is missing
  (tables, indexes, foreign keys), replaces the sign-up function and its
  trigger, and follows :ref:`supabase-existing-tables` for the rest.
  ``CREATE TABLE IF NOT EXISTS`` does **not** add new columns to an existing
  table; if you change attributes on a class, drop the table first or write a
  manual migration.
- A table gets its row level security, grants and policies in the same statement
  that creates it: a script that stops half-way leaves no new table without them.

Sample output
-------------

For the simple ``User --< IntakeSchedule`` model, the generator emits roughly
the following (abbreviated for brevity):

.. code-block:: sql
   :force:

    -- user-root mirrors auth.users (no gen_random_uuid default). In the file it is
    -- in a statement like the one of the next table.
    -- Note: keep email/password/phone OUT of this table -- they live in
    -- auth.users. See Known limitations #3.
    CREATE TABLE IF NOT EXISTS public."user" (
        "id" UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
        "display_name" TEXT  -- nullable: the trigger inserts only the key
    );

    -- per-user table, with denormalized user_id. One statement creates and closes it.
    DO $BESSER$
    DECLARE
        -- NULL: there is no such table yet
        had_row_security BOOLEAN := (SELECT rowsecurity FROM pg_tables
            WHERE schemaname = 'public' AND tablename = 'intakeschedule'::name);
    BEGIN
    CREATE TABLE IF NOT EXISTS public."intakeschedule" (
        "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        "time" TIMESTAMPTZ NOT NULL,
        "user_id" UUID NOT NULL REFERENCES public."user"("id") ON DELETE CASCADE
    );
    IF had_row_security IS NULL THEN
        ALTER TABLE public."intakeschedule" ENABLE ROW LEVEL SECURITY;
        GRANT SELECT, INSERT, UPDATE, DELETE ON public."intakeschedule" TO authenticated;
    END IF;
    IF had_row_security IS NOT TRUE THEN
        -- one RLS policy of four
        DROP POLICY IF EXISTS "intakeschedule_update_own" ON public."intakeschedule";
        CREATE POLICY "intakeschedule_update_own" ON public."intakeschedule"
            AS PERMISSIVE FOR UPDATE
            TO authenticated
            USING ((SELECT auth.uid()) = "user_id")
            WITH CHECK ((SELECT auth.uid()) = "user_id");
    END IF;
    END $BESSER$;
    CREATE INDEX IF NOT EXISTS "idx_intakeschedule_user_id"
        ON public."intakeschedule"("user_id");

    -- mirror trigger: SECURITY DEFINER + empty search_path + ON CONFLICT
    CREATE OR REPLACE FUNCTION public.handle_new_user()
    RETURNS TRIGGER LANGUAGE plpgsql SECURITY DEFINER SET search_path = ''
    AS $BESSER$
    BEGIN
        INSERT INTO public."user" ("id") VALUES (NEW.id)
        ON CONFLICT ("id") DO NOTHING;
        RETURN NEW;
    END;
    $BESSER$;
    DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
    CREATE TRIGGER on_auth_user_created AFTER INSERT ON auth.users
        FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

The three Supabase-specific patterns to notice:

- ``(SELECT auth.uid())`` wraps the auth function so Postgres evaluates it
  once per query instead of once per row (Supabase RLS performance
  guidance).
- ``TO authenticated`` pins each policy to the authenticated role; without
  it, the policy applies to every role including ``anon``.
- ``WITH CHECK`` on ``UPDATE`` policies prevents authenticated users from
  rewriting ``user_id`` to transfer rows to a different user.

Output structure
----------------

A single ``<timestamp>_<slug>.sql`` file with sections in this order:

1. Header comment + ``pgcrypto`` note
2. Check of the tables that exist: it stops before the first change when one
   does not fit the model (:ref:`supabase-existing-tables`)
3. Enumerations (skipped if none)
4. Tables (user-root first so inline FKs to it resolve), each with its row
   level security, grants and policies, followed by its ``user_id`` index when
   applicable
5. ``handle_new_user`` function + trigger on ``auth.users``
6. Association FKs via ``ALTER TABLE``, each followed by an index on the FK
   column (that of a one-to-one association has the index of its ``UNIQUE``)
7. ``check_linked_rows`` function + a trigger on each table with links

.. _supabase-shared-tables:

Shared tables
-------------

A table that belongs to no user, such as a list of countries, can be read by every signed-in user. Nobody can add,
change or delete its rows through the API. Fill it in the SQL editor, in a migration, or from a server with the
project's secret key. That key bypasses row level security, but its role ``service_role`` still needs a grant on the
table. Supabase no longer gives it one by default on new tables, and the generated file does not either: the server
then gets ``permission denied for table country``. If it does, run:

.. code-block:: sql

    GRANT SELECT, INSERT, UPDATE, DELETE ON public."country" TO service_role;

To let the app write to it, add a policy in a migration of your own, so that a new generated file does not lose it:

.. code-block:: sql

    -- signed-in users may add countries
    CREATE POLICY "country_insert" ON public."country" FOR INSERT TO authenticated WITH CHECK (true);

    -- or: signed-in users may read, add, change and delete every row
    CREATE POLICY "country_all" ON public."country" FOR ALL TO authenticated USING (true) WITH CHECK (true);

PostgreSQL allows what any policy of the table allows. That matters when a table changes between the two kinds:

- **From shared to per-user** (the class is now linked to the user class): a table that exists has no ``user_id`` yet,
  and the new file cannot tell who owns its rows. It stops before its first change, and the table stays as open as it
  was. Follow the steps in :ref:`supabase-shared-to-users`.
- **From per-user to shared** (the link is gone, or the user class was renamed and ``user_root`` was not): sharing the
  table would let every signed-in user read the rows of all the others. The new file does not do that: it keeps the
  policies, and stops before its first change unless there is a ``<table>_select_shared`` or a ``<table>_select_none``.
  If the rows belong to users, correct the model or ``user_root`` and generate again. To go on with the table as it is,
  run the statement of the message. To share it, replace its policies, then run the file again:

.. code-block:: sql

    DROP POLICY IF EXISTS "category_select_own" ON public."category";
    DROP POLICY IF EXISTS "category_insert_own" ON public."category";
    DROP POLICY IF EXISTS "category_update_own" ON public."category";
    DROP POLICY IF EXISTS "category_delete_own" ON public."category";
    DROP POLICY IF EXISTS "category_own" ON public."category";
    CREATE POLICY "category_select_shared" ON public."category" FOR SELECT TO authenticated USING (true);

The table still has its mandatory ``user_id`` (the user table has none). If the new file adds a column for the link to
the user class, such as ``owner_id``, rename ``user_id`` to that name before you run the file: a mandatory link cannot
be added to a table with rows. Otherwise make ``user_id`` optional, so that new rows do not need an owner:

.. code-block:: sql

    ALTER TABLE public."category" RENAME COLUMN "user_id" TO "owner_id";
    -- or, without such a column in the new file
    ALTER TABLE public."category" ALTER COLUMN "user_id" DROP NOT NULL;

Conventions
-----------

- All identifiers are double-quoted in DDL to bypass Postgres reserved words
  (``user``, ``time``, ``order``, etc.). Embedded double-quotes in names are
  doubled (``"`` → ``""``) and enum literal single-quotes are doubled
  (``'`` → ``''``) before reaching the template, so a malicious or malformed
  model name cannot break out of the quoted identifier or string literal. The
  ``DO`` blocks and the sign-up function are quoted with ``$BESSER$``, or with
  ``$BESSER0$`` and so on when a name in the model contains that.
  Names containing ``NUL`` / ``CR`` / ``LF`` are rejected with ``ValueError``.
- Class names become table names via simple lowercasing (``IntakeSchedule`` ->
  ``intakeschedule``). No automatic pluralization or snake_case conversion --
  pick the names you want in the model. When a class and a many-to-many
  association have the same name (``Enrollment`` and ``enrollment``), only the
  class gets a table. The same goes for two names that differ only in case or
  only after their first 63 bytes. The generator logs a warning, which is in
  the file too: rename one of them.
- PostgreSQL keeps 63 bytes of a name. The policies of a table with a name of
  more than 49 bytes start with the first 49, so that their endings
  (``_select_own``, ``_select_shared``) stay whole.
- Postgres type mapping: ``str`` → ``TEXT``, ``int`` → ``INTEGER``,
  ``float`` → ``DOUBLE PRECISION``, ``bool`` → ``BOOLEAN``, ``date`` →
  ``DATE``, ``time`` → ``TIME``, ``datetime`` → ``TIMESTAMPTZ``,
  ``timedelta`` → ``INTERVAL``, ``any`` → ``JSONB``. Enumerations are
  emitted as Postgres ``ENUM`` types.

.. _supabase-limitations:

Known limitations
-----------------

1. **All ``is_id`` attributes become UUID.** There's no per-attribute opt-out.
   This is intentional for Supabase but means integer-id lookup tables get
   UUIDs anyway.

2. **Reachable means per-user.** Any class reachable from the user-root via
   associations, its own or inherited, gets a ``user_id`` and per-user RLS, and
   so does every subclass of such a class or of the user-root. An attribute
   ``user_id`` of such a class is that column. This catches genuinely
   per-user data but also incorrectly tags shared catalog data (e.g., a global
   ``Ingredient`` table linked into the graph) as per-user.

   Worked example for the associations
   ``User --< IntakeSchedule --< Supplement``:

   - ``IntakeSchedule`` is directly associated with ``User`` -> gets
     ``user_id``.
   - ``Supplement`` is associated only with ``IntakeSchedule``, but
     ``IntakeSchedule`` is associated with ``User``, so ``Supplement`` is
     transitively reachable -> also gets ``user_id``.
   - A ``Country`` class with no associations into this graph is **not**
     reachable -> no ``user_id``: it is a shared table, which signed-in users
     can read and nobody can write to through the API.

3. **Auth-owned attributes aren't filtered.** If your user-root class has
   ``email`` / ``password`` / ``phone`` attributes, they are emitted as columns
   on ``public.<user_root>``. Supabase's convention is to keep those in
   ``auth.users`` only. Remove the auth-owned attributes from your user-root
   class before generating.

4. **Shared tables are read-only through the API.** The model cannot say who may
   write to them. Add a policy by hand, see :ref:`supabase-shared-tables`.

5. **Association classes have no table.** For a class attached to an
   association (carrying extra attributes on the relationship itself) only the
   plain link is written, without its attributes and without the links of the class to
   others. A warning names them. To keep them, make it a class with an
   association to each of the two classes it links.

6. **Inheritance is flattened.** No polymorphic discriminator column;
   parent and child classes become independent tables. The table of a subclass
   has the columns, the key and the foreign keys it inherits. A record is in the
   table of its own class only, so a foreign key or junction table of the parent
   class cannot refer to a record of a subclass: associate the subclass itself
   when you need that. The table of a subclass of the user-root (``admin``) is a
   per-user table like any other: every signed-in user can insert a row of their
   own, so a row there does not make its owner an administrator.

7. **No ``created_at`` / ``updated_at`` columns.** Add them as attributes on
   your model if you want them; the generator doesn't inject audit columns
   automatically.

8. **No Realtime publication.** To enable change subscriptions, run
   ``ALTER PUBLICATION supabase_realtime ADD TABLE public."<table>";``
   manually after generation.

9. **OCL constraints are not enforced.** Only the value range of an attribute is.
   Add a ``CHECK`` or a trigger by hand for other rules.

10. **A table that exists keeps its columns.** Defaults, checks, unique keys and
    delete rules are only in the tables and foreign keys the file creates. Change
    an older table in a migration of your own, for example
    ``ALTER TABLE public."review" ADD CHECK ("stars" BETWEEN 1 AND 5);``.

.. _supabase-existing-tables:

Tables that exist
-----------------

A new file gives nobody more access to a table that exists, except in a schema that was made again (see below). What you
revoked, dropped or narrowed stays that way:

- **Grants** stay as they are, column privileges included. When the app gets ``permission denied for table note``,
  grant what it needs yourself:

  .. code-block:: sql

      GRANT SELECT, INSERT, UPDATE, DELETE ON public."note" TO authenticated;

- **Policies** of a table with row level security stay as they are. One exception: a table that belongs to users loses
  ``<table>_select_shared``, the policy with which every signed-in user reads a shared table.
- **A table without row level security** gets it, with the policies of the file. They only take access away: before,
  everyone with a grant reached every row.
- **The schema** ``public``: signed-in users get ``USAGE`` on it when it is empty, or when it has no privileges at all,
  as after ``DROP SCHEMA`` and ``CREATE SCHEMA``. They then also reach your own tables there that they have a grant on.
  In any other case the file cannot tell whether somebody revoked it: it changes nothing, and warns when signed-in users
  cannot use the schema. When the app gets ``permission denied for schema public``, run:

  .. code-block:: sql

      GRANT USAGE ON SCHEMA public TO authenticated;

**When the file stops.** The file looks at the tables that exist before its first change. It stops when one of them does
not fit the model, and the message names each one with what to do. Then run the file again.

- **The column for the user is missing.** The rows belong to users in the model, and the table has no ``user_id``.
  Follow :ref:`supabase-shared-to-users`. On the user table it is the key that has another name in the database: rename
  it (step 3 of :ref:`supabase-upgrade-inheritance`).
- **No policy for reading fits.** This is about tables with row level security, whoever turned it on: you, the
  dashboard, or a trigger that does it for every new table. A shared table needs ``<table>_select_shared``. A table of
  users needs any other policy for ``SELECT``, or one for ``ALL`` with another condition than ``true``. On both,
  ``<table>_select_none`` is enough.

For the second case the message has a statement that gives the access of the model, and one that adds no access:

.. code-block:: sql

    -- a shared table: every signed-in user reads all rows
    CREATE POLICY "country_select_shared" ON public."country" FOR SELECT TO authenticated USING (true);

    -- a table of users: each user reads, adds, changes and deletes their own rows and no others
    DROP POLICY "everyone" ON public."note";
    CREATE POLICY "note_own" ON public."note" TO authenticated USING ((SELECT auth.uid()) = "user_id");

    -- or, on either: add no access
    CREATE POLICY "note_select_none" ON public."note" FOR SELECT TO authenticated USING (false);

- PostgreSQL allows what any policy of the table allows. So the statement for a table of users drops every policy that
  allows something, by name, before it creates ``<table>_own``. Look at the names before you run it. Policies made
  ``AS RESTRICTIVE`` stay.
- ``<table>_select_none`` allows nothing and closes nothing: your own policies and grants keep working, also a policy
  that leaves every row open. Later files keep it.
- When a policy of a shared table uses a function of the schema ``auth``, such as ``auth.uid()``, the rows may belong to
  users. The message then has no statement that shares them. See :ref:`supabase-shared-tables`.

``psql`` without ``ON_ERROR_STOP`` goes on after the message. The rest of the file follows the same rules: it creates
the new tables and does not open those the message names. A table without the column for the user gives more errors, and
is closed: it gets row level security and loses ``<table>_select_shared``, unless that policy is ``AS RESTRICTIVE``.

Re-running on an existing schema
--------------------------------

The script is idempotent for schema *structure* but not for column changes.
If you modify a class's attributes, ``CREATE TABLE IF NOT EXISTS`` won't add
the new columns. The cleanest re-run is to drop the schema first:

.. code-block:: sql

    -- Replace with your actual table list
    DROP TABLE IF EXISTS
        public."user", public."ingredient", public."intakeschedule",
        public."ingredientcontent", public."supplement", public."dosagereference"
        CASCADE;
    DROP FUNCTION IF EXISTS public.handle_new_user() CASCADE;
    DROP FUNCTION IF EXISTS public.check_linked_rows() CASCADE;
    DROP TYPE IF EXISTS "unit";

The ``CASCADE`` on ``handle_new_user`` also removes its trigger on
``auth.users``, releasing the lock that can make full-script re-runs slow.

To keep the data, change the tables by hand and run the new file afterwards.

.. _supabase-upgrade-shared:

Upgrading a schema with shared tables from before 9.1.0
-------------------------------------------------------

Before version 9.1.0 a shared table had no row level security: every signed-in user could read, change and delete its
rows. Running a new file closes these tables for writing, also the ones that exist. If the app writes to one of them,
add a policy for it first (see :ref:`supabase-shared-tables`). A table whose grants you revoked stays closed for reading
as well. A table that has row level security already is not changed (see :ref:`supabase-existing-tables`).

In a project with Supabase's older default privileges, the app could also read these tables without signing in. After
the new file it gets no rows and no error. Add a policy for a table it reads before the sign-in, such as the countries
of a sign-up form:

.. code-block:: sql

    CREATE POLICY "country_read" ON public."country" FOR SELECT TO anon USING (true);

To close shared tables without running a new file, use the query of step 1 below and give each one its read policy:

.. code-block:: sql

    CREATE POLICY "country_select_shared" ON public."country" FOR SELECT TO authenticated USING (true);

.. _supabase-shared-to-users:

A shared table that belongs to users in the new model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give its rows an owner before you run the new file. Do this for every table that has a ``user_id`` only in the new file,
junction tables included.

If the user class is new as well, the database has no user table yet. Run its statement from the new file first: the
first ``DO`` block under *Tables*, after the enumerations it uses. Then add everyone who signed up already:

.. code-block:: sql

    INSERT INTO public."user" ("id") SELECT id FROM auth.users ON CONFLICT DO NOTHING;

Close the table. The second statement changes nothing: it prints one line for each policy of the table. Run these lines
as well. A policy that stays, such as a ``category_all`` of your own, would leave every row open:

.. code-block:: sql

    ALTER TABLE public."category" ENABLE ROW LEVEL SECURITY;
    SELECT format('DROP POLICY %I ON public.%I;', policyname, tablename)
    FROM pg_policies WHERE schemaname = 'public' AND tablename = 'category';

Then add the owner and the policy for it, and run the new file. If the table already has a column for the link to the
user class, such as ``owner_id``, rename that one to ``user_id`` instead of adding it:

.. code-block:: sql

    ALTER TABLE public."category"
        ADD COLUMN "user_id" UUID REFERENCES public."user"("id") ON DELETE CASCADE;
    UPDATE public."category" SET "user_id" = '...' WHERE "id" = '...';
    ALTER TABLE public."category" ALTER COLUMN "user_id" SET NOT NULL;
    CREATE POLICY "category_own" ON public."category" TO authenticated USING ((SELECT auth.uid()) = "user_id");

.. _supabase-upgrade-inheritance:

Upgrading a schema with inheritance from before 9.1.0
-----------------------------------------------------

Before version 9.1.0 only the classes *associated* with the user class got an owner and policies. When the model
has a generalization, these tables had none, and every signed-in user could read, change and delete their rows. In a
project with Supabase's older default privileges, so could anyone with the app's public key, without signing in:

- the table of a subclass (``employee``, below ``person``);
- every table reached only through a subclass (``project``, led by an employee), and its junction tables;
- the table of the parent of the user class, and what is associated with that parent.

The new file cannot repair a table that exists. Send each step below as a query of its own: Supabase runs a query
as one transaction, so one failing line undoes all the others.

**Step 1: close the tables, now.** This changes nothing. It prints one line for every table without row level
security:

.. code-block:: sql

    SELECT format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', relname)
    FROM pg_class
    WHERE relnamespace = 'public'::regnamespace AND relkind = 'r' AND NOT relrowsecurity
    ORDER BY relname;

Run the printed lines. The app sees no rows of a closed table until step 3 is done. For a shared table, such as a list
of countries, you can create its ``<table>_select_shared`` policy right away (see :ref:`supabase-upgrade-shared`). A
shared table is read-only after step 3, also when you leave it out here: if the app writes to it, add a policy (see
:ref:`supabase-shared-tables`).

**Step 2: give the rows an owner.** Generate the new file and compare the columns of each of its tables, junction
tables included, with those the database has:

.. code-block:: sql

    SELECT table_name, string_agg(column_name, ', ' ORDER BY ordinal_position)
    FROM information_schema.columns WHERE table_schema = 'public' GROUP BY table_name;

Add what is missing, without ``NOT NULL``: ``user_id``, and on a subclass the columns and foreign keys it inherits
(the ``ADD COLUMN`` lines further down in the file count too). ``user_id`` references the key the user table has
*now*, also when the new file has another name for it (step 3):

.. code-block:: sql

    ALTER TABLE public."employee"
        ADD COLUMN "name" TEXT,
        ADD COLUMN "city_id" UUID REFERENCES public."city"("id") ON DELETE CASCADE,
        ADD COLUMN "user_id" UUID REFERENCES public."user"("id") ON DELETE CASCADE;
    ALTER TABLE public."project"
        ADD COLUMN "user_id" UUID REFERENCES public."user"("id") ON DELETE CASCADE;
    ALTER TABLE public."knows_skill"
        ADD COLUMN "user_id" UUID REFERENCES public."user"("id") ON DELETE CASCADE;

Fill them. Nothing in the old tables says who owns an employee, so that is for you to know; what is linked to an
employee takes the owner from it:

.. code-block:: sql

    UPDATE public."employee" SET "name" = '...', "city_id" = '...', "user_id" = '...' WHERE "id" = '...';
    UPDATE public."project" p SET "user_id" = e."user_id"
        FROM public."employee" e WHERE e."id" = p."lead_id";
    UPDATE public."knows_skill" k SET "user_id" = e."user_id"
        FROM public."employee" e WHERE e."id" = k."employees_id";

A row without an owner stays hidden from everyone. Once a table has none left, make its columns mandatory as in the
new file, for example ``ALTER TABLE public."employee" ALTER COLUMN "user_id" SET NOT NULL;``.

**Step 3: rename inherited keys, and run the new file.** A subclass that inherits its identifier has it under the
name the parent gives it, where the table has ``id``. Do not rely on an error to notice it. On the user table a
missing rename stops the new file, or breaks every sign-up when the file is run statement by statement; on another
table the file can run without an error and leave the old name, which the app does not find. This lists the keys the
database has:

.. code-block:: sql

    SELECT conrelid::regclass AS "table", pg_get_constraintdef(oid) AS "key"
    FROM pg_constraint WHERE contype = 'p' AND connamespace = 'public'::regnamespace ORDER BY 1;

Compare it with the ``PRIMARY KEY`` of each subclass in the new file, write a line for each name that differs above
the first statement of the file, and run it all as one query. Foreign keys and policies follow the rename:

.. code-block:: sql

    ALTER TABLE public."user" RENAME COLUMN "id" TO "party_id";
    -- the whole new file

The tables you closed in step 1 have no policy yet, so the file stops, and its message has a statement for each of them
(see :ref:`supabase-existing-tables`). Run these statements, then the renames and the file again.

A foreign key called ``user_id`` that references another class than the user (an association end ``user`` to
``Admin``) is ``user_admin_id`` now: rename it in step 2, before adding ``user_id``.

At the end run the query of step 1 again: it lists only tables that are not in the model.

Trace Links
-----------

The generator records which lines of the migration file come from which model element: after ``generate()``,
``generator.traced_files[<file name>].regions`` (the key is the timestamped file name) lists, for every class,
attribute, association, enumeration and enumeration literal that has an ``id`` (as every element drawn in the web
editor does), the line ranges rendered from it and the template block that rendered them (``table``, ``attribute``,
``association_end``, ``foreign_key``, ``enumeration``, ``literal``, ``grant``, ``row_level_security``,
``auth_trigger``). A class's or a many-to-many association's ``CREATE TABLE`` holds its columns' lines; a one-to-many
association is the ``ALTER TABLE`` that adds its foreign key. Columns the generator adds itself (the surrogate
``id``, ``user_id``) belong to no element. Recording them does not change the generated file.
``build_generation_trace`` in ``besser.utilities.generation_trace`` turns them into a :doc:`traceability model
<../buml_language/model_types/traceability>`; the web editor shows them on its *Traceability* page.

Related
-------

- :doc:`sql` -- generic SQL generator (multiple dialects, no auth/RLS).
- :doc:`alchemy` -- SQLAlchemy ORM generator (used as the Postgres compile
  path by ``SQLGenerator``).
