Supabase Schema Generator
=========================

.. warning::

   **Experimental.** This generator is in preview. It targets the most common
   Supabase patterns (UUID primary keys, ``auth.users`` mirroring, per-user
   RLS) but has known gaps -- see :ref:`supabase-limitations` below.

The Supabase generator produces a single migration-style
``<YYYYMMDDHHMMSS>_<model>.sql`` file you can either paste into the Supabase
SQL Editor or drop straight into ``supabase/migrations/`` for the CLI. It
emits Postgres DDL plus the Supabase-specific pieces: ``auth.users``
cascading, a ``handle_new_user`` trigger, denormalized ``user_id`` columns
on per-user tables, explicit ``GRANT``\ s, and Row Level Security policies
that follow Supabase's documented best practices.

Quick start
-----------

.. code-block:: python

    from besser.generators.supabase import SupabaseGenerator

    generator = SupabaseGenerator(
        model=my_model,
        output_dir="output",
        user_root="User",  # class name that maps to auth.users
    )
    generator.generate()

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

Parameters
----------

- ``model``: The input B-UML structural model.
- ``output_dir``: Optional output directory (default: ``output/`` in the current directory).
- ``user_root``: Name of the class that should mirror ``auth.users`` (default:
  ``"User"``). Pass ``None`` for a schema without a user table and sign-up trigger.
  With ``None``, or when the model has no class of this name, every table is a
  shared table: the generator logs a warning and writes it at the top of the file.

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
  the FK column. FKs pointing **at** the user-root are suppressed -- the
  denormalized ``user_id`` covers them.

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

- A ``CREATE TYPE ... AS ENUM`` wrapped in a ``DO $$ ... EXCEPTION WHEN
  duplicate_object THEN NULL; END $$`` block (idempotent). Enumerations with
  no literals are skipped (an empty ``ENUM ()`` is not valid Postgres).

**Grants:**

- A single combined ``GRANT SELECT, INSERT, UPDATE, DELETE`` on all generated
  tables ``TO authenticated``, plus ``GRANT USAGE ON SCHEMA public``. Supabase
  ships sensible default privileges, but emitting them explicitly makes the
  script work on non-Supabase Postgres or projects where defaults were reset.

**Idempotency:**

- ``CREATE TABLE IF NOT EXISTS``, ``CREATE INDEX IF NOT EXISTS``,
  ``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``, ``CREATE OR REPLACE FUNCTION``,
  ``DROP TRIGGER IF EXISTS; CREATE TRIGGER``, and ``DROP POLICY IF EXISTS;
  CREATE POLICY`` -- so the script is safe to re-run on an existing schema.
  Note however that ``CREATE TABLE IF NOT EXISTS`` does **not** add new
  columns to an existing table; if you change attributes on a class, drop the
  table first or write a manual migration.

Sample output
-------------

For the simple ``User --< IntakeSchedule`` model, the generator emits roughly
the following (abbreviated for brevity):

.. code-block:: sql
   :force:

    -- user-root mirrors auth.users (no gen_random_uuid default).
    -- Note: keep email/password/phone OUT of this table -- they live in
    -- auth.users. See Known limitations #3.
    CREATE TABLE IF NOT EXISTS public."user" (
        "id" UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
        "display_name" TEXT  -- nullable: the trigger inserts only the key
    );

    -- per-user table, with denormalized user_id and its index
    CREATE TABLE IF NOT EXISTS public."intakeschedule" (
        "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        "time" TIMESTAMPTZ NOT NULL,
        "user_id" UUID NOT NULL REFERENCES public."user"("id") ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS "idx_intakeschedule_user_id"
        ON public."intakeschedule"("user_id");

    -- mirror trigger: SECURITY DEFINER + empty search_path + ON CONFLICT
    CREATE OR REPLACE FUNCTION public.handle_new_user()
    RETURNS TRIGGER LANGUAGE plpgsql SECURITY DEFINER SET search_path = ''
    AS $$
    BEGIN
        INSERT INTO public."user" ("id") VALUES (NEW.id)
        ON CONFLICT ("id") DO NOTHING;
        RETURN NEW;
    END;
    $$;
    DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
    CREATE TRIGGER on_auth_user_created AFTER INSERT ON auth.users
        FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

    -- one RLS policy of four for intakeschedule
    ALTER TABLE public."intakeschedule" ENABLE ROW LEVEL SECURITY;
    DROP POLICY IF EXISTS "intakeschedule_update_own" ON public."intakeschedule";
    CREATE POLICY "intakeschedule_update_own" ON public."intakeschedule"
        AS PERMISSIVE FOR UPDATE
        TO authenticated
        USING ((SELECT auth.uid()) = "user_id")
        WITH CHECK ((SELECT auth.uid()) = "user_id");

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
2. Check of the shared tables (skipped if none): it stops before the first
   change when the file would open a private or closed table
3. Enumerations (skipped if none)
4. Tables (user-root first so inline FKs to it resolve), each followed by its
   ``user_id`` index when applicable
5. ``handle_new_user`` function + trigger on ``auth.users``
6. Association FKs via ``ALTER TABLE``, each followed by an index on the FK
   column
7. ``GRANT`` block
8. ``ENABLE ROW LEVEL SECURITY`` + policies for every table (user-root first,
   then per-user tables, then shared tables)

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

- **From shared to per-user** (the class is now linked to the user class): the new file removes
  ``<table>_select_shared``. A table that exists has no ``user_id`` yet: the file stops before that with ``column
  "user_id" does not exist``, and every signed-in user can still read the table. Follow the steps in
  :ref:`supabase-upgrade-shared` first.
- **From per-user to shared** (the link is gone, or the user class was renamed and ``user_root`` was not): sharing the
  table would let every signed-in user read the rows of all the others. The new file stops before its first change when
  the table still has one of its four ``_own`` policies. If the table should stay private, correct the model or
  ``user_root`` and generate again. To share it, replace these policies, then run the file again:

.. code-block:: sql

    DROP POLICY IF EXISTS "category_select_own" ON public."category";
    DROP POLICY IF EXISTS "category_insert_own" ON public."category";
    DROP POLICY IF EXISTS "category_update_own" ON public."category";
    DROP POLICY IF EXISTS "category_delete_own" ON public."category";
    CREATE POLICY "category_select_shared" ON public."category" FOR SELECT TO authenticated USING (true);

The table still has its mandatory ``user_id`` (the user table has none). If the new file adds a column for the link to
the user class, such as ``owner_id``, rename ``user_id`` to that name before you run the file: a mandatory link cannot
be added to a table with rows. Otherwise make ``user_id`` optional, so that new rows do not need an owner:

.. code-block:: sql

    ALTER TABLE public."category" RENAME COLUMN "user_id" TO "owner_id";
    -- or, without such a column in the new file
    ALTER TABLE public."category" ALTER COLUMN "user_id" DROP NOT NULL;

The file recognises the ``_own`` policies by name. A private table whose policies you wrote or renamed yourself counts
as closed by hand, and the file stops for it too (see :ref:`supabase-upgrade-shared`).

Conventions
-----------

- All identifiers are double-quoted in DDL to bypass Postgres reserved words
  (``user``, ``time``, ``order``, etc.). Embedded double-quotes in names are
  doubled (``"`` → ``""``) and enum literal single-quotes are doubled
  (``'`` → ``''``) before reaching the template, so a malicious or malformed
  model name cannot break out of the quoted identifier or string literal.
  Names containing ``NUL`` / ``CR`` / ``LF`` are rejected with ``ValueError``.
- Class names become table names via simple lowercasing (``IntakeSchedule`` ->
  ``intakeschedule``). No automatic pluralization or snake_case conversion --
  pick the names you want in the model.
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

5. **Association classes are silently dropped.** A class attached to an
   M:N association (carrying extra attributes on the relationship itself) is
   not yet supported -- only the plain junction is emitted. No warning is
   logged. Plain binary 1:1, 1:N, and M:N associations are all supported.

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

9. **``ON DELETE CASCADE`` on every FK.** Ownership cascades are correct;
   non-ownership cascades (e.g., deleting a parent record wipes children
   that merely reference it) may be more aggressive than intended.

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
    DROP TYPE IF EXISTS "unit";

The ``CASCADE`` on ``handle_new_user`` also removes its trigger on
``auth.users``, releasing the lock that can make full-script re-runs slow.

To keep the data, change the tables by hand and run the new file afterwards.

.. _supabase-upgrade-shared:

Upgrading a schema with shared tables from before 9.1.0
-------------------------------------------------------

Before version 9.1.0 a shared table had no row level security: every signed-in user could read, change and delete its
rows. Running a new file closes these tables for writing, also the ones that exist. If the app writes to one of them,
add a policy for it first (see :ref:`supabase-shared-tables`).

In a project with Supabase's older default privileges, the app could also read these tables without signing in. After
the new file it gets no rows and no error. Add a policy for a table it reads before the sign-in, such as the countries
of a sign-up form:

.. code-block:: sql

    CREATE POLICY "country_read" ON public."country" FOR SELECT TO anon USING (true);

To close shared tables without running a new file, use the query of step 1 below and give each one its read policy:

.. code-block:: sql

    CREATE POLICY "country_select_shared" ON public."country" FOR SELECT TO authenticated USING (true);

**Tables you closed by hand.** The new file does not open a shared table that has row level security without the policy
``<table>_select_shared``. It does not matter who turned it on: you, the dashboard, or a trigger that does it for every
new table. The file stops before its first change and names the table. Run one of these for it, then the file again:

.. code-block:: sql

    -- share it: every signed-in user can read it
    CREATE POLICY "country_select_shared" ON public."country" FOR SELECT TO authenticated USING (true);

    -- or leave it as it is: this policy allows nothing, and your own policies keep working
    CREATE POLICY "country_select_shared" ON public."country" FOR SELECT TO authenticated USING (false);

Later files keep the second one. They also keep a ``<table>_select_shared`` that you limited to some rows or to another
role.

**A shared table that belongs to users in the new model.** Give its rows an owner before you run the new file. Do this
for every table that has a ``user_id`` only in the new file, junction tables included. First close the table, and remove
the policies you added yourself as well:

.. code-block:: sql

    ALTER TABLE public."category" ENABLE ROW LEVEL SECURITY;
    DROP POLICY IF EXISTS "category_select_shared" ON public."category";

Then add the owner, and run the new file. If the table already has a column for the link to the user class, such as
``owner_id``, rename that one to ``user_id`` instead:

.. code-block:: sql

    ALTER TABLE public."category"
        ADD COLUMN "user_id" UUID REFERENCES public."user"("id") ON DELETE CASCADE;
    UPDATE public."category" SET "user_id" = '...' WHERE "id" = '...';
    ALTER TABLE public."category" ALTER COLUMN "user_id" SET NOT NULL;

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

Run the printed lines. The app sees no rows of a closed table until step 3 is done. If you close a shared table here,
such as a list of countries, also create its ``<table>_select_shared`` policy (see :ref:`supabase-upgrade-shared`), or
the new file stops in step 3. The check at the top of the new file lists the shared tables. A shared table is read-only
after step 3, also when you leave it out here: if the app writes to it, add a policy (see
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
the first statement of the file, and run it all as one query. Foreign keys follow the rename:

.. code-block:: sql

    ALTER TABLE public."user" RENAME COLUMN "id" TO "party_id";
    -- the whole new file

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
