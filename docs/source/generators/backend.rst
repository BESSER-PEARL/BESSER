Backend Generator
=================

An API with a database for a :doc:`class diagram <../buml_language/model_types/structural>`, written with
`FastAPI <https://fastapi.tiangolo.com/>`_, SQLAlchemy and Pydantic.

What you get
------------

A project you can start: routes to list, search, read, create, change and delete the records of each class and to link
them, a database that is created at the first start, and checks that refuse data the model forbids.

.. code-block:: python
    :caption: output_backend/routers/book.py

    @router.get("/book/", response_model=None, tags=["Book"])
    ...
    @router.post("/book/", response_model=None, tags=["Book"])
    ...
    @router.delete("/book/{book_id}/", response_model=None, tags=["Book"])

`The files`_ explains each file, `Generated API Endpoints`_ each route.

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.backend import BackendGenerator

    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    library_model = DomainModel(name="Library", types={book})

    BackendGenerator(library_model).generate()

Install what it needs in an environment of its own, and start it:

.. code-block:: console

    cd output_backend
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python main_api.py

Open ``http://localhost:8000/docs`` to try every route. A book posted as ``{"title": "Dune", "pages": 412}`` is stored and gets
an ``id``; one with ``"pages": "many"`` is refused with ``422`` and the reason. The database is the SQLite file
``data/Library.db`` until you set ``DATABASE_URL``.

In the editor: **Generate > Web > Full Backend**. In a terminal: ``besser generate backend model.py -o out``.

Options
-------

- ``model``: the class diagram.
- ``output_dir``: the folder to write to. Default: ``output_backend`` in the current folder.
- ``http_methods``: the methods to write routes for: ``GET``, ``POST``, ``PUT`` and ``DELETE``, in upper or lower case. Default:
  all four; an empty list is refused. ``PATCH`` is ignored with a warning in the log, as there are no such routes. A class that
  is read-only in the model (``is_read_only=True``) has no ``PUT`` and ``DELETE`` routes in any case, the bulk one included. Its
  records are still deleted with a record that has them as parts, and by the routes of a super class.
- ``extra_routes``: the routes besides create, read, update, delete and search. Default: all. See :ref:`backend-lean`.
- ``nested_creations``: accept a new object on a many-to-many end, not only the id of an existing one. Default: ``False``. It
  has `known limits <#crud-operations>`_.
- ``uniform_responses``: let create, update and the pages of a list answer in the shape of a single record. Default:
  ``False``. See :ref:`backend-response-shapes`.
- ``tests``: also write API tests. Default: ``False``. See :ref:`backend-api-tests`.
- ``list_search``: the lists also take one text to look for in every text attribute, and for each number its range.
  Default: ``False``. See `Generated API Endpoints`_.
- ``accounts``: people sign in, and every route needs a signed-in account. Default: ``False``. See :ref:`backend-accounts`.
- ``sign_in_providers``: with ``accounts``, the providers people can sign in with: ``"google"``, ``"microsoft"``. Default: none.
  See :ref:`backend-providers`.
- ``port``: the port the application starts on. Default: 8000.
- ``api_title``, ``api_description`` and ``api_version``: what ``/docs`` and the ``/`` route show. See `The name of the API`_.
- ``docs``: write ``README.md`` and ``API.md``. Default: ``True``. ``readme=False`` leaves out only the README.
- ``launcher``: end ``main_api.py`` with the lines that start it, for ``python main_api.py``. Default: ``True``. Without them,
  ``uvicorn main_api:app`` starts it.
- ``docker`` (earlier ``docker_image``) and ``docker_config_path``: also write a ``Dockerfile``, or build and publish the image.
  Default: no Docker files. See `Docker Image Generation`_.
- ``remove_left_out``: see :ref:`backend-lean`. Default: ``False``.

What it does not do
-------------------

- **Ask who is calling**, unless you turn ``accounts`` on (:ref:`backend-accounts`). Without it everyone who reaches the
  API can read and change everything. For other rules add authentication in ``extensions.py``
  (`Extending the Generated Backend`_), or ask the :doc:`Spec-Driven Agent <../spec_driven_agent/index>`.
- **Create screens.** The :doc:`full_web_app` generator adds a frontend to this backend.

.. _backend-lean:

A smaller API
-------------

A client that you write yourself often needs fewer routes. Leave out what nobody calls:

.. code-block:: python

    BackendGenerator(model=library_model, output_dir="backend", http_methods=["GET", "POST"], extra_routes="none").generate()

``extra_routes`` takes a list of these groups, ``"none"``, or ``"auto"``:

- ``"bulk"``: ``/x/bulk/``, to create or delete several records in one request;
- ``"paginated"``: ``/x/paginated/``, a page of a list, sorted and filtered;
- ``"links"``: ``/x/{x_id}/<end>/``, to read, add and remove the links of a record.

In a web app, ``"auto"`` keeps those that its pages use. A backend alone keeps all of them, as nobody can know who calls it. A
route that is left out answers 404 or 405, and is not in ``api_contract.json``, ``API.md`` or the typed client either. A route
of your own can take its place, also one added in ``setup(app)`` of :ref:`extensions.py <backend-extensions>`. Where the ids of
the class are text, ``paginated`` can be one of them: add the route in ``before_routers(app)`` there.
Settings that cannot work together are refused before a file is written, and the message says what to change.

**An app that you generate again keeps what it has.** When the settings leave out a route or a file of it, that stays, and a warning
lists it. Read the list, then generate once more with ``remove_left_out=True`` to take it out. Only ``tests=False`` and
``docker=False`` of a backend remove their files at once.

**Look before you generate.** In a project, :ref:`besser plan <cli-plan>` shows it. In Python, ``plan_generator`` writes nothing. It returns the files, routes and packages, each with its reason,
and what an existing app keeps:

.. code-block:: python

    from besser.generators.runner import plan_generator

    plan = plan_generator("backend", {"domain": library_model}, "backend", {"extra_routes": "none"})
    for route in plan["routes"]:
        print(route["method"], route["path"], "-", route["reason"])
    print(plan["kept"])

.. _backend-list-addresses:

A list as CSV or as a summary
-----------------------------

A method of a class can declare an address of its list instead of code to run. ``besser model add-export`` and ``add-summary``
(:doc:`../cli`) write it, and so can you, in the code of the method:

.. code-block:: python

   def export(self):
       """GET export/ as csv"""
       return {"number": self.number, "customer": self.customer.name}

   def summary(self):
       """GET summary/ as summary"""
       return {"status": self.status, "total": self.total}

``GET /invoice/export/`` then answers a CSV file with these columns, and ``GET /invoice/summary/`` a JSON array with the
``count``, ``sum``, ``average`` and ``share`` (from 0 to 1) of each status; without a second column it counts only. An address that
starts with ``/`` is used as it is. Both take the filters of the list, ask for the same sign-in, and are in ``API.md`` and
``api_contract.json``; the typed client has no function for them. A password or another stored secret is never a column. A
method that reads more than its own attributes and those of one related record stays an ordinary method, and a warning says
why. A spreadsheet runs a CSV cell that starts with ``=`` as a formula: the file has the values as they are stored.

The files
---------

One module for each concern:

   + ``main_api.py``: The slim FastAPI application entry point (app setup, middleware, exception handlers, system endpoints, and one ``include_router`` per resource). It keeps its historical filename and module-level ``app`` object, so ``uvicorn main_api:app`` works unchanged. Its CORS setting allows any origin without credentials (cookies); to send cookies, list the frontend's origins in ``allow_origins`` and set ``allow_credentials=True``.
   + ``routers/<class>.py``: One router module per class in the model, containing all of that class's CRUD, relationship and method endpoints.
   + ``database.py``: The shared engine/session setup and the ``get_db`` dependency. The database defaults to ``sqlite:///./data/<model>.db`` and can be overridden with the ``DATABASE_URL`` environment variable (shared with ``sql_alchemy.py``, so the ORM and the API always point at the same database).
   + ``database_update.py``: Changes the tables of an existing database to a changed model when the application starts, and keeps the records. See :ref:`backend-database-after-a-model-change`.
   + ``bal_stdlib.py``: The helpers that the routers share: functions of the B-UML Action Language, for links and for the parameters of methods. A new app has only those it calls; one that is there keeps those it has, as your own code may call them.
   + ``sql_alchemy.py``: Includes SQL Alchemy database models.
   + ``pydantic_classes.py``: Consists of Pydantic validation models.
   + ``requirements.txt``: The dependencies of the generated application. If your own routes read forms or uploads (``Form``, ``UploadFile``), add ``python-multipart``, which FastAPI needs for them. An app generated with it keeps it.
   + ``api_contract.json``: Every route of the generated API as data: method, path, path and query parameters, the
     ``<Class>Create`` body keys with their types and enumeration literals, what each route returns (including
     its wrappers, such as ``{"task": ..., "tag_ids": [...]}`` from GET by id), the id type, pagination and the
     two error shapes. The :doc:`react` generator renders its typed API client from the same data.
   + ``API.md``: The same contract as a compact reference for people and coding agents.
   + ``README.md``: How to run the backend and create a first record, as commands to copy. BESSER updates it as long
     as its last line is the BESSER comment, also when you renamed it to ``readme.md``; any other ``README.md`` or
     ``readme.md`` is yours, and neither ``generate()`` nor ``regenerate()`` changes it. Where there is only a README
     of yours, in any format (``README.rst``, ``README.html``, ``README.pdf``), none is added; a backup or leftover of
     one (``README.bak``, ``.old``, ``.orig``, ``.tmp``, ``.swp``, ``README.md~``) does not count. ``readme=False``
     leaves it out, as :doc:`full_web_app` and the Spec-Driven Agent do: their README is at the root of the app.

After ``generate()``, ``backend.traced_files`` records what each file was rendered from, by path in the output
folder, for the elements that have an ``id`` (as every element drawn in the web editor does): the lines of each
class, enumeration, association, attribute and method in ``sql_alchemy.py`` (see :doc:`alchemy`), of each class,
enumeration and attribute and each OCL constraint's validator in ``pydantic_classes.py``, of each class's
``include_router`` lines in ``main_api.py`` and of each method in ``routers/<class>_methods.py``;
``routers/<class>.py`` is recorded as generated as a whole from its class.
Recording them does not change the generated files. The web editor turns them into a :doc:`trace
<../buml_language/model_types/traceability>` of the run.

The name of the API
-------------------

The ``api_title``, ``api_description`` and ``api_version`` parameters set the metadata of the generated FastAPI
application, shown in the OpenAPI docs (``/docs``) and returned by the ``/`` endpoint. The title is also the heading
of ``README.md`` and ``API.md``. They default to ``"<model name> API"``, with the underscores of the name as spaces
(``"My Shop API"`` for a model called ``My_Shop``; ``"Generated app API"`` for one that still has the editor's default
name, such as ``Class_Diagram``), a generic description and ``"1.0.0"``.

.. code-block:: python

    BackendGenerator(library_model, api_title="Library Service",
                     api_description="Manage libraries, books and authors.", api_version="2.1.0")

Names in the generated code
---------------------------

Every valid model gives a backend that starts, or a ``ValueError`` that says what to change, raised before any
file is written.

The routes, the JSON and the database use the names of the model. Where Python, FastAPI, Pydantic or SQLAlchemy
cannot use a name, only the generated Python code differs, mostly by a trailing underscore:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - In the model
     - In the generated code
     - For a client
   * - Class ``Return``
     - ``routers/return_.py``
     - ``/return/``
   * - Attribute ``from``, ``self`` or ``model_config``
     - ``mail.from_``, ``mail.self_``, ``mail.model_config_``
     - ``{"from": ...}``, column ``from``
   * - Class ``Depends``
     - ``Depends``; FastAPI's is imported as ``Depends_``
     - ``/depends/``
   * - Literal ``None``
     - ``Kind["None"]``
     - ``"None"``
   * - Many-to-many association ``Global``
     - join table variable ``global_``
     - table ``global``
   * - Class ``Étudiant``
     - ``Étudiant``; the path parameter is ``{etudiant_id}``, as FastAPI reads only ASCII ones
     - ``/étudiant/1/``

The database differs from the model in three cases:

- a join table named like a class or another join table gets the underscore (``enrollment_``);
- an attribute such as ``ID``, which differs only in case from the generated key ``id``, is the column ``ID_``;
- an attribute that repeats a foreign key (``owner_id`` beside an association end ``owner``) is left out, with
  a warning in the log.

The generator refuses:

- a model whose name holds a slash (``Orders/Invoices``), since the SQLite database file is named after the model;
- classes whose names differ only in case, and such attributes of one class;
- a class or enumeration named like a Python keyword (``class``; ``Class`` is fine), like a primitive type the
  model uses, or like one of the few names the generated modules cannot give up, such as ``Base``, ``app`` or
  ``router``;
- a class named like the request schema of another one (``BookCreate`` beside ``Book``);
- a literal that Python enumerations reserve, such as ``mro`` or ``__init__``;
- a class that specializes two classes with a table, since a table extends only one other;
- a class that specializes two abstract classes that have no table;
- a class that specializes a class with a table and an abstract one that declares an identifier, since its table
  would have two keys (an ``id`` of the type of the other key is that key, and is accepted);
- an attribute ``id`` of a class whose parent has a table, since the class inherits that key.

.. _backend-api-tests:

Generated API tests
-------------------
With ``tests=True`` (off by default) the generator also writes
the tests of the API it generates, regenerated with the model like every other file:

   + ``tests/conftest.py``: a pytest fixture ``client``, a FastAPI ``TestClient`` on ``main_api.app``. It imports
     ``main_api`` once, with ``DATABASE_URL`` set to a temporary SQLite file (never the application's database),
     and drops and creates every table before each test, so each test starts from an empty database.
     A second fixture, ``make``, creates sample objects on that client (see :ref:`backend-sample-objects`).
   + ``tests/test_generated_api.py``: one test per class that creates an object, reads it back, finds it in the
     list, updates one attribute and deletes it. The payload is derived from the model: a value of each
     attribute's type (an enumeration by literal name), the association ends the create schema requires
     (the objects they name are created first, a concrete subclass standing for an abstract class), and values
     that satisfy the OCL constraints the API enforces (comparisons, ``matches``, expressions over several
     attributes). When a related object needs at least one object of the class, the test expects the API to
     refuse the delete (409). Responses are read in both shapes, the object or ``{"<class>": object, ...}``.
     For each read-only attribute (``is_read_only``) of type text, number, boolean or enumeration, the test
     also sends a value: on the update, and on a second create with the first payload once the object is
     deleted. The value is chosen when the test runs, other than the one the server holds, and the test
     expects that it is not the value stored. It expects nothing of what is stored instead, so a status your
     code sets or a total it computes passes. A password is posted, but neither expected
     back nor updated: no answer carries one, and ``PUT`` ignores it.
   + ``tests/samples.py``: valid sample objects for your own tests, and a script that fills a running backend
     (see :ref:`backend-sample-objects`).

A class no valid payload can be derived for gets a skipped test whose reason says why, never a failing one:
an abstract class (its subclasses' tests create it), an association class, a constraint no generated value satisfies. The
tests need ``pytest``, ``fastapi`` and ``httpx``; run them with ``python -m pytest`` from the backend folder or
any folder above it. ``web_app`` takes the same option for the backend it writes in ``backend/``.

.. code-block:: python

    BackendGenerator(model=library_model, output_dir="backend", tests=True).generate()
    # then: cd backend && python -m pytest -q

.. _backend-sample-objects:

Sample objects for your own tests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A test of hand-written code usually needs a valid object first, and a valid object needs the objects its
required association ends name. ``tests/samples.py`` builds them from the model, with the payloads the
generated tests post. Put your tests in ``tests/``, in files of your own: generating again rewrites only
``conftest.py``, ``samples.py`` and ``test_generated_api.py``.

.. code-block:: python

    # tests/test_bookings.py
    def test_a_booking_can_be_cancelled(client, make):
        booking = make("Booking")                   # makes the Room and the Guest it requires first
        response = client.post(f"/booking/{booking['id']}/methods/cancel/")
        assert response.status_code == 200


    def test_a_booking_in_a_closed_room_is_refused(client, make):
        room = make("Room", closed=True)            # your values replace the sample's
        guest = make("Guest")
        response = client.post("/booking/", json={"guest": guest["id"], "room": room["id"], "nights": 2})
        assert response.status_code == 422

- ``make("<Class>", **values)`` posts the object and returns it as the API answers it. The fixture is bound
  to ``client``; outside a test, ``from samples import make`` and pass a client first:
  ``make(client, "Booking")`` takes the ``TestClient`` or any client with ``post(path, json=...)``, such as
  ``httpx.Client(base_url="http://localhost:8000")``.
- A required end you pass (``room=room["id"]``) is used as given; the others are created, each with its own
  required ends.
- Every call uses new values: texts and numbers are numbered, dates are a day apart. An attribute that an OCL
  constraint reads keeps the one value found to satisfy the constraint, so two objects with such an attribute
  as a unique key need your own value for it.
- A create that the API refuses raises ``AssertionError`` with the status, the answer and the payload sent.
  A class without a sample (an abstract class, an association class, a class no valid payload can be
  derived for) raises ``LookupError`` with the reason.

To look at an application with data in it, start the backend and fill it with three objects of every class,
linked to each other:

.. code-block:: bash

    python tests/samples.py http://localhost:8000

The script needs ``httpx``. It numbers the new objects after those the database holds, so it can be run
again, and it prints what the API refused, if anything. ``samples.seed(client)`` does the same in a test.


.. image:: ../img/backend_generator_schema.png
  :width: 1000
  :alt: Backend Generator user schema
  :align: center

The REST API communicates with the database through SQLAlchemy, and Pydantic validates the data before it's sent or after it's received by the REST API.
This setup encapsulates a modern backend architecture where each piece serves a specific role in data handling and processing.
When you run the code generated, a SqlLite database and the OpenAPI specifications will be generated.

We have an example demonstrating how this generator works, which you can find here: :doc:`../examples/backend_example`.
This example showcases the usage of the Backend Generator with our :doc:`../examples/library_example` Example, illustrating its application in generating a fully functional backend from a B-UML model.

.. _backend-accounts:

Accounts: people sign in
------------------------
When this option is off, everyone who reaches the API can read and change its data. With ``accounts=True`` (off by
default) only a signed-in account may. **Make the first account first.** It takes the setup code that the backend writes to
its log when it starts, and it is the administrator, who adds the others. Everyone signed in sees and changes all records.

.. code-block:: python

    BackendGenerator(model=library_model, output_dir="backend", accounts=True).generate()

**It stays on.** Generated again without the option, a backend that asks people to sign in goes on doing so, and the
generator says so in a warning. The ``main_api.py`` that is there decides; the record of the last generation (see
:doc:`regenerating`) counts only when that file is missing. ``accounts=False`` turns it off, and it stays off.
Google and Microsoft stay in the same way; ``sign_in_providers=[]`` takes them out, and the warning says so. An
account added by e-mail then needs a link from the administrator to choose a password. A backend without the option that finds accounts in its
database starts, as you may have turned it off on purpose, and warns in its log that its data is open.

With the option, the generator also writes ``accounts.py``, the same file for every model, and ``main_api.py`` requires a
signed-in account on every route but the public ones:

- **One mechanism.** ``main_api.py`` calls ``accounts.install(app)``, which puts one layer in front of the whole
  app: a request without a session is refused before any route sees it. The routes of every class, ``/statistics``
  and what you add in ``extensions.py`` (routes, mounted apps, static files, WebSockets) are closed. Only the
  requests listed in ``accounts.PUBLIC_ROUTES`` are let through without a session: ``GET /``, ``GET /health``,
  ``GET /auth/status``, ``POST /auth/sign-up``, ``POST /auth/sign-in``, ``POST /auth/invitation`` and
  ``POST /auth/invitation/accept``, the steps at a provider, and FastAPI's docs. To open a path of your
  own, add it: ``accounts.PUBLIC_ROUTES.add(("GET", "/catalog/"))``. In your own route,
  ``Depends(accounts.signed_in)`` is the account that calls it and ``Depends(accounts.administrator)`` refuses a
  member. The OpenAPI document declares the bearer scheme on every closed route.
- **The first account is the administrator.** ``POST /auth/sign-up`` with ``{"username", "password", "setup_code"}`` works
  while no account exists, then closes. The backend makes up a setup code each time it starts without an account and
  writes it to its log: ``use the setup code XXXX-XXXX``. To choose the code yourself, set the environment variable
  ``SETUP_CODE`` (8 letters and digits or more). Do so when more than one process serves the app.
- **The administrator adds the others,** as ``member`` or ``administrator``. ``POST /auth/accounts`` with a ``username``
  answers an ``invitation``, which is good once and for 7 days: with it, the new person chooses a password at
  ``POST /auth/invitation/accept``. With a ``password`` in the request the account has that one, and there is no invitation.
  A member uses every route of the model; only an administrator manages accounts, and the last administrator who can sign
  in can be neither removed nor made a member.
- **A forgotten password:** ``POST /auth/accounts/{id}/invitation`` gives a new invitation. The old password works until
  somebody uses it. When the only administrator forgot it, ``python accounts.py <name>``, run in the folder of the backend,
  prints one.
- **Sessions.** ``POST /auth/sign-in`` answers an ``access_token``, sent as ``Authorization: Bearer <token>``. It is a
  random value of which the database keeps only the SHA-256, so the app holds no secret key. It ends after 12 hours,
  at ``POST /auth/sign-out``, and when the account's password changes (``POST /auth/password``) or the account is
  removed. A header was chosen over a cookie because the generated React app and the API run on different origins:
  CORS stays as it is, and a browser never sends the header by itself.
- **Passwords** are stored as argon2 hashes (`argon2-cffi <https://argon2-cffi.readthedocs.io>`_) and have 8 to 128
  characters. One that is easy to guess is refused: a common password, a row of keys, fewer than 12 characters without
  a letter, or the user name (of an e-mail address what is before the ``@``) with fewer than 4 other characters. An
  unknown user name and a wrong password get the same answer.
- **Sign-in attempts are limited** in 15 minutes to 5 for a user name from one address, 50 for a user name from all
  addresses (a right password starts both counts again) and 60 per address, then the answer is 429. A
  stranger who keeps trying a name does not lock its owner out. The counts are in the memory of the process (`limits
  <https://limits.readthedocs.io>`_). Two hashes are computed at a
  time and eight requests may wait for their turn; any more get 503, so sign-ins cannot stall the other requests.
- **The model is untouched.** The accounts are in the tables ``besser_account``, ``besser_session`` and
  ``besser_invitation``, beside those of the model. No class of the model is an account: a class called ``User``,
  ``Account`` or ``Session`` is a class like any other.
- With ``tests=True``, the ``client`` fixture is signed in as the first account, a second fixture ``anonymous`` has
  no session, and ``tests/test_accounts.py`` checks who is let in.

The generated ``README.md`` tells how the first account is made, what to do when the only administrator forgets the
password, and what to check before the API is put online. There
are two roles and no rights per class or per record yet. ``besser migrate`` leaves the tables of the accounts as they are.

.. _backend-providers:

Sign in with Google or Microsoft
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
A backend with ``accounts`` can also let people sign in at an OpenID provider. The :doc:`full_web_app` generator asks for
it when a page has a :ref:`login component <gui-login>` with providers; for a backend alone, name them:

.. code-block:: python

    BackendGenerator(model=library_model, output_dir="backend", accounts=True,
                     sign_in_providers=("google", "microsoft")).generate()

The generator then also writes ``sign_in_providers.py``. **A provider is on once its variables are set** where the backend
runs. Without them the app starts all the same and offers no such sign-in. Its log names what is missing, and so does
**Manage accounts** in a web app, for the administrator, with the redirect address to register:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - What it is
   * - ``GOOGLE_CLIENT_ID``, ``GOOGLE_CLIENT_SECRET``
     - Of a client of the type *Web application* in the `Google Cloud console
       <https://console.cloud.google.com/auth/clients>`_. Register the redirect address
       ``<API_URL>/auth/providers/google/callback`` there.
   * - ``MICROSOFT_CLIENT_ID``, ``MICROSOFT_CLIENT_SECRET``, ``MICROSOFT_TENANT``
     - Of an app registration in the `Microsoft Entra admin center <https://entra.microsoft.com>`_, with the *Web* redirect
       address ``<API_URL>/auth/providers/microsoft/callback``. The tenant is the ID of your organisation, or
       ``organizations`` or ``common`` for more than one. The registration has to send the optional claims ``email`` and
       ``xms_edov`` in the ID token.
   * - ``APP_URL``
     - Where people open the app, and the only address they are sent back to. Default: ``http://localhost:3000``.
   * - ``API_URL``
     - Where this backend answers. Default: ``http://localhost:8000``.
   * - ``SIGN_IN_DOMAINS``
     - Domains whose people get an account by signing in, with commas between them. Default: none.

The generated ``README.md`` gives the steps at Google and at Microsoft.

When a sign-in does not work because of these settings, the page says that the sign-in is not set up correctly, and the log
says which variable or which setting at the provider to correct: a wrong client id, a wrong or expired secret, a redirect
address that is not registered, an unknown tenant. Who opens the app at another address than ``APP_URL`` reads at which
address the sign-in works.

- **A Google or Microsoft account alone opens nothing.** The first account is still the administrator, made with a user
  name and a password. The administrator then adds a person by e-mail address (``POST /auth/accounts/by-email``), or gives
  an account an address (``PUT /auth/accounts/{id}/email``). With ``SIGN_IN_DOMAINS``, whoever has an account that
  the organisation of such a domain manages is added as a member by signing in: one of its Google Workspace, or one of
  the single tenant in ``MICROSOFT_TENANT``.
- **A removed person stays out,** also with ``SIGN_IN_DOMAINS``, until an administrator adds the address again.
- **The address counts once,** and only when the provider says that it is verified. The first sign-in ties the account to
  the person at the provider (issuer and subject). After that the address opens it to nobody else, and a changed address at
  the provider changes nothing. Whoever first signed in with Google cannot use Microsoft later, and reads the same as
  somebody without an account. Setting the address again undoes the tie and ends the sessions of the account. Add people
  with the address they use today: the first person who signs in with it gets the account.
- **Microsoft does not verify addresses by itself.** Its tokens say so only with the claim ``xms_edov``, when the domain of
  the address belongs to the person's organisation. Without that claim nobody signs in for the first time.
- **The backend does the sign-in:** the authorization code flow of OpenID Connect with PKCE, ``state`` and ``nonce``.
  `PyJWT <https://pyjwt.readthedocs.io>`_ checks the ID token with the provider's keys. The page gets a code that is good
  once, for a minute, and exchanges it for a session like any other. No secret and no token of the provider reaches the
  browser, an address or the log, and none is stored.
- **More tables:** ``besser_email``, ``besser_identity``, ``besser_sign_in`` and ``besser_removed``.
- **Attempts are limited** to 60 per address in 15 minutes at each step.

What it does not do: there are no rights per class or per record, and the policy language is not connected to it. Signing
out ends the session in the app, not the one at the provider. Whoever leaves the organisation keeps the account until the
administrator removes it, and a session lasts up to 12 hours. An account is tied to one person at one provider. The
agents of an app do not ask who is calling.

.. _backend-extensions:

Extending the Generated Backend
-------------------------------
Regenerating rewrites every generated file; one written by ``regenerate()`` starts with a line that says it
is generated. Hand-written code goes
in ``extensions.py`` beside ``main_api.py`` (or in a module of that name anywhere on ``PYTHONPATH``). No
generation writes that file, ``besser build`` and ``besser regenerate`` leave it alone, and ``main_api.py``
loads it when it is there and calls two optional functions:

- ``before_routers(app)``, before the generated routers are added: a route added here wins over a generated
  route with the same method and path, so it can replace one.
- ``setup(app)``, after the generated routes: new routers, middleware, authentication, startup hooks.

Routes are matched in the order they are added. A route added in ``setup`` that a route added before it
already answers is never called: the same method and path as a generated route, the same path with another
parameter name, or a fixed path such as ``/book/latest/`` under ``/book/{book_id}/``. The application starts
and logs one warning for each at startup, with the route that answers instead:

.. code-block:: text

    WARNING:main_api:extensions.py: GET /book/latest/ is never called: GET /book/{book_id}/ was added before
    it and answers the same requests. Add it in before_routers(app) instead of setup(app) to have it answer first.

.. code-block:: python

    # extensions.py
    from fastapi import APIRouter, Depends
    from sqlalchemy.orm import Session

    from database import get_db
    from sql_alchemy import Library

    router = APIRouter(prefix="/custom", tags=["Custom"])


    @router.get("/library-names")
    def library_names(database: Session = Depends(get_db)):
        return [library.name for library in database.query(Library).all()]


    def setup(app):
        app.include_router(router)

        @app.middleware("http")
        async def add_custom_header(request, call_next):
            response = await call_next(request)
            response.headers["X-Custom"] = "yes"
            return response

Start the application as before (``python main_api.py``, which reads ``PORT``, or ``uvicorn main_api:app``);
the generated ``Dockerfile`` copies ``extensions.py`` into the image when it exists.

- **Endpoints**: put them in your own ``APIRouter``, added in ``setup`` (or in ``before_routers`` to replace a
  generated route). Use ``get_db`` from ``database.py`` for a database session and the models from
  ``sql_alchemy.py`` to query it.
- **Middleware and authentication**: register them on ``app`` in ``setup`` (``app.middleware()``,
  ``app.add_middleware()``), or protect your own routes with FastAPI dependencies.
- **Rules on a record**: write a function that is :ref:`run by its name <backend-record-functions>`, such as
  ``check_Invoice``. To work with SQLAlchemy directly, listen to SQLAlchemy's ``before_insert`` and ``before_update`` events of a class of
  ``sql_alchemy.py`` and raise ``HTTPException`` to refuse the change. The listener reads the foreign key of a
  to-one end (``booking.room_id``) and the record it names (``booking.room``), on a create as on an update.
  It runs whichever side changes the link: ``POST /room/`` and ``PUT /room/{room_id}/`` with a list of
  ``bookings`` run ``before_update`` for each booking added or removed, and deleting a room for each booking it
  leaves without one. Add ``propagate=True`` for the records of the subclasses too.

  .. code-block:: python

      # extensions.py
      from fastapi import HTTPException
      from sqlalchemy import event

      from sql_alchemy import Booking


      @event.listens_for(Booking, "before_insert")
      @event.listens_for(Booking, "before_update")
      def no_booking_in_a_closed_room(mapper, connection, booking):
          if booking.room is not None and booking.room.closed:
              raise HTTPException(status_code=422, detail="The room is closed")

  A rule the model can state is better an OCL constraint (``self.title.matches('ISBN.*')``,
  ``self.nights > 0``): the API enforces it, and the generated tests and ``samples.py`` send values that satisfy
  it. They know nothing of a listener: one that refuses their values makes them fail. Add the constraint beside
  the listener when it can describe values the listener accepts; for a rule no constraint can state, skip the
  generated test of that class in the project's own root ``conftest.py``, which no build changes, and write yours:

  .. code-block:: python

      def pytest_collection_modifyitems(items):
          for item in items:
              if item.name == "test_booking":
                  item.add_marker(pytest.mark.skip(reason="has its own test"))

  A link of a **many-to-many** association belongs to no class: adding or removing one runs no listener of the
  two records (only a ``PUT`` runs ``before_update`` of the record it is sent to). Write a rule on such links as an
  OCL constraint (``self.items->size() <= 3``), which is checked whenever a change is committed, from both
  sides. For one that OCL cannot state, listen to ``before_commit`` of the session, which every route passes:

  .. code-block:: python

      from fastapi import HTTPException
      from sqlalchemy import event, func, select

      from database import SessionLocal
      from sql_alchemy import booking_tags


      @event.listens_for(SessionLocal, "before_commit")
      def at_most_two_tags(session):
          session.flush()
          bookings = select(booking_tags.c.tagged).group_by(booking_tags.c.tagged).having(func.count() > 2)
          if session.execute(bookings).first():
              raise HTTPException(status_code=422, detail="A booking has two tags at most")

  The links of an association class are records of that class, with its listeners.

- **Configuration and secrets**: read them from environment variables (``os.environ``) instead of writing them
  into code. The generated code already reads ``DATABASE_URL`` and ``PORT`` this way. With Docker, pass them at
  run time, for example ``docker run --env-file .env ...``.

.. _backend-record-functions:

Functions Run by Their Name
^^^^^^^^^^^^^^^^^^^^^^^^^^^
A function of ``extensions.py`` with one of these names runs whenever a record of the class is written, by the routes that
create, change and delete one record or many, and by your own routes. ``Invoice`` stands for any class of the model:

.. code-block:: python

    # extensions.py
    from fastapi import HTTPException
    from sql_alchemy import Status


    def check_Invoice(invoice, db):  # a new or changed invoice, as it will be stored
        if invoice.status is Status.PAID and not invoice.lines:
            raise HTTPException(422, "An invoice without lines cannot be paid")


    def before_delete_Invoice(invoice, db):
        if invoice.status is Status.PAID:
            raise HTTPException(409, "A paid invoice is kept")


    def after_change_Invoice(invoice, db):  # created, changed or deleted
        if invoice.customer:
            invoice.customer.open_invoices = sum(one.status is Status.OPEN for one in invoice.customer.invoices)

- A refusal leaves nothing of the request behind. What ``after_change_X`` sets on records is stored with the request, and
  runs their functions too; what a function sets on its own record does not run it again. The checks come last.
- The functions of a class run for its subclasses too. Adding or removing a many-to-many link counts as a change of both
  records: in the list of either one, with ``db.execute`` and SQLAlchemy's ``insert``, ``update`` or ``delete`` on the
  table of the links, and when one of them is deleted.
- **A check can compare the record with what it was** when it has a third parameter, after the session (a second
  parameter with ``db`` or ``session`` in its name):

  .. code-block:: python

      def check_Invoice(invoice, db, before):
          if before and before.status is Status.PAID and invoice.status is not Status.PAID:
              raise HTTPException(422, "A paid invoice stays paid")

  ``before`` has the attributes of the record, its foreign keys (``before.customer_id``) and its links to one record
  (``before.customer``) as they were before the request, and is ``None`` for a new record. Links to many
  (``before.lines``) are not in it. A linked record is as it is now, and ``None`` when the request deleted it. In a
  route of your own that commits more than once, ``before`` is the record at the last commit. A third parameter with a
  default value is left to you, unless it is called ``before``. An app generated by an earlier version runs such a
  check once you generate it again.
- ``db`` is the session of the request. Do not commit it: the request does.
- **Generate the app again after you write the first one** (``besser build``, or ``besser apply``): an app whose
  ``extensions.py`` beside ``main_api.py`` has no such function is generated without the code that runs them. Later ones
  are found when the app starts. The app itself cannot warn about this, ``besser run`` does. The
  editor's download never sees your ``extensions.py``: generate in the folder of the app.
- A name that nearly fits (``check_invoices``), or a function that does not take the record and the session, is not run.
  Both the generation and the start of the app log a warning that says so. ``besser apply`` also names a function of a
  class whose parameters do not fit, with its file and line and the parameters that work. ``async def`` does not fit
  either. A listener that you give to SQLAlchemy (``listens_for``, ``listen``) is left to SQLAlchemy, whatever its name.
- A function for a class that the model does not have, as after a rename, is not run either. The generation logs a
  warning, and ``besser apply`` names it with its file and line, also when it is decorated, assigned
  (``check_Invoice = positive``) or imported, with ``from my_rules import *`` too. Both only read the source: a name
  that is made while the app runs is not found. A helper that is written like a rule, such as
  ``check_IBAN(text, country)``, is named too and can stay.
- A record written with an SQL statement of your own (``db.query(Invoice).update(...)``) runs no function, and neither does
  SQL written as text.

.. _backend-database-after-a-model-change:

The Database After a Model Change
---------------------------------
Without ``DATABASE_URL`` the application keeps its data in the SQLite file ``data/<model name>.db``, under the
folder it is started from. Started from another folder than before, it has no records there: move the folder ``data``
along, or start it where it was started before. The file keeps that name while the model does. So change the model, generate
the application over its old version (or pull it), install its packages again (``pip install -r requirements.txt``;
``start.py`` and ``docker compose up --build`` do it) and start it: **it changes the tables of an SQLite or PostgreSQL
database to the new model by itself, and the records stay.** When neither the model nor the version of BESSER changed,
nothing happens. A newer version can add an index or a rule to the same model; that is done and said in the same way.

.. code-block:: text

    The database ./data/Library.db was changed for this version of the app, and its records are kept: added
    Book.pages (0 in 12 records); added Loan. As it was before: /home/ana/library/backend/data/Library.backup-1.db

``database_update.py`` does this when the application starts. It compares the database with ``sql_alchemy.py`` through
`Alembic <https://alembic.sqlalchemy.org>`_, so it also sees a column you added there by hand.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What changed in the model
     - What happens to a database with records
   * - A new class, or a new association between many and many
     - Its table is added.
   * - A new optional attribute or link
     - It is added, and empty in the records that exist. With a default value, they get that value.
   * - A new required attribute with a default value
     - It is added, and the records that exist get that value.
   * - A whole number that is a decimal number now
     - The column is changed.
   * - A number that gets a precision and scale, or other ones
     - The column is changed when every value fits (of a ``float``, 15 digits count: ``0.1 + 0.2`` is ``0.3``). Else the
       application does not start.
   * - A number that has no precision and scale any more
     - The column is changed, and each value stays the same. With a value that a ``float`` cannot hold exactly, such as
       ``9007199254740993``, which only another program can have entered, the application does not start.
   * - An attribute with one value that holds several now (``0..*``)
     - The column is changed, and each value is read as a list with that value. With a value of the type ``any``, or a
       number or date that becomes a text, the application does not start.
   * - A longer text, a new value of an enumeration, an attribute or link that is optional now
     - The column is changed.
   * - An attribute or link that is required now
     - The column is changed when every record has a value. Else the application does not start.
   * - A removed attribute, link or class
     - **Nothing is deleted.** The database keeps the values, and the log names them at each start. New records are saved
       without a value, or with the default value that the attribute had. When the attribute comes back, so do its values;
       records without one get its default value. The records of a removed class still hold those they refer to, which
       then cannot be deleted.
   * - A link that gives way to a new link between the same classes, for example a link to one record that becomes a link
       to many
     - The application does not start when records are linked: it would show them without their links. See
       `Keeping links`_.
   * - An attribute, or an external identifier, that is unique now
     - The rule is added. While records share a value, it is not, and the log says so at each start.
   * - A new required attribute without a default value, or a new required link
     - The application does not start: nothing tells what the records should have.
   * - An attribute, a link or a class renamed with ``besser model rename``
     - It is renamed, and the records that exist keep their values. The command notes the rename in the model file
       (``library_model.renames = [("Book.title", "name")]``). A model that was saved in the web editor since has lost the
       note, and is like one renamed by hand. When the database still has an attribute or class of the new name that was
       removed, that one is kept as ``name_old``. When the old name is in the model again before the application started,
       it can stop and ask.
   * - An attribute, a link or a class renamed by hand, or a renamed association or value of an enumeration
     - The application does not start: a database cannot tell a new name from a removal and an addition. The same goes
       for an attribute that is removed while one of the same type is added. If it was no rename, start the application
       once without the new one, then add it.
   * - Another type, or a shorter text that some records do not fit, or one value where there were several
     - The application does not start.
   * - A removed value of an enumeration, or a removed subclass, that records have
     - The application does not start: it could not read these records.
   * - Another identifier, parent class or target of a link
     - The application does not start, and ``besser migrate`` does not do this either. For an identifier or a parent, add
       the changed class under another name beside the old one, enter the records there, and remove the old class later.
       A parent class with such records cannot become abstract.
   * - A link that was removed, and is in the model again
     - The application does not start while records still have the old link. ``besser migrate`` takes the links back. Check
       them then: where a record was deleted meanwhile, a new one can have its number. With another name, the link starts
       empty.
   * - The model has another name
     - The application would look for a new SQLite file. It does not start while the folder ``data`` has another one with
       records. Stop it and rename that file. When it belongs to another application that shares the folder, make an empty
       file with the new name, or set ``DATABASE_URL``.

A class without records takes any of these changes. All changes are made together or not at all, and several processes
that start at the same time make them once.

**When the application does not start**, nothing was changed, and the message says what to do:

.. code-block:: text

    The database ./data/Library.db was created from an earlier version of the model, and its records do not fit this
    one. Nothing was changed, and the app did not start:
      - Book.pages is new and required, and 12 records have no value for it: give it a default value, or make it optional.
    Correct the model and generate the app again, or change the database: pip install "besser[migrate]", then in
    /home/ana/library/backend run 'besser migrate .', which asks what to do with these records and keeps a copy of the file.
    The previous version of the app still works with this database. To start with an empty one, rename the file
    ./data/Library.db to Library.db.old.

It stops because in these cases it would fail on your records or show them as if their values were gone, and records you
add then would make it harder to go back. The message names :doc:`besser migrate <../cli/migrate>` where it can help: it
asks what was renamed and which value to use. Its ``--drop`` deletes values. With Docker Compose, the file is in a volume.
Copy it out, migrate it, and copy it back, in the folder of ``docker-compose.yml`` (see :ref:`migrate-docker`):

.. code-block:: console

    docker compose create backend
    docker compose cp backend:/app/data/. backend/data
    besser migrate backend --rename Book.title=name
    docker compose cp backend/data/. backend:/app/data
    docker compose up --build

.. _old-records:

**Your own code for old records.** When the records need more, such as one field that becomes two, write a file
``old_records.py`` beside ``database_update.py``. No generation overwrites it.

.. code-block:: python

    from sqlalchemy import text

    def update(connection):
        for column in ("first", "last"):
            connection.execute(text(f"ALTER TABLE person ADD COLUMN {column} VARCHAR"))
        for id, name in connection.execute(text("SELECT id, name FROM person")).all():
            first, _, last = name.partition(" ")
            connection.execute(text("UPDATE person SET first = :first, last = :last WHERE id = :id"),
                               {"id": id, "first": first, "last": last})

- It runs when the application starts and the database differs from the model: after the copy of an SQLite file and the noted
  renames, and before the comparison. So it uses the new names of what was renamed. The comparison then adds the rules, such as
  that ``first`` is required: keep a new attribute required, and fill it here.
- All of it is one transaction. When the code fails, or the records still do not fit, nothing was changed, the application
  does not start, and the message has the error and its line. The code must not commit. ``executescript`` of ``sqlite3`` commits.
- When it committed and then fails, the changes stay in the SQLite file. The message names the copy from before, and the
  application does not start again while that copy is there and not put back (see **Copies** below).
- It runs once for each content of the file, which the database notes. So leave the file as it is once it has run, also when you
  rename what it names, or remove it. For the next change of the model, replace the content: code that stays would run again
  with the new one. A database that fits the model already starts without it: the log says so at each
  start, and the code runs when the model has changed. For a database that is made while the file is there, it counts as an
  earlier change and never runs.
- The old column ``name`` stays in the database, and the application does not use it.
- It is for SQLite and PostgreSQL. With another database it does not run, and the log says so.

.. _Keeping links:

**Keeping links.** Say a book had one author, and has many now. The authors stay in the database, in a place that the
application does not read any more. To keep them in the application, have both links for a while:

#. Give the old link back, and add the new one with another name for its end: ``Book.author`` and ``Book.authors``.
#. Generate and start the application, and enter the authors of each book in the new link.
#. Remove the old link, and generate again.

To go on without the old links, generate and start the application once with neither of the two, then add the new one.

**Without the packages.** When Alembic is not installed yet, the application does not start if it would hide records: when
a class is new, or a class or link with records is gone. It says so, and to run ``pip install -r requirements.txt``.

**Copies.** An SQLite file is copied beside itself before it is changed: ``Library.backup-1.db``, then ``-2``, and so on.
A start that was cut off and is tried again uses the copy it made. Copies are never deleted, so delete those you do not
need. To go back, stop the application and give the copy the name of the file. A PostgreSQL database is not copied: make a backup of your own before you start a new version.

**Other databases** (MySQL, SQL Server, Oracle) are never altered. The application starts, logs one line that says which
columns are missing or left over, and repeats it as the ``detail`` of the ``500`` answers to requests that fail in the
database. ``besser migrate --dry-run`` prints the SQL for them.

What to know besides:

* The database user needs the right to alter tables, but only when the model changed.
* On SQLite, a changed table is copied into a new one. Indexes, triggers and views that you added stay, and so does a
  column with its default value.
* What the model does not have any more is marked in the database, so that a later attribute or class is not taken for its
  new name: by a comment in PostgreSQL. In SQLite, a comment stands in the default value of a column, and a removed class has
  an empty view, ``loan: Not in the model any more ...``. Leave them.
* ``CHECK`` constraints are not compared. The backend writes none: the application checks the rules of the model itself.
* When an attribute moves to a subclass that is new, the old values stay in their old column and are not moved.
* The messages name the database, never its host, user or password.

Many Requests at the Same Time
------------------------------

``database.py`` opens at most 30 database connections (``POOL_SIZE`` plus ``MAX_OVERFLOW``), for SQLite and for
any other database. A request holds one until its answer is sent. ``get_db`` therefore lets 30 requests in at a
time; the others wait their turn without stopping the server, so a burst of several hundred requests is answered
in full. To change the number, edit both values in ``database.py``: the pool and the waiting line read the same
two.

The routes that read one record, create, change or delete are ``async def`` and call the database directly, so
they run one after another. A rule that one request checks still holds when it commits, and ``await`` works in a
method and in ``extensions.py``. The price is that one slow query delays the requests behind it. Code that opens
a session of its own (``SessionLocal()``) takes a connection outside the 30.

Docker Image Generation
-----------------------
The Backend Generator offers the ``docker`` boolean parameter (earlier ``docker_image``), designed to streamline the creation and uploading of Docker images for the generated backend. When 
you set this parameter to *True*, you have two options for creating your image:

1. Automated DockerHub Integration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Our code generator can create and upload the Docker image to your `DockerHub <https://hub.docker.com>`_ in one step. Provide a configuration file through the ``docker_config_path`` parameter, which 
enables the generator to automatically create and upload the image in your DockerHub accout using the provided configurations.
This option uses the Docker SDK for Python: ``pip install "besser[docker]"``.

To create the configuration file, use the following template and save it as a .conf file:

.. code-block:: ini
    
    [DEFAULT]
    docker_username = dockerhub_username
    docker_password = dockerhub_password
    docker_image_name = image_name
    docker_repository = dockerhub_repository
    docker_tag = image_tag
    docker_port = port

2. Custom Dockerfile Generation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The second option is to generate the Dockerfile with the instructions to create your Docker image and then run it yourself to build the image and upload it to 
your repository. To follow this option, just don't use the ``docker_config_path`` parameter in the code generator. BESSER will then assume that you will handle 
running the Dockerfile and uploading the image to the repository yourself.

The generator will create two files:

- ``Dockerfile``: Contains the necessary instructions to build the Docker image.
- ``create_docker_image.py``: A Python script that automates the process of building and uploading the Docker image.

By providing this script and the Dockerfile, users can build and upload their Docker images by executing the script with their DockerHub credentials.

.. warning::
   
   If you use the generator to generate and load the Docker image in DockerHub, you must make sure you have a Docker engine installed on your computer. 
   For example `Docker desktop <https://www.docker.com/products/docker-desktop>`_.


Generated API Endpoints
-----------------------

The Backend Generator creates a comprehensive REST API with the following endpoint categories for each entity in your B-UML model:

CRUD Operations
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Method
     - Endpoint
     - Description
   * - GET
     - ``/{entity}/``
     - Get all entities (supports ``detailed=true`` for relationships), or a part of them with ``skip``, ``limit`` or
       ``ids``
   * - GET
     - ``/{entity}/count/``
     - Get total count of entities
   * - GET
     - ``/{entity}/paginated/``
     - Paginated list with ``skip``, ``limit``, ``detailed``, ``sort`` and filter params
   * - GET
     - ``/{entity}/search/``
     - Search by attributes (auto-generated filters)
   * - GET
     - ``/{entity}/{id}/``
     - Get single entity by ID
   * - POST
     - ``/{entity}/``
     - Create single entity
   * - POST
     - ``/{entity}/bulk/``
     - Bulk create multiple entities
   * - PUT
     - ``/{entity}/{id}/``
     - Full update of entity
   * - DELETE
     - ``/{entity}/{id}/``
     - Delete single entity
   * - DELETE
     - ``/{entity}/bulk/``
     - Bulk delete by IDs

Lists filter and sort on the server. This request answers the first 25 active members, the newest first::

    GET /member/paginated/?sort=-memberSince&status=ACTIVE&limit=25

* **Filters**, on ``/{entity}/paginated/`` and ``/{entity}/search/``: a text attribute by a part of it, without
  regard to case, and a number, a boolean, an enumeration (by the name of the literal), a date or a datetime by the
  exact value. A date or datetime also takes a range, ``memberSince_from`` and ``memberSince_to``, both included; a
  datetime given as a day alone means its midnight. A record has to match every filter sent. ``total`` in the answer
  counts the records the filters leave.
* With ``BackendGenerator(model, list_search=True)`` the same two lists also take **one text for all text
  attributes** (``search=anna``; not on a class that has an attribute of that name) and the **range of a number**
  (``price_from=10&price_to=50``, both included).
* **Sorting**, on ``/{entity}/paginated/``: ``sort`` takes attribute names separated by commas, with ``-`` before one
  for descending. Next to the filters, a time, a duration and the key can be sorted by. A name that is not allowed
  answers ``422`` and lists those that are. The database decides where empty values go, how upper and lower case
  compare, and whether an enumeration follows the alphabet or the order of its literals (PostgreSQL).
* Records that are equal otherwise, and lists without ``sort``, are in the order of the **primary key**, so that two
  pages do not share a record while the data stays the same. So are those of ``GET /{entity}/``.
* **A part of the list**: ``GET /{entity}/`` takes ``skip`` and ``limit``, and ``ids`` once per record
  (``/member/?detailed=true&ids=3&ids=7``; not for an association class, which has two keys). The answer stays a JSON
  array of the same records as the whole list, so with ``detailed=true`` each carries its related records, which an item
  of ``/paginated/`` does not. ``GET /{entity}/count/`` tells how many there are.
* A primary key that is a **stored secret** (``passwordHash``) is no sort name and never decides the order, which would
  tell how its values compare. The other sort names of the class, all of them, take its place. Records that are equal
  in all of those have no fixed order, so two pages can share one of them. A class without any other sort name has no
  fixed order at all, and SQL Server refuses its pages, since it needs an order for them.
* An attribute named ``skip``, ``limit``, ``detailed`` or ``sort`` is a filter of ``/{entity}/search/`` only. An
  attribute that is itself named ``memberSince_from`` takes the place of that range filter.
* A class has ``/{entity}/search/`` when it or a parent has a text, number or boolean attribute that is a filter.
* The typed client of a generated React app takes the same parameters:
  ``memberApi.page({ sort: "-memberSince", status: "ACTIVE", limit: 25 })``. It leaves out ``detailed``, which changes
  the shape of the records.

Limits, refused with ``422`` outside them:

* A page has 1 to 1000 records (``limit``, 100 by default) and starts at ``skip``, 0 or more.
* A bulk create or delete takes 1000 items at most; send a longer list in parts.
* A ``float`` attribute or filter takes no infinity or NaN, which JSON cannot hold, and a whole number, also as an id in
  the address of an endpoint above, has 64 bits at most.

An infinite number is answered with ``400`` instead when a required field is missing too, in a field that takes no
float, or in the attributes of an association class sent inside a record it links. Nothing is stored then either.

How the model shapes these endpoints:

* An **abstract class** has no endpoint that creates a record (no ``POST
  /{entity}/`` and no bulk create): records are created through the concrete
  subclasses. Its other endpoints read, change, link and delete the records of
  its subclasses.
* An abstract class without parents or associations has no table, and each of its
  direct subclasses numbers its records itself: card 1 and cash 1 are both
  payment 1. Its answers therefore carry the class of each record as ``type``
  (``"type": "card"``, the lowercase class name, which is also the path of its
  own routes; ``type_`` when an attribute is called ``type``). ``GET``, ``PUT``
  and ``DELETE /payment/{id}/``, ``DELETE /payment/bulk/`` and
  ``POST /payment/{id}/methods/{method}/`` accept that value as the optional
  query parameter ``type``. An id that several subclasses have answers 409
  without it, and the message names the candidates. A method parameter whose
  type is such a class takes the id, or ``{"id": 1, "type": "card"}``. A record
  is read with the attributes of the direct subclass it belongs to; those a
  deeper subclass adds are in the answers of that class. When the
  abstract class declares the identifier, creating a record with one that
  another subclass already uses answers 409.
* The request body of a class has the ends it can **navigate**, and also an end
  it cannot navigate when every record must have one and the API asks for it: no
  record could be created without it. An optional end that is not navigable
  stays out of the body, and so does one that can wait (see below).
* A class **below one with its own identifier** (``Manager`` below ``Employee``
  with ``badge``, below ``Person``) is addressed by ``id``, while a link it
  inherits refers to the ``badge``: ``/manager/2/tasks/`` answers tasks whose
  ``assignee_id`` is that manager's badge, and a task is given to a manager by
  sending the badge as ``assignee``. ``PUT`` does not change the badge, as it
  never changes a key.
* A **text identifier with a** ``/`` cannot be used in a path: the server reads
  ``a%2Fb`` as two segments and answers 404. Such a record can be found with
  ``GET /{entity}/search/`` and deleted with ``DELETE /{entity}/bulk/``.
* The **filters and sort names** are attributes of the class and its parents,
  except derived attributes (only one that :ref:`a rule computes <backend-computed-attributes>` is kept up to date)
  and **stored secrets**.
* No response carries a **password**: ``main_api.py`` answers through
  ``PasswordFreeJSONResponse``, which drops every key whose name says password,
  at any depth, from every route, including routes you add that return a
  record (``{"access_token": ..., "user": user}``). A route that builds and
  returns a ``Response`` itself bypasses it. A name says password when its last
  word, or the word before one trailing ``hash``, ``hashed``, ``digest``,
  ``confirm``, ``confirmation``, ``new`` or ``old``, is ``password``,
  ``passwd``, ``pwd``, ``passphrase`` or ``passcode``, alone or glued to
  ``hashed`` / ``encrypted`` before or ``hash`` / ``digest`` after
  (``passwordHash``, ``hashed_password``, ``password_digest``,
  ``newPassword``). ``passwordChangedAt``, ``password_reset_sent_at``,
  ``passwordHint``, ``hasPassword``, ``pass``, ``passport`` and token names
  are returned, and so is a flag or a number under a password name
  (``mustChangePassword: true``): the rule is about text. A credential for
  another system (``wifiPassword``, ``db_password``) is a password too.
  ``api_contract.json`` and ``API.md`` leave a password attribute (one whose
  type is not ``bool``, ``int`` or ``float``) out of the record.
* ``PUT`` replaces every attribute and each to-one relation whose foreign key
  the record holds (one left out of the body becomes empty or its default), and
  keeps any other relation it is not sent. It never empties a required relation
  whose key the record holds: left out or sent as ``null``, it is refused with
  ``422``. One that :ref:`can wait <links-that-can-wait>` is kept when it is left
  out, and ``null`` is refused with ``409`` once it is set.
  ``null`` for a list that needs a record is refused with ``422`` where ``POST``
  demands the list, as it can for a many-to-many and for a list through an
  association class. Otherwise it counts as an empty list (see below). In a backend
  generated with ``nested_creations=True`` it also does so for both ends of a
  many-to-many without an association class.
* ``POST`` requires a password attribute like any other, but ``PUT`` never
  changes it: it takes ``<Class>Update``, where the password may be left out
  and whatever it holds is ignored, so a form that reads a record and sends it
  back keeps the stored hash. ``API.md`` and ``api_contract.json`` name that
  body (``{"kind": "update", "unchanged": [...]}`` in the contract). Change a
  password through a route of your own that hashes it.
* No list filters or sorts by an attribute whose name marks a
  stored secret, since a partial match would reveal its value one character at
  a time, but every other endpoint stores it like any other attribute and
  returns it unless its name says password (above). The name of a text attribute is read as camelCase or
  snake_case words, and marks a stored secret when its last word, or the word
  before a last ``hash``, is ``password``, ``passwd``, ``pwd``,
  ``passphrase``, ``passcode``, ``secret`` or ``salt`` (``passwordHash``,
  ``clientSecret``), or when it is ``token`` alone or after ``access``,
  ``refresh``, ``auth``, ``api``, ``reset`` or ``session``
  (``refreshToken``). Any other last word keeps the filter (``passwordHint``,
  ``tokenCount``, ``inviteToken``).
* An association **from a class to itself** has a field, and for a
  many-to-many a link endpoint, for each of its two ends. The id lists of a
  many-to-many are returned as ``<target class>_ids``; when that does not tell
  two ends apart (an association to the same class, or two many-to-many
  associations to one class) each list is named after its end, ``<end>_ids``.
* When an attribute and an **association end share a name**, the association
  end is generated and the attribute is left out (model validation warns about
  the clash).
* An attribute named like a name SQLAlchemy reserves (``metadata``,
  ``registry``) is mapped as ``metadata_`` in ``sql_alchemy.py`` (see
  :doc:`alchemy`); the schemas, the search parameter, the link bodies and
  every answer keep the model's name, which ``PasswordFreeJSONResponse``
  restores in each answer. A model method or a route of your own that reads
  the record uses the mapped name.
* A primary key (``is_id=True``) can have any plain type or be an enumeration: the
  routes, schemas and foreign keys take its type (``GET /slot/2026-01-01/``). A
  duration in a path is a number of seconds, as in a record, or ISO 8601
  (``/slot/90/``, ``/slot/PT90S/``).
* A required **text attribute** (a ``str`` that is not optional) refuses an
  empty or whitespace-only value with ``422``; the value is stored as sent.
  ``PUT`` takes the same schema as ``POST`` (but for a password), so a record stored blank before
  this rule (by an app generated before 8.11.0) is updated only with the
  field filled. An optional one accepts any value. A ``str`` attribute is stored as
  long text: unbounded on PostgreSQL and SQLite, up to 64 KB on MySQL, 4000
  characters on Oracle (see :doc:`alchemy`).
* An association end with a **lower bound of 1** is required by ``POST``: a to-one end on the side that holds
  the foreign key, and a many-to-many end (a missing one and an empty list are refused with ``422``).
  The many end of a one-to-many without an association class is not, whatever its lower bound, since each of its
  records names this one: an order is created without lines, then its lines are added, and deleting the last line
  is refused unless the whole order goes. An order also keeps the number of lines it needs: an empty list, or
  moving a line away, is refused (``422`` or ``409``) when that would leave too few. While it has fewer than it
  needs, an empty list is accepted if its lines can do without an order. Of a one-to-one required on both ends,
  only the side that holds the key requires the other.

  .. _links-that-can-wait:

  When required links close a circle, no first record could have them all: two ends of a many-to-many with
  ``1..*``, three classes that each require the next, a class that requires another object of its own. One link
  of each circle can then wait: ``POST`` accepts a record without it, and ``PUT`` sets it once both records
  exist. Once it has the records it needs it cannot be emptied again, only changed. The link is the same in every generation: the
  many end of a one-to-many if the circle has one, else an end of a many-to-many, else a foreign key (whose
  column is nullable), and the last by name of several alike. Of circles that share links, as few links as
  possible wait: one that is in all of them is enough. A required link outside a circle never waits.
  An app generated again over the database of an earlier version of BESSER can have a waiting link whose column
  there is still required: the first record without it is refused with ``409`` until
  :doc:`besser migrate <../cli/migrate>` has changed the table.
* An id in a request body that names no record is answered ``404``, at every kind of association end, as is one in
  the path. ``POST /{entity}/bulk/`` answers ``400`` instead, with the errors, and creates nothing; a record
  that names a list of links is refused with ``422``.
  The OpenAPI document declares the ``404`` and ``422`` of the create and update routes; the ``detail`` of a ``422``
  is a text for a missing link or a broken rule, and a list for a value of the wrong type.
* A ``DELETE`` that would leave another record without a link it requires is
  refused with ``409`` and a message naming that record, including when the other
  record is of the same class (a category with subcategories that need their
  parent) and when the record is required by a part that would be deleted with its
  whole. The known limits below name what it does not look at.
  ``DELETE /{entity}/bulk/`` deletes all the records or none, and records deleted
  in the same request do not hold each other. The exception is records that require
  each other through links that cannot wait: of two employees who are each other's
  required contact, where a contact is any person, the database refuses the delete
  (``409``) until one of them has another contact.

Known limits:

* An association class that specializes a class with a table is refused, see :doc:`alchemy`.
* A record that is, directly or through others, one of its own parts cannot be
  deleted (``409``) until the cycle is broken.
* A ``PUT`` or ``POST`` that gives one end of a **one-to-one required on both ends**
  another partner leaves the former one without, and the answer does not say so.
  Refusing it would tie the two records together for good, since neither can be
  deleted alone.
* A ``PUT`` that changes **both ends of a link of a class to itself**, or to its parent
  class, checks each end alone. Ann mentors Ben and Cat and needs at least one mentee:
  a ``PUT`` of Ben with another mentor (or none) and with Cat as a mentee leaves Ann
  without one, and the answer does not say so. When one end is changed first, the
  request for the other is refused (``409``).
* Two records that **require each other without a composition** hold each other: with an
  order that needs at least one line, and a line that needs its order, the last line
  cannot be deleted or moved away and the order cannot be deleted (``409``). Model the
  order as the whole of a composition: deleting it then deletes its lines.
* The links that others require **to an association class** are not looked at. With a
  class ``Enrollment`` between students and courses, and a teacher that needs at least
  one enrollment, deleting the last enrollment of the teacher, directly or with its
  student or course, leaves the teacher without one, and the answer does not say so.
  The same goes for a required to-one link of the teacher to an enrollment, where that
  link can wait; where it cannot, the database refuses the request (``409``).
* With ``nested_creations=True``, only ``POST /x/`` creates the new objects of a
  many-to-many end, with their attributes and not their own relations. ``PUT`` takes
  ids there and answers ``500`` for an object: create the related record first
  and send its id.

.. versionchanged:: 8.0.0
   The request bodies of ``POST`` and ``PUT`` (the Pydantic ``<Class>Create``
   schemas) no longer accept fields the server owns: an attribute named ``id``
   that is not a declared primary key, the ``createdAt`` / ``updatedAt``
   timestamps, and attributes marked ``is_derived``. A declared primary key
   (``is_id=True``) is client-supplied and stays in the schema, so a model
   whose ``id`` must come from the client should mark it ``is_id``. On the
   non-owning side of a one-to-one association the schema has no field for the
   link; set it from the side that holds the foreign key. Relationship fields
   are typed after the referenced primary key rather than always ``int``.

   The server owns these names only where it fills the value: ``createdAt`` and ``updatedAt`` of type ``date``
   or ``datetime`` (it writes its clock), and an ``id`` in a class without a declared primary key (it numbers
   it). A ``createdAt`` that is a number or a text, and an ``id`` beside a declared key, are attributes like
   any other: the client sends them.

   A ``default_value`` must be expressible as a literal of the attribute's
   type; otherwise generation raises ``InvalidDefaultValueError``. See the
   :doc:`release notes </releases/v8/v8.0.0>`.

.. _backend-response-shapes:

Response Shapes
^^^^^^^^^^^^^^^

For a class ``X`` (``x``: its name in lower case), an *object* is
``{attributes, "id", "<end>_id" per to-one end}``. ``GET /x/`` answers a list of
objects, and ``GET /x/{x_id}/`` answers the object with the ids of each to-many end
beside it:

.. code-block:: json

   {"x": {"id": 1, "name": "...", "owner_id": 4}, "pets": [2, 3], "courses": [5], "pets_ids": [2, 3], "course_ids": [5]}

The ids are there under the name of the end, which is also the name a request sends them with (an end called like the
class itself has only the second key), and under the key that earlier versions gave them: that of a one-to-many end is
``"<end>_ids"``, that of a many-to-many end
``"<other class>_ids"`` (the other class's name in lower case), and that of an end
materialized by an association class ``"<end>_ids"``. A class without a to-many end
answers ``{"x": object}``.

What ``POST /x/`` and ``PUT /x/{x_id}/`` answer depends on the ``uniform_responses``
option:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Route
     - ``uniform_responses=False`` (default)
     - ``uniform_responses=True``
   * - ``POST /x/``, ``PUT /x/{x_id}/``
     - what ``GET /x/{x_id}/`` answers if ``X`` has a to-many end, else the bare object
     - what ``GET /x/{x_id}/`` answers
   * - each item of ``GET /x/paginated/?detailed=true``
     - the same split
     - what ``GET /x/{x_id}/`` answers

.. code-block:: python

    backend = BackendGenerator(model=library_model, uniform_responses=True)

Without the option, adding a to-many end to a class moves the object its ``POST``
and ``PUT`` answer from the top level to ``"x"``, so a client of the API breaks on
an unrelated model edit; with it, the object is always at ``"x"`` and a new end only
adds a key. The default is off because deployed apps and their clients read the
historical shapes; ``besser init`` turns it on for a new project
(``options = { uniform_responses = true }`` in its ``besser.toml``), and the
:doc:`full_web_app` (``web_app``) takes the same option and passes it to the backend it
writes. The typed client of its frontend and ``API.md`` follow it: ``(await bookApi.create(...)).id`` is the new id
with and without the option.

The option changes nothing else: an association class is addressed by the ids of
its two ends and answers the bare link on ``GET``, ``POST`` and ``PUT`` alike;
``GET /x/`` and ``GET /x/paginated/`` without ``detailed`` answer bare objects;
``POST /x/bulk/`` answers ``{"created_count", "created_ids", "message"}``, and 422 for a
record that names a list of links, or a one-to-one link within its class, which are not columns of its table; a method route answers ``{"method", "status", "result", "output"}`` with the class name or the
instance id; the relationship routes under ``/x/{x_id}/<end>/`` answer a message or the
related objects.

Relationship Management (N:M)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For many-to-many relationships, additional endpoints are generated:

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Method
     - Endpoint
     - Description
   * - GET
     - ``/{entity}/{id}/{relationship}/``
     - Get all related entities
   * - POST
     - ``/{entity}/{id}/{relationship}/{related_id}/``
     - Add a relationship
   * - DELETE
     - ``/{entity}/{id}/{relationship}/{related_id}/``
     - Remove a relationship

When an association class carries the association, the ``POST`` body holds the link's attributes
(``{"savedAt": "2026-12-09T10:00:00"}``). It is read as ``<AssocClass>LinkCreate``, as the create and
update routes read links: a date or time arrives as ISO text, an attribute left out takes its default, and
a value that does not parse, or that breaks a rule or value range of the association class, is refused
with ``422`` naming the attribute.

.. _backend-association-classes:

Association Classes
^^^^^^^^^^^^^^^^^^^

When a binary association carries an **association class**, for example ``ReservedRoom`` with ``agreed_price`` and
``additional_charges`` between ``Booking`` and ``Room``, the API manages the link through that class instead of a
plain join table:

- The create and update bodies of each navigable end carry **link objects** instead of bare ids:
  ``"rooms": [{"target": 101, "agreed_price": 95.0, "additional_charges": 5.0}]``, where ``target`` is the primary key
  of the linked record. A plain id is accepted too: it keeps a link that exists, and creates one with the association
  attributes left unset. When the association class has a required attribute without a default, a plain id cannot
  create a link: the request is answered ``422`` naming the missing attributes. A ``target`` that does not exist is
  answered ``404``. A to-one end through an association class is optional at creation: the link can be made later from
  the other side or through the association class's own endpoints.
- ``PUT`` reconciles the links of an end that the body sends: a target that is no longer listed loses its link, a new
  one gets a link, and a kept one has its association attributes updated. An end left out of the body keeps its links.
- ``GET /booking/?detailed=true`` returns the linked records and, as ``<end>_links`` (``rooms_links``), the rows of the
  association class. On the association class itself it returns the two linked records under the names of the ends.
- The association class has its own endpoints. Its create body holds one field per end plus its attributes, and a
  single link is addressed by both keys (``/reservedroom/{bookings_id}/{rooms_id}/``). Further lists of the class, such as
  the discounts of an order line, are stored with it: ``PUT`` replaces a list it is sent and keeps one left out, and an id
  that does not exist is refused.
- The id attribute of a linked class need not be called ``id``: ``Room.number`` is the key of its records.


Model Rules Across Associations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An OCL invariant that compares attributes of one record, and does not compute with decimals, becomes a validator in ``pydantic_classes.py`` (see
:doc:`pydantic`), and so does the value range (``min_value`` / ``max_value``) of an ``int`` or ``float``
attribute, which the API refuses with HTTP 422 when a value falls outside it (``null`` on an optional attribute is
accepted). The ``max_length`` of a ``str`` attribute is enforced by the same schemas
(``Field(max_length=n)``), and the SQLAlchemy column is a ``VARCHAR(n)`` (see :doc:`alchemy`). A ``float`` with a
``precision`` and ``scale`` (see :ref:`buml-property-precision-scale`) is refused the same way when it has more digits
before or after the decimal point than its ``DECIMAL`` column holds, so the database rounds nothing, and the generated tests and ``samples.py`` send values that fit. One that navigates associations needs other records, so ``database.py`` checks it before each commit
instead, and refuses a change that breaks it with HTTP 422 naming the rule:

.. code-block:: text

   context Result inv LabelBelongsToRequest:
       self.request->isEmpty() or self.request.labels->includes(self.label)
   context Request inv OneResultPerLabel:
       self.results->isUnique(label)

A rule of a subclass that reads something it inherits is checked at both places: the endpoints of the parent class
change the record too.

It checks the records the request changed and the records directly linked to them, so a change to a
request's labels also re-checks that request's results. A record that already breaks a rule (for example
in a database created before the rule was added) is refused again on any change that touches it or a
record linked to it.

.. _backend-computed-attributes:

**Computed values.** A rule that starts with ``self.x =``, where ``x`` is a *derived* attribute of the class, is no check:
the backend computes ``x`` from it and stores it.

.. code-block:: text

   context Line inv Amount:
       self.amount = self.quantity * self.product.price
   context Invoice inv Total:
       self.total = self.lines.amount->sum()
   context Invoice inv State:
       self.state = if self.total > 100 then State::BIG else State::SMALL endif

- The value is stored before the commit of every request that creates, changes or deletes a record it reads, one linked to
  it or many at once. What counts as a change in your own routes is the same as for
  :ref:`functions run by their name <backend-record-functions>`. Only the records that read the change are computed
  again. A value can read another computed one.
- When the app starts, every record gets its values, so old records have them too. This reads all records of these classes:
  count some seconds per 20,000 records.
- A value that needs an empty one is empty: ``null``, or the default (0, ``""``, ``false``) when the attribute is required.
  A number for an ``int`` attribute is rounded.
- Put a value made of conditions in brackets: ``self.late = (self.days > 30 and self.open)``. A value that reads itself or
  the clock (``Date::today()``) is not computed. The generation logs a warning that gives the reason, and the rule stays
  a rule like any other.
- A rule holds for the subclasses too, unless one has its own rule for the attribute: ``context Manager inv Pay:
  self.pay = self.salary + self.bonus`` goes before the rule of ``Employee``.
- A change whose value cannot be computed, such as a date after the year 9999, is refused with HTTP 422. An old record of
  that kind keeps the value it has, and the log names it when the app starts.
- A change that makes a value depend on itself, such as two people who lead each other, is refused with HTTP 422.

The rules it can check navigate from ``self`` through attributes and association ends and use the operators,
iterators and operations listed in :doc:`../buml_language/model_types/ocl`, for example:

.. code-block:: text

   context Order inv TotalAddsUp:
       self.total = self.lines->collect(l | l.quantity * l.price)->sum()
   context Order inv ShippedAfterPlaced:
       self.shipped = null or self.shipped >= self.placed
   context Order inv PaidBeforeShipping:
       self.status = Status::SHIPPED implies self.payments->exists(p | p.confirmed)

An empty value that an ordering comparison (``<``, ``<=``, ``>``, ``>=``), a computation or an operation on text
meets leaves the rule undefined, and so does a division by zero: the rule is then not applied to that record. ``=`` and
``<>`` treat an empty value as ``null``. Computed numbers are compared to nine decimals. Any other rule
(``allInstances()``, a method of the model, …)
keeps a ``TODO`` comment in ``pydantic_classes.py``. So does a minimum on an end whose records each need
a record of the rule's class (``self.items->notEmpty()`` when every item needs an order): checked at
commit, it would refuse creating the first record. A rule
``<Class>.allInstances()->isUnique(<attribute>)`` is a unique column of ``sql_alchemy.py`` (see
:doc:`alchemy`): a duplicate value is refused with HTTP 409, and the comment says so.

Class Methods Endpoints
^^^^^^^^^^^^^^^^^^^^^^^

When your B-UML model includes **methods** defined on classes, the generator automatically creates API endpoints to execute them.
The generator distinguishes between two types of methods based on the method signature:

**Instance Methods** (methods with ``self``):

These methods operate on a specific entity instance. The endpoint requires an entity ID.

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Method
     - Endpoint
     - Description
   * - POST
     - ``/{entity}/{id}/methods/{method_name}/``
     - Execute method on a specific entity instance

**Class Methods** (methods without ``self``):

These methods operate at the class level, performing operations on the entire collection or class-level logic.

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Method
     - Endpoint
     - Description
   * - POST
     - ``/{entity}/methods/{method_name}/``
     - Execute class-level method

**Supported Parameter Types:**

The following parameter types are supported for method parameters:

- ``str`` - String values
- ``int`` - Integer values
- ``float`` - Floating-point values
- ``bool`` - Boolean values
- ``date`` - Date values
- ``datetime`` - DateTime values
- ``time`` - Time values

**Request Format:**

Parameters are passed as a JSON body:

.. code-block:: json

    {
        "params": {
            "param_name": "value",
            "another_param": 42
        }
    }

A parameter of type ``int``, ``float`` or ``bool`` is converted as a field of a create request is (``"3"`` is
``3``, ``"false"`` is false); a value that is no such number or yes/no answers ``422`` with the parameter's
name. A parameter left out reaches the method as ``None``, or as its default.

**Response Format:**

The method execution returns a structured response:

.. code-block:: json

    {
        "entity_id": 5,
        "method": "method_name",
        "status": "executed",
        "result": "...",
        "output": "captured print statements..."
    }

**Example - Instance Method:**

If your B-UML model has a ``Book`` class with a method ``apply_discount(self, percent: float)``:

.. code-block:: python

    # B-UML method definition
    def apply_discount(self, percent: float):
        self.price = self.price * (1 - percent / 100)

The generator creates:

- Endpoint: ``POST /book/5/methods/apply_discount/``
- Request body: ``{"params": {"percent": 10}}``

**Example - Class Method:**

If your B-UML model has a ``Book`` class with a method ``get_expensive_books(database, min_price: int)``:

.. code-block:: python

    # B-UML method definition (no self parameter)
    def get_expensive_books(database, min_price: int):
        return database.query(Book).filter(Book.price > min_price).all()

The generator creates:

- Endpoint: ``POST /book/methods/get_expensive_books/``
- Request body: ``{"params": {"min_price": 50}}``

.. note::

   The ``database`` parameter is automatically injected by the API framework and should not be passed in the request body.
   Any ``print()`` statements executed during method execution are captured and returned in the ``output`` field of the response.

.. _backend-nn-methods:

Methods Implemented by a Neural Network
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A method whose ``implementation_type`` is ``NEURAL_NETWORK`` and whose ``neural_network`` points to an
:doc:`NN model <../buml_language/model_types/nn>` becomes a class-level endpoint that runs the network
(see :doc:`../buml_language/model_types/structural` for how to link one). The generator then also emits:

- ``neural_networks/<network>.py``: the PyTorch ``NeuralNetwork`` class, as produced by the :doc:`pytorch`.
- ``neural_networks/weights/``: where you put the trained weights, ``<network>.pt`` (a ``state_dict``
  saved with ``torch.save(model.state_dict(), ...)``). The folder's ``README.md`` lists the expected files.
- ``nn_runtime.py``: loads each network once, on first call, and runs it.
- ``torch`` in ``requirements.txt`` (and in the ``Dockerfile`` when ``docker=True``).

Calling the method runs the network on its parameters, in their declared order, as one input sample; the
batch dimension is added for you. A method with a single list parameter uses that list as the whole sample
(for example an image as nested lists). For a ``Patient`` class with ``score(height: float, weight: float)``:

- Endpoint: ``POST /patient/methods/score/``
- Request body: ``{"params": {"height": 1.7, "weight": 70.0}}``
- Response ``result``: ``{"network": "scorer", "output": [0.42]}``

Until the weights file exists, the endpoint answers ``503``; inputs that are not numbers, or that do not match
the network's input shape, answer ``422``. Methods with the ``NEURAL_NETWORK`` type but no linked network
answer ``501`` like any other method without an implementation.


System Endpoints
^^^^^^^^^^^^^^^^

The generated API also includes system-level endpoints:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Method
     - Endpoint
     - Description
   * - GET
     - ``/``
     - API information (name, version, status)
   * - GET
     - ``/health``
     - Health check endpoint for monitoring
   * - GET
     - ``/statistics``
     - Database statistics (entity counts)
