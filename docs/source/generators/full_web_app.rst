Full Web App Generator
======================

The Full Web App Generator in BESSER allows you to automatically create a complete web
application from your structural (class diagram) and GUI models. This generator streamlines
the process of building modern web apps by producing all the backend, frontend, and deployment
files you need—no manual coding required.

.. seealso::
   The output is a fixed, model-faithful scaffold. To go beyond it — a feature
   the templates don't cover, or a different stack entirely — the
   :doc:`Spec-Driven Agent <../spec_driven_agent/index>` runs this generator
   first and then lets an LLM customise its output to a natural-language
   request.

Overview
--------

With a single generation, the Full Web App Generator produces:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Technology
     - Description
   * - **Backend**
     - FastAPI + SQLAlchemy + Pydantic
     - REST API, database models, validation
   * - **Frontend**
     - React + TypeScript
     - Dynamic UI with forms, tables, charts
   * - **Database**
     - SQLite (default)
     - Configurable to PostgreSQL, MySQL, etc.
   * - **Deployment**
     - Docker + Docker Compose
     - Container orchestration ready


Sub-Generators
--------------

The Full Web App Generator internally uses these specialized generators:

- **Backend:** :doc:`backend` (which uses :doc:`pydantic`, :doc:`alchemy`, :doc:`rest_api`)
- **Frontend:** :doc:`react` (React application with TableComponent, MethodButton, charts)

``WebAppGenerator(..., uniform_responses=True)`` (the ``uniform_responses`` option of the
``web_app`` generator) passes the backend generator's option of that name to the backend:
see :ref:`backend-response-shapes`. The frontend is the same either way.

``WebAppGenerator(..., tests=True)`` (off by default) also writes the backend's API tests in
``backend/tests/``: see :ref:`backend-api-tests`.

The generator refuses a model whose name holds a slash (``Orders/Invoices``), since the SQLite database file of the app is
named after the model.


Multi-Diagram Projects
----------------------

The Full Web App Generator uses the **multi-diagram project format**. A project can contain
multiple diagrams of each type (e.g., several class diagrams or GUI designs). The active
diagram per type is selected via ``currentDiagramIndices``, and individual diagrams can
reference each other by ID through the ``references`` field. This allows stable cross-diagram
resolution even when diagrams are reordered or deleted.

When generating from the web editor, the backend resolves the active ``ClassDiagram`` and
``GUINoCodeDiagram`` from the project payload and collects **every** ``AgentDiagram`` in the
project — not just the one referenced by the active GUI. This lets a single web app bind
individual ``AgentComponent``\ s to different agents (see *Multi-agent projects* below).


Multi-agent projects
--------------------

A project may contain several ``AgentDiagram``\ s. Each becomes one generated agent under
``agents/<slug>/`` in the output zip, and the web-app deploys all of them as independent
WebSocket services.

* **GUI binding** — each ``AgentComponent`` in a GUI diagram has an ``agent-name`` attribute
  that is matched against the BUML ``Agent.name``. The editor's component-property panel lists
  every agent in the project so different components can talk to different agents.
* **Uniqueness** — agent names must be unique within a project. The editor blocks duplicate
  renames in the UI, and the generation endpoint returns HTTP 400 on duplicates as a
  safety net.
* **Runtime routing** — the generated React ``AgentComponent`` reads a ``VITE_AGENT_URLS``
  JSON map (``{"Alpha": 8765, "Beta": "wss://beta.example.com"}``) and opens the WebSocket
  matching its own ``agent-name`` prop. A number is a port of the host the app was opened on, a
  string a full address. For an agent the map does not hold, it uses ``VITE_AGENT_URL``, else
  port 8765 of that host.
* **Local docker-compose** — one service block per agent with port offsets
  (``8765``, ``8766``, ...) and a build-time ``VITE_AGENT_URLS`` argument injected into the
  frontend image. Each agent's Dockerfile rewrites the websocket and Streamlit ``host`` and
  ``port`` in its ``config.yaml`` so the published ports reach it; the ``config.yaml`` in
  the output keeps ``localhost``. Outside Docker, the commands in the app's ``README.md`` start
  each agent on the network, on its own port (one on Telegram has none), and ``npm run dev`` reads the map from
  ``docker-compose.yml``. An agent whose name has letters outside ASCII is the service
  ``agent-<n>``, its place in the list, because Docker Compose refuses such a service name.
* **Test pages** — an agent also opens a chat page of its own, the Streamlit UI, on the port
  ``platforms.websocket.streamlit.port`` of its ``config.yaml``: ``5000`` for the first agent,
  ``5001`` for the second, and so on, so that all of them can run at the same time. A port you
  set stays. ``5000`` is also what the editor's config form fills in: when several agents name
  it, the first one keeps it.
* **Database access** — every agent is connected to the web app's database, so a
  ``DBReply`` action with the *default* database (``db_selection_type='default'``) queries
  the data the backend serves. ``db1`` in the agent's ``config.yaml`` — the database such an
  action uses — is the backend's SQLite file, and ``docker-compose.yml`` mounts the backend's
  ``sqlite_data`` volume into each agent container:

  .. code-block:: yaml

     # agents/<slug>/config.yaml
     db:
       sql:
         - db1:
             dialect: "sqlite"
             file: "/app/webapp_data/<ModelName>.db"

     # docker-compose.yml
     backend:
       environment:
         - DATABASE_URL=sqlite:///./data/<ModelName>.db   # /app/data/<ModelName>.db
       volumes:
         - sqlite_data:/app/data
     <slug>_agent:
       volumes:
         - <slug>_agent_data:/app/data
         - sqlite_data:/app/webapp_data

  The volume is mounted read-write, since a ``DBReply`` may run ``insert``, ``update`` or
  ``delete`` operations. The tables are created by the backend at start-up; the agent opens
  the file on its first query. A ``config.yaml`` authored in the editor gets the same ``db1``
  when its ``db1`` is missing or still holds ``YOUR-...`` placeholders; a ``db1`` you
  configured yourself is kept. Pass ``link_agent_database=False`` to keep the placeholders
  and the agents' volumes as they were (the Render deployment below does this). Standalone
  agent generation (:doc:`baf`) is not affected.
* **Render deployment** — the GitHub-deployment pipeline emits one ``type: web`` block per
  agent in ``render.yaml`` and a ``frontend/.env.production`` with the same ``VITE_AGENT_URLS``
  JSON map pointing at each service's ``*.onrender.com`` URL. ``npm run dev`` in that repository
  uses no fixed address, as in a downloaded app. The backend and the agents run
  as separate services without a shared disk there, so the agents' ``db1`` keeps its
  placeholders.

On the Python API side:

.. code-block:: python

    from besser.generators.web_app import WebAppGenerator

    WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir="out/",
        agent_models=[alpha_agent, beta_agent],
        agent_configs={
            "Alpha": {"intentRecognitionTechnology": "classical"},
            "Beta":  {"intentRecognitionTechnology": "llm"},
        },
    ).generate()

The legacy scalar parameters ``agent_model=`` and ``agent_config=`` are still accepted as
deprecated back-compat shims but map to a one-element list under the hood.

``app_name=`` is the application's name as its users see it: the browser tab title, the
README headings and the API title. The web editor passes the project's name. Without it, or
when it is the editor's default (``New_Project``), the app is named after the domain model,
and when that is an editor default too (``Class_Diagram_2``) it is ``Generated app``. The
SQLite file keeps the model's name (``<model name>.db``), so regenerating an app never moves its data.

The app shows a small "Built with BESSER" link at its foot; ``built_with_besser=False``
leaves it out. ``frontend/index.html`` names the BESSER version in
``<meta name="generator">``.

``generate_model_output()`` writes only the output derived from the domain model alone,
byte for byte as ``generate()`` writes it: ``backend/`` and the frontend's typed client
``frontend/src/api/generated/``. It needs no GUI model; the Spec-Driven Agent regenerates
that part of a web app after a model change.


How It Works
------------

1. **Design your models**: Create your :doc:`structural model <../buml_language/model_types/structural>` (classes, attributes, relationships)
   and :doc:`GUI model <../buml_language/model_types/gui>`. You can use the :doc:`BESSER Web Modeling Editor <../web_editor>`
   for easily designing these models.

2. **Generate the app**: Click "Generate Code" and select **"Full Web App"**.

3. **Download the output**: You will receive a folder containing:

   - ``/backend`` (FastAPI + SQLAlchemy)
   - ``/frontend`` (React)
   - ``docker-compose.yml``, ``backend/Dockerfile``, ``frontend/Dockerfile``
   - ``.gitignore``, and a ``.dockerignore`` beside each Dockerfile: the local database,
     ``node_modules``, virtual environments and ``.env`` files stay out of git and, except the
     frontend's ``.env`` files, which its build reads, out of the images
   - ``start.py``: installs, starts and opens the app with one command
   - ``README.md``: how to run the app with that command, with Docker Compose or by hand

4. **Run it**: ``python3 start.py`` in that folder; see `Running Your App`_.

5. **Deploy**: Use Docker Compose to build and run your app locally or in the cloud.


Generated Output Structure
--------------------------

.. code-block:: text

   my_app/
   ├── backend/
   │   ├── main_api.py          # FastAPI app entry point (wires in the routers)
   │   ├── routers/             # One router module per class (all endpoints)
   │   ├── database.py          # Shared engine/session setup (DATABASE_URL)
   │   ├── bal_stdlib.py        # B-UML Action Language helpers
   │   ├── pydantic_classes.py  # Data validation models
   │   ├── sql_alchemy.py       # Database ORM models
   │   ├── api_contract.json    # Every route, its body keys and response shapes
   │   ├── API.md               # The same, as a reference
   │   ├── Dockerfile           # Backend container
   │   └── requirements.txt     # Python dependencies
   ├── frontend/
   │   ├── src/
   │   │   ├── api/generated/   # Typed API client of the backend
   │   │   ├── components/      # React components
   │   │   ├── contexts/        # React contexts
   │   │   └── pages/           # Page components
   │   ├── package.json
   │   ├── package-lock.json    # The exact versions npm installs
   │   ├── Dockerfile           # Frontend container
   │   └── README.md
   ├── agents/                  # One subfolder per BUML Agent (if any)
   │   ├── alpha/
   │   │   ├── Alpha.py
   │   │   ├── config.yaml
   │   │   ├── readme.txt
   │   │   └── Dockerfile
   │   └── beta/
   │       ├── Beta.py
   │       ├── config.yaml
   │       ├── readme.txt
   │       └── Dockerfile
   ├── .gitignore
   ├── docker-compose.yml       # Container orchestration
   ├── start.py                 # Installs, starts and opens the app
   └── README.md                # How to run the app


Features
--------

Class Methods
^^^^^^^^^^^^^

When your B-UML model includes **methods** defined on classes, the generator automatically creates 
API endpoints to execute them. The frontend provides interactive buttons to call these methods.

**Instance Methods** (methods with ``self``):

Operate on a specific entity instance. The frontend requires selecting a row first.

.. code-block:: python

    # B-UML method definition
    def apply_discount(self, percent: float):
        self.price = self.price * (1 - percent / 100)

- **Backend Endpoint**: ``POST /{entity}/{id}/methods/{method_name}/``
- **Frontend**: MethodButton component with parameter input modal

**Class Methods** (methods without ``self``):

Operate at the class level, performing operations on the entire collection.

.. code-block:: python

    # B-UML method definition (no self parameter)
    def get_expensive_books(database, min_price: int):
        return database.query(Book).filter(Book.price > min_price).all()

- **Backend Endpoint**: ``POST /{entity}/methods/{method_name}/``
- **Frontend**: MethodButton component (no row selection required)

**Supported Parameter Types:**

``str``, ``int``, ``float``, ``bool``, ``date``, ``datetime``, ``time``

**Methods implemented by a neural network**: in the web editor, set a method's type to
*Neural Network* and pick one of the project's NN diagrams. The generated backend gets the
PyTorch network under ``backend/neural_networks/`` and a class-level endpoint that runs it;
drop the trained weights in ``backend/neural_networks/weights/`` (see
:ref:`the backend documentation <backend-nn-methods>`).

See :doc:`backend` for complete method endpoint documentation.


OCL Constraint Validation
^^^^^^^^^^^^^^^^^^^^^^^^^

When you define OCL constraints in your B-UML model, they are automatically:

1. Translated from the OCL expression into Pydantic validators
2. Checked on each create and update (see :doc:`pydantic` for the rules this covers)
3. Displayed as error messages in the frontend

**Example constraint:**

.. code-block:: python

    constraint = Constraint(
        name="min_age",
        context=Player,
        expression="context Player inv: self.age > 10",
        language="OCL"
    )

**Supported operators:** ``>``, ``<``, ``>=``, ``<=``, ``=``, ``<>``

**Frontend display:**

When a user submits invalid data, the error message is shown in a red box inside the form modal.

See :doc:`pydantic` for full OCL validation documentation.


Error Handling
^^^^^^^^^^^^^^

The generated web app includes comprehensive error handling:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Error Type
     - HTTP Status
     - Frontend Behavior
   * - Validation Error
     - 422
     - Names each field by its label and says what to enter, keeps modal open
   * - Conflict
     - 409
     - Says what stands in the way ("This library cannot be deleted: a book has to keep its library.")
   * - Server Error
     - 500
     - Says that something went wrong on the server, keeps modal open; the answer is in the browser's console
   * - No answer
     - N/A
     - Says that the app's API does not answer, keeps modal open with what was entered. A notice above
       the page offers to try again, and the page loads by itself once the API answers

Both **TableComponent** (for CRUD forms) and **MethodButton** (for method execution) display 
errors inline and keep modals open so users can fix and retry.


REST API Endpoints
^^^^^^^^^^^^^^^^^^

The generated backend includes comprehensive REST endpoints:

**CRUD Operations:**

- ``GET /{entity}/`` - List all
- ``GET /{entity}/{id}/`` - Get by ID
- ``POST /{entity}/`` - Create
- ``PUT /{entity}/{id}/`` - Update
- ``DELETE /{entity}/{id}/`` - Delete
- ``GET /{entity}/paginated/`` - Paginated list
- ``GET /{entity}/search/`` - Search by attributes
- ``POST /{entity}/bulk/`` - Bulk create
- ``DELETE /{entity}/bulk/`` - Bulk delete

**Relationship Management (N:M):**

- ``GET /{entity}/{id}/{relationship}/`` - Get related
- ``POST /{entity}/{id}/{relationship}/{related_id}/`` - Add relationship
- ``DELETE /{entity}/{id}/{relationship}/{related_id}/`` - Remove relationship

See :doc:`backend` for complete endpoint documentation.


Accounts: people sign in
------------------------
With ``accounts=True`` (off by default; "People sign in" in the web editor) the app is for signed-in people only:

.. code-block:: python

    WebAppGenerator(model=domain_model, gui_model=gui_model, output_dir="app", accounts=True).generate()

The backend is generated with its ``accounts`` option (see :ref:`backend-accounts`), and the React app gets
``src/accounts``: the first time the app is opened it asks for the first account, which is the administrator;
afterwards it asks people to sign in. A bar above the pages shows who is signed in, with **Change password**,
**Manage accounts** (administrator only) and **Sign out**. When a session ends, the sign-in screen appears at the
same address, and after signing in the person is where they were. The screens follow the colours of the app, in light
and dark, and work on a phone and with the keyboard.

The app's ``README.md`` says what to check before putting it online. One limit to know: an agent of the app answers
anyone who reaches its port, signed in or not.

Running Your App
----------------

With one command
^^^^^^^^^^^^^^^^

With Python 3.11 or later (on Debian and Ubuntu with the package ``python3-venv``) and Node.js 22 or later, in the
folder of the app:

.. code-block:: bash

   python3 start.py

On Windows, run ``python start.py`` or double-click ``start.py``.

It installs the backend's packages in ``backend/.venv`` and the frontend's in ``frontend/node_modules``, both at the
same time, starts the backend on port 8000 and the frontend on port 3000, waits until both answer, opens the app in
the browser and prints its address, with the one for a phone in the same network. Ctrl+C stops both. A later start
installs again only what changed: the packages of the backend when ``requirements.txt`` did, those of the frontend
when ``package.json`` or ``package-lock.json`` did. What both write while they run is in ``logs/``.

When Python or Node.js is missing or too old, a port is in use or an installation fails, it says what to do and leaves
nothing running. If ``python3`` is too old and a newer one, such as ``python3.12``, is on the ``PATH``, it uses that one.

It does not start the agents of an app: each needs the BESSER Agentic Framework, and often an API key in its
``config.yaml``. Start them as described under `Without Docker`_, or use Docker Compose, which starts everything.

``start.py`` is the same for every app. BESSER updates it as long as the comment on its last line is there; a
``start.py`` without that line is yours, and neither ``generate()`` nor ``regenerate()`` changes it (see
:doc:`regenerating`). A deploy from the editor to a repository that has a ``start.py`` of its own leaves that file as
it is.

With Docker Compose
^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd my_app
   docker-compose up --build

This starts:

- Backend at ``http://localhost:8000``
- Frontend at ``http://localhost:3000``

On a phone in the same network, open ``http://<address of the computer>:3000``: the app calls the
backend and the agents of the host it was opened on. To use another backend, set ``VITE_API_URL``
when building: ``VITE_API_URL=https://api.example.com docker compose up --build``.

Without Docker
^^^^^^^^^^^^^^

**Backend:**

.. code-block:: bash

   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python main_api.py

On Windows:

.. code-block:: bat

   cd backend
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python main_api.py

It listens on the network, on port 8000. ``uvicorn main_api:app --reload`` answers this computer only.

**Agents**, each in a terminal of its own: ``README.md`` in the generated app gives the commands of each
agent, with its folder, its file and its port. The first agent of an app, called ``Helper``:

.. code-block:: bash

   cd agents/helper
   python -c "import runpy, sys; agent = runpy.run_path(sys.argv[1])['agent']; from baf.platforms import websocket as ws; agent.set_property(ws.WEBSOCKET_HOST, '0.0.0.0'); agent.set_property(ws.WEBSOCKET_PORT, 8765); agent.run()" "Helper.py"

The second line starts the agent on the network, on its port, whatever host and port its ``config.yaml`` has,
and leaves that file as it is. The port is 8765 for the first agent, 8766 for the second, and so on.
An agent on Telegram opens no port: its second line is ``python Helper.py``.
Install the agent first, as its ``readme.txt`` says.

**Frontend** (Node.js 22 or newer):

.. code-block:: bash

   cd frontend
   npm install
   npm run dev

It prints the address for a phone as ``Network``. A phone can also use the computer's name in the network
(``http://my-mac:3000`` or ``http://my-mac.local:3000``).


Customization
-------------

- **Database**: Switch from SQLite to PostgreSQL by editing the connection string
- **Frontend**: Customize components, styles, and logic in the React code
- **Backend**: Add new endpoints, business logic, or authentication
- **Dashboards on large tables**: Add an endpoint that returns the figures already
  aggregated (``/stats/revenue?year=2025``) and set it as the ``endpoint`` of the
  chart's or metric card's ``DataBinding`` in the GUI model (the *Endpoint* field in
  the editor): the chart then reads it instead of downloading every record of the
  class. See ``DataBinding`` in :doc:`../buml_language/model_types/gui`.
- **Constraints**: Add OCL constraints to enforce business rules

.. note::
   The Full Web App Generator saves time by automating repetitive tasks. 
   You can always customize and extend the generated code.

Trace Links
-----------

The generator runs the React, backend and agent generators into its own output directory and merges their traces
under the folder each one wrote to: after ``generate()``, ``generator.traced_files`` holds the React generator's
traces under ``frontend/`` (``frontend/src/pages/<Page>.tsx``, ``frontend/src/App.tsx``), the backend's under
``backend/`` and each agent's under ``agents/<name>/``, so every path is the one of the delivered project. See
:doc:`react`, :doc:`backend` and :doc:`traceable_generator`. The ``docker-compose.yml`` and the Dockerfiles are
file-level only.
