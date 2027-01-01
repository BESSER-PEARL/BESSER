Full Web App Generator
======================

A complete web application for a :doc:`class diagram <../buml_language/model_types/structural>` and a
:doc:`GUI model <../buml_language/model_types/gui>`: a frontend, an API and a database, started with one command.

What you get
------------

A folder you can run: a React frontend with the screens of the GUI model, written by the :doc:`react` generator; an API with a
database, written by the :doc:`backend` generator; Docker files; and ``start.py``, which installs and starts everything.

.. code-block:: tsx
    :caption: output/frontend/src/pages/Books.tsx

    const Books: React.FC = () => {
      return (
        <div id="Books">
        <TableBlock id="book_table" title="Books" options={{

People add, change, search and delete records in tables and forms. The rules of the class diagram apply on both sides: a value
it forbids is refused, and the form says what to enter. `Generated Output Structure`_ lists the files.

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.gui import DataBinding, FieldColumn, GUIModel, Module, Screen, Table
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.web_app import WebAppGenerator

    title = Property(name="title", type=StringType)
    pages = Property(name="pages", type=IntegerType)
    book = Class(name="Book", attributes={title, pages})
    library_model = DomainModel(name="Library", types={book})

    # One screen with a table of the books: their two attributes, and buttons to add, change and delete
    table = Table(name="book_table", title="Books", action_buttons=True,
                  columns=[FieldColumn(label="Title", field=title), FieldColumn(label="Pages", field=pages)],
                  data_binding=DataBinding(domain_concept=book))
    screen = Screen(name="Books", description="Books", is_main_page=True, view_elements={table})
    library_gui = GUIModel(name="LibraryApp", package="org.example.app", versionCode="1", versionName="1.0",
                           description="Books", modules={Module(name="main", screens={screen})})

    WebAppGenerator(library_model, library_gui, output_dir="output").generate()

Then run ``python3 start.py`` in the ``output`` folder: see `Running Your App`_.

**In the editor** you need no GUI model of your own. Draw a class diagram and choose **Generate > Web > Web Application**. When
the project has no screens, choose **Create screens and generate**: the editor makes a screen for each class.
:doc:`../start/browser` shows the whole path. In a terminal: ``besser generate web_app model.py -o out``, where ``model.py`` holds
both models; ``besser init --kind gui`` writes one to start from.

Options
-------

- ``model`` and ``gui_model``: the class diagram and the GUI model.
- ``output_dir``: the folder to write to. Give one: the generator has no default.
- ``app_name``: the name people see in the browser tab, the README and the API. Default: the name of the class diagram, or
  ``Generated app`` when it still has the editor's default name. The editor passes the name of the project. The database file is
  named after the class diagram in any case, so a new name moves no data.
- ``accounts``: only people with an account use the app, see `Accounts: people sign in`_. Default: off, and an app that asks
  people to sign in goes on doing so. In a terminal: ``besser generate web_app model.py -o app --option accounts=true``.
- ``uniform_responses`` and ``tests``: passed to the :doc:`backend` generator. Default: ``False``.
- ``http_methods`` and ``extra_routes``: which routes the backend has. Default: all. ``extra_routes="auto"`` keeps those that the
  pages use. Settings that leave out a route that a page needs are refused. See :ref:`backend-lean`.
- ``docker``: write ``docker-compose.yml`` and the Dockerfiles. Default: ``True``.
- ``launcher``: write ``start.py``, and the lines that start ``backend/main_api.py``. Default: ``True``. The Docker files need it.
- ``docs``: write ``README.md`` and ``backend/API.md``. Default: ``True``.
- ``remove_left_out``: take out what the app has and the settings leave out. Default: ``False``, see :ref:`backend-lean`.
- ``docker_name``: the name of the app in Docker, see `The records in Docker`_. Default: none.
- ``built_with_besser``: show a small "Built with BESSER" link at the foot of the app. Default: ``True``.
- ``agent_models``, ``agent_configs`` and ``link_agent_database``: agents in the app, see `Multi-agent projects`_. The older
  ``agent_model`` and ``agent_config`` take one agent.
- ``read_aloud_audio``, ``openai_api_key`` and ``read_aloud_budget``: recorded speech for a read-aloud button, see :doc:`react`.

``generate_model_output()`` writes only what depends on the class diagram: ``backend/`` and the typed API client of the
frontend. It needs no GUI model.

What it does not do
-------------------

- **Ask who is calling**, unless you turn ``accounts`` on (see `Accounts: people sign in`_). Without it everyone who opens
  the app can read and change everything.
- **Use a server database unless you say so.** The data is in an SQLite file. Set ``DATABASE_URL`` and install a
  driver for PostgreSQL or MySQL.
- **Start agents with** ``start.py``. Docker Compose starts them.
- **Accept a model name with a slash** (``Orders/Invoices``), because the database file is named after the model.

For a feature the models cannot express, the :doc:`Spec-Driven Agent <../spec_driven_agent/index>` starts from this app and
lets a language model write the rest. :doc:`../guides/choose-generator` helps you choose.

Accounts: people sign in
------------------------
When this option is off, everyone who reaches the app can read and change its data. With ``accounts=True`` (off by
default; "People sign in" in the web editor) only signed-in people can. Everyone signed in sees and changes all records:

.. code-block:: python

    WebAppGenerator(model=domain_model, gui_model=gui_model, output_dir="app", accounts=True).generate()

The backend is generated with its ``accounts`` option (see :ref:`backend-accounts`), and the React app gets
``src/accounts``.

#. **Start the app** with ``python3 start.py``. It opens the page to make the first account, with the setup code filled in.
   Started in another way, the app asks for the code, which is in the backend's log. This account is the administrator.
#. **Add the others** under **Manage accounts**: enter a user name, then send the person the link that appears. It opens a
   page to choose a password, works once and for 7 days. Somebody who forgot the password gets a new link the same way.
   People on other computers can use the link only when they can open the address at which you opened the app.

A bar above the pages shows who is signed in, with **Change password**, **Manage accounts** (administrator only) and
**Sign out**. When a session ends, after 12 hours, a screen over the app says so and asks the person to sign in again. What
was typed on the page is still there after signing in again with the password. With Google or Microsoft the person gets back
to the same page, without what was typed: the browser leaves the page to sign in there. The screens follow the colours of the app, in light and dark, and work on a phone and with the keyboard.

Generated again without the option, the app keeps its sign-in, also after its last login component was removed;
``accounts=False`` turns it off. Google and Microsoft go with the component: people then sign in with a user name and a
password, and an account added by e-mail needs a link from the administrator to choose one. See :ref:`backend-accounts`.

**A page to sign in on.** Put a :ref:`login component <gui-login>` on a page of the GUI model, and the app has accounts
without the option. Whoever is signed out is led to that page and sees no other; after signing in the person gets to
the page they wanted. The component can offer Google and Microsoft beside the user name and the password. Their buttons
appear once the client id and the secret, and for Microsoft also the tenant, are in the environment of the backend:
``docker-compose.yml`` and ``start.py`` pass them on. Until then **Manage accounts** says which are missing, and the app's ``README.md`` says which to set and what to register.
The page of one record cannot be the page to sign in on: with the component only there, the app shows a sign-in screen of
its own, with the same buttons. See :ref:`backend-providers`, also for what it does not do.

.. code-block:: console

    $ export GOOGLE_CLIENT_ID=... GOOGLE_CLIENT_SECRET=...
    $ python3 start.py

The app's ``README.md`` says what to check before putting it online. The sign-in itself, the API's docs and its health
check stay public, and an agent of the app answers anyone who reaches its port, signed in or not.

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

The records in Docker
"""""""""""""""""""""

The records are in a Docker volume, which stays when you build the app again or run ``docker compose down``. Compose names
the volume after the folder of ``docker-compose.yml``, so two apps in folders of the same name (``web_app``) share one.
``docker_name`` gives an app a name of its own: lowercase letters, digits, ``-`` and ``_``. ``besser init`` writes one into
the ``besser.toml`` of each new project, such as ``docker_name = "library-1a2b3c"``.

Another name is another, empty volume. So an app that ran before keeps the one it has until you set the option yourself. To
take its records along, copy them out under the old name and in under the new one:

.. code-block:: bash

   docker compose cp backend:/app/data/. backend/data    # in the app's folder, while it runs
   docker compose down
   # set docker_name, generate the app again, then:
   docker compose up --build -d
   docker compose cp backend/data/. backend:/app/data
   docker compose restart backend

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
An agent on Telegram opens no port: its second line is ``python Helper.py``. Before it starts, with Docker Compose
too, it needs its bot token in its ``config.yaml``, under ``platforms``, ``telegram``, as ``token``.
Install the agent first, as its ``readme.txt`` says.

**Frontend** (Node.js 22 or newer):

.. code-block:: bash

   cd frontend
   npm install
   npm run dev

It prints the address for a phone as ``Network``. A phone can also use the computer's name in the network
(``http://my-mac:3000`` or ``http://my-mac.local:3000``).

Generated Output Structure
--------------------------

.. code-block:: text

   my_app/
   ├── backend/
   │   ├── main_api.py          # FastAPI app entry point (wires in the routers)
   │   ├── routers/             # One router module per class (all endpoints)
   │   ├── database.py          # Shared engine/session setup (DATABASE_URL)
   │   ├── database_update.py   # Keeps the records when the model changes
   │   ├── bal_stdlib.py        # Helpers the routers share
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

``.gitignore`` and a ``.dockerignore`` beside each Dockerfile keep the local database, ``node_modules``, virtual
environments and ``.env`` files out of git and out of the images. The exception is the frontend's ``.env`` files, which its
build reads. ``generate()`` and ``regenerate()`` keep the lines you add to them; ``generate()`` puts back a generated line
you deleted. To track a file that one of them leaves out, add a line such as ``!demo.db``. ``besser generate --force``
replaces these files like the others, so use ``besser regenerate`` once you have changed them.

What the app does
-----------------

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

Rules of the model
^^^^^^^^^^^^^^^^^^

Value ranges, required values and OCL constraints are checked on each create and update, and the message is shown in the form.
:doc:`pydantic` says which rules this covers.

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

Multi-agent projects
--------------------

When you generate from the editor, every agent diagram of the project is included, and the class diagram and the GUI
model are the ones that are open in the project.

A project of the web editor can hold several diagrams of each type (see :doc:`../web_editor_backend`). The web app is
generated from the active GUI diagram and the class diagram it refers to. When its screens have an agent component,
every ``AgentDiagram`` of the project is generated, not only the one that the GUI diagram refers to.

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
  port 8765 of that host. A chat without an agent name talks to the first agent.
* **Chats without an agent** — a chat whose agent is on Telegram connects to nothing, whatever
  addresses are set, and says so on the page. So does a chat with a name that no agent of the app
  has, for example because the agent was renamed; in an app with one agent, that chat talks to this
  agent. The generator logs a warning for each such chat, and ``frontend/README.md`` lists them.
* **Local docker-compose** — one service block per agent with port offsets
  (``8765``, ``8766``, ...) and a build-time ``VITE_AGENT_URLS`` argument injected into the
  frontend image. Each agent's Dockerfile rewrites the websocket and Streamlit ``host`` and
  ``port`` in its ``config.yaml`` so the published ports reach it; the ``config.yaml`` in
  the output keeps ``localhost``. Outside Docker, the commands in the app's ``README.md`` start
  each agent on the network, on its own port, and ``npm run dev`` reads the map from
  ``docker-compose.yml``. An agent on Telegram has no port and is not in the map. An agent whose name
  has letters outside ASCII is the service ``agent-<n>``, its place in the list, because Docker
  Compose refuses such a service name.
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

Customization
-------------

- **Backend:** put your own routes and rules in ``backend/extensions.py``: see *Extending the Generated Backend* in :doc:`backend`.
- **Frontend:** put your own pages in ``frontend/src/extensions.tsx``: see :doc:`react`.
- **Both:** :doc:`regenerating` keeps your edits when the model changes.
- **Dashboards on large tables**: Add an endpoint that returns the figures already
  aggregated (``/stats/revenue?year=2025``) and set it as the ``endpoint`` of the
  chart's or metric card's ``DataBinding`` in the GUI model (the *Endpoint* field in
  the editor): the chart then reads it instead of downloading every record of the
  class. See ``DataBinding`` in :doc:`../buml_language/model_types/gui`.

Trace Links
-----------

The generator runs the React, backend and agent generators into its own output directory and merges their traces
under the folder each one wrote to: after ``generate()``, ``generator.traced_files`` holds the React generator's
traces under ``frontend/`` (``frontend/src/pages/<Page>.tsx``, ``frontend/src/App.tsx``), the backend's under
``backend/`` and each agent's under ``agents/<name>/``, so every path is the one of the delivered project. See
:doc:`react`, :doc:`backend` and :doc:`traceable_generator`. The ``docker-compose.yml`` and the Dockerfiles are
file-level only.
