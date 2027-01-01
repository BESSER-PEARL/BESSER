``besser run``
==============

Starts the application an output folder holds, prints the command it runs and the address to open, and stops
it with every process it started. ``--check`` only verifies that it starts and answers, for a coding agent
or a CI job.

.. code-block:: console

   $ besser run backend
   $ /home/ana/venv/bin/python -m uvicorn main_api:app --host 127.0.0.1 --port 8000   (in backend)
   INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
   Started: http://localhost:8000/docs (Ctrl-C stops it)
   ^C
   Stopped the FastAPI backend.

   $ besser run backend --check
   $ /home/ana/venv/bin/python -m uvicorn main_api:app --host 127.0.0.1 --port 8000   (in backend)
   OK: the FastAPI backend answers at http://localhost:8000/docs (3 s)

``besser run [OUTPUT]`` takes an output folder, or the ``NAME`` of an ``[output.NAME]`` table of
``besser.toml``. Without it, the only output of ``besser.toml`` that is an application is run; when there are
several, the error lists them. The generator recorded in ``.besser_generated.json`` says what a folder holds; a
folder without a record is recognised by its files.

.. list-table::
   :header-rows: 1
   :widths: 24 56 20

   * - Output of
     - What runs
     - ``--port``
   * - ``backend``, ``rest_api``
     - ``python -m uvicorn``, reachable from this computer only
     - default 8000
   * - ``django``
     - ``manage.py makemigrations``, ``migrate``, then ``runserver``; generated with ``containerization``,
       Docker Compose. A login is made with ``manage.py createsuperuser``
     - default 8000
   * - ``agent``
     - its script; ``Started`` also names the chat page
     - in ``config.yaml``
   * - ``react``
     - ``npm install`` when packages are missing or ``package.json`` changed, then the Vite dev server
     - default 3000
   * - ``spring``
     - ``spring-boot:run`` with the project's Maven wrapper; needs a JDK
     - default 8080
   * - ``web_app``, ``docker_compose``
     - ``docker compose up --build``, then ``docker compose down``, which keeps the data. Without Docker,
       ``python3 start.py`` in the folder of a web app installs and starts it
     - in the Compose file
   * - ``qiskit``
     - its script, which prints the counts and ends
     - none

The output of any other generator is not an application: exit status 2, and the message says what it is.

Options
-------

``--install``
   Installs the packages a Python application needs in a ``.venv`` inside its output folder, which later runs
   use, and which gets new packages when a later build changes ``requirements.txt``. Node, Java and Docker outputs install
   their own, so it does nothing there. ``besser regenerate`` and
   version control leave that folder alone. Without a ``.venv``, the application runs with the Python that runs
   ``besser``, and a missing package is reported with the commands that install it:

   .. code-block:: console

      $ besser run qiskit --check
      error: the circuit needs the Python module 'qiskit', which /home/ana/venv/bin/python does not have: 'besser run qiskit --install' installs its packages in qiskit/.venv, '/home/ana/venv/bin/python -m pip install qiskit qiskit-aer' in the environment in use

``--check``
   Starts the application, waits until it answers (HTTP below status 500, an agent's websocket, every port of a
   Compose file; a circuit has to run to its end), and stops it. A failure prints the end of the application's
   output.

   ``backend``, ``rest_api`` and ``django`` also have to answer the list of each class (``GET /book/``, or the
   list page of the Django admin), which reads its table. The check gives them an empty SQLite database in a
   temporary folder, whatever ``DATABASE_URL`` or the Django settings name, with the tables of the generated
   models: it neither reads nor leaves a database or a Django migration in the output. So it passes when the
   generated code is right, also when a database you already have is out of date; see
   :ref:`below <run-old-database>`.

   Where Docker is missing or not running, the check of a ``web_app`` starts its ``backend`` and then its ``frontend``
   without it, as ``besser run web_app/backend --check`` does; the frontend is also built, as its Docker image does. The
   containers are not checked then, which a warning says. It needs Node.js and the backend's packages (``--install``).

   .. code-block:: console

      $ besser run --check
      OK without Docker: the FastAPI backend answers at http://localhost:8000/docs (2 s)
      OK without Docker: the React app answers at http://localhost:3000/ (1 s)
      warning: the web app needs Docker, and 'docker' is not on the PATH; so the backend and the frontend were checked without it, each on its own

   With Docker the application runs in a Compose project of its own, whose containers, volumes and built images
   are removed; downloaded base images, what the containers write in other folders mounted from the output, and
   ``external`` volumes stay. A containerized ``django`` runs from a temporary copy, without your database and
   migrations, and with random values for ``POSTGRES_PASSWORD`` and ``DJANGO_SECRET_KEY``. When its Compose file asks
   for them, a start without ``--check`` needs yours, in the environment or in a ``.env`` file beside that file.
   A volume the Compose file gives a ``name`` is the same one in every project: when it exists already, the check is
   refused, because it would remove your data.

   An app with ``accounts`` does not answer the lists without a sign-in. The check then only says that the app started,
   and a warning says how many lists were not read.

   When the usual port is in use, the check takes another one, unless ``--port`` names it.

``--say MESSAGE``
   With ``--check``, to an agent: once it has started, say this message and print the replies. Repeat the option
   for the next messages of the same conversation. A message that gets no reply within 20 seconds is marked
   ``(no reply)``, what the agent logs as an error meanwhile is a warning, and an exception its code raises fails the
   check (exit status 1); whether the replies are the right
   ones is for you to judge. An image, a file or speech is only named.

   .. code-block:: console

      $ besser run --check --say "When are you open?" --say "Tell me a joke"
      OK: the agent answers at ws://localhost:8765 (14 s)
      > When are you open?
      We are open from 9:00 to 18:00.
      > Tell me a joke
      Sorry, I did not understand that.

``--chat``
   Talk to an agent in the terminal. The agent starts as without the option, and its log stops once it answers
   (``-v`` keeps it; a crash prints the end of it). ``/quit``, Ctrl-D or Ctrl-C ends the conversation and the
   agent.

   .. code-block:: console

      $ besser run agent --chat
      Started: ws://localhost:8765, chat page http://localhost:5000 (/quit, Ctrl-D or Ctrl-C stop it)
      > What can you do?
      I can help with:
      Choose one, and type it:
        - When are you open?
        - How much is a ticket?
      > When are you open?
      We are open from 9:00 to 18:00.
      > /quit
      Stopped the agent.

   A reply is printed when it comes, also while you type the next message. HTML is shown as text; an image, a
   file or speech is only named, and the chat page shows it. Lines from a pipe or a file are said one after the
   other, each after the replies to the one before (up to 60 seconds). For a script or a coding agent there is
   ``--check --say``, which ``--json`` works with.

``--timeout SECONDS``
   How long ``--check`` waits: 120 by default, 300 for an agent, 900 with Docker or Maven, which download and
   build first. What runs before the start (``--install``, ``npm install``, the migrations) is not counted.

``--port N``
   The port to listen on, where the table above has a default. A port in use is an error that names it (a check
   without this option takes a free one).

``-c FILE``, ``--config FILE``
   The configuration file, ``besser.toml`` by default.

Everything the application prints goes to standard error; standard output carries the result. Ctrl-C, a
termination signal and a closed terminal stop the application the same way. On Linux and macOS it is also stopped,
and its containers removed, when ``besser`` itself is killed.

Exit status: 0, it was stopped or the check passed; 1, it failed, or did not start in time; 2, it could not be
started (a missing package or tool, a port in use, an output that is not an application).

With ``--json``, the keys are ``output_dir``, ``app``, ``run`` (the command), ``cwd``, ``address``,
``other_addresses``, ``check``, ``answered``, ``output_tail`` (the end of the output, after a failure) and, with
``--say``, ``conversation`` (each message with its replies).

.. _run-old-database:

After a model change
--------------------

``besser run`` starts on the database of the earlier runs:

- ``backend``: the application changes the tables when it starts and keeps the rows. When they do not fit the model,
  as after a rename by hand, it stops with exit status 1 and says what to do: :doc:`migrate` changes an SQLite database and
  keeps its rows. Without the ``alembic`` package it can start on tables it did not change, and requests on a class that
  changed can answer 500. A warning names the file then:

  .. code-block:: text

     warning: backend/data/Library.db was made from an earlier version of the model, so requests can fail (500): stop the application, then 'besser migrate' keeps the rows, or delete that file to start with an empty database (its data is lost)

- ``web_app``: the same, for its backend. With Docker the database is in a volume, which ``besser migrate`` does not
  reach: the error has the commands of :ref:`migrate-docker`, which keep the rows.
- ``django``: ``makemigrations`` migrates most changes. A new column without a value for the existing rows (a new
  or a renamed attribute) stops the run with exit status 1; the error names ``db.sqlite3`` and the migrations to
  delete, and the ``makemigrations`` command that asks for the value, to keep the data.

.. warning::

   The generated code, and the code you added to it, is executed with your permissions. An agent's
   ``config.yaml`` holds its keys: ``besser run`` reads the ports in it and never prints it.
