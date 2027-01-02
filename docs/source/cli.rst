Command-line interface
======================

``pip install besser`` installs the ``besser`` command. It validates and
summarises B-UML models, runs the :doc:`code generators <generators>`, brings
generated code up to a changed model without losing hand edits, converts model
files, draws them, starts what was generated and puts it on GitHub, without
writing a Python script for each step. ``python -m besser`` runs the same command.

From nothing to a running API:

.. code-block:: console

   $ pip install besser
   $ besser init shop && cd shop              # a starter model of a library, to change
   $ besser model add-attribute Book "isbn:str(13)" --unique
   $ besser apply                             # check the model, generate the code
   $ besser run --install                     # install what it needs in .venv, start it

``run`` prints the address; ``/docs`` there lists the routes, and Ctrl-C stops it. After the
next change of the model, ``besser apply`` updates the code and keeps what you wrote in it, and
``besser migrate`` updates the database and keeps its rows. ``besser init shop --kind gui``
starts with web pages too, ``--kind agent`` with a chatbot. With ``pip install pytest fastapi httpx``
before ``init``, ``apply`` also runs tests of the API it generated.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it does
   * - ``besser init [folder]``
     - Sets a project up for a coding agent: a starter model, a ``besser.toml``,
       the agent guide (``AGENTS.md``, ``CLAUDE.md``) and ``.ignore`` rules.
   * - ``besser new <file> [--kind KIND]``
     - Writes a starter model to edit, of any model kind (``--list`` names them),
       and, in a project, the agent guide beside it.
   * - ``besser guide [topic]``
     - Prints the rules a coding agent follows in a BESSER project, or the rest on one topic.
   * - ``besser schema [topic]``
     - Describes the formats: the B-UML classes of a model kind, the editor
       project JSON Schema, the ``--json`` output, ``besser.toml``.
   * - ``besser validate [model|dir]...``
     - Runs ``validate()`` on every model in each file or directory;
       ``--ocl`` checks the OCL constraints too.
   * - ``besser info [model] [--class X]``
     - Summarises the models of a file (default: the one ``besser.toml`` names) and names the generators that read it;
       ``--class`` describes one class in full.
   * - ``besser model <operation> ...``
     - Changes a model of a ``.py`` file in place, of any kind: classes and
       screens, an :ref:`agent <cli-model-agent>`, a :doc:`state machine
       <cli/state_machine>`, :doc:`the other kinds <cli/model_elements>`.
       Comments and layout are kept.
   * - ``besser view <model> [-o <file>]``
     - Draws a model (``.html``, ``.mmd``, ``.svg``): :doc:`cli/view`.
   * - ``besser open <model>``
     - Opens a model in the web editor: :doc:`cli/view`.
   * - ``besser generators``
     - Lists the generators, the models each reads and its options.
   * - ``besser generate <generator> <model> -o <dir>``
     - Runs one generator into an empty directory, prints the files it wrote
       and records them for ``regenerate``. ``--keep-edits`` is ``regenerate``.
   * - ``besser regenerate <generator> <model> -o <dir>``
     - Brings generated code up to the model and keeps the edits made in it.
   * - ``besser build [output]...``
     - Generates every output listed in ``besser.toml``: ``generate`` the first
       time, ``regenerate`` afterwards.
   * - ``besser plan [output]...``
     - Shows the files, routes and packages ``build`` would make, and why.
   * - ``besser apply``
     - ``build``, then the ``test`` command of ``besser.toml``: the one command
       to run after a model change.
   * - ``besser convert <in> -o <out>``
     - Converts a B-UML ``.py`` file to an editor JSON project, or back, imports
       :doc:`PlantUML <cli/plantuml>`, draw.io, CSV, RDF/OWL, SDMX and Python code as
       models, and writes PlantUML and RDF.
   * - ``besser run [output]``
     - Starts what was generated; with ``--check`` only verifies that it starts
       and answers, with ``--chat`` lets you talk to an agent: :doc:`cli/run`.
   * - ``besser migrate [output]``
     - Changes the SQLite database of a generated backend to the changed model
       and keeps its rows (``besser[migrate]``): :doc:`cli/migrate`.
   * - ``besser component add <name>``
     - Adds a component of the library to a generated frontend, for code of your
       own; ``remove-unused`` lists the files nothing uses: :ref:`react-components`.
   * - ``besser push <owner/repo>``
     - Puts the project on GitHub, laid out as the web editor does:
       :doc:`cli/push`.
   * - ``besser spec-driven run``
     - Builds an app from a specification with a language model and your own
       key: :doc:`cli/spec_driven`.
   * - ``besser completion bash|zsh|fish``
     - Prints a shell completion script.
   * - ``besser mcp``
     - Serves the commands as tools of an MCP server on standard input and
       output, for an AI agent (``besser[mcp]``).
   * - ``besser --version``
     - Prints the installed BESSER version.

``generate``, ``regenerate``, ``build``, ``convert`` and ``push`` take ``--dry-run``: they
print the files they would write, change or send, and do nothing else. ``migrate --dry-run``
prints what it would change in the database.

These have a page of their own:

.. toctree::
   :maxdepth: 1

   cli/install
   cli/view
   cli/run
   cli/migrate
   cli/state_machine
   cli/model_elements
   cli/plantuml
   cli/push
   cli/spec_driven
   cli/image_import

Every command takes these options, before or after the command name:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - Effect
   * - ``--json``
     - :ref:`Machine-readable output <cli-json>`: one JSON object on standard output.
   * - ``-q``, ``--quiet``
     - Drops the diagnostics: notes, warnings, BESSER's log warnings and
       whatever a model file or a generator prints, and the report of a command
       that checks or writes files (``validate``, ``generate``, ``regenerate``,
       ``convert``, ``new``). Errors are still printed, and so is the output of
       a command whose output is the result: ``completion`` (so
       ``eval "$(besser completion bash -q)"`` works), ``generators``,
       ``guide``, ``info``, ``schema``, ``open``, ``view`` without ``-o``,
       ``new --list`` and ``--version``. A ``validate --strict`` run that fails on
       warnings alone prints ``error: N warnings (--strict)`` and the warnings.
       With ``--json`` the JSON object is still printed, whole.
   * - ``-v``, ``--verbose``
     - Prints the whole report even when standard output is not a terminal
       (see below), and the Python traceback of a model file that does not
       load, or of a generator that fails, on standard error, before the
       one-line error.

.. _cli-terse:

When standard output is not a terminal (a coding agent, a script, a CI log),
the output is **terse**: a command that writes or checks files prints a
one-line summary instead of its report, then its warnings and errors, and no
notes; what a model file or a generator prints is dropped. A failure keeps its
report (``validate`` lists every error with its file and line), and the output
of ``info``, ``plan``, ``generators``, ``schema`` and ``guide`` is printed too, since it
is what was asked for; ``info`` and ``plan`` say what several of their lines share once (``-v`` prints every line). ``BESSER_OUTPUT=full`` prints the whole report anyway,
``BESSER_OUTPUT=terse`` the summary on a terminal too; ``--json`` is always
complete.

.. code-block:: console

   $ besser build | cat
   OK: 1 output, 0 failed: [backend] Generated 16 files in backend with the 'backend' generator

What a pipe or a file receives, and what is read from one, is UTF-8 with ``\n`` line
ends on every system, Windows included.

.. _cli-model-files:

Model files
-----------

A ``<model>`` is one of:

* a **B-UML Python file** (``.py``), such as the one written in
  :doc:`start/first-model` or exported as B-UML by the editor;
* an **editor JSON export** (``.json``): a project, or a single diagram;
* ``-``, to read either of them from **standard input**
  (``cat model.py | besser validate -``). The content says which it is: an
  editor export is a JSON object, anything else is run as a B-UML script.
  Messages name it ``<stdin>``.

.. warning::

   A ``.py`` model is Python code. A command that loads it, such as
   ``validate`` or ``info``, **executes** it, with your permissions, to read
   the models it defines. Only pass files you trust, as you would with
   ``python model.py``. The same holds for a script given on standard input:
   do not pipe a download you have not read into ``besser validate -``.

   ``besser.toml`` can name more files that are executed, the
   :ref:`project's own generators <cli-own-generator>` included, so only run
   ``besser`` in a project you trust. For example, ``besser model`` and
   ``info --class`` also import the one that ``besser.toml`` gives the ``.py``
   model they load. Without ``-f``, ``besser model`` loads the ``model.py`` of
   the folder unless ``besser.toml`` has a top-level ``model``, and
   ``besser init`` does when there is no ``besser.toml``.
   ``besser validate`` loads the ``.py`` files it finds in a
   directory only with ``--exec-py``. A model file's
   ``if __name__ == "__main__":`` block does not run, and its directory is not
   added to the import path, so it imports installed packages only (set
   ``PYTHONPATH`` yourself to import your own modules). Everything else at the
   top level of the file does run: a script that calls a generator there
   generates when it is loaded.

   A ``.json`` model is parsed as data and never executed.

``info``, ``generate``, ``regenerate`` and ``convert`` take one model file; a
directory given in its place is exit status 2, and the error says that
``besser validate`` is the command that takes a directory.

From a ``.py`` file, the command takes the models of the ``Project`` the file
defines. Without a ``Project``, it takes every model bound to a top-level name
(``DomainModel``, ``ObjectModel``, ``GUIModel``, ``Agent``, ``StateMachine``,
``QuantumCircuit``, ``NN``, ``BPMNModel`` and the deployment, component,
knowledge-graph and feature models).

A plain install reads both formats. Only ``validate --ocl`` needs a package more
(``besser[ocl]``); see :doc:`cli/install`. Reading a file sends nothing anywhere:
the texts of an agent whose configuration names a language stay as they were
written, with a warning. The web editor translates them when it generates the
agent.

.. _cli-several-diagrams:

Several models of a kind
~~~~~~~~~~~~~~~~~~~~~~~~

A generator reads one model of each kind it needs. When the file holds several
of a kind, ``--use NAME`` names the one to read, by the name ``besser info``
lists it under or by the model's own name (an editor diagram's model is named
after its title).

Without ``--use``, an editor project picks for you: the editor stores which
diagram of each type is open (``currentDiagramIndices``), and the command reads
that diagram's model and says so in a note (``notes`` and ``used`` in the JSON
output). ``besser info`` marks that model ``(current in the editor)``
(``"current": true`` in its JSON):

.. code-block:: console

   $ besser generate python project.json -o out
   note: project.json holds 2 domain models (Library, Shop); using Shop, the project's current ClassDiagram (--use NAME picks another)
   $ besser generate python project.json -o out --use Library

A ``.py`` file, or a project that stores no current diagram for that type, has
no such default: the command lists the models and asks for ``--use``. So does a
project whose current diagram is out of range or empty, or one with two diagrams
of a type that share an id (the converter then makes one model of both, so the
models cannot be told apart by diagram), and the error says why. ``besser info``
says the same in a note whenever a file holds several models of a kind and the
project names no current one, so it shows beforehand what ``generate`` will ask:

.. code-block:: console

   $ besser info project.json
   note: project.json holds 2 domain models and names no current one: its currentDiagramIndices has no ClassDiagram entry; generators need --use NAME

When ``--use NAME`` names several models (two diagrams with the same title),
the project's current diagram decides if it is one of them, and a note names
the diagram read. Otherwise the name is ambiguous: the error lists the diagrams
by type, index and id, and the way out is to give them different titles in the
editor.

``besser new``
--------------

.. code-block:: console

   $ besser new model.py
   Wrote a starter domain model to model.py. Next:
     besser validate model.py
     besser info model.py
     besser generate python model.py -o out
     besser schema domain          the classes to write it with

Writes a small, commented model that validates without warnings, to edit into
your own. Without ``--kind`` it is a domain model (a library, its books and
their authors) that every generator reading a domain model runs on.
``--kind`` picks another kind of model, and ``--list`` names them:

.. code-block:: console

   $ besser new --list
   Kinds (besser new FILE --kind KIND; FILE is a .py file, or a .json file for the editor):
     domain          a class diagram: a library, its books and their authors
     object          an object diagram: instances of a small domain model
     state_machine   a state machine: the life of an order
     agent           a conversational agent: intents, states and replies
     gui             a GUI model over a domain model: screens that list its classes
     nn              a neural network: a small image classifier
     quantum         a quantum circuit: a Bell state
     bpmn            a BPMN process: check an order, then ship or reject it
     deployment      a cloud deployment: a containerized application on a cluster
     uml_deployment  a UML deployment diagram: where an application's parts run
     component       a UML component diagram: components and their interfaces
     kg              a knowledge graph: classes, individuals and the edges between them
     feature         a feature model: the features of a product line
     project         a project: several models in one file
   $ besser new machine.py --kind state_machine

A starter that needs another model holds it too: the ``object`` and ``gui``
starters define the domain model they refer to. Each one names, in its header,
a generator that runs on it when one reads its kind.

A ``.py`` file is a B-UML script, the format to write and edit. A ``.json``
file is the same starter as an editor project (``besser new model.json --kind
bpmn``), written as ``besser convert`` writes one, so the same kind and file
name always give the same bytes. The editor
has no diagram for the ``deployment`` and ``feature`` kinds, which are ``.py``
only. An existing file is kept unless you pass ``--force``.

In a folder with a ``besser.toml`` (a project ``besser init`` set up), ``new``
also writes, beside the model, what a :ref:`coding agent <cli-agents>` needs:
the guide ``besser guide`` prints, as a block of ``AGENTS.md``; a ``CLAUDE.md``
that imports it (``@AGENTS.md``); and a block of ``.ignore`` that keeps the
generated folders of ``besser.toml`` out of searches. Elsewhere it writes the
model alone and a note says why: the guide sends the agent to ``besser apply``
and ``besser model``, which read ``besser.toml``. What people wrote in those
files is kept, and so are their line endings: each block sits between markers and
is replaced in place (a guide you edited is not), and a file already up to date is not rewritten. A block
whose end marker is missing is left as it is, with a warning naming the marker to
put back. ``--no-agent-files`` writes the model
alone.

The guide's block sits between ``<!-- besser-guide:begin -->`` and
``<!-- besser-guide:end -->``. A repository the editor's Spec-Driven Agent
pushes to also gets one line of its own in ``AGENTS.md``, between
``<!-- besser:begin -->`` and ``<!-- besser:end -->``: a pointer to the run
records in ``.besser/`` (see :ref:`web-editor-github-coming-back`). The two
blocks have different markers, so each writer replaces only its own and neither
repeats the other.

.. _cli-init:

``besser init``
---------------

.. code-block:: console

   $ besser init shop
   Set up shop: wrote shop/model.py, shop/besser.toml, shop/conftest.py, shop/AGENTS.md, shop/CLAUDE.md, shop/.ignore.
   Next: edit model.py, then run 'besser apply' (validate, build, test).

Sets a folder (default: the current one) up as a project a coding agent can
work in: the starter model of ``--kind`` as ``model.py``, a ``besser.toml``
that builds it (a ``backend`` API into ``backend/`` for a class diagram, the
generator ``new`` suggests for another kind), and the agent files ``new``
writes. When that output is a ``backend`` or a ``web_app``, it generates its
API tests (the ``tests`` option, see :doc:`generators/backend`),
``test = "python -m pytest -q"`` runs them, and a ``conftest.py`` in the folder
gives every test of the project, such as yours in ``tests/``, the generated
``client`` fixture (``from backend.tests.conftest import client``; before the
first build a test that takes it fails with a line that says to run ``besser
apply``, and the project's other tests run). That ``conftest.py`` follows the
``besser.toml`` in place, and a build points it at an output that got another
folder. A kept ``besser.toml`` whose outputs do not generate their tests
gets none, and a note says which option turns them on. So the
first ``besser apply`` reports the generated tests passing:

.. code-block:: console

   $ besser apply
   OK: 1 output, 0 failed: [backend] Generated 16 files in backend with the 'backend' generator; tests: 3 passed in 2.20s

In a project that has a ``backend/`` folder of its own (files BESSER did not
generate), the output goes to ``generated/backend`` instead, and the report says
so; the same for the folder of another kind's generator.

When the interpreter running ``besser`` lacks ``pytest``, ``fastapi`` or
``httpx``, the ``test`` line is written commented out and the report says what
to install, so that a first ``besser apply`` does not fail on an import the
user did not choose. A ``model.py``, ``besser.toml`` or ``conftest.py``
that exists is kept, and a note says so. The ``besser.toml`` written beside a
``model.py`` that exists builds what that file holds (it is loaded, so executed):
an agent gets the ``agent`` generator, a class diagram with a GUI ``web_app``; a
``--kind`` it does not hold is refused, except ``--kind gui`` on a class diagram:
``besser model add-screen`` then adds the pages. A kind no generator reads gets
neither a ``besser.toml`` nor the agent files, which describe the
``besser apply`` loop; a note says so. For a class diagram ``besser.toml`` reads:

.. code-block:: toml

   model = "model.py"
   test = "python -m pytest -q"   # what 'besser apply' runs after the build

   [output.backend]
   generator = "backend"
   dir = "backend"
   options = { tests = true, uniform_responses = true, extra_routes = "none" }

The ``web_app`` output of ``--kind gui`` has them too, with ``extra_routes = "auto"``: the routes for several records at once,
for a page of a list and for the links of a record are only there when a page uses them, and a backend alone has none
(see :ref:`backend-lean`). ``uniform_responses`` makes
``POST /x/`` and ``PUT /x/{x_id}/`` of the generated API answer what
``GET /x/{x_id}/`` answers, for every class; it is off by default, for apps
generated before it (see :ref:`backend-response-shapes`). A web app also gets a ``docker_name`` made of the name of
the project's folder and a short code, so that two projects do not share their records in Docker (see
:doc:`generators/full_web_app`). ``.ignore`` then reads:

.. code-block:: text

   # besser:begin
   # Generated by BESSER (besser.toml): a black box, see AGENTS.md.
   /backend/*
   !/backend/extensions.py
   !/backend/old_records.py
   **/.besser_generated.json
   # besser:end

ripgrep reads ``.ignore``, and so do the tools that run it (Claude Code's Grep
tool), ``fd`` and ``ag``; git does not, so generated code can still be committed. The
hand-written ``extensions.py`` and ``old_records.py`` are not ignored. ``besser build`` keeps the block
in step with the outputs of ``besser.toml``; an ``.ignore`` without the block
is left alone.

The example in ``model.py`` is there to learn from. ``--empty`` leaves it out, for the ``domain`` and ``gui`` kinds:

.. code-block:: console

   $ besser init shop --kind gui --empty

``model.py`` then has no class and no page, and ``besser model`` fills it. It builds as it is.

``besser guide``
----------------

.. code-block:: console

   $ besser guide          # the guide
   $ besser guide pages    # the rest on one topic
   $ besser guide code tests    # on several

Prints the guide ``new`` and ``init`` write to ``AGENTS.md`` in the current folder: the
:ref:`defaults for coding agents <cli-agents>`, one ``besser model batch`` to change the model with, ``besser apply``,
where hand-written code goes, and the list of topics. An agent pays for the guide in every request, so it is about
2.4 KB, 3 KB with pages. What it leaves out is one command away, ``besser guide TOPIC``:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Topic
     - What it has
   * - ``model``
     - Every operation of ``besser model`` on classes, as lines to copy: inheritance, association classes, methods,
       constraints, changes in place, renames.
   * - ``pages``
     - Tables, columns, the menu, cards, charts, links and titles, pages of some records or of one, buttons that change
       a record, and lists as CSV or as a summary.
   * - ``ui``
     - The frontend's ``src/extensions.tsx`` (see :doc:`generators/react`), the generated API client, and
       ``besser component``.
   * - ``code``
     - An ``extensions.py`` with a route, a rule and the imports it needs.
   * - ``api``
     - What the ``backend`` generator's API takes and answers.
   * - ``tests``
     - The ``client`` fixture; without ``tests = true``, a ``tests/conftest.py`` to write with it.
   * - ``run``
     - ``besser run``, and old records after a change of the model.
   * - ``settings``
     - ``besser plan`` and the options of an output.
   * - ``agent``
     - Every change to a conversational agent.

The guide and the topics follow ``besser.toml``:

* they name the project's files for hand-written code by their paths (``web_app/backend/extensions.py``), when the
  project has one such file;
* the guide has pages in its example, and lists ``pages`` and ``ui``, only when an output has them;
* ``tests`` and ``api`` say what holds with the output's ``tests`` and ``uniform_responses`` options;
* a project without a web application (a neural network, a quantum circuit, a process, a deployment, Python classes,
  ...) gets a guide of under 1 KB for its kind of model instead, and a conversational agent one of its own.

``besser build`` (and so ``apply``) keeps the guide in ``AGENTS.md`` in step with ``besser.toml``, as it keeps
``.ignore``; an ``AGENTS.md`` without the guide's block is left alone. A guide you edited is kept: the block holds a
digest of what BESSER wrote, and when BESSER's guide becomes another one, a warning says how to get it. A block without
a digest, from an earlier build of the command, is kept the same way. ``build`` and ``apply`` print that warning once
(until the file or BESSER changes; ``-v`` and ``--json`` always have it, and so does ``init``). A build that does not run one of the
:ref:`project's own generators <cli-own-generator>` leaves the guide as it is and warns.
``--json`` puts the text in ``guide``, and the topic in ``topic``.

``besser schema``
-----------------

Prints what a model is written with, so that nobody has to guess a class or an
argument name. Without a topic it lists the topics:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Topic
     - What it prints
   * - a model kind (``domain``, ``state_machine``, ...)
     - The package to import from, the classes it defines with their
       constructor arguments, types and defaults, the values it exports
       (``StringType``, ...), the editor diagram of the kind and the generators
       that read it. It is read from the metamodel when the command runs, so
       it is the API of the BESSER that is installed.
   * - ``project``
     - The ``Project`` class of a ``.py`` file and the JSON Schema of an editor
       project file, from the model the editor backend validates it with. The
       schema fixes the project's own keys; what a diagram's ``model`` holds
       is free-form there, and ``besser new model.json --kind KIND`` writes
       an example of each.
   * - ``result``
     - The JSON Schema of the object every command prints with ``--json``
       (see :ref:`cli-json`).
   * - ``config``
     - An example ``besser.toml`` (see :ref:`besser build <cli-build>`).
   * - ``operations``
     - The operations of :ref:`besser model <cli-model>` with their arguments.

.. code-block:: console

   $ besser schema state_machine
   state_machine: a StateMachine, from besser.BUML.metamodel.state_machine
     A state machine model.
     a starter to edit: besser new model.py --kind state_machine
     in editor JSON: a StateMachineDiagram of the project ('besser schema project'); besser new model.json --kind state_machine writes one
     generators that read it: none

   Classes (from besser.BUML.metamodel.state_machine import ...), with their constructor arguments:
     ...
     State(sm: StateMachine, name: str, initial: bool = False, final: bool = False)
         A state of a state machine.
     StateMachine(name: str)
         A state machine model.
     Session()
         A user session in a state machine execution.

With ``--json``, a kind's ``description`` gives each class's ``name``,
``signature``, ``doc``, ``bases``, ``abstract`` and ``parameters`` (``name``,
``required``, ``type`` and, for an optional one, ``default``).

``besser validate``
-------------------

.. code-block:: console

   $ besser validate library.py
   library.py: 1 model
     library_model (DomainModel): ok
   OK: 0 errors, 0 warnings

Each model is checked with its own ``validate()`` method (see
:doc:`buml_language/model_types/structural` for the rules of a domain model).
Errors and warnings are listed under the model they belong to:

.. code-block:: console

   $ besser validate broken.py
   broken.py: 1 model
     broken_model (DomainModel): 1 error, 0 warnings
       error: Attribute 'title' of class 'Book' has type 'Text', which is not in the domain model 'Broken'. ...
   FAILED: 1 error, 0 warnings

Without a name, the model files ``besser.toml`` names are checked, and the last line says which. Exit status 2
reports a model file that is missing or cannot be loaded, and a ``besser.toml`` that cannot be read or has an
unknown or missing key, a value of the wrong type or one ``dir`` for two outputs. Not every mistake is reported
here: ``besser build`` finds others, for example a misspelled generator or an unknown or wrong option.

.. code-block:: console

   $ besser validate | cat
   OK: 0 errors, 0 warnings; from besser.toml: model.py, shop.py

Warnings do not fail the command. Pass ``--strict`` to exit with status 1 on
warnings too.

A GUI model also gets a warning for what generates and then looks broken, here and from ``besser apply``: a metric card
that shows the placeholder ``Metric Title``, a table without columns, and a ``route_path`` the browser does not find
(without a ``/`` in front, or with ``?``, ``#``, ``*``, ``\`` or ``%20`` in it; upper and lower case are the same to it).

A file that cannot be loaded (it is missing, raises while it runs, or holds no
model) is reported with exit status 2, with the line of the file that raised:

.. code-block:: console

   $ besser validate crash.py
   error: crash.py: line 2: ZeroDivisionError: division by zero

When the file is a B-UML script, the same line says how to go on: repair that line, or start with
``besser init --empty``, and let ``besser model`` make the changes.

In a run of several files it is listed in its place among them
(``crash.py: does not load: line 2: ZeroDivisionError: division by zero``), and
the others are still validated.

The errors of an editor project itself, such as a diagram that references a
diagram the project does not hold, are listed under the file and fail the run
like a model's errors. (``besser info`` shows them as warnings: it summarises,
and does not fail on what ``validate`` checks.)

Several files are checked in one run, and a directory is searched for model
files, recursively and in sorted order:

.. code-block:: console

   $ besser validate models
   models/library.json: 1 model
     Library (DomainModel): ok
   models/nested/book.json: 1 model
     Library (DomainModel): ok
   skipped: models/package.json: not an editor export (no 'diagrams' or 'model' object)
   skipped: models/shop.py: a .py model is executed when loaded
   OK: 0 errors, 0 warnings
   note: 1 .py file skipped; pass --exec-py to load the .py files found in a directory

What a directory search checks:

* Its ``.json`` files that are editor exports. Other JSON files
  (``package.json``, ``tsconfig.json``) are skipped as not a model.
* Its ``.py`` files only with ``--exec-py``, since loading a ``.py`` model
  executes it. Without the flag they are listed as skipped and not run.
* A file found that loads and holds no model (a helper ``.py`` file, a project
  whose diagrams are all empty) is skipped.
* Not hidden directories (``.git``, ``.venv``, ...) nor ``venv``, ``env``,
  ``node_modules``, ``__pycache__`` and ``site-packages``, which hold
  third-party files.
* Not what a symbolic link leads to outside the directory. A link to a file
  inside it counts (once, with the file); a linked directory is not entered,
  and a link to nothing, or a link loop, is skipped.

A file you name on the command line is checked as named, whether it comes
before or after a directory that holds it: a ``.py`` file is loaded without
``--exec-py``, and a file that is not a model, or holds none, is an error, not
skipped. A file reached twice (named, and found in a directory, or in a
directory named twice) is checked, or listed as skipped, once.

A run with nothing to check, such as an empty directory, exits with status 2
and says what was looked for:

.. code-block:: console

   $ besser validate emptydir
   error: nothing to validate: no editor .json export found in emptydir (.py models in a directory are loaded with --exec-py)

The exit status is that of the worst file: 2 when one does not load (the
others are still validated), else 1 when one has errors (or warnings, with
``--strict``). With several files, or a directory, each message of ``errors``
and ``warnings`` starts with the file it is about. With ``--json``, the
command adds:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Value
   * - ``model_files``
     - The files checked, directories expanded (the skipped ones are not in it).
   * - ``models``
     - Per model of every file: ``file``, ``name``, ``kind``, ``type``,
       ``validated``, ``errors`` and ``warnings``.
   * - ``results``
     - Per file checked: ``file``, ``ok``, ``exit_code``, ``errors``,
       ``warnings`` (each starting with the model's name) and its ``models``.
       A file that does not load has exit code 2, its load error and no models.
   * - ``skipped``
     - Per file found and not checked: ``file`` and ``reason``.
   * - ``diagnostics``
     - Every error and warning of the run with where it is: ``severity``
       (``error`` or ``warning``), ``file``, ``model`` (absent for a file that
       does not load and for a project's own errors), ``message`` and, when it
       is known, ``line``.

``line`` is the line of a ``.py`` model file to edit: the line a file fails
at when it does not load, and otherwise the line where the element a message
names is defined (its ``name="..."`` argument), when exactly one line defines
it. The text report ends such a message with ``(model.py, line 39)``. An
editor JSON file has no lines: its messages name the element.

.. _cli-ocl:

OCL constraints
~~~~~~~~~~~~~~~

Every validation, with or without ``--ocl``, parses each OCL invariant of a
domain model against the model, as the editor's converter does: a name the
constraint navigates must be an attribute or association end of the class it
is navigated from. An invariant that does not parse is an error of the domain
model, so ``build``, ``apply`` and ``besser model`` refuse it too: the
generators read the constraints, and the backend generated from one that names
nothing does not start. Nothing is evaluated, and no optional package is
needed:

.. code-block:: console

   $ besser validate model.py
   model.py: 1 model
     library_model (DomainModel): 1 error, 0 warnings
       error: OCL constraint 'heavy' on Book does not parse: Property 'weight' not found in context 'Book' (model.py, line 53)
   FAILED: 1 error, 0 warnings

``--ocl`` also checks the OCL constraints of the domain models, as the editor's
validation does: every constraint (invariants, pre- and postconditions) is
parsed, and the invariants are evaluated on each object model of the same file
that instantiates the domain model (when no domain model of the file matches
its objects' classes, on the file's only domain model). A constraint that does
not parse is an error of the domain model, and so is one the editor JSON
converter dropped because it does not parse; an invariant an object model
violates is an error of the object model. They start with ``OCL constraint``
and the constraint:

.. code-block:: console

   $ besser validate books.py --ocl
   books.py: 2 models
     book_model (DomainModel): 1 error, 0 warnings
       error: OCL constraint 'broken' on Book does not parse: line 1, column 37: Expression ends unexpectedly — the operand on the right is missing. (books.py, line 12)
     shelf (ObjectModel): 1 error, 0 warnings
       error: OCL constraint [Book inv positive_pages]: 'context Book inv positive_pages: self.pages > 0' - Constraint violation: Evaluates to False
   FAILED: 2 errors, 0 warnings
   note: OCL: 2 constraints checked, invariants evaluated on 1 object model

The note counts the constraints checked, those that do not parse included, over
every file of the run. An invariant the evaluator cannot handle yet is reported
as a warning on the object model, not as a violation.

The :ref:`value range <buml-property-value-range>` of an attribute counts as a
constraint: a value outside it is an error of the object model, named
``<Class>_<attribute>_range``:

.. code-block:: console

   $ besser validate people.py --ocl
   people.py: 2 models
     people_model (DomainModel): ok
     people (ObjectModel): 1 error, 0 warnings
       error: OCL constraint [Person inv Person_age_range]: 'context Person inv Person_age_range: self.age >= 0 and self.age <= 130' - Constraint violation: age must be between 0 and 130. (bob: 200)
   FAILED: 1 error, 0 warnings
   note: OCL: 1 constraint checked, invariants evaluated on 1 object model

The evaluator writes each constraint, with the object model's values in it, as
a Python expression. It is computed only when it holds nothing but literals,
lists and operators; for any other, a warning says that the invariant was not
evaluated. The invariants are evaluated:

* on the object models of a ``.py`` model;
* on those of an editor ``.json`` export only with ``--exec-py``. Without it,
  the constraints are still parsed, and the note says that the invariants were
  not evaluated:

.. code-block:: console

   $ besser validate books.json --ocl
   books.json: 2 models
     Class_Diagram (DomainModel): ok
     Object_Diagram (ObjectModel): ok
   OK: 0 errors, 0 warnings
   note: OCL: 1 constraint checked; invariants not evaluated on 1 object model of editor JSON: the OCL evaluator runs Python built from the models' values; pass --exec-py to evaluate them

Value ranges are compared as numbers, without the evaluator, so they are
checked on the object models of an editor ``.json`` export without ``--exec-py``
too.

The check needs the B-OCL evaluator (``pip install "besser[ocl]"``). When it is
missing the constraints are not checked, and a warning says what to install: the
run does not fail, except with ``--strict``.

The check is opt-in, since it needs that optional package.

``besser info``
---------------

In a project, ``besser info`` needs no file name: it reads the model that ``besser.toml`` names, and lists the routes that
its options give the app.

.. code-block:: console

   $ besser info library.py
   library.py: 1 model
     library_model (DomainModel 'LibraryModel'): 2 classes, 1 association, 1 constraint
       class Library: name:str
       class Book: title:str, pages:int, isbn:str?='none'
       association holds: library:Library[1] books:Book[*]
       constraint pages_positive on Book: self.pages > 0
       backend routes per class X: POST|GET /x/, GET|PUT|DELETE /x/{x_id}/, POST|DELETE /x/bulk/, GET /x/count/, GET /x/paginated/, GET /x/search/
       Library routes: POST|GET /library/, GET|PUT|DELETE /library/{library_id}/, POST|DELETE /library/bulk/, GET /library/count/, GET /library/paginated/, GET /library/search/, GET /library/{library_id}/books/
   Generators that read this model: python, java, pydantic, test_case, django, spring, backend, sqlalchemy, sql, supabase, jsonschema, rdf, rest_api

Each model is listed under the name the other commands call it (the variable
it is bound to in a ``.py`` file, the diagram's title in an editor export),
with its class and, in quotes, its own name when that differs. Then come the
counts of what it holds (classes, objects, screens, states, ...) and, for a
domain model, its classes with their attributes (``name:type``, ``?`` marks
an optional one, ``[*]`` one of several values, ``=value`` its default), methods and parents, its
enumerations, its associations (each end as ``role:Class[multiplicity]``) and
its constraints (the OCL after ``context X inv name:``), in the order they were
defined, then the routes the ``backend`` generator writes for a plain class,
a ``X routes:`` line for each class whose routes differ (an association class
is addressed by the ids of its two ends and has no bulk routes, an abstract
class has no routes that create, a read-only class has none that change or
delete records, a class without an attribute to search by has no
``/search/``, a class with a to-many end, unless it is read-only, has the
relationship routes under
``/x/{x_id}/<end>/``: the records at that end and, for a many-to-many end,
adding and removing a link), the routes of each method, and a ``backend
passwords:`` line when the model has a password attribute: ``POST`` sets it, no
answer carries it and ``PUT`` leaves it as it is (see :doc:`generators/backend`).
Where ``besser.toml`` limits the ``http_methods`` of the backend it generates from
the file, the routes it then does not write are left out.
An attribute to search by is an own or inherited ``str``, ``int``, ``float`` or
``bool`` one; not a derived one, a ``str`` one whose name marks a secret (``password``,
``apiToken``) or one with the name of an association end the class navigates.
Attributes and ends are written as :ref:`besser model
<cli-model>` takes them. The last line names the generators whose models the
file holds; :ref:`terse output <cli-terse>` leaves it out, and writes the line of a class by its difference:
``Library routes: as X, with GET /library/{library_id}/books/``. It is the model in
a few hundred tokens: a coding agent reads it instead of the model file or the
generated code.

``--class X`` describes one class in full: its own and inherited attributes,
its methods with their signatures, the association ends it navigates and
those it inherits (with the association's name), the constraints on it, the
``backend`` generator's routes for it and the generated names custom code
imports (the SQLAlchemy
class and its table, the Pydantic create schema, the session dependency),
and what each route answers, with all its keys:

.. code-block:: console

   $ besser info library.py --class Book
   class Book
     attributes: title:str, pages:int, isbn:str?='none'
     ends: library:Library[1] (holds)
     constraints: pages_positive: self.pages > 0
     backend routes: POST|GET /book/, GET|PUT|DELETE /book/{book_id}/, POST|DELETE /book/bulk/, GET /book/count/, GET /book/paginated/, GET /book/search/
     backend code: sql_alchemy.Book (table book), pydantic_classes.BookCreate, database.get_db
     backend answers: GET /book/, GET /book/search/: [object, ...]; GET /book/count/: {"count": int}; GET /book/paginated/: {"total": int, "skip": int, "limit": int, "data": [object, ...]}; GET /book/{book_id}/: {"book": object}; POST /book/, PUT /book/{book_id}/, DELETE /book/{book_id}/: the object itself; POST /book/bulk/: {"created_count": int, "created_ids": [...], "message": str}; DELETE /book/bulk/: {"deleted_count": int, "not_found": [...], "message": str}

The answer to ``POST`` and ``PUT`` follows the option ``uniform_responses`` of the project's
output (see :doc:`generators/backend`). ``<end>`` stands for each to-many end; an end linked over an
association class is named, since its answer has the links too, with their attributes (``"courses_links"``).
For a class linked over an association class, and for the association class itself,
``backend links`` shows how a request gives such a link, and what a rule on the links
listens to:

.. code-block:: text

   backend links: Order body: "items": [{"target": <Item id>, "price": ...}]
   backend links: a rule on these links listens to sql_alchemy.Line (items_id, orders_id)

In a project whose ``besser.toml`` gives an output to :ref:`a generator of its
own <cli-own-generator>` that describes what it writes (``describe_class``),
``--class`` prints that generator's lines, named after it (``mine routes:``,
``mine code:``), after those of BESSER's backend; for a ``.json`` model the
generator is not asked, as that runs its code. When every output of the
project is written by generators of its own, the lines on BESSER's backend are left
out, here and in the report of the whole model: they would name routes and
files the project does not have.

The model is not validated: a model with errors is summarised too, and the
errors of an editor project itself (a dangling reference between its diagrams)
are warnings here, so ``info`` exits with status 0 on them. ``besser validate``
is the command that fails on them. The model an editor project marks current is
shown ``(current in the editor)``, and a note says when the file holds several
models of a kind with none current (see :ref:`cli-several-diagrams`).
``besser info --json`` gives ``model`` (the file), ``models`` (``name``, ``kind``, ``type``,
``model_name``, ``current``, ``counts``, for a GUI model ``screens`` (each
with ``name``, ``page`` (its key in ``pageTops``), ``route``, ``main``, ``tables``, each table's ``name``,
``class`` and ``columns`` (attribute names), and ``opens``, the screens its
buttons open) and, for a domain model, ``classes``
(each attribute with ``name``, ``type``, ``optional`` and ``default``, and with
``multiplicity`` when it holds several values),
``enumerations``, ``associations``, ``constraints`` (``name``, ``context``,
``expression``) and ``backend_endpoints`` (class name -> ``"METHOD /path/"``
for create, read, update, delete, bulk, count, paginated, search and each
method, as the class has them; empty when the project's own generators
describe every output); for the other kinds ``elements``, the
names of what the model holds per collection, as in ``states: created, paid``;
for the kinds of :doc:`cli/model_elements` each element with its ``path``, its
``class`` and the element it is ``in``);
for a conversational agent also ``agent``: its ``intents``, ``llms``, ``tools``,
``skills``, ``workspaces``, ``rags`` and ``states``, each state with its ``replies``,
``fallback`` and ``transitions`` (``to``, ``trigger``)
and ``generators``; with ``--class``, ``classes`` (see :ref:`cli-json`).

.. _cli-model:

``besser model``
----------------

.. code-block:: console

   $ besser model add-attribute Book isbn:str? year:int=2000
   model.py: added Book.isbn:str?, year:int=2000
   $ besser model add-association loans loans:Book[*] borrower:Member[0..1]
   $ besser model rename Book.title heading
   $ besser model batch - <<'EOF'
   add-class Tag label:str
   add-association tagged tags:Tag[*] books:Book[*]
   EOF

Changes the domain model, the screens or the :ref:`conversational agent
<cli-model-agent>` of a B-UML ``.py`` file (or its :doc:`state machine
<cli/state_machine>`, or :doc:`a model of another kind <cli/model_elements>`) with one command per change,
so that a coding agent does not read the file or write a script that patches
it. The file is the one named by ``-f FILE`` (``--file``, ``--model``), else the ``model`` of
``besser.toml``, else ``model.py``. When ``besser.toml`` has a mistake and no ``-f`` is given, no file is
changed and the mistake is named (exit status 2). ``--use NAME`` picks the domain model when
the file holds several, and the GUI model ``add-screen`` adds to (repeat it to
name one of each).

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Operation
     - What it does
   * - ``add-class NAME [ATTRIBUTE...] [--parent CLASS] [--abstract] [--screen] [--unique NAME...]``
     - A class, with its attributes and the generalization to its parent;
       ``--screen`` adds its screen too, as ``add-screen`` does and with its
       options (one of them alone, such as ``--no-button``, asks for the screen). ``--unique``
       names the attributes that are unique, see ``add-attribute``.
   * - ``add-attribute CLASS ATTRIBUTE... [--derived] [--read-only] [--unique]``
     - Attributes: ``name:type``, ``name:type?`` (optional) or
       ``name:type=default``. ``"name:str(50)"`` is a text of at most 50
       characters (quote it: a shell reads the parentheses), and
       ``"price:float(10,2)"`` a number of 10 digits, 2 of them after the
       point (:ref:`buml-property-precision-scale`); a default with more
       digits is refused. With ``--derived`` the server computes them:
       the generated API never takes them from a client (a rule such as
       ``add-constraint Invoice "self.tax = self.total * 0.2"`` computes
       them, see :ref:`computed values <backend-computed-attributes>`, or your code sets
       them), and ``besser info``
       marks them ``(derived)``. With ``--read-only`` only the server sets
       them (a booking's status, an owner id): they are left out of request
       bodies, a value a client sends is ignored, the default fills them on
       create and your code changes them afterwards; ``besser info`` marks
       them ``(read-only)``. With ``--unique`` no two objects have the same
       value (``is_external_id`` in the metamodel, a unique column in the
       database): the backend answers 409 to a duplicate (400 for a bulk
       create, which then creates none). Several unique attributes of a class
       are unique together, not each alone; the line and ``besser info`` say
       so (``(unique with number)``). An optional attribute cannot be one:
       ``add-constraint X "X.allInstances()->isUnique(code)"`` makes one
       attribute unique where it is given, or alone beside a key of several.
       Uniqueness over an association end is not covered: for one object per
       pair (one review per user and product) use ``add-association-class``,
       else check it in ``extensions.py``. Types are written as ``besser info`` prints them
       (``str``, ``int``, ``float``, ``bool``, ``date``, ``datetime``,
       ``time``, ``timedelta``, ``any``) or name an enumeration. A class is
       no attribute type: the refusal gives the ``add-association`` command
       that links the two classes. A table of the class gets a column for each,
       as does a subclass's table that shows inherited columns (or whose class
       inherited none yet).
       A default is a literal of the type (``0``, ``0.5``, ``true``, text, a
       literal's name, ``2024-01-31`` for a ``date``, ``2024-01-31T10:00`` for a
       ``datetime``, ``10:00`` for a ``time``); a ``timedelta`` takes none. A text
       is kept as typed (``version:str=1.50``), without the quotes around it. There
       is no ``now``: the generated backend stamps an attribute named
       ``created_at`` or ``updated_at`` itself.
   * - ``add-parent CLASS PARENT``
     - Makes an existing class specialize another (a generalization). Its
       tables that would get a new attribute's column get one per attribute it
       now inherits, after their columns.
   * - ``add-association NAME END END [--composite] [--no-related]``
     - A binary association; each end is ``role:Class[multiplicity]`` with
       ``[1]``, ``[0..1]``, ``[*]``, ``[1..*]`` or ``[n..m]``. ``--composite``
       makes the first end the whole. When the file has objects that now
       lack a required link, a warning names them; ``connect`` adds the link.
       The tables of a class get a column for an end that leads to one object (see ``add-screen``),
       unless ``--no-related`` is given.
   * - ``add-association-class NAME END END [ATTRIBUTE...]``
     - A class that is an association: one object per linked pair, with
       attributes of its own, such as the grade of an enrollment
       (``add-association-class Enrollment "students:Student[*]"
       "courses:Course[*]" grade:int?``). The ends are written as for
       ``add-association`` and the attributes as for ``add-attribute``. Its
       association is named after it (``enrollment``) and follows its rename;
       ``set-multiplicity enrollment.courses`` changes an end. The other
       operations take the class as any other. Removing the class, its
       association or a class at one of its ends removes both. The backend
       answers 409 to a second object for a pair, and addresses one by both
       ids (:doc:`/generators/rest_api`). Two ends of the same class are
       refused, as the backend cannot serve them: the message gives the class
       and the two associations to add instead.
   * - ``add-method CLASS 'name(param:type, ...) -> type' [--code CODE]``
     - A method; ``--code`` is its Python code, which the ``backend`` runs on
       the object and saves. Without ``--code`` the line says that the route of
       the method answers 501 until it has code.
   * - ``add-constraint CLASS EXPRESSION [--name NAME]``
     - An OCL invariant on the class (``context ... inv`` is added when the
       expression does not start with it), named ``<class>_rule_<n>`` without
       ``--name``. It must parse against the model and be a condition, not a
       number or a text (see :ref:`OCL constraints <cli-ocl>`); quote it, since
       a shell reads ``<`` and ``>`` itself. The line says whether a
       generated backend enforces it, by the generators' own rules: in the
       request schemas (422 on create and update), when a change is
       committed (a rule that reads related objects), with a unique column
       (``isUnique``, 409 on a duplicate), or not at all, which
       leaves the rule to ``extensions.py``. A rule that reads an attribute
       the server sets (``--derived``, ``--read-only``) is one of those: the
       request bodies do not carry it.
   * - ``add-screen CLASS [--title TITLE] [--route /PATH] [--rows N] [--where CONDITION] [--no-button] [--no-menu] [--no-related]``
     - A screen of the file's GUI model (``--use`` names one when there are
       several) that shows a table of the class: a column per attribute,
       inherited ones first, labelled after it in words (``workEmail``: "Work
       email"), with pagination and the buttons that add, edit and
       delete an object. The page of an abstract class lists the objects of its subclasses, without the
       button to add one: the backend creates them as their own class. The screen is named after ``TITLE`` (default: the
       plural of the class, ``Publishers``, ``Shelves``, ``People``; a name
       already plural or uncountable, ``News``, is kept), which is also its heading, and
       goes in the first module. Its address is ``--route`` (default: the
       name in lower case, ``/publishers``). ``--rows`` sets the rows the table
       shows a page (5 without it); given alone for a class that has its
       screen, it changes the rows of that table. ``--where`` adds a page of its own for the objects that
       meet the conditions of ``add-card`` (``--title "Late invoices" --where "status == OPEN and due < today"``);
       ``today`` is the day the page is opened. The second page of an application brings the menu of
       ``add-menu``, unless ``--no-menu`` is given, and later pages join it. In an application with more pages
       and no menu, a button on the main page opens the new one. ``--no-button`` adds neither a menu nor a button
       (for an application with a navigation of its own).
       Each association end that leads to one object (``[1]`` or ``[0..1]``) is a column too, unless
       ``--no-related`` is given: it shows the object as the heading of its own page does, by its name or title, else
       its declared key, its email or its first text. The answer names the attribute
       (``added column Customer (customer.name)``).
       The line names the title when it is not the screen's name
       (``added screen DealLines titled 'Deal lines'``).
       The first page of a file without a GUI model adds the model too, and a
       warning says what to change in ``besser.toml`` when no output builds
       it: a ``backend`` output becomes the ``web_app`` (see :ref:`cli-build`). Refused when the class has no attribute (own or inherited), a screen shows it already, or
       a screen has its route or name but for case (the app's routes ignore case) or
       would have the same page file but for case (the React generator names
       it after the title, ``OrderLines`` -> ``Orderlines.tsx``, ``Order_lines``
       -> ``OrderLines.tsx``: one file on macOS or Windows).
   * - ``add-action CLASS NAME ATTRIBUTE=VALUE... [--when CONDITION] [--no-button]``
     - A method that changes an object, such as its status, and the button that
       runs it: on the page with the table of the class (of all its objects, when another page shows some), for the
       row chosen there, and on the page of one record. An action
       added before these pages gets its button with them. ``add-action Invoice pay status=PAID paid_on=today --when "status == OPEN"``:
       ``today`` and ``now`` are the moment it runs, ``paid_on=`` empties an optional attribute. In ``--when``,
       ``today`` or a date is the whole day, also for a datetime. An association class can have no action: its objects
       have no id of their own. When the
       conditions of ``--when`` (as for ``add-card``) do not hold, nothing changes, and the answer is 400
       with the reason.
   * - ``add-record-page CLASS [--title TITLE] [--route /PATH]``
     - The page of one object: its attributes, a table of each list of related
       objects, and the actions of the class. A click on a row of the tables of the class opens it. It is not in
       the menu, and its address has the id (``/customer/1``). The class needs a page with its table first.
   * - ``add-export CLASS [COLUMN...] [--route /PATH]``
     - An address of the backend that answers the objects as a CSV file:
       ``GET /invoice/export/``, or ``--route``. It takes the filters of the lists
       (``?status=OPEN``). A column is an attribute, or ``end.attribute`` of the one
       related object; ``Client=customer.name`` gives it a heading. Without columns it has the attributes and the
       name of each related object. See :ref:`backend-list-addresses`.
   * - ``add-summary CLASS --by ATTRIBUTE [--of ATTRIBUTE] [--route /PATH]``
     - An address that answers a row for each value of ``--by``, with the same
       filters: ``GET /invoice/summary/``. Each has the ``count`` and, with ``--of``, the ``sum`` and ``average`` of that number.
       ``share`` is the part of the whole, from 0 to 1: of the sum with ``--of``, else of the count. The line names the
       ``add-chart`` that draws the same groups on a page.
   * - ``add-page TITLE [--title TITLE] [--route /PATH] [--main] [--no-menu]``
     - A screen with a heading only, for cards and charts; named, addressed
       and linked as ``add-screen`` does. The title can be given as ``--title`` instead; with both
       (``add-page Overview --title "Sales overview"``) the first names the page and ``--title`` heads it. ``--main`` makes it the main page,
       the one the application opens on (without a menu, it gets a button to
       each other screen).
   * - ``add-menu``
     - A menu, shown first on every screen, with a link to every screen but the page of one object. A
       screen added later joins it, a removed one leaves it, and the link of
       a screen renamed with its class follows it. It replaces the buttons that
       only open a screen (what ``add-screen`` writes while there is no menu),
       unless the file writes them inside a set. When such a menu exists
       the line says so and changes nothing (an error would undo the batch
       it is part of).
   * - ``add-column CLASS END.ATTRIBUTE [--label LABEL]``
     - A column, in the tables of the class, that shows an attribute of the
       object an association end leads to (``account.name``); labelled after
       the end without ``--label``, and after both for a second attribute of the same object
       (``Account city``). For a column that is there, ``--label`` changes its label. The end must lead to one
       object (``[1]`` or ``[0..1]``). The column goes with the attribute or the association
       when they are removed. With an attribute of the class itself
       (``add-column Invoice total``) it adds that column where a table lacks
       it, and where ``add-attribute`` added it already, it changes the label, or says "no change" without ``--label``.
   * - ``order-columns CLASS COLUMN...``
     - Puts the columns named first, in that order, in every table of the
       class; the other columns follow in the order they had. A column is
       named as ``add-column`` takes it: an attribute, or ``end.attribute``
       for a related object's. Only the places of the list's items change.
   * - ``add-link SCREEN LABEL URL``
     - A link on a screen: a route of the application (``/invoices``) or an
       ``http(s)://`` address; a route of the backend needs its whole address.
       ``besser info`` lists a screen's links, and a link to the backend
       routes of a class (``.../invoice/export/``) follows a rename of the
       class.
   * - ``add-card SCREEN TITLE VALUE [--where CONDITION]``
     - A metric card on a screen (named by its name, title or route), after
       what the screen shows already. ``VALUE`` is ``sum:Class.attribute``
       (also ``avg``, ``min``, ``max``, ``median``, of an ``int`` or ``float``
       attribute) or ``count:Class``. ``--where`` keeps the objects that meet
       conditions ``attribute == value`` (also ``!=``, ``>``, ``>=``, ``<``,
       ``<=``) joined by ``and``; a condition the generated pages could not
       read (``or``, an unknown attribute, a value that is no literal of the
       attribute's enumeration) is refused, since they would drop it silently.
   * - ``add-chart SCREEN TITLE VALUE --by ATTRIBUTE [--kind bar|line|pie] [--where CONDITION]``
     - A chart with one bar, point or slice per value of ``ATTRIBUTE``, each
       showing ``VALUE`` over the objects that have it; ``bar`` by default.
       ``--by doctor.name`` groups by an attribute over a link to one object
       (``[1]`` or ``[0..1]``). The values of a date are in the order of time,
       those of another attribute in the order of the objects.
   * - ``remove-card SCREEN TITLE``, ``remove-chart SCREEN TITLE``, ``remove-link SCREEN LABEL``
     - Removes from a screen the card or chart with that title, or the link
       with that text (the case of the title is ignored when no title matches
       exactly). The refusal for a title the screen does not show lists those
       it has. To change a card or a chart, remove it and add it again: it
       then comes after what the screen shows.
   * - ``remove-page SCREEN``
     - Removes a screen (named by its name, title or route) with what it
       shows, its link in the menu and the buttons and links that open it (the
       line names the links and their screens). A class
       whose table it showed stays, without a page (the line gives the
       ``add-screen`` that adds one again). When the main screen goes,
       another becomes the main page, as for ``remove``. The only screen of
       a GUI model is not removed.
   * - ``set-title SCREEN TITLE``
     - Changes the title of a screen (named by its name, title or route) in
       place: its heading, its link in the menu, the buttons that open it
       and a table titled after it follow. The screen's name and route stay.
       The React page file is named after the title and follows it, as does
       the page's key in ``pageTops`` and ``pageSections`` of ``src/extensions.tsx``, which
       ``besser info`` shows. A title of several words is quoted.
   * - ``set-main SCREEN``
     - Makes a screen (named by its name, title or route) the main page, the
       one the application opens on, in place of the one that was; the line
       names that one. Without a menu the screen gets a button to each other
       screen it does not open yet. ``add-page --main`` on a route that a
       screen has, and ``remove-page`` of the main page, name this command.
   * - ``set-enum NAME LITERAL...``
     - Creates the enumeration, or makes these its literals. A literal that
       is an attribute's default, or that a constraint or the filter of a
       card, chart or table compares to, is not removed.
   * - ``rename PATH NEW_NAME [--keep-pages]``
     - Renames the domain model or the GUI model itself by its name, when no
       element has that name (``rename Library Shop``: the API's title and
       the database file follow the domain model's name; the GUI model keeps
       its own, which only a Flutter app takes). Otherwise it
       renames a class, enumeration, association or constraint (``Name``), an
       attribute, method or association end (``Class.member``; an end also
       as ``association.end``) or a literal (``Enumeration.LITERAL``). A
       variable that spells the old name is renamed with it, and the OCL
       constraints that name it are updated: only names, never text in quotes,
       and a member's name only where the constraint navigates to that member
       (another class's member of the same name stays). A literal's attribute
       defaults are renamed too, and its quoted name where a constraint compares
       an attribute of its enumeration to it (``self.status <> 'Done'``); a
       warning names a constraint where that cannot be told. The Python code of
       the methods follows (``self.title`` in the class and its subclasses, a
       method's own ``def``, a class by its name); a warning names a method
       where the name is left on another object or in a text. Renaming a class names the association ends
       still named after it, with the ``rename`` that changes each. A column
       label derived from an attribute's name follows it, however the table's
       columns are written (one list, ``.append(...)``, ``[...] + [...]``); a
       column not written with the attribute's variable keeps its label, and a
       warning names its table. So do the titles of
       a class's screen, table, heading and the button or link that opens it,
       and of its cards and charts, when they
       are derived from its name (``Authors``, ``Author``): another title is kept.
       A screen whose new name would be another screen's route or page file
       but for case keeps all of its titles (heading, tables, buttons too), and a warning
       says so. The route of such a screen follows too when it was derived
       from its name, as does its link in a menu. With ``--keep-pages`` the
       pages keep their titles, column labels and routes. The filter
       of a card, a chart (its series too) or a table names its attributes and literals as
       text: a renamed attribute or literal is renamed there too, with or
       without ``--keep-pages`` (the line says "filter of card 'Paid'
       follows"), and only where it is the attribute of a condition on its
       class or the literal an attribute of its enumeration is compared to.
       A rename runs
       once: run a second time (to add ``--keep-pages``, say) it is refused,
       since the old name is gone, and the message says that the rename was
       made already.
   * - ``remove PATH``
     - Removes the element. A class goes with its associations,
       generalizations and constraints; an association end with its
       association. An attribute or end a constraint navigates, or a literal
       an attribute's default is or a constraint or a filter
       compares to, is not removed: the message names the
       constraint, the attribute or what has the filter. An attribute's columns go with it (in
       its subclasses' tables too); a
       class's tables go with it, with the screens that show no other table and
       the buttons and links that open them; the line names all that such a screen
       showed. When the main screen goes, the first screen
       left (by module, then name, the generator's order) becomes the main
       page, with a button to each other screen left (the line names it)
       unless a menu links them. A column that shows the removed attribute
       through an association end goes too, in any table. So do the cards
       and charts computed from what is removed (those that count a removed
       class, or sum, group by or filter on a removed attribute), on any
       screen; the line names them. Their screen stays.
   * - ``set-attribute CLASS.ATTRIBUTE [CHANGE] [--derived|--no-derived] [--read-only|--no-read-only] [--unique|--no-unique]``
     - Changes an attribute where it is written, so the constraints, table
       columns, cards, objects and method code that refer to it keep doing so.
       ``CHANGE`` is the ``add-attribute`` notation without the name, the parts
       to change only: ``:int`` (type, required), ``:int?`` (optional),
       ``:str(50)`` (at most 50 characters; ``:str`` drops the limit),
       ``:float(10,2)`` (10 digits, 2 after the point; ``:float`` drops both),
       ``=0`` (default), ``=`` (no default), or together (``:int?=0``). Refused
       when a constraint uses the attribute as a value of another kind
       (``self.pages > 0`` for a ``str``), an object holds a value of another
       type, or the kept default does not fit the new type.
       ``--derived`` and ``--read-only`` make the attribute one the server
       sets, as the flags of ``add-attribute`` do for a new one, and
       ``--no-derived`` and ``--no-read-only`` undo that, and ``--unique`` and
       ``--no-unique`` make it unique or no longer; they are given with
       or without ``CHANGE`` (``set-attribute Invoice.total --derived``). A
       flag the attribute already has, or lacks, is refused.
   * - ``set-multiplicity END MULTIPLICITY``
     - Changes the multiplicity of an association end (``association.end`` or
       ``Class.end``) where it is written: ``[1]``, ``[0..1]``, ``[*]``,
       ``[1..*]`` or ``[n..m]`` (brackets optional; quote them in a shell).
       Refused when a constraint would no longer parse or an object model
       would break the new bounds; the message names it.
   * - ``set-abstract CLASS true|false``
     - Makes a class abstract or concrete. Refused while an object model has
       an object of the class; a warning says when no concrete class
       specializes it.
   * - ``remove-parent CLASS PARENT``
     - Removes the generalization that makes the class a ``PARENT``; the
       classes stay. The line names the attributes and association ends the class
       no longer has. Their columns leave the tables, as do the cards and charts of the
       class and its subclasses computed from them, and a warning names each method whose
       code still uses one. Refused when a constraint, an object or the filter of a table
       uses what it inherited.
   * - ``batch [FILE]``
     - The operations of ``FILE`` (``-``, the default, reads standard input),
       one per line as written after ``besser model``; blank lines and ``#``
       comments are skipped. Each operation applies to the model as the lines
       before it left it, so a line can rename or remove what an earlier one
       added. ``-f``, ``--use`` and the output options are the whole batch's:
       they go before ``batch``, not on a line. The file is written once, when
       all apply.

A file of yours (a model, ``besser.toml``, ``AGENTS.md``, ``conftest.py``, ...) is replaced in one step, here and in
``new``, ``init``, ``convert``, ``view`` and ``build``: a full disk or a stopped command leaves it as it was. A
link is followed, and the file keeps its permissions.

Commands run at the same time, as coding agents do, take turns: every ``besser model`` on one file lands, and two
builds of one ``besser.toml``, or two commands that write one output folder or one model file, do not mix. A
command waits up to 60 seconds for the other, then exits with status 1 and has changed nothing. The lock is an
empty file in the temporary folder (``TMPDIR``), released when its command ends or is killed; commands that have
different temporary folders, and other programs, are not seen by it. ``besser model`` therefore also refuses to
write a file that changed since it read it.

How the file keeps its form: the file is executed, as every command that reads
it does, so each element and the top-level variable holding it are known;
Python's ``ast`` gives where each is written. Only the characters of the
change are replaced or inserted, and everything else, comments, blank lines
and layout included, stays byte for byte (each line keeps its line ending). A
set or list that is written again keeps the comments of the items that stay, and
only the comment on the line of a removed item goes with it. A renamed attribute,
association end or literal is renamed in the object models of the file too. A new
element follows its neighbours: a variable of its own when they have one (the
form ``besser convert`` writes), inline in its set otherwise (the form
``besser new`` writes), on a line of its own in a set written one item per
line. A new enumeration goes before the classes, a new class before the
associations, and a metamodel name the file does not import is added to its
``besser.BUML.metamodel.structural`` import, in order when its names are sorted;
an import on one line that would grow past 120 characters is written one name
a line. A metamodel name the change leaves unused leaves the import; one used
anywhere else in the file stays. When the file builds an element
with its own code (a helper function), the change is one statement after the
line that defines its variable (``Stage.literals = {...}``); when the element
has no variable either, or a removed element is still used elsewhere, the
command refuses and names the lines to change by hand. A use is a reference
to the variable in code: a keyword argument (``title=``) or an attribute
(``x.title``) spelled the same is none, and a renamed variable leaves them as
they are.

In a file that also holds a GUI model (its first page adds one),
the tables bound to a class (``DataBinding``) follow it, and each line says
what changed in them:

.. code-block:: console

   $ besser model add-class Publisher name:str country:str --screen
   model.py: added class Publisher with 2 attributes; added screen Publishers at /publishers (table of Publisher: name, country; button on Authors)
   $ besser model add-attribute Author bio:str?
   model.py: added Author.bio:str?; column added to table author_table
   $ besser model rename Author Writer
   model.py: renamed Author to Writer (variable author -> writer); GUI titles Authors -> Writers (--keep-pages keeps them); ...
   $ besser model remove Writer.email
   model.py: removed Writer.email; its column from table author_table

The pages these commands write look finished without hand-written CSS: the
generated React application ships Tailwind, and the commands set its utility
classes on the elements they create (``css_classes``). A screen holds the menu,
as a navigation bar, and one container, a centred column with the heading
(``h1``) and the page's content; a page's cards sit side by side in a row under
the heading, whenever they were added, and a chart gets a panel. What a command
adds to a page written otherwise (no such container) goes on the screen itself,
as before.

A column refers to its attribute's variable, so an attribute of a class with a
table gets one (as the starter writes them), and ``add-screen`` gives one to
the attributes written inside their class's set. A table the file builds
its own way (in a function) gets no column: the attribute is added and a
warning gives the column to add by hand. ``besser info`` lists each
screen with its route, the class and columns of its tables, its cards and
charts with what they compute, and whether it shows a menu. For a domain
model of more than 20 classes it prints the names only (classes,
enumerations, screens with their routes), since the full report grows with
the model and is read at the start of every session; ``--class X`` then
gives one class in full with the page that shows it, and ``--all`` the whole
report.

The file is written only when the new text loads, holds every change and has
no validation error the old text did not have; one line says what changed.
An operation typed as a command (``besser add-menu``) is run as
``besser model add-menu``: no command has the name of an operation.
After a ``rename`` or a ``remove``, a warning prints each hand-written line
that still uses the old name, with its file and line number (your own code files, such as ``extensions.py``
and your tests, and lines you wrote into a generated file, not other model
files; at most 20 lines), so that nobody has to search for them or print them.
An ``old_records.py`` gets a warning of its own: one that has run stays as it is, or goes, as it runs again when its
content changes (see :ref:`your own code for old records <old-records>`).
Names that are made from it count: ``InvoiceCreate``, ``check_Invoice``, ``/invoice/``, ``create_invoice`` and
``invoiceApi`` of a class, ``customer_id`` of an association end.
For a member (``Agent.id``) these are the lines that name its class too; when
more than five others have the word, their number and files are given instead.
When a build changes the tables of a backend and an SQLite file of the app is
still beside it (``data/*.db``), a warning names the file: at its next start the
generated app changes it and keeps its rows, or stops and says why. After a
rename by hand, :doc:`besser migrate <cli/migrate>` keeps its rows; a ``rename``
of a class, an attribute or an association end is noted in the model file
(``library_model.renames``), and the app makes it in its database.
In Git Bash on Windows, a route typed as ``/overview`` reaches the command
rewritten as a Windows path; the command reads it as typed.
Otherwise nothing is written: exit status 2 when a change does not apply
(an unknown class, an existing name, a malformed argument), 1 when it would
make the model invalid or break the file, or when :ref:`a generator of the
project <cli-own-generator>` says it cannot generate what the change adds
(``check_model``). ``--json`` adds ``model`` and
``changes`` (what each operation did). Editor JSON is not edited: convert it
to ``.py`` first. ``besser schema operations`` lists every operation.

.. _cli-model-agent:

A conversational agent
~~~~~~~~~~~~~~~~~~~~~~

The same command changes the :doc:`agent model <buml_language/model_types/agent>`
of a file: the chatbot that the ``agent`` generator writes for the BESSER Agentic
Framework (BAF). A project of its own starts with ``besser init --kind agent``:

.. code-block:: console

   $ besser init --kind agent
   $ besser model add-intent returns "How do I return a book?" "I want to give a book back"
   model.py: added intent 'returns' (2 training sentences)
   $ besser model add-state returning --reply "Use the box at the entrance."
   model.py: added state 'returning' replying 'Use the box at the entrance.'
   warning: no transition leads to state 'returning': besser model add-transition FROM returning --intent INTENT
   $ besser model add-transition idle returning --intent returns
   model.py: added transition idle -> returning on returns
   $ besser model add-transition returning idle
   model.py: added transition returning -> idle at once
   $ besser apply

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Operation
     - What it does
   * - ``add-agent NAME``
     - An agent with its initial state, in a file that has none (a class diagram,
       for example). A ``Project`` in the file lists it.
   * - ``add-intent NAME [SENTENCE...] [--description TEXT]``
     - What a user may want, with sentences that say it.
   * - ``add-sentences INTENT SENTENCE...``, ``set-sentences INTENT SENTENCE...``
     - Adds training sentences, or replaces them all.
   * - ``add-state NAME [--reply TEXT [--session-vars]]``
     - A state. The first one of an agent is its initial state.
   * - ``set-initial STATE``
     - Makes a state the one a conversation starts in. BAF takes the first state
       created, so its statement moves before the others.
   * - ``add-reply STATE [TEXT]``, ``set-reply STATE [TEXT]``,
       ``remove-reply STATE``
     - Adds to what a state does, replaces it all, or empties it. With
       ``--fallback``: what the state does when no transition matches. The kinds
       are below.
   * - ``add-transition FROM TO``
     - One trigger: ``--intent INTENT``; ``--no-match`` (none of the state's
       intents); ``--when "age >= 18"``, a comparison (``== != > >= < <=``) on a
       variable of the user's session, which is false (``!=``: true) until your code
       sets the variable (``session.set("age", 20)``) and takes a number or true/false
       kept as text for its value (``"3"`` is 3); ``--on-file [TYPE...]``; ``--condition
       CODE``, a function of the session. Without one the agent goes on at once,
       after the replies, and it is then the only transition of the state.
   * - ``remove-transition FROM TO``
     - With its trigger, written as for ``add-transition``, when several lead there
       (``--condition`` takes the function's name).
   * - ``add-llm NAME [--provider PROVIDER] [--parameter NAME=VALUE]
       [--default]``, ``set-default-llm NAME``
     - An LLM, named as its provider names it (``gpt-4o-mini``, ``qwen3:8b``). The
       first one is the default, used where none is named and to recognize intents.
       Its key goes in the generated ``config.yaml``, never in the model.
   * - ``add-reasoning-state NAME [--llm NAME] [--prompt TEXT] [--max-steps N]``
     - A state where an LLM plans and calls the agent's tools.
   * - ``add-tool --code CODE [--description TEXT]``
     - A Python function reasoning states can call, described to the LLM by its
       docstring's first line unless ``--description`` is given.
   * - ``add-skill NAME CONTENT``, ``add-workspace NAME PATH [--read-only]``
     - Instructions in Markdown, and a folder to work in, for reasoning states.
   * - ``add-rag NAME [--llm NAME] [--embedding openai|ollama] [--prompt TEXT]``
     - Answers from PDF files, put in the generated folder of its name.
   * - ``set-option NAME OPTION=VALUE...``
     - Changes options in place: ``max_steps``, ``system_prompt`` and ``llm`` of a
       reasoning state, ``provider`` and ``parameters.NAME`` of an LLM, ``k`` of a
       RAG, a ``description``. ``none`` unsets one. An unknown option lists them.
   * - ``rename NAME NEW_NAME``, ``remove NAME``
     - A state or an intent goes with the transitions that use it; the functions
       and bodies only it used go too, and a warning names those functions. When
       two elements share a name, write ``state.NAME``, ``llm.NAME``...

``add-reply`` and ``set-reply`` take the kind of reply with ``--as``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Kind
     - ``TEXT``, and the options of the kind
   * - ``text`` (default), ``markdown``, ``html``, ``speech``
     - What the agent says. ``--session-vars`` fills ``{name}`` from the user's
       session.
   * - ``options``
     - The line above the buttons that ``--options Yes No`` gives.
   * - ``llm``, ``chat``
     - The instructions to the LLM that answers the user's message (``chat``: with the
       conversation so far). ``--llm`` names one that is not the default.
   * - ``rag``
     - The instructions for an answer from ``--rag NAME``.
   * - ``db``
     - What to ask the database of ``config.yaml``, or the query itself with
       ``--sql``.
   * - ``web``
     - The URL of the pages an LLM answers from.

``--save-as KEY`` also keeps the answer of the last five in the session.
``--code`` gives a function in place of a reply: ``--code "def save(session):
session.set('name', session.event.message)"``; the imports it needs go inside it. In a
batch line, and in any text without a line break, ``\n`` stands for one (``\\n``
for the two characters).

A state nothing leads to, tools without a reasoning state, a fallback that a
``--no-match`` transition hides, and states that lead to each other without ever waiting for the
user are warnings: judged after the whole batch, so a state and its transition in one batch give
none. BAF checks ``--when`` and ``--condition`` all the time, not at a message, and an agent that
goes round sends its replies for ever. In a project whose ``besser.toml`` has no output that builds
the agent, ``add-agent`` prints the lines to add.

Each state and intent is a variable of the generated agent, so its name is a Python name. One that
the generated code uses for something else (``Session``, the body ``welcome_body`` of the state
``welcome``) is refused, as the ``agent`` generator refuses it.
``besser info`` prints the whole conversation: intents with their sentences, LLMs,
tools, and each state with what it says and where it goes (texts over 100 characters are cut;
``--all`` prints them whole). The editor's diagram holds less than the file: when a state has
something ``besser convert`` cannot write there, such as a second function or the type of the
``18`` in ``age >= 18`` (text in the editor), a warning names it.

Not covered, to write in the file: entities and intent parameters, platforms other than
WebSocket, configuration properties, GUIs sent in the chat
and the transitions on their forms, custom events, and what a loop or a helper
function of yours builds (the command names the line).

``besser generators``
---------------------

Lists every generator of the registry (``besser/generators/registry.py``, the
list the editor and the Spec-Driven Agent also use): its id, the models it
reads in brackets, what it generates, and its options the way they are typed.

.. code-block:: console

   $ besser generators
   Generators (id, the models it reads, what it generates):

   python  [domain]  plain Python classes
   java  [domain]  Java classes
   pydantic  [domain]  Pydantic models
       --option backend=true|false  (default: false)
           Generate 'Create' suffixed models for API request bodies
   ...
   sqlalchemy  [domain]  SQLAlchemy ORM models
       --option dbms=sqlite|postgresql|mysql|mssql|mariadb|oracle  (default: sqlite)
           Target database system
   ...
   react  [domain, gui]  React frontend

The model kinds are ``domain`` (a ``DomainModel``, the class diagram), ``gui``,
``object``, ``agent``, ``quantum``, ``nn``, ``bpmn``, ``deployment`` (the cloud
infrastructure the Terraform generator provisions) and ``uml_deployment`` (a
UML deployment diagram).

The list ends with the generators ``besser regenerate`` works with. A
:ref:`generator of the project <cli-own-generator>` is listed as ``besser.toml``
declares it, without importing it, so whether it is one of them is not said.

``besser generators --json`` gives the same list with each option as a JSON
Schema property (``type``, ``enum``, ``default``, ``description``), and
``supports_regenerate`` (``true`` or ``false``; ``null`` for a generator of the
project, whose class says it) for each generator.

.. _cli-generate:

``besser generate``
-------------------

.. code-block:: console

   $ besser generate sqlalchemy library.py -o out --option dbms=postgresql
   Generated 1 file in out with the 'sqlalchemy' generator:
     out/sql_alchemy.py

The command:

#. loads the model file and picks the one model of each kind the generator
   reads;
#. validates those models, and stops with exit status 1 if one has errors
   (warnings are printed and do not stop it);
#. runs the generator into the ``-o`` directory, which is created if missing
   and must be empty;
#. records what it wrote in ``.besser_generated.json``, in that directory, when
   the generator works with ``besser regenerate`` (``besser generators`` says
   which do), and says so in a note;
#. prints the files the run created or rewrote. A generator that writes no
   file has failed (exit status 1), and so has a dry run that would write
   none. Such a generator usually logged what it could not generate: the
   error gives the last 10 lines it printed and logged, so ``--json`` and MCP
   callers read the reason in ``errors``. The directories the run created for its output
   are removed when they hold no file.

``-o`` names a directory: a file there, or at one of its parents, is refused
with exit status 2 before anything runs (``out is a file: -o takes a
directory``, or ``out/api cannot be created: out is a file``).

``generate`` overwrites what it generates, so it refuses (exit status 2) a
directory that is not empty, and nothing is written. ``--force`` writes into it
anyway, overwriting the files of the same names, and records what it wrote in
place of the old record. Files the generator does not produce are left alone.
When the directory holds files, the refusal also gives the ``besser regenerate
... --adopt`` command that records a directory generated without a record, so
that ``regenerate`` keeps its edits.

The record is what :ref:`besser regenerate <cli-regenerate>` merges against: to
update generated code after a model change and keep the edits made in it, run
``besser regenerate`` (or ``besser generate --keep-edits``, the same command)
on the directory. The note gives that command with the ``--option`` and
``--use`` of the run, quoted for the shell, so that it reads the same model
with the same options; when ``pygit2`` is not installed, it ends with
``(needs pip install "besser[regen]")``:

.. code-block:: console

   $ besser generate sqlalchemy library.py -o out --option dbms=postgresql
   Generated 1 file in out with the 'sqlalchemy' generator:
     out/sql_alchemy.py
   note: recorded the output in out/.besser_generated.json: 'besser regenerate sqlalchemy library.py -o out --option dbms=postgresql' brings it up to a changed model and keeps your edits

``--use`` is given for each kind the file holds several models of, or for
every kind when you gave ``--use``. Keep the record with the code (commit it).
Writing it needs no extra package; only merging an edited file needs ``pygit2``.
``"recorded"`` in the JSON output says whether it was written. It is not
written for a generator that does not take part in ``regenerate``, nor, with a
warning, when the directory rules it out (a Spec-Driven Agent app).

``--keep-edits`` makes ``generate`` run ``besser regenerate`` with the same
arguments: the output, the exit status and the JSON (``"command":
"regenerate"``) are those of ``regenerate``. It cannot be combined with
``--force``, which overwrites edits (exit status 2).

**Dry run.** ``--dry-run`` runs the generator in a scratch folder and lists
what a real run would write, each file ``new``, ``changed`` (it differs from
the file in the directory) or ``unchanged``. Nothing is written, and the ``-o``
directory is not created. The record is bookkeeping, not output: it is not
listed, and a note says the run would write it:

.. code-block:: console

   $ besser generate python library.py -o out --dry-run
   Dry run: nothing was written.
   The 'python' generator would write 1 file in out (1 new):
     new  out/classes.py
   note: would record the output in out/.besser_generated.json: 'besser regenerate python library.py -o out' would then bring it up to a changed model and keep your edits

A dry run is refused where the run would be: ``-o`` naming a file, a
directory that is not empty without ``--force``, a model with validation
errors, an unknown option. With ``--json``, ``files`` is empty,
``would_write`` maps each path to its status (its paths are the ``files`` of
the real run), and ``recorded`` says whether the run would write the record.
For a generator whose output differs from run to run, a file can read as
``changed`` when the model is not, and a note says so.

An option is a keyword argument of the generator's constructor, given as
``--option name=value``; repeat ``--option`` for several. The value is read as
the type ``besser generators`` shows: ``true`` or ``false``, an integer, a
string, or a comma-separated list:

.. code-block:: console

   $ besser generate django library.py -o site --option project_name=library_site --option app_name=books
   $ besser generate rest_api library.py -o api --option http_methods=GET,POST

**An editor project has its own choice for "People sign in".** For ``backend`` and ``web_app``, the value saved in the
exported project (``settings.generatorOptions``) counts when you give no ``--option accounts``, and a warning says which
value was used. A login component on a page turns sign-in on whatever the option says, and a saved "off" does not open an
app that asks people to sign in. The project's other saved options are not read: give them with ``--option``.

An unknown generator, an unknown option, a value of the wrong type, or a model
file without the kind of model the generator reads (``react`` needs a ``gui``
model next to the ``domain`` model) is exit status 2, and nothing is written.
An editor project whose diagrams reference elements or diagrams it does not
hold (a component realizing a class that is not in the project), the errors
``besser validate`` lists under the project, is exit status 1: ``nothing was
generated: the project's diagrams reference elements or diagrams it does not
hold``.

When the file holds several models of a kind the generator reads (two domain
models in a script, an editor project with several class diagrams), the
command does not guess. Name the one to use with ``--use``, by the name
``besser info`` lists it under or by the model's own name; repeat ``--use`` to
name one of each kind:

.. code-block:: console

   $ besser generate python project.json -o out
   error: project.json holds 2 domain models (Library, Notes) and the 'python' generator reads one: name it with --use NAME
   $ besser generate python project.json -o out --use Notes

The web editor runs its generators through the same function,
``besser.generators.runner.run_generator``, so a generator behaves the same
from the command line, from Python and from the editor.

.. _cli-regenerate:

``besser regenerate``
---------------------

``regenerate`` brings a directory of generated code up to the model and keeps
the edits made in it. It is :doc:`generator.regenerate() <generators/regenerating>`
from the command line: the generator runs in a scratch folder, and its output
is merged, three ways, with what it generated last time and with the files as
they are now. It needs the merge library:

.. code-block:: console

   $ pip install "besser[regen]"

The first run, into an empty or missing directory, generates the code and
starts the record of it, ``.besser_generated.json``, in that directory. Keep
the record with the code (commit it):

.. code-block:: console

   $ besser regenerate python library.py -o out
   Regenerated out with the 'python' generator (1 written):
     written  out/classes.py

Edit the generated files, change the model, and run it again. Here a comment
was added at the top of ``classes.py`` and the model gained an attribute:

.. code-block:: console

   $ besser regenerate python library.py -o out
   Regenerated out with the 'python' generator (1 merged):
     merged  out/classes.py
   warning: the model's changes were merged into your edits; a clean merge can still break, so run your tests: out/classes.py

Each file is reported as ``written`` (new, or nobody edited it), ``merged``
(your edits and the model's changes), ``conflict`` or ``deleted`` (the model
no longer produces it and nobody edited it). When nothing changes, the command
says the directory is up to date. Warnings name the files left as they were:
edited files the model no longer produces, files you deleted, files that
cannot be merged as text. :doc:`generators/regenerating` has the full table.

**Conflicts.** When an edit and the model changed the same lines, the file
gets conflict markers around those lines, the command lists it and exits with
status 1:

.. code-block:: console

   $ besser regenerate python library.py -o out
   Regenerated out with the 'python' generator (1 conflict):
     conflict  out/classes.py
   error: out/classes.py: your edit and the model changed the same lines. Resolve the conflict markers ('<<<<<<< your edit' ... '>>>>>>> generated from your model'), then run regenerate again

Edit the file so the markers are gone. Until then the next ``regenerate``
changes nothing and exits with status 2:

.. code-block:: console

   $ besser regenerate python library.py -o out
   error: out/classes.py still holds the conflict markers of the last regenerate: resolve them ('<<<<<<< your edit' ... '>>>>>>> generated from your model'), then run regenerate again.

**A directory written by** ``besser generate`` has its record, so
``regenerate`` merges into it from the first run. A directory generated without
one (by an older BESSER, or by other means) cannot have its edits told from
generated code, and ``regenerate`` refuses it (status 2):

.. code-block:: console

   $ besser regenerate python library.py -o out
   error: out holds generated files (classes.py) but no .besser_generated.json, so your edits cannot be told from generated code. Record it once with the model those files came from, and the version of BESSER that generated them: 'besser regenerate python <that model> -o out --adopt', then regenerate with the changed model.

Adopt it once with ``--adopt`` and the model it was generated from, before you
change the model. This changes no file that is there; a generated file that is
missing is written:

.. code-block:: console

   $ besser regenerate python library.py -o out --adopt
   Recorded out as the 'python' generator's output for library.py; no file was changed. 'besser regenerate' now keeps the edits made in it.

Files that differ from that model's output are listed in a warning and count
as your edits from then on. Another version of BESSER generates other code: a
directory that one made is refused, with nothing written, when it lacks files
that this version generates. Adopt it with that version, as in
:ref:`these steps <regenerating-another-version>`. ``--adopt`` on a directory that has its record is
refused: ``out already has .besser_generated.json: there is nothing to adopt;
run it without --adopt``.

**Dry run.** ``--dry-run`` runs the same merge on a scratch copy of the
directory and reports what the run would do, with the same lists and exit
status (1 when the merge would write conflict markers), and its warnings in
the future tense, starting with ``dry run:``. The directory is left byte for
byte as it was. With ``--json``, ``files`` is empty and ``would_write`` maps
each file the run would change to ``written``, ``merged``, ``conflicted`` or
``deleted``, the key every dry run has:

.. code-block:: console

   $ besser regenerate python library.py -o out --dry-run
   Dry run: nothing was written.
   Regenerating out with the 'python' generator would change 1 file (1 merged):
     merged  out/classes.py
   warning: dry run: the model's changes would be merged into your edits; a clean merge can still break, so run your tests: out/classes.py

``generate --keep-edits`` is this command; see :ref:`besser generate <cli-generate>`.

The record names the BESSER version that wrote it (``besser_version``). When
another version regenerates the directory, a note says so (``out was generated
with BESSER 8.9.2 and this is BESSER 8.9.3``): a generator can change between
versions, and a file then changes without the model having changed.

``regenerate`` takes the same ``--option`` and ``--use`` as ``generate``. Give
the same options on every run: a different option changes the output like a
model change does. A switch that you leave out is off, and the files it added
(``containerization``) are removed. A ``backend`` or ``web_app`` keeps its routes
and files until you agree: see :ref:`backend-lean`.

**Sign-in is the exception:** a ``backend`` or ``web_app`` that asks people to sign in goes on doing so when you leave
``accounts`` out, with ``regenerate``, ``generate --force``, ``generate --keep-edits`` and ``build``, and a warning says so.
``--option accounts=false`` turns it off: everybody who reaches the app can then read and change its data.

**Options that name folders and files are kept** when you leave them out, also
in ``besser.toml``: ``project_name`` and ``app_name`` (``django``), ``app_name``
and ``package_name`` (``spring``), ``sql_dialect`` (``sql``), ``mode``
(``jsonschema``) and ``generation_type`` (``pytorch``, ``tensorflow``). A note
names them. To rename a project, give the new name; the files nobody edited move
to it:

.. code-block:: console

   $ besser regenerate django library.py -o site
   note: site was generated with project_name=proj, app_name=core: kept, as you gave no other value
   Regenerated site with the 'django' generator (2 written):
     written  site/proj/core/admin.py
     written  site/proj/core/models.py

When the directory has no record and holds several projects or files these
options could mean, the command stops with status 2 and lists them.

The command is refused with status 2, and nothing is written, when:

* the generator does not take part (``besser generators`` lists those that
  do): its output differs from run to run for one model. Supabase, Flutter,
  Terraform and Docker Compose do not;
* ``pygit2`` is not installed and a file you edited also changes in the new
  output: the error names the files and gives the ``pip install`` line above.
  Without edits to merge (a second ``besser build``, or a model change in files
  nobody edited) the command needs no ``pygit2``;
* ``-o`` names a file, or a path under one (``out is a file: -o takes a
  directory``, ``out/api cannot be created: out is a file``);
* the directory holds the output of another generator, a Spec-Driven Agent
  app, or conflict markers of the last run.

``besser generate`` and a regenerated directory: ``generate`` refuses a
directory holding ``.besser_generated.json`` and prints the ``regenerate``
command to run. With ``--force`` it overwrites the hand edits and writes a
fresh record of what it wrote.

.. _cli-build:

``besser build``
----------------

A project usually has several outputs, each with its generator, directory and
options. ``besser.toml`` lists them once, and ``besser build`` generates them
all (``besser schema config`` prints this example):

.. code-block:: toml

   # besser.toml: what 'besser build' generates. Paths are relative to this file.

   model = "model.py"              # the model file every output reads, unless it names its own
   test = "python -m pytest -q"    # optional: what 'besser apply' runs after the build (no shell)
   test_timeout = 600              # optional: seconds before 'besser apply' stops the tests (default 600)
   frontend_check = true           # optional: false stops 'besser apply' type-checking and building a frontend

   [output.api]                  # one table per output; 'besser build api' builds this one alone
   generator = "backend"           # a generator id ('besser generators' lists them)
   dir = "generated/api"           # where its code goes
   options = { http_methods = ["GET", "POST"] }   # the generator's options, typed

   [output.db]
   generator = "sqlalchemy"
   dir = "generated/db"
   model = "other_model.py"        # optional: this output's own model file
   use = ["library_model"]         # optional: the model to read when the file holds several of a kind
   options = { dbms = "postgresql" }
   overwrite = false               # optional: true regenerates from scratch, discarding edits made in dir

   [generator.mine]                # optional: a generator of your own, usable as generator = "mine"
   class = "my_generators.api:ApiGenerator"   # a GeneratorInterface: (model..., output_dir=None, **options)
   path = "tools"                  # optional: the folder to import it from (default: the installed packages)
   models = ["domain", "gui"]      # optional: the models its constructor takes, in order (default ["domain"])
   label = "our API layer"         # optional: what 'besser generators' says it generates
   options = { strict = { type = "boolean", default = false } }   # optional: its options, as JSON Schema properties

.. code-block:: console

   $ besser build
   [api] backend: model.py -> generated/api: ok
     Generated 13 files in generated/api with the 'backend' generator:
       ...
   [db] sqlalchemy: model.py -> generated/db: ok
     Generated 1 file in generated/db with the 'sqlalchemy' generator:
       generated/db/sql_alchemy.py
   OK: 2 outputs, 0 failed
   note: api: recorded the output in generated/api/.besser_generated.json: ...
   note: db: recorded the output in generated/db/.besser_generated.json: ...

Each output is built as the two commands above build it:

* into a missing or empty directory, as :ref:`besser generate <cli-generate>`;
* into a directory that holds something, as :ref:`besser regenerate
  <cli-regenerate>`: the model's changes are merged into the edits made there.
  One that holds other files and no record of generated code is refused (exit
  status 2): give the output another ``dir``, or adopt the folder if BESSER did
  generate it. The hand-written file a build loads (``extensions.py``) may be
  there first;
* with ``overwrite = true``, as ``besser generate --force``, every time. A
  generator that does not support ``regenerate`` needs it for a second build,
  and the error says so.

When ``besser.toml`` gives a generated backend another folder, the build moves
the old one there first, with your ``extensions.py`` and edits in it, and points
the ``conftest.py`` of ``besser init`` at it. So a ``backend`` output becomes a web
app by changing its ``generator`` and its ``dir`` to ``web_app``:

.. code-block:: console

   $ besser build
   OK: 1 output, 0 failed: [backend] moved backend/ to web_app/backend/; Regenerated web_app with the 'web_app' generator (64 written, 1 deleted)

The old folder is the one the ``.ignore`` block lists from the last build; one
that cannot be moved, as the new one has a backend already, is named in a warning.

``besser build api db`` builds the outputs named; ``-c FILE`` reads another
file than ``besser.toml`` in the current directory. Beside a ``besser.toml``,
it writes its outputs and nothing more: the backend folder, ``conftest.py``,
the ``.ignore`` block and the agent guide are those of ``besser.toml``. ``--dry-run`` writes
nothing and reports what each output would write. An output that fails does
not stop the others, and the exit status is the worst output's. An unknown
key, a value of the wrong type, a missing ``generator``, ``dir`` or model, a
path that starts with ``~``, or a ``dir`` another output has is exit status 2,
naming the file and the table. With ``--json``, ``outputs``
holds, per output, its ``name`` and the whole object of the ``generate`` or
``regenerate`` run that built it; ``errors``, ``warnings`` and ``notes`` repeat
their messages, each starting with the output's name, and ``files`` lists all
the files written. When the project's ``.ignore`` has the block
:ref:`besser init <cli-init>` writes, ``build`` updates it to the outputs of the
file (and lists it in ``files``).

Every file a generator writes for ``build``, ``generate`` and ``regenerate``
starts with a comment that says it is generated and where hand-written code goes
instead, for the languages whose comments BESSER knows (Python, TypeScript,
JavaScript, Java, SQL, CSS, YAML, ...; not JSON or plain text):

.. code-block:: python

   # Generated by BESSER: edit the model, not this file. Custom code goes in extensions.py.

That is the ``backend`` generator's line. ``web_app`` names
``backend/extensions.py`` in its backend's files and
``frontend/src/extensions.tsx`` in its frontend's, ``react`` names
``src/extensions.tsx`` in its TypeScript and CSS files; the others end it with
``Custom code goes outside this folder.``

``.besser_generated.json`` in the output directory lists every generated file.
The ``backend`` generator (and the backend of ``web_app``) loads
``extensions.py`` from beside ``main_api.py``: see
:doc:`generators/backend`. For the other generators, hand-written code lives
outside the output directory and imports the generated code. Either way it
survives every ``build``. A directory generated before the header existed
adopts (``regenerate --adopt``) without reading the header as an edit.

.. _cli-plan:

``besser plan``
~~~~~~~~~~~~~~~

Shows what ``besser build`` would make, and why, and writes nothing. It takes the same outputs and ``-c FILE``:

.. code-block:: console

   $ besser plan
   Dry run: nothing was written.
   [backend] backend -> backend
     Left out by the options, and kept until you set remove_left_out = true in them:
       POST /book/bulk/
       ...
     17 files:
       unchanged  backend/API.md          docs: how to run it, or what its routes are
       ...
     40 routes:
       GET        /book/                  every class: create, read, update, delete and search
       ...
     6 packages:
       fastapi    serves the API
       ...

What an option leaves out of an app that is there comes first. ``build`` keeps it, with a warning, until you set
``remove_left_out = true`` in the options of the output; ``plan`` then lists it under "Would be taken out".
:ref:`Terse output <cli-terse>` gives each reason once, with what it is the reason of, and counts the unchanged files;
``-v`` prints the table above. With ``--json``,
``outputs`` holds, per output, its ``files``, ``routes``, ``packages``, ``kept`` and ``removed``.

.. _cli-own-generator:

A generator of your own
~~~~~~~~~~~~~~~~~~~~~~~

A ``[generator.NAME]`` table of ``besser.toml`` makes a generator that is not
one of BESSER's usable by that name in the project: as the ``generator`` of an
output, in ``besser generate NAME`` and ``besser regenerate NAME``, and listed
by ``besser generators``. The model commands, ``build`` and ``apply`` work on
it as on BESSER's own, so a project keeps one command line whatever writes its
code.

.. code-block:: toml

   [output.app]
   generator = "mine"
   dir = "generated"

   [generator.mine]
   class = "my_generators.api:ApiGenerator"
   path = "tools"
   models = ["domain", "gui"]

``class`` is ``package.module:ClassName``, a subclass of
``besser.generators.GeneratorInterface`` whose constructor takes the models
``models`` lists, in order, then ``output_dir`` and the options as keyword
arguments. It is imported from ``path`` (a folder, relative to the file) when
given, else from the installed packages, and only when the generator is used:
``build``, ``apply``, ``generate`` and ``regenerate`` run it, and ``besser model``
and ``info --class`` ask it about a ``.py`` model, as described below. ``generators``,
``guide``, ``init``, ``new`` and ``info`` of a ``.json`` model never import it.
``options`` declares the options an output may set, as JSON Schema properties:
a ``type`` of ``boolean``, ``integer``, ``string`` or ``array`` (with
``items = { type = ... }``), and optionally ``default``, ``description`` and
``enum``; an option it does not declare is refused. The name cannot be that of one of BESSER's generators. A
class that does not import, or is not a generator, is reported by the command
that uses it (exit status 2).

Two attributes of the class tell ``besser`` what its own generators say of
themselves:

- ``regenerable = True``: the output is the same from run to run, so
  ``build`` and ``apply`` merge a model change into a folder that was edited
  (see :ref:`cli-regenerate`). Without it they generate into an empty folder
  only, or over it with ``overwrite = true``.
- ``agent_guide``: Markdown for the guide in ``AGENTS.md`` (see
  :ref:`cli-agents`), in place of the lines on BESSER's backend and web app:
  where hand-written code goes, what the generated API looks like. ``{dir}``
  is replaced by the output's folder. A project whose outputs all bring their
  guide gets those texts alone; one that mixes them with BESSER's generators
  gets BESSER's guide, then theirs. A build writes it, as it imports the class:
  before the first one ``AGENTS.md`` and ``besser guide`` have BESSER's guide.
  ``besser build NAME`` runs no other generator of the project: when there is
  one, the guide in ``AGENTS.md`` stays as it is, with a warning that it can be
  out of date. ``besser build`` without a name brings it up to date.

Two optional class methods let the generator answer the commands that run
before a build. Both have a default on ``GeneratorInterface`` (no check,
nothing to say), so a generator written without them works as before. They
take the options of the output as keyword arguments, as the constructor does.

- ``check_model(*models, **options)`` returns what the generator cannot
  generate from the models (those its constructor takes, in order), one
  message per problem, and an empty list when it generates all of it.
  ``besser model`` calls it on the model a change would leave, for the
  outputs that read the edited file: a change that adds a problem is refused
  (exit status 1, nothing written), with the generator's message, instead of
  being accepted and then refused by the next ``apply``. A problem the model
  already had does not stop a change (so a command can still repair the
  model); it is repeated as a warning. A check that raises is a warning too,
  and the change is made.
- ``describe_class(model, class_, **options)`` returns what the generator
  writes for one class, for ``besser info --class`` on the ``.py`` model its
  output names: lists of short texts by
  label, such as ``{"routes": ["GET /book/"], "code": ["models.Book"]}``
  (routes as ``"METHOD /path/"``), or ``None``. See ``besser info`` above for
  how they are printed.

.. code-block:: python

   class ApiGenerator(GeneratorInterface):
       ...

       @classmethod
       def check_model(cls, model, strict=False):
           return [f"class {c.name}: methods are not generated; write the behaviour in custom/backend.py"
                   for c in model.get_classes() if c.methods]

       @classmethod
       def describe_class(cls, model, class_, strict=False):
           x = class_.name.lower()
           return {"routes": [f"POST /{x}/", f"GET /{x}/", f"GET /{x}/{{id}}/"],
                   "code": [f"models.{class_.name} (from app import models)"]}

The generators are those of the ``besser.toml`` of the current directory;
``build`` and ``apply`` read those of ``-c FILE``. ``path`` is searched after
the installed packages, so a module there cannot stand in for one of Python's
or BESSER's. The web editor, the Spec-Driven Agent and ``besser mcp`` do not
offer them.

.. _cli-apply:

``besser apply``
----------------

.. code-block:: console

   $ besser apply
   OK: 1 output, 0 failed: [backend] backend is up to date with model.py: no file changed; tests: 12 passed in 0.41s
   $ besser apply                   # a test module that does not import
   E     File "/home/me/shop/backend/extensions.py", line 2
   E       x = (
   E           ^
   E   SyntaxError: '(' was never closed
   ERROR tests/test_api.py
   !!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
   1 error in 0.47s
   FAILED: tests (exit status 2); build OK: 1 output, 0 failed: [backend] backend is up to date with model.py: no file changed

The one command to run after a model change: ``besser build`` for every output
(each model is validated first, and nothing is generated from a model with
errors), then, when the build succeeded, the ``test`` command line of
``besser.toml``, run from its folder without a shell and with no standard
input (a leading ``python`` is the interpreter running ``besser``; on Windows a
backslash in it separates folders, as in ``.venv\Scripts\python -m pytest``). It prints
one line when everything passes, and that line always ends with what the tests
did: their last output line, ``tests: none collected`` (pytest found no test),
or ``tests: none (set 'test' in besser.toml)`` when there is no ``test`` key.
When the tests fail it prints only the failing tests, then a line starting with
``FAILED: tests (exit status N)`` (said once: no ``error:`` line follows;
``--json`` has the test command in ``errors``), and exits with status 1: for the first three failing tests of
pytest, the line that failed and what it raised, then pytest's short test
summary (one line per failing test with its first error line, then the counts,
preceded by pytest's first ``E`` lines, or by what it says of a module it cannot
collect, about 600 bytes, when a test module does not import, so the cause and
its file are shown), else the lines that
name a failure (``FAILED``, ``ERROR``, ``FAIL:``, ``not ok``; under unittest's
``FAIL:`` and ``ERROR:``, the exception line of its traceback) and the last line,
else the last 40 lines of the output. Colour codes are removed first. Two outputs with
``tests = true`` cannot share a pytest run (their modules have the same names; with
``--import-mode=importlib`` the second suite would test the first backend): ``build`` warns, with what
to change in ``besser.toml``. A
conflict left by the build says to resolve the markers, then run ``besser apply``
again.

The tests run for at most ``test_timeout`` seconds (600 when ``besser.toml``
does not set it), so a test command that starts a server or waits for input
does not block ``apply`` for ever. The command runs in a process group of its
own (a process tree on Windows); past the limit, it and every process it
started are stopped, and ``apply`` prints one line,
``FAILED: the tests timed out after N s (test_timeout in besser.toml) ...;
build ...``, and exits with status 1. The build's files and notes are kept, as
when the command cannot be started.

Between the build and the tests, ``apply`` checks the frontend of every
output that has one (a ``package.json`` beside a ``tsconfig.json`` in the
output's ``dir`` or in its ``frontend`` folder, as ``web_app`` and ``react``
write): the TypeScript compiler without output, then a Vite build into a
temporary folder, both run from the packages installed in that frontend. A
page that no longer compiles or imports a name that does not exist would show
blank in the browser while every backend test passes; here it fails the
command:

.. code-block:: console

   $ besser apply
   OK: 1 output, 0 failed: [web_app] web_app is up to date with model.py: no file changed; frontend: ok; tests: 6 passed in 0.53s
   $ besser apply                   # one brace too many in a page
   src/pages/Activities.tsx(168,21): error TS1005: ')' expected.
   src/pages/Activities.tsx(170,3): error TS1128: Declaration or statement expected.
   FAILED: frontend type-check in web_app/frontend (exit status 2); tests not run; build OK: 1 output, 0 failed: [web_app] web_app is up to date with model.py: no file changed

It prints the first 12 error lines, then the ``FAILED`` line, exits with
status 1 and runs no test. Each check has ``test_timeout`` seconds. A frontend
whose packages are not installed (no ``node_modules``) is not checked and the
result line says so (``frontend not checked: no packages in ...``): run
``npm install`` there once. From then on ``apply`` installs what a build adds to
``package.json``, such as Recharts with the first chart, and a dev server that
runs starts again with it. ``frontend_check = false`` in
``besser.toml`` turns the check off, not that installation.

A function in ``extensions.py``, or imported there, that is written as a rule of a class the model does not have,
such as ``check_Invoice`` after ``rename Invoice Bill``, never runs. The result line names it with its file and
line, and so do the ``notes`` of ``--json``, until it has the name of a class or is gone. It changes neither the tests nor
the exit status: a helper with such a name can stay. See :ref:`backend-record-functions`. When the tests do not find a
Python package that the app needs by now, the report has the command that installs it.

``-c FILE`` reads another configuration file. ``--json`` is the object of
``build`` with ``command`` ``apply``, ``frontend`` (the checks run, up to the
first that failed: ``dir``, ``check``, ``exit_code``, ``output``; ``null``
when none ran) and ``test``: its ``command``,
``exit_code`` (``null`` when the tests timed out), ``timed_out``,
``output_tail`` (the last lines, up to where they were stopped) and
``failing`` (the tests pytest's summary names), or ``null`` when no test ran.

``besser convert``
------------------

Converts between the two model file formats. The direction follows the file
extensions:

.. code-block:: console

   $ besser convert library.py -o library.json     # B-UML -> editor project
   Converted library.py (1 model) to library.json
   $ besser convert library.json -o library.py     # editor export -> B-UML

``library.json`` has the format of an editor project export, so the editor
imports it as a project. The ``.py`` output is the B-UML code the editor's own
export writes. Both outputs depend on the model alone: converting the same model
again writes the same bytes, so a model under version control shows no change
until the model does. The ids of a ``.json`` output (project, diagrams,
elements) are derived from a hash of what the project holds, not of how its
``.py`` file is written, so ``.json`` -> ``.py`` -> ``.json`` gives the same file
back when the round trip keeps everything (see the limits below); its times
(``createdAt``, ``lastUpdate``, ``exportedAt``) are fixed at
``1970-01-01T00:00:00+00:00``;
the editor's own import still gives each import fresh ids and the current time.
The project takes the input file's name, so ``besser new`` of the same kind
under the same file name also writes the same file. An existing output file is overwritten,
except one ``convert`` reads: the input itself, or a Python file of the folder ``--from code`` reads that
is not a B-UML model (exit status 2). With ``-`` as the
input, the direction follows the output's extension and what standard input
holds. ``-o`` names a file: a directory there, or a file at one of its parents,
is exit status 2 (``out/library.json cannot be created: out is a file``).

Every model of the file is converted. ``--use NAME`` converts the one of that
name (repeat it for several), such as the class diagram to write as PlantUML
from a file that holds two:

.. code-block:: console

   $ besser convert project.json -o shop.puml --use Shop

**Importing another notation.** The same command turns a file that is not
B-UML into a model, written as ``.py`` or ``.json``. The notation follows the
input's extension, or ``--from`` when the extension does not say. These files
are read as data by BESSER's importers: nothing in them is executed, and no
import calls a language model or the network. (A :doc:`picture of a class diagram
<cli/image_import>` is read by a language model, only with ``--from image``.)

.. list-table::
   :header-rows: 1
   :widths: 14 26 60

   * - ``--from``
     - Extensions
     - What is read
   * - ``plantuml``
     - ``.plantuml``, ``.puml``, ``.pu``
     - A :doc:`PlantUML class diagram <buml_language/model_building/plantuml_structural>`,
       as a domain model. A syntax error is exit status 2 with its line and column.
   * - ``drawio``
     - ``.drawio``
     - A draw.io (diagrams.net) UML class diagram, as a domain model.
   * - ``csv``
     - ``.csv``
     - CSV files with a header row, as a domain model: a class per file, its
       columns as attributes, and an association where a column names another
       file's id (``author_id``). Of a file with a header row only, the types are not
       known: keys are read as numbers, the other columns as text, and a warning
       says so. The only format that takes several inputs.
   * - ``rdf``
     - ``.ttl``, ``.owl``, ``.rdf``, ``.nt``, ``.n3``
     - An OWL / RDF / SHACL file, as a knowledge graph.
   * - ``sdmx``
     - (name it)
     - An SDMX-ML 2.1 structure message, a downloaded ``.xml`` file, as a
       domain model.
   * - ``code``
     - (name it; a directory)
     - Python code: its SQLAlchemy models, Django models, Pydantic models and
       dataclasses, as a domain model. The sources are parsed, not run.
       The length of a text is kept (``String(80)``, ``CharField(max_length=80)``,
       ``Field(max_length=80)``), except 255 on a Django field and on a SQLAlchemy
       primary key or unique column: BESSER writes it there for a text without a
       maximum length. Defaults that are a value, unique columns (as an OCL ``isUnique``
       constraint), the names relationships give both ends and ``cascade="all, delete-orphan"``
       (a composition) are kept. A key the server assigns (an integer key named ``id`` or
       ``..._id``, an identity column, a generated UUID) is no attribute: the generated code has its
       own ``id``. A natural key (a text, a ``year``, ``autoincrement=False``) stays the id of its
       class. A list (``List[str]``, ``Mapped[list[str]]``) is an attribute of several values.
       What the model has no place for is named in one warning per kind: a second class of the same
       name, types such as ``Dict`` (they become text), check constraints,
       unique constraints over several columns, computed defaults, deletes that cascade, properties
       and methods, the values of enumeration literals, routes, table names.

.. code-block:: console

   $ besser convert library.plantuml -o library.py
   Converted library.plantuml (1 model) to library.py
   $ besser convert author.csv book.csv -o books.py
   $ besser convert src/ -o model.py --from code
   $ besser convert ontology.ttl -o graph.py                     # a knowledge graph
   $ besser convert ontology.ttl -o model.py --class-diagram     # its class diagram
   $ besser convert graph.py -o graph.ttl                        # back to RDF

``--class-diagram`` writes, for each knowledge graph of the input (imported, or
of a ``.py`` or ``.json`` model file), the class diagram derived from it:
classes, attributes, associations and OCL constraints. A knowledge graph is
also written as RDF: ``-o`` with ``.ttl`` (Turtle), ``.owl`` or ``.rdf``
(RDF/XML). The file declares the classes and properties of the graph and gives
the labels. What RDF has no place for (a literal no edge reaches, an edge label
that is not the name of its IRI, two nodes of one IRI) is named in a warning. An
import is not validated: run ``besser validate`` on the result.
What an importer could not take (a draw.io edge whose end is missing, a Python
file with a syntax error or larger than 512 KB, the Python files past the code
import's cap of 2000) is a warning of the result.
An input that gives no model (an RDF file with no triple, a CSV or code import
with no class) is exit status 2, and a class diagram derived with no class or
enumeration is left out with a warning, or, when no graph gives one, is exit
status 1; nothing is written then.

``--dry-run`` converts into a scratch file, so it fails and warns as the real
conversion would, and says whether the output would be created, overwritten,
or left as it is because it holds the same. Nothing is written (``would_write``
in the JSON output):

.. code-block:: console

   $ besser convert library.py -o library.json --dry-run
   Dry run: nothing was written.
   Converting library.py (1 model) would create library.json

Both directions reuse the editor's converters, so they share their limits:

* The editor has no diagram for a Terraform ``deployment`` model or a feature
  model; converting to JSON leaves them out and says so in a warning. A file
  that holds nothing else is not converted (exit status 2, no file written):
  the project would hold no model. RDF, likewise, is written from a knowledge
  graph only, and a file that holds none is refused.
* A model keeps its name: the JSON carries it as its diagram's title (a
  ``DomainModel`` named ``Library`` is the class diagram ``Library``), and the
  conversion back names the model after the title. The variable it was bound to
  does not survive: the ``.py`` output binds each model to a variable named
  after its kind (``domain_model``, ``object_model``, ``sm``, ``agent``,
  ``gui_model``, ...). Name the model, not the variable, in ``--use`` and in
  ``besser.toml``'s ``use``, and both keep working after a round trip.
* A model written in Python has no layout: the converter computes the
  positions of its elements.
* What a diagram cannot draw is not in the JSON: a state machine transition's
  condition (``with_condition``), the names of a quantum circuit's registers
  (the editor has one of qubits, ``q``, and one of classical bits, ``c``), a
  BPMN lane whose process is in no pool, the name of a BPMN process, an agent's
  configuration properties, a GUI model's package, version and module names. Of
  a class diagram: the multiplicity of an attribute, a read-only class, a
  synonym, the description of an attribute, an enumeration, an association end or
  the model. A warning names the elements, and the options, that are lost. Keep the ``.py`` file as the
  source when a model uses them.

``besser completion``
---------------------

Prints a completion script for bash, zsh or fish on standard output. Load it
from the shell's start-up file:

.. code-block:: console

   $ eval "$(besser completion bash)"     # in ~/.bashrc
   $ eval "$(besser completion zsh)"      # in ~/.zshrc, after compinit
   $ besser completion fish > ~/.config/fish/completions/besser.fish

The script completes the command names (zsh and fish show each one's help),
every option of the command being typed, the values of an option with fixed
choices, the generator ids after ``generate`` and ``regenerate``, model files
(``.py`` and ``.json`` first, and directories), a directory after ``-o`` of
``generate`` and ``regenerate`` and a file after ``-o`` of ``convert``.

It is generated from the command's own argument parser, so it follows the
installed version of BESSER. The generator ids are written into the script:
print it again after installing a version that adds a generator. With
``--json`` the object holds ``shell`` and ``script``, the text printed without
it.

.. _cli-json:

JSON output and exit status
---------------------------

With ``--json``, standard output is exactly one JSON object: indented on a
terminal, on one line otherwise (a program or an agent reads it). ``besser schema
result`` prints its JSON Schema, and the test suite checks every command's
output against it. These keys are on every command and are stable:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Value
   * - ``ok``
     - ``true`` when the exit status is 0.
   * - ``command``
     - The command that ran, ``version`` for ``--version``. A usage error names
       the command it is about; ``command`` is empty only when the arguments
       did not parse and name no command.
   * - ``exit_code``
     - The exit status: 0, 1 or 2 (see below).
   * - ``errors``
     - List of messages. For ``validate``, each starts with the model's name
       (after the file's, when several files are given).
   * - ``warnings``
     - List of messages; they never make ``ok`` false, except with ``--strict``.
   * - ``notes``
     - List of messages about what the command chose on its own: which model of
       several it read, that it recorded its output, which ``.py`` files a
       directory search skipped. Without ``--json`` they are ``note:`` lines on
       standard error; ``--quiet`` drops them.
   * - ``files``
     - The files the command wrote, as paths relative to the working directory
       (absolute when the path you gave was), under ``-o`` for ``generate`` and
       ``regenerate``. For ``regenerate``: the written, merged and conflicted
       files. Always empty with ``--dry-run``.

Each command adds its own:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Command
     - Keys
   * - ``validate``
     - ``model_files``: the files checked, directories expanded; ``results``:
       per file its ``file``, ``ok``, ``exit_code``, ``errors``, ``warnings``
       and ``models``; ``models``: every file's models in one list, per model
       its ``file``, ``name``, ``kind``, ``type``, ``validated``, ``errors``
       and ``warnings``; ``skipped``: per file a directory search left out,
       its ``file`` and ``reason``; ``diagnostics``: every error and warning
       with its ``severity``, ``file``, ``model``, ``message`` and ``line``.
   * - ``info``
     - ``model``, ``models`` (each with ``current``: the diagram the editor
       project marks as current; for a domain model also ``constraints`` and
       ``backend_endpoints``) and ``generators``; with ``--class``, ``model``
       and, in their place, ``classes``: per domain model holding it, the class's ``model``,
       ``name``, ``is_abstract``, ``parents``, ``attributes``,
       ``inherited_attributes``, ``methods``, ``ends``, ``inherited_ends``,
       ``constraints``, ``backend_endpoints``, ``backend_code``,
       ``backend_answers`` (what each route answers) and ``pages``
       (the screens with a table of the class); in a project with a
       generator of its own that describes the class, also ``generators``
       (generator id -> label -> texts).
   * - ``model``
     - ``model``, the file, and ``changes``: what each operation did (empty
       when nothing was written).
   * - ``generators``
     - ``generators``: per generator its ``id``, ``summary``, ``category``,
       ``models``, ``options`` and ``supports_regenerate``.
   * - ``generate``
     - ``generator``, ``model``, ``output_dir``, ``dry_run`` and ``recorded``
       (whether ``.besser_generated.json`` was written), ``used`` (model kind ->
       the name of the model read); with ``--dry-run``, ``would_write``: path ->
       ``new``, ``changed`` or ``unchanged``, the record left out (``recorded``
       then says whether the run would write it).
   * - ``regenerate``
     - ``generator``, ``model``, ``output_dir``, ``dry_run``, ``used``,
       ``adopted``, and one list of paths per outcome:
       ``written``, ``merged``, ``conflicted``, ``deleted``,
       ``kept_removed_from_model``, ``kept_as_yours``, ``not_restored``,
       ``not_merged`` and ``differs_from_model`` (the fields of ``RegenerationReport``); with
       ``--dry-run``, ``would_write``: path -> ``written``, ``merged``,
       ``conflicted`` or ``deleted``.
   * - ``new``
     - ``model``, the file written, and its ``kind``; with ``--list``,
       ``kinds``: per kind its ``kind``, ``summary``, ``generators`` and
       ``editor_diagram``.
   * - ``schema``
     - ``topic``; ``topics`` without one; ``description`` for a model kind
       (and ``project``); ``schema`` for ``project`` and ``result``;
       ``example`` for ``config``, ``operations`` (each ``operation``,
       ``summary`` and ``model``) for ``operations``.
   * - ``build``
     - ``config``, ``dry_run`` and ``outputs``: per output its ``name`` and
       the object of the run that built it.
   * - ``apply``
     - The keys of ``build``, and ``test``: ``command``, ``exit_code``
       (``null`` when the tests timed out), ``timed_out``, ``output_tail``
       (the last lines of its output) and ``failing`` (the tests pytest's
       short summary names), or ``null``.
   * - ``init``
     - ``folder`` and ``kind``.
   * - ``guide``
     - ``guide``: the text ``AGENTS.md`` gets, or that of ``topic``.
   * - ``convert``
     - ``input`` (the first of ``inputs``), ``inputs``, ``output``,
       ``dry_run`` and ``models`` (per model written its ``name``, ``kind``
       and ``type``); with ``--dry-run``, ``would_write``, as for ``generate``.
   * - ``run``, ``migrate``, ``view``, ``open``, ``push``, ``spec-driven``
     - ``besser schema result`` lists them, each with its meaning.
   * - ``completion``
     - ``shell`` and ``script``.
   * - ``--version``
     - ``version`` (``command`` is ``version``).
   * - ``mcp``
     - None. Standard output is the protocol while it serves, and nothing is
       printed after the session ends. A failure before serving (the MCP SDK
       is not installed, ``--root`` is not a directory) is the usual
       ``"ok": false`` object, exit status 2.

``generate --keep-edits`` prints what ``regenerate`` prints, ``command``
included. A model file is ``model`` on every command that reads one, except
``model_files`` (a list) on ``validate``, which reads several, and ``input``
and ``output`` on ``convert``.

.. code-block:: console

   $ besser validate library.py --json
   {
     "ok": true,
     "command": "validate",
     "exit_code": 0,
     "errors": [],
     "warnings": [],
     "notes": [],
     "files": [],
     "model_files": ["library.py"],
     "models": [
       {"file": "library.py", "name": "library_model", "kind": "domain", "type": "DomainModel",
        "validated": true, "errors": [], "warnings": []}
     ],
     "results": [
       {"file": "library.py", "ok": true, "exit_code": 0, "errors": [], "warnings": [],
        "models": [{"file": "library.py", "name": "library_model", "...": "as in models"}]}
     ],
     "skipped": [],
     "diagnostics": []
   }

(Shortened: the command prints one key per line.)

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Exit status
     - Meaning
   * - 0
     - Success.
   * - 1
     - The command ran and failed: validation errors (or warnings with
       ``--strict``), a generator that raised or wrote nothing, a conversion
       that failed, conflicts left by ``regenerate``, a ``besser model`` change
       that would make the model invalid, tests that fail or time out in
       ``apply``.
   * - 2
     - The command could not run: bad arguments, an unknown generator or
       option, a model file or ``besser.toml`` that does not load, an output
       directory that ``generate`` or ``regenerate`` refuses, a ``besser model``
       change that does not apply. Nothing was generated. A usage
       error is also a JSON object when ``--json`` is given.

Standard output carries the result only. Whatever a model file or a generator
prints while it runs, and the log messages of BESSER, go to standard error.
Without ``--json``, error and warning lines go to standard error too, except
those ``validate`` lists under each model in its report.

.. _cli-mcp:

``besser mcp``
--------------

``besser mcp`` runs a `Model Context Protocol <https://modelcontextprotocol.io>`_
server on standard input and output, so an MCP client (an AI coding agent)
calls the commands as tools instead of running them in a shell. It needs the
MCP SDK:

.. code-block:: console

   $ pip install "besser[mcp]"
   $ besser mcp --root .

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - Effect
   * - ``--root DIR``
     - The directory the tools read and write (default: the current directory).
   * - ``--exec-py``
     - Lets the tools load B-UML ``.py`` model files, which executes them, and
       lets ``validate`` with ``ocl`` evaluate the invariants of editor JSON (see
       :ref:`OCL constraints <cli-ocl>`). Without it the tools load editor
       ``.json`` exports only, and only parse their OCL constraints and check
       their value ranges.

The tools are ``new``, ``schema``, ``validate``, ``info``, ``model``, ``generators``,
``generate``, ``regenerate`` and ``convert`` (``besser build`` is not one: a
client passes each output's arguments itself). ``model`` takes ``operations``, a list of
changes written as after ``besser model`` (``schema`` with the topic ``operations``
lists them), and needs ``--exec-py``, since it edits ``.py`` models. ``run``, ``migrate``, ``push``, ``open``, ``view``,
``spec-driven`` and ``--from image`` are not offered. Each takes the command's arguments by name
(``generate``: ``generator``, ``model``, ``output_dir``, and optionally
``options``, ``use``, ``force``, ``dry_run``; ``validate`` takes ``paths``, a
list, where the others take one ``model``) and returns the command's
:ref:`--json object <cli-json>`, as structured content and as JSON text; the
result is flagged as an error when ``ok`` is false. ``options`` is an object,
``{"dbms": "postgresql"}``, or a list of ``"name=value"`` strings as
``--option`` takes them. ``tools/list`` gives each tool's input schema.

The object is worded for the client: its paths (``files``, ``model``,
``output_dir``, ``model_files``, the keys of ``would_write`` and the paths in
messages) are relative to ``--root``, as the client gives them, and a message
that names a command-line flag names the tool argument instead (``force:
true`` for ``--force``, the ``use`` argument for ``--use NAME``, the
``regenerate`` tool with its arguments as JSON for ``'besser regenerate ...'``).
A symbolic link loop in a folder is skipped, as the command skips it.

The server confines the tools:

* every path is resolved, ``..`` and symbolic links included, and refused
  unless it is inside ``--root``; so is a folder holding a symbolic link that
  leads out of it, and the ``config_file`` of a cluster, which the ``terraform``
  generator copies;
* ``-`` (standard input) is not a model file: standard input is the protocol;
* a ``.py`` model is refused unless the server was started with ``--exec-py``;
* ``generate`` refuses a non-empty ``output_dir`` unless ``force`` is true,
  as the command does;
* ``model`` refuses the ``--code`` of a reply, a state or a body and the
  ``--condition`` of a transition: they are functions of the model file, which
  the next load would execute.

.. warning::

   With ``--exec-py``, ``--root`` is not a security boundary. A ``.py`` model
   runs inside the server process, with your permissions, and can read, write
   or run anything you can; the confinement above only covers the paths the
   tools are given. Start the server with ``--exec-py`` only on model files you
   trust. With it, ``validate`` and ``info`` are not marked read-only, so a
   client that approves read-only tools on its own asks before running them.

Everything a model file or a generator prints goes to the server's standard
error. Tools run one at a time. To add the server to Claude Code:

.. code-block:: console

   $ claude mcp add besser -- besser mcp --root /path/to/project

Other clients take the same command in their MCP configuration, for example:

.. code-block:: json

   {"mcpServers": {"besser": {"command": "uvx", "args": ["--from", "besser[mcp]", "besser", "mcp", "--root", "/path/to/project"]}}}

What the command leaves out
---------------------------

The command covers every model kind of B-UML, every registered generator and
every importer that reads a file as data. It leaves out, on purpose:

* a language model, except where you ask for one: :doc:`besser spec-driven run
  <cli/spec_driven>` and :doc:`convert --from image <cli/image_import>` call one with your
  own key, and no other command does. Writing a model from a conversation, mockup to
  GUI model and the LLM-assisted knowledge graph clean-up are in the web editor;
* the textual grammars whose reader builds Python code from the file and
  executes it (the :doc:`deployment <buml_language/model_building/deployment_grammar>`
  and :doc:`neural network <buml_language/model_building/nn_grammar>` grammars):
  write those models in B-UML (``besser new --kind deployment``, ``--kind nn``);
* fetching an SDMX structure from a provider's API (``convert --from sdmx``
  reads a downloaded file) and XLSX workbooks (export the sheet as CSV);
* deploying: ``besser push --render`` adds the file Render deploys from and prints the
  link that does it, and creates nothing on Render itself.

.. _cli-agents:

Using BESSER from a coding agent
--------------------------------

The command is built for AI coding agents (Claude Code, Cursor, Codex, ...)
as much as for people and CI jobs. The agent is the modeller: it writes the
B-UML model itself, and the command is its toolbox around the model. No command
calls a language model unless it is one of the two asked to (``spec-driven run``,
``convert --from image``). Every command asks nothing, reads
standard input only for ``-``, exits with 0, 1 or 2 with the same meaning
everywhere, names the file, the element and the line of an error, and takes
``--json`` (:ref:`one documented schema <cli-json>`).

What costs an agent is not the command but what it reads: every file, help
text and command output stays in its context and is read again on each later
turn of the session. So BESSER's defaults for coding agents are about what
the agent does not read: generated code, BESSER's documentation and sources,
and the model file.

The rules are what ``besser init`` (and ``besser new``) write to ``AGENTS.md``,
and what ``besser guide`` prints:

1. **Generated code is a black box.** The agent does not open, search or edit
   the generated folders, nor ``.besser_generated.json``. ``.ignore`` keeps them
   out of ripgrep's searches, and every generated file says in its first line
   that it is generated. What the generated ``backend`` does (its routes, the
   request bodies, which OCL constraints it enforces) is in ``besser guide api``.
2. **No documentation, sources or help.** The guide and its topics are the whole of
   what the agent needs; reading this page or BESSER's code costs more.
3. **``besser info model.py`` instead of the model file**: the classes,
   attributes (optional, defaults), enumerations, associations, constraints and
   the API's routes in a few hundred tokens; ``--class X`` gives one class with
   the generated names its custom code imports.
4. **``besser model`` to change the model**: one command per change (or one
   ``batch``), one line back, never a read of ``model.py`` nor a patch script.
5. **Then one command: ``besser apply``.** It validates, builds every output
   of ``besser.toml`` and runs its ``test`` command, and, off a terminal,
   prints one line when all of it passes, only the failing tests otherwise. No separate
   ``validate``, no ``--json``; output is :ref:`terse <cli-terse>` off a
   terminal anyway.
6. **Hand-written code never goes into a generated file**: the backend's goes
   in ``extensions.py``, which ``main_api.py`` loads (see
   :doc:`generators/backend`); anything else lives outside the generated
   folders and imports them. A build then never meets an edit, so it never
   conflicts, and ``--force`` or ``overwrite = true`` are never needed.
7. **Trust the build**: check behaviour with tests, not by reading the output.

.. code-block:: console

   $ besser init                    # model.py, besser.toml, conftest.py, AGENTS.md, CLAUDE.md, .ignore
   $ # edit model.py
   $ besser apply
   OK: 1 output, 0 failed: [backend] Generated 16 files in backend with the 'backend' generator; tests: 3 passed in 2.20s
   $ besser info model.py           # the model and its routes, when the agent needs them
   $ # write extensions.py and its tests; for each model change, one shell call:
   $ besser model add-attribute Contact source:str? && besser apply

The other commands remain for what the loop does not cover: ``--dry-run``
before a risky change, ``regenerate`` to keep edits made in generated code
when there are some, ``besser schema KIND`` and ``besser new --kind KIND``
the first time the agent writes a kind of model, ``convert`` to hand the model
to the editor, and ``besser validate -`` to check a model from standard input
before it is written to a file. An agent with MCP support can use
:ref:`besser mcp <cli-mcp>` instead of a shell.

In CI, ``besser validate models/ --strict`` fails the job on any error or
warning in the editor exports under ``models/`` (add ``--exec-py`` for the
``.py`` models there, and ``--ocl`` for their OCL constraints).

What an agent setup can do
~~~~~~~~~~~~~~~~~~~~~~~~~~

The rules above are what BESSER can do from its side; most of what an agent
reads depends on how the agent is run, not on BESSER. For people who set up an
agent for model-driven work:

- **A small, stable prefix.** Each API call re-sends the harness's system
  prompt and tool definitions, often the largest share of all tokens. A
  shorter system prompt, and only the tools the work uses (often a shell and a
  file editor), cut it. Keep the prefix identical between sessions so that it is
  read from the cache rather than written again.
- **Fewer calls.** Batch independent commands in one shell call (``besser
  model ... && besser apply``); put the checks that were done by starting a
  server and calling it with curl into the tests ``besser apply`` runs.
- **Notes written once.** A hard line cap on a notes file made the agent spend
  several calls at the end of a session counting and trimming lines. State the
  test helpers in the notes so that later sessions do not re-read the tests.
- **Short final answers**: the narration of each session is output, the most
  expensive kind of token.
- **A smaller model for mechanical model changes.** With ``besser model``, a
  change such as "add a field" or "rename a class" is one command and one
  ``apply``: a cheaper model can make it.

The `BESSER Skills <https://github.com/BESSER-PEARL/besser-skills>`_ teach an
agent to write B-UML; the command gives it a way to check and run what it
wrote.
