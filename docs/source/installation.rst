Install the Python library
==========================

BESSER requires Python **3.11 or newer**. CI tests Python **3.11 and 3.12**;
use one of those versions for the documented setup. Optional dependencies may
have additional platform or Python version constraints.

To run the web editor on your own machine instead, see :doc:`web_editor_all_in_one`.

Install from PyPI
-----------------

Create a virtual environment:

.. code-block:: console

   python -m venv .venv

Activate it in your shell:

.. code-block:: powershell

   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1

.. code-block:: bash

   # Linux or macOS
   source .venv/bin/activate

Install the latest published release:

.. code-block:: console

   python -m pip install besser
   python -c "from importlib.metadata import version; print(version('besser'))"

Continue with :doc:`start/first-model` to generate your first source file.

Install from source
-------------------

Use this path to test the integration branch or contribute a change:

.. code-block:: console

   git clone --branch development https://github.com/BESSER-PEARL/BESSER.git
   cd BESSER
   python -m venv .venv

Activate the environment as shown above, then install the checkout:

.. code-block:: console

   python -m pip install -e .

An editable installation makes the package importable from your scripts;
you do not need to configure ``PYTHONPATH`` for ordinary library use.

Optional dependencies
---------------------

.. code-block:: console

   # OpenAI and Anthropic clients, tiktoken, Pygments and pygit2 (the merge of a
   # model change into edited generated files), for the Spec-Driven Agent;
   # deep-translator, for an agent whose configuration names a language
   python -m pip install "besser[agents]"

   # Neural-network dependencies
   python -m pip install "besser[nn]"

   # pyshacl, for the Knowledge Graph OWL/SHACL consistency check
   python -m pip install "besser[kg]"

   # The B-OCL interpreter, to evaluate OCL constraints on object models
   python -m pip install "besser[ocl]"

   # pygit2, for generator.regenerate() (a model change that keeps your edits)
   python -m pip install "besser[regen]"

   # Alembic, for `besser migrate` (a model change that keeps the rows of a database)
   python -m pip install "besser[migrate]"

   # The MCP SDK, for `besser mcp` (the command-line tools served to an AI agent)
   python -m pip install "besser[mcp]"

   # Django, for the Django generator
   python -m pip install "besser[django]"

   # The Docker SDK, for the DockerHub build and push of BackendGenerator
   python -m pip install "besser[docker]"

   # The GitHub client, for `besser push`
   python -m pip install "besser[github]"

   # PostgreSQL, MySQL, Oracle and SQL Server drivers, to run generated apps
   # against those databases from the same environment
   python -m pip install "besser[db]"

   # pytest, to run the test suite of a source checkout
   python -m pip install -e ".[dev]"

Extras combine: ``pip install "besser[agents,django]"``. ``besser[all]`` installs every extra but
``dev``, the neural-network packages included.

.. versionchanged:: 8.7.0
   pytest, Django, docker, bocl, tiktoken, uvicorn, python-multipart and the
   database drivers are no longer part of the base install; install the
   matching extra above. The editor backend's requirements file still
   includes all of them. PyYAML joined the base install: the Docker Compose
   generator needs it.

The hosted editor backend has its own requirements. Its runtime setup is
covered by :doc:`contributor_guide` and the
`editor's local deployment guide <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/user-guide/deploy_locally.html>`_.

If installation fails, check :doc:`troubleshooting` and include the Python
version and complete install error when reporting an issue.
