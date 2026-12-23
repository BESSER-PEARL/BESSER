:orphan:

What a plain install does
=========================

``pip install besser`` (or ``uvx besser``) is enough to read and write every
model format of the :doc:`command line <../cli>`: B-UML ``.py`` files, editor
``.json`` projects, and what ``convert`` imports, CSV files and Python code
included.

.. code-block:: console

   $ besser new shop.json
   $ besser convert shop.json -o shop.py
   Converted shop.json (1 model) to shop.py
   $ besser validate shop.json shop.py
   shop.json: 1 model
     Library (DomainModel): ok
   shop.py: 1 model
     domain_model (DomainModel): ok
   OK: 0 errors, 0 warnings

Some commands need an extra:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - To
     - Install
   * - check OCL constraints with ``validate --ocl``
     - ``pip install "besser[ocl]"``
   * - merge a model change into edited code (``regenerate``, ``build``)
     - ``pip install "besser[regen]"``
   * - generate a Django project (``generate django``)
     - ``pip install "besser[django]"``
   * - serve the commands to an AI agent (``besser mcp``)
     - ``pip install "besser[mcp]"``
   * - translate an agent whose configuration in the editor names a language
     - ``pip install "besser[agents]"``

Without ``deep-translator`` (in ``besser[agents]``) such an agent is read with
its texts as they were written, and a warning says so. With it, they are sent
to Google Translate when the file is read.

An MCP server that works by default
-----------------------------------

``besser mcp`` loads ``.json`` models only: a ``.py`` model is Python code, and
loading it executes it. An agent starts with the ``new`` tool and a ``.json``
path, and ``info``, ``validate``, ``generate`` and ``convert`` read that file.
Two things need ``besser mcp --exec-py``: loading ``.py`` models, and the
``model`` tool, which edits them. To give a default server an existing ``.py``
model, convert it first: ``besser convert model.py -o model.json``.

A client that does not start the server in the project folder needs the
folder's absolute path. Without installing anything first:

.. code-block:: json

   {"mcpServers": {"besser": {
     "command": "uvx",
     "args": ["--from", "besser[mcp]", "besser", "mcp", "--root", "/path/to/project"]
   }}}

A deployment model and its settings
-----------------------------------

``besser new --kind deployment`` (and ``besser init --kind deployment``) also
writes ``cluster.conf``, the provider settings the
:doc:`Terraform generator <../generators/terraform>` copies into its files. Put
your Google Cloud project ID in it. A ``cluster.conf`` that exists is kept
unless ``new`` is given ``--force``. The ``besser.toml`` that ``init`` writes
sets ``overwrite = true``, since the generator cannot merge: each build
replaces the files it generates and leaves the others, such as Terraform's
state.

.. code-block:: console

   $ besser new infra/model.py --kind deployment
   $ besser generate terraform infra/model.py -o out
   Generated 5 files in out with the 'terraform' generator:
     out/google_library/api.tf
     out/google_library/app.tf
     out/google_library/cluster.tf
     out/google_library/setup.bat
     out/google_library/version.tf

A cluster's ``config_file`` is looked for beside the model file, wherever the
command runs. When it is missing, nothing is generated and the exit status is 2:

.. code-block:: console

   $ besser generate terraform infra/model.py -o out2
   error: cluster 'library' reads its provider settings from its config_file 'cluster.conf', which does not exist (looked for /work/infra/cluster.conf); write it, with: project = "my-gcp-project"
