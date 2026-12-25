.. meta::
   :description: BESSER is an open-source low-code platform. Draw UML models in the browser or define them in Python, then generate FastAPI, React, Django and SQL code.

BESSER documentation
====================

Build software from a model. Describe your system in the browser or in Python, and generate the code of your
application.

.. container:: doc-lead

   **New to BESSER?** Follow :doc:`one path from a model to a running app <start/browser>`: draw or describe two classes in
   the `online editor <https://editor.besser-pearl.org>`_, generate a web app, start it with one command. The model and the
   code need no installation, no account and no AI key.

Choose your starting point
--------------------------

.. container:: doc-path

   .. rubric:: 01 / Make a model and run the app

   Draw, describe or import a class diagram, then generate and start a web app.

   :doc:`From a model to a running app <start/browser>`

.. container:: doc-path

   .. rubric:: 02 / Use Python

   Install BESSER and turn a small model into Python classes.

   :doc:`Create your first model <start/first-model>`

.. container:: doc-path

   .. rubric:: 03 / Go beyond the generators

   Ask the Spec-Driven Agent for what the model cannot say.

   :doc:`Build with AI <guides/build-with-ai>`

Find what you need
------------------

* :doc:`guides/choose-generator` — generator or agent: when to use which, and what it costs.
* :doc:`guides/index` — task guides, and ways to import a model.
* :doc:`concepts/index` — understand models, diagrams, and generation.
* :doc:`reference/index` — look up model types, generator options, and APIs.
* :doc:`operations/index` — install locally or deploy the services.
* :doc:`troubleshooting` — recover from a problem or report it.

.. note::

   Upgrading to v9? The API now rejects v3 diagram JSON: read
   :doc:`the v9.0.0 release notes <releases/v9/v9.0.0>` first.

   Reading the v8 documentation while upgrading an existing installation?
   Start with :doc:`the release notes <releases/v8/v8.0.0>` and
   :doc:`the migration guide <releases/v8/migration>`.

Related documentation
---------------------

This site is one of three BESSER documentation sites. The other two are:

* `Web Modeling Editor docs
  <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/>`__:
  using the browser editor, from projects and diagrams to the AI assistant and
  code generation.
* `Modeling Agent docs <https://modeling-agent.readthedocs.io/en/latest/>`__:
  running, configuring, and extending the service behind the editor's AI
  assistant.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Learn and build

   start/index
   guides/index
   concepts/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Look up and maintain

   reference/index
   operations/index
   troubleshooting
   contributing/index
   releases
   about

.. toctree::
   :hidden:
   :caption: Related documentation

   Web Modeling Editor docs <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/>
   Modeling Agent docs <https://modeling-agent.readthedocs.io/en/latest/>
