.. meta::
   :description: BESSER is an open-source low-code platform. Draw UML models in the browser or define them in Python, then generate FastAPI, React, Django and SQL code.

BESSER documentation
====================

Build software from a model. Draw your system in the browser or define it in
Python, then generate the code for your application.

.. container:: doc-lead

   **New to BESSER?** Start in the
   `online editor <https://editor.besser-pearl.org>`_. You do not need to
   install anything or write Python to create your first model.

Choose your starting point
--------------------------

.. container:: doc-path

   .. rubric:: 01 / Use the editor

   Create a project, draw or describe a model, and download generated code.

   :doc:`Start in the browser <start/browser>`

.. container:: doc-path

   .. rubric:: 02 / Use Python

   Install BESSER and turn a small model into Python classes.

   :doc:`Create your first model <start/first-model>`

.. container:: doc-path

   .. rubric:: 03 / Build an application with AI

   Review your model, ask for an application, and follow a Spec-Driven Agent run.

   :doc:`Generate with the agent <guides/build-with-ai>`

Find what you need
------------------

* :doc:`guides/index` — choose a generator, import models, or generate an app.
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
