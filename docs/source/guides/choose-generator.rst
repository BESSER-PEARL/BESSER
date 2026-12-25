.. meta::
   :description: When to use a BESSER code generator and when the Spec-Driven Agent, what each costs, and how to pick a generator for your model.

Generator or agent?
===================

BESSER has two ways from a model to code. Start with a **generator**. Use the **Spec-Driven Agent** for what the model
cannot say; it starts from the code of a generator, so nothing is lost by generating first.

When to use which
-----------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - :doc:`Generator <../generators>`
     - :doc:`Spec-Driven Agent <build-with-ai>`
   * - Use it for
     - Data, forms, tables, charts, an API, a database schema, classes: all that follows from the model.
     - What is specific to your application, such as a payment provider or a calculation described in words, and
       frameworks without a generator.
   * - You give
     - The model and a few options.
     - The model and a description in plain words.
   * - You get
     - The same code every time.
     - Generated code that a language model has changed, then checked. Two runs differ.
   * - It takes
     - Seconds.
     - Minutes.
   * - It costs
     - Nothing. No account, no key, no connection.
     - Calls to a language model: see `What it costs`_.
   * - After a model change
     - Generate again; :doc:`your edits can be kept <../generators/regenerating>`.
     - Ask for the change; the agent works on the files it delivered.

A business rule such as *a book has at least one page* needs no agent: write it in the model, as a value range or an
:doc:`OCL constraint <../buml_language/model_types/ocl>`, and the backend and the forms refuse a record that breaks it.

Pick a generator
----------------

.. list-table::
   :header-rows: 1
   :widths: 40 34 26

   * - I need
     - Use
     - It reads
   * - An app people use in a browser
     - :doc:`../generators/full_web_app`
     - Class diagram; the editor creates the screens
   * - An API with a database
     - :doc:`../generators/backend`
     - Class diagram
   * - The same in Java, or an admin site in Django
     - :doc:`../generators/spring`, :doc:`../generators/django`
     - Class diagram
   * - Tables in a database
     - :doc:`../generators/sql`, :doc:`../generators/alchemy`
     - Class diagram
   * - Classes for my own program
     - :doc:`../generators/python`, :doc:`../generators/java`
     - Class diagram

:doc:`../generators` lists all of them, for agents, processes, neural networks and quantum circuits too.

Before you generate, run **Quality Check** in the editor or ``besser validate`` in a terminal: a generator refuses, or
warns about, a model it cannot turn into working code. Generate into a new folder, or use
:doc:`regeneration <../generators/regenerating>` when you have edited the last result.

What it costs
-------------

**Models and generators are free.** They run without a language model.

**The assistant and the agent call a language model.** The hosted editor offers a free one, with a limit for each run.
With your own key, your provider charges you, and a run stops at the budget you set: 5 USD if you change nothing.

**Generating what can be generated saves calls.** We measured it with a coding agent that built and then changed the same
application twice: once writing all the code, once using BESSER's :doc:`command line <../cli>` for the model part.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Application
     - Agent alone
     - Agent with BESSER
     - Less
   * - Customer relations, 4 to 6 classes, 10 requests
     - 0.92 USD
     - 0.56 USD
     - 40%
   * - Clinic, 12 classes, 6 requests
     - 0.79 USD
     - 0.42 USD
     - 46%
   * - Clinic, 48 classes, 6 requests
     - 1.04 USD
     - 0.56 USD
     - 47%

The percentages are calculated before rounding the costs. Read them with their conditions. They are from November 2026, with one model (Claude Sonnet 5.5), one stack
(FastAPI and React) and two or three runs for each cell. The BESSER team ran them, and the first application was also used
to improve the command line. The costs of the clinic are calculated from the tokens used, not billed. The saving is in the
model part: requests for code that no generator writes cost about the same both ways. The Spec-Driven Agent was not part
of this measurement.
