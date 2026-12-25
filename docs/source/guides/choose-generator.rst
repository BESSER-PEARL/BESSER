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

**Generate first: it is cheaper.** The generator writes the code that follows from the model, for free. The agent starts
from that code and writes only the rest, so you pay for fewer calls. The more of your application the model describes, the
more you save. For code that no generator writes, there is nothing to save.
