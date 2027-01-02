Build Your Own Generator
========================

At BESSER, you can also build your own code generator. Code generators consist of M2T model-to-text transformations
to automatically generate software artifacts from an input model (could be any :doc:`type of model <../buml_language/model_types>`).

BESSER provides an interface (abstract class) called ``GeneratorInterface`` that you can inherit to build your code
generator. This way, we standardize the use of BESSER code generators, improve maintainability, and usability (you can
check the code of 
`the GeneratorInterface in the repository <https://github.com/BESSER-PEARL/BESSER/blob/master/besser/generators/generator_interface.py>`_).

As an example, let's look at our Python class code generator below. Notice how this generator inherits from the 
``GeneratorInterface`` class and defines two methods: 

* Constructor method ``__init__()`` 
    this method contains the parameters ``model`` (indicating the B-UML model) and ``output_dir`` (the directory where 
    the generated code will be stored) which is optional.
* ``generate()`` method 
    to generate the ``classes.py`` file. The M2T transformation is performed using 
    `Jinja <https://jinja.palletsprojects.com/>`_, a templating engine for generating template-based documents. However,
    you could use the tool of your choice for these transformations.

.. literalinclude:: ../../../besser/generators/python_classes/python_classes_generator.py
   :language: python
   :linenos:

Remember that in BESSER, B-UML models have a set of methods to facilitate their traversal. For example, for structural models,
the ``class.attributes`` method gets the list of attributes of the class, ``class.all_attributes`` gets the list of attributes
including the inherited ones (if the class inherits from another one), ``model.classes_sorted_by_inheritance()`` gets the classes
of the model sorted according to the inheritance hierarchy, and so on. You can consult the :doc:`API documentation <../api>` for
more information.


Registering Your Generator
--------------------------

BESSER keeps one list of its generators: ``GENERATORS`` in ``besser/generators/registry.py``.
The :doc:`BESSER Web Modeling Editor <../web_editor>` backend (``SUPPORTED_GENERATORS``) and the
:doc:`Spec-Driven Agent <../spec_driven_agent/index>` (its ``generate_*`` tools) are both derived
from it, so registering a generator is one ``GeneratorSpec`` entry:

.. code-block:: python

    GeneratorSpec(
        id="my_generator",                 # the generator key the editor sends
        class_path="besser.generators.my_generator:MyGenerator",  # imported on first use
        category="web_framework",          # logical grouping (object_oriented, web_framework, database, etc.)
        output_type="zip",                 # "file" for single-file output, "zip" for archives
        file_extension=".zip",             # extension of the generated artifact
        requires_class_diagram=True,       # True if the generator needs a ClassDiagram as input
        download_filename="my_app.zip",    # name of the downloaded file
    ),

Set ``requires_class_diagram=False`` for generators that consume other diagram types
(e.g., agent diagrams, quantum circuits, deployment models), and ``required_diagram_type`` to the
diagram the generator reads (e.g. ``"NNDiagram"``).

``download_filename`` is the name the browser saves the download under; ``get_filename_for_generator()``
reads it from the registry, and an entry without one falls back to ``<generator_key>_output<file_extension>``.
A single-file generator whose own output filename is meaningful (the Supabase generator's
``<timestamp>_<slug>.sql`` migration name, for example) can set ``keep_generated_filename=True`` instead,
so the download keeps that name.

A generator that needs a second model besides its diagram (the Web App, React and Flutter generators
need a GUI model next to the class diagram) sets ``needs_beyond_one_diagram`` to what it needs:
``/generate-output``, which carries one diagram, then answers 400 with that text instead of running it.

The entry also describes the generator's constructor, which is how
``besser.generators.runner.run_generator`` (the function behind the editor's generation endpoints and
the :doc:`besser generate <../cli>` command) builds it:

* ``models`` (default ``("domain",)``) names the models the constructor takes, in argument order,
  before ``output_dir``: ``("domain", "gui")`` for a generator called as
  ``MyGenerator(model, gui_model, output_dir=...)``. The kinds are ``domain``, ``gui``, ``object``,
  ``agent``, ``quantum``, ``nn``, ``bpmn``, ``deployment`` and ``uml_deployment``.
* ``declared`` holds the options, keyword arguments of the constructor. Each is one
  ``GeneratorOption``: its name, a label, a plain sentence, its type and allowed values, its default,
  and what it needs from the model. The editor's generate dialog, the check of a request, the
  :doc:`besser generate <../cli>` command and the page :doc:`options` are derived from it, so there is
  nothing else to write but a translation of the label and the sentence in the editor
  (``generation.options.fields`` of ``packages/i18n/<language>/webapp.json``; English is shown without
  one). The Spec-Driven Agent chooses from the options too; ``agent=False`` keeps one that only the owner
  of the app decides out of its tool. An option that is not
  declared is refused by ``run_generator``, so declare every one a caller may set::

      GeneratorSpec(
          id="my_generator",
          class_path="besser.generators.my_generator:MyGenerator",
          declared=(
              GeneratorOption(name="with_index", label="Index file", default=False,
                              description="Also write a file that lists the classes"),
          ),
          ...
      )
* ``label`` says in a few words what the generator produces, for ``besser generators``; an entry
  with an agent tool uses the tool's ``label``.

A generator can also answer the ``besser`` command before any build, through two optional class
methods of ``GeneratorInterface`` (both have a default, so existing generators are unaffected):
``check_model(*models, **options)`` returns the problems of a model the generator cannot generate
(empty by default), and ``describe_class(model, class_, **options)`` returns what it writes for one
class (``None`` by default). The command calls them for a generator a project declares in its
``besser.toml``: see :ref:`cli-own-generator`.

``tests/generators/test_runner.py`` checks each entry against the constructor's signature. A
constructor that needs more than ``(*models, output_dir=..., **options)`` gets a builder in
``_BUILDERS`` of ``besser/generators/runner.py``.

Every entry is offered in the editor. ``agent_tool`` (default ``None``) also makes it a
Spec-Driven Agent tool, with the tool's name, the short ``label`` the run preview shows, its
description, input parameters, the models it needs (``requires``), the workspace folder it writes
into (``output_dir``) and what it takes from the run besides its model (``inputs``: ``gui_model``,
``app_name``, ``agent_model``). Each parameter is passed to the generator's constructor by name,
its ``default`` when the call leaves it out; the model is the domain model when ``requires`` names
one, else the one model it names. The agent runs every generator tool through one path, so no
handler is written. An agent tool then needs:

* its generator ``id`` in ``AGENT_TOOL_ORDER`` (same file), the order the tools appear in the
  agent's prompt; ``agent_tools()`` raises on a tool missing from it;
* a row in the generator-tools table of ``docs/source/spec_driven_agent/tools.rst``.

``tests/generators/test_generator_registry.py`` pins both lists (the tool names, and snapshots of
the two derived payloads under ``tests/generators/snapshots/``), so a change to either shows up in
review: update them with the new entry.
