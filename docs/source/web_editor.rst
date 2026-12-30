Web Modeling Editor
===================

The editor lets you draw B-UML models, describe changes to an assistant, and
download generated code. Open `editor.besser-pearl.org
<https://editor.besser-pearl.org>`_ to use the hosted version.

Start using the editor
----------------------

* :doc:`start/browser`: go from a model to a running app.
* `Editor user guide <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/>`_:
  diagram tools, project backups, display settings, and AI features.
* :doc:`guides/choose-generator`: choose a generator or the agent for your model.
* :doc:`guides/build-with-ai`: review a model and generate an application.

The editor guide is the reference for interface instructions and screenshots.
This site covers the underlying model language, generators, and services.

A link of the form ``https://editor.besser-pearl.org/?buml=<GitHub file URL>``
opens a B-UML file from GitHub as a new project; the README of a repository
BESSER pushes ends with one. A file in a public repository opens at once. For a
file in a private repository the editor asks you to connect GitHub (it goes
straight to GitHub's sign-in when you connected before in this browser) and
then opens the model, read with your account through ``GET /github/file``
(see :doc:`web_editor_backend`). Without access to the repository the editor
says the file was not found or you have no access.

Models and services
-------------------

Use class diagrams for data, GUI diagrams for screens, state machines and
agent diagrams for behaviour, BPMN for processes, neural-network diagrams
for training architectures, and knowledge-graph diagrams for ontologies. See :doc:`buml_language` for the model catalogue.
Available generation actions depend on the selected diagram and deployment.
The *Quality Check* menu's *Semantic check* searches for an instance of a class
diagram and its OCL constraints with the Alloy Analyzer, and the object diagram's
*Semantic generation* fills it with one; see :doc:`examples/semantic_check_example`.

The assistant service creates and edits diagrams. The :doc:`Spec-Driven Agent
<spec_driven_agent/index>` handles application files. Agent chat simulation
uses a separate :doc:`simulator service <utilities/agent_simulator>`.

Attribute value ranges
----------------------

An ``int`` or ``float`` attribute of a class can have an optional value range
(``age`` in ``0..130``). In the class inspector, open the attribute's options and
fill in **Min**, **Max** or both; the fields are shown only for ``int`` and
``float`` attributes, an empty field means no bound, and on an ``int`` attribute
only whole numbers are accepted. Changing the type to a non-numeric one clears the
range. The canvas shows the range on the attribute row, next to the id markers:
``age: int {0..130}``, ``{>= 0}`` or ``{<= 130}`` with one bound, ``{id, 1..9}``
for an identifier. The range travels in the class diagram JSON as the optional
``minValue`` and ``maxValue`` of the attribute, becomes ``Property.min_value`` and
``Property.max_value`` in B-UML (:doc:`buml_language/model_types/structural`) and is
enforced by the generators. The assistant reads and sets ranges too, and the
traceability recording lists a range change as an update of the attribute.

Attribute maximum length
------------------------

A ``str`` attribute can have an optional maximum length (``name`` at most 50 characters). In the class
inspector, open the attribute's options and fill in **Maximum length (optional)**, the field under **default
value (optional)**; it is shown only for ``str`` attributes, an empty field means no limit, and only a whole
number of at least 1 is accepted. Changing the type to anything but ``str`` clears the length. The canvas shows
it in the type: ``name: str(50)``. The length travels in the class diagram JSON as the optional ``maxLength``
of the attribute, becomes ``Property.max_length`` in B-UML (:doc:`buml_language/model_types/structural`) and
is enforced by the SQL, SQLAlchemy, Django, Pydantic, FastAPI backend, Spring, Supabase and JSON Schema
generators (the generated React app relies on the backend's check). The assistant reads and sets lengths too,
and the traceability recording lists a length change as an update of the attribute.

.. _import_sql_plantuml_drawio:

Class diagram from SQL, PlantUML or draw.io
-------------------------------------------

**File > Import > SQL, PlantUML or draw.io…** adds a class diagram to the open project from something you already have:

* the ``CREATE TABLE`` statements of a database (``.sql``): PostgreSQL, MySQL, SQLite, SQL Server or Oracle,
* a class diagram written with PlantUML (``.puml``, ``.plantuml``),
* a class diagram drawn with draw.io (``.drawio``, ``.xml``).

Choose a file, drop it on the dialog, or paste the text. The diagram is arranged and opened as a new tab. When the file says
something that a class diagram has no place for, such as a view of the database or a note of the drawing, the dialog lists it.
The SQL is read, never executed, and nothing connects to your database.

:doc:`buml_language/model_building/sql_structural`, :doc:`buml_language/model_building/plantuml_structural` and
:doc:`buml_language/model_building/drawio_structural` say what is read.

Knowledge-graph diagrams
------------------------

A knowledge-graph diagram models an ontology as a graph of classes, properties,
individuals and literals, plus OWL axioms and SHACL/OWL constraints. It is a
diagram type of its own (``KnowledgeGraphDiagram``) and needs no other diagram.
The metamodel is described in :doc:`buml_language/model_types/knowledge_graph`.

* **Edit.** The graph is drawn on a canvas rather than with the class-diagram
  editor: drag node types from the palette, draw relations by dragging from a
  source node to a target node, edit labels and constraints in the inspector,
  and undo or redo changes. Large ontologies show only the highest-priority
  nodes; the limit is set on the *KG Settings* page.
* **Import.** Load an OWL/RDF ontology (``.owl``, ``.ttl``, ``.rdf``, ``.xml``,
  ``.nt``, ``.n3``, up to 5 MB). Anything the importer had to skip is reported
  as a warning.
* **Export.** Download the graph as Turtle or RDF/XML, choosing whether
  constraints are written as OWL restrictions, SHACL shapes or both, as a
  standalone interactive HTML file, or as B-UML Python code.
* **Refine and convert.** *Refine KG* checks the graph before it becomes a class
  diagram. Its *Automatic* tab lists the elements that have no clean 1-to-1
  B-UML mapping, each with a recommended and a skip action. Its *Consistency*
  tab runs the OWL/SHACL consistency check, and its *AI* tab asks an LLM for
  suggestions using your own provider key, which is sent with the request and
  never logged by the backend. Converting then produces a class diagram with
  OCL constraints; see :doc:`buml_language/model_building/kg_to_buml`.

The endpoints behind these actions are listed under *Knowledge Graph* in
:doc:`web_editor_backend`.

Traceability
------------

The *Traceability* page (in the project section of the sidebar, next to *Settings*)
records and shows what happened to the project's models and the code generated from
them, for every diagram type. Recording is opt-in: it is off for a new project, and
*Record traces for this project* on that page turns it on or off.

* **Recorded.** Class-diagram edits (creating, renaming, retyping or deleting a
  class, attribute, method, enumeration, association, generalization or OCL
  constraint) become modeling sessions, attributed to the project owner (or
  ``anonymous``) and, for assistant edits, to the assistant. Layout changes are not
  recorded, and quick successive edits of one element are merged. GUI-diagram edits are
  recorded the same way for pages and the components that show, edit or act on data
  (tables, charts, metric cards, maps, agent components, forms, inputs, buttons, menus;
  not text, images or layout containers), each linked from the class-diagram elements it
  is bound to (a table from its class, a button from its method). A table's columns are
  recorded as its parts, known by the field they show: a field column linked from its
  attribute, a lookup column from the association it follows and the attribute it displays.
  The editor gives each of those components a persistent id to know it from one
  save to the next. A GUI the editor generates from the class diagram (*Auto-generate*) is
  one modeling session of the *BESSER GUI generator*, recorded once the generator is done:
  every page it replaced and every element it made, each page linked from the class it was
  generated for. Its links stay current until the GUI is edited again. A GUI the assistant
  writes is its edit, linked from the request. Edits of the other diagrams (object, user,
  state machine, agent, BPMN, neural network, quantum circuit, component, deployment,
  knowledge graph) are recorded element by element the same way, layout aside. A
  generation with any generator records which files each diagram it read produced and,
  for the generators that trace elements, which lines each element produced (a class
  and its attributes, a page and its components, an agent state, a BPMN task, a network
  layer, a quantum gate, ...; see :ref:`traceable-generator-coverage`). A file the
  agent personalization's LLM rewrote is recorded as the LLM's work. A chat
  with the modeling assistant is a conversation: each request is a turn holding the
  request, the assistant's progress messages and its answer or error (a message is
  kept up to 10,000 characters). The assistant does not report the model it answers
  with, so the editor records the modeling agent's default, ``gpt-6-luna`` (OpenAI);
  a deployment or a user's own key can change it. The
  elements an assistant edit created or changed are linked from the request that
  asked for it, kept then as a prompt, so the lineage reads request -> element ->
  code. A conversation ends with *New chat* or after ten idle minutes. Before it
  builds a whole class diagram from a request of 250 characters or more, the
  assistant extracts the requirements the request states. The editor records that
  extraction as an operation of its own, a call to the model the assistant reports,
  writing one requirement per statement (its words, the quote of the request that
  states it and its kind) linked from the prompt that states them, and links each
  requirement to the elements the assistant says realize it: request -> requirement
  -> element -> code. Such an element is linked from its requirement only; an element
  no requirement covers (an identifier, a helper enumeration) stays linked from the
  request directly, which shows what the assistant added on its own. When the
  assistant builds from an earlier request (after you confirm a replace, or choose
  *Update model + generate*), the requirements and the elements are linked from that
  earlier request, not from your reply; that needs the requirements to find it, so a
  request too short for them keeps the link from your reply. A Spec-Driven *Generate the code*
  run is judged against the newest requirements whose model still stands, whatever
  their kinds: once the elements the assistant built with them are deleted (the model
  rebuilt from another request, a file or by hand), the run extracts its own.
* **Shown.** A *Timeline* of sessions, requirement extractions, generation runs and conversations, each naming the models
  (diagrams) it changed or read; *Diagrams*, a tree of the project's diagrams, their
  elements and the elements' members, where a diagram shows the whole files generated
  from it, an element its lines, and both their history; and a *Coverage* matrix of
  generation runs against each diagram (its whole files) and its elements, where
  anything changed after a run is marked *out of date* (its generated code may no longer match);
  and a *Lineage* graph of the whole project, or of one diagram or element: what was
  derived from what, following trace links in both directions, column by column. It
  starts with the diagrams, prompts, requirements and generation runs, the links between them
  bundled (a pill counts them); clicking one shows its parts that take part in links
  (a diagram's elements, an element's attributes, methods and constraints, a run's
  files, a file's fragments), and the links then reach them. *Expand all*, zoom and
  *Full screen* help with large projects. Selecting a part highlights its links and
  lists them. Links are coloured by their evidence (a generator rule, an AI step),
  thicker with higher confidence, which a pill shows when below certain. A link is
  *out of date* (solid amber) when its source changed since it was made, or its target
  was edited since (a class the assistant made, then changed by hand), and *upstream
  changed* (dashed amber) when neither end changed but something its source was
  derived from did. Selecting a link shows its evidence, the operation, actor and tool
  that made it, and each reason it is out of date with the changes behind it. The lineage
  shows the project as it is: older generation runs, and deleted elements with their links,
  show only with *Show history* (a deleted element struck through). The *Diagrams* tab keeps
  deleted elements, struck through, with their history.
  For a project imported from a database or a ``.sql`` file (see :doc:`buml_language/model_building/db_to_buml`) the
  lineage starts from a *Source file* card, and picking a table there, or the class it became, shows the source code
  it was read from on the left: the lines of the table, with the features not covered yet that sit on them marked and
  listed (a source with no kept text says so). The legend also marks the elements you drew or edited since the import.
  A link from the source to the recovered model is *out of date* once you edit that model, until a code generation has
  read the edited model.
* **Stored.** In the browser (IndexedDB), apart from the project. Deleting the
  project deletes its trace, and *Clear* on the page deletes it alone. The newest five
  runs of each generator keep their trace links; older runs keep only their files and
  hashes, so the trace stops growing with every generation.
* **Exported with the project.** Once a trace has been recorded, the *Export
  Project* dialog lists *Traceability* next to the diagrams. Ticked (it is off by
  default), the trace goes into the JSON export as ``trace`` beside ``project``, or
  into the B-UML export as a ``TRACEABILITY`` section. The JSON export keeps the
  generated files' contents; the B-UML one keeps their hashes, paths and line ranges
  only, so the file stays small, and leaves the trace out (saying so) when the file
  would still be over the 2 MB a B-UML import accepts. Importing either file restores
  the trace under the new project. Importing a B-UML file with a trace also turns
  recording on, because a B-UML file carries no project settings. A trace that cannot
  be read is skipped with a warning, and the project imports without it.

The trace format is the :doc:`traceability metamodel <buml_language/model_types/traceability>`.

Run or extend the editor
------------------------

The frontend is a Git submodule at
``besser/utilities/web_modeling_editor/frontend``. Backend services live at
``besser/utilities/web_modeling_editor/backend``.

* `Run locally <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/user-guide/deploy_locally.html>`_.
* :doc:`Run the editor in one container <web_editor_all_in_one>`, for on-prem demos and teaching.
* `Add a diagram type <https://besser.readthedocs.io/projects/besser-web-modeling-editor/en/latest/contributing/new-diagram-guide/index.html>`_.
* `Frontend source <https://github.com/BESSER-PEARL/BESSER-Web-Modeling-Editor>`_.

.. toctree::
   :maxdepth: 1

   web_editor_backend
   web_editor_github
   web_editor_all_in_one

.. note::
   The BESSER Web Modeling Editor is built on `React Flow <https://reactflow.dev/>`_
   and `Zustand <https://github.com/pmndrs/zustand>`_, packaged as the
   ``@besser/wme`` editor library. The diagram engine lives in
   ``packages/library`` and the React SPA that hosts it lives in ``packages/webapp``.
