Web Editor Backend API
======================

The backend for the :doc:`Web Modeling Editor <web_editor>` is a FastAPI service that
handles code generation, model conversion, validation, and deployment. It lives under
``besser/utilities/web_modeling_editor/backend``.

Architecture
------------

The backend uses a **modular router architecture**. The application factory
(``backend.py``) registers middleware, includes routers, and starts background
services. Routers are thin: a route parses the request, resolves its dependencies,
calls a service under ``services/`` and turns the result or the service's exception
into the HTTP response. Endpoints are organized by concern:

- **``routers/generation_router.py``** -- Code generation (single-diagram and project-based) and agent-configuration recommendation
- **``routers/conversion_router.py``** -- BUML import/export, CSV reverse engineering, image-to-model, SVG rendering
- **``routers/kg_router.py``** -- Knowledge Graph endpoints: OWL/RDF import and export, KG-to-class-diagram conversion with its preflight and Refine-KG flow, consistency checking, and the LLM cleanup endpoints (see `Knowledge Graph Diagrams`_)
- **``routers/validation_router.py``** -- Diagram validation (metamodel + OCL constraints)
- **``routers/deployment_router.py``** -- Docker deployment and feedback
- **``routers/spec_driven_router.py``** -- The :doc:`Spec-Driven Agent <spec_driven_agent/index>`: SSE generation runs, preview, config, durable run status and event replay, resume, cancel, download, and GitHub push/import
- **``routers/lab_router.py``** -- :doc:`BESSER Lab <spec_driven_agent/lab>`: the home, changes and their runs (SSE), pull requests, the review loop, the Try it preview, settings and audit, team notes (see `BESSER Lab`_)
- **``routers/telemetry_router.py``** -- Opt-in run telemetry collection and reporting
- **``routers/agent_simulator_router.py``** -- Live agent simulation (see `Agent Simulation`_)
- **``routers/app_host_router.py``** -- Test links: a project's web app deployed to the BESSER app host (see `Test Links`_)
- **``routers/traceability_router.py``** -- Code generation that also returns the trace of the run (see `Traceability`_)
- **``routers/error_handler.py``** -- Centralized ``@handle_endpoint_errors`` decorator
- **``routers/auth.py``** -- Shared GitHub-session gate (``require_github_session``, HTTP 401) and the :doc:`BESSER Lab <spec_driven_agent/lab>` gate built on it (``LabUserDep``: 404 when the lab is off, 401, 403 for a login not on the list)
- **``routers/github_oauth.py``** -- GitHub sign-in, sign-out and the session lookup (``get_user_token``); on a lab instance the callback refuses a login that is not on the list
- **``routers/github_deploy_api.py``** -- The ``/github/*`` endpoints: save, load, create, repo summary, sync status, model history, pull requests, deploy, go live

Additional infrastructure:

- **``middleware/request_logging.py``** -- Structured request logging with unique IDs and performance timing
- **``services/cleanup.py``** -- Background temp-file cleanup (removes stale directories every hour)
- **``services/exceptions.py``** -- Custom exception hierarchy: ``BesserError`` (base) with ``ConversionError``, ``ValidationError``, ``GenerationError``, ``ConfigurationError`` and ``UpstreamError`` (an external service such as GitHub refused or failed; carries the HTTP status).
  ``CodeValidationError`` (invalid custom Python code in an agent) is a ``ValidationError`` and maps to HTTP 400;
  ``LegacyDiagramFormatError`` (a diagram in the legacy v3 editor format, see `Diagram JSON Format`_) is a
  ``ConversionError`` and maps to HTTP 400.
- **Request validation (422)** -- ``backend.py`` replaces FastAPI's handler: each ``detail`` entry keeps ``type``, ``loc`` and ``msg`` but drops pydantic's ``input`` and ``ctx``, since a failing model validator puts the whole request body there, API keys included.
- **``services/generation/``** -- Generator dispatch behind ``/generate-output`` and ``/generate-output-from-project``: ``dispatch.py`` picks the path from the generator's registry entry (``category``, ``required_diagram_type``, ``output_type``; ``needs_beyond_one_diagram`` refuses a generator one diagram cannot feed; generators with request options have a builder in ``_CLASS_DIAGRAM_BUILDERS``, which maps the request config to the generator's options) and builds it through ``besser.generators.runner.build_generator``, ``agents.py`` generates agents (BAF), ``downloads.py`` packs the output as a ``GeneratedOutput`` (a ZIP with its provenance file, or one file with its version comment, carrying the traces the generators recorded by path in the download), which the router sends as the download. Every path returns a ``Generation``: that download and the diagrams it was generated from (``DiagramRead``), which the traced endpoints turn into the trace of the run
- **``services/kg/``** -- The machinery behind the Knowledge Graph endpoints: ``payloads.py`` (parsing a KG diagram from a request, the ``kgSignature`` check, report-to-response mapping), ``decisions.py`` (applying Refine-KG decisions), ``llm.py`` (reaching the user's own LLM provider under one request deadline) and ``validation.py`` (the consistency check under its concurrency cap, and the KG findings of ``/validate-diagram``)
- **``services/traceability/``** -- ``traced_generation.py``: runs a generation through ``services/generation`` (the same path as the plain endpoints) and builds the trace fragment of the run from its ``Generation`` with ``besser.utilities.generation_trace``
- **``services/spec_driven/``** -- The machinery behind the Spec-Driven Agent: ``runner.py`` (drives a run and emits SSE), ``run_manager.py`` (durable ownership, SQLite-backed event store, replay), ``runtime.py`` (the per-app state of the runs, see `Runtime State`_), ``model_assembly.py`` (project payload to B-UML models), ``preview.py`` (pre-flight plan, no LLM call), ``github_sync.py`` (a run pushed to GitHub, a GitHub repo imported as a run), ``sse_events.py`` (the typed event schema), ``telemetry.py``, ``incidents.py``. Frames, packaged workspaces and repo writes are redacted by ``besser.utilities.secret_redaction``
- **``services/lab/``** -- The :doc:`BESSER Lab <spec_driven_agent/lab>` services (see `BESSER Lab`_ for each module)
- **``constants/constants.py``** -- API version, temp prefixes, generator defaults and the built-in CORS origins
- **``settings.py``** -- ``BackendSettings``, every environment variable the backend reads (see `Environment Variables`_)
- **``models/responses.py``** -- Standardized Pydantic response models. They derive from ``ResponseModel``, which marks every field the backend sends (defaults included) as required in the OpenAPI schema, and use ``Literal`` types and nested models for fields with a fixed set of values or a fixed shape, so the editor's generated client needs no casts. ``KGIssueResponse`` and ``KGActionResponse`` stay plain ``BaseModel`` classes: they are also part of a request body
- **``models/kg.py``** -- Request models of the KG endpoints: ``KGDiagramInput`` (a ``DiagramInput`` plus the refinement fields, with typed ``resolutions`` and ``llmIssues``) and the LLM requests, which share ``KGLLMCredentials`` (``provider``, ``llm_model``, and the key as a ``SecretStr``). Data fields are camelCase; only the credentials keep the snake_case names of the other LLM features
- **``models/traceability.py``** -- ``TracedGenerationInput`` (a ``DiagramInput`` plus ``actorName``), ``TracedProjectGenerationInput`` (a ``ProjectInput`` plus ``actorName``) and ``TracedGenerationResponse``
- **``models/lab.py``** -- Request/response models of the BESSER Lab endpoints, and ``LabDone``, the ``lab`` field of a lab run's ``done`` event
- **``models/spec_driven.py``** -- Request/response models for the spec-driven endpoints (the API key is a ``SecretStr``; the caps are clamped by field validators; ``traceabilityEnabled``, off by default, makes a run record its trace)
- **``dependencies.py``** -- FastAPI dependencies that hand routes the state built in the lifespan

Runtime State
^^^^^^^^^^^^^

The state the spec-driven runs share lives in one ``SpecDrivenRuntime``
(``services/spec_driven/runtime.py``) per application, not in module globals:

- ``registry`` -- the ``SmartRunRegistry`` of finished runs awaiting download,
  push or a modify run;
- ``durable_runs`` -- the ``DurableRunManager`` and its SQLite event store
  (``BESSER_LLM_RUN_STORE_PATH``). One process writes a store: opening it takes
  an exclusive lock on ``<store>.lock``, and a second opener fails at startup
  with ``RunStoreLocked`` instead of marking the first process's live runs
  interrupted. The lock goes when the store closes or the process exits (on
  Windows, which has no ``flock``, a warning is logged and nothing is locked);
- ``slots`` -- the ``BESSER_LLM_MAX_CONCURRENT_RUNS`` cap on runs and GitHub
  imports;
- ``client_slots`` -- the ``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` cap on
  the runs of one client, off unless ``BESSER_TRUSTED_PROXIES`` is set;
- ``active_runs`` -- the cancel event of each live run;
- ``executor`` -- the thread pool the runs work on (``smartgen-*`` threads, the
  cap plus four), kept apart from asyncio's default pool that the quick
  endpoints use;
- the ``Idempotency-Key`` map of recent run starts;
- ``run_access_mismatches`` -- requests that were not their run's principal,
  counted per route and reason (see :ref:`spec-driven-run-ownership`).

The ``lifespan`` in ``backend.py`` builds it from ``BackendSettings``, stores it
on ``app.state.spec_driven``, restores the persisted downloads and starts the
three sweepers (downloads, run events, run owner records). On shutdown it cancels the sweepers and shuts the pool down
without waiting; runs still in a thread finish before the interpreter exits.
Routes take the runtime through ``Depends(get_spec_driven_runtime)``
(``SpecDrivenRuntimeDep``) and pass it to each ``SmartGenerationRunner``, so
two applications in one process (or two tests) never share spec-driven runs,
slots or threads. The Spec-Driven worker container serves the same application, so it
builds its own runtime the same way; the two containers meet through the
shared run workspace, which ``SmartRunRegistry.get`` rescans on a miss.

The lifespan also builds the rest of the per-app state, each handed to routes
by a dependency in ``dependencies.py``:

- ``app.state.github_sessions`` (``GitHubSessionsDep``) -- the GitHub sign-in
  stores, ``GitHubSessions`` in ``services/deployment/session_store.py``: the
  pending OAuth states (``OAUTH_SESSIONS_PATH``) and the signed-in sessions
  (``USER_TOKENS_PATH``). ``github_oauth.get_user_token`` takes them;
- ``app.state.agent_simulator`` (``AgentSimulatorDep``) -- the agent simulator's
  rate limiter, session registry and background tasks
  (``services/agent_simulation.py``);
- ``app.state.kg_consistency_slots`` (``KgConsistencySlotsDep``) -- the
  ``KG_CONSISTENCY_MAX_CONCURRENT`` cap on knowledge graph consistency checks;
- ``app.state.sdmx_import_slots`` (``SdmxImportSlotsDep``) -- the
  ``BESSER_SDMX_MAX_CONCURRENT_IMPORTS`` cap on SDMX imports;
- ``app.state.app_host_deploys`` (``AppHostDeploysDep``) -- the per-address
  limit on test-link deploys (``services/deployment/app_host.py``);
- ``app.state.semantic_check_slots`` (``SemanticCheckSlotsDep``) -- the
  ``BESSER_ALLOY_MAX_CONCURRENT_CHECKS`` cap on semantic checks.

Two applications in one process share none of this state. The sign-in stores
are encrypted files, so two applications configured with the same paths still
read the same sessions on disk, as a restarted backend does.

Test clients built on ``httpx.ASGITransport`` do not run the lifespan: the
backend tests' ``spec_driven_runtime`` and ``app_state`` fixtures install fresh
state per test instead.

Only state that belongs to the process rather than to one app stays in
modules: caches of facts about the host (the sandbox self-test, the tokenizer,
the model catalog, the settings), per-path file locks, and the agent's
shell-session reaper, which the agent also uses outside the backend.

Multi-Diagram Projects
^^^^^^^^^^^^^^^^^^^^^^

Projects support **multiple diagrams per type** via
``diagrams: Dict[str, List[DiagramInput]]``. Each diagram can reference other
diagrams by ID through the ``references`` field, and the active diagram per type
is tracked via ``currentDiagramIndices``. Old single-diagram projects are
auto-converted by a Pydantic model validator for backward compatibility.

Supported diagram types (the project keys): ``ClassDiagram``, ``ObjectDiagram``,
``StateMachineDiagram``, ``AgentDiagram``, ``GUINoCodeDiagram``,
``QuantumCircuitDiagram``, ``UserDiagram``, ``NNDiagram``, ``BPMN``,
``ComponentDiagram``, ``DeploymentDiagram``, and ``KnowledgeGraphDiagram``. A
single BPMN diagram payload has type ``BPMNDiagram``.

A diagram's ``title`` names its model: ``json_to_buml_project`` names each
model after it (GUI models included), and ``project_to_json`` titles each
imported diagram after the model its section builds (``DomainModel(name="Library")``
is the class diagram ``Library``), so a name survives B-UML -> JSON -> B-UML.
A section header's title comes first; a model named as the default title
(``Class_Diagram``), or one whose name the section does not spell out, gets the
default title (``Class Diagram``).

Diagram JSON Format
^^^^^^^^^^^^^^^^^^^

UML diagrams (every type except ``GUINoCodeDiagram``,
``QuantumCircuitDiagram`` and ``KnowledgeGraphDiagram``) travel in the **v4**
React Flow shape,
``{"version": "4.x", "type": ..., "nodes": [...], "edges": [...]}``. The field
schema per diagram type is the `UML v4 wire shape
<https://github.com/BESSER-PEARL/BESSER/blob/development/docs/source/migrations/uml-v4-shape.md>`__ document (``docs/source/migrations/uml-v4-shape.md`` in the
repository). The converters read only this shape.

The shape also carries optional editor state that the backend ignores: a node,
an edge or the whole model can hold ``locked: true`` (an element or a diagram
the editor keeps read-only). The converters neither read nor emit it. See
:doc:`migrations/uml-v4`.

A diagram in the **legacy v3** editor format
(``{"version": "3.x", "elements": {...}, "relationships": {...}}``) is refused
with **HTTP 400**, because converting it would silently produce an empty model.
The response ``detail`` names the diagram and asks the user to open it in the
current editor, which upgrades v3 diagrams on load, or to re-export it from
there. A model with a non-empty ``nodes`` list is v4. Otherwise it counts as
legacy when its ``elements`` / ``relationships`` are populated, when it
declares a UML ``type`` and a ``version`` starting with ``3.``, or when it has
``elements`` / ``relationships`` and no ``nodes``. The check covers:

- every endpoint taking a ``DiagramInput`` (``/generate-output``,
  ``/export-buml``, ``/validate-diagram``, ``/deploy-app``,
  ``/transform-agent-model-json``), including an object diagram's
  ``referenceDiagramData``;
- every endpoint taking a project (``/generate-output-from-project``,
  ``/export-project-as-buml``, ``/spec-driven/generate``, ``/spec-driven/preview``,
  ``/spec-driven/resume/{run_id}``, ``/github/deploy-webapp``). A project is
  refused when any of its UML diagrams is legacy;
- the agent simulator (``/simulation/validate``, ``/simulation/sessions``) and
  the ``userProfileModel`` of ``/personalize-gui-page``,
  ``/recommend-agent-config-llm`` and ``/recommend-agent-config-mapping``;
- models nested in an agent diagram's ``config``: the ``config.userProfileModel``
  of ``/transform-agent-model-json`` and every ``personalizationMapping`` entry's
  ``user_profile`` and ``agent_model`` (agent generation through
  ``/generate-output``, the Docker Compose project generator and
  ``/github/deploy-webapp``), bare or wrapped as ``{title, model}``;
- the ``existing_model`` of ``/get-json-model-from-image``.

GUI (GrapesJS), quantum-circuit and Knowledge Graph models keep their own
formats and are never checked; inside a project the bucket key decides this,
not the model's own ``type``. Saving a project to GitHub (``/github/project/save``,
``/github/project/create-repo``, ``/github/gist/create``) is storage, not
conversion: it stores the JSON unchanged whatever its format, and the B-UML
files that ``/github/project/save`` writes next to it skip legacy diagrams.


Class Diagrams: Element Timestamps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every structural B-UML element carries a ``timestamp`` (its creation time),
which generators use to order members. The class-diagram converters keep it:
``class_buml_to_json`` writes an optional ISO 8601 timestamp string on the
diagram model (``model.timestamp``), on each class, enumeration and OCL
constraint node (``node.data.timestamp``), on each attribute, enumeration
literal and method row (``timestamp`` on the row), on each association and
inheritance edge (``edge.data.timestamp``), and on each association end
(``edge.data.sourceTimestamp`` / ``edge.data.targetTimestamp``); see
``docs/source/migrations/uml-v4-shape.md``. Only
explicit timestamps are written (``Element.has_explicit_timestamp``: given to
the constructor, set later, or read from JSON); one that defaulted to the
creation time is left out, so converting the same model twice gives the same
JSON, and exporting a timestamp-less diagram to B-UML twice gives the same file.
``process_class_diagram`` reads the field back. A missing or malformed value
falls back to the creation time, and a value with a UTC offset is converted to
UTC and stored naive, like the metamodel's own timestamps (UTC rather than the
server's local time, so the same JSON gives the same B-UML on every host).
Method parameter rows carry no timestamp, so parameters are recreated with a
fresh one.

Since a defaulted timestamp is left out, the order of the JSON lists carries it:
``process_class_diagram`` creates a class's attributes, and an enumeration's
literals, in list order, and ``class_buml_to_json`` lists attributes by
timestamp (it listed them by name before), and an enumeration read from JSON
keeps its literals' list order, with one added since at the end. A converted
model therefore keeps the attribute and literal order of the model it came
from, and a drawn attribute order survives a round trip. An enumeration built
in Python still lists its literals by name. Two things a generator reads are
not exported: an OCL constraint the converter rejected, and the creation order
of the parents of a class with several parents (the export lists classes by
name).

The editor neither reads nor writes these fields. They survive conversions
that do not pass through the editor, such as importing a B-UML file and
exporting it back.


Class Diagrams: Element Ids
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Structural elements have an optional ``id`` (``Element.id``, ``None`` by
default). ``process_class_diagram`` stores the editor's element id on each
class, enumeration, enumeration literal, attribute, method, association,
association class and generalization, and ``class_buml_to_json`` writes it back
instead of minting a new one. An element keeps its id when it is renamed or the
diagram is re-converted (for example when a Spec-Driven Agent modify run adds a
class), so references from other diagrams keep resolving. An element without
an id gets a fresh uuid, as before. So does an element whose id is already
taken in the same diagram, so two elements never collapse into one, and one
whose id is not 1-128 characters of ``A-Za-z0-9_:-`` (or is ``__proto__``):
the editor uses ids as object keys and the GUI parser reads ``.`` as a path
separator. Each replacement is logged as a warning. Association ends, method
parameters and OCL constraints have no element id in the editor JSON and are
not covered. The id takes no part in equality or hashing.

Other diagrams refer to class-diagram elements by these ids:

- Object diagrams: an object's ``classId``, a slot's ``attributeId`` and a
  link's ``associationId``. ``process_object_diagram`` resolves the class and
  the attribute by id first, so an object diagram still converts after its
  class or attribute was renamed; it falls back to the names as before.
  Exporting an object model to JSON resolves the references against the class
  diagram by name, including links of compositions and aggregations.
- GUI diagrams: ``data-source``, ``data-field`` and ``label-field`` of charts
  and forms, a button's ``data-method`` and ``data-method-class``, and a
  table's lookup ``columns`` (``lookupEntity``). The GUI export writes a domain
  element's id when it has one, otherwise its name. A lookup column whose
  ``field`` does not name an association end (the editor writes the target
  class name for an end without a role) is resolved through ``lookupEntity``
  when exactly one end of the table's class leads to that class.
- Component diagrams: ``Component.realizes``.

A Spec-Driven Agent modify run re-serialises the class diagram and leaves the
other diagrams untouched, so these references keep resolving in the updated
project and in the pushed ``buml/diagrams.json``.

When a model is rebuilt on top of an existing one, such as an image imported
into a class diagram that already has elements, ``adopt_element_ids``
(``services/converters/element_ids.py``) carries the ids over with one rule:

- an element that already carries an id is matched by it;
- otherwise it is matched by name, ignoring case, within the same parent
  (types by kind and name, attributes, methods and literals within their class
  or enumeration, generalizations within their specific class);
- an id is never given to two elements, and a name shared by two previous
  elements matches neither;
- renames are not guessed: an element whose name changed gets a new id.

B-UML files: reading ``id="..."`` is always supported. The editor backend
writes ids into exported B-UML (``.py`` export, project export, Spec-Driven
Agent and GitHub pushes) only when the environment variable
``BESSER_BUML_EMIT_IDS=1`` is set; it is off by default because BESSER 8.2.1
and older cannot load a file that passes ``id=``. Without it, a project
exported to B-UML and imported again comes back with new class-diagram ids,
as before, and references from other diagrams no longer resolve. Ids of
objects, slots and links, and of diagrams themselves, are never written to
B-UML and are new after an import.


Neural Network Diagrams
^^^^^^^^^^^^^^^^^^^^^^^

The backend treats ``NNDiagram`` as a self-contained diagram type (no
cross-diagram references are required for code generation). The editor emits
an NN diagram JSON whose top-level ``type`` is ``"NNDiagram"`` and whose
``nodes``/``edges`` describe layers, containers, sub-network
references, tensor operations, configuration, and training/test datasets.

**Generators.** The registered NN generators are ``pytorch`` and
``tensorflow`` (see :doc:`generators/pytorch` and :doc:`generators/tensorflow`).
Both accept an optional ``config`` payload with:

- ``generation_type``: ``"subclassing"`` or ``"sequential"`` (default:
  ``"subclassing"``) — selects the target architectural style.
- ``channel_last`` (PyTorch only): ``true`` or ``false`` (default: ``false``) —
  when ``true``, input tensors are interpreted as NHWC instead of NCHW.

The response filename embeds the generation type, e.g.
``pytorch_nn_subclassing.py`` or ``tf_nn_sequential.py``.

A third NN generator, ``forecaster``, wraps the network in a time-series
pipeline (see :doc:`generators/forecaster`). Its ``config`` holds the
forecaster settings (``window``, ``horizon``, ``season``, ``difference``,
``log``, ``calendar``, ``standardize``, ``seed`` or ``seeds``, ``description``)
plus ``channel_last``; the response is ``forecaster_<model name>.py`` (a name
outside ASCII is sent as ``filename*=UTF-8''...``). Invalid settings, and a
network whose first layer does not read the window or whose last layer does not
return the horizon, are a 400 naming every problem.

**JSON ↔ BUML.** The ``/export-buml`` endpoint converts an NN diagram JSON
into a BUML Python file (``nn_model.py``) that reproduces the model when
executed. The converse path through ``/get-json-model`` auto-detects NN BUML
content by the presence of ``.add_layer(``, ``.add_tensor_op(``,
``.add_sub_nn(``, ``.add_configuration(``, ``.add_train_data(``, or
``.add_test_data(``.

**Validation.** ``/validate-diagram`` for ``NNDiagram`` runs the full
processor and surfaces ``ValueError`` as per-line validation errors rather
than a 500 response. Only ``ValueError`` is caught: any other exception
escaping the processor is mapped to a generic HTTP 500 by
``@handle_endpoint_errors``. The processor verifies whitelists for
``padding_type``, ``pooling_type``, ``return_type``, ``task_type``, ``input_format``,
``optimizer``, ``loss_function``, and ``metrics``, as well as conv layer
``kernel_dim`` / ``stride_dim`` lengths, and detects transitive
``NNReference`` cycles among sub-networks.

**Determinism.** ``nn_model_to_json`` produces byte-identical output for
identical BUML NN models across runs — element IDs are derived from a
thread-local counter via ``uuid.uuid5`` under a fixed namespace.


Knowledge Graph Diagrams
^^^^^^^^^^^^^^^^^^^^^^^^

``KnowledgeGraphDiagram`` is a self-contained diagram type: its payload holds
``nodes``, ``edges`` and ``axioms`` and needs no cross-diagram reference. The
backend maps it to a ``KnowledgeGraph`` (see
:doc:`the KG metamodel <buml_language/model_types/knowledge_graph>`).

All KG endpoints live under ``/besser_api/kg`` (see the `Knowledge Graph`_
endpoint list); the paths below are relative to it.

**Import and export.** ``/kg/import-owl`` parses an OWL/RDF ontology into the
diagram JSON, and ``/kg/export/{fmt}`` writes it back as Turtle or RDF/XML.
Imports go through the upload checks described under *File Upload Limits*.

**JSON ↔ BUML.** ``/export-buml`` writes executable BUML Python
(``knowledge_graph.py``) through ``kg_model_to_code``. ``/get-json-model``
auto-detects KG content and reads it back; the file is validated by an AST
allowlist (``safe_load_buml``) and is never passed to ``exec``.

**Conversion.** ``/kg/preflight`` reports every element with no clean 1-to-1
B-UML mapping, each with a recommended and a skip action;
``/kg/to-class-diagram`` then produces the ``ClassDiagram``, applying the
chosen ``resolutions`` (``[{"issueId", "decision"}]``, ``decision`` being
``accept`` or ``skip``). See :doc:`buml_language/model_building/kg_to_buml`.

**Validation.** ``/validate-diagram`` runs the same preflight and OWL/SHACL
consistency checks as the editor's Refine KG dialog and reports findings only:
preflight issues and consistency violations are errors, other consistency
findings warnings. A consistency check that cannot finish (out of time, too
many checks running, pyshacl not installed) is a warning and leaves the diagram
valid, with ``failure`` set to ``timeout``, ``busy`` or ``unavailable``; shapes
pyshacl refuses to load are an error.

**LLM endpoints.** ``/kg/llm-clean`` and ``/kg/classify-orphans`` take a
JSON body: the ``diagram``, an optional ``description``, the ``provider``
(``anthropic``, ``openai`` -- the default -- ``mistral`` or ``nebius``), an
optional ``llm_model`` (the provider's default otherwise) and the caller's own
``api_key``. ``/kg/classify-orphans`` also takes ``nodeIds``, at most
``maxOrphanClassifyNodes`` per request (80 by default; the editor reads the
limit from ``/kg/config`` and sends larger sets in batches). The key is a
``SecretStr`` and is never logged. OpenAI is reached
through the transport in ``besser.llm.openai_chat``; the other providers go
through the Spec-Driven Agent's provider clients, with their retry loop off:
each model call is one attempt bounded by what is left of the request's
deadline (``llmRequestTimeoutSeconds``). The server-paid tiers and the
providers that need a ``base_url`` are not offered, so the server never opens a
URL the caller chose. A provider failure is an HTTP 502 whose message names the
provider but never carries the provider's response, which can echo part of the
key; the detail is logged instead. Request-shape errors (a missing field, an
unknown provider, a malformed ``llm_model``) are FastAPI's 422; blank keys and
empty or oversized ``nodeIds`` are 400s.

Request fields follow one rule: data fields are camelCase (``kgSignature``,
``llmIssues``, ``nodeIds``, ``issueId``), while the LLM credentials keep the
``provider`` / ``api_key`` / ``llm_model`` names used by every LLM feature of
the editor.

**Consistency report.** ``/kg/consistency`` returns ``issues`` whose
fields are camelCase like the rest of the API (``affectedNodeIds``,
``constraintNodeId``, ``specKind``, ``pathIri``, ``constraintLabel``, ...).
The validator reads its shapes from a graph built only from the shapes BESSER
itself writes (the constraint vocabulary of the RDF exporter, plus the shapes
the check adds for OWL disjointness and functional properties); every other
triple of an imported ontology is data, never a shape. SPARQL- and
JavaScript-based SHACL constructs are therefore never executed, and the server
never opens a URL the KG author chose. pyshacl runs in a child process with a
scrubbed environment that is killed after ``KG_CONSISTENCY_TIMEOUT_SECONDS``
(an ``sh:pattern`` can backtrack for ever; one longer than 1000 characters is
skipped with a warning). At most ``KG_CONSISTENCY_MAX_CONCURRENT`` checks run at
once; beyond that ``/kg/consistency`` answers HTTP 429. Outside the web backend
the check needs the ``kg`` extra: ``pip install besser[kg]``.

**Import warnings.** ``/kg/import-owl`` returns a ``warnings`` list of
``{code, message}`` entries for anything the importer had to skip (for example
``SHACL_QUALIFIED_COUNT_INVALID``, a ``sh:qualifiedMinCount`` that is not an
integer). The editor shows them as toasts. ``/kg/to-class-diagram`` returns its
own, for example ``SHACL_COUNT_INVALID`` when a ``sh:minCount`` or
``sh:maxLength`` is not a whole number and the constraint is skipped.

**Determinism.** Importing the same ontology file twice through
``/kg/import-owl`` yields the same diagram JSON, blank-node ids included, and the
preflight and consistency reports computed on a given diagram carry the same
issue ids every time. A test imports one file twice and compares the two
results.

BPMN Diagrams
^^^^^^^^^^^^^

Projects store BPMN entries under ``BPMN``; an individual diagram payload
has type ``BPMNDiagram``. The backend converts it to ``BPMNModel``, backed by
the :doc:`BPMN metamodel <buml_language/model_types/bpmn>`.
``/export-buml`` writes executable BUML Python, ``/get-json-model`` reads
it back, ``/validate-diagram`` runs the metamodel's ``validate()``, and
the BPMN generator emits vendor-neutral BPMN 2.0 XML.


The Agentic extension is represented by ``AgenticTask``, ``AgenticGateway``,
and ``AgenticLane`` subclasses. The converter consumes the ``isAgentic`` flag
on the node ``data`` and preserves ``reflectionMode``, ``reflectionReviewerLaneId``,
``gatewayRole``, ``trustScore``, lane ``role``, lane ``multiplicity`` (stored as
``AgenticLane.swarm_size``), ``agentDiagramRef``, and ``governanceDsl``. Flows
stay standard BPMN flows and carry no agentic fields.

In project-level deployment generation, BPMN provides the process context for
multi-agent system runtime behavior: lane ``agentDiagramRef`` values resolve gateway
owners to Agent diagrams, ``governanceDsl`` on merging gateways is attached to
the owner agent, and BPMN sequence-flow ids are used to route A2A messages into
the correct governed merge (``services/governance/swarm_bindings.py``).

An invalid Governance DSL on a merging gateway raises
``GovernanceDslValidationError``, which the endpoints report as **HTTP 422**
with the gateway name and the parser message. A missing ``governancedsl``
package raises ``ConfigurationError`` (**HTTP 500**, naming the package to
install).

Component and Deployment Diagrams
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The backend handles ``ComponentDiagram`` and ``DeploymentDiagram`` as the
whole-swarm structural and runtime-allocation views backing the
:doc:`UML Component <buml_language/model_types/uml_component>` and
:doc:`UML Deployment <buml_language/model_types/uml_deployment>` metamodels.
They are standalone diagrams for normal import/export, and they also
participate in project-level multi-agent system generation.

Their v4 node and edge types and ``data`` fields are listed in the
`UML v4 wire shape <https://github.com/BESSER-PEARL/BESSER/blob/development/docs/source/migrations/uml-v4-shape.md>`__ document.

**Component dependency JSON.** A ``ComponentDependency`` edge carries its agentic
kind in ``data.stereotype``. The five tokens are ``knows``, ``uses``,
``supervises``, ``submits`` and ``collaborates``. Use one kind per edge.
For a collaboration, store one edge per unordered pair of distinct
agents with the same effective role. The optional ``data.collaborationDirection``
field is exclusive to ``collaborates`` dependencies. Use ``"directed"`` for
source-to-target traversal or ``"reciprocal"`` for traversal in either direction.
An omitted field denotes a legacy reciprocal collaboration; two such
edges between the same agents in opposite directions, as older editors
derived from BPMN lanes, load as one, with a warning. JSON and B-UML
round trips preserve the explicit direction, edge ID, endpoint order
and layout. Agent nodes carry one role token, including ``none`` for an
unassigned role. An ordinary UML dependency can carry its own free-form
stereotypes, such as ``«use»``. On a typed dependency, the JSON importer drops
a ``{permission: ...}`` suffix left by the retired permission API and logs a
warning, as the editor does. It also reads the retired ``has`` from an agent to
a skill as ``knows``, and ``revises`` from a solution to a supervision agent as
``submits``, with a warning; other retired kinds stay ordinary dependencies.
The importer interprets these five tokens as typed relationships, including
when the JSON came from a Python ``ComponentDependency`` with that stereotype.
A Python ``AgenticEdge`` declares the kind explicitly and supports
``interface_binding``.
The B-UML importer reads a file saved with the older profile the same way
(``AgenticEdgeKind.HAS`` and the other retired kinds, a two-way collaboration),
drops ``Permission(...)``, ``permissions=`` and a ``GRANTED`` edge to a
permission, and lists each change in the import's ``warnings``.

A dependency with an explicit capability binding is an edge of the model's
``edges`` list with the binding in ``data``. Endpoint and interface references
are node IDs in the same diagram.

.. code-block:: json

    {
      "id": "search-dependency",
      "type": "ComponentDependency",
      "source": "agent",
      "target": "search-skill",
      "data": {
        "stereotype": "knows",
        "interfaceBinding": {"required": "agent-query", "provided": "skill-search"}
      }
    }

Both binding IDs must name ``componentInterface`` nodes. Model ownership
with a ``ComponentRequiredInterface`` edge from ``agent`` to ``agent-query`` and
a ``ComponentProvidedInterface`` edge from ``search-skill`` to ``skill-search``.
Omit ``interfaceBinding`` for a capability with zero modeled interfaces or
to use the single-interface shorthand. A provider exposing several interfaces
requires an explicit pair. A missing component endpoint or a dangling
interface reference on a participating required or provided edge
is a conversion error. The backend checks the agentic relationship rules
before emitting JSON or Python. See the :doc:`UML Component model
<buml_language/model_types/uml_component>` for the endpoint and role rules.

**JSON ↔ BUML.** ``/export-buml`` converts a Component, Deployment, or BPMN
diagram JSON into a BUML Python file; ``/get-json-model`` reads it back,
autodetecting the diagram type. ``/validate-diagram`` runs the metamodel
``validate()`` for supported diagram types.

**Cross-diagram references.** Within a project, component ``realizes`` and
deployment artifact ``manifests`` values resolve against peer diagrams;
``/export-buml`` of a project rejects dangling references. The Deployment
diagram's ``DeploymentComponent`` element is imported as a
``DeploymentComponent`` and manifests nothing itself.
Agentic deployment artifacts can also carry ``agentModelRef``: the Agent
diagram id that should be baked into that artifact's Docker Compose build
context.

**Project generation.** ``POST /generate-output-from-project`` gives deployment
generators access to the full project. For ``docker_compose``, the backend
builds an ``AgentDiagram`` id -> BUML Agent map, annotates each Agent with A2A
tags from the raw Agent diagram JSON, attaches Governance DSL from the BPMN
merge gateways, and passes the map to the Docker Compose generator so LOCAL
artifacts with resolvable ``agentModelRef`` values receive runnable BAF build
contexts.

Middleware and Request Security
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Four middlewares wrap every request, outermost first:

- **Request logging** (``middleware/request_logging.py``) -- a UUID request ID,
  timing, and a warning for any request slower than one second.
- **CORS** -- origins come from ``CORS_ORIGINS`` (comma-separated) or the
  built-in ``DEFAULT_CORS_ORIGINS``. Credentials are allowed; methods are
  ``GET``/``POST``/``PUT``/``DELETE``/``OPTIONS``; the allowed request headers
  are ``Content-Type``, ``X-GitHub-Session``, ``Content-Disposition``,
  ``Authorization`` and ``Idempotency-Key``, and ``Content-Disposition`` plus ``X-BESSER-Run-Id`` are
  exposed to the browser.
- **Request size limit** -- bodies over **50 MB** are rejected with ``413``,
  checked both from ``Content-Length`` and from the read body so the header
  cannot be spoofed. This is a global ceiling on top of the per-file limits
  below.
- **Security headers** -- ``X-Content-Type-Options: nosniff``,
  ``X-Frame-Options: DENY``, ``Referrer-Policy``, ``Permissions-Policy``,
  HSTS, and a Content-Security-Policy on every response.

Per-client rate limits apply to the agent simulator (see `Agent Simulation`_)
and to test-link deploys (see `Test Links`_). A client is its address as uvicorn
reports it: behind a reverse proxy, that is the proxy's address, shared by every
user, unless ``FORWARDED_ALLOW_IPS`` names the proxy (see `Environment Variables`_).
The other throughput controls are
``BESSER_LLM_MAX_CONCURRENT_RUNS`` (default 10) on spec-driven runs and GitHub
imports (``/spec-driven/import-github-run``), which answers ``429`` when the
slots are full, and ``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` (default 2)
on the runs of one client IP address (IPv6 by ``/64``), which answers ``429``
past that share. The per-client cap is off unless ``BESSER_TRUSTED_PROXIES``
names the reverse proxies whose ``X-Forwarded-For`` the backend may believe.
Starting or resuming a run that is already in flight answers ``409``. See
:doc:`spec_driven_agent/configuration`.

API Endpoints
-------------

Service
^^^^^^^

These two are declared on the application itself rather than through a router,
so the paths below are complete as written:

- ``GET /health`` -- liveness probe for load balancers and monitoring. Note it
  has **no** ``/besser_api`` prefix. It answers 200 ``{"status": "ok"}``, or
  503 ``{"status": "unavailable"}`` when shell tools are enabled
  (``BESSER_LLM_ENABLE_SHELL_TOOLS``), the sandbox is mandatory (Linux, with
  ``BESSER_LLM_SHELL_SANDBOX`` not ``off``) and it cannot start, or when the
  spec-driven run store cannot be written. Where shell commands run unconfined
  by design (another platform, or the policy set to ``off``) a failing sandbox
  selftest does not make it unavailable. The body carries the
  status only; the reason is logged at warning level.
- ``GET /besser_api/`` -- API root: API version, the running BESSER version
  (``besser_version``) and, when the Docker image was built with ``GIT_SHA``,
  its commit (``besser_build``), the list of supported generator keys, and a
  map of the main endpoint paths. The editor reads ``besser_version`` to stamp
  its JSON exports: ``besserVersion`` is that value, omitted when the backend
  is unreachable, and ``editorVersion`` is the web editor's own package
  version, built into the frontend.

Code Generation
^^^^^^^^^^^^^^^

- ``POST /generate-output`` -- Single diagram to code generation
- ``POST /generate-output-from-project`` -- Multi-diagram project generation (e.g., WebApp needs ClassDiagram + GUINoCodeDiagram)

Every ZIP these endpoints return (and every GitHub deploy) has a
``BESSER_GENERATION.md`` at its root: the BESSER version, the build commit when
set, the generator and the user-facing options that shaped the output (never
credentials), plus a link back to the BESSER repository. It carries no timestamp, so the same model still yields the same
files. A Spec-Driven Agent run adds a *This run* section with what was built
and what was verified (see :doc:`spec_driven_agent/how_it_works`). A single-file download starts with a ``Generated by BESSER <version>``
comment when it is a ``.py`` or ``.sql`` file; JSON, BPMN XML and Turtle files
have no safe place for one and are returned unchanged.

Spec-Driven Agent
^^^^^^^^^^^^^^^^^

Fourteen endpoints under ``/spec-driven/*`` back the
:doc:`Spec-Driven Agent <spec_driven_agent/index>` -- the hybrid pipeline that
runs a deterministic generator, lets an LLM customise its output, then validates
and repairs the result: ``generate``, ``preview``, ``config``,
``runs/{run_id}``, ``runs/{run_id}/events``, ``runs/{run_id}/events.json``,
``resume/{run_id}``, ``cancel/{run_id}``, ``finish/{run_id}``, ``download/{run_id}``,
``download/{run_id}/model``, ``push-to-github``, ``import-github-run`` and ``import-generated-code``,
plus ``/run-principal``, which mints the principal a run belongs to (see
:ref:`spec-driven-run-ownership`).

They are documented once, with the agent, rather than twice: see
:doc:`spec_driven_agent/api` for the endpoint table, the request contract, the
SSE event types and a worked ``curl`` example.

Backend-side notes that do not belong in the contract:

- The ``api_key`` field on ``/spec-driven/generate`` is a ``SecretStr``: never
  logged, never echoed in an event, never persisted. ``/spec-driven/preview``
  has no ``api_key`` field at all, and makes no LLM call -- it is pure local
  computation.
- ``/spec-driven/push-to-github`` pushes the run's *stored* code, not a fresh
  deterministic regeneration, which would discard the LLM's customizations.
- The pushed ``README.md`` keeps the agent's text and ends with a block between
  ``<!-- besser:begin -->`` and ``<!-- besser:end -->``: a "Built with BESSER"
  badge, a link that opens ``buml/domain_model.py`` in the editor (``?buml=``),
  ``BESSER_GENERATION.md``, a "Continue from GitHub" line and a list that says
  what ``.besser_recipe.json``, ``.besser_attribution.json``,
  ``.agent-trace/<run id>.json``, the AI commit headers (``AI-Tool``,
  ``AI-Model``, ``AI-Role``, ``AI-Tokens``, ``BESSER-Origin``) and
  ``buml/diagrams.json`` are; when the project has a trace, it says the trace is
  in ``buml/diagrams.json`` under ``trace``. The editor reads a public
  ``?buml=`` file from ``raw.githubusercontent.com`` and a private repo's file
  through ``GET /github/file`` with the user's GitHub sign-in, so every block
  keeps the link; a new private repo's block adds that the link opens the model
  for anyone signed in to GitHub who has access. The backend does not look up
  the visibility of an existing repo, so that block has no such line. A new repo whose
  run has no README gets one titled with the repo name, followed by the
  project's description (left out when blank) and the date it was generated.
  Each push renders the block again in
  place, also when an edit removed only its begin marker (the block then starts
  at its rule and badge, when its ``Generated by`` line still follows them, else
  at its end marker), and a run seeded from the repo starts without it, so
  its lines are never attributed to a person.
- ``/spec-driven/push-to-github``, ``/spec-driven/import-github-run`` and
  ``/spec-driven/import-generated-code`` require the ``X-GitHub-Session``
  header, like the other GitHub endpoints below.
- A run's owner is checked by ``run_access.allows``
  (``services/spec_driven/run_access.py``) on each run-scoped route, from the
  ``X-BESSER-Principal`` header (``RunPrincipalDep``) and the run's owner
  record in the run workspace; ``SpecDrivenRuntime.run_access_mismatches``
  counts the mismatches per route and reason, and ``BESSER_RUN_ACCESS_MODE``
  says whether one is refused.
- ``/spec-driven/import-github-run`` answers ``422`` for an owner or repository
  name that does not match ``^[A-Za-z0-9_.-]+$`` or consists only of dots
  (both are interpolated into GitHub API paths) and for a ``model_path`` that
  is not a relative ``.json`` path inside the repository. Like any invalid
  body, this is checked before the ``X-GitHub-Session`` header. It answers
  ``400`` for a repository over the import limits: a 100 MB archive, 500 MB
  unpacked, or 50,000 files. The response detail says which limit was hit.

BESSER Lab
^^^^^^^^^^

Twenty-four routes under ``/lab/*`` back :doc:`BESSER Lab <spec_driven_agent/lab>`,
the private instance in which the BESSER team develops BESSER. Each needs the
``X-GitHub-Session`` header of a login in ``BESSER_LAB_ALLOWED_LOGINS``
(``LabUserDep``) and answers 404 while ``BESSER_LAB_ENABLED`` is off, 401
without a valid session, 403 for a login not on the list and 503, with the
reason, on a lab that could not start. They are registered on every instance,
so the OpenAPI schema does not depend on ``BESSER_LAB_ENABLED``. A refusal
answers ``{"detail": {"code", "message"}}`` with the status of its code:
``change_busy`` 409, ``runs_full`` 429, ``user_cap`` 409, ``instance_cap``
409, ``not_owner`` 403, ``preview_full`` 409, ``not_found`` 404, ``state``
409. Every allowed login may see and continue any change; dropping one is for
its owner or an admin.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Route
     - Body / query
     - Answer
   * - ``GET /lab/home``
     -
     - ``LabHomeResponse``: the user, the bases, the runs in progress, the
       month's meters, the preview slots, the link mode, the team memory's
       state
   * - ``GET /lab/changes``
     -
     - ``LabChangesResponse``: open changes and drafts, last updated first, then
       the 10 most recently closed
   * - ``GET /lab/branches``
     -
     - ``LabBranchesResponse``: the branches on GitHub a change can start from
       besides the base branches (``state``)
   * - ``POST /lab/change``
     - optional ``LabCreateChangeRequest`` (``baseBranch``)
     - ``LabChangeDetail``: a new draft owned by the user (``user_cap``,
       ``instance_cap``, ``state``)
   * - ``GET /lab/change``
     - ``changeId``
     - ``LabChangeDetail``: files, last run, branches, bases, thread, run
       records
   * - ``POST /lab/message``
     - ``LabMessageRequest`` (``changeId`` required; ``action``, ``project``,
       ``review``, ``issue``)
     - An SSE stream of the Spec-Driven Agent's event types; ``done.lab`` is
       ``LabDone``. ``POST /spec-driven/cancel/{run_id}`` stops it
   * - ``POST /lab/pull-request``
     - ``LabPullRequestRequest`` (``changeId``, ``title``, ``body``,
       ``closesIssues``)
     - ``LabPullRequestsResponse``: the draft pull requests and
       ``checksNote``. 400 (``bad_request``) for an issue that is not the change's, 401 when
       GitHub refuses the user's sign-in
   * - ``POST /lab/change/split``
     - ``LabChangeRequest``
     - ``LabSplitResponse``: the GitHub issues made for the parts of the split
       the plan proposes, in order. Refused (``state``) when the plan proposes
       none or the build started; 401 when GitHub refuses the user's sign-in
   * - ``POST /lab/change/drop``
     - ``LabChangeRequest``
     - ``LabChangesResponse`` (``not_owner`` for anyone but the owner or an
       admin)
   * - ``POST /lab/change/close``
     - ``LabChangeRequest``
     - ``LabChangeDetail``; refused (``state``) while a pull request is open or
       work is not on GitHub
   * - ``POST /lab/change/update-base``
     - ``LabUpdateBranchRequest`` (``changeId``, ``repo``)
     - ``LabUpdateBranchResponse``: GitHub's update-branch with an open pull
       request, else a local merge; conflicts are left for a build step
   * - ``GET /lab/diff``
     - ``changeId``, optional ``repo`` and ``path``
     - ``LabDiffResponse``: the working trees against their bases, redacted;
       refused for a draft and a closed change
   * - ``GET /lab/review``
     - ``changeId``
     - ``LabReviewResponse``: each pull request's state, CI checks with
       failing log tails, reviews and comments, ``lifecycle``, ``closable``
       and when to ask again
   * - ``GET /lab/preview``
     -
     - ``LabPreviewView``: every slot, its change and its three services
   * - ``POST /lab/preview/slot``
     - ``LabTakeSlotRequest`` (``changeId``)
     - ``LabPreviewSlot``: the slot now showing the change (``preview_full``)
   * - ``POST /lab/preview/slot/touch``
     - ``LabTouchSlotRequest`` (``slot``)
     - 204: the user still uses the slot
   * - ``POST /lab/preview/key``
     - ``LabPreviewKeyRequest`` (``slot``, ``changeId``, optional ``llm``)
     - ``LabPreviewSlot``: the slot's assistant runs on the user's key, held in
       memory only; without ``llm`` the key is removed
   * - ``POST /lab/preview/restart``
     - ``LabPreviewRestartRequest`` (``slot``, optional ``service``)
     - ``LabPreviewView``
   * - ``GET /lab/preview/logs/{service}``
     - ``slot``, ``lines`` (1 to 2000, default 200)
     - ``LabPreviewLog``: the end of one service's log, redacted
   * - ``GET /lab/settings``
     -
     - ``LabSettingsResponse``: repositories and bases, limits, admins, the
       month's spending, the link mode
   * - ``POST /lab/settings/refresh-bases``
     -
     - ``LabSettingsResponse``, after fetching every base branch
   * - ``GET /lab/audit``
     - ``month`` (``YYYY-MM``, default the current UTC month)
     - ``LabAuditResponse``: the month's audit log and what each login spent
   * - ``GET /lab/memory``
     -
     - ``LabMemoryResponse``: the team notes and whether the memory is on
   * - ``POST /lab/memory``
     - ``LabNoteInput`` (optional ``fromProposal``)
     - ``LabNote``: a note approved by the user
   * - ``PUT /lab/memory/{note_id}``
     - ``LabNoteInput``
     - ``LabNote``
   * - ``DELETE /lab/memory/{note_id}``
     -
     - 204
   * - ``POST /lab/memory/proposals/dismiss``
     - ``LabProposalRef`` (``changeId``, ``id``)
     - 204: the proposed note is not kept

Routes elsewhere that behave differently on a lab instance:
``POST /spec-driven/generate`` and ``POST /spec-driven/resume/{run_id}`` answer
404; the run routes (``GET /spec-driven/runs/{run_id}``, its ``/events`` and
``/events.json``, ``POST /spec-driven/cancel/{run_id}``) need an allowed login,
and a lab run stops only for its starter, the change's owner or an admin (403
otherwise); ``GET /github/auth/callback`` refuses a login not on the list and
redirects to ``<DEPLOYMENT_URL>?error=not_allowed#login=<login>``;
``GET /github/auth/login?prompt=select_account`` passes that value to GitHub,
which then shows its account picker. ``GET /spec-driven/config`` reports
``"lab": {"enabled": bool}``. Shapes, rules and the ``LabDone`` example are in
:doc:`spec_driven_agent/lab`.

The service modules, in ``services/lab/``:

- ``service.py`` -- ``LabService``, built by the lifespan
  (``create_lab_service``) and kept on ``app.state.lab``: changes and their
  locks, runs (a slot of ``BESSER_LAB_MAX_CONCURRENT_RUNS`` and a cost
  reservation each), the change actions, the ledgers of each change, the
  preview pool, settings, audit view, team memory and the base refresh task.
  ``LabRefusal`` (code, message, status) is defined here.
- ``runner.py`` -- ``LabRunner``: one message through ``LabSession.handle`` in
  a worker thread, streamed as Spec-Driven SSE events; a build is committed as
  the requesting login; however the stream ends, the run is given back to the
  service.
- ``thread.py`` -- ``ChangeThread``: the change's conversation,
  ``thread.jsonl``.
- ``access.py`` -- ``LabUser``, the allowed logins and the admins.
- ``audit.py`` -- the monthly audit log, ``audit/<YYYY-MM>.jsonl``.
- ``budget.py`` -- the monthly caps per login and for the lab, and each run's
  cost reservation.
- ``pull_requests.py`` -- pushes a change's branches and opens or updates its
  draft pull requests, with the lab-owned block of their bodies.
- ``review.py`` -- the review loop: the pull requests' status, update from the
  base, the build message of a review task.
- ``diff_view.py`` -- the change's diff as ``GET /lab/diff`` sends it: capped
  and redacted per file.
- ``github_reader.py`` -- ``LabGitHubReader``: the lab agent's GitHub reads,
  with the requesting user's token.
- ``model_proposal.py`` -- a plan's class diagram to the editor's JSON, and
  the change's diagram back for the next step.
- ``preview.py`` -- ``PreviewPool``: the Try it slots, each running a change's
  backend, editor and modeling agent in the sandbox.
- ``llm_proxy.py`` -- the preview's key-holding LLM proxy, a lifespan task of
  the lab backend.

Telemetry (research study mode)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``POST /telemetry/event`` -- Accept one opt-in study telemetry event. Always
  returns 204 for well-formed input whether or not it was stored, so the
  endpoint cannot be used to probe server configuration.
- ``GET  /telemetry/report`` -- Aggregated report (Markdown by default, CSV via
  ``?format=csv``). Requires an ``X-Telemetry-Token`` header matching
  ``BESSER_TELEMETRY_ADMIN_TOKEN``; a missing or wrong token, including one
  with non-ASCII characters, answers ``403``.

Study mode records how participants of a facilitated research study use the
editor. It is off by default and needs two opt-ins at once:

- **The participant's link.** The editor tab must be opened with
  ``?study=<label>`` (``?pilot=<label>`` is accepted as an alias). The label
  is a short token such as ``P3``, matching ``^[A-Za-z0-9_-]{1,16}$``, never a name or email. It lives in the
  tab's ``sessionStorage``, the editor shows a notice for as long as it is
  set, and closing the tab ends it. Every event carries this label; one
  without it is dropped.
- **The server's switch.** ``BESSER_TELEMETRY_ENABLED=1`` (or ``true``).
  Without it nothing is written, even for labelled events.

What is recorded, per tab session id and participant label:

- ``prompt`` (from the modeling agent) -- the message text (at most 2000
  characters), what the assistant did with it, and the diagram type.
- ``run_summary`` (recorded in-process by the Spec-Driven runner, never
  accepted over HTTP) -- outcome (``success`` for a completed run,
  ``completed_with_blockers`` or ``completed_unverified`` for a finished run the
  run record calls so, ``incomplete``, ``cancelled`` for a run cancelled after it wrote
  files, or ``failed:<code>``), duration, turns, tokens, cost, model,
  validation blockers, and how many output files the generator wrote versus
  the LLM. For these runs the run trace (which includes the first 500
  characters of the instructions) is also copied to
  ``<BESSER_TELEMETRY_DIR>/traces/``.
- ``delivery`` (from the editor) -- a download, a push to GitHub, or a
  continue-from-repository import, with the run id.

Each session is one append-only JSON-lines file,
``<BESSER_TELEMETRY_DIR>/<session>.jsonl``; the collector caps each payload at
8 KB. Nothing expires automatically: the operator deletes the files when the
study's data is no longer needed. Runs of sessions without a study label are
never written to this directory.

Agent Personalization
^^^^^^^^^^^^^^^^^^^^^

These endpoints back the :doc:`agent personalization <generators/agent_personalization>`
workflow. They consume a serialized :doc:`UserDiagram <buml_language/model_types/user_diagram>`
and return a structured agent configuration.

.. note::
   The three ``*-agent-config-*`` endpoints below require a signed-in GitHub
   session: they read the ``X-GitHub-Session`` header and answer **401** when
   it is missing or expired. ``/personalize-gui-page`` and
   ``/transform-agent-model-json`` are open.

- ``POST /recommend-agent-config-llm`` -- LLM-based recommendation. Body:
  ``{userProfileModel, userProfileName?, currentConfig?, model?}``. Requires an
  OpenAI API key (passed in the request body, top-level
  ``openai_api_key``/``openaiApiKey``/``apiKey``, or under
  ``system.openaiApiKey``, or via ``OPENAI_API_KEY`` env var). Returns
  ``{config, source: "openai", model, generatedAt}``.
- ``POST /recommend-agent-config-mapping`` -- Deterministic rule-based
  recommendation. Same request body shape (no OpenAI key needed). Returns
  ``{config, matchedRules, signals, source: "manual_mapping", generatedAt}``.
- ``GET  /agent-config-manual-mapping`` -- The full rule table used by the
  deterministic recommender. Returns ``{mapping, source, generatedAt}``, where
  ``mapping`` is ``{version, sourceDocument, notes, allowedValues, rules}`` and
  each rule carries ``id``, ``label``, ``summary``, ``priority``, ``evidence``,
  ``matchMode``, ``conditions`` and ``recommendation``. Useful for UIs that
  want to show "why this recommendation".
- ``POST /transform-agent-model-json`` -- Apply an agent configuration to an
  agent diagram and return the personalized agent model JSON (used by the
  editor's "apply personalization" action).
- ``POST /personalize-gui-page`` -- Adapt a GrapesJS page snapshot
  (``{components, css}``) in style and content for a user profile, via an LLM.
  Returns ``{guiPage: {components, css}, source, model, generatedAt}``. Needs
  an OpenAI key (request body or ``OPENAI_API_KEY``). Body: ``guiPage``,
  ``userProfileModel`` (a UserDiagram model), and optionally ``pageName``,
  ``model``, ``guiPersonalization`` and ``adaptFromProfile``.

  - ``guiPersonalization`` holds the explicit rules of the profile's GUI target:
    ``presentation`` (``language``, ``languageComplexity`` -- ``original`` or
    ``simple`` --, ``sentenceLength`` -- ``original``, ``concise`` or
    ``verbose``) and ``content`` (``adaptContentToUserProfile``,
    ``summarizeLongContent``, both booleans). A wrong type or value is a 400.
    The rules rewrite only text slots, and the page structure is kept.
  - ``adaptFromProfile`` (boolean, default ``true``) switches the general,
    profile-driven LLM rewrite of the page on or off. ``false`` applies only the
    explicit ``guiPersonalization`` text rules.
  - With ``summarizeLongContent``, a short summary is inserted above each long
    text block, marked ``data-besser-gui-summary`` in its attributes; the full
    text is kept. Summaries are part of the returned ``guiPage``.

- ``POST /generate-gui-audio`` -- Synthesize the speech of the text blocks of a
  GUI page, on demand, for the editor's read-aloud preview. Body:
  ``{guiPage: {components: [...]}, language?}`` (``language`` is at most 64
  characters; a block's own ``lang`` attribute wins). Returns
  ``{clips: [{text, path, language, mimeType, audio, isSummary}], blocks}``:
  one clip per text block, ``audio`` being base64 WAV, ``path`` the block's
  place in ``guiPage``. Labels, headings, forms, tables, code and bound content
  are skipped. A page is limited to 128 text blocks and 80000 characters; beyond
  that the answer is a 400. The provider, model, voice and credentials come only
  from the server's environment (``BESSER_GUI_TTS_*``, ``OPENAI_API_KEY``,
  see :doc:`generators/gui_tts`), never from the request. The response is
  ``Cache-Control: no-store`` and nothing is stored on the server. A provider
  failure is a 500.

**Read-aloud audio in the web app export.** ``POST /generate-output`` for the
``web_app`` generator synthesizes the audio of every text marked
``data-besser-read-aloud`` while it generates, into the app's ``public/audio``
(see :doc:`generators/react`). The preview's limits apply to the whole request:
all pages of all personalization versions together. Its ``config``
accepts:

- ``openaiApiKey`` -- The key for the speech calls (OpenAI provider); without it
  the server's ``OPENAI_API_KEY`` is used.
- ``readAloudAudio`` -- ``false`` generates the app without audio: the texts
  stay plain text and no speech call is made.

When the audio cannot be produced (no key for the TTS provider, or a page over
the limits), the export answers **409** with the reason in ``detail`` instead of
failing the whole generation; the web editor then asks whether to generate again
with ``readAloudAudio: false``. The GitHub deploy and Spec-Driven runs generate
the web app without audio.

Conversion
^^^^^^^^^^

- ``POST /export-buml`` -- Diagram JSON to BUML Python code
- ``POST /export-project-as-buml`` -- Full project to BUML Python code. An optional ``trace`` (trace file JSON) is written as a ``TRACEABILITY`` section, without file contents (hashes, paths and line ranges are kept; the editor's JSON export keeps the contents); an invalid trace is a 400. When the file with the trace would be over ``MAX_BUML_SIZE`` (2 MB, what the import accepts), the trace is left out: the file starts with a ``# BESSER: trace left out:`` comment and the response carries the reason in the ``X-BESSER-Warning`` header
- ``POST /get-json-model`` -- BUML Python file to JSON (auto-detects diagram type)
- ``POST /get-project-json-model`` -- BUML project file to JSON. Both import endpoints answer 400 with the
  reason when a model cannot be read, and list in ``warnings`` (``{code, message}``) what they repaired to
  load it, e.g. a composition whose owner end was not navigable. ``/get-json-model`` also lists the parts of an
  agent file it could not read (``buml-import-partial``) rather than returning a shorter diagram silently.
  ``trace`` holds the trace file JSON of the file's ``TRACEABILITY`` section (null when it has none). That section
  is loaded with the same AST allowlist as the models, restricted to the traceability metamodel, with the size caps
  of a whole project file (2 MB). The trace is best effort: a section that fails to load, or a file exported without
  its trace, gives ``trace: null`` and a ``warnings`` entry with code ``trace-not-imported``; the project imports.
  A Component diagram that cannot be read is skipped with a ``buml-import-repaired`` warning that names
  it; the project's other diagrams import.

  Updating an existing diagram from a file: ``/get-json-model`` takes an optional ``existing_model`` form field,
  the editor's v4 model of the diagram the file updates (as JSON text; a project diagram entry with the model
  under ``model`` works too). For a Class, Agent or State Machine diagram the import is then laid out like it
  (``services/converters/layout_adoption.py``): an element matched by id, or else by type and name inside its
  matched parent, keeps its id, position and size (the size grows when its new content needs more room), as do
  its attribute, method and body rows and the agent's components; a renamed element is recognised only when its
  connections to matched neighbours are unchanged; a new element is placed next to a matched neighbour it is
  connected to; a matched edge keeps its id, handles and bend points (the points are dropped when an end grew).
  ``warnings`` reports the outcome: ``layout-adopted`` (summary and edge counts), ``element-renamed``,
  ``element-added`` (with ``placedNextTo``) and ``element-not-in-import``, each with the ``elementId``, ``type``
  and ``name``. An ``existing_model`` that is not JSON, not a v4 model, of another diagram type, or of a type
  without layout adoption leaves the import as is, with a ``layout-not-adopted`` warning saying why. Without the
  field the response is unchanged
- ``POST /get-json-model-from-image`` -- Image to ClassDiagram JSON (requires OpenAI API key)
- ``POST /get-json-model-from-kg`` -- **Deprecated.** Knowledge graph (TTL/RDF/JSON) to ClassDiagram JSON through OpenAI (requires an OpenAI API key). Use ``/kg/import-owl`` and ``/kg/to-class-diagram`` instead
- ``POST /csv-to-domain-model`` -- CSV **or XLSX** files to domain model JSON (both extensions are accepted; XLSX needs ``openpyxl``)
- ``POST /sdmx-to-domain-model`` -- The structure of an SDMX dataflow to domain model JSON, same response as ``/csv-to-domain-model``.
  Body: ``{"provider": "ecb", "dataflow": "EXR"}`` or ``{"baseUrl": "https://...", "dataflow": "AGENCY,ID,VERSION"}``
  (``agency``, ``version`` and ``modelName`` are optional; ``baseUrl`` only when ``BESSER_SDMX_ALLOW_CUSTOM_URL`` is on).
  Fetched in safe mode: https on port 443 to public addresses only, each connection pinned to the address that was
  checked, within the ``BESSER_SDMX_*`` limits below. 400 for invalid input, 404 for an unknown dataflow, 413 when
  too large, 502 when the provider fails, 503 when too many imports are running, 504 when the import takes too long.
  See :doc:`buml_language/model_building/sdmx_to_buml`.
- ``GET /sdmx-providers`` -- The preset SDMX providers (``key``, ``name``, ``baseUrl``, ``agency``) and ``customUrlAllowed``
- ``POST /transform-agent-model-json`` -- Agent model transformation with personalization
- ``POST /get-svg`` -- B-UML class-diagram file to an auto-laid-out SVG. Rendering is delegated to the WME Node server (``WME_NODE_SERVER_URL``, default ``http://localhost:8080``), which runs ELK auto-layout headlessly.

Knowledge Graph
^^^^^^^^^^^^^^^

The KG editor's own endpoints, all under ``/besser_api/kg`` (OpenAPI tag
``knowledge-graph``). ``/kg/import-owl`` and ``/kg/export/{fmt}`` are the
ontology round trip; the rest support the KG-to-ClassDiagram conversion and the
Refine KG dialog that precedes it.

- ``GET /kg/config`` -- The server-owned limits the editor reads before calling the LLM endpoints: ``{"llmRequestTimeoutSeconds": int, "maxOrphanClassifyNodes": int}``. Both values come from ``constants.py``, so the editor never hard-codes a limit the server enforces
- ``POST /kg/import-owl`` -- OWL/RDF ontology file (multipart field ``owl_file``; ``.owl``/``.ttl``/``.rdf``/``.xml``/``.nt``/``.n3``) to KnowledgeGraphDiagram JSON
- ``POST /kg/export/{fmt}`` -- KnowledgeGraphDiagram to Turtle (``ttl``) or RDF/XML (``owl``); the body's ``vocab`` field selects OWL restrictions, SHACL shapes, or both
- ``POST /kg/consistency`` -- OWL 2 + SHACL validation (pyshacl with OWL2-RL inference); 429 when too many checks are running
- ``POST /kg/preflight`` -- Preflight report: every KG element with no clean 1-to-1 BUML mapping, each with a recommended and a skip action
- ``POST /kg/to-class-diagram`` -- KnowledgeGraphDiagram to ClassDiagram JSON with OCL constraints, applying any preflight resolutions
- ``POST /kg/llm-clean`` -- LLM-suggested cleanup of the graph, using the caller's own LLM key (see above); the optional ``description`` adds context, otherwise the model infers the domain from the KG
- ``POST /kg/classify-orphans`` -- Per-node classification for orphan nodes deferred from the Refine dialog (``description`` is optional here too)
- ``POST /kg/apply-refinement`` -- Apply Refine KG decisions (``source`` selects the static analyzer or the LLM suggestions in ``llmIssues``) and return the cleaned KG

Traceability
^^^^^^^^^^^^

The editor records modeling traces itself and keeps the project trace in the
browser (see :doc:`buml_language/model_types/traceability`); the backend records
what only it sees, the trace links of a generation run. Under
``/besser_api/traceability`` (OpenAPI tag ``traceability``).

- ``POST /traceability/generate-output`` -- The ``/generate-output`` request plus ``actorName`` (the project owner; blank means ``anonymous``), for any generator ``/generate-output`` accepts (it runs the same dispatch); the diagram ``id`` is required. Returns JSON ``{fileName, mediaType, contentBase64, trace}``: the file or ZIP ``/generate-output`` would deliver, byte for byte, and the run's trace fragment (trace file JSON, ``projectId`` null) whose paths and line numbers refer to that delivery (paths inside the ZIP; ``BESSER_GENERATION.md`` and binary files are left out). Each diagram the run read is a root model artifact (the diagram id as ``elementId``, its B-UML metaclass as ``elementType``) linked to every text file of the delivery (``RuleEvidence`` ``generator:<key>``); a generator that records traces (see :doc:`generators/traceable_generator` and its :ref:`coverage table <traceable-generator-coverage>`) adds links from its elements, by the editor ids the converters give them, to their line ranges. A file an LLM step of the run wrote (the agent personalization) is linked by ``AIEvidence`` of that LLM, which the run then also calls. A file's content is kept in the trace up to ``TRACE_MAX_STORED_CONTENT_BYTES`` (1 MB) per file and ``TRACE_MAX_TOTAL_CONTENT_BYTES`` (4 MB, shared with Spec-Driven run traces) in all, in path order; past either only its hash is. The first 10,000 regions get line-range fragments; the files past them keep file-level links. The content kept has its credentials replaced by ``[REDACTED]`` (the delivery keeps them; ``contentHash`` is the delivered file's), see :doc:`buml_language/model_types/traceability`. 400 for a missing diagram id, and for what ``/generate-output`` refuses
- ``POST /traceability/generate-output-from-project`` -- The same for a ``/generate-output-from-project`` request plus ``actorName``: generators that read several diagrams (``web_app``: class, GUI and agent diagrams; ``docker_compose``: deployment, agent and BPMN diagrams; ``backend``: the class diagram and the NN diagrams its methods use) or a project's diagram. Every diagram the run reads needs its ``id`` (400 otherwise)

Validation
^^^^^^^^^^

- ``POST /validate-diagram`` -- Unified diagram validation (metamodel + OCL constraints).
  OCL invariants are evaluated against an object or user diagram only when
  ``BESSER_ENABLE_OCL_EVALUATION`` is on; otherwise they are checked for syntax only.
  For a ``KnowledgeGraphDiagram`` this runs the same preflight and OWL/SHACL
  consistency checks as the editor's Refine KG dialog, reporting findings only.
  ``contract_warnings`` repeats, as ``{code, message}``, the ``warnings`` the
  Spec-Driven Agent turns into blockers that no edit of the generated code can repair:
  ``mandatory_creation_cycle``, ``class_names_differ_in_case`` and
  ``attribute_names_differ_in_case``. The editor's assistant sends them, with the
  errors, in its one ``[auto-fix]`` repair request. ``failure`` is ``null`` when every
  check ran to the end; otherwise it says why one did not (``timeout``, ``busy``,
  ``unavailable``, ``internal_error``): the result is incomplete, so a client must not
  read it as a full check nor repair the diagram on its account (the editor's
  assistant then sends no ``[auto-fix]``).

  The response lists its messages as strings in ``errors``, ``invalid_constraints``, ``warnings`` and
  ``valid_constraints``, and repeats each of them, in that order, in ``findings``:
  ``{message, severity, elementIds}``, ``severity`` being ``error`` (``errors``, ``invalid_constraints``),
  ``warning`` or ``info`` (``valid_constraints``). ``elementIds`` are the ids of the submitted diagram's
  nodes, edges or node rows (attributes, methods, OCL rows) the message is about, most specific first, so the
  editor can select and centre them; it is empty when the check does not know the element or the element is
  not on that diagram (an OCL constraint of an object diagram's reference class diagram). Class, object and
  state machine diagrams carry ids: the conversion errors that name an element (duplicate or invalid names,
  unknown attribute types, inheritance cycles, links), every ``DomainModel`` and ``ObjectModel`` check, OCL
  results (the constraint, then its context class) and unnamed user profiles. The metamodel checks name their
  elements through :class:`~besser.BUML.metamodel.structural.structural.ValidationIssue`, a ``str`` carrying
  ``element_ids``.
- ``POST /check-ocl`` -- **Deprecated.** Kept for backwards compatibility; delegates to ``/validate-diagram``.
- ``POST /semantic-consistency-check`` -- Checks the satisfiability of a class diagram and its OCL constraints with
  the Alloy Analyzer (see :doc:`utilities/object_diagram_generator`)
- ``POST /generate-object-diagram`` -- Same search, but returns the instance found as an object diagram

Deployment
^^^^^^^^^^

- ``POST /deploy-app`` -- Docker Compose deployment for Django projects, on the backend's own host.
  Unless ``BESSER_ENABLE_DOCKER_DEPLOY`` says otherwise, served only to a local browser
  (loopback connection, no proxy headers), 403 otherwise; a failed or timed-out
  ``docker-compose`` answers 502 or 504 with the details in the server log.
- ``POST /feedback`` -- User feedback submission

Standalone Chatbot Deployment
"""""""""""""""""""""""""""""

The GitHub deploy endpoint supports a ``target: "agent"`` flag in
``deploy_config`` that switches the output from a full web-app to a standalone
chatbot (Streamlit frontend, Python backend, single-service Render blueprint).
This is the path used by the editor's "Publish to Render" action and reuses the
personalization flow end-to-end:

- Only an AgentDiagram is required (ClassDiagram / GUI are ignored).
- If the agent config carries a ``personalizationMapping``, it is normalized
  in-place before generation so the BAF generator sees profile *documents*
  rather than raw UML payloads.
- The generated ``render.yaml`` declares ``OPENAI_API_KEY`` as a secret env
  var the user must fill in on Render.

Test Links
^^^^^^^^^^

A test link deploys a project's web app to the BESSER app host: the one the
web-app generator makes from the project, or the one a Spec-Driven Agent run
wrote. The app host runs each app in a sandbox with no outbound network and serves it at
``https://<name>.<apps domain>`` until ``BESSER_APP_HOST_LIFETIME_HOURS`` have
passed. There is no account: one project has one app, named by the backend (12
random lowercase letters and digits) and proven by its ``key``, the HMAC-SHA256
of the name under ``BESSER_APP_HOST_TOKEN``. The backend stores nothing; the
editor keeps ``name`` and ``key`` with the project. Rotating the token
invalidates every existing key. The endpoints are under ``/besser_api/app-host``
and answer ``503`` until ``BESSER_APP_HOST_URL`` and ``BESSER_APP_HOST_TOKEN``
are set; ``GET /github/app/capabilities`` reports it as ``app_host``.

- ``POST /apps`` -- Deploy the project under a new name. Body: the project, as
  for ``/generate-output-from-project`` (the generator is always ``web_app``).
  Returns ``{name, key, url, status: "deploying", lifetime_hours, warnings}``;
  the app host builds the app after answering. ``warnings`` is empty here.
- ``PUT /apps/{name}`` -- Deploy again under the same name, replacing the app
  (its data is kept only when the uploaded ``backend/`` is unchanged). Same body and answer.
- ``POST /apps/from-run/{run_id}`` -- Deploy the app the Spec-Driven Agent run
  ``run_id`` wrote under a new name. No body; same answer as ``POST /apps``, with
  ``warnings`` listing what may not work behind the test link (see below).
- ``PUT /apps/{name}/from-run/{run_id}`` -- Replace the app ``name`` with that
  run's app. No body; same answer.
- ``GET /apps/{name}`` -- ``{name, status, url, expires, deployed_at, error}``:
  ``status`` is ``deploying``, ``ready`` (with ``url`` and the Unix times
  ``expires`` and ``deployed_at``), ``failed`` (with the app host's ``error``)
  or ``not_found`` (expired, removed, or lost by an app host restart).
- ``DELETE /apps/{name}`` -- Remove the app (``204``).

``PUT``, ``GET`` and ``DELETE`` need the key in the ``X-App-Key`` header
(``403`` without it or with a wrong one). Only a web app the app host can run is
deployed: one with agents is refused (``400``; an agent must reach its LLM
provider), as is a project with several personalized versions. The upload holds
only the generated ``backend/`` and ``frontend/`` folders. Deploys are limited
to ``APP_HOST_DEPLOYS_PER_HOUR`` (10) per client address per hour (``429``);
status and removal are not. A client over the limit is refused before its app is
generated or packed, and a deploy counts only once it is sent to the app host: a
refusal (``400``, ``403``, ``404``, or a ``413`` for an archive too large to send)
does not use up the limit. App host failures are reported as ``409`` (a deploy
of that app is running), ``413``, ``503`` (the host is full), ``502`` (refused
or unreachable) or ``504`` (no answer in time), with the details in the server
log; neither the token nor a key is ever logged or returned.

A run's app is read from the run's workspace in ``BESSER_LLM_RUN_WORKSPACE_ROOT``,
found by run id as ``/spec-driven/push-to-github`` finds it; as for the run's
download and push, the run id is the only proof that the caller may use the run.
The files are copied as the push copies them (no build output, ``node_modules``,
links or ``.besser_*`` files), without the agent's ``.agent-trace/``, and any
secret the agent wrote is scrubbed (a ``.env`` that holds one is left out; a key in
code is found by its provider's prefix). The backend and frontend are found as Go live
finds them (at the root or under ``web_app/``; see `GitHub Integration`_) and
uploaded as ``backend/`` and ``frontend/``. When the frontend lies inside the
backend's folder (a ``main_api.py`` at the run's root), it is left out of
``backend/``: the app host keeps an app's data on a redeploy only while
``backend/`` is unchanged, so a page edit must not change it.

The app host's own limits are checked first, so a run it would refuse is neither
copied nor packed: the files copied (as above) may hold at most
``APP_HOST_MAX_UNPACKED_BYTES`` (60 MB) in ``APP_HOST_MAX_FILES`` (5000) files and
folders (``400``), and the packed upload at most ``APP_HOST_MAX_UPLOAD_BYTES``
(20 MB; ``413``, as when the app host refuses it). A run the app host cannot run is refused (``400``,
with the reason): no Vite frontend, a Vite ``outDir`` other than ``dist`` or
``build`` (the app host publishes only those), agents, a FastAPI instance not named ``app``
(the app host starts ``main_api:app``), several backends or frontends, or no
FastAPI backend. A frontend whose code never reads ``VITE_API_URL`` is deployed,
since the check is a heuristic, with a ``warnings`` entry: its pages may keep
calling another address than the app host's ``/api``. Once the run's files are gone, ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``
(three hours by default) after the run or while they are being copied, the answer is ``404``: the agent must be run again.
These endpoints are under ``/besser_api/app-host``, not ``/besser_api/spec-driven/``,
because production routes the latter to the worker, which has no app-host token.

GitHub Integration
^^^^^^^^^^^^^^^^^^

How the pieces fit (sign-in, sync, the push and merge rules, pull requests,
testing against a GitHub stand-in) is described in :doc:`web_editor_github`.

- ``GET /github/auth/login`` -- Initiate GitHub OAuth flow
- ``GET /github/auth/callback`` -- OAuth callback handler; returns to the editor with the session in the URL fragment (``#github_session=...``), which is never sent to a server
- ``GET /github/auth/status`` -- Check authentication status
- ``POST /github/auth/logout`` -- End the session (JSON body ``{"session_id": ...}``) and revoke its GitHub token
- ``GET /github/star/status``, ``PUT /github/star``, ``DELETE /github/star`` -- Read / set / clear the signed-in user's star on the BESSER repository
- ``POST /github/deploy-webapp`` -- Deploy generated app to GitHub repository
- ``GET /github/repos``, ``GET /github/branches``, ``GET /github/commits``, ``GET /github/contents``, ``GET /github/file/exists`` -- Repository browsing for the editor's save/load flow. ``/repos`` lists every repository the user can open (own, collaborator and organization), most recently updated first, across GitHub's pages up to 1,000, with each one's topics and ``can_push``; ``truncated`` says the account has more. ``/branches`` follows the pages too. ``/commits`` marks each commit's ``origin``.
- ``GET /github/file?url=`` -- A file read with the user's GitHub sign-in, so a ``?buml=`` link opens a private repository's model. ``url`` must be a ``https://github.com/<owner>/<repo>/blob/<ref>/<path>`` or ``https://raw.githubusercontent.com/<owner>/<repo>/<ref>/<path>`` link; any other host answers 400, so the backend only calls the GitHub API. A branch name may hold slashes, so the ref/path split is tried from the shortest ref on, at most ``MAX_FILE_REF_SPLITS`` times. Returns ``{path, ref, content}``; 404 when no split names a file the account can read, 401 without a session
- ``POST /github/project/save``, ``GET /github/project/load``, ``GET /github/project/load-commit``, ``POST /github/project/create-repo`` -- Store and retrieve a BESSER project in a repository (including loading it back from a specific commit). ``create-repo`` makes the first commit with the model files and a README holding the project's description and the date it was created. A save takes an optional ``legacy_file_path`` (a relative ``.json`` path without ``..``; default ``besser-project.json``): the project file the old editor sidebar saved, removed in the same commit when it holds a BESSER project. A merged save lists anything the user should know in ``warnings``
- ``GET /github/repo-summary`` -- What a repository holds: the model's name, diagrams per type, classes, and the last commit. ``model_path`` says which file the model was read from and ``model_paths`` lists every file in the repository holding a BESSER project, so the editor can let the user pick one; a ``model_path`` query parameter summarizes that file. ``/project/load``, ``/project/load-commit``, ``/model-history`` and ``/spec-driven/import-github-run`` take the same optional ``model_path`` (the first model found when it is omitted or the file is gone)
- ``GET /github/sync-status`` -- Commits on a branch since ``base_sha``, the commit the editor last synced. Each commit carries ``author_login`` (the GitHub account it matched, or null) and ``is_merge``. With ``pending_branch`` (a ``besser/…`` branch a conflict or pull-request push left), ``pending`` says whether that branch still exists and the state of its pull request (``open``, ``closed``, ``merged``, or none yet)
- ``GET /github/model-history`` -- Recent commits that changed the model file, each with its class-diagram changes. When a version's class diagram cannot be read, its row and the next newer one carry one "class diagram not compared" line instead of listing changes. After a save moved the model into ``buml/diagrams.json``, the history continues with the file an older editor had saved it in
- ``POST /github/pull-request`` -- Open a pull request, e.g. for a push GitHub could not merge. Without a ``body`` the description lists the model changes between the two branches. Asking again for a branch that already has an open pull request returns that one
- ``GET /github/app/capabilities``, ``POST /github/app/go-live`` -- "Go live": commit Render deploy files into the project's own repository, for its real folder layout (see below). Off unless ``BESSER_DEPLOY_FROM_REPO=true``. The capabilities also report ``app_host``: whether `Test Links`_ are configured.
- ``POST /github/gist/create`` -- Share a model as a GitHub gist

Every GitHub endpoint except the OAuth flow and logout reads the session from
the ``X-GitHub-Session`` header, never from the URL; a ``session_id`` query
parameter is ignored, so a request carrying only that is unauthenticated.

Every repository BESSER writes has one layout, defined in
``services/deployment/repo_model.py``: the model in ``buml/diagrams.json`` (a V2
project export; a project an older editor saved, ``besser-project.json`` or the
old sidebar's ``<dir>/<project>.json``, is still read when there is no
``buml/diagrams.json``), the B-UML
sources ``buml/domain_model.py``, ``buml/gui_model.py`` and
``buml/agent_model_<agent>.py`` (any other file under ``buml/`` is the
repository's own), the owning project in ``.besser/project.json``, and the
``besser`` topic on the repository. Commits BESSER makes end with a
``BESSER-Origin: spec-driven-agent`` or ``BESSER-Origin: editor`` trailer.

Repositories BESSER creates are private unless the request sets
``is_private: false``. Before ``buml/diagrams.json`` is written (by every
endpoint, ``/github/deploy-webapp`` included), the agent
diagrams' credentials (API keys, bot and webhook tokens, database passwords in
``config``, ``agentConfigForm``, ``configYaml`` and ``agentConfigCustomYaml``)
and any provider token elsewhere in the model are replaced with
``[REDACTED]``; placeholders such as ``YOUR-API-KEY`` are kept. When no branch
is given, writes and reads use the default branch GitHub reports for the
repository.

Writes never revert newer commits. ``/github/project/save`` and
``/spec-driven/push-to-github`` take the commit the editor last synced
(``base_commit_sha``). When the branch has moved past it, the new commit is made
on top of that base and merged into the branch, so both sides' changes are kept.
A write that cannot be merged is left on a ``besser/sync-<sha>`` branch and
reported as ``status: "conflict"``, and nothing is overwritten. When the branch
moves between reading its head and updating it, the commit is made again on the
new head once before a race is reported. A repository with no commit yet gets
its first one through the contents API, since GitHub's git data API refuses an
empty repository with 409.

The model is not merged as text. Git merges ``diagrams.json`` and the B-UML
sources line by line, so two people who each add a class would collide on the
same lines. ``GitHubService.commit_tree`` therefore merges in two parts when
the write holds the model (``repo_model.ModelMerge``): GitHub's merge API merges
everything else on a scratch branch, and ``services/deployment/model_merge.py``
merges ``diagrams.json`` three ways as data (objects key by key, lists of
objects with an ``id`` item by item, lists of unique values as sets; layout and
timestamps keep this side's value). A value both sides changed differently is
a conflict, as is a merged model that no longer builds. The B-UML sources are
written again from the merged model, and the branch moves only by a
fast-forward to a merge commit whose parents are the branch head and the
write's own commit. If the merged model's B-UML export fails, the previous
sources are kept rather than deleted, and ``warnings`` says so.

A Spec-Driven push sends only what the run changed. ``push_directory_to_repo``
compares the workspace with GitHub's recursive tree of the base commit: a file
whose blob id and mode match is not uploaded, nor is one whose bytes still have
the SHA-256 recorded when the run got them (the import is a git archive, which
applies ``.gitattributes`` such as ``eol=crlf`` and ``export-subst``, so an
untouched file can differ from its blob), a changed file keeps its mode,
links and submodules are never touched, and a repository path the run could
not hold (build and dependency output, ``*.db``, BESSER's other ``.besser_*``
records, a scrubbed secret ``.env``) is not taken as a deletion. Files the
tree's own ``.gitignore`` files exclude are left out of the push unless the
commit it starts from already tracks them, as ``git add`` does; libgit2
(``pygit2``) matches them, which differs from git in one case: ``!name`` in a
deeper ``.gitignore`` does not re-include a file a shallower one excludes by a
glob (``!*.ext`` does). The records a
run carries (``.besser_recipe.json``, ``.besser_attribution.json``,
``.besser_generator_output.json`` and ``.besser_api_workflows.json``) are its own: a push from a run seeded from
the repository deletes them when the run no longer has them. The push marks
them, ``BESSER_GENERATION.md`` and ``.agent-trace/**`` ``linguist-generated`` in ``.gitattributes``, keeping the repository's own
lines (and a ``linguist-generated`` setting a line already gives one of them),
so GitHub folds their diffs. Only a run seeded from
the repository (``.besser_github_source.json`` names it) can delete files at
all; any other run only adds and updates. A push with no change
makes no commit. ``files_uploaded`` counts the files added, changed or deleted.
Once the push has landed, a failure to read the merged repository back for the
next run is reported in ``warnings`` rather than failing the request.

Tests run the real ``GitHubService`` against
``tests/utilities/web_modeling_editor/backend/fake_github.py``, a GitHub REST
stand-in backed by real git repositories (blobs, trees, merges, paging, pull
requests, the OAuth code exchange); ``use_fake_github(monkeypatch, fake)``
routes the backend's GitHub requests to it.

The base of an agent push is the commit the run itself started from, recorded
in the run's workspace (``.besser_github_source.json``, written by the import
and updated by each push, and copied into every modify run seeded from that
run). The ``base_commit_sha`` the editor sends is used only for runs with no
recorded start, so pulling while a run is open cannot make its push revert the
pulled commits.

**Go live** (``POST /github/app/go-live``, behind ``BESSER_DEPLOY_FROM_REPO``)
deploys the code that is in the project's repository, which is the code the
Spec-Driven Agent wrote. ``services/deployment/render_blueprint.py`` reads the
repository's layout: a FastAPI backend (``main_api.py`` beside
``requirements.txt``) and an optional Vite frontend, at the root or nested (the
agent puts web apps under ``web_app/``), with the frontend's real build
folder. It writes ``render.yaml`` and the frontend's ``.env.production``, and
commits only those files. A layout it cannot deploy (Django, Flutter, several
backends, built-in agents) is refused with ``422`` and the reason; an existing
``render.yaml`` BESSER did not write is never overwritten (``409``). The
``render.yaml`` starts with a marker line; for a repository whose
``render.yaml`` carries it, every agent push regenerates both files for the
pushed tree and keeps the service names, so the URLs stay the same. Render's
build filter skips rebuilds for saves that only touch ``buml/`` or
``.besser/``. The classic ``/github/deploy-webapp`` is unchanged and shares the
same service writer.

Agent Simulation
^^^^^^^^^^^^^^^^

These endpoints let the editor run an AgentDiagram live. The backend generates
the BAF agent code and hands it to the separate **agent simulator** service
(``besser-wme-agent-simulator``), which runs it in a sandboxed subprocess and
exposes its WebSocket. All paths are under ``/besser_api/simulation``. The
simulator service itself (sandbox, security model, configuration) is described
in :doc:`utilities/agent_simulator`.

- ``GET /limits`` -- Resource limits and quota settings shown in the editor
  (``memoryMb``, ``cpuCores``, ``diskMb``, ``sessionLifetimeSeconds``,
  ``editorQuotaEnabled``). The numeric values are ``null`` while their environment
  variables are unset; in particular ``sessionLifetimeSeconds`` is ``null`` unless
  ``AGENT_SIMULATOR_SESSION_LIFETIME_SECONDS`` is set on the backend.
- ``POST /validate`` -- Generate the agent code without starting a session.
  Body: ``{title, model, config?, configYaml?}``. Returns
  ``{valid, agentCode, eventList, errors}``; diagram errors come back as
  ``valid: false`` with messages.
- ``POST /sessions`` -- Generate the agent code and start a session. Body as
  ``/validate`` plus optional ``credentials`` (``openAiApiKey``,
  ``huggingFaceToken``, ``replicateApiKey``), forwarded to the agent as
  environment variables and in its ``config.yaml``. Returns ``{sessionId, eventList}``.
- ``GET /sessions/{sessionId}/files`` -- Files the running agent wrote to its
  workspace: ``{files: [{path, content}], directories}``.
- ``DELETE /sessions/{sessionId}`` -- Stop the session. Returns ``{ok: true}``.
- ``WS /{sessionId}/ws`` -- Relay between the editor and the running agent.
  The first frame the client sends must be
  ``{"type": "auth", "githubSession": "<session or empty>"}``, within 10 seconds.
  The backend applies the same checks as the HTTP endpoints, answers
  ``{"type": "auth_ok"}`` and starts relaying. Otherwise it sends
  ``{"type": "error", "message": ...}`` and closes with ``4401`` (not
  authenticated), ``4400`` (invalid session id), ``4404`` (not your session)
  or ``4429`` (rate limited). If the backend then cannot open the relay to the
  simulator (service unreachable, or ``AGENT_SIMULATOR_API_TOKEN`` not set), it
  sends an error frame and closes with ``1011``. The session is stopped when
  the socket closes.

**Access rules.**

- When ``AGENT_SIMULATOR_REQUIRE_AUTH`` is on (the default), every endpoint
  needs a valid ``X-GitHub-Session`` header (HTTP 401 otherwise).
- Each session belongs to the actor that created it: the GitHub session when
  sign-in is required, the client IP otherwise. Another actor gets 404 on
  ``files``, ``DELETE`` and the WebSocket.
- One actor may hold ``AGENT_SIMULATOR_MAX_SESSIONS_PER_ACTOR`` sessions at a
  time (default 1). Past that, ``POST /sessions`` returns 429.
- ``/validate``, ``/sessions`` and the WebSocket share a per-actor rate limit
  (default 12 requests per 60 seconds). Over the limit they return 429 with
  ``Retry-After``.
- When ``AGENT_SIMULATOR_RESTRICT_CUSTOM_CODE`` is on (the default), agents that
  contain custom Python code actions are refused (``POST /sessions`` returns
  403, ``/validate`` returns ``valid: false``). With the restriction off,
  custom code and tool code go through a lint that rejects risky imports and
  built-ins. The lint only gives early feedback and is **not** a security
  boundary; isolation is the simulator sandbox's job.
- Invalid custom code returns 400 with the lint message. If the simulator
  service cannot be reached, or ``AGENT_SIMULATOR_API_TOKEN`` is not set, the
  endpoint returns 503. If the simulator is at capacity (all of its
  ``AGENT_SIMULATOR_MAX_SESSIONS`` slots are in use), ``POST /sessions``
  returns 429. If the simulator rejects the request otherwise, it returns 502.

.. note::
   The rate limiter, the per-actor session cap and the session-ownership map
   are kept in the backend process's memory. This is correct because the
   backend runs as a **single uvicorn process** (``backend.py`` and the
   Dockerfile ``CMD``). If you run several workers or replicas, each one
   keeps its own limits and only knows about the sessions it created.

.. tip::
   When the backend is running, the auto-generated Swagger UI is available at
   ``http://localhost:9000/docs`` (ReDoc at ``/redoc``, the raw schema at
   ``/openapi.json``) with interactive request/response examples. Note that
   ``/besser_api`` is a *router* prefix, so it does not apply to these — nor to
   ``GET /health``, the load-balancer probe, which is also mounted at the root.


File Upload Limits
------------------

- CSV files: 5 MB max
- Images: 10 MB max
- BUML Python files: 2 MB max
- OWL/RDF ontologies (``.owl``, ``.ttl``, ``.rdf``, ``.xml``, ``.nt``,
  ``.n3``): 5 MB max
- Knowledge graphs for the deprecated LLM conversion (``.ttl``, ``.rdf``,
  ``.json``): 2 MB max

An RDF/XML upload (``.owl``, ``.rdf``, ``.xml``) whose prolog declares a DTD
(``<!DOCTYPE ...>``) is rejected with HTTP 400 before parsing. This is defence
in depth: current expat already limits entity amplification and rdflib does not
resolve external entities by default, but no ontology needs a DTD, so none is
let through. The check reads the prolog with the same XML parser rdflib uses, so
``<!DOCTYPE`` text inside a comment, a CDATA section or a literal is not
mistaken for a declaration. Turtle, N-Triples and N3 have no DTD and are not
scanned.

.. _web-editor-buml-import:

What a B-UML Python import runs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An uploaded ``.py`` model is never run as Python. ``safe_load_buml`` checks it
against an allowlist and runs only what builds the model: assignments and calls
of B-UML constructors and of the file's own variables. Imports are dropped.
Loops, ``if`` statements, function and class definitions are refused, with the
line.

A class diagram is often a script written by hand or by an LLM, so the class
diagram reader (``parse_buml_content``: a class-diagram file, a project's class
sections, ``/get-svg``) also accepts what such a script adds around the model:

- plain top-level helper functions (``def build_model(): ... return model``),
  their bodies checked the same way, with at most 10,000 calls per file (no
  decorators, type parameters, ``*args`` or nested functions);
- the body of ``if __name__ == "__main__":`` is loaded like top-level code;
- a statement that runs the script rather than building the model, because it
  uses a name that is not B-UML (``print``, a generator, ``os``) or a variable
  only such a statement set, is skipped, never run, and listed in the import's
  ``warnings`` (the first 20, then a count);
- the diagram is read from the ``DomainModel`` the file builds as well as from
  its top-level variables, so a model built inside a function imports too. A
  file that builds several reads the last one, with a warning.

A model statement that uses an unknown name (a typo such as
``Proprety(...)``) is still an error that names its line. No name starting with
an underscore, and not ``NameError``, may be bound anywhere in the file. The
other B-UML readers (BPMN, quantum, component, deployment, knowledge graph, a
project's trace) read files BESSER writes: there helper functions and script
statements are refused, and the main block is ignored.


.. _web-editor-backend-env:

Environment Variables
---------------------

Each variable below is declared once, with its type, default and a one-line
description, on ``BackendSettings`` in ``settings.py``, except
``OPENAI_API_KEY`` (read by the code that uses it) and
``BESSER_PILOT_LLM_MODEL`` (on the agent's ``AgentSettings``, see
:doc:`spec_driven_agent/configuration`). The backend reads most of them once
per process (``get_settings()``, built on first use; routes take it as
``SettingsDep``); the variables marked *read per call* in their description
there are read again at each use. A malformed value never stops the backend:
numbers that do not parse fall back to their default (``SMTP_PORT`` stays
text, so a bad port fails only the feedback mail), and a flag is on only for
``1``, ``true``, ``yes`` or ``on`` (``BESSER_TELEMETRY_ENABLED`` only for
``1`` or ``true``).

**Required for GitHub integration:**

- ``GITHUB_CLIENT_ID`` -- GitHub OAuth app ID
- ``GITHUB_CLIENT_SECRET`` -- GitHub OAuth app secret
- ``BESSER_DEPLOY_FROM_REPO`` (optional, default ``false``) -- offers "Go live"
  (``/github/app/go-live``), which deploys the project's own repository

**Docker deployment:**

- ``BESSER_ENABLE_DOCKER_DEPLOY`` (unset) -- controls ``POST /deploy-app``, which runs
  ``docker-compose`` on the backend's own host and has no authentication. Unset, it
  answers only requests from the backend's own machine: a loopback connection carrying
  no ``Forwarded`` / ``X-Forwarded-For`` / ``X-Real-IP`` header, which is what the
  editor's "Deploy locally" sends when backend and browser run on one machine.
  ``true`` allows every caller, ``false`` refuses every caller (403).
  ``docker-compose.prod.yml`` sets ``false``; a shared server should too.

**Reverse proxy:**

- ``FORWARDED_ALLOW_IPS`` (default ``127.0.0.1,::1``) -- read by uvicorn, which
  ``backend.py`` runs: the addresses or networks (``172.18.0.0/16``) of the reverse
  proxies whose ``X-Forwarded-For`` and ``X-Forwarded-Proto`` headers it trusts. A
  request from one of them is taken to come from the right-most address in
  ``X-Forwarded-For`` that is not itself trusted, so a client cannot choose its own
  address by sending the header. The per-client limits (`Test Links`_, `Agent
  Simulation`_) key on that address. Set it to where your proxy connects from: in
  ``docker-compose.prod.yml`` the backend sees its proxy at an address of
  ``besser_network`` (``docker network inspect besser_network`` shows the subnet),
  plus the address of any proxy in front of that one, if it sets ``X-Forwarded-For``.
  Never ``*`` on a server the internet reaches directly.

**Test links (all optional; see `Test Links`_):**

- ``BESSER_APP_HOST_URL`` -- the app host's deploy service, e.g.
  ``https://deploy-api.apps.example.org``. Unset, test links are off.
- ``BESSER_APP_HOST_TOKEN`` -- the deploy service's bearer token, also the
  HMAC key of every app's key. Unset, test links are off; changing it
  invalidates the keys of existing test apps.
- ``BESSER_APP_HOST_LIFETIME_HOURS`` (default ``168``, 7 days) -- how long a
  test app lives; the app host accepts 1 to 720.

**OCL evaluation:**

- ``BESSER_ENABLE_OCL_EVALUATION`` (default ``false``) -- ``/validate-diagram``
  (and ``/check-ocl``) evaluate OCL invariants against object and user diagrams.
  Off, invariants are checked for syntax only and an object diagram's response
  carries the warning *OCL invariants were checked for syntax only; evaluation
  is disabled on this server*. The B-OCL evaluator runs Python text it builds
  from the diagram's values; the backend accepts only literal and operator
  expressions from it, but enabling evaluation is **unsafe for untrusted users**:
  turn it on only on a local install or a server whose users are trusted.
  ``docker-compose.prod.yml`` sets ``false``.

**Optional:**

- ``OPENAI_API_KEY`` -- OpenAI key consumed by:

  - the :doc:`LLM-based agent recommendation <generators/agent_personalization>`
    endpoint (``/recommend-agent-config-llm``),
  - the BAF generator's personalization pipeline when ``agentLanguage`` /
    ``agentStyle`` / ``languageComplexity`` / ``sentenceLength`` /
    ``useAbbreviations`` differ from ``original`` (message re-writing and
    translation),
  - deployments that ship the generated agent to GitHub + Render
    (the generated ``render.yaml`` declares it as a required secret).

  The key can also be supplied per-request in the JSON body under
  ``system.openaiApiKey`` (or ``openai_api_key``). If both are set, the
  request-scoped key wins.

  It is also the default credential of the GUI text-to-speech provider
  (``/generate-gui-audio`` and the web app export's read-aloud audio); the web
  app export takes a per-request key from ``config.openaiApiKey``.

  Endpoints that never read it: image-to-model (``/get-json-model-from-image``)
  and knowledge-graph-to-model (``/get-json-model-from-kg``) take the key as a
  required ``api_key`` form field, and the Knowledge Graph LLM endpoints
  (``/kg/llm-clean``, ``/kg/classify-orphans``) take ``provider``,
  ``llm_model`` and ``api_key`` in the request body, so they also accept
  Anthropic, Mistral and Nebius keys.

- ``BESSER_GUI_TTS_*`` -- The text-to-speech provider of the GUI read-aloud
  feature (:doc:`generators/gui_tts`). All are optional; the platform operator
  sets them, the browser cannot:

  - ``BESSER_GUI_TTS_PROVIDER`` (default ``openai``) -- ``openai`` or ``piper``.
  - ``BESSER_GUI_TTS_MODEL`` -- OpenAI: ``gpt-4o-mini-tts`` (default), ``tts-1``
    or ``tts-1-hd``. Piper: default ``mbarnig/lb_rhasspy_piper_tts``.
  - ``BESSER_GUI_TTS_VOICE`` -- OpenAI voice; default ``coral`` for
    ``gpt-4o-mini-tts``, ``alloy`` for the other models.
  - ``BESSER_GUI_TTS_SPEED`` (default ``1``) -- 0.25 to 4 for OpenAI; Piper
    rejects any value but ``1``.
  - ``BESSER_GUI_TTS_URL`` -- Piper service URL, default
    ``http://localhost:8000/synthesize``.
  - ``BESSER_GUI_TTS_SAMPLE_RATE`` -- Piper PCM16 sample rate, default ``22500``.
  - ``BESSER_GUI_TTS_LANGUAGE`` -- The language of the deployed Piper voice
    (e.g. ``lb``). Without it, a request that names a language is refused.

- ``JAVA_HOME`` and ``BESSER_ALLOY_JAR`` -- The Java installation and the Alloy Analyzer jar that
  ``/semantic-consistency-check`` and ``/generate-object-diagram`` run (see
  :doc:`utilities/object_diagram_generator`). The backend Docker image sets both.

- ``JAVA_TOOL_OPTIONS`` -- Set in both Docker images to the JVM flags that mitigate CVE-2026-114938
  (``-XX:-UseBASE64Intrinsics -XX:UseAVX=2``). Where it is set, the worker gives the apps it compiles and runs these same flags,
  never the host's value; the Alloy Analyzer is started with the same flags. The image build fails when Java is older than the fixed release.

**Spec-Driven Agent (all optional):**

The agent's ``BESSER_LLM_*``, ``BESSER_FREE_LLM_*``,
``BESSER_SPONSORED_LLM_*``, ``BESSER_DEMO_TOKEN`` and ``BESSER_MODEL_CATALOG``
variables -- the keyless tiers, the model catalog, the caps and their hard
limits, the feature flags, the shell sandbox, the context budgets, and the
durable-run storage paths -- are documented in one place, with the agent:
:doc:`spec_driven_agent/configuration`. The caps, flags, run lifecycle and
demo token are on ``BackendSettings``; the rest are on the agent's
``AgentSettings`` (``besser/spec_driven_agent/settings.py``).

- ``BESSER_LLM_TIER_SWITCH_FILE`` (unset: ``besser_tiers_off`` next to the run
  store) -- the per-tier kill switch: listing ``free``, ``sponsored`` and/or
  ``shell`` in this file switches them off from the next run start or resume,
  with no restart; a run on a switched-off keyless tier answers ``503``
  (``{"code": "tier_disabled", "tier": ...}``, ``Retry-After``). Runbook:
  :ref:`spec-driven-tier-kill-switch`.
- ``BESSER_RUN_ACCESS_MODE`` (``log``) -- what a request that is not the
  run's principal does on a run-scoped route: ``log`` serves it and logs and
  counts the mismatch, ``enforce`` answers ``404``. Set it alike on the
  backend and the worker; see :ref:`spec-driven-run-ownership`.

**BESSER Lab** (all optional, read once per process; defaults and meanings in
the table of :doc:`spec_driven_agent/lab`, "Configuration"):

- Who: ``BESSER_LAB_ENABLED`` (off), ``BESSER_LAB_ALLOWED_LOGINS`` (empty: no
  one), ``BESSER_LAB_ALLOWED_ORG`` (empty: no organization),
  ``BESSER_LAB_ADMIN_LOGINS`` (empty).
- Folders: ``BESSER_LAB_WORKSPACE_ROOT`` (unset: the lab cannot start),
  ``BESSER_LAB_GIT_ROOT`` (``<workspace root>-git``), ``BESSER_LAB_STATE_DIR``
  (``<workspace root>-state``).
- Repositories (``owner/name@branch``; a malformed value stops the backend):
  ``BESSER_LAB_REPO_BESSER`` (``BESSER-PEARL/BESSER@development``),
  ``BESSER_LAB_REPO_FRONTEND``
  (``BESSER-PEARL/BESSER-Web-Modeling-Editor@develop``),
  ``BESSER_LAB_REPO_MODELING_AGENT`` (``BESSER-PEARL/modeling-agent@develop``),
  ``BESSER_LAB_BASE_REFRESH_MINUTES`` (``60``; ``0``: by hand and when a change
  opens).
- The lab agent: ``BESSER_LAB_LLM_PROVIDER`` (``anthropic``),
  ``BESSER_LAB_LLM_MODEL`` (the provider's default),
  ``BESSER_LAB_PLAN_LLM_MODEL`` (``BESSER_LAB_LLM_MODEL``),
  ``BESSER_LAB_LLM_API_KEY`` (the server's key; users never send their own).
- Limits: ``BESSER_LAB_MAX_COST_USD`` (``5.0`` per run),
  ``BESSER_LAB_MAX_RUNTIME_SECONDS`` (``2400``),
  ``BESSER_LAB_TEST_SUITES`` (``lab``; ``ci`` leaves the test suites to the
  pull request's CI),
  ``BESSER_LAB_USER_MONTHLY_CAP_USD`` (``75.0``),
  ``BESSER_LAB_MONTHLY_CAP_USD`` (``300.0``),
  ``BESSER_LAB_MAX_CONCURRENT_RUNS`` (``2``).
- Try it: ``BESSER_LAB_PREVIEW_ENABLED`` (off), ``BESSER_LAB_PREVIEW_URLS``
  (empty: one slot on localhost ports; a malformed origin stops the backend),
  ``BESSER_LAB_PREVIEW_BIND`` (``127.0.0.1``),
  ``BESSER_LAB_PREVIEW_OPENAI_API_KEY`` (unset: users give their own),
  ``BESSER_LAB_PREVIEW_OPENAI_BASE_URL`` (``https://api.openai.com/v1``),
  ``BESSER_LAB_PREVIEW_LLM_PROXY_PORT`` (``9300``),
  ``BESSER_LAB_PREVIEW_LLM_MAX_REQUESTS_PER_DAY`` (``2000``).

**Telemetry, research study mode (all optional):**

- ``BESSER_TELEMETRY_ENABLED`` -- Master switch for study telemetry; off
  unless ``1`` or ``true``.
- ``BESSER_TELEMETRY_ADMIN_TOKEN`` -- Required by ``GET /telemetry/report``;
  without it the endpoint answers ``404`` by design.
- ``BESSER_TELEMETRY_DIR`` (``/app/telemetry``) -- Where study records are
  written, and where the traces of study runs are copied when
  ``BESSER_INCIDENT_LOG_DIR`` is unset.
- ``BESSER_PILOT_LLM_MODEL`` -- Keyless model a study session starts on (it
  must be one of the free-tier models the server offers). Unset, study
  sessions get the ordinary default.

**Other optional variables:**

- ``CORS_ORIGINS`` -- Comma-separated allowed origins; overrides the built-in
  default list
- ``WME_NODE_SERVER_URL`` -- WME Node server used by ``/get-svg`` for headless
  SVG rendering (default ``http://localhost:8080``)
- ``FEEDBACK_EMAIL`` -- Email recipients for feedback (comma-separated)
- ``SMTP_HOST`` -- SMTP server (default: ``smtp.gmail.com``)
- ``SMTP_PORT`` -- SMTP port (default: ``587``)
- ``SMTP_USERNAME`` -- SMTP authentication user (defaults to the first
  ``FEEDBACK_EMAIL`` recipient)
- ``SMTP_PASSWORD`` -- SMTP authentication password
- ``OAUTH_SESSIONS_PATH``, ``USER_TOKENS_PATH``, ``SESSION_STORE_PATH`` --
  On-disk locations for GitHub OAuth session and token state; set them to a
  persistent volume so sign-ins survive a restart
- ``GITHUB_REDIRECT_URI`` -- OAuth redirect URL (default: ``http://localhost:9000/besser_api/github/auth/callback``)
- ``DEPLOYMENT_URL`` -- Frontend URL for OAuth redirects (default: ``http://localhost:8080``)

**Code generation** (read per call):

- ``BESSER_GENERATOR_SUBPROCESS_TIMEOUT`` (``120``) -- Seconds a generator's child
  process may run (Django's ``startproject`` / ``startapp``, the SQL
  generator's DDL script). Past it the child is killed and the request answers
  504. A blank, unparsable or non-positive value gives the default.

**SDMX import** (``POST /sdmx-to-domain-model``, read once at startup):

- ``BESSER_SDMX_ALLOW_CUSTOM_URL`` (off) -- Accept an SDMX API that is not one of
  the preset providers. Off by default, like ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL``:
  even with its public-address checks, a hosted server should not fetch any URL
  for anyone. Local and on-premises installs can turn it on.
- ``BESSER_SDMX_TIMEOUT`` (``60``) -- Seconds for one whole import: every request,
  redirect and retry, enforced while the answer is read.
- ``BESSER_SDMX_MAX_MB`` (``32``) -- Largest single structure message. The largest
  seen, Eurostat Comext's ``DS-045409``, is 23.6 MB; parsing takes about 15 times a
  message's size in memory.
- ``BESSER_SDMX_MAX_TOTAL_MB`` (``64``) -- All the messages of one import together.
- ``BESSER_SDMX_MAX_CONCURRENT_IMPORTS`` (``2``) -- Imports running at once; more
  are answered with 503, so imports cannot fill the thread pool the conversion and
  generation endpoints share.

The import does not use the environment's HTTP proxies (a proxy would resolve the
host itself, which the pinning prevents); it does use the CA bundle of
``REQUESTS_CA_BUNDLE`` or ``CURL_CA_BUNDLE``, for servers behind a TLS-inspecting
gateway.

**Agent simulation** (read once at startup, except the token):

- ``AGENT_SIMULATOR_API_TOKEN`` -- Shared secret sent as the
  ``X-Agent-Simulator-Token`` header on every HTTP request and WebSocket
  handshake to the simulator. Set the same value on the simulator container.
  Without it, the simulation endpoints return 503.
- ``AGENT_SIMULATOR_URL`` -- Simulator base URL (default:
  ``http://besser-wme-agent-simulator:8001``).
- ``AGENT_SIMULATOR_REQUIRE_AUTH`` -- Require GitHub sign-in (default: ``true``).
- ``AGENT_SIMULATOR_RESTRICT_CUSTOM_CODE`` -- Refuse agents with custom Python
  code actions (default: ``true``).
- ``AGENT_SIMULATOR_MAX_SESSIONS_PER_ACTOR`` -- Concurrent sessions per actor
  (default: ``1``).
- ``AGENT_SIMULATOR_RATE_LIMIT_MAX_REQUESTS`` / ``AGENT_SIMULATOR_RATE_LIMIT_WINDOW_SECONDS``
  -- Per-actor rate limit (default: ``12`` requests per ``60`` seconds).
- ``AGENT_SIMULATOR_RATE_LIMIT_MAX_KEYS`` -- Maximum number of actors the rate
  limiter tracks at once (default: ``10000``). The least recently seen actors
  are dropped first.
- ``AGENT_SIMULATOR_SESSION_LIFETIME_SECONDS`` -- How long a session lives.
  It is shown in ``/limits`` (``null`` when unset), and the backend forgets a
  session's ownership after this long (``900`` seconds, the simulator's
  default, when unset).
- ``AGENT_SIMULATOR_MEMORY_MB``, ``AGENT_SIMULATOR_CPU_CORES``,
  ``AGENT_SIMULATOR_DISK_MB``, ``AGENT_SIMULATOR_QUOTA_ENABLED`` -- Values
  reported by ``/limits``.

**Semantic check** (``POST /semantic-consistency-check`` and ``/generate-object-diagram``,
read once at startup):

- ``BESSER_ALLOY_MAX_CONCURRENT_CHECKS`` (``1``) -- Checks running at once, each in
  its own Alloy Analyzer JVM; more are answered with 503. A client that disconnects
  stops its JVM and frees its slot.
- ``BESSER_ALLOY_MAX_HEAP_MB`` (``1024``) -- Maximum heap of each JVM (``-Xmx``). It
  bounds the heap only: the SAT solver's own memory comes on top. A 9-class model
  searched up to the largest scope used about 500 MB per check with a heap of 1024 or
  384 MB alike, so plan that much free memory per concurrent check.


Generator Configuration
-----------------------

Each generator can receive configuration options via the ``config`` field in the
request body:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Generator
     - Configuration Options
   * - **Django**
     - ``project_name``, ``app_name``, ``containerization`` (bool)
   * - **SQL**
     - ``dialect`` (sqlite, postgresql, mysql, mssql, mariadb, oracle)
   * - **SQLAlchemy**
     - ``dbms`` (sqlite, postgresql, mysql, mssql, mariadb, oracle)
   * - **JSON Schema**
     - ``mode`` (regular, smart_data)
   * - **Qiskit**
     - ``backend`` (aer_simulator, fake_backend, ibm_quantum), ``shots``
   * - **Agent**
     - ``openai_api_key``, ``languages``, ``variations``, ``configurations``,
       ``personalizationMapping`` — see
       :doc:`generators/agent_personalization` for the variant mechanisms and
       configuration schema


Running the Backend
-------------------

The backend needs packages that the core ``besser`` install does not include
(FastAPI, openpyxl, the LLM SDKs, ...). Install them once, then start the
backend with the ``besser-wme-backend`` command, which ``pip install besser``
(or ``pip install -e .`` in a checkout) puts on your ``PATH``:

.. code-block:: bash

   pip install besser
   pip install -r besser/utilities/web_modeling_editor/backend/requirements.txt
   besser-wme-backend

The requirements file ships inside the installed package too. If a backend
dependency is missing, ``besser-wme-backend`` says which one and prints the
``pip install -r`` command with the file's full path, instead of an import
traceback.

The backend listens on ``http://localhost:9000/besser_api`` by default. The
command accepts:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - Meaning
   * - ``--host``
     - ``0.0.0.0``
     - Interface to bind. The default accepts connections on every interface;
       pass ``127.0.0.1`` to accept local connections only.
   * - ``--port``
     - ``9000``
     - Port to listen on. The frontend's development server expects ``9000``.
   * - ``--log-level``
     - ``info``
     - uvicorn log level (``critical``, ``error``, ``warning``, ``info``,
       ``debug``, ``trace``).

From a checkout, ``python -m besser.utilities.web_modeling_editor.backend.backend``
(what the Docker image runs) and ``python besser/utilities/web_modeling_editor/backend/backend.py``
start the same server and take the same options. The backend always runs as a
single process (see the note under `Agent Simulation`_).

Startup and shutdown work (the temp-file cleanup, the spec-driven runtime
with its download registry restore and sweepers, see `Runtime State`_) runs in
the FastAPI ``lifespan`` handler declared in ``backend.py``; the agent simulator service declares its own
``lifespan`` in ``agent_simulator_api.py``.

To use the Spec-Driven Agent's Local (e.g. Ollama) provider from this local
backend, start it with ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL=true`` (off by
default; the local ``docker-compose.yml`` sets it). A gateway provider such as
PIA comes from the deployment's model catalog (``BESSER_MODEL_CATALOG``)
instead. See :doc:`spec_driven_agent/configuration`.

For the full-stack experience with Docker:

.. code-block:: bash

   docker-compose up --build

.. toctree::
   :hidden:

   migrations/uml-v4
