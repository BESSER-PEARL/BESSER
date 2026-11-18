ADR: One source of truth for the diagram JSON contract
======================================================

:Status: Accepted; first step implemented (models, schema export, drift checks). See
         `Implementation status`_.
:Scope: BESSER (editor backend converters), the BESSER modeling agent, the BESSER Web Modeling
        Editor (WME)

Context
-------

Every UML diagram the editor saves, sends to the backend or hands to the modeling agent travels in
the **v4** React Flow shape: ``{version: "4.x.y", type, nodes: [...], edges: [...]}``, where each node
carries ``id``, ``type``, ``position``, ``width``/``height``/``measured``, an optional ``parentId`` and
a per-type ``data`` object, and each edge carries ``id``, ``type``, ``source``/``target`` (node ids),
handles and ``data.points``. GUI (GrapesJS), quantum-circuit (Quirk) and knowledge-graph diagrams keep
formats of their own. The legacy **v3** Apollon shape (``elements``/``relationships`` dictionaries) is
upgraded by the editor on load and refused by the backend with HTTP 400.

Today that one format is described in four places, none of them derived from another:

1. **The editor's TypeScript types.** ``packages/library/lib/typings.ts`` in BESSER-Web-Modeling-Editor
   types the envelope (``UMLModel``, ``BesserNode``, ``BesserEdge``) but leaves ``data`` as
   ``{[key: string]: unknown}``; the per-type ``data`` fields live in each node and edge component under
   ``packages/library/lib/nodes`` and ``lib/edges``, and the v3 to v4 migrators in
   ``lib/utils/versionConverter.ts``.
2. **The BESSER converters.** ``services/converters/json_to_buml/*_processor.py`` read the shape and
   ``services/converters/buml_to_json/*_converter.py`` (through ``_node_builders.py``) write it, as
   untyped ``dict`` access. The request model ``DiagramInput.model`` is ``dict[str, Any]``, so the
   backend's OpenAPI schema, from which the editor generates its API client, says nothing about the
   diagram itself. ``services/validators/legacy_format.py`` recognises v3 by its keys.
3. **The modeling agent.** ``src/protocol/v4_to_v3.py`` converts incoming v4 models back to v3 for its
   own logic, as the inverse of the editor's migrator; ``src/schemas/*.py`` are Pydantic models of the
   *semantic specs* the agent emits (classes, attributes, relationships), which the editor converts into
   nodes and edges itself.
4. **Prose.** ``docs/source/migrations/uml-v4-shape.md`` is the per-diagram wire contract, which
   ``CLAUDE.md`` asks contributors to update with any converter field change.

The cost of this shows up as drift: a field added on one side is silently dropped on another. The
backend fix "close v4 wire-contract gaps that silently dropped editor-authored data" and the per-field
round-trip tests in ``tests/utilities/web_modeling_editor/backend/services/converters/`` exist because
nothing machine-checks that the editor, the converters and the agent agree. The document in (4) is
correct only as long as every pull request remembers to edit it.

Decision
--------

Define the v4 diagram format **once, as a JSON Schema**, and derive or check every other description
from it.

* **Source of truth:** Pydantic models in BESSER, one module per diagram type, under the editor
  backend's ``models/`` package (``models/diagram_v4/``): a shared ``Node``/``Edge``/``UMLModel``
  envelope, a discriminated union of node types on ``type``, and per-type ``data`` models, with
  ``extra="allow"`` on ``data`` at first so that unknown fields are reported, not dropped. BESSER owns
  the models because it owns the semantics (B-UML) the format maps to, and because the converters are
  the strictest reader.
* **Published artefact:** a script exports the models to a deterministic, committed
  ``schemas/diagram.schema.json`` (sorted keys, no timestamps); a test fails when the committed file is
  stale, as ``check_openapi.py`` does for the OpenAPI schema today.
* **Backend:** ``DiagramInput.model`` stays a ``dict`` on the wire, but the converters validate it
  against the models at their entry point, so a malformed or unknown field is a 400 or a warning with
  its path instead of a silently missing element. The models then also appear in ``app.openapi()``.
* **Editor:** the WME generates the per-type ``data`` types from the schema (as it generates the API
  client from OpenAPI with ``npm run api:types``), replacing ``{[key: string]: unknown}``; its CI fails
  when the generated types are stale, and its version converter is tested against schema fixtures.
* **Modeling agent:** validates its v4 input against the same schema (a pinned copy of the published
  file, updated with each BESSER release), and its v4 to v3 normaliser keeps its own tests. Its
  ``src/schemas`` describe a different thing (semantic specs, not the wire format) and stay as they
  are.
* **Docs:** ``uml-v4-shape.md`` keeps the rationale and examples but refers to the schema for the
  field list, so it can no longer contradict it.

The work is incremental, one diagram type per pull request, class diagram first (the most used and
the best covered by round-trip tests). The rollout order on each type: models plus schema export in
BESSER, then converter validation in warn-only mode, then the editor's generated types, then the agent,
then turning warnings into 400s.

Consequences
------------

* A field change is made in one model; the schema, the backend's OpenAPI and the editor's types follow
  from it, and the stale-file checks in both repositories catch a side that did not.
* The converters gain a validation step; malformed payloads that today convert into partial models fail
  loudly. Warn-only mode first, with the warnings logged, keeps that from breaking saved projects.
* Cross-repository changes keep their current order (BESSER first, then the editor's submodule pointer,
  then the agent), now with a generated artefact in between.
* ``extra="allow"`` hides typos until it is tightened to ``"forbid"`` per type, once the editor writes
  only schema fields.
* Out of scope: the GUI, quantum and knowledge-graph formats, which are not React Flow models, and the
  v3 format, which only the editor's migrator still reads.

Alternatives considered
-----------------------

* **TypeScript types as the source** (generate JSON Schema from ``typings.ts``): the ``data`` fields are
  spread over component files and typed as ``unknown`` today, and Python would still need models of its
  own.
* **A hand-written JSON Schema** in a shared repository: a fourth artefact to keep in sync, with no
  reader that fails when it is wrong.
* **Status quo plus more round-trip tests:** catches drift only for the fields someone thought to test,
  and only in BESSER.

Implementation status
---------------------

Done, for all nine UML diagram types at once rather than one per pull request (the converters'
fixtures and output were available for every type, so there was no reason to stage it):

* **Models:** ``besser/utilities/web_modeling_editor/backend/models/diagram_v4.py`` (one module, not a
  package): the envelope, a node and an edge union per diagram type discriminated on ``type``, and typed
  ``data`` per node and edge kind. Every field is open (``extra="allow"``) and nothing is coerced
  (``strict``), so the Pydantic models and the exported schema accept exactly the same JSON.
* **Published artefact:** ``schemas/diagram-v4.schema.json`` (JSON Schema 2020-12, sorted keys, a
  top-level ``diagramSchemaVersion``), written by ``python scripts/export_diagram_schema.py``. CI's
  ``openapi`` job runs ``--check`` and ``tests/utilities/web_modeling_editor/backend/test_diagram_v4_schema.py``
  fails on a stale file too.
* **Checked against reality:** that test validates every committed v4 fixture (one per diagram type)
  and what ``buml_to_json`` writes for them after a JSON -> B-UML -> JSON project round trip, with both
  the models and the schema file (``jsonschema``). While the models were written, every diagram the
  converters received or wrote during the whole converter and generator test suite was recorded and
  validated: all 1,074 written models are valid. The 129 inputs that are not are hand-written test
  inputs: deliberately malformed or v3 models, or partial ones (no ``version``, no ``position``) that the
  backend tolerates but the editor never sends.
* **Consumers:** the web editor and the modeling agent commit a copy and check it (their halves of
  the contract).

Differences between this schema and the prose spec, found while writing it:

* ``buml_to_json`` writes ``null`` where ``uml-v4-shape.md`` promises a string: ``global_context`` of an
  ``AgentLLM`` component, the ``description`` of ``AgentSkill``/``AgentWorkspace`` components, ``owner`` of
  every top-level component, and occasionally ``name`` of a ``StateTransition``. The schema allows
  ``null`` there.
* React Flow's ``measured`` may hold only one of ``width``/``height`` (the library's OCL template does).
* The backend accepts nodes without ``position``/``width``/``height`` and models without ``version``;
  the schema requires ``position`` and ``version``, which the editor always writes.

Still open:

* **Validation on ingest** (warn, then 400): ``DiagramInput.model`` is still a ``dict`` and the converters
  do not validate against the models yet, so the models do not appear in ``app.openapi()``.
* **Tightening:** ``extra="allow"`` everywhere; turning it into ``"forbid"`` per type, once the editor
  writes only schema fields, is what would catch typos.
* **Docs:** ``uml-v4-shape.md`` still lists the fields itself; it should point to the schema for the
  field list and keep the rationale.
