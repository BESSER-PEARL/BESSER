REST API and SSE stream
=======================

The agent has its own REST surface on the
:doc:`web editor backend <../web_editor_backend>`. This page is the canonical
contract: the endpoints, the request body, and the Server-Sent Events the run
emits.

All paths below are relative to the ``/besser_api`` router prefix.

Endpoints
---------

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Endpoint
     - Method
     - Purpose
   * - ``/spec-driven/generate``
     - POST
     - Start a run; streams SSE, returns a download URL on completion. A
       request carrying an ``Idempotency-Key`` header that matches a recent
       start (15 minutes) with the same body and API key attaches to that
       run's stream (replayed from the beginning) instead of starting a second
       run. The same key with another body or key is refused with ``422`` and
       names no run. A start refused before any work (a rejected key, a
       malformed project) forgets its key; when the server already holds
       10,000 keys inside their 15 minutes, a new start runs without one
       rather than evicting another caller's. Answers ``429`` when
       ``BESSER_LLM_MAX_CONCURRENT_RUNS`` runs are in flight, or when the
       client already has ``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` (a
       cap that is off unless ``BESSER_TRUSTED_PROXIES`` is set; see
       :doc:`configuration`). A resume counts against both caps the same way.
   * - ``/spec-driven/preview``
     - POST
     - Pre-flight plan (primary model, estimated turns and cost). No API key, no
       LLM call. For ``mode: "modify"`` it also returns ``model_change``
       (see :ref:`spec-driven-preview-model-change`).
   * - ``/spec-driven/config``
     - GET
     - Caps, the workspace and download lifetimes (``download_ttl_seconds``,
       ``archive_ttl_seconds``), cost-tick interval, concurrency, feature flags,
       the model catalog's providers and models (``providers``), provider
       default models, and free-tier availability. ``features.finish_now_enabled``
       is true when the server serves ``/spec-driven/finish/{run_id}``: a client
       shows its "Finish now" control only then.
   * - ``/spec-driven/runs/{run_id}``
     - GET
     - Durable lifecycle metadata for a run (never the request or the key).
   * - ``/spec-driven/runs/{run_id}/events``
     - GET
     - Replay this run's events after ``?after=N``, then follow the live
       stream. Also honours the ``Last-Event-ID`` header. Answers ``410``
       for a finished run whose events have expired (see
       :ref:`spec-driven-durable-runs`).
   * - ``/spec-driven/runs/{run_id}/events.json``
     - GET
     - Polling alternative to the stream: the run's lifecycle metadata plus
       up to ``limit`` events (default 250, max 1000) after ``?after=N``, as
       a plain JSON response. Each event carries its ``sequence``, ``event``
       and decoded ``data``; ``cursor`` is the last sequence returned and
       ``hasMore`` says to poll again immediately. Polling and streaming
       share one sequence, so a client can switch between them. Use it where
       a proxy buffers responses and holds back an SSE stream. Each poll
       counts as presence, like an open stream, so a polled run is not
       stopped as abandoned. Answers ``410`` like the stream once a finished
       run's events have expired.
   * - ``/spec-driven/resume/{run_id}``
     - POST
     - Resume an interrupted run from its checkpoint (streams SSE).
   * - ``/spec-driven/cancel/{run_id}``
     - POST
     - Cancel an in-flight run: the command or streaming LLM call it is
       running is stopped at once (see :doc:`runs`).
   * - ``/spec-driven/finish/{run_id}``
     - POST
     - Ask an in-flight run to finish now: it stops working at its next turn
       and runs its final checks on what it has (see
       :ref:`Finish now <spec-driven-finish-now>`). Answers ``{"status": "finishing"}``, or
       ``{"status": "not_found"}`` when no run is live under that ID. Once the
       final checks have begun it changes nothing.
   * - ``/spec-driven/download/{run_id}``
     - GET
     - Download the generated ZIP/file (re-fetchable for
       ``BESSER_LLM_ARCHIVE_TTL_SECONDS``).
   * - ``/spec-driven/download/{run_id}/model``
     - GET
     - The project model a modify run's model sync changed, for a run whose
       ``done`` event carried ``updatedModel``: ``{"run_id", "project_export"}``,
       where ``project_export`` is the generation request's project with the
       class diagram model sync changed, the model the GitHub push writes to
       ``buml/``. Agent credentials (LLM keys, bot tokens) are redacted, as
       in the repository's model files. Kept, like the download, for ``BESSER_LLM_ARCHIVE_TTL_SECONDS``
       and served by any process that shares the run workspace; ``404`` when
       the run is unknown or expired, or changed no model.
   * - ``/spec-driven/download/{run_id}/architecture``
     - GET
     - The Component diagram the run planned, for a run whose ``done`` event
       carried an ``architecture.url``: ``{"run_id", "diagram"}``, with the
       diagram's ``id``, ``title``, ``model`` and ``plannedBy``. Kept and served
       like the model; ``404`` when the run is unknown or expired, or planned none.
   * - ``/spec-driven/push-to-github``
     - POST
     - Push a finished run's code — plus the re-importable model under
       ``buml/`` — to a GitHub repository, as the change the run made: only
       files that differ from the base commit are sent, modes are kept, and
       paths the run never held (build output, ``*.db``, symlinks, secret
       ``.env`` files) are left as they are. A file the app's own
       ``.gitignore`` files exclude is sent only when the repository already
       tracks it, as ``git add`` does, or when it is a built file the app's
       code opens or the project's own source in a folder named as a build's. ``warnings`` names each file over GitHub's 100 MB,
       which is left out. ``deploy_config.owner`` is the
       owner of an existing repo (an organization or another user; the
       signed-in user when omitted). ``deploy_config.base_commit_sha``
       is the commit the run's code came from: commits made on the branch
       since are merged in, never reverted, with the model merged as data.
       ``deploy_config.push_mode`` is
       ``"commit"`` (default) or ``"pull_request"``. The response's
       ``status`` is ``"pushed"``, ``"merged"`` (with ``base_run_id``, a run
       holding the merged repo for the next modify run), ``"conflict"``
       (left on ``conflict_branch``) or ``"pull_request"``
       (``pull_request_url``, on ``pull_request_branch``); ``commit_sha`` is
       the next push's base and ``files_uploaded`` the number of files the
       push changed (0 when nothing changed: no commit is made).
       When the run changed the model (a modify run that added classes),
       ``project_export`` is the model written to ``buml/``, which the editor
       loads; otherwise it is ``null``. Requires an ``X-GitHub-Session``
       header.
   * - ``/spec-driven/import-github-run``
     - POST
     - Import a GitHub repo as a run, so it can be used as the seed of a
       subsequent modify run. The repo is pinned at its branch head
       (``commit_sha`` in the response) and written to the shared run
       workspace, where the Spec-Driven worker finds it. A repo without a
       BESSER model (``has_model: false``) is read for SQLAlchemy, Django,
       Pydantic or dataclass models, with their enumerations (including
       Django ``TextChoices``) and inheritance: ``analysis`` says what was
       found and ``proposed_diagram`` is the resulting class diagram, or ``null``.
       When no such models are found, or only Pydantic and dataclass models
       (mostly API shapes), and the server offers the keyless model, that
       model can read a bounded digest of the code (schemas, migrations,
       types, entities, README; secrets left out) and propose the diagram
       instead, with ``analysis.ai: true``, but only when the body sets
       ``allow_ai_reading: true`` (default ``false``): the code goes to a
       model that may be a third party's. Without it no model is called, the
       exact reading (if any) is still proposed, and the response sets
       ``ai_reading_offered: true`` with a ``message`` offering the reading.
       A failed or timed-out reading falls back to the Pydantic or dataclass
       models when there are any, else returns no proposal and a
       ``message``. A reading that times out (90 s), or whose request is
       cancelled, has its model call closed at the connection rather than
       left running on the server-paid tier.
       A body carrying the valid demo secret (``demo_token``,
       from a ``?demo=`` link) is read by the sponsored model instead; a
       wrong secret falls back to the keyless one. An import takes a
       ``BESSER_LLM_MAX_CONCURRENT_RUNS`` slot while it runs and answers
       ``429`` when none is free. Requires an ``X-GitHub-Session`` header.
       ``has_code`` is ``false`` for a repo holding only a saved model, and
       ``recap`` says what was done on its app and where it stands (``null``
       when no run was pushed to it); ``push-to-github`` returns ``recap`` too.
       See :ref:`web-editor-github-coming-back`.
   * - ``/spec-driven/import-generated-code``
     - POST
     - Store the output of a deterministic generator (multipart field
       ``file``: the ZIP or single file ``/generate-output`` returned) as a
       run, so ``push-to-github`` can push it; returns its ``run_id``. A ZIP
       is unpacked (no links, no ``.besser_*`` files, 50,000 files and 500 MB
       at most), any other file is the run's only file. Upload limit 50 MB,
       the backend's request size limit (``413`` above it). Requires an ``X-GitHub-Session`` header.
   * - ``/run-principal``
     - POST
     - Mint the client's run principal: ``{"principal", "kind"}``. With a
       valid ``X-GitHub-Session`` header, ``kind`` is ``"github"`` and the
       principal is the same for every session of that GitHub user; otherwise
       ``"anonymous"`` and a new random token. See
       :ref:`spec-driven-run-ownership`.

.. _spec-driven-run-ownership:

Run ownership
~~~~~~~~~~~~~

A run belongs to the principal that started it (``generate``) or imported it
(``import-generated-code``, ``import-github-run``, and the run a ``merged``
push returns as ``base_run_id``). A client asks ``/run-principal`` for one
once, keeps it, and sends it in the ``X-BESSER-Principal`` header of every
spec-driven request, including a ``cancel`` sent while the page unloads:
``navigator.sendBeacon`` cannot set a header, a ``fetch`` with ``keepalive``
can. CORS allows the header. Asking again after signing in to GitHub gives
another principal, which does not own the runs started under the first.

The editor asks for its principal before the first ``generate`` or import of
a browser tab (with the tab's ``X-GitHub-Session`` when signed in), keeps it
in ``sessionStorage`` for the tab's session and sends it on every spec-driven
call; its run cancel is a ``fetch`` with ``keepalive``. Signing out of GitHub
forgets it: a GitHub user's principal owns all of that user's runs, so it must
not outlive the sign-in in the tab. A new tab gets its own
principal, so in ``enforce`` mode it cannot follow, download, push or modify
from a run another tab started, unless both minted the same GitHub user's
principal.

The run-scoped routes are ``runs/{run_id}``, its ``events`` and
``events.json``, ``resume``, ``cancel``, ``finish``, ``download`` and
``download/{run_id}/model``, ``download/{run_id}/architecture``, ``generate`` and ``preview`` with a
``base_run_id``, a ``generate`` retry that replays a run by its
``Idempotency-Key``, and ``push-to-github``. On each, a request whose principal
is missing or is not the run's is a mismatch. ``BESSER_RUN_ACCESS_MODE``
(see :doc:`configuration`) decides what a mismatch does:

- ``log`` (the default): the request is served as before; the mismatch is
  logged with the run id, the route and the reason (``no_principal``,
  ``no_owner`` or ``other_principal``), never the principal, and counted per
  route and reason. The log line is at warning level once per run and
  principal (a client polling a run it does not own would otherwise write one
  every 2 seconds), at debug level after that; the count goes up every time.
- ``enforce``: ``404`` ``{"detail": "Spec-driven run not found"}``, as for a
  run that does not exist. A ``generate`` without a principal is refused
  with ``401``.

``log`` exists for the rollout, until every client sends a principal; then
the operator switches to ``enforce`` and ``log`` is removed.

The server keeps only the SHA-256 of the principal, in a file beside the run's
workspace that the run's own shell cannot reach (see :doc:`runs`).

Request body
------------

**Request body of** ``POST /spec-driven/generate``:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Field
     - Type
     - Notes
   * - ``project``
     - ProjectInput
     - The full project payload (same shape as ``/generate-output-from-project``).
   * - ``instructions``
     - string
     - Natural-language description of what to build (1–64,000 characters).
       This limit includes any modeling-agent summary and appended original
       request. Longer input is rejected before generation, not truncated.
       Accepted instructions reach planning and requirement extraction in full;
       inventories and model summaries have separate context budgets.
   * - ``requirements``
     - list (optional)
     - Requirements the modeling assistant extracted from the user's request,
       each ``{"id", "text", "kind"}``: ``id`` is its ``RequirementArtifact`` id
       in the project trace, ``kind`` a ``RequirementKind`` value (see
       :doc:`../buml_language/model_types/traceability`). An item may add
       ``met_by`` (``declaration``, ``type`` or ``check``: what code meets it,
       as the run's own extraction labels it; left out, the requirement is read
       by the words of its text, see :doc:`validation`). At most 128, ids
       unique, text up to 1,000 characters. When given, the requirements ledger
       judges these instead of extracting its own (see :doc:`validation`).
       Left out, the run extracts them.
   * - ``followup_states_nothing_new``
     - boolean (optional)
     - Default ``false``. True when the modeling assistant judged that the
       newest message in ``instructions`` (a retry, a fix) states nothing new,
       so it does not stop ``requirements`` from being used. Servers that do
       not know the field ignore it.
   * - ``actorName``
     - string (optional)
     - The person starting the run (the project owner), at most 200
       characters. The run's trace (``done.trace``) records them as a
       ``Person`` beside the Spec-Driven Agent; left out, it names only the agent.
   * - ``traceabilityEnabled``
     - boolean (optional)
     - Whether the project records traces (opt-in, default ``false``). Only
       when true does the run build its trace, send it as ``done.trace`` and
       ship it in the ZIP (see :ref:`spec-driven-run-trace`).
   * - ``planArchitecture``
     - boolean (optional)
     - Whether the run first plans the architecture, writes the code to it and
       hands it over as a Component diagram (opt-in, default ``false``; one more
       model call; see :ref:`spec-driven-planned-architecture`). A project's
       planned diagram is recognised by its ``plannedBy``.
   * - ``api_key``
     - string (secret)
     - BYOK. Required for ``anthropic`` / ``openai`` / ``mistral`` / ``nebius``
       and the catalog gateways (``pia`` / ``gateway``); omitted for the
       keyless tiers, which discard one if sent. Sent only in the body, never
       logged or persisted.
   * - ``provider``
     - ``anthropic`` | ``openai`` | ``mistral`` | ``nebius`` | ``free`` |
       ``sponsored`` | ``pia`` | ``gateway``
     - Which provider serves the run. Default ``anthropic``; the editor
       selects ``free`` when the deployment configures a free tier. ``pia``
       and ``gateway`` are gateways the server's model catalog must define. See
       :doc:`models`.
   * - ``base_url``
     - string (optional)
     - An ``http(s)://`` OpenAI-compatible endpoint: the editor's Local
       (self-hosted) provider sends ``provider: "openai"`` with it. Dropped
       for ``pia`` / ``gateway``. For every other provider, the keyless tiers
       included, a request carrying it is rejected with a ``BAD_REQUEST``
       error event unless the server sets ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL``;
       where it is set, the keyless tiers still ignore it and use the server's
       endpoint.
   * - ``demo_token``
     - string (secret, optional)
     - The demo-link secret; required for ``sponsored`` and checked against
       ``BESSER_DEMO_TOKEN`` (``403`` when it does not match or the server sets
       none).
   * - ``telemetry_session`` / ``telemetry_participant``
     - string (optional)
     - Study telemetry labels. A value that does not match the collection
       pattern is dropped rather than rejected; a run summary is recorded only
       when both survive and the server enables telemetry.
   * - ``llm_model``
     - string (optional)
     - Model override; falls back to the provider default. For ``free`` only
       the ids the server has configured are honoured (the primary, an entry in
       ``BESSER_FREE_LLM_ALT_MODELS``, or the fallback model); any other value
       is ignored and the run pins to the primary rather than erroring.
   * - ``simple_llm``
     - object (optional)
     - A second, cheaper model for the simple steps of the run:
       ``{provider, llm_model, api_key, base_url}``, each under the rules of the
       field of that name above, so it needs a key of its own unless its provider
       is a keyless tier, and ``sponsored`` needs the ``demo_token``. An error names
       the field (``simple_llm``). Left out or ``null``, the run uses one model. With a
       Claude, OpenAI or Mistral first model it usually makes the run cost more, not
       less. See :ref:`spec-driven-two-models`.
   * - ``max_cost_usd``
     - float
     - Soft spend cap for all the run's models together, clamped to the server hard cap (default 5.0, max 5.0).
   * - ``max_runtime_seconds``
     - int
     - Soft runtime cap, clamped to the server hard cap (default 2400, max 2400).
   * - ``max_turns``
     - int
     - Work budget: four executed tool calls per turn, with as many turns as a
       runaway guard (see :doc:`runs`); clamped to the server hard cap
       (default 120, max 150).
   * - ``mode``
     - ``generate`` | ``modify``
     - ``modify`` seeds the workspace from ``base_run_id`` and edits it in
       place instead of rebuilding. Default ``generate``. See
       :ref:`spec-driven-modify-mode`.
   * - ``base_run_id``
     - string (optional)
     - The 32-hex run id of the run to modify. Optional even for
       ``mode: "modify"`` on ``/generate``: when it is missing or the base has
       expired, the run degrades to a normal from-scratch generation rather
       than failing. ``/preview`` is stricter and rejects
       ``mode: "modify"`` without it.
   * - ``primary_kind_override``
     - string (optional)
     - Force the primary model kind (``class``, ``gui``, ``agent``,
       ``state_machine``, ``object``, ``bpmn``, ``nn``, ``quantum``) instead of
       auto-detecting it. Another value, or a kind with no model in the
       project, is ignored with an ``INCOMPLETE`` warning event and the run
       auto-detects it. ``/preview`` ignores an unknown value the same way and
       says so first in its ``notes``.
   * - ``target_generator_override``
     - string (optional)
     - Bind the Phase-1 deterministic generator (a registered generator-tool
       name from an approved preview plan or the modeling agent), skipping the
       agent's own selection: ``generate_web_app`` settles the target too, so
       Phase 1 makes no routing call; any other generator still has the
       target decided by one call. A name that is not a registered generator
       is ignored with an ``INCOMPLETE`` warning event and the run selects its
       generator itself; a registered one whose model is missing or could not
       be converted refuses the run (``BAD_REQUEST``) before any paid call.
       Neither field marks anything verified. Mutually exclusive with
       ``skip_deterministic_generator``.
   * - ``skip_deterministic_generator``
     - bool
     - Explicitly skip Phase 1 and let the LLM scaffold from scratch.
       Default ``false``.

.. note::
   The caps above are the shipped defaults. Every one of them is overridable
   per deployment via ``BESSER_LLM_*`` environment variables — read the live
   values from ``GET /besser_api/spec-driven/config`` rather than hardcoding
   them in a client. The full variable reference is in :doc:`configuration`.

.. _spec-driven-preview-model-change:

Model change in the preview
---------------------------

With ``mode: "modify"`` and a
``base_run_id`` whose workspace or ZIP download is still available, the ``/preview`` response
carries ``model_change``: how the project's class diagram relates to the one
the base run was built from. It is ``null`` for ``mode: "generate"``, an
unknown or expired base run, or a base run without a recorded class model.
The response also carries ``base_available``: ``true`` when a modify run can
edit the base run (see :ref:`spec-driven-modify-mode`), ``false`` when it would
build the app again from scratch (the base is unknown, its workspace and its ZIP
download are gone, or its output was a single file), ``null`` for ``mode:
"generate"`` and for a modify request without ``base_run_id``.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Meaning
   * - ``verdict``
     - ``small``, ``large`` or ``unrelated``. ``large`` means ``gone`` is
       above 0.15. ``unrelated`` means
       more than half of it is gone, most of the new model is new elements,
       and either most base classes or three quarters of the base model are
       gone. Deleting classes, even all of them, is ``large``.
   * - ``basis``
     - ``attributes``, or ``classes`` when the base run predates the recorded
       model (then only class names are compared and ``changes`` is empty).
   * - ``gone``
     - Share of the base model's classes and attributes (0 to 1) that are
       removed, or are attributes now under another name. A renamed attribute
       counts because the code still changes everywhere it is used; a renamed
       class, and a change of letter case only, do not.
   * - ``removed`` / ``added``
     - ``Class`` and ``Class.attribute`` names, for display. Renamed elements
       are not listed here.
   * - ``renamed``
     - ``[{"from": "Room", "to": "Suite"}, {"from": "Room.floorType", "to":
       "Room.floor"}]``: classes and attributes kept under a new name. Empty
       when none.
   * - ``changes``
     - One line per change, the list a modify run receives (see
       :ref:`spec-driven-modify-mode`).

The verdict, ``removed``/``added``/``renamed`` and ``changes`` come from one
matching of old and new elements, so they always agree. Two elements are the
same element when:

1. both carry an editor id and the ids are equal (two different ids are two
   different elements, whatever their names);
2. otherwise, they have the same name, compared exactly first and then
   ignoring case; attributes are matched only within their matched class;
3. for classes only, when neither is matched yet: they are the only class on
   each side with the same non-empty set of attribute names (a class whose
   name alone changed).

No element is matched twice.

SSE event types
---------------

**SSE event types** emitted by ``/spec-driven/generate``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Event
     - Meaning
   * - ``start``
     - Run accepted; carries ``runId``, ``provider``, ``llmModel`` and the caps ``maxCost`` and
       ``maxRuntime``. In a run with a second model (``simple_llm``) also ``simpleLlm``:
       its ``provider`` and ``llmModel``. A run with one model has no such field.
   * - ``phase``
     - Pipeline advanced to a phase: ``select``, ``generate``, ``gap``,
       ``customize``, ``validate``. Carries the run's ``usd``, ``turns`` and
       ``elapsedSeconds`` when the phase started, measured like ``cost``: a
       phase's own figures are the difference to the next phase, or to the
       final ``cost`` event for the last one. ``validate`` is sent when Phase 3
       starts, before the first check.
   * - ``phase_update``
     - Extra detail for the current phase (e.g. the gap task list); for
       ``validate``, the first check's result as ``message``
       (``"2 blockers / 5 total"``).
   * - ``step``
     - What the current phase is doing now: ``phase``, ``message`` and
       ``elapsedSeconds``, the run's elapsed time when the step started. Sent
       during ``gap`` (``"Planning the work: making a checklist from the
       request"``), during ``customize`` for each turn, built from its tool
       calls and never from the model's text (``"Reading the code"``,
       ``"Editing frontend/src/App.jsx (checklist item 3)"``, ``"Editing
       backend/main_api.py, then running the app's checks"``, ``"Running a
       command the agent wrote"``), at most one change every two seconds, and
       during ``validate``, where one check round, requirement judge call or fix
       attempt can take minutes (``"First check: checking 35 requirements
       against the code"``, ``"Fix attempt 2: fixing 24 blockers (20 about
       requirements)"``, ``"Packaging the result"``). A step lasts until the
       next ``step``, ``phase`` or terminal event; the ``cost`` ticks tell how
       long it has been running.
   * - ``checklist``
     - The agent's checklist (the ``task_list`` tool's items), whole, each
       time it changes: when planning seeds it, after a Phase 2 turn that
       changed it, and after a validation round that settled items from the
       code. ``items`` holds ``{id, text, state}`` per item, ``state`` one of
       ``open``, ``done``, ``blocked`` or ``dropped`` (at most 50 items, each
       text clipped to 240 characters). Additive: a client that ignores it is
       unaffected.
   * - ``findings``
     - One Phase 3 validation round: ``attempt`` (0 for the first check, n for
       the re-check after fix attempt n), ``blockers`` (at most 20 messages,
       each clipped to 300 characters), and the true ``blockerCount`` and
       ``issueCount``. Blockers are counted as in ``done``, so the last round
       matches the run's count. The ``tool_call`` events between two ``findings``
       events are that fix attempt's repairs. ``restored: true`` marks a last
       round after the run went back to a better earlier tree; it describes
       the delivered app.
   * - ``architecture``
     - Only when the request set ``planArchitecture``: the architecture plan,
       sent once it is settled and before the LLM writes code. ``plan`` is the
       ``done`` event's ``architecture`` with a null ``url``; ``diagram`` is the
       Component diagram (``id``, ``title``, ``model``, ``plannedBy``) of a
       ``planned`` or ``updated`` plan, else null. A resumed run sends it again,
       with the same ``diagramId``. Additive: a client that ignores it finds the
       plan in ``done``. See :ref:`spec-driven-planned-architecture`.
   * - ``text``
     - A streaming text delta from the LLM.
   * - ``tool_call``
     - The LLM invoked a :doc:`tool <tools>` (read/write/modify a file, query
       the model, update its checklist, run a generator). Carries the turn
       number, the tool name, a ``status`` (``executing``, ``done`` or
       ``error``), an optional ``summary`` and a short non-content
       ``detail``. Current workers assign an opaque ``callId`` when execution starts.
   * - ``tool_finished``
     - The executor returned, failed or skipped an admitted tool after cancellation.
       The frame carries ``turn``, ``tool``, ``callId`` and a status of
       ``done``, ``error`` or ``skipped``. Match the start by ID, including
       on replay. A missing completion leaves the outcome unknown.
   * - ``model_update``
     - The model serving this run changed mid-run — the fallback chain took
       over after the primary failed or hit its quota. Carries ``model``,
       ``previousModel`` and ``reason`` (``primary_unavailable``). Only the
       server-configured tiers (``free``, ``sponsored``) have one; a BYOK run
       never switches models behind your back. The switch is sticky for the
       rest of the run.
   * - ``cost``
     - Periodic cost / runtime / turn-count tick (``usd``, ``turns``,
       ``elapsedSeconds``, and ``servedModel`` when the provider reports
       which model answered). ``droppedEvents`` counts the text deltas and
       cost ticks left out because the reader fell behind; ``lostEvents``
       counts run, phase, tool, findings, architecture or model events lost the same way.
       Each is absent while zero.
   * - ``done``
     - Success. Carries ``downloadUrl``, ``fileName``, the run recipe, a file
       count and top-level listing, ``tokensUsed``, ``blockerCount``,
       ``notConfirmedCount`` (findings that are not confirmed, see
       :ref:`spec-driven-not-confirmed`), ``unverified`` / ``unverifiedReason``,
       ``verification`` (what the run confirmed
       by running the app (``verified``), found cited in the code without
       running it (``foundInCode``), could not verify (``notVerified``),
       checked and found not met (``shippedUnenforced``: a rule missing in the
       code, a cited implementation that does not do it), ran and saw fail
       (``failed``, additive: a test workflow the agent wrote, which is not a
       rule from the request) and saw without blocking anything (``advisory``,
       additive: a warning a check observed, such as a screen that reported an
       error, one item per finding), with true totals in
       ``counts``; a finding counted as a blocker is never in ``notVerified``),
       ``incomplete`` / ``incompleteReason``, ``finishedEarly`` (true when the
       user asked the run to finish now, see :ref:`Finish now <spec-driven-finish-now>`;
       additive), ``cancelled`` (true
       when a cancel request was honoured after the run had written files, so
       the output is what it had made by then; a run the server stopped because
       nobody followed it adds ``reason: "abandoned"``; it is stored with the event, so a
       replay carries it, and the run's status is ``cancelled``, or
       ``abandoned`` for the server's stop; when the cancel stopped work that
       was still running, the run is ``incomplete`` with ``blockerCount`` 0, as
       any run cut short),
       a three-way authorship split of the output tree, and ``aiShare``, the
       AI-written share of the lines from the run's Agent Trace record (see
       :ref:`spec-driven-agent-trace`). ``mode`` is ``create`` or ``modify``;
       ``changedFiles`` (capped) and ``changedFileCount`` are the distinct
       files the agent's successful calls wrote, edited or deleted (not those a
       Phase 3 rollback discarded), those its shell commands changed, created or
       deleted, plus those
       the model change regeneration wrote, merged, moved (new path) or
       removed (the recipe's ``regenerated_files``), and ``modelChanges`` how the model
       differs from the one the base app was built from, then what model sync added to
       it (``enumeration Priority added from the request``, ``class Category added
       from the request``, ``Recommendation.rating added from the request``,
       ``enumeration Status: Paused added from the request``, ``association
       DealLine_Deal added from the request``, ``Deal.closeDate made optional from
       the request``)
       (modify runs). ``leftToAgent`` (additive, modify runs, capped like
       ``changedFiles``) lists the generated files the regeneration could not bring
       up to the model change, so the agent applied it by hand: ``{path, reason}``,
       ``reason`` one of ``edits_conflict``, ``edited_without_stored_output``,
       ``no_longer_generated``, ``class_renamed``, ``still_in_use`` and
       ``not_checked`` (the recipe's ``left_to_agent``; see :doc:`regeneration`).
       ``updatedModel`` (additive) is set only when model sync changed the
       model: ``url``, where to ``GET`` it (``/spec-driven/download/{run_id}/model``),
       and ``changes``, what it adds (the ``modelChanges`` lines model sync
       wrote). The editor offers it on the run card instead of loading it
       unasked; an older editor ignores the field.
       ``architecture`` (additive) is null unless the request set
       ``planArchitecture``: ``status`` (``planned``, a new diagram;
       ``updated``, the project's planned diagram changed; ``unchanged``; or
       ``failed``, no usable plan) and ``components`` (names), and for the
       first two ``url``, ``diagramId``, ``plannedBy`` and, for an update,
       ``replaces``, the ``plannedBy`` of the version it changes.

       ``blockerCount`` is 0 on a run cut short (by a limit, an error or a
       cancel). On an ``incomplete`` run it is the unresolved blockers. On a run
       that is not ``incomplete`` it keeps the meaning released editors give it,
       "could not be verified": the blockers that do not make a run incomplete
       (a requirement found missing, partial or unsupported, a failed test
       workflow) plus ``notConfirmedCount`` plus the notes of checks the server
       has switched off (counted there before this field existed), and at least
       one per class of checks that never ran when ``unverified`` is true.
       ``unresolvedBlockerCount`` is the real number of unresolved blockers on
       every run, and ``notConfirmedCount`` leaves the switched-off notes out:
       new clients read those two instead. ``unverified`` is true
       when the run is not ``incomplete`` but a whole class of checks left no
       evidence on the delivered app: it was not checked against the request
       (no requirement verdict: the extraction or the judge failed, or a limit
       stopped the judge), it was never started (no probe boot and no test
       workflow that booted it or passed), it started but no record could be
       created through its API, or its frontend (a ``package.json``) was never
       built. ``unverifiedReason`` is then the sentence to show, for example
       ``The app was generated, but it was never started, so nothing shows it
       runs (its startup timed out).`` (``The app was updated, but ...`` on a
       modify run); it is ``null`` otherwise. A modify run first installs what
       each backend's ``requirements.txt`` declares, inside the sandbox only;
       when that install could not run, the sentence says ``its runtime was not
       checked (its dependencies could not be installed)`` instead, and
       ``(its dependencies could not be installed (no sandbox))`` where no
       sandbox confines it (another platform than Linux, or
       ``BESSER_LLM_SHELL_SANDBOX=off``), so it never ran. It installs each
       frontend's ``package.json`` the same way; when that could not run, a
       frontend left unbuilt for it gives the same reason.
       ``outcome`` is the run record's outcome (``completed``,
       ``completed_with_blockers``, ``completed_unverified``, ``cancelled``,
       ``budget_stop`` or ``failed``, see :ref:`spec-driven-run-record`); the
       run's stored status and its telemetry derive from it.
       ``checksOff`` lists the classes (``requirements``, ``runtime``,
       ``build``) the server has switched off (the requirements check, the
       startup check, the build check or shell tools), ``runtime`` when
       ``notCheckable`` is set, and ``records`` when a Django project started
       and no check creates a record in it. ``notCheckable`` is the
       reason no check can start the server or program the run built (a Flask
       app, a command-line tool), a limit of its kind, or null: no edit of
       the run can change either, so it never sets ``unverified`` and never counts in
       ``blockerCount`` beyond its own finding notes. These fields,
       ``notConfirmedCount`` and ``unresolvedBlockerCount`` are additive: a
       client that ignores them still reads ``blockerCount`` as before.
       ``trace`` is the run's trace, a trace-file fragment (``projectId``
       null) the editor merges into the project trace (see
       :ref:`spec-driven-run-trace`); ``null`` when the request did not set
       ``traceabilityEnabled`` or the trace could not be built.
       ``verification`` lists what the run verified, could not verify and
       shipped unenforced; a requirement item's ``id`` is its ``R<n>`` label
       and its ``traceRef`` the id of its ``RequirementArtifact`` in ``trace``.
   * - ``error``
     - ``INVALID_KEY`` / ``UPSTREAM_LLM`` / ``INTERNAL`` / ``BAD_REQUEST`` /
       ``CANCELLED`` are terminal; ``COST_CAP`` / ``TIMEOUT`` / ``INCOMPLETE``
       are non-terminal warnings emitted just before ``done``. Carries
       ``code`` and ``message``. A key refused after it answered earlier in the
       run is ``INCOMPLETE``, not ``INVALID_KEY``, when the run wrote files (a
       resumed run keeps ``INVALID_KEY`` and its workspace). A refused key of the second model
       (``simple_llm``) is always ``INCOMPLETE``, and names that model: the first one does its
       steps. A run with a second model starts with one ``INCOMPLETE`` when that usually costs
       more (:ref:`when a second model saves money <spec-driven-two-models-cost>`). A run the
       server process stopped ends with
       ``INTERNAL``, ``resumeAvailable`` and ``cause``: ``"shutdown"`` when a
       SIGTERM ended it (new starts then answer ``503`` with ``Retry-After``),
       ``"worker_lost"`` when the next start, or the next read after a store
       failure, found it without a terminal frame (see :doc:`runs`); the ``CANCELLED`` event of a run
       stopped because no subscriber came back adds ``reason: "abandoned"``
       and ``resumeAvailable``.

Example
-------

**Example** — start a run with ``curl`` and read the stream::

   curl -N -X POST https://<host>/besser_api/spec-driven/generate \
     -H 'Content-Type: application/json' \
     -H 'Accept: text/event-stream' \
     -d '{
       "project": { "...": "full ProjectInput payload" },
       "instructions": "FastAPI backend with JWT auth and a Dockerfile",
       "api_key": "sk-...",
       "provider": "openai",
       "llm_model": "gpt-4o",
       "max_cost_usd": 1.0,
       "max_runtime_seconds": 600
     }'

The response is a Server-Sent Events stream::

   event: start
   data: {"event":"start","runId":"4f3c9a1d8e2b47c6905af1e3d7b28c40","provider":"openai","llmModel":"gpt-4o","maxCost":1.0,"maxRuntime":600}

   event: phase
   data: {"event":"phase","phase":"generate","message":"running generate_fastapi_backend"}

   event: tool_call
   data: {"event":"tool_call","turn":1,"tool":"write_file","status":"executing","detail":"auth.py"}

   event: cost
   data: {"event":"cost","usd":0.07,"turns":3,"elapsedSeconds":24.1}

   event: phase
   data: {"event":"phase","phase":"validate","message":"1 blockers / 4 total"}

   event: done
   data: {"event":"done","runId":"4f3c9a1d8e2b47c6905af1e3d7b28c40","downloadUrl":"/besser_api/spec-driven/download/4f3c9a1d8e2b47c6905af1e3d7b28c40","fileName":"besser_smart_4f3c9a1d8e2b47c6905af1e3d7b28c40.zip","isZip":true,"blockerCount":0}

Then issue a ``GET`` to the ``downloadUrl`` to retrieve the ZIP — it is
re-fetchable for ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` (24 hours by default),
longer than the run's workspace. A modify run or a push starts from the
workspace, or from the ZIP once the workspace is gone.

.. note::
   The frames above are shown without their sequence number for readability.
   As actually delivered, every frame additionally carries an SSE ``id:`` line
   and a ``sequence`` field in the JSON body — ``id: 3`` /
   ``data: {"event":"cost", …,"sequence":3}``. That number is the cursor for
   ``?after=`` and for ``Last-Event-ID``, so a client that wants to reconnect
   must record it. See :ref:`spec-driven-durable-runs` for the reconnect flow.
