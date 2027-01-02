How it works
============

A run is a three-phase pipeline (``LLMOrchestrator.run`` in
``besser/spec_driven_agent/pipeline/orchestrator.py``).

.. container:: besser-diagram

   .. raw:: html
      :file: ../_static/diagrams/create-run.svg

   A new run. Teal boxes are LLM calls, and everything else is deterministic
   code. The agent is one conversation with a tool list. Around Phase 1, two
   deterministic checks run: Phase 0 turns the model's design defects (a
   mandatory creation cycle, an invalid name, two tables with one name, …) into
   blockers before anything is generated, and Phase 1.5 validates the scaffold.
   See :ref:`spec-driven-model-contract`.

The three phases
----------------

**Phase 1 — deterministic generation.**
   A deterministic BESSER generator is selected and run against your B-UML
   model to produce a correct scaffold (ORM models, schemas, CRUD routes,
   pages). This is exactly the machinery documented under
   :doc:`../generators` — the agent drives those generators rather than
   replacing them. Only generators whose required models are present are
   offered, and a generator approved on the preview screen is honoured as-is,
   with no selection call.

   The same selection call decides what the run builds, its *target*: a
   ``web_app`` (anything used in a browser, the default for a bare "app"), a
   ``backend`` (API-only or headless), or ``other`` (a native mobile or desktop
   app, a CLI, a game, an extension, a library, ...). A generator is picked
   only when its output *is* that target, so an ``other`` target is written
   from scratch in the stack the user named, or the standard one for that
   target. An app that uses an API is that app, not a backend, and an
   architecture pattern such as MVC describes the app's structure, not its
   platform. Every web-specific rule below applies to a ``web_app`` target only.
   The call also names a stack the user asked for that no BESSER generator
   builds (``unsupported_stack``); words of the domain ("express delivery",
   "Swift Logistics") are left to the model, not to a word list. Such a stack
   is written from scratch ("a REST API in Go"), even when the answer also
   names a generator: the stack the user named wins, the log names both, and the
   progress card says that no generator builds it. An empty value sent as text
   (``""`` in quotes, ``null``) names no stack. A NONE for a web app or a backend with no unsupported
   stack contradicts the rules, so it gets the generator the loaded models
   call for (the FastAPI scaffold for a class diagram); for an ``other``
   target, NONE stands. A web app whose project holds a class model and a GUI
   model gets ``generate_web_app`` when the answer is the FastAPI scaffold or
   NONE, so a request that mentions a REST API keeps its designed screens; the
   answer stands when the user asked for an architecture pattern (MVC, MVVM,
   layered, hexagonal or microservices), which the call picks from that list in
   ``architecture``. ``generate_baf`` for a web app with a class
   model counts as NONE: the agent is one part of that app. When the project's
   GUI diagram could not be converted and the target is a web app, the run stops
   after this call with a message naming the pages, before anything is generated.
   A gateway that ignores the forced tool call, or a
   client without one, is asked for the same answer as a JSON object in plain
   text. When no selection call runs (an approved generator, a run with no
   class diagram), or the selection call fails, one small call decides the
   target alone (a failed selection is logged as a warning). An approved
   ``generate_web_app`` settles it as a web app and costs no call. Only when no
   answer comes back at all (the provider is failing) do keywords pick the
   generator (``planning/generator_keywords.py``).

   .. _spec-driven-options:

   A second small call then chooses the generator's options (:doc:`../generators/options`) that the request asks
   for: "a read-only API without Docker" gives a backend with ``GET`` routes only and no Docker files. An option the
   request does not name keeps its default. One the app cannot have, such as read-only for an app with a form, is left
   out; the progress card and the agent's prompt say so. The options are recorded in the checkpoint and the recipe
   (``generator_options``). A resume, a later modify run and the repairs keep them, so what was left out does not come
   back, and the agent is told that it is left out on purpose. Components are not asked for here: the agent adds one with
   ``add_component`` when a page needs it.

   The target is recorded in the trace, the checkpoint and
   ``.besser_recipe.json``, and the routed stack in the checkpoint and the
   recipe (``routed_stack``), so a resume or a later modify run of the same app
   keeps them (its frontend framework and idiom block); a modify run that
   changes the target takes the new answer's stack. Every modify run makes the same call once, on the primary model
   rather than the cheap planning one (its answer can rebuild the whole app),
   with the recorded target, the model's class names, and the request as
   context with the user's newest message as the change, and it answers three
   more questions:
   whether the request changes the target (``changes_target``: "turn it into a
   Flutter app", "I only need the REST API now"; new features and a reworded
   description of the same target do not), whether the newest message reports
   a failure of the existing app (``is_failure_report``), and which entity it
   is about (``reported_entity``). For a web app or a backend, a changed target
   counts only when its kind differs from the recorded one, or when the answer
   names a stack other than the one it has; otherwise the existing stack is kept. There the answer also
   names a stack BESSER generates ("rewrite it in Django", "move it to React and FastAPI"). An app whose
   backend is rebuilt in another framework is no longer treated as the generator's output: the checks and
   the regeneration made for that scaffold stop, in this run and in later ones.
   A changed target is built next to the
   existing project; a failure report makes the run a fix run, gated on that
   failure: a blocker that names the reported entity, from a check of the app
   (a runtime probe, the data contract, the acceptance matrix), leaves it
   unconfirmed, and so does one on this run's own requirements or fix tasks.
   A finding on a requirement of an earlier run's request never does: it names
   the app's entities whatever the failure. With no such finding the recipe's
   ``fix_run.target_resolved`` is ``true`` only when a check exercised the
   reported entity on the delivered tree (the boot-and-create probe created a
   record of it, or a ``test_api`` workflow created and read one back), with
   that check in ``fix_run.target_evidence``; otherwise it is ``null``, not
   confirmed either way. A call with no usable answer, even as JSON text, keeps the
   recorded target and makes no fix run, with a warning. This call is one
   primary-model call more per modify run.

   The request is free text. When the user asks for something that is not a
   web app, the BESSER modeling agent adds a ``Target:`` line of its own to the
   instructions it sends (under "Assistant's notes" when the original request
   is attached):

   .. code-block:: text

      Target: Windows 11 desktop app (not a web app).

   The selection call reads it as part of the request. The line is optional:
   the modeling agent omits it for a web app or a backend and when the
   instructions already name the target, and an oversized specification falls
   back to the original request without it.

   When no deterministic generator fits, nothing is written before the agent
   starts: its rules ask for the standard project file of the stack the user
   named. Otherwise the Phase-1 output is validated, so any pre-existing issue
   is handed to Phase 2 as context rather than discovered later.

**Optional: plan the architecture.**
   When the request sets ``planArchitecture`` (opt-in per project, off by
   default), the run plans the app's architecture before any code is written by
   the LLM, and hands it to the editor at once as a Component diagram. The run
   does not wait for an answer. See
   :ref:`spec-driven-planned-architecture`.

**Phase 2 — LLM customization loop.**
   The main agent loop. The LLM works through a constrained
   :doc:`tool surface <tools>` — reading and writing files, querying the domain
   model, invoking further generators, and tracking its own work through a
   ``task_list`` checklist — making surgical, scoped changes on top of the
   scaffold. Before the loop starts, a cheap *planning* call analyses the gap
   between the scaffold and the request and produces the task list; when it
   judges the scaffold already sufficient, Phase 2 is skipped entirely (a
   create run only; a modify run always runs it), and the run record says the
   run finished, not that a limit stopped it. The planner labels each task
   as a change, or as removing the scaffold or switching its framework; the
   latter two are dropped, since the scaffold's stack is fixed. In a modify run
   that turns the app into something else ("rewrite the frontend in Vue"), the
   replaced part's stack is not fixed: the planner and the agent are told to
   build that part in the named stack, to delete the old part once the new one
   works, and to leave every other part as it is. A run with no scaffold gets
   the same single call with its own instructions: the target, the stack the
   user named, the model and the requirements, planned as a few steps in build
   order (six at most are asked for). Each step names the requirements it delivers,
   and once the agent has closed it, it counts as confirmed when the judge finds all
   of them in the source. A step the agent left open or recorded as blocked is
   reported as such, and steps that name the same requirement are not confirmed by it. When
   that call gives no usable list, the checklist is one general item that asks
   for the whole project. Only the
   planner's own empty list skips Phase 2: a list emptied by dropped tasks
   runs Phase 2 from the request. A class diagram too large for the planner's
   prompt is shortened to one line per class, with its attributes and methods, and
   the enumerations, associations and rules; the prompt says what was left out.
   The planner is sent the user's verbatim
   request as the request, and the modeling agent's "Assistant's notes" in a
   separate block labelled as context that is not the user's words and adds no
   task the request does not name (the requirements ledger reads the request
   the same way). In a modify run, the requirements the previous run delivered
   are listed as delivered, not as work (see
   :ref:`requirements of a modify run <spec-driven-modify-requirements>`).
   It is also told what is being built, from the routing
   answer: for a web app, that people use it through screens and that the
   harness already adds the item that builds a missing frontend. An HTTP path the request names (``GET
   /stats``, "a /health/live endpoint") that the FastAPI scaffold does not
   serve becomes a checklist item. Routes are read from the source: method
   decorators and ``add_api_route``, under their router prefixes, the
   ``include_router`` chain and a mounted sub-application, plus FastAPI's own
   ``/docs``, ``/redoc`` and ``/openapi.json`` unless the app turns them off.
   A scaffold serving
   ``/statistics`` never counts as covering ``/stats``; the item closes only
   once the route exists.

   A ``web_app`` target (an app, web app, UI, website, dashboard or portal
   with no other platform named) gets a frontend even without a GUI model:
   the FastAPI scaffold, plus a frontend the LLM writes in Phase 2: React and
   Vite when the user names no stack and the project has no frontend. A named
   stack is named in the checklist item instead, by its frontend framework
   (Vue, Angular, Svelte, Next.js ...) or, when it has none (Laravel, plain
   HTML), as the user named it; a repository no BESSER generator wrote keeps
   the frontend it has. A
   ``backend`` target (API or backend only) stays backend-only. When no target
   was decided, the models decide, never the request's wording: a GUI model
   (or a frontend in the scaffold) means a frontend. A Django scaffold has
   templates only with a GUI model; without one the item asks for Django
   templates, views and urls instead of a React app, and the CRUD rule leaves
   out its single-page-app bullets and wires each page to a view and a URL
   pattern (a view that saves the POSTed form, a delete view, a pattern for
   ``/``) instead of API calls and a client router. A frontend run also puts "build
   the frontend" on the checklist, and Phase 3 reports a blocker if the output
   ends with no frontend files. With no GUI model, the item names the classes that have
   backend routes, says that a narrower UI scope in the request wins, and
   closes only once a routed app with at least one entity screen exists: a component named
   for a class, or a generic one whose entity metadata names it (a file that only links to
   a class's route is no screen). Pages in files those checks do not read (Vue or Svelte
   components, ERB, Blade, Razor or JSP templates) close it too, and on a stack that may
   draw its pages in code it is reported as not confirmed, never as a blocker. Phase 3 checks every closed item that has a check again
   on the tree the run ends with. A new project with both a class model and an agent model
   gets a checklist item to connect them (with a GUI model, only when a
   screen uses the agent or the run targets the agent; the generated web app
   includes the agent only when a screen uses it, as in the editor's own web
   app generation, and otherwise reports ``agent left out:`` as a warning): the agent's intents about the
   model's records must read and write them, not answer with canned text.
   The item also keeps Phase 2 from being skipped, and the agent may drop it
   with a reason when it has nothing to do with the data. Phase 3 checks the
   same thing as a judged requirement (see :doc:`validation`), in any language
   and however the agent reaches the data. The
   system prompt adapts to the run: the rule that asks for a complete CRUD
   frontend applies only when the run has or needs a frontend, and a request
   that scopes the UI to the screens it names wins over its per-entity pages;
   the state-machine, object-model and OCL rules appear only when the run has
   those models (an OCL invariant or a method pre/postcondition; the rule
   numbers stay the same); SQLAlchemy, Pydantic, React and the like are named
   only for a project on BESSER's own stack, and the same rules are worded for
   any language otherwise; the styling rule is left out of a target with no
   screens; a backend no generator built gets the rule that names its target,
   like a command-line tool or a mobile app; the rule against adding a
   ``README.md`` applies only when packaging writes one; an idiom block
   appears only for a routed stack no generator builds (a generated scaffold
   is the convention); and when shell
   tools are on and a FastAPI backend is present it gains a runtime
   verification runbook (see :ref:`spec-driven-shell-tools`). For a scaffold
   from the FastAPI backend generator, the endpoint manifest in the system
   prompt states what create, update and get-by-id return. When the workspace
   holds the generated typed client (``src/api/generated/client.ts``, from the
   web app generator), the section leads with it instead: where it is, that
   frontend code calls the backend only through it (``apiRequest`` for a route
   the agent adds; the write tools refuse to edit the generated client), and its
   functions per class, read from the
   ``api_contract.json`` it was rendered from and capped at 4,000 characters,
   then its ``apiSystem`` functions for the contract's system routes. Only the
   served routes the client does not cover are then listed as raw
   routes, for ``test_api`` and the runbook. The inventory lists each
   TypeScript file's exported functions, constants, classes, interfaces, types
   and enumerations (up to ten, interfaces and types last), and the fields of
   its ``...Props`` and ``...Options`` interfaces, so a generated component is
   configured rather than read whole. It opens with what the generated code
   already does, read from the generated files, so that neither the planner
   nor the agent sets out to add or to check it: the model's invariants that
   the generated request schemas check on create, bulk create and update
   (named only while the validator in ``pydantic_classes.py`` is the one the
   model as it is now gives), and that the generated forms, tables and method
   buttons show the message of a request the backend refuses
   (``errorText.ts``), with a reminder that this message is all the user
   reads. A scaffold with neither says nothing. For a backend that loads
   ``extensions.py`` it then says, still before the list of files, where a
   rule on records belongs: in a listener there, which every route runs, not
   in the routers (see :doc:`../generators/backend`). It leaves that out for an
   app whose routers still write a link only with a bulk statement, which runs
   no listener (made with BESSER 9.0.3 or older). A planned task that
   names one of those invariants is kept and annotated as already enforced,
   like a task for an enumeration, an attribute or a relationship the model
   already has. The relationship
   mutation coverage block is left out only when the requirements ledger is
   known to be empty and the model has no constraint. The shell is
   one session for the whole run: every command starts in the workspace
   root (or its ``working_dir``), exported variables carry over between
   commands, and on Linux, where the run has a
   sandbox, a server started in one command answers requests in the next,
   until the run ends.

   On Anthropic the Phase 2 system prompt is sent as two cached blocks, split
   at ``## Variable context`` (``llm_client.SYSTEM_CACHE_SPLIT``). The first
   holds the role, the plan and the rules and depends only on the run
   configuration, so web-app runs of one configuration read it from each
   other's cache (a target or stack no generator builds is named in the rules, so
   that block is shared only between runs for the same one); everything per project or per request (models, data contract,
   design system, idioms, inventory, routes, requirements, the request) comes
   after the marker. A Phase 2 request then uses all four cache breakpoints
   the API allows (tools, the stable block, the end of the system prompt, the
   rolling message marker), so no other one can be added. Other providers get
   the prompt as one string.

**Phase 3 — validation and bounded auto-fix.**
   The workspace is snapshotted, then swept by a set of static validators.
   Findings are classified by the kind of evidence: a **blocker** is an observed
   failure or a requirement the judge found missing or partial; a check that
   reached no conclusion (a citation not located, a guessed request the app
   refused, a check that did not run) is *not confirmed*, listed for the user and
   never a blocker. Blockers drive a
   bounded repair loop of (LLM fix turns → re-validate) rounds, each round up
   to 40 executed tool calls. Phase 2 leaves Phase 3 a quarter of the run's
   time, spend and (with auto-fix on) tool calls (see :doc:`runs`), so a model
   that never ends its turn still has its output checked and repaired. Each round is steered to the files its blockers name
   and their neighbours (a blocker that names no file leaves the round open),
   and no tool is forced. A round that edits is kept only if it retires a
   blocker it faced (a runtime failure counts by the route it tests, not by its
   message), adds no observed failure except ones a failure it fixed had
   hidden, leaves no more blockers by the same measure, does not stop an app
   that started from starting, removes no entity the probe measured before,
   and leaves no more entities or actions failing at runtime; otherwise the
   tree from before it is restored. A restored round that had made progress
   gets one more round from that tree, told what broke; otherwise the loop ends.
   A round that edits nothing continues the loop only if the evidence or
   dependencies it changed pass the same check, or once after every write it
   tried was refused. Every kept tree is re-snapshotted as the next round's rollback
   target; the pre-Phase-3 tree is the first snapshot, so a failed repair can
   never cost you the Phase 2 work.
   Non-blocker findings are recorded but never burn fix turns.
   See :doc:`validation` for the full list of checks, the severity model, and
   how to turn the repair half on or off.

The whole run streams progress over Server-Sent Events, so the editor shows the
phase timeline, the LLM's tool calls, a live cost/runtime meter, and the
streamed text as it happens. The stream reports five coarse phases:
``select``, ``generate``, ``gap``, ``customize``, and ``validate``. Within
``validate``, which can run for many minutes, each step is named as it starts
(the check round, starting the backend, judging the requirements and how many,
each fix attempt and how many blockers it faces), and the card shows how long
the current step has been running. The event schema is documented in :doc:`api`.

A run, end to end
-----------------

Suppose your project contains a class diagram with ``Book``, ``Author``, and
``Member`` (and their associations), and you ask:

   *"Generate a FastAPI backend for this model with JWT authentication and a
   Dockerfile."*

The run unfolds like this:

#. **select / generate** — the :doc:`FastAPI (Backend) generator
   <../generators/backend>` runs and produces a model-faithful baseline:
   SQLAlchemy models for ``Book`` / ``Author`` / ``Member``, Pydantic schemas,
   and a router per resource.
#. **gap** — the planner notes the request needs two things the template
   doesn't provide: JWT auth and a Dockerfile.
#. **customize** — the LLM adds them on top of the scaffold, e.g.::

      main_api.py             # slim app — now wires the auth router in
      database.py             # engine / session / get_db
      database_update.py      # keeps the records when the model changes
      sql_alchemy.py          # Book, Author, Member — from your diagram
      pydantic_classes.py
      bal_stdlib.py
      routers/
      ├── book.py             # CRUD, now behind auth
      ├── author.py
      └── member.py
      auth.py                 # NEW — JWT issue/verify, password hashing
      deps.py                 # NEW — get_current_user dependency
      Dockerfile              # NEW
      requirements.txt        # + python-jose, + passlib

#. **validate** — Phase 3 sweeps the result. Say the LLM referenced
   ``SECRET_KEY`` in ``deps.py`` without importing it: ``ruff`` reports
   ``F821``, which is a blocker, and the fix loop repairs it before the ZIP is
   handed back.

The domain classes come from your diagram — the model stays the source of
truth; only the auth and container scaffolding are LLM-authored. The ``done``
event carries a three-way authorship split over the final tree (untouched
generator output / generator output the LLM modified / LLM-authored), so you
can see exactly how much of the app each side carried.

How a run stays on the rails
----------------------------

An agent loop fails in characteristic ways — it fills its context, it edits the
same file forever, it declares victory with work outstanding, it gets cut off
mid-write. Phase 2 carries a specific guard for each. They matter when you are
reading a trace and wondering why a run did what it did.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Guard
     - Behaviour
   * - Batched tool calls
     - Up to four tool calls from one turn execute in parallel, *except* that
       calls writing to the same path are grouped and run sequentially in the
       order the model emitted them — otherwise two edits to one file in one
       turn would both read the pre-turn content and the second would clobber
       the first.
   * - Context compaction
     - Above ``BESSER_LLM_COMPACT_THRESHOLD`` estimated tokens (default
       80,000) everything but the most recent turns (about 30% of the
       threshold, in tokens) is replaced by a summary: a model recap, a
       tool-call histogram, the lists of files written and read, the project's
       files (dependency and build directories left out) and the open
       checklist items and blockers. The cut never lands between a tool call
       and its result, and the kept turns lose their thinking blocks (see
       :doc:`models`). A compaction that would not shrink the history (the
       kept turns alone fill the budget) is skipped with a warning. For models
       with a known small context window the threshold is lowered to that
       window minus a reserve for the reply (the run's output-token ceiling,
       at least 16,000 tokens), so a small model compacts instead of
       overflowing; a hosted model with a known large window gets 80% of
       that difference, capped at ``BESSER_LLM_MAX_COMPACT_THRESHOLD``. A
       provider catalog's window only ever lowers the threshold. When
       history eviction is on (``BESSER_LLM_HISTORY_EVICTION``, on by
       default except on Anthropic's API, see :doc:`configuration`), stale
       file bodies and old check results are stubbed in batches from the
       20th loop call, and every stale one at the threshold, before any of
       this.
   * - Context-window fit
     - On a known served window every gap-analysis, customization, repair,
       requirement-extraction and requirements-judge request is checked before
       it is sent (the judge's code digest is also sized to the window, see
       :doc:`validation`): the system prompt, tool schemas
       and history (measured as compaction measures them, plus 12 tokens of
       framing per message block), the reply and a margin of 5% (at least
       1,024 tokens) must fit. The reply's ``max_tokens`` is lowered to what
       is left. On a known served window the reply is reserved half of what
       the prefix leaves, at most 12,000 tokens plus the 5% margin of the
       input beside it, and the history the rest; the reply grows to its
       requested ``max_tokens`` only with the room past a history of twice that
       request, so a larger window never leaves a smaller history (a 128k
       window at usual prompt sizes reserves the whole request). Before its first request, a customization
       prompt whose whole domain model would leave too little room for history
       carries the model recap and ``read_model`` instead (see :doc:`tools`).
       Where the served window leaves under 40,000 tokens for history beside
       the whole customization prompt and the reply reserve (a 60,000-token
       window; qwen4's 100,000 only past a ~44k-token prompt, a 128k window
       past ~55k; a lower
       ``BESSER_LLM_COMPACT_THRESHOLD`` does not count), the prompt also recaps its file inventory to
       directories and file names (files the checklist or the issues name keep
       their symbols) and its backend routes to counts per path group, and
       cuts the relationship write catalog to the request shapes, each only
       where that is shorter; ``search_in_files`` and ``list_files`` show the
       rest. Every other window gets short lists too: file names per directory with the
       property lists of components, routes per path group with their file and mount, and, in
       place of the relationship write catalog, how to list the write routes a rule must
       cover. A route whose mount the code does not show for sure stays listed by its path,
       and the catalog stays while that is a write route.
       When less than 4,096 tokens would remain
       for the reply, the request is not sent. Customization then stops with
       the ``context_window`` stop reason, naming the window, the size of the
       instructions and tool definitions, and what to change (a model with a
       larger window, a smaller diagram or request); a repair attempt ends the
       same way. A history that can shrink gets the one recovery inference
       first. A request the provider refuses as too long gets the same one
       recovery; refused again, or with no history to shrink, customization
       stops with ``context_window`` too, not as a provider error; a repair attempt
       refused that way ends the repair with the same sentence ("the provider refused the
       request as longer than the model's context window ..."), not as a provider
       failure. In repair that recovery, and any compaction, keeps the
       attempt's instructions, findings, edit scope and toolchain commands,
       and replaces the pasted file bodies and workspace listings with
       references the model can re-read. When even the newest exchange holds
       more than the rejected request could, the recovery summarizes it too.
       An unknown window keeps the configured ``max_tokens``. A model that refuses
       a request because it allows fewer output tokens is asked again once with the
       limit its refusal names, and every later request of the run keeps to it.
   * - Truncation recovery
     - When a response is cut off at the output-token limit, the partial turn
       is discarded rather than executed — nothing lands half-written on disk —
       and the model is told to emit a smaller turn. At most four such
       recoveries per run; after that the run stops with a resumable
       ``output_limit`` (its own stop reason, not a provider error) rather
       than burning the cost cap. The budget is a
       per-run total that does NOT reset after a clean turn, so it is sized
       against the whole turn budget, not against a single bad patch.
   * - Per-file modify loop
     - Three consecutive ``modify_file`` or ``replace_file_lines`` calls on
       the same path that were all refused inject a reminder naming the
       refusal (a text that did not match, or an edit the syntax guard
       rejected) and how to recover, never to rewrite the file from memory.
       Successful edits do not count; it fires once per path. A
       ``read_file`` of that same file does not break the streak; any other
       tool, or a read of another file, does.
   * - Tool call written as text
     - A reply that ends the turn with a tool call written into its text
       (``<invoke name="...">`` markup) instead of a real call is sent back:
       the call did not run, and the model is asked to send it as a tool call.
       Three times per run, in Phase 2, the fix cycle and the Phase 3 fix loop;
       after that such a reply ends the turn like any text. The markup is not
       parsed into a call (the recorded samples are malformed), it never
       reaches the streamed run text, and each resend is a ``text_tool_call``
       event in the run log. The resend spends no checklist nudge and runs no
       ``validate_app``.
   * - Checklist gate
     - The run does not finish while ``task_list`` items are open: an
       ``end_turn`` with open items is sent back with the list, twice — four
       times when an open item carries a machine check. Some items are verified
       before they are accepted (the "build the frontend" item checks that
       frontend files exist). Ending the turn also runs ``validate_app``;
       every blocker it reports is sent back to the model with the open items,
       and Phase 2 hands off to validation only when the model ends its turn
       again with the same blockers on an unchanged tree. While an open
       machine-checked item has nudges left, such a repeat spends one of them
       instead; a blocker report that changed costs none. The harness closes an item itself when its check
       passes, and refuses ``done`` while the check fails. A model action's check
       only shows its handler is no longer a stub, so that item counts as verified
       only once a passing ``test_api`` scenario on the final source called its
       route; otherwise it is listed as implemented, not tested. The model closes
       an item without a check with ``task_list(done=[...])``, without
       quoting code. An edit to a file the item names never closes it. Work
       the model cannot finish is recorded with ``blocked``; such an item is
       not done, so it holds the gate like an open one, and the report lists it
       as not done. When open or blocked items remain once the nudges are spent,
       Phase 2 hands off to validation rather than finishing, so the run is never
       ``completed`` with them, unless every file a blocked item without a check
       names was written and one of them was deleted after the block: that item is
       then done, closed by no check, and the report lists it on its own line with
       the agent's reason for blocking it. An edit after the block does not close it
       (another item's work may write the same file). An item the user did not ask for is closed
       honestly with ``task_list(drop=[{id, reason}])`` rather
       than marked done. In Phase 3 only an item whose check fails is a
       blocker; an item nothing closed is listed in the run report as not
       confirmed, and so, in one line with their count and ids, are the items
       closed with no check and no evidence. An item the agent closed on source
       its own ``validate_app`` or ``test_api`` had just passed, or that such a
       check passed after it closed, is verified and not in that line, unless
       the agent edited the source afterwards and no check passed again.
       The items the model added itself with ``add`` get a line of their own,
       apart from the planned changes.
   * - Per-write diagnostics
     - Every file the model writes is parsed immediately — ``ast`` plus
       pyflakes' undefined-name checks for Python, a structural scanner for
       TS/TSX/JS/JSX, and the respective parser for JSON, YAML and TOML — and
       any finding comes back in the same tool result, while the file is still
       in context. An edit that would turn a file the harness can parse into
       one it cannot is refused outright and never reaches disk, in those same
       languages. Data-contract violations ride along the same way. A
       cross-file finding (a router reading a field its create schema lacks, a
       form field the request schema refuses) comes back on a write to a file
       it names, and otherwise once per content of those files, with the other
       files under ``in_other_files``; it is not repeated on unrelated writes.
       Toggle with ``BESSER_LLM_PER_WRITE_DIAGNOSTICS`` (default on).
   * - Checkpointing
     - A checkpoint is written to ``.besser_checkpoint.json`` in the workspace
       after every tool-use turn and again when Phase 3 starts and as its
       repair progresses. It is deleted only when Phase 2 ended cleanly,
       Phase 3 was not interrupted and no blocker or not-confirmed finding
       remains, sources nothing compiled aside (a resume cannot install a
       compiler). A run cut short by an error, a cap, or
       a cancellation, or one that ends with open findings, therefore leaves
       one behind for :ref:`resume <spec-driven-durable-runs>`, which refuses to
       resume against a project whose fingerprint has changed and seeds the
       already-spent cost so a crash-and-resume cycle cannot double the bill.
       It also carries the loop's stall, nudge and truncation counters and the
       blocker sets a repair reached (schema 3; a schema 2 checkpoint still
       loads, with fresh counters), so a resume does not start fresh allowances.
       Because the file's *absence* is what marks a clean finish, a write that
       fails would otherwise be indistinguishable from one: such a run is not
       resumable, and an ``error`` record naming the reason is appended to the
       trace so a post-mortem can tell the two apart.
       Toggle with ``BESSER_LLM_ENABLE_CHECKPOINTING`` (default on).
   * - Tracing
     - Every run start and end, phase transition, turn, tool call, cost
       update, checkpoint write (or the ``error`` of a failed one), target
       decision (a ``target`` record with ``kind`` null and the description
       ``target undecided`` when the routing calls gave none), snapshot, rollback, regeneration and validation finding is
       appended to ``.besser_trace.jsonl`` in the workspace (events
       ``run_start``, ``phase_enter`` / ``phase_exit``, ``turn_start`` /
       ``turn_end``, ``tool_call``, ``cost_update``, ``llm_call``, ``compaction``, ``eviction``,
       ``checkpoint``, ``error``, ``target``, ``snapshot``, ``rollback``, ``regeneration``,
       ``validation_issue``, ``requirement_cited``, ``prompt_prefix``, ``run_end``). ``run_start`` holds the start of
       the user's own request, not the modeling agent's notes. The Phase 2
       ``phase_enter`` holds the ``compact_threshold`` the run's model
       resolved to, and its ``prompt_prefix`` what the fixed prefix every
       Phase 2 call resends is made of: characters per system prompt section
       (``sections``: rules, models, inventory, endpoint manifest,
       requirements, ...) and per tool schema (``tools``), their totals,
       ``recap_model``, ``recap_sections`` (inventory and routes recapped) and
       the estimated ``prefix_tokens``. Every Phase 2
       turn, the closing reply included, and every Phase 3 fix turn
       (``phase: "phase3_fix"``) writes a ``turn_start`` and a ``cost_update``
       with the cumulative token counters (and ``reasoning_chars`` and
       ``reasoning_api_calls`` once a reply carried reasoning text, see
       :doc:`runs`); its ``turn_end`` names the
       ``model`` that served the turn's call (the provider's name for it when
       it sent one), its ``stop_reason``, the provider's ``finish_reason``
       (OpenAI-compatible routes) and its ``seconds``, recovery and a fallback
       switch included. Each paid call outside those loops
       writes one ``llm_call`` with its ``purpose`` (``routing``,
       ``routing_target``, ``model_deltas`` (a modify run's model sync; a
       modify run writes it and its ``routing`` record before its
       ``run_start``, with the run's id), ``gap_analysis``, ``requirements_extraction``,
       ``requirements_judge``, ``requirements_rejudge``), ``outcome``, the
       calls, tokens, reasoning counters and ``cost_usd`` it added, and for a judge the verdict
       count per status, how many "implemented" citations the check verified
       (``citations``) and why each other failed (``failures``, by requirement
       id), and for a modify run's gap analysis the ids of the requirements handed
       over as delivered by the previous run (``delivered_requirements``). Each
       also names ``model`` (and ``planning_model``, which gap analysis and the
       judge try first). In a run with a second model (:ref:`spec-driven-two-models`)
       ``model`` is the one that answered, ``asked`` lists the models asked when
       it was more than one, and ``second_model_failed`` says why the first did
       a step of the second. A ``compaction`` record (the history's
       estimated ``tokens_before`` and ``tokens_after``) or an ``eviction``
       record (how many stale file bodies were ``stubbed``, the ``reason``:
       ``superseded`` for a batch, ``threshold`` at the compaction
       threshold, and the ``tokens_before`` and ``tokens_after``) names the ``turn``
       whose request carried the rewritten history, so the cache miss that
       turn pays is expected; compactions are also counted in the checkpoint
       and the recipe (``compactions``). A ``tool_call`` record holds its
       ``batch_index``, its place among the calls the model sent in that turn
       (parallel calls are logged as each finishes), the input and a
       ``result`` excerpt (its length and the first 500
       characters), with credential-shaped values redacted before the cut;
       each input value is cut at 500 characters, and the untruncated input
       of every write tool goes to ``.besser_tool_inputs.jsonl``. A
       ``generator_output`` record holds each generator call's files (SHA-256,
       traced line ranges), a ``requirements`` record the requirements ledger,
       and the run, phase and turn records carry the client's cumulative token
       counters (``usage``). The run's trace (:ref:`spec-driven-run-trace`) is
       built from this log, so with tracing off it has no turns. It
       is best-effort — a failed
       trace write never fails a run. Toggle with
       ``BESSER_LLM_ENABLE_TRACING`` (default on).
   * - Secret redaction
     - Credential-shaped values are stripped at both boundaries where output
       leaves the process: every SSE frame is redacted before it is sent, and
       the workspace is swept before the artifact is packaged — a populated
       ``.env`` is deleted outright, a template ``.env.example`` is kept. The
       run's own API key is also matched literally, so it is redacted from
       every frame and from the packaged workspace whatever its format. The
       count of findings is recorded in the run's recipe.

       In source files only the secret itself is replaced, inside its quotes,
       so the file still parses. Provider tokens are recognised by the
       prefix-anchored rules of `gitleaks <https://github.com/gitleaks/gitleaks>`_
       (MIT), vendored as ``besser/utilities/data/gitleaks_rules.toml``
       (``ghp_``/``github_pat_``, ``AKIA``/``ASIA``, ``sk_live_``, ``AIza``,
       Slack webhooks, ``glpat-``, ``hf_``, ``npm_``, ``SG.``, PEM private
       keys, JWTs and more). Rules that match on a variable name or on
       entropy alone are left out: a false hit would rewrite working code.
       A private key is redacted even when it is cut before its ``END``
       line. A database URL's password is redacted unless the host is local
       (a single label such as ``db`` or ``localhost``, ``*.localhost``,
       ``*.local``, ``host.docker.internal``, or a loopback or private
       address), since the generated ``docker-compose.yml`` sets the same
       password on the database. Code that builds the URL
       (``{settings.db_password}``, ``%s``, ``$DB_PASSWORD``) is left alone.
       Symbolic links, FIFOs and other special files in the workspace are
       skipped, never opened.

       The rules live in one module, ``besser.utilities.secret_redaction``,
       which the trace (above), the shared OpenAI chat client's error logs
       (``besser.llm.openai_chat``) and the editor
       backend's generator-config logs use as well. A log line masks a local
       host's database password too: only the generated app needs it.
   * - Artifact exclusion
     - The download ZIP leaves out the same runtime and build artifacts as the
       GitHub push: ``*.log``, ``*.db``, ``*.db-journal``, ``*.sqlite`` /
       ``*.sqlite3``, ``*.zip`` and ``*.pyc`` files, plus dependency and build
       directories such as ``node_modules`` and ``target``, and the run's own
       ``.besser_*`` bookkeeping except the files a later run carries forward
       (the recipe, the attribution and generator-output records). ``bin`` and
       ``obj`` beside a ``.csproj``, ``.fsproj`` or ``.vbproj`` are build output too.
   * - Source in a build folder
     - ``dist``, ``build``, ``target`` and MSBuild's ``bin`` and ``obj`` are left out
       for what a build writes there, not for their name: ``internal/build/version.go``
       is source. Such a file is kept when a write tool or a heredoc (``cat > file <<EOF``)
       wrote it, or when it came with the imported repository or the previous app;
       ``.besser_project_files.json`` in the workspace records which ones. So is a file
       with the suffix of a recorded one that is gone, in the same folder, for a
       repository that tracks its ``dist`` and whose build renames the bundles. The
       download, the push, the seed of an edit, the recipe's ``output_files`` and the line
       attribution agree on it, and secrets, databases and dependencies in such a folder
       stay out as anywhere else. The agent's file list, search and inventory show there
       only what a run wrote: a repository can track a whole build (``target/classes``),
       which would fill the prompt. It can still list or read such a folder by name. Source that gets there another way (a command moves
       or prints it, a script writes it) is not told from a build's output and is left
       out.
   * - Files built for the user
     - The agent is told to copy a finished file the user asked for into
       ``deliverables/``, an ordinary folder, delivered with its archives (a
       ``.zip`` is left out elsewhere). A file it leaves in ``dist``,
       ``build`` or ``target`` is delivered only when the app's own code opens
       it there, as a download route does: a string literal of a source file
       that also names a build folder ends in the file's name. Comments, URLs, package imports, shell, build and
       ``scripts/`` files, Docker, compose and CI files do not count, nor do the
       pages, scripts, images and fonts a web build writes. Such a file is then
       in the download, the recipe's ``output_files``, the GitHub push (also when
       ``.gitignore`` names its folder) and the seed of a later edit. It stays
       out, and is reported (``not delivered:``, see :doc:`validation`), when it
       is absent, over 250 MB in all, or private: a database, an ``.env`` file or
       a key by name or content, the same inside a zip, an archive that is
       damaged, nested, of another format or longer to check than 24 MB of text.
       That check covers ``deliverables/`` too. A built file only
       a README names stays out; the report mentions it in one line among the
       findings that block nothing, unless a delivered file has the same contents. The push warns of any file over GitHub's
       100 MB and of a file in ``deliverables/`` the app's ``.gitignore`` excludes:
       both are left out, and a version the repository holds stays. A key store outside these folders is delivered as
       before: without it the user could not sign an update.
   * - Link-free workspace access
     - The workspace is written by model-authored code, so a symbolic link in
       it could point at a file outside the run. The download ZIP, the seed
       copied for a ``modify`` run and the tree pushed to GitHub keep only
       regular files and real directories; symbolic links, devices, sockets
       and FIFOs are dropped, never read through. The harness itself never
       follows a link or special file in the workspace either: not when it
       walks or copies the tree (prompt sections, the Phase 3 snapshot, the
       probes' scratch copies), and not when it opens or writes a named file
       (the recipe, checkpoint and trace, the ``BESSER_GENERATION.md``
       provenance file, or a generated source file).

Between Phase 2 and Phase 3, the Python files the LLM wrote whole in a create
run are passed through ``ruff format --isolated``, which changes layout only,
so Phase 3 validates the layout that ships; a file it only edited, generator
files and the files of a modify run keep their own layout. A formatter that
could not run is reported under *Not confirmed*. The download's
``BESSER_GENERATION.md`` gains a *This run* section: what was built, the base
generator and the verification counts (confirmed by running the app's API, found
in the code but not run, not confirmed, checked and not met, and test workflows that ran and
failed), a *Not verified* line when a whole
class of checks left no evidence, with up to eight lines each for what was
checked and not met (a rule missing in the code, cited code that does not do it), what ran and
failed (a test workflow the agent wrote) or not confirmed (a check that could not run, a
requirement whose citation was not located), and how many more there are. A list
of more than five lines puts findings of one kind on one line ("5 create
operations could not be tested automatically, because each needs an existing
record first: ..."). These items, the run card's verification report and the
first issue named in an incomplete notice are one plain sentence per finding
(``validation/user_wording.py``): a validator's message is written for the
agent, with the request it sent, the file and line to edit and what to call
next, so it stays in the agent's prompt, the trace and the recipe's
``validation_issues``. A finding with no sentence of its own reads as a generic
one, never as the agent's text. A request that states no business rule adds a *Not
confirmed* line saying so, and an implemented requirement that was only found in
the source is counted as found in the code, never as confirmed; a confirmed one
names the call that exercised it. No check opens
the screens, so only a call to the running app's API confirms anything. It leaves out the request itself, because the file
also goes into GitHub pushes, and shows model-written values as code, never as
links or markup.

Every output says how to run it. When the output has no README at its root,
packaging writes one from the files delivered: for a FastAPI backend beside a
Vite frontend, the Dockerfiles, nginx config, compose file and README of the scaffold repair
(the frontend image serves the build with nginx, which forwards the paths of the Vite config's
``server.proxy`` to the backend, so an app that calls its API on its own address works once
deployed; the screen check of :doc:`validation` serves the build the same way);
for an app started by one compose file, ``docker compose up --build`` in its
folder and the ports it publishes; for a FastAPI backend on its own, the virtual
environment, ``pip install -r requirements.txt``, the start command of its entry
file and the address of its API documentation. Nothing is written for other
shapes, such as a backend beside a frontend of another framework, or an entry
file Python cannot import by name. The README BESSER writes ends with an HTML
comment line saying so: a later run rewrites that README to match its output (a
modify run that adds a frontend gets the two-service README) and removes it when
no shape fits any more. Its heading follows the project's name, unless it was
edited after the previous run wrote it. A README without that line is the user's
and is never touched. One the agent rewrites during a run is the agent's: if it kept the
line, BESSER removes the line and leaves the rest, in that run and in later ones. The *This run* section then points to the README.

Every ``BESSER_LLM_*`` switch named above is collected in
:doc:`configuration`.
