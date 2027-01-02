Configuration reference
=======================

Everything the Spec-Driven Agent reads from the environment. All of it is
optional — the agent runs without any of it, minus the keyless tiers. These
variables are read by the :doc:`web editor backend <../web_editor_backend>`
and by ``besser/spec_driven_agent/``; the live values of the caps and feature
flags are reported by ``GET /besser_api/spec-driven/config``, which is what a
client should read rather than hardcoding the figures below.

Each variable is declared once, with its type, default and description: the
agent's own (models, keyless tiers, provider calls, context budgets, shell
sessions) on ``AgentSettings`` in ``besser/spec_driven_agent/settings.py``,
and the backend's (the caps, run lifecycle and feature flags, the demo token,
telemetry and incidents) on ``BackendSettings`` in
``besser/utilities/web_modeling_editor/backend/settings.py`` (see
:ref:`the backend's environment variables <web-editor-backend-env>`). Values
the agent keeps in module constants (the context budgets, history eviction, the output-token
ceilings, the SDK timeout, the rolling cache) are read when the module is
imported; a malformed number there, or an unknown ``BESSER_LLM_EFFORT``, fails
the import with an error naming the variable. The others are read at each use; a shell-session number that is not
an integer logs a warning and uses its default. A backend number that does not
parse, or is not positive, falls back to its default, and a backend flag is on
only for ``1``, ``true``, ``yes`` or ``on`` (any other value, empty included,
turns it off). The agent's own switches each name the values they accept below.

Models
------

- ``BESSER_MODEL_CATALOG`` -- Path to the deployment's model catalog, a JSON
  file merged over the public default: the providers and models the key dialog
  offers, gateway endpoints (such as ``pia``) and gateway rates. Set it on the
  backend, the Spec-Driven worker and the modeling agent, with the same file
  mounted in each. Read once at startup; a missing or malformed file stops the
  service. See :doc:`models`.
- ``ANTHROPIC_BASE_URL``, ``OPENAI_BASE_URL``, ``MISTRAL_BASE_URL``,
  ``NEBIUS_BASE_URL`` -- Endpoint of that provider's client when the request
  carries no ``base_url``, read when the client is built. On the backend they
  redirect every bring-your-own-key run of that provider, so leave them unset
  unless that is the intent; the keyless tiers and the catalog's gateways set
  their own endpoint and ignore them.
- ``ANTHROPIC_API_KEY`` (or ``ANTHROPIC_AUTH_TOKEN``), ``OPENAI_API_KEY``,
  ``MISTRAL_API_KEY``, ``NEBIUS_API_KEY`` -- The key a :doc:`Python library run
  <usage>` uses when it passes none. The web backend never reads them for a
  run: it requires the key in the request, and builds the run's client with
  ``create_llm_client(..., env_key_fallback=False)``, so a run that reaches the
  worker without a key fails with ``INVALID_KEY`` instead of using the server's.

Keyless tiers
-------------

The free tier is what makes the agent usable without an API key. It is off
unless configured, in which case the editor offers it as the default and the
config endpoint reports ``free_tier.available``. See :doc:`models`.

- ``BESSER_FREE_LLM_BASE_URL`` / ``BESSER_FREE_LLM_MODEL`` / ``BESSER_FREE_LLM_TOKEN``
  -- The keyless free tier's primary endpoint. Both the URL and the model must
  be set for the tier to be offered.
- ``BESSER_FREE_LLM_ALT_MODELS`` -- Comma-separated extra model ids served by
  that *same* endpoint and token. They are offered as alternative free choices
  and used as the first step of the fallback chain.
- ``BESSER_FREE_LLM_SECONDARY_BASE_URL`` / ``BESSER_FREE_LLM_SECONDARY_MODELS`` /
  ``BESSER_FREE_LLM_SECONDARY_TOKEN`` -- A second cloud endpoint with its own
  token (e.g. a Mistral deployment) and a comma-separated list of its models.
  They are offered as free choices and tried after the alt models, before the
  last-resort endpoint.
- ``BESSER_FREE_LLM_FALLBACK_BASE_URL`` / ``BESSER_FREE_LLM_FALLBACK_MODEL`` /
  ``BESSER_FREE_LLM_FALLBACK_TOKEN`` -- A second,
  independently credentialed endpoint used as the last resort in the fallback
  chain. A run moves along the chain when its endpoint is unavailable, out of
  quota or credits, or rejects the server's token (an expired
  ``BESSER_FREE_LLM_TOKEN``); a rejected token skips the alternative models
  on the same endpoint, which share it. A refusal of one model while the
  token is accepted (a model outside the plan, or a free period that ended)
  moves to the next model on the same endpoint. A user's own key has no fallback: a
  rejected key fails the run with ``INVALID_KEY``.
- ``BESSER_SPONSORED_LLM_BASE_URL`` / ``BESSER_SPONSORED_LLM_TOKEN`` /
  ``BESSER_SPONSORED_LLM_MODEL`` -- An additional server-funded keyless tier,
  served through an OpenAI-compatible endpoint. The URL and token are
  required; the model is the default, and a request may name another model
  from that endpoint's catalog in ``llm_model``. With neither a default nor a
  request model the run is refused. Its only fallback is the free tier's
  ``BESSER_FREE_LLM_FALLBACK_*`` endpoint. The repository import's AI reading
  (``/spec-driven/import-github-run``) uses this tier only when all three are
  set.
- ``BESSER_DEMO_TOKEN`` -- Shared secret authorising the ``sponsored`` tier.
  A request for that tier must carry the same value in ``demo_token`` or the
  server answers 403; the web editor sends it for tabs opened through a
  ``?demo=<token>`` link. The check **fails closed**: leaving this unset
  refuses every sponsored run, so the tier cannot be left open by a
  half-finished configuration. Because the tier spends the deployment's own
  credits, pair it with a hard spend cap on the provider account — that limit
  holds even if the link is shared further than intended.
- ``BESSER_PUBLIC_RUN_ID_SECRET`` -- Key of the public id that a run's
  download, GitHub push and run trace name it by instead of its run id (see
  :ref:`spec-driven-run-access`). Set the same value on the backend and the
  worker, and keep it: a changed key gives a run a new public id, so a resume
  or a push after the change names it differently. Unset, a fixed key is used;
  the public id still cannot be turned back into the run id, since the run id
  is random.
- ``BESSER_PILOT_LLM_MODEL`` -- Keyless model that sessions opened with a
  research-study link start on. It must be one of the free-tier models the
  server offers, or it is ignored; unset, those sessions get the ordinary
  default. The study-mode variables (``BESSER_TELEMETRY_ENABLED``,
  ``BESSER_TELEMETRY_DIR``, ``BESSER_TELEMETRY_ADMIN_TOKEN``) are listed in
  :doc:`../web_editor_backend`.
- ``BESSER_LLM_PLANNING_MODEL`` -- Override the small model used for the
  planning calls (a new run's generator selection, gap analysis, requirement
  extraction and judging, a modify run's model sync), on every provider, the free tier included. Set it to ``primary`` (any
  case) to plan on the main model instead — necessary behind a gateway that
  does not serve the cheap sibling. Read at each call. Without it, the model
  catalog's ``"planning": true`` model of the provider is used, else the
  built-in one (see :doc:`models`).
- ``BESSER_LLM_EFFORT`` (unset) -- How much effort the run's own model puts into
  its replies: ``low``, ``medium``, ``high``, ``xhigh`` or ``max``. Less effort
  means fewer output tokens, and possibly weaker code or more repairs. Unset,
  nothing is sent and each model works at its own default. One value holds for
  the whole run; calls on the planning model and on a second model keep their
  default. :ref:`This table <spec-driven-effort>` lists which model takes which
  value. Any other value stops the backend or the command at the start, with an error that
  names the allowed ones.
- ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL`` (**off**) -- Permit a request to carry
  its own OpenAI-compatible ``base_url``. Having the server open a
  user-supplied URL is an SSRF surface, so this is meant for local or
  single-tenant deployments. The local ``docker-compose.yml`` turns it on so
  the editor's Local (e.g. Ollama) provider works; it stays off in code and in
  ``docker-compose.prod.yml``. For a backend started without Docker, set
  ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL=true`` yourself. A gateway from the model
  catalog (``BESSER_MODEL_CATALOG``) does not need it: its endpoint is the
  operator's, not the request's.

Caps and limits
---------------

See :doc:`runs` for how the caps are enforced.

- ``BESSER_LLM_MAX_COST_USD_HARD_CAP`` (5.0), ``BESSER_LLM_MAX_RUNTIME_SECONDS_HARD_CAP``
  (2400), ``BESSER_LLM_MAX_TURNS_HARD_CAP`` (150) -- Server-side ceilings a
  client request can never exceed.
- ``BESSER_LLM_DEFAULT_MAX_COST_USD`` (5.0), ``BESSER_LLM_DEFAULT_MAX_RUNTIME_SECONDS``
  (2400), ``BESSER_LLM_DEFAULT_MAX_TURNS`` (120) -- Defaults when the request
  omits a cap. Each is clamped to its hard cap.
- ``BESSER_LLM_MAX_CONCURRENT_RUNS`` (10) -- Runs in flight before new requests
  get a ``429``. Starting or resuming a run that is already in flight answers
  ``409``.
- ``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` (2) -- Runs one client may have
  in flight, on every tier (your own key included); one more start or resume
  gets a ``429``. A client is an IPv4 address or an IPv6 ``/64``. **Off unless**
  ``BESSER_TRUSTED_PROXIES`` is set: behind a proxy the backend does not know,
  every user arrives from the proxy's address, and a cap on that address would
  turn the whole site away.
- ``BESSER_TRUSTED_PROXIES`` (unset) -- Comma-separated IP addresses or CIDR
  networks of the reverse proxies in front of the backend, as the backend sees
  their connections (for a container, usually the Docker bridge gateway, not
  the host's own address). For a request from one of them, the client is the
  rightmost ``X-Forwarded-For`` entry that is not a trusted proxy; a request from
  any other address is counted by that address, and its ``X-Forwarded-For`` is
  ignored. A connection with no peer address (a Unix socket) is not counted,
  and a warning is logged. One entry that is not an address trusts none (a warning is logged)
  and leaves the per-client cap off. uvicorn applies its own forwarded-header
  rule first (``FORWARDED_ALLOW_IPS``, default ``127.0.0.1``): a request it has
  already rewritten counts by the address it found.
- ``BESSER_RUN_ACCESS_MODE`` (``log``) -- What a request does on a run-scoped
  route when its ``X-BESSER-Principal`` is missing or is not the run's (see
  :ref:`spec-driven-run-ownership`): ``log`` serves it and logs and counts the
  mismatch; ``enforce`` answers ``404``, as for an unknown run, and refuses a
  run start without a principal with ``401``. Any other value is ``log``. Set
  the same value on the backend and the worker. ``log`` is for the rollout and
  goes once every client sends a principal.
- ``BESSER_LLM_CALL_TIMEOUT_SECONDS`` (300) -- Per-request SDK timeout, so a
  stalled provider call cannot hang a turn indefinitely. Inside a run a call
  gets the run's time left when that is less (see :doc:`runs`).
- ``BESSER_LLM_ROUTE_MEMORY_SECONDS`` (1800) -- How long later runs in the
  same process skip a fallback-chain model that failed (see
  :ref:`memory across runs <spec-driven-route-memory>`): a spent quota is skipped until the reset
  time the provider names, else for this long (also when a ``Retry-After``
  header asks for longer); a model that timed out at the gateway or was
  unknown (400, 403, 404) twice within this time is skipped for this long.
  ``0`` turns the memory off; a value that is not a whole number logs a
  warning and gives the default. Read per call.
- ``BESSER_LLM_WATCHDOG_GRACE_SECONDS`` (120) -- Extra time allowed on top of
  the request's ``max_runtime_seconds`` before the runner-level watchdog
  force-cancels a run. A backstop: LLM calls and commands already end by the
  cap; the grace covers writing the result after it, which takes seconds.

Feature flags
-------------

- ``BESSER_LLM_ENABLE_SHELL_TOOLS`` (**off**) -- Give the LLM
  ``run_command``. Arbitrary shell next to server
  secrets is an RCE and secret-exfiltration surface, so this stays off on any
  service that holds them. In production only the isolated
  ``besser-wme-smartgen`` worker sets it, in its own ``environment:`` block,
  never through the shared ``.env`` (see :doc:`production_deployment`); a
  local or on-prem install -- one machine, one tenant -- is exactly where to
  turn it on, and it is what lets the agent run its own tests and builds. It
  also gates Phase 3's ``pip install --dry-run`` dependency check. There is no
  request field for it: it is read from the environment at start-up, and the
  config endpoint reports the resulting value as ``features.shell_tools_enabled``
  so a deploy can be verified from outside the process. Read
  :ref:`spec-driven-shell-tools` before enabling it. On Linux every command
  runs in the run's bubblewrap sandbox; on Windows and macOS, or with
  ``BESSER_LLM_SHELL_SANDBOX=off``, commands run unconfined as the backend user.
- ``BESSER_LLM_SHELL_SANDBOX`` (**auto**) -- ``auto`` confines shell commands
  and the checks that execute generated code wherever the platform provides
  bubblewrap; when the sandbox cannot start, commands are refused and checks are
  reported as unverified. ``off`` runs them
  unconfined; use it only on a single-tenant Linux host whose kernel forbids
  unprivileged user namespaces. Any other value logs a warning and means
  ``auto``.
- ``BESSER_LLM_SHELL_RUNBOOK`` (**on**) -- With shell tools enabled, add the
  boot-and-verify procedure and its ``.besser_probe.py`` helper to the prompt.
  ``0``, ``false`` or ``no`` keeps the shell without the procedure.
- ``BESSER_LLM_SHELL_SESSION_IDLE_SECONDS`` (**900**) -- Close a run's shell
  session after this many seconds without a command; its processes stop and
  the next command starts a new session. ``0`` never closes it early; it
  still ends with the run.
- ``BESSER_LLM_SHELL_SESSION_MAX`` (**10**) -- Live shell sessions per worker
  process. Past the cap a command runs in a one-off sandbox, so what it
  starts in the background stops when it returns; ``0`` gives every command
  its own sandbox. See :ref:`spec-driven-shell-tools`.
- ``BESSER_LLM_SHELL_NETWORK`` (**auto**) -- The network of a run's shell
  session and of the installs the harness runs itself (frontend install, an
  edit run's backend install, the pip dependency check). ``private``: a network namespace per session through ``pasta``
  (passt), with outbound access only, so ``localhost`` is the run's own and
  the worker's ports and other runs are unreachable; when ``pasta`` or
  ``/dev/net/tun`` is missing, every command and install is refused. ``shared``: the
  worker's own network namespace. ``auto``: ``private`` when a start-up
  selftest passes, otherwise ``shared`` with one logged warning. Any other
  value logs a warning and means ``auto``.
  ``docker-compose.prod.yml`` sets ``private`` (see :doc:`production_deployment`).
- ``BESSER_LLM_ENABLE_TOOLCHAIN_VALIDATION`` (**off**) -- Run ``tsc`` /
  ``cargo`` / ``kotlinc`` / ``javac`` in Phase 3. Costly on non-Python stacks. The cheap
  in-process checks (syntax, Dockerfile references, contracts, ``ruff``) run
  regardless; the ``pip install --dry-run`` dependency check is gated on
  ``BESSER_LLM_ENABLE_SHELL_TOOLS`` instead. See :doc:`validation`.
- ``BESSER_LLM_SCREEN_CHECK`` (**on**) -- After a frontend's build has passed,
  create records through its API, open its screens in a headless browser, submit
  their create forms and warn about screens that throw, show nothing or get a 5xx
  from the backend, records no screen shows, create forms the backend refuses and
  lists that do not show a saved record. :doc:`validation` lists which forms are
  tried, which are reported as ``not checked:`` and which are left alone. It is a
  blocker only when no data request of any screen reaches the backend
  (``screen api route:``) or every screen crashes (``screen crash:``). Needs a
  Chromium-family browser and Node.js 22; without them the check reports that
  it did not run. ``0``, ``false`` or ``no`` turns it off.
- ``BESSER_LLM_ENABLE_AUTO_FIX`` (on) -- Let Phase 3 spend LLM turns repairing
  blocker-severity findings. Phase 2 then leaves a quarter of the tool-call
  budget to that repair (see :doc:`runs`).
- ``BESSER_LLM_ENABLE_IMPORT_SMOKE_CHECK`` (on) -- Let Phase 3 execute the
  generated backend: import the ORM module in a subprocess and run
  SQLAlchemy's ``configure_mappers()``, boot the app in isolation for the
  create-request probes, and replay ``test_api`` workflows. This is the only
  check that catches a ``relationship()`` pointing at nothing, which passes
  every static check and then fails every database request. The generated
  code runs in the bubblewrap sandbox with no network, a stripped environment
  and a timeout. On Linux, when the sandbox cannot start, the check is skipped
  and reported as unverified, unless ``BESSER_LLM_SHELL_SANDBOX=off``; on
  Windows and macOS, which have no such sandbox, it runs unsandboxed and a
  warning is logged. It is kept separate from
  ``BESSER_LLM_ENABLE_SHELL_TOOLS`` so hosted deployments keep it. Set it to ``0`` (or ``false``) to turn it off;
  a generated FastAPI backend is then reported as ``runtime unverified``
  rather than as passing. See :doc:`validation`.
- ``BESSER_LLM_ENABLE_REQUIREMENTS_LEDGER`` (on) -- Turn the user's verbatim
  request into a numbered list of atomic requirements once per run (only
  behaviour the request states; a vague request yields few or none), show that
  list to Phase 2, and have every Phase 3 pass judge each requirement against
  the generated code (a pass whose execution checks found a defect, such as
  an app that does not start or a create that fails, skips the judgment
  until it is fixed; a create the probe could not verify, such as one
  refused by a login, does not). A
  requirement the code does not implement becomes a
  ``requirement:`` blocker for the auto-fix loop, and every verdict is written
  to the recipe. It costs extra calls to the planning model: one to extract
  the list, and one for each Phase 3 pass on which the application source
  the judge reads (or the request) changed, plus at most one focused
  re-judgment of unverified citations per revision; an edit to a README, a
  dependency pin or a test reuses the last judgment, and a verified
  requirement is not judged again while every file its citation names is
  byte-identical; an edit to a cited file re-judges it, but an edit elsewhere
  that stops the cited code from running (for example ``main.py`` no longer
  including the cited router) does not. A judge that returns
  nothing is not asked again for the same source, and after failing on two
  revisions not again in that run. Set it to ``0`` (or ``false``) to
  turn it off; coverage of the request is then reported as
  ``validation unverified`` instead of being checked.
- ``BESSER_LLM_ENABLE_TRACING`` (on) -- Append the run's phases, turns, tool
  calls and findings to ``.besser_trace.jsonl`` in the workspace.
- ``BESSER_LLM_ENABLE_CHECKPOINTING`` (on, required for resume) -- Write
  ``.besser_checkpoint.json`` after every tool-use turn.
- ``BESSER_LLM_PER_WRITE_DIAGNOSTICS`` (on) -- Parse every file the LLM writes
  immediately and feed findings back in the same tool result.
- ``BESSER_LLM_INLINE_SCAFFOLD`` (**off**; ``1`` or ``true`` enables it) -- Inline
  the small Phase-1 scaffold files into the Phase-2 prompt to save the first
  ``read_file`` turns. Off by default: the inlined copy never changes during
  the run, so once the model has edited a file the copy is stale and quoting
  from it makes ``modify_file`` miss. With it off, file text reaches the model
  only through ``read_file`` (always current; several reads batch in one turn).
- ``BESSER_LLM_ROLLING_CACHE`` (**on** while unset; set, it is on only for
  exactly ``1``, so ``0`` or any other value disables it) -- Add a
  rolling prompt-cache breakpoint on the growing conversation, so the prior
  prefix is served from cache instead of re-billed each turn. Anthropic path
  only. On the OpenAI-compatible path the provider caches a repeated prefix
  on its own, best effort: a gateway may route a turn to a server without
  it. Requests to OpenAI's own API also carry a ``prompt_cache_key`` unique
  to the run, which keeps its turns on the same cache; other endpoints get
  none, since a strict gateway may refuse an unknown field.

Context and token budgets
-------------------------

- ``BESSER_LLM_COMPACT_THRESHOLD`` (``80000``) -- Estimated-token threshold at
  which the Phase 2 conversation is compacted, for models whose context
  window is unknown. Models in the built-in table of hosted frontier models
  get an adaptive threshold derived from their window instead: 80% of what
  is left of the window after a reserve for the reply (the run's
  output-token ceiling, at least 16,000). A window from the model catalogs
  of the free and sponsored tiers only lowers the threshold (a small served
  window), never raises it. Setting this variable also caps the adaptive
  value, so lowering it to cut cost applies to every model, not only unknown
  ones. Floored at 8,000. ``docker-compose.prod.yml`` carries it commented out:
  set on the generation worker it caps every model that worker runs, a user's
  own key included. The resolved value is the ``compact_threshold`` of the run
  log's Phase 2 ``phase_enter`` record.
- ``BESSER_LLM_MAX_COMPACT_THRESHOLD`` (``200000``) -- Ceiling on the adaptive
  threshold for models with a known window, so a million-token model does
  not send prompts of that size every turn. A blank value is 200000. Models
  measured to serve a smaller window than they advertise (self-hosted
  ``qwen3``, ``qwen4``, ``devstral``, ``mistral-small``, ``mistral-7b`` tags) are
  clamped to that window minus the reserve, below both values regardless. A
  vendor's own id of the same family (``devstral-latest``,
  ``mistral-small-latest``, ``devstral-small-2507``, ``Qwen/...``) is not.
- ``TIKTOKEN_CACHE_DIR`` -- Where ``tiktoken`` keeps the ``cl100k_base`` file
  the compaction threshold counts tokens with. The Docker images fetch it at
  build time into ``/opt/tiktoken-cache``. Elsewhere it is downloaded on first
  use with no timeout, so on a host without internet access pre-fetch it
  (``python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"`` with
  the variable set); without it tokens are estimated as characters/4, which
  compacts earlier than needed, and a warning is logged.
- ``BESSER_LLM_HISTORY_EVICTION`` (**auto**: on except on Anthropic's API;
  ``0``, ``false`` or ``no`` turns it off, ``auto`` keeps the default, any
  other value, a blank one included, turns it on for every provider) --
  Replace stale file bodies and old check results in older messages by stubs
  that say how to get them again, so they are not sent again on every turn.
  Each batch of stubs makes the provider re-read the rest of the prompt
  uncached, so it pays only on runs long enough to earn that back, and the
  batches start at loop call 20. On Anthropic a rewrite costs 1.25 times the
  input price and also drops every thinking block of the history, so the
  default leaves it off there.
  Stale is a ``read_file`` result whose lines a later read shows again or
  whose file a later ``write_file`` or ``delete_file`` replaced; a read of a
  file edited since, once eight turns old; an applied edit's body once eight
  turns old, or as soon as a later whole-file read or ``write_file`` of that
  file supersedes it; and a ``run_command``, ``search_in_files``,
  ``list_files``, ``test_api`` or ``validate_app`` result once two newer
  results of the same tool follow. The newest read of lines of a file not
  edited since is kept however old, so the model can still quote it and
  edit with its ``read_id``, and so is a failing check the model must still
  act on: the newest result of a ``test_api`` scenario, of a command or of
  ``validate_app`` that failed. Stubs are applied in batches: nothing until
  the stale file bodies are a third of the history (and at least 20,000
  characters), then all stale bodies and old check results at once; check
  results alone never start a batch (replayed, that doubled the rewrites and
  lowered the saving). At the compaction threshold every stale body outside
  the last turns is stubbed, however young and whatever the call count,
  before a summary is tried; the newest read of a file not edited since is
  still kept. A file whose last whole copy was stubbed must be read again
  before ``write_file`` may rewrite it. Each eviction is an ``eviction``
  record in the run log.
- ``BESSER_LLM_HISTORY_EVICTION_AFTER_CALLS`` (``20``) -- Loop calls a run
  makes before eviction batches may start; ``0`` lets them start at once. A
  run shorter than this ends before a batch's rewrite pays back. The
  compaction-threshold eviction is not gated.
- ``BESSER_LLM_FROM_SCRATCH_MAX_TOKENS`` (``32768``) -- Output-token ceiling
  for from-scratch generation (no Phase-1 scaffold to build on). Raising it
  costs nothing unless the extra output is actually produced; the truncation
  guard in :doc:`how_it_works` is what keeps a cut-off turn from landing
  half-written.
- ``BESSER_LLM_MODIFY_MAX_TOKENS`` (defaults to the from-scratch value) --
  The same ceiling for modify and fix runs, which routinely rewrite a whole
  existing file in one turn.

Both ceilings apply to the main model's turns. A planning-model call keeps to
the planning model's own output ceiling (16384 by default), since a cheaper
sibling such as ``gpt-4o-mini`` rejects a larger request. If a modify run's
model-sync call still fails, the run goes on without it, and the reason is
logged as a warning and recorded as a code in the trace's ``run_start`` event
(``model_sync_error``) and in the recipe (``model_sync_error_code``, with a fixed
sentence in ``model_sync_error``): ``quota_exhausted``, ``rate_limited``,
``key_refused``, ``model_not_found``, ``request_rejected``, ``provider_error`` or
``failed``. The provider's own error text goes only to the server log. An
endpoint that refuses a forced tool (a 400 on ``tool_choice``, such as one that
allows only ``"auto"``) is asked once more with ``tool_choice`` ``auto``.

Model sync changes the class diagram as the newest message implies, before Phase 2, so
the regenerated files and the pushed ``buml/`` folder carry the change and the agent
does not write its generated code by hand. Its answer has six lists, applied in this
order: ``new_enumerations`` (each with all its literals), ``new_classes`` (with their
attributes), ``new_attributes`` of existing classes, ``new_literals`` of existing
enumerations, ``new_associations`` (binary associations between classes of the model
or of the answer) and ``optionality_changes`` (an existing attribute made optional or
required). An attribute takes a primitive type or an enumeration of the model or of the
answer, and the flags ``optional`` (a record may lack it) and ``derived`` (the server
computes it: the generated Create schema leaves it out and the column gets a default,
while the code computing it is the agent's). An association end ``{class, name,
multiplicity, navigable}`` says that each object of ``class`` reaches the other end's
class through ``name``, ``multiplicity`` of them (``1``, ``0..1``, ``0..*``, ``1..*`` or
``n..m``); the association is named ``<Class>_<Class>`` as the editor names an unnamed
one, numbered when taken. Model sync never removes or renames an element and never
changes an attribute's type. What it cannot hold is left out, with a warning in the
server log: an attribute whose type is neither a primitive nor an enumeration (a class,
which is an association, ``list[str]``), or that names an attribute the class already
has (a type change or a rename), a flag that is no boolean, a new class or enumeration
whose name an existing type already has, ignoring case (the generated app names tables,
routes and files by the lower-cased name), an enumeration without literals or with one
refused or repeated (the whole enumeration), an association with an end of no class of
the model, a name the class reaching it already holds (an attribute, an end, ``id``, a
parent's or a child's), a key column ``<end>_id`` that is an attribute of that class, a
multiplicity that contradicts itself (``2..1``, ``0``), two ends of one name, no
navigable end, a mandatory end (minimum 1 or more) that is not navigable (the generated
Create schema gives it no field, so no create could set it), two mandatory ends, or a
mandatory end that closes a cycle of mandatory links through the model's associations, a
mandatory self link included (in both cases no record of the cycle could be created
first), and an
optionality change of no attribute of the class, of an identifier or that changes
nothing. Every name the model writes, for a class, an attribute, a literal or an
association end, must be an
ASCII identifier (``[A-Za-z_][A-Za-z0-9_]*``, so no ``/``, ``.``, quotes or spaces) of at
most 63 characters (PostgreSQL's limit on table and column names) that is neither a
Python keyword nor a TypeScript reserved word (``delete``, ``interface``, ...) and does
not start with ``__`` (``__tablename__``); any other name is left out before
regeneration, with a warning in the server log. The repository import's AI reading
applies the same rule to the model it proposes. The prompt lists each class with its
typed attributes (and their optional and derived flags), each enumeration with its
literals and each association with its ends, says what each list may hold, that every
name must be one the conversation uses, and that a concept the class diagram already
holds, as a class, an attribute or an enumeration, is not new. When regeneration ran,
Phase 2 is told, before the regenerated files, each element model sync added or changed
and that its generated code is already written, except in the edited files regeneration
kept as they were, where the agent applies the change. Every recipe says how it went, in
``model_sync``: ``status``
(``synced``, ``skipped``, ``empty``, ``failed`` or ``not_applicable``),
``reason`` (``from_scratch``, ``no_class_diagram``, ``client_unsupported``,
``no_new_elements`` (the answer proposed nothing), ``all_left_out`` (it proposed only
elements the run left out), ``no_answer``, ``llm_error`` or ``serialise_failed``;
``null`` when synced), ``added_enumerations``, ``added_classes``, ``added_attributes``
(``Class.attribute``), ``added_literals`` (``Enumeration.LITERAL``),
``added_associations`` (by name), ``changed_optionality`` (``Class.attribute:
optional`` or ``Class.attribute: required``), ``not_covered`` (what model sync never
changes: ``removals``, ``renames``, ``type_changes``,
``changes_to_existing_associations``, ``generalizations``, ``methods``,
``constraints``, ``derived_values``, ``gui`` and ``other_diagrams``) and, on
``llm_error``, the ``error_code`` above. When the answer proposed elements the run
left out, ``left_out`` lists each as ``{"element", "reason"}``.
``made_optional`` lists the attributes and association ends
the answer added to a class that exists without calling them optional, which the run made
optional because the records of the app have no value for them; the run's list of changes
names each. ``without_value`` lists those the user wants in every record.

A user who did not load an earlier run's synced model sends a diagram without what
that sync added, while the generator output stored with the app came from the synced
model. A modify run keeps in its model every enumeration, class, attribute (with its
flags), literal and association of that stored model which the request's diagram lacks
and which the user never had (the base run's ``user_model``), and the optionality an
earlier sync gave an attribute whose optionality the user did not change, so
regeneration does not delete or undo their generated code; the
recipe lists them in ``model_sync.kept_from_earlier_runs``, and the pushed ``buml/``
folder and the offered ``updatedModel`` carry them. An element of ``user_model`` that
the request lacks is the user's deletion and stays deleted, and nothing is kept when the
request's diagram holds an element of the synced model (the user loaded it, so what it
lacks the user removed or renamed). A failure and the elements added are also
a line of the *This run* section of ``BESSER_GENERATION.md``, and the elements a
synced run added are listed in the ``done`` event's ``modelChanges`` (see
:doc:`api`). The synced model itself is kept with the run's download: the
``done`` event's ``updatedModel`` says where to fetch it, so the editor can
offer it to a project that is not pushed to GitHub.

Every recipe also says, in ``model_drift``, what the delivered code has that the
run's class model (after model sync) lacks, so a regeneration from the model would
drop it. It compares the app's SQLAlchemy models (``sql_alchemy.py``: mapped
classes, their columns other than relationships, foreign keys, the surrogate ``id``
and the polymorphic discriminator, their relationships and foreign keys, the
nullability and defaults of their columns, and enumerations) with the class model:
``status`` (``found``, ``none``, ``not_checked`` or ``not_applicable``), on
``found`` and ``none`` the lists ``classes``, ``attributes``
(``Class.attribute``, a column named after an association end included: a value
where the model has a link), ``enumerations``, ``literals``
(``Enumeration.LITERAL``), ``associations`` (``Class.end``: a relationship or a
foreign key ``<end>_id`` naming no association end of the class) and
``optionality`` (``Class.attribute (optional)`` or ``(required)``: a column whose
nullability contradicts the attribute; a column default, or a field of the
``<Class>Create`` or association-class ``<Class>LinkCreate`` schema in
``pydantic_classes.py`` that is ``Optional`` or has a default, where the
attribute is required and has no default; a schema field required where the
attribute is optional; identifiers, derived attributes, server-stamped
``createdAt``/``updatedAt`` and, in the schemas, attributes with a default or
named like an association end of the class are not judged), and on the other two a ``reason``
(``no_sqlalchemy_models`` for another stack, ``failed``, ``no_class_diagram``).
Drift that was found is a warning in the server log and a line of the *This run*
section of ``BESSER_GENERATION.md``. It does not compare an association end's
multiplicity or navigability, a derived flag (no ORM column shows it) or anything
outside ``sql_alchemy.py`` but the schemas' optionality. The other direction is ``not_in_code`` (on
``found`` and ``none``): the ``classes``, ``attributes`` (``Class.attribute``) and
``associations`` (by name; one counts as in the code only through a relationship or
a foreign key) the class model still has and the code no longer has,
since model sync never removes or renames an element. Found, it is a server-log
warning and a *seen, not blocking* item of the verification report, in the
``done`` event and in ``BESSER_GENERATION.md``.

Storage and lifecycle
---------------------

- ``BESSER_LLM_RUN_STORE_PATH`` -- Path of the SQLite durable-run store
  (default: ``besser_spec_driven_runs.sqlite3`` in the system temp directory).
  Point it at a persistent volume so runs survive a container restart. One
  process at a time: a second process opening the same file fails at startup
  (``RunStoreLocked``, lock file ``<path>.lock``).
- ``BESSER_LLM_TIER_SWITCH_FILE`` -- The per-tier kill switch (default:
  ``besser_tiers_off`` in the run store's directory, so a deploy that sets
  ``BESSER_LLM_RUN_STORE_PATH`` needs no other change). The file is read at
  every run start and resume, never cached. No file: every tier is on. The
  file lists tier names separated by spaces, commas or new lines: ``free`` and
  ``sponsored`` refuse a run on that keyless tier with ``503``, detail
  ``{"code": "tier_disabled", "tier": "<tier>"}`` and a ``Retry-After``
  header, before a concurrency slot is taken; ``shell`` starts new runs with
  the shell tools off (a warning in the server log and in the run record's
  ``warnings``). A file that cannot be read, or holds any other word, switches
  all three off and logs an error. The switch only ever disables: it never
  turns on what ``BESSER_LLM_ENABLE_SHELL_TOOLS`` or the tier configuration
  leaves off. Runbook: :ref:`spec-driven-tier-kill-switch`.
- ``BESSER_LLM_RUN_WORKSPACE_ROOT`` -- Persistent parent directory for run
  workspaces and checkpoints (default: the OS temp directory).
- ``BESSER_LLM_RUN_EVIDENCE_RETENTION_DAYS`` (``30``) -- How long each run's
  full record stays in the ``runs/`` folder of ``BESSER_INCIDENT_LOG_DIR``, when
  that is set (see :ref:`spec-driven-run-evidence`); the hourly cleanup removes
  older files. ``0`` (or a negative value) keeps no record.
- ``BESSER_LLM_DOWNLOAD_TTL_SECONDS`` (10800, 3 hours) -- How long a finished
  run's workspace stays and its events stay replayable. A modify run and a push
  to GitHub read the workspace, and after it the run's ZIP download. The editor reads it as
  ``download_ttl_seconds`` from ``GET /spec-driven/config``. Once a packaged
  run has freed its concurrency slot, what it installed and built (the folders
  the download leaves out: ``node_modules``, virtual environments, ``dist``,
  ``build``, ``target``, ``.next``, ..., but for a file the app's code
  opens there and the project's own source) and its sandbox ``$HOME`` are removed,
  so what stays is the source tree and the run's own files, a few MB. This
  includes a run that kept its checkpoint: its checkpoint records the removal,
  and if it is resumed (``POST /spec-driven/resume``, which the editor does not
  call for a finished run) the worker logs a warning and the agent is told to
  install them again with ``run_command`` before validating. A run
  interrupted before packaging keeps them. The run's status record is kept for
  24 hours, as long as its workspace can be resumed, and longer when
  ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` is.
- ``BESSER_LLM_ARCHIVE_TTL_SECONDS`` (86400, 24 hours) -- How long the
  output stays downloadable (``archive_ttl_seconds`` in the config). The
  archive is small, so it outlives the workspace; it is never shorter than
  ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``. The hourly cleanup of BESSER temp folders,
  which removes what is older than 24 hours, keeps a finished run's folders for
  these two settings when they are longer; a failed or interrupted run's go after
  24 hours. Set both alike on the backend and the worker: each removes what its
  own values allow. To keep runs for weeks, raise this one and leave the
  workspace's: a modify run and a push both start from the ZIP.
- ``BESSER_LLM_CANCEL_ABANDONED_RUNS`` (on) and
  ``BESSER_LLM_DISCONNECTED_GRACE_SECONDS`` (``300``) -- How long a run with no
  subscribers keeps going before it is cooperatively cancelled through the
  checkpoint-aware path.
- ``BESSER_LLM_COST_EMITTER_INTERVAL_SECONDS`` (``2.0``) -- Cadence of the
  ``cost`` SSE tick.
- ``BESSER_INCIDENT_LOG_DIR`` (``/app/incidents``) -- Where provider-incident
  records (a failed endpoint, a fallback-chain switch) are written, with
  credentials redacted from their message, traceback and instructions. A blank
  value counts as unset. When it is set explicitly, its ``runs/`` folder also
  keeps every run's full record, which holds the start of each request, the
  files the agent wrote and what its tools returned
  (:ref:`spec-driven-run-evidence`); on a container it belongs on a persistent
  mount. When it is
  set explicitly, every run's trace is also copied to its ``traces/``
  folder; when it is unset, only the traces of research-study runs are kept,
  in ``BESSER_TELEMETRY_DIR``. Study mode is described alongside the
  telemetry endpoints in :doc:`../web_editor_backend`.

.. note::
   A run driven from Python rather than from the backend does not read most of
   these: ``LLMOrchestrator`` takes the flags as constructor arguments, and its
   own defaults differ from the web backend's. See
   :doc:`usage`.
