Providers and models
====================

A run needs an LLM. Which one serves it is decided per run, from the
``provider`` and ``llm_model`` fields of the request (see :doc:`api`).

Free tier, and Bring Your Own Key
---------------------------------

**Free tier (default, keyless).** When the deployment configures a free tier,
it is the **default**: the assistant runs on it with **no API-key prompt**, and
the user supplies **no key at all**. The server injects a hosted, open-weight
model on the request's behalf. The free tier is gated by
``free_tier_available()`` / ``free_tier_model()`` and configured through the
``BESSER_FREE_LLM_BASE_URL``, ``BESSER_FREE_LLM_MODEL``, and
``BESSER_FREE_LLM_TOKEN`` environment variables (see :doc:`configuration`); the
backend config endpoint reports it as
``free_tier: {available, model, models, pilot_model}``.

The user pays nothing for a free-tier run, and the run card says "No cost".
Internally, a free-tier model that draws on the deployment's provider credits
(for example ``moonshotai/Kimi-K3``) is priced at the gateway's published
rate, including its cached-input rate, so the per-run cost cap bounds it; a run that reaches the cap reports "Free tier
per-run usage limit reached". Models with an explicit free marker
(``:free`` / ``-free``) and a self-hosted fallback are priced at $0.

**Bring Your Own Key (BYOK, optional).** To target a commercial provider —
``anthropic``, ``openai``, ``mistral``, or ``nebius`` — for higher-fidelity
results, the
user supplies their **own API key**. The key:

- is sent only in the request body, never in the URL;
- is held as a Pydantic ``SecretStr`` so it never appears in logs or
  ``repr`` output;
- is read exactly once to construct the LLM client and is **never stored or
  persisted** server-side.

A request for the keyless tiers must not carry a key; one is silently discarded
rather than used. A request for a commercial provider without a key is rejected
with a provider-aware message.

The model catalog
-----------------

Which providers and models the editor's key dialog offers, the endpoint of a
gateway provider, and the rates a gateway bills are configuration, held in one
JSON file. BESSER ships a public default,
``besser/llm/data/model_catalog.json``. A deployment
points ``BESSER_MODEL_CATALOG`` at its own file, which is merged over the
default (see :doc:`configuration`). Adding, removing or repricing a model is an
edit to that file and a restart of the backend, the Spec-Driven worker and the
modeling agent; no code change or release.

A deployment's file names only what differs from the default:

.. code-block:: json

   {
     "providers": {
       "pia": {
         "label": "Company gateway",
         "hint": "Your personal gateway key (starts with sk-).",
         "key_prefix": "sk-",
         "base_url": "https://gateway.example.internal/v1",
         "models": [
           {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5", "default": true,
            "price": {"input": 2.2, "output": 11.0}},
           {"id": "gpt-6-luna", "label": "GPT-6 Luna — fast & cheap",
            "price": {"input": 0.1, "output": 0.5}}
         ]
       },
       "mistral": null
     },
     "route_prices": {
       "llm-proxy.example.org": {
         "moonshotai/kimi-k3": {"input": 3.0, "output": 15.0, "cache_read": 0.3}
       }
     }
   }

- ``providers.<id>`` replaces that provider's entry, ``null`` removes it, and a
  new id is added after the default ones. ``"replace": true`` at the top level
  drops the default catalog altogether. Keys starting with ``_`` are notes.
- A provider has a ``label``, optional ``hint`` and ``key_prefix`` for the key
  field, and its ``models``: an ``id``, a ``label``, an optional ``default``,
  an optional ``planning`` and an optional ``price``. The model marked ``"default": true`` is what a
  run uses when the request names no model ("Recommended default" in the key
  dialog, which preselects it for ``pia`` and ``local``); without one, the
  built-in default in the table below applies, and a gateway uses its first
  model. The model marked ``"planning": true`` serves the provider's planning
  calls (see `The planning model`_); without one, the built-in planning model
  applies (``claude-haiku-4-5``, ``gpt-6-luna``, ``mistral-small-latest``).
- ``base_url`` makes the provider a **gateway**: its runs go to that
  OpenAI-compatible endpoint, which the server resolves, so the browser never
  holds the host. A request for a gateway carries no ``base_url`` and is not
  subject to the custom-endpoint gate below. The public default has none, so
  the editor offers a gateway only where a deployment's catalog defines it.
- A model's optional ``request`` object sets how BESSER shapes requests to
  it, over the built-in rules in the table under `Model-specific request
  handling`_: ``forced_tool_choice`` (``false`` when ``tool_choice`` of type
  ``tool`` / ``any`` is rejected; the call is then sent as ``auto`` plus an
  instruction), ``thinking_can_be_disabled`` (``false`` when
  ``thinking: {"type": "disabled"}`` is rejected) and
  ``reasoning_effort_for_tools`` (the ``reasoning_effort`` an OpenAI model
  needs to accept function tools, e.g. ``"none"``). A new model with one of
  these quirks is then a catalog edit, not a release. A Claude model without an
  entry that refuses a forced tool, or thinking turned off, is asked the ``auto``
  way for the rest of the run:

  .. code-block:: json

     {"id": "claude-sonnet-6", "label": "Claude Sonnet 6",
      "request": {"forced_tool_choice": false, "thinking_can_be_disabled": false}}

- Prices are USD per 1M tokens (``input``, ``output``, optional
  ``cache_read`` and ``cache_write``; a missing cache rate bills at the input
  rate). A price on a gateway model applies on that gateway; ``route_prices``
  prices a gateway that is not a picker provider, such as the keyless tiers'
  endpoint. A price on a vendor model overrides the published list price.
- A Claude or GPT version with no rate (``claude-opus-5-6``) counts at the rate of the version before it in its
  family, and a warning in the log names both.
- Any other model with no rate counts against the cost cap at the ``gpt-4o``
  fallback rate, and a warning names it in the log. Add a row whenever a paid
  model joins ``BESSER_FREE_LLM_MODEL`` or ``BESSER_FREE_LLM_ALT_MODELS``: the
  fallback can be many times the real rate and stop a run early.
- An endpoint that reports no token usage, on a stream or on a plain call, is
  estimated from the size of the request and reply, with a warning in the
  log, so the cost cap still counts the call. The estimate has no cache
  information and errs high.

``GET /besser_api/spec-driven/config`` returns the catalog's providers and
models as ``providers`` (``id``, ``label``, ``hint``, ``key_prefix``,
``models``), without endpoints or rates. A broken catalog file stops the
backend at startup with a message naming the file and the field. Validation
is strict: a key not listed above (a typo such as ``base_ur1``), a value of the
wrong type (``"default": "true"``) or a ``base_url`` without a host is an
error, not ignored.

The fallback chain
------------------

The free tier has a **fallback chain**, so an upstream outage or an exhausted
daily quota doesn't end the run. It is ordered cloud-first:

#. any extra model on the *primary* endpoint, listed in
   ``BESSER_FREE_LLM_ALT_MODELS`` (these share the primary's base URL and
   token, and are metered separately by the upstream aggregator);
#. the models of the second cloud endpoint, listed in
   ``BESSER_FREE_LLM_SECONDARY_MODELS`` (its own base URL and token, in
   ``BESSER_FREE_LLM_SECONDARY_BASE_URL`` / ``_TOKEN``);
#. the self-hosted fallback endpoint (``BESSER_FREE_LLM_FALLBACK_BASE_URL`` /
   ``_MODEL`` / ``_TOKEN``) — a single shared box that serves one request at a
   time, so it is a genuine last resort rather than a peer.

When a model answers that the account's plan limit or prepaid balance is spent
(not a quota of that model), the rest of the run skips every other billed model
on the same base URL and token: they would answer the same. So it does when two
models on that base URL and token are refused with the same 429 in words the
client does not know as a quota, as long as the message neither names a model
nor says "model" (digits, such as a reset time, may differ). Models marked
``:free`` / ``-free`` are still tried.

The switch is sticky for the rest of the run and is surfaced to the client as a
``model_update`` SSE event, so the run card shows the model actually serving it
rather than the one the run started with. Only the server-configured tiers
(``free``, ``sponsored``) have a fallback chain; a BYOK run never switches
models behind your back. The ``sponsored`` tier's chain is the self-hosted
fallback endpoint alone, and a free-tier run that explicitly chose the
fallback model has no chain: its outage is reported, not switched away from.

.. _spec-driven-route-memory:

What one run learns of the chain, the next runs of the same server process
use. A model that answered with a spent quota is skipped until the reset time
its message names ("Your limit resets at 2026-12-10T17:10:31Z"), at most a
week, or for ``BESSER_LLM_ROUTE_MEMORY_SECONDS`` (30 minutes) when it names
none (a ``Retry-After`` header alone counts for at most that long); a spent plan of the account skips its billed models the same way. A
model whose call failed twice within that time with a gateway timeout status
(408, 504, 522, 524) or as an unknown model (a 400, 403 or 404 that says so;
a 503 worded "not available" is an outage that passes) is skipped for that long. Only a
real failure of a call marks a model; a skip does not renew a mark, and an
answer from the model clears it. A route is the model on one endpoint with
one token, so a user's own key is never skipped for the server's. The last
step of the chain is always asked, and so is a model a run is pinned to (it
has no chain). Each skip is a ``skipped_known_quota`` or
``skipped_known_unavailable`` entry in the recipe's ``model_hops``. Each
worker process keeps its own memory, and a restart clears it.

Because the switch is sticky, a brief failure does not trigger it: a connection
that fails within seconds (refused or reset) is retried on the same model with
the usual backoff (exponential from 0.5 s, spread by +/-20% so runs throttled
together do not retry together, and never above its cap; a server's
``Retry-After`` is honoured as sent, up to 30 s), and the chain moves on only when the model stays unavailable
through its retries. A 429 whose ``Retry-After`` asks for more than 60 s is
taken as a spent quota when the chain has a next step: no retry, the chain
moves on at once, and later runs skip the model for that long, at most
``BESSER_LLM_ROUTE_MEMORY_SECONDS`` (see
:ref:`memory across runs <spec-driven-route-memory>`). Without a chain (a
BYOK run, a pinned model) it is retried as before. A planning call on the cheaper model (see
`The planning model`_) never moves the chain: when it fails, the call is
repeated on the run's main model, which switches only if it fails itself.

Default models per provider
---------------------------

The model is chosen per run. If the request doesn't specify one, the
provider default is used: the model catalog's ``"default": true`` model when
it marks one, otherwise the built-in default. The public default catalog marks
one for ``anthropic``, ``openai`` and ``nebius``, so those are the defaults a
stock deployment uses:

.. list-table::
   :header-rows: 1
   :widths: 18 30 26 26

   * - Provider
     - Default model (catalog / built-in)
     - Planning model
     - Override field
   * - ``anthropic``
     - ``claude-sonnet-5-5`` / ``claude-sonnet-5``
     - ``claude-haiku-5-5``
     - ``llm_model``
   * - ``openai``
     - ``gpt-6-sol`` / ``gpt-4o``
     - ``gpt-6-luna``
     - ``llm_model``
   * - ``mistral``
     - ``mistral-large-latest`` (built-in; the catalog marks none)
     - ``mistral-small-latest``
     - ``llm_model``
   * - ``nebius``
     - ``Qwen/Qwen3-30B-A3B-Instruct-2507`` (both)
     - the main model
     - ``llm_model``
   * - ``pia`` / ``gateway``
     - the catalog's default for that gateway, else its first model
     - ``gpt-6-luna``, unless the model reads as open-weight (see below)
     - ``llm_model``
   * - ``free``
     - server-configured (``BESSER_FREE_LLM_MODEL``)
     - the main model
     - ``llm_model``, restricted to the server's allowlist
   * - ``sponsored``
     - server-configured (``BESSER_SPONSORED_LLM_MODEL``)
     - ``gpt-6-luna``, unless the model reads as open-weight
     - ``llm_model``

``GET /besser_api/spec-driven/config`` reports the resolved defaults of the
four BYOK providers as ``default_models``.

For the free tier, ``llm_model`` may only name a model the server has
configured — the primary, one of ``BESSER_FREE_LLM_ALT_MODELS``, one of
``BESSER_FREE_LLM_SECONDARY_MODELS``, or the fallback. Any other value pins the run to the primary.

``nebius`` is `Nebius Token Factory <https://tokenfactory.nebius.com/>`_
(formerly Nebius AI Studio), reached over its OpenAI-compatible Chat
Completions API. Its endpoint is **fixed server-side**
(``https://api.tokenfactory.nebius.com/v1/``, overridable only by the operator
through ``NEBIUS_BASE_URL``), so a Nebius run carries no ``base_url`` and is
not subject to the custom-endpoint gate that ``local`` runs are.
Because the whole customization loop is tool-driven, any ``llm_model`` chosen
here must support OpenAI-style function calling.

Model-specific request handling
-------------------------------

Any tool-capable model id can be passed as ``llm_model``. The models below need
a request shaped for them, which the client does automatically:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Model
     - Handling
   * - ``gpt-6-sol``, ``gpt-6-luna``
     - ``max_completion_tokens`` (``max_tokens`` is rejected), and
       ``reasoning_effort="none"`` whenever tools are sent: with reasoning on,
       ``/v1/chat/completions`` rejects function tools. Sent only to
       ``api.openai.com``; gateways get no ``reasoning_effort``.
   * - ``gpt-5.6-sol``, ``gpt-5.6-terra``, ``gpt-5.6-luna``
     - Same as GPT-6 sol / luna.
   * - ``gpt-6-astra``
     - **Not usable.** It accepts no ``reasoning_effort="none"`` and rejects
       tools with reasoning on, so it cannot run the tool loop on
       ``/v1/chat/completions``. A run on it fails with a message asking for a
       tool-capable model.
   * - ``claude-fable-5-1``, ``claude-fable-5-2``, ``claude-mythos-5-1``,
       ``claude-mythos-5-2``, ``claude-opus-5-5``, ``claude-sonnet-5-5``
     - A forced tool call (planning, gap analysis, requirements ledger) is sent as ``tool_choice: auto`` with an instruction
       naming the tool, plus ``strict: true`` when it is the only tool, and is
       asked again once if the reply skips the tool. ``thinking`` is never
       sent.
   * - ``claude-fable-5``, ``claude-mythos-5``
     - Forced tool calls keep ``tool_choice``, but without
       ``thinking: disabled``, which the model rejects.
   * - ``claude-opus-5``, ``claude-sonnet-5``, ``claude-haiku-5-5``, ``claude-haiku-4-5``, and the
       4.x models
     - Forced tool calls use ``tool_choice`` with thinking disabled.
   * - ``Qwen/Qwen3-30B-A3B-Instruct-2507`` (any id containing
       ``qwen3-30b-a3b-instruct-2507``)
     - ``temperature=0.7`` and ``top_p=0.8``, plus ``top_k=20`` and
       ``min_p=0`` in ``extra_body``: the values its
       ``generation_config.json`` publishes.
   * - ``qwen3-coder`` ids (the keyless tier, self-hosted Ollama)
     - ``temperature=0.7`` and ``top_p=0.8`` only; no ``extra_body``, since
       those endpoints are not verified to accept it.

.. _spec-driven-effort:

``BESSER_LLM_EFFORT`` (see :doc:`configuration`) is sent as
``output_config.effort`` to Claude, and as ``reasoning_effort`` to OpenAI's and
Mistral's own API:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Model
     - Values it takes
   * - Claude Fable 5, Mythos 5, Opus 4.7 and later, Sonnet 5 and Haiku 5.5, with their point releases
     - ``low`` to ``max``
   * - Claude Opus 4.6, Sonnet 4.6
     - ``low``, ``medium``, ``high``, ``max``
   * - Claude Opus 4.5
     - ``low``, ``medium``, ``high``
   * - ``gpt-5.2``
     - ``low``, ``medium``, ``high``, ``xhigh``
   * - ``gpt-5.1``
     - ``low``, ``medium``, ``high``
   * - ``mistral-large-4``, ``mistral-large-latest``
     - ``low``, ``medium``, ``high``
   * - ``mistral-medium-3-5``, ``mistral-small-2603``, and their ``-latest`` ids
     - ``high``
   * - Every other model, and every gateway or self-hosted endpoint
     - none

OpenAI's models from ``gpt-5.4`` on take no effort together with function tools
on ``/v1/chat/completions``. A run whose model cannot take the value sends none
and says so once.

On an OpenAI-compatible route, a model that refuses a ``tool_choice`` naming a
tool (a 400 or 422 whose message names ``tool_choice``: GLM, DeepSeek in
thinking mode, and on the free tier's gateway Muse Spark 1.3) gets that forced
call again as ``tool_choice: auto`` with the same instruction, asked once more
if the reply skips the tool, and every later forced call of the run on that
model goes the same way. A warning in the log names the model. Before, the
refusal left the run without its checklist, its requirements ledger or its
generator choice. A model that also refuses the tools still fails the run with
the message asking for a tool-capable model.

Rows match a lowercased substring of the model id, longest marker first.
Every ``gpt-5`` or later model (and ``o1`` / ``o3`` / ``o4``) gets
``max_completion_tokens`` instead of ``max_tokens``, not only the ids listed.
No sampling parameters (``temperature``, ``top_p``, ``top_k``) are sent to any
other model, Anthropic and OpenAI ones included.

Claude models from Fable 5.1, Opus 5.5, Sonnet 5.5 and Haiku 5.5 on bind each
thinking block to the conversation that produced it, and reject a replayed
block whose earlier messages or system prompt changed. The agent therefore
drops every thinking block from the history it sends whenever it rewrites that
history: at a context compaction, at a history eviction, and when a run is
resumed (the resumed prompt is rebuilt from the workspace). Text and tool
calls are kept.

A reply that a provider safety classifier stops (Anthropic's
``stop_reason: "refusal"``, OpenAI's ``finish_reason: "content_filter"``) ends
the run with that reason and its category rather than an opaque provider
error.

Every model above has a price, so ``max_cost_usd`` counts its real spend.
Prices come first from the gateway rates in the model catalog (the default
holds Command Code's), then from a rate the catalog sets on a vendor model,
then from a vendored copy of litellm's published price table.
A route to a paid vendor API (Anthropic, the official OpenAI endpoint,
Mistral, Nebius) is always billed: the name-based open-weight test that prices
self-hosted models at zero is skipped there. A route the server pays a gateway
for (the ``free`` and ``sponsored`` tiers' cloud endpoints and a catalog
gateway such as ``pia``) prices a model at zero only when its id carries an
explicit ``:free`` / ``-free`` marker: a tagless family name such as
``devstral`` there is a billed call, not a local checkout. Only a custom or
local base URL (and the free tier's self-hosted fallback) keeps the name-based
test. The usage's ``pricing`` records which of the three it was priced for as
``route_kind`` (``vendor``, ``server_paid_gateway`` or ``self_hosted``). A paid
model id found in no table is billed at the ``gpt-4o`` rate, a deliberately
middle-tier fallback. After a fallback-chain switch, tokens from then on are
billed at the fallback model's rate; spend so far is kept.

A call that waited out the provider timeout, or that a gateway answered with a
timeout status (408, 504, 522, 524) after waiting, is not retried at length: when the
tier has a fallback chain the run switches to the next model at once, and
without one it is retried twice before the run fails. A connection that fails
within seconds gets the normal retries.

A request the provider refuses as longer than the model's context window (an
HTTP 400, 413 or 422, or an error sent inside a stream) is a context overflow,
which the run recovers from once by shrinking its history (see
:doc:`how_it_works`). It is recognised by its words wherever they sit: in a
JSON error, in a text body, or in an upstream error that a gateway wrapped in
its own, for example ``context_length_exceeded``, "prompt is too long",
"maximum context length" or "exceeds the available context size". Any other
refusal is not retried, and an outage or rate limit that uses the same words
is not an overflow.

On an OpenAI-compatible route other than a vendor's own API (the ``free``
tier, the ``sponsored`` tier unless it points at ``api.openai.com``, a catalog
gateway such as ``pia``, a self-hosted server) every call is
read as a stream, also those whose reply is not shown as it is written: the
Phase 3 repair turns, the planning calls and the forced tool calls. The reply
is assembled into the same text, tool calls and usage as before. A proxy such
as Cloudflare answers 524 when no byte reaches it for about 125 s, so a reply
that a slow or self-hosted model needs minutes to write could not arrive as
one plain response; a stream sends bytes from the first token. A queued
request on a self-hosted server that serves one request at a time still sends
no byte until its turn comes. A stream that sends no data for the call's
timeout (``BESSER_LLM_CALL_TIMEOUT_SECONDS``, 300 s by default) is stopped and
handled as a timeout, as above, also when the server or a proxy keeps it open
with keep-alive lines: those do not count as data. An error the endpoint sends inside the stream
(``{"error": {"code": 502, ...}}``) is handled as the same error sent as an
HTTP status: its numeric code is the status, so it is retried or moves the
chain on, and a context-length error is a context overflow. OpenAI's own API,
Mistral and Nebius keep plain requests.

The planning model
------------------

The cheap **planning** call (the *gap* phase, see :doc:`how_it_works`) uses the
small sibling model above rather than the main one, so planning never costs
more than it needs to. The sibling is the model the catalog marks
``"planning": true`` for the run's provider (``openai``'s for a gateway or the
sponsored tier); the public default marks the ones in the table above. A
catalog that marks none for a provider keeps its built-in cheap model:
``claude-haiku-4-5`` on Anthropic, ``gpt-6-luna`` on OpenAI,
``mistral-small-latest`` on Mistral. Cheap routing is skipped when it would not help or would
not work: when the main model is already on the cheap tier (a ``haiku`` model
on Anthropic, a ``mini`` / ``nano`` / ``luna`` model on OpenAI, a ``small``
model on Mistral), and — on the OpenAI-compatible providers — when the model
reads as self-hosted or open-weight, whose endpoint has no such sibling. That
last test is name-based (a ``name:size`` tag, or a known open-weight family).
The ``free`` tier runs its planning calls on its own model unless
``BESSER_LLM_PLANNING_MODEL`` names another, which applies to every provider.
``nebius`` opts out explicitly:
its default is already a small-activation MoE, and the OpenAI cheap sibling
does not exist on that endpoint.

.. important::
   The sponsored tier is served through an OpenAI-compatible aggregator, so a
   *paid* sponsored model id does **not** match the open-weight test and its
   planning call is routed to ``gpt-6-luna`` — which that aggregator may not
   serve. On such a deploy, set ``BESSER_LLM_PLANNING_MODEL`` explicitly: to
   another model id the gateway does serve, or to ``primary`` to disable cheap
   routing entirely and plan on the main model.

.. _spec-driven-two-models:

A second model for the simple steps
-----------------------------------

A run can use two models: the first one for the complex work, and a second, cheaper one for the simple steps.
Name the second with the ``simple_llm`` field of the request (see :doc:`api`), the ``simple_llm`` argument of
``LLMGenerator`` (see :doc:`usage`) or ``--simple-llm`` on the command line (see :doc:`../cli/spec_driven`).
It can be of another provider, with a key of its own. Name its model too: left out, it is the provider's
default, which is seldom the cheap one. There are exactly two: the planning model above is then not used,
nor is ``BESSER_LLM_PLANNING_MODEL``. Without a second model nothing changes.

.. _spec-driven-two-models-cost:

**A second model does not always save money.** It depends on whether the first model has a planning model:

- **It has one: the run usually costs more.** This is the default for Claude, OpenAI and Mistral. In a run with one
  model, that cheap planning model already does the simple steps, and also chooses the generator, reads the
  requirements, plans, and checks requirements again. With a second model, the first model does all of these but the
  simple steps itself, at its own price. That holds even when the second model is the planning model itself.
- **It has none, and its price is higher than the second model's: the run usually costs less**, because the simple steps
  would otherwise run on the first model. This is so for a large Nebius model, and for a large model of any provider
  when ``BESSER_LLM_PLANNING_MODEL`` is ``primary``.
- **It has none, and it is as cheap as the second model or free** (a Claude Haiku model, the default Nebius model, a
  server of your own, the ``free`` tier): there is nothing to save.

The same small run, with scripted answers, list prices, tokens estimated from the length of the prompts and no prompt
caching, and ``claude-sonnet-5`` as the first model:

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Second model
     - First model plans on Claude Haiku (default)
     - First model has no planning model
   * - none
     - $0.050
     - $0.088
   * - ``claude-haiku-5-5``
     - $0.057
     - $0.057
   * - ``mistral-small-latest``
     - $0.058
     - $0.058
   * - ``mistral-small-latest``, which calls one requirement missing
     - $0.070
     - $0.070

A run with a second model says so when it starts, if the first model has a planning model: the editor in a warning, the
command in the line under its start line.

To see whether your first model has one, look at the run log of a run with one model: its ``llm_call`` records then name
a ``planning_model``. The recipe's ``usage`` shows what each run cost.

A step counts as simple only when a check follows it that catches a wrong answer:

.. _two-models-table:

.. list-table::
   :header-rows: 1
   :widths: 40 12 48

   * - Step (``purpose`` in the run log)
     - Model
     - Why
   * - ``gap_analysis``: listing the work left on the generated code
     - second
     - The first model writes the code from the request itself, not from the list alone, and the judge checks
       the code for each requirement. Only the first model may answer that there is nothing to do.
   * - ``requirements_judge``: checking the requirements against the code
     - second
     - BESSER looks up every line it cites in the code. What it could not show, and every requirement it calls
       missing or partly done with an example, goes to ``requirements_rejudge``.
   * - ``requirements_rejudge``: checking those again
     - first
     - Its answer is final: it starts a repair or settles a requirement.
   * - ``routing``: choosing the generator, its options (``generator_options``) and the kind of app (``routing_target`` when only that is open)
     - first
     - The whole app is built on it, and nothing questions it later.
   * - ``requirements_extraction``: reading the requirements in the request
     - first
     - Nothing notices a requirement it missed.
   * - ``model_deltas``: changing the class diagram in a modify run
     - first
     - It changes the user's model.
   * - ``architecture``: planning the architecture, when the project asks for it
     - first
     - The code is written to the plan.
   * - ``project_plan``: planning a project that no generator starts
     - first
     - The whole project is written along that plan (``gap_analysis`` in the run log).
   * - Writing and repairing the code
     - first
     - The work itself.
   * - The generators, a generator an approved plan names, requirements the editor sent, and the checks
     - none
     - Deterministic tools do them.

.. end of the two-models table

The judge is the one step whose check has a gap: a line that is really in the code, but does not do what the
requirement says, passes. The planning model has the same limit in a run with one model. Name a second model
you would trust to read code.

**When the second model fails a step** (an error, a rate limit, a refusal, an answer that is cut off or not
usable, a request too long for it), it is not retried: the first model does that step, once, and the run goes on.
The run says so with one ``INCOMPLETE`` warning that names the step and the second model, and the recipe's ``simple_llm`` lists
each such step. When the provider refuses the second model's key, the warning says that, and the second model is not
asked again in that run.

**The cost cap covers both models.** The cost the run shows is their sum, each at its own price, and the recipe's
``usage.by_model`` holds each one's calls, tokens and cost (see :doc:`runs`).

The keys are kept apart: each goes only to its own provider, and neither is logged, stored in a checkpoint or
written to a file. A resumed run therefore needs both again, as the same request, and then uses the same model for
each step.
