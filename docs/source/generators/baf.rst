BESSER Agentic Framework (BAF) Generator
========================================

A chatbot or agent for an :doc:`agent model <../buml_language/model_types/agent>`, written in Python for the
`BESSER Agentic Framework <https://besser-agentic-framework.readthedocs.io/latest/>`_ (BAF).

What you get
------------

A script with the states, intents and answers of the agent, its settings in ``config.yaml``, and a ``readme.txt`` that says how to
install and start it. People talk to the agent on a chat page in the browser.

.. code-block:: python
    :caption: output/Greeter.py

    hello = agent.new_intent('hello', [
        'Hi',
        'Hello',
        ])

`The files`_ lists everything it can write.

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.state_machine import Body
    from besser.BUML.metamodel.state_machine.agent import Agent
    from besser.generators.agents.baf_generator import BAFGenerator

    agent = Agent("Greeter")
    hello = agent.new_intent("hello", ["Hi", "Hello"])
    waiting = agent.new_state("waiting", initial=True)
    greeting = agent.new_state("greeting")
    waiting.when_intent_matched(hello).go_to(greeting)

    def greet(session):
        session.reply("Hello! How are you?")

    greeting.set_body(Body("greet", greet))
    greeting.go_to(waiting)

    BAFGenerator(agent).generate()

Save it as a file and run that, because the generator reads the source of ``greet``. The agent recognises the greeting with a
small classifier that needs PyTorch, unless the model names an LLM. ``readme.txt`` has the commands.

:doc:`../examples/agent` is a larger example. In the editor, open an agent diagram and choose **Generate > BESSER
Agent**. In a terminal: ``besser generate agent model.py -o out``.

Options
-------

- ``model``: the agent.
- ``output_dir``: Output directory (default: ``output/`` in the current directory).
- ``config_path``: Path to a **JSON** configuration file for the agent. It is read with
  ``json.load``, so a YAML file will fail to parse.
- ``config``: Configuration dictionary (alternative to ``config_path``).
- ``config_yaml``: Raw YAML text to write out as the agent's ``config.yaml``
  instead of the template-rendered default. A sqlite ``db.sql`` entry that names its file
  under ``database`` is rewritten to ``file``, the key BAF reads.
- ``openai_api_key``: OpenAI API key for LLM-powered agent features.
- ``generation_mode``: See `Generation Modes`_ below.
- ``a2a_descriptor``: Optional resolved A2A topology and governance, normally
  supplied by the Docker Compose generator. It extends the same agent's
  authored states, actions, transitions, and personalization. Descriptors with
  no outbound peers and no A2A server use the ordinary render.
- ``bind_host``: Interface the websocket and Streamlit servers listen on in the
  default ``config.yaml`` (default ``"localhost"``, so a standalone agent is not
  reachable from the network). The Docker Compose generator passes ``"0.0.0.0"``
  because a server bound to localhost inside a container cannot be reached
  through the published ports. A supplied ``config_yaml`` is written as-is.
- ``default_db``: Connection properties for ``db1`` under ``db.sql`` in ``config.yaml``,
  the database a ``DBReply`` with ``db_selection_type='default'`` queries (a ``custom``
  selection queries the ``db.sql`` entry it names). BAF accepts a SQLite file
  (``{"dialect": "sqlite", "file": "path/to/app.db"}``) or a server database
  (``dialect``, ``host``, ``port``, ``database``, ``username``, ``password``). Without it
  (the default) ``db1`` holds ``YOUR-DB-*`` placeholders to fill in. A supplied
  ``config_yaml`` gets it only when its ``db1`` is missing or still holds ``YOUR-...``
  placeholders. The :doc:`full_web_app` passes the web app's SQLite database here.
- ``web_app_port`` and ``web_app_chat``: The port at which a web app looks for the agent, and whether that web app shows
  its chat. ``readme.txt`` then starts the agent on that port. The :doc:`full_web_app` passes both.
- ``test_mode``: When ``True``, the agent is generated to be driven headlessly
  in an isolated test environment such as the Agent Simulator:

  - every WebSocket/Streamlit platform is created with ``use_ui=False`` (the
    built-in Streamlit chat UI is not launched); without ``test_mode`` it is
    created with ``use_ui=True``. The only exception is
    ``config={"agentPlatform": "websocket"}``, which always uses ``use_ui=False``;
  - each workspace declared in the agent model is pre-created inside the output
    folder. Its ``path`` is made relative (backslashes become ``/``, drive
    letters and leading slashes are dropped, e.g. ``/tmp/data`` becomes
    ``tmp/data``); a blank path falls back to the workspace name. A path with
    ``..`` segments, or with no relative part at all (e.g. ``/``), raises
    ``ValueError`` because it would point outside the output folder.

What it does not do
-------------------

- **Start the agent.** Install BAF and run the script, as ``readme.txt`` says.
- **Bring an API key.** An agent that uses an LLM of a provider needs your key in ``config.yaml``.
- **Connect to your data by itself.** ``db1`` in ``config.yaml`` has placeholders to fill in. In a web application, the
  :doc:`full_web_app` generator connects the agent to the database of the app.

The files
---------

The generated files land in the ``<<current_directory>>/output`` folder:

- ``<AgentName>.py``: the agent script, named after the agent model — not ``agent.py``.
- ``config.yaml``: the agent's configuration file.
- ``readme.txt``: how to install and start the generated agent. The install command names only the parts of BAF the
  agent needs, and the PyArrow release that its chat page works with. For an agent without a chat page (platform
  ``websocket`` without the Streamlit UI) it gives the WebSocket address, a command to write to the agent from a
  terminal, and the change that opens a chat page. In a web app it gives the command that starts the agent at the
  address where the web app looks for it, and says when the web app shows its chat. It also says when the agent only
  talks to other agents.
- ``tools.py``: the agent's tool function definitions — only when the model declares tools.
- ``skills/``: one Markdown file per skill, named after it — only when the model declares skills.
  A skill name that is not a valid identifier (``/``, ``..``) has those characters replaced by
  ``_`` and a short hash appended, so the file stays in ``skills/``.
- ``personalized_agent_model.py`` / ``personalized_agent_model.json``: the
  personalized agent model, written alongside the others only when a
  personalization config is supplied and the mode is not ``CODE_ONLY``.

Checks before the agent is returned
-----------------------------------

When it writes the agent code (every mode but ``PERSONALIZED_ONLY``), ``generate()`` raises a ``ValueError`` with the
element concerned when:

- the name of a state, intent or entity is not a valid Python identifier, because the agent uses it as a variable;
- a custom condition has another signature than ``(session)`` or ``(session, params)``, the two BAF accepts
  (``params`` is an empty dictionary in a generated agent);
- an action refers to an LLM that is not registered on the agent;
- the generated ``<AgentName>.py`` does not parse, for example because of a syntax error in a custom code action. The
  message gives the line.

The first start
---------------

The chat page opens without a question in the terminal. Streamlit, which shows it, asks for an email address the first
time it runs on a computer; the agent sets ``STREAMLIT_SERVER_SHOW_EMAIL_PROMPT`` to ``false`` unless the variable is
already set.

An agent that calls an LLM needs the API key of its provider in ``config.yaml``, for example ``api_key`` under ``nlp``,
``openai``. When a message needs the LLM and the key is missing or refused, the agent says so in the chat, once per
message:

    The OpenAI API key is missing: set api_key under openai in config.yaml and restart the agent.

When the key is missing, the fallback of the state is left out for that message: no LLM read it, so "I did not
understand" would be wrong. A fallback that asks another LLM of the agent, one that has its key, a server of its own
or runs on this computer, still answers, unless it asks the one without a key first. All other replies stay, and so does
the fallback when a key is refused.

When ``config.yaml`` has no value for the key, ``ANTHROPIC_API_KEY`` is used for Anthropic, and ``OPENAI_API_KEY`` for
OpenAI and the other providers that BAF reaches with OpenAI's client: DeepSeek, Google, Groq, Meta, Mistral, OpenRouter,
Qwen, Together and xAI. ``REPLICATE_API_TOKEN`` is always used first. When a key from a variable or from the parameters
of the LLM is refused, the sentence says so.

An Anthropic agent whose ``api_key`` is empty, and not ``YOUR-API-KEY``, also uses the other logins that Anthropic's
client finds, such as ``ANTHROPIC_AUTH_TOKEN`` or a login profile on disk (``ANTHROPIC_CONFIG_DIR``). Everybody who can
open the chat then uses the login of the person who starts the agent. The chat says that the login does not work when
Anthropic refuses it in words the agent knows, or refuses to renew it, and when the client cannot read it. A refusal in
other words, or a renewal that fails for another reason (no connection, too many requests, an error of the server), is
only in the log, and in a reasoning state also in the chat, in the provider's words. A profile whose configuration file
is missing or broken counts as no login: the chat says that the key is missing, and the log has a warning when
``ANTHROPIC_PROFILE`` or ``ANTHROPIC_CONFIG_DIR`` selects the profile.

When the agent names a problem with a key or a login, the provider's own error, which can repeat a part of the key, is
left out of the chat and the log. This covers replies, intents, reasoning states, database questions and RAGs. It does
not cover speech, and it cannot tell that Hugging Face refused a key, because BAF does not pass that answer on. An agent
on a model of this computer (Ollama, Hugging Face without the API) needs no key.

Intent classifier
-----------------

The agent's default intent classifier comes from, in order: the model's ``default_ic_config``,
the config's ``intentRecognitionTechnology`` (``llm-based`` or ``classical``), and otherwise the
LLM intent classifier on the configured LLM (the config's ``llm`` entry, the model's default
LLM or its first LLM). An agent with none of these (no classifier set and no LLM) gets BAF's
classical classifier, ``SimpleIntentClassifierConfiguration()``, which needs PyTorch
(``pip install besser-agentic-framework[torch]``). The generator then logs a warning and says so
in the generated script and ``readme.txt``; the Docker Compose and Render deployments install
PyTorch for it.

A state with its own ``ic_config`` uses that classifier instead of the default one.

The classical classifier learns from training phrases. It recognizes an intent that has none only by the name of the
intent and by the words that underscores separate in it: ``Say_goodbye`` by "Say_goodbye" and "say goodbye", but not by
"please say goodbye". The words do not count when they could be a phrase of another intent that the state waits for:
one with other endings or signs, or with other words in the place of a parameter. Next to an intent with the phrase
"Show books?", ``Show_book`` is recognized only by "Show_book"; next to the phrase "order pizza" with the parameter
"pizza", ``Order_status`` only by "Order_status". A phrase that is nothing but a parameter counts only as it is
written. The name itself always counts, also when it is one word and a phrase of another intent: the intent that the
state waits for first gets that message. The generator logs a warning with the intents that have no phrase and lists
them in ``readme.txt``.


A2A and authored behavior
-------------------------

A2A generation requires exactly one authored initial state. Human-facing agents
keep their configured platform; headless workers expose only the A2A server,
and hybrid agents expose both. Outbound tagged or legacy boundary states run
their authored body before contacting peers. Repeated edges to the same peer
at different states remain distinct, including governed merge stages.
Peer replies feed applicable authored receive transitions and are available as
``session.get('a2a_result')``. Ordinary tagged sends carry the flow and sender
service as well as the message.

Computed primitive-action results are captured independently of ``send_reply``
and ``store_in_session``. The last result-producing action in a body supplies
its local A2A result, even when it is hidden from the human chat. Each invocation
has a fresh capture, so previous session results are not reused accidentally.
Results are logged at INFO level. An empty computed A2A result raises an error;
a body without a computed result retains authored-reply or legacy input behavior.

Inbound requests use an isolated BAF session. Resolved ``flow`` and ``from``
bindings select the authored destination and honor applicable inbound transition
conditions. Automatic and conditional transitions continue until the graph
waits for another event, with a limit of 100 transitions per request. Ambiguous
bindings require a ``flow`` or ``from`` value. RPC GUI actions are returned as
action notices; human sessions render the authored GUI on their platform.
An RPC session lasts one request, so interactive GUI conversations use the human
platform. Governance ``leaf`` requests execute one selected local body and return
its result without following later automatic transitions or calling peers.

For topology-only models without usable state bindings, the generated runtime
extends an existing state with the legacy swarm behavior. It never replaces the
authored graph with a separate greetings/work/idle graph.


Governed merges
---------------

A merging ``AgenticGateway`` that carries a Governance DSL policy is run by the
agent of the lane that owns it. For a voting policy (``VotingPolicy``,
``MajorityPolicy``, ``AbsoluteMajorityPolicy``) the merge collects one candidate
output from each producer (the agents on the branches flowing into the gateway),
then one ballot per policy participant, and counts them in the container with
the baked ``governance_engine.tally``:

- **Weights** -- ``VotingPolicy`` weighs each ballot by the participant's
  ``confidence``; the majority policies count one vote per ballot.
- **Share** -- the leading candidate's support divided by the weight cast
  (``VotingPolicy``), by every ballot including abstentions
  (``AbsoluteMajorityPolicy``), or by the ballots that voted (``MajorityPolicy``).
- **Decision** -- a candidate is selected only if it is the *unique* leader and
  its share meets the policy ``ratio`` (default ``0.5``): strictly above it for
  ``MajorityPolicy`` and ``AbsoluteMajorityPolicy`` ("more than half" at the
  default), at or above it for ``VotingPolicy``. A 1-1 tie is therefore never a
  majority.
- **No decision** -- on a tie or a share below the ratio no candidate is
  picked: the reply lists every candidate output for a human to decide, and the
  audit footer states why (``no decision: tie between C1, C2`` or ``best share
  ... below ratio``).

The selected candidate is returned verbatim with an audit footer (policy,
ratio, winner, scores, abstentions). Participants without a running service
count as abstentions. Policies with a human participant pause the merge and
wait for the human's ballot before tallying.


Generation Modes
----------------

The BAF generator supports three generation modes via the ``generation_mode`` parameter:

.. code-block:: python

    from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode

    # Default: full pipeline (personalization + templated code)
    generator = BAFGenerator(model=agent, generation_mode=GenerationMode.FULL)

    # Skip personalization, render templates immediately
    generator = BAFGenerator(model=agent, generation_mode=GenerationMode.CODE_ONLY)

    # Run personalization JSON/model export only (no code templates)
    generator = BAFGenerator(model=agent, generation_mode=GenerationMode.PERSONALIZED_ONLY)

- **FULL** (default): Runs personalization (if configured) followed by templated code generation.
- **CODE_ONLY**: Skips personalization helpers and renders templates immediately. Use this when you
  do not need personalization assets.
- **PERSONALIZED_ONLY**: Runs only the personalization JSON/model export. Use this to produce
  personalization artifacts without generating the agent code.


Personalization
---------------

The BAF generator can adapt the generated agent to an end-user's profile —
language, style, readability, modality, platform, LLM, and more. The
personalization flow is opt-in: with no ``config`` passed the generator behaves
identically to the classic pipeline.

See :doc:`agent_personalization` for the structured configuration schema, the
two recommendation backends (rule-based and LLM-based), the variant mechanisms
(languages, variations, configuration variants, personalization mapping), and
the ``OPENAI_API_KEY`` lookup order.


RAG Support
-----------

If the agent model includes RAG elements (see :doc:`../buml_language/model_types/agent`),
the generator produces the vector store setup (Chroma), text splitter configuration,
and ``session.run_rag()`` calls. A data folder is created for each RAG element
where you should place your PDF documents before running the agent. The folder
name is the lower-cased RAG element name (e.g. ``Knowledge_Base`` becomes
``knowledge_base/``). Without a PDF there the agent starts with an empty store; with one, each start
empties the store and indexes the folder again.

With OpenAI embeddings, an agent that cannot index the folder at its start, because there is no connection to OpenAI or
the API key is missing or refused, starts all the same and indexes it at the first question for which that works; until
then a question to the documents gets the problem in the chat instead of an answer. Any other error, such as a rate
limit, stops the start.


Reasoning States and Multi-LLM
-------------------------------

The generator emits the multi-LLM and reasoning constructs described in
:doc:`../buml_language/model_types/agent`:

- Every LLM registered via ``agent.new_llm()`` is generated as an
  ``agent.new_llm(...)`` call, and ``agent.set_default_llm(...)`` is emitted
  when the chosen default differs from the first-registered (auto) default.
- ``ReasoningState`` states are generated through the ``new_reasoning_state``
  factory, carrying their ``llm`` reference, ``max_steps``,
  ``enable_task_planning``, ``stream_steps``, ``system_prompt`` and
  ``fallback_message``.
- Agent-level tools, skills and workspaces are emitted as ``agent.new_tool()``,
  ``agent.new_skill()`` and ``agent.new_workspace()`` calls.

Consumers (``LLMReply``, ``DBReply``, RAG, reasoning states) reference their
LLM by ``llm_name``; when omitted, the agent's default LLM is used.


Session Variables and Reply Options
-----------------------------------

Several actions can read from and write to the user session:

- **Session-variable interpolation.** When the matching flag is ``True``, every
  ``{key}`` placeholder in the text is replaced at runtime with
  ``session.get('key')`` (an empty string when unset); ``{user_message}`` is
  replaced with the last user message. The flags are ``use_session_vars`` on
  ``AgentReply``, ``WebSocketReplyMarkdown``, ``WebSocketReplyHTML`` and
  ``WebSocketReplySpeech``; ``system_prompt_use_session_vars`` on ``LLMReply``
  and ``LLMChatReply``; ``prompt_use_session_vars`` on ``RAGReply``;
  ``system_message_prefix_use_session_vars`` on ``WebCrawlLLMReply``; and
  ``custom_input_prompt_use_session_vars`` for custom input prompts.
  Without the flag, the text is emitted as-is, braces included.
- **Custom input prompt.** ``LLMReply``, ``RAGReply`` and ``DBReply`` (LLM query
  mode) use the last user message as input by default. With
  ``input_prompt_mode='custom'`` they use ``custom_input_prompt`` instead.
- **store_in_session.** ``LLMReply``, ``LLMChatReply``, ``RAGReply``,
  ``DBReply`` and ``WebCrawlLLMReply`` store their result with
  ``session.set(<key>, result)`` when ``store_in_session`` names a key, so later
  actions and states can use it (for example through ``{key}`` interpolation).
- **send_reply.** When ``False``, the result is computed (and stored if
  ``store_in_session`` is set) but not sent to the user. Defaults to ``True``.

.. code-block:: python

    from besser.BUML.metamodel.state_machine.agent import AgentReply, LLMReply
    from besser.BUML.metamodel.state_machine.state_machine import Body

    summarize_state = agent.new_state("summarize")
    summarize_state.set_body(Body("summarize_body", actions=[
        # Silently summarize the question and keep the result in the session
        LLMReply(prompt="Summarize the question in one sentence.",
                 input_prompt_mode="custom",
                 custom_input_prompt="Question about {topic}: {user_message}",
                 custom_input_prompt_use_session_vars=True,
                 store_in_session="summary", send_reply=False),
        # ...then reuse it in a templated reply
        AgentReply("You asked: {summary}", use_session_vars=True),
    ]))


GUI Generation
--------------

A ``GUIReplyAction`` sends a GUI as a chat message. The GUI is a
:class:`~besser.BUML.metamodel.gui.GUIModel` registered on the agent with
``agent.add_gui_model(gui_id, gui_model)`` (stored in ``agent.gui_models``);
the action references it through its ``gui_id`` (see
:doc:`../buml_language/model_types/agent`).

For each distinct ``gui_id`` referenced by a ``GUIReplyAction``, the generator
writes a module ``guis/<gui_id as identifier>.py`` in the output folder. The
module holds the BUML code of the GUI model (``gui_model``) and wraps it in a
BAF ``AgentGUI`` object named ``gui``. The agent imports it and the state body
calls ``platform.reply_gui(session, <module>)``. Generation raises
``ValueError`` when a ``GUIReplyAction`` references a ``gui_id`` that is not
registered in ``agent.gui_models``, or when two ids map to the same module name
(for example ``order-form`` and ``order form``).

Transitions can react to the GUI: ``state.when_form_submitted(form_id=...)``
fires when the user submits the form with that id (any form when ``form_id`` is
omitted), and ``state.when_event(GUIEvent(message_id=...))`` fires on events
sent by that GUI.

.. code-block:: python

    from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
    from besser.BUML.metamodel.state_machine.agent import (
        Agent, AgentReply, GUIReplyAction, WebSocketPlatform
    )
    from besser.BUML.metamodel.state_machine.state_machine import Body
    from besser.generators.agents.baf_generator import BAFGenerator

    agent = Agent("order_agent")
    agent.platforms.append(WebSocketPlatform())

    # The GUI shown in the chat, registered under the id the GUIReplyAction references
    title = Text(name="title", content="Place your order")
    screen = Screen(name="order_screen", description="", view_elements={title}, is_main_page=True)
    order_gui = GUIModel(name="order_gui", package="", versionCode="1", versionName="1.0",
                         description="", modules={Module(name="order_module", screens={screen})})
    agent.add_gui_model("order_form", order_gui)

    ask = agent.new_state("ask", initial=True)
    thanks = agent.new_state("thanks")
    ask.set_body(Body("ask_body", actions=[GUIReplyAction(gui_id="order_form", is_form=True)]))
    thanks.set_body(Body("thanks_body", actions=[AgentReply("Thanks, your order is in!")]))
    ask.when_form_submitted(form_id="order_form").go_to(thanks)

    generator: BAFGenerator = BAFGenerator(model=agent)
    generator.generate()
    # output/
    #   order_agent.py    <- imports guis.order_form, calls platform.reply_gui(session, order_form)
    #   guis/
    #     __init__.py
    #     order_form.py   <- gui_model (BUML code) + gui = AgentGUI(...)


Trace Links
-----------

After ``generate()``, ``generator.traced_files`` records which lines of the generated files come from which agent
element: in ``<agent>.py`` the lines of each intent (``intent``), custom entity (``entity``), state (``state``, its
creation) and the behaviour of each state (``state_behavior``) with its body (``body``), fallback body
(``fallback_body``) and transitions (``transition``); in ``tools.py`` those of each tool (``tool``). ``config.yaml``,
``readme.txt`` and the agent script name the agent as their source, a ``skills/`` file its skill and a ``guis/``
module its GUI model. Only elements with an ``id`` are recorded, and recording them does not change the generated
files. The web editor's agent processor gives each state, intent, transition, tool, skill, workspace and RAG the id
of the editor element it is built from, so an agent drawn in the editor is traced by element. A state's body and
fallback body get none: the editor draws a body as a list of actions, none of which is the body, so their lines are
traced as part of the state's behaviour.

``generator.ai_files`` lists the files an LLM produced or modified in the run (see :doc:`agent_personalization`):
``personalized_agent_model.py``, ``personalized_agent_model.json`` and the agent script when ``configure_agent`` asked
the LLM to translate or restyle the replies, and ``generator.ai_llm`` the LLM it asked (OpenAI's
``DEFAULT_OPENAI_MODEL``). ``build_generation_trace(..., ai_files=generator.ai_files, llm=generator.ai_llm)`` records
them with AI evidence and a call to that LLM instead of a template rule. The web editor's traced endpoint does so: it
delivers the agent ZIP with the element traces of its generator, a file in ``ai_files`` linked by the LLM's AI
evidence and without regions, and the bundles of several agents (languages, variations, configurations) at file
level. See :doc:`traceable_generator`.

Missing BAF Features
--------------------

Currently, some features available in BAF are stil missing in the B-UML agent model and the BAF Generator. Most notably:

- **Platform Configuration**
- **Entities**
- **Processors**
