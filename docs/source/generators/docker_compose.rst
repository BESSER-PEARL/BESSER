Docker Compose Generator
========================

A ``docker-compose.yml`` for a UML :doc:`deployment model <../buml_language/model_types/uml_deployment>`: which services run, how
many of each, and on which networks.

What you get
------------

One file. In the editor it comes in a ZIP file, with a folder to build for each agent of the project: see
`Multi-Agent System Baking`_.

.. code-block:: yaml
    :caption: output/docker-compose.yml

    services:
      advisor:
        build: ./advisor
        networks: [agent_runtime]
        deploy:
          replicas: 3
      llm_gateway:
        image: llm_gateway:latest
        networks: [agent_runtime]

    networks:
      agent_runtime: {}  # kind: executionEnvironment

Smallest example
----------------

.. code-block:: python

    from besser.BUML.metamodel.uml_deployment import (
        Artifact, DeploymentModel, DeploymentRelation, Locality, Node, NodeKind,
    )
    from besser.BUML.metamodel.structural import Multiplicity
    from besser.generators.docker_compose import DockerComposeGenerator

    # Build a minimal deployment model
    node = Node("AgentRuntime", kind=NodeKind.EXECUTION_ENVIRONMENT)
    advisor = Artifact("advisor", locality=Locality.LOCAL)
    gateway = Artifact("llm_gateway", locality=Locality.EXTERNAL)
    dr = DeploymentRelation(advisor, node, multiplicity=Multiplicity(1, 3))
    dr2 = DeploymentRelation(gateway, node)

    model = DeploymentModel(
        "agentic_swarm",
        nodes={node},
        artifacts={advisor, gateway},
        relationships={dr, dr2},
    )

    DockerComposeGenerator(model).generate()

An artifact that is ``LOCAL`` is built from a folder of its name, here ``./advisor``, which you provide; one that is ``EXTERNAL`` is an
image to download. Then run ``docker compose up``.

In the editor, open a deployment diagram and click **Generate Docker Compose**. In a terminal:
``besser generate docker_compose model.py -o out``.

Options
-------

- ``model``: the deployment model.
- ``output_dir``: the folder to write to. Default: ``output`` in the current folder.
- ``agent_models_by_id``, ``agent_configs_by_id`` and ``agent_config_yamls_by_id``: the agents to build, by the id of their
  diagram. The editor sets them: see `Multi-Agent System Baking`_.

What it does not do
-------------------

- **Publish or build your images.** It writes the file that uses them.
- **Create a cloud infrastructure.** See :doc:`terraform`.
- **Start a database for the agents**: see `Agent databases`_.

Names of the services
---------------------

Service names are derived from the artifact names (``"Code Tester"`` and
``"CodeTester"`` both become ``code_tester``). Two artifacts that map to the same
service name make ``generate()`` raise ``ValueError``; rename one of them.

Mapping — UML Deployment → docker-compose.yml
----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - UML Deployment element
     - docker-compose.yml
   * - ``DeploymentModel``
     - Top-level document (``services:``, ``networks:``)
   * - ``Artifact`` (locality ``LOCAL``)
     - Service entry with ``build: ./<name>``
   * - ``Artifact`` (locality ``EXTERNAL``)
     - Service entry with ``image: <name>:latest``
   * - ``Artifact`` (locality ``HYBRID``)
     - Service entry with ``image: <name>:latest  # hybrid``
   * - ``Artifact.manifests``
     - ``# manifests: <ids>`` comment on the service
   * - ``Artifact.agent_model_ref``
     - Project-level agent resolver key used to bake BAF build contexts
   * - ``DeploymentComponent``
     - Not a service (the Component an Artifact manifests, shown on the diagram);
       dependencies on it are dropped
   * - ``Artifact`` with the stereotype ``llm``, ``db``, ``rag``, ``tool`` or ``skill``
     - Not a service (a capability hosted elsewhere); dependencies on it are dropped
   * - ``Node``
     - Named network under ``networks:``
   * - ``DeploymentRelation`` (Artifact → Node)
     - Service joins the node's network; ``multiplicity.max`` →
       ``deploy.replicas`` when > 1. An unlimited maximum (``*``) uses the lower
       bound instead: ``1..*`` runs one instance, ``2..*`` two
   * - ``CommunicationPath`` (Node ↔ Node)
     - Shared bridging network ``<nodeA>_<nodeB>_link`` both sides join
   * - ``DeploymentDependency`` (Artifact → Artifact)
     - ``depends_on: [<target service>]``
   * - ``stereotypes``
     - ``# stereotypes: ...`` comment on the service
   * - ``NodeKind``
     - ``# kind: ...`` comment on the network entry
   * - ``Interface`` / ``InterfaceProvided`` / ``InterfaceRequired``
     - Not mapped (design-level concept; no Compose equivalent)

Multi-Agent System Baking
-------------------------

When the generator is invoked through the ``/generate-output-from-project``
endpoint (i.e. as part of a full project that includes one or more
``AgentDiagram`` entries), each LOCAL ``Artifact`` whose ``agentModelRef`` field
resolves to an ``AgentDiagram`` in the project receives a fully baked build
context: ``<svc>/<AgentName>.py`` + ``<svc>/config.yaml`` (via the BAF generator) and
a ``<svc>/Dockerfile`` that installs the selected BAF dependency groups and runs
the agent script.  The service name and the build-context directory are both
derived from ``_safe_service_name(artifact.name)``, so ``build: ./<svc>`` in
the compose file points at the correct directory automatically.  The
``deploy.replicas: N`` value (from the BPMN lane multiplicity) scales each
agent to *N* instances, so ``docker compose up --build`` launches a swarm of
exactly the size authored on the BPMN lane.  LOCAL artifacts with no
``agentModelRef`` (hand-drawn or unlinked) keep ``build: ./<svc>`` with no
Dockerfile baked — the user supplies their own build context.

Agent image dependencies
~~~~~~~~~~~~~~~~~~~~~~~~

Generated Dockerfiles install ``besser-agentic-framework[extras,llms]==4.6.1``
by default (the release the BAF generator's templates target). These groups retain API LLM providers, RAG and the framework's optional
speech, visualization and database functionality without installing every local
machine-learning backend. The same selection applies to ordinary and A2A agents.

The generator inspects the rendered agent's constructor calls before writing its
Dockerfile, so it follows configuration overrides, state-specific classifiers
and personalized graphs emitted by the BAF template:

* A local ``LLMHuggingFace`` adds ``torch``. ``LLMHuggingFaceAPI`` and
  ``LLMOllama`` use remote inference and do not add a local backend.
* ``SimpleIntentClassifierConfiguration`` adds ``torch`` for the default or
  explicit ``pytorch`` framework, or ``tensorflow`` for that explicit framework.
  Multiple emitted configurations retain the union of their dependency groups.
* A dynamic classifier framework or unpacked constructor arguments conservatively
  include both backends. Provider imports, comments and strings alone do not
  cause local backends to be installed.

Thus ``extras,llms`` covers API-based agents, including A2A/governance and
LLM-based intent classification, but it is not sufficient for all local-model
or classical-classifier configurations. Local PyTorch installations can still
be large, including GPU libraries selected by pip. Arbitrary third-party
libraries used in authored tools/custom code must be added to the Dockerfile by
the user. GUI packaging requirements and external model/database services remain
separate deployment concerns.

Agent databases
~~~~~~~~~~~~~~~

A Deployment model describes where agents run, not an application with its own
data: the generator bakes no web app, no class diagram and no database, and
mounts no volume into the agents. A ``DBReply`` action with the *default*
database (``db_selection_type='default'``) queries ``db1`` under ``db.sql`` in the
agent's ``config.yaml``, which therefore keeps the ``YOUR-DB-*`` placeholders of a
standalone agent (:doc:`baf`); a ``configYaml`` saved in the editor is used as
written. A ``db``-stereotyped artifact (a Database capability) is an externally
hosted service without connection details, so it is neither a service in the
Compose file nor wired into ``db1``. Fill in ``db1`` (or the ``db.sql`` entry a
*custom* selection names) in each agent's ``config.yaml`` before
``docker compose up``. This differs from the :doc:`full_web_app`, whose agents
query the generated backend's SQLite database.

Tag-driven A2A wiring
~~~~~~~~~~~~~~~~~~~~~~~

When the Web Modeling Editor annotates the Agent diagram with explicit
agent-to-agent (A2A) tags, the bake uses those tags as the primary wiring
contract. ``a2a:out`` lines on an ``AgentState`` description identify ordered
outbound sends, and ``a2a:in`` on a ``when_intent_matched`` transition name
identifies inbound handlers. Each out-edge can carry a ``kind``
(``delegates``, ``supervises``, ``revises``, ``collaborates``) that shapes how
the requester frames the task for that peer and how the reply is folded back;
``order`` sequences multi-peer sends. A peer with no ``kind`` is a plain
channel. The transport is unchanged in all cases (the BAF ``POST /a2a``
JSON-RPC platform); ``kind`` and ``order`` affect only the generated message
wording and call sequence. Multi-round review loops are expressed as additional
modeled edges (one ``a2a:out``/``a2a:in`` pair per round), so the generated code
stays one request/response per edge. For older diagrams with no ``a2a:`` tags,
the bake can still fall back to the previous ``to_<peer>`` / ``from_<peer>``
state-name convention.

Each build context is rendered once by the BAF generator. A2A transport and
governance extend the authored agent rather than overwriting its script, so
states, transitions, GUI assets, and personalization remain available. Pure
entries retain their human platform, workers run the A2A server, and hybrid
agents run both. Peers without an A2A server are removed before generation.

Governed merge runtime
~~~~~~~~~~~~~~~~~~~~~~

When the project also contains Agentic BPMN, the deployment path attaches
``governanceDsl`` from each governed merging gateway to the Agent diagram linked
from the owning lane. A2A ``flow`` tags bind producer messages to the gateway
that receives them, so a merge owner can dispatch each incoming candidate to the
correct governed merge state. Voting policies bake BESSER's deterministic tally
engine into the owner agent once and reuse it for each governed merge; non-voting
policies use the generated governance instruction directly. If the policy
requires human input, the generated runtime pauses the merge and surfaces the
candidate slate for the human-facing entry agent to complete.


Ports, bind addresses and security
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Bind addresses.** Inside a baked container the websocket and Streamlit
  servers listen on ``0.0.0.0``, because a server bound to ``localhost`` there
  cannot be reached through published ports. (A standalone BAF agent keeps
  ``localhost``; see the ``bind_host`` parameter of the BAF generator.) Saved
  ``configYaml`` settings are kept, except that both hosts are forced to
  ``0.0.0.0`` and the ports are validated.
- **Published ports.** Only human-facing (entry) agents publish ports: the
  Streamlit UI (container ``5000``, host ``5001``) and the websocket server
  (``8765``), or only the websocket for a websocket-platform agent. When two
  entry agents would claim the same host port, the next free one is used.
- **A2A server.** Workers and hybrid agents run BAF's A2A server (container port
  ``8000`` unless the saved config sets another) and peers call it by service
  name on the Compose networks. It is **not** published to the host, and its
  ``POST /a2a`` endpoint is **unauthenticated**: keep the Compose networks
  private and do not publish or expose port ``8000``.
- **LLM fallback.** An A2A agent answers a request whose target state produces
  no result with its LLM, prompted with the first ``LLMReply`` prompt of the
  agent (or a role-based default). An agent without an authored LLM falls back
  to ``LLMOpenAI`` (``gpt-4o-mini``), so set the OpenAI API key in its
  ``config.yaml``. A voting merge whose producers resolve to no running service
  also falls back to a single LLM merge instead of a vote.

Trace Links
-----------

After ``generate()``, ``generator.traced_files`` records which lines of the generated files come from which element
of the deployment model: in ``docker-compose.yml`` the lines of each service (``service``, from its artifact) and of
each node's network (``network``); each ``<service>/Dockerfile`` names its artifact as source; and the traces of the
BAF generator that baked an agent (see :doc:`baf`) are merged under ``<service>/``. Only elements with an ``id``
are recorded, and recording them does not change the generated files. The bridging ``*_link`` networks come from
communication paths, which have no region. The web editor's deployment processor gives every node, artifact,
interface and drawn relationship its editor element id, so a diagram drawn there is traced by element.
``generator.ai_files`` lists the baked files an LLM personalization wrote (``<service>/<file>``), and
``generator.ai_llm`` that LLM: their element traces are left out, and a trace links them by the LLM's AI evidence.
See :doc:`traceable_generator`.
