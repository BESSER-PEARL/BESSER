"""Docker Compose generator — turns a UML DeploymentModel into docker-compose.yml."""
import inspect
import logging
import os
import re
from copy import deepcopy

from jinja2 import Environment

from besser.BUML.metamodel.state_machine.agent import VariableOperationMatcher
from besser.BUML.metamodel.structural import UNLIMITED_MAX_MULTIPLICITY
from besser.BUML.metamodel.uml_component import AgentCategory
from besser.BUML.metamodel.uml_deployment import (
    Artifact,
    CommunicationPath,
    DeploymentComponent,
    DeploymentDependency,
    DeploymentModel,
    DeploymentRelation,
    Locality,
)
from besser.generators import GeneratorInterface
from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.agents.agent_dependencies import baf_dependency_extras
from besser.generators.docker_compose.runtime_config import (
    CONTAINER_BIND_HOST,
    human_listener_ports,
    resolve_runtime_yaml,
)
# Tested tally engine; its source is baked into governed agents.
from besser.generators.agents.baf_version import BAF_VERSION, PYARROW_REQUIREMENT
from besser.generators.agents import governance_engine as _gov_engine
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import trace_source, traced_environment

logger = logging.getLogger(__name__)

# BESSER Agentic Framework release the BAF generator's templates target (see
# besser.generators.agents.baf_version). Baked agent images install it.


# Stereotypes of what an artifact uses but does not run itself: an LLM API, a vector DB, a RAG store.
_CAPABILITY_STEREOTYPES = frozenset({'llm', 'db', 'rag', 'tool', 'skill'})


def _is_service(artifact: Artifact) -> bool:
    """Whether the compose file runs ``artifact``: not a ``DeploymentComponent`` (the manifested Component
    shown on the diagram), and not a capability, which is hosted elsewhere."""
    return (not isinstance(artifact, DeploymentComponent)
            and not _CAPABILITY_STEREOTYPES.intersection(artifact.stereotypes))


def _safe_service_name(name: str) -> str:
    """Convert a deployment element label to a Docker Compose-safe service/network name.

    Applies camelCase → snake_case conversion first, then lowercases everything
    and replaces runs of non-alphanumeric characters with a single underscore.

    Examples: "AgentRuntime" → "agent_runtime", "llm_gateway" → "llm_gateway",
              "LLMEndpoint" → "llm_endpoint", "Code Tester" → "code_tester".
    """
    s = (name or "").strip()
    # Insert underscore between a lowercase/digit and an uppercase (e.g. tR → t_R)
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s)
    # Insert underscore between a run of uppercase and the start of a new word
    # e.g. "LLMEndpoint" → "LLM_Endpoint"
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', s)
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', '_', s).strip('_')
    return s or 'unnamed'


def _yaml_comment_text(text: str):
    """``text`` made safe for a single ``# ...`` YAML comment line, or None if empty.

    Line breaks would end the comment and turn the rest of a user-supplied
    stereotype into YAML, so every line-breaking character becomes a space.
    """
    flattened = ' '.join(text.splitlines()).strip()
    return flattened or None


# Default system prompt when the Agent diagram carries no LLM-reply prompt.
def _default_prompt(name: str, role: str) -> str:
    if role == 'entry':
        return (f"You are {name}, the human-facing coordinator of an agent swarm. "
                f"Delegate the task to your team, then synthesize their results into "
                f"one concise answer for the user.")
    return (f"You are {name}, an agent in a collaborative swarm. Complete the task "
            f"you are given concisely; if you received collaborator inputs, use them.")


def _facing_flags(agent, has_inbound_peer: bool):
    """Decouple the two capabilities the legacy single ``role`` conflated:

    - ``human_facing`` — runs the websocket/Streamlit UI and publishes the host ports.
      AUTHORITATIVE when the backend stamped ``agent._human_facing`` (derived from the
      BPMN start event / a non-agentic inbound flow; see ``_attach_entry_role_to_agents``).
      When the flag is ABSENT (no BPMN, single-diagram, or a unit test) it falls back to
      the legacy heuristic ``not has_inbound_peer`` — i.e. an agent with no inbound A2A
      peer is the entry — so legacy renders stay byte-identical.
    - ``a2a_server`` — has ≥1 inbound A2A peer that resolves to a running service, so it
      must run the headless A2A server on 8000 to receive pushes. Computed from the
      topology exactly as before, independent of ``human_facing``.

    An agent can be BOTH (e.g. a reviewer/coordinator that owns the BPMN start event AND
    owns the governed merge gateways the producers push into): it runs both platforms and
    publishes both port sets. ``role`` is kept (derived) only for back-compat (the legacy
    descriptor key, the bake log line, and the default-prompt framing).
    """
    flag = getattr(agent, '_human_facing', None)
    human_facing = (not has_inbound_peer) if flag is None else bool(flag)
    a2a_server = bool(has_inbound_peer)
    role = 'entry' if human_facing else 'worker'
    return human_facing, a2a_server, role


def _governance_for(agent):
    """The first governance summary stashed on the agent by the backend handler, or None.
    The generator forwards it verbatim; no parsing here.

    Without per-state bindings an agent runs exactly ONE governed merge (one merge/tally
    path in its generated BAF state). If its lane owns more than one governed merging
    gateway, only the first policy is wired, with a visible warning rather than silently
    dropping the rest. The summaries are ordered as the gateways were encountered."""
    blobs = getattr(agent, '_governance', None) or []
    # A per-state-bound agent governs each merge at its own state (`_governance_by_state`
    # → the faithful `_MERGES` dispatch), so nothing is dropped: suppress the legacy
    # "only the first is wired" warning. It still fires for an un-bound multi-gateway agent.
    if len(blobs) > 1 and not getattr(agent, '_governance_by_state', None):
        logger.warning(
            "[governance] agent %r owns %d governed merging gateways but binds none of "
            "them to a merge state, so only the first (%s) is wired. The remaining %d are "
            "dropped — bind each to a state (a2a:in;flow=<gateway>) or split them across "
            "lanes/agents.",
            getattr(agent, 'name', '?'), len(blobs),
            blobs[0].get('policy_type'), len(blobs) - 1)
    return blobs[0] if blobs else None


# bake the WHOLE engine module (not per-function getsource) so the baked copy
# keeps its `import re` + the `_BALLOT_RE` module global that `parse_ballot` depends on.
# The count then runs in-container with no besser/ANTLR import (single source of truth).
_GOV_ENGINE_SRC = inspect.getsource(_gov_engine)
_VOTING_POLICIES = frozenset(("VotingPolicy", "MajorityPolicy", "AbsoluteMajorityPolicy"))


def _governance_star_from(gov, service_names: set, self_id: str):
    """build a governed *voting* merge owner's candidate-vote STAR from an
    EXPLICIT governance summary.

    Returns (peers, to_peers, gov) — `peers`/`to_peers` REPLACE the topology peer set so
    the owner addresses every producer and voter directly; `gov` is the governance summary
    augmented with the producer service list, vote weights, unresolved participants, owner
    flags, the self service id, and the baked engine source. Returns None when `gov` is
    falsy, the policy is non-voting (Leader/Consensus/fallback keep the single-round topology path), OR no producer resolves to a running service (a candidate-selection vote needs
    at least one candidate — degrade to the single-round path).

    PRODUCERS and VOTERS are decoupled:
      * producers = the BPMN branches flowing into the gateway (``gov['producers']``,
        stamped by the backend); each yields one round-1 candidate output;
      * voters    = the policy's own participant list (``gov['participants']``); each casts
        one round-2 ballot.
    The owner produces a candidate only if it is itself a producer (``owner_produces``)
    and votes only if it is itself a participant (``owner_votes``). Either set may include
    the owner; both run in-process, never as a peer.

    This is the per-summary core: ``_governance_star`` calls it with the agent's first/only
    summary (legacy single-merge path); ``_governed_merge_states`` calls it once per bound
    merge state (per-state governance). The frozen tally engine is untouched.
    """
    if not gov:
        return None
    gov = dict(gov)  # copy — never mutate the shared summary on agent._governance
    gov['is_voting'] = gov.get('policy_type') in _VOTING_POLICIES
    if not gov['is_voting']:
        return None

    # Voters — from the policy participant list. weights[service] -> vote weight.
    weights, voter_services, unresolved, owner_votes = {}, [], [], False
    for p in (gov.get('participants') or []):
        svc = _safe_service_name(p.get('name', ''))
        conf = p.get('confidence')
        w = conf if isinstance(conf, (int, float)) and conf > 0 else 1.0
        if not svc:
            continue
        if svc == self_id:
            owner_votes = True
            weights[svc] = w            # owner votes in-process; keep its weight
        elif svc in service_names:
            if svc not in weights:
                weights[svc] = w
                voter_services.append(svc)
        else:
            unresolved.append(p.get('name', svc))   # voter with no service -> visible abstain

    # Producers — from the BPMN flows into the gateway. owner produces in-process.
    producer_services, owner_produces, seen_prod = [], False, set()
    for name in (gov.get('producers') or []):
        svc = _safe_service_name(name)
        if not svc:
            continue
        if svc == self_id:
            owner_produces = True
        elif svc in service_names:
            if svc not in seen_prod:
                seen_prod.add(svc)
                producer_services.append(svc)
        else:
            unresolved.append(name)                 # producing branch with no service

    if not producer_services and not owner_produces:
        # A voting policy that resolves NO candidate producer cannot run a vote; the merge
        # silently degraded to the single-round path before. Surface it: an empty
        # gov['producers'] means the BPMN flow→lane→agent trace found nothing; a non-empty
        # list that still resolves to no service means the producer agent names don't match
        # any deployment artifact/service name.
        logger.warning(
            "[governance] voting policy on %r resolves no candidate producer to a running "
            "service — the vote cannot run, so the merge falls back to a single round. "
            "traced producers=%s | swarm services=%s",
            self_id, gov.get('producers'), sorted(service_names))
        return None     # no candidates possible -> fall back to the single-round merge

    # The owner must reach producers (round 1) and the other voters (round 2): the peer
    # set is their union, minus the owner (it runs both rounds in-process).
    peers, seen_peer = [], set()
    for i, svc in enumerate(producer_services + voter_services):
        if svc in seen_peer:
            continue
        seen_peer.add(svc)
        peers.append({'service': svc, 'kind': None, 'order': i, 'state': ''})

    gov['weights'] = weights
    gov['producer_services'] = producer_services
    gov['owner_produces'] = owner_produces
    gov['owner_votes'] = owner_votes
    gov['unresolved'] = sorted(set(unresolved))
    gov['self_service'] = self_id
    gov['engine_src'] = _GOV_ENGINE_SRC
    return peers, [p['service'] for p in peers], gov


def _governance_star(agent, service_names: set, self_id: str):
    """the per-agent star: build from the agent's first/only governance summary
    (``_governance_for`` → ``blobs[0]``). Thin wrapper over ``_governance_star_from`` for
    the legacy single-merge path; behavior stays byte-identical for that path."""
    return _governance_star_from(_governance_for(agent), service_names, self_id)


def _governed_merge_states(agent, service_names: set, self_id: str) -> list:
    """State-aware governance grouping for per-merge bindings.

    For each merge state bound on ``agent._governance_by_state`` (keyed by the ``"Address merge decision"`` state name; populated by ``_attach_governance_to_agents``
    only when the gateway carries the ``flow=`` binding), compute that state's OWN
    candidate-vote star by REUSING ``_governance_star_from`` — one star per merge state
    instead of one per agent. The frozen tally engine is untouched; each state is just a
    new caller.

    Returns ``[]`` when no per-state binding exists, so legacy/non-bound agents carry no
    ``states`` richness and the live render (which never reads ``states``) stays
    byte-identical. Each entry: ``{name, peers, guards, governance, is_merge}`` where
    ``guards`` are the authored inbound transitions targeting the merge state (the flags),
    surfaced from ``agent._a2a`` for the future faithful render to route on.
    """
    by_state = getattr(agent, '_governance_by_state', None) or {}
    if not by_state:
        return []
    tags = getattr(agent, '_a2a', None) or {}
    inbound = tags.get('inbound', []) if isinstance(tags, dict) else []
    has_slate_stage = any(
        isinstance(condition, VariableOperationMatcher) and condition.var_name == 'candidate_slate_ready'
        for state in agent.states for transition in state.transitions
        for condition in (transition.conditions if isinstance(transition.conditions, (list, tuple))
                          else (transition.conditions,))
    )
    states = []
    for state_name, gov in by_state.items():
        star = _governance_star_from(gov, service_names, self_id)
        peers = star[0] if star is not None else []
        star_gov = star[2] if star is not None else None
        # The non-voting per-state summary still drives a single-round merge at the state,
        # so surface the raw gov (sans engine bake) when the star degrades/declines.
        gov_payload = star_gov if star_gov is not None else dict(gov)
        guards = [
            {'intent': e.get('intent', ''), 'peer': e.get('peer', ''),
             'source_state': e.get('source_state', '')}
            for e in inbound if e.get('target_state') == state_name
        ]
        is_voting = bool(star_gov and star_gov.get('is_voting'))
        # Flat, JSON-safe per-merge config the worker dispatches on at runtime. Emitted into
        # the agent as a Python literal (repr) so bools/None are Python, not JSON, and the
        # frozen tally engine is the only shared piece. Voting-only fields come from the star.
        merge_config = {
            'state': state_name,
            'policy_type': gov_payload.get('policy_type'),
            'ratio': gov_payload.get('ratio'),
            'is_voting': is_voting,
            'requires_human': bool(gov_payload.get('requires_human')),
            'instruction': gov_payload.get('instruction') or '',
            'summary': gov_payload.get('summary') or '',
            'weights': (star_gov.get('weights') if star_gov else {}) or {},
            'producers': (star_gov.get('producer_services') if star_gov else []) or [],
            'owner_produces': bool(star_gov and star_gov.get('owner_produces')),
            'owner_votes': bool(star_gov and star_gov.get('owner_votes')),
            'unresolved': (star_gov.get('unresolved') if star_gov else []) or [],
            'self': (star_gov.get('self_service') if star_gov else self_id),
        }
        candidate_policy = gov.get('candidate_policy')
        if has_slate_stage and is_voting and candidate_policy and gov_payload.get('requires_human'):
            merge_config['candidate_policy'] = {
                **candidate_policy,
                'participants': {
                    participant: {**voter, 'service': _safe_service_name(participant)}
                    for participant, voter in candidate_policy['participants'].items()
                },
            }
        states.append({
            'name': state_name,
            # The owner dispatches an incoming PUSH message to this block when the producer's
            # `target_gateway` equals merge_key (the binding gateway id stamped at attach).
            'merge_key': gov.get('gateway_id'),
            'guard_intent': guards[0]['intent'] if guards else '',
            'peers': peers,
            'guards': guards,
            'governance': gov_payload,
            'is_voting': is_voting,
            'is_merge': True,
            'merge_config': merge_config,
            'merge_config_py': repr(merge_config),
        })
    return states


def _merge_sends_for(agent, service_names: set, self_id: str) -> list:
    """The ordered, non-deduped list of this agent's outbound governed-merge edges
    that feed a governed gateway (``target_gateway`` stamped at attach). Each is one stage of
    the faithful pipeline: the producer threads the task through them in turn, tagging each
    PUSH with its gateway so the owner runs that merge and returns the merged result, which
    feeds the next stage. Deduping by service (as ``peers`` does) would collapse two merges
    to the same owner into one — exactly what this list avoids. Empty for legacy agents
    (no ``target_gateway`` on any edge) → the pipeline render stays dormant + byte-identical.
    """
    tags = getattr(agent, '_a2a', None) or {}
    sends = []
    for edge in (tags.get('outbound', []) if isinstance(tags, dict) else []):
        gw = edge.get('target_gateway')
        if not gw:
            continue
        svc = _resolve_peer_service(edge, service_names)
        if svc and svc != self_id:
            sends.append({'service': svc, 'target_gateway': gw, 'kind': edge.get('kind'),
                          'order': edge.get('order', UNLIMITED_MAX_MULTIPLICITY),
                          'state': edge.get('state', '')})
    sends.sort(key=lambda s: s['order'])
    return sends


def _union_merge_state_peers(descriptor: dict) -> None:
    """DNS reachability: the agent must resolve every per-state peer even
    though ``_fanout(only=…)`` slices the fan-out per merge state at runtime. Union the
    per-state peer sets (from ``descriptor['states']``) onto the descriptor peer list,
    deduped and order-preserving. No-op when there are no bound merge states (legacy/non-bound
    agents), so the live render stays byte-identical."""
    states = descriptor.get('states') or []
    if not states:
        return
    peers = descriptor.setdefault('peers', [])
    seen = {p['service'] for p in peers}
    order = len(peers)
    for st in states:
        for p in st.get('peers', []):
            if p['service'] in seen:
                continue
            seen.add(p['service'])
            merged = dict(p)
            merged['order'] = order
            order += 1
            peers.append(merged)
    descriptor['to_peers'] = [p['service'] for p in peers]


def _prefer_ui_single_merge_governance(descriptor: dict, explicit_human_facing: bool,
                                       agent=None) -> None:
    """Use topology-only UI governance when no authored merge state can be bound."""
    states = descriptor.get('states') or []
    governance = descriptor.get('governance') or {}
    if not explicit_human_facing:
        return
    if descriptor.get('merge_sends'):
        return
    if len(states) != 1:
        return
    if not governance.get('is_voting'):
        return
    if agent is not None and any(st.name == states[0]['name'] for st in agent.states):
        return
    descriptor['states'] = []


def _first_llm_prompt(agent, skip_boundary_states: bool):
    """The prompt of the first LLMReply found on a state, else None.

    ``skip_boundary_states`` ignores the ``to_<peer>`` / ``from_<peer>`` states of the
    naming convention, which only hand messages over.
    """
    prompt = None
    for st in agent.states:
        if skip_boundary_states and st.name.startswith(('to_', 'from_')):
            continue
        actions = st.body.actions if st.body else None
        if actions and actions[0].__class__.__name__ == 'LLMReply':
            prompt = actions[0].prompt or prompt
    return prompt


def _complete_descriptor(descriptor: dict, agent, service_names: set, self_id: str) -> dict:
    """Add the governance / merge-state wiring shared by both descriptor sources.

    - a governed voting merge addresses the policy participant star, not the BPMN
      peers, so the star overrides the peer set and carries weights + engine;
    - per-merge-state governance (``states``) and the ordered governed-merge sends
      (``merge_sends``) are attached, and every per-state peer stays resolvable;
    - the tally engine source is baked once for an agent that owns a governed merge
      or initiates a governed pipeline;
    - ``has_merge_targets`` tells the template whether outbound pushes must be tagged
      with the gateway they feed.

    For an agent with no governance every addition is empty, so its render is unchanged.
    """
    name = agent.name
    descriptor['prompt'] = descriptor['prompt'] or _default_prompt(name, descriptor['role'])
    descriptor['governance'] = _governance_for(agent)
    descriptor['greeting'] = f"Hi! I'm {name}. Give me a task for the team."
    star = _governance_star(agent, service_names, self_id)
    if star is not None:
        descriptor['peers'], descriptor['to_peers'], descriptor['governance'] = star
    descriptor['states'] = _governed_merge_states(agent, service_names, self_id)
    descriptor['candidate_selection'] = any(s['merge_config'].get('candidate_policy') for s in descriptor['states'])
    _union_merge_state_peers(descriptor)
    descriptor['merge_sends'] = _merge_sends_for(agent, service_names, self_id)
    _prefer_ui_single_merge_governance(descriptor, getattr(agent, '_human_facing', None) is True, agent)
    if descriptor['states'] or descriptor['merge_sends']:
        descriptor['engine_src'] = _GOV_ENGINE_SRC
    descriptor['has_merge_targets'] = bool(descriptor['merge_sends']) or any(
        p.get('target_gateway') for p in descriptor.get('peers', []))
    return descriptor


def _a2a_descriptor(agent, service_names: set, self_service: str = None) -> dict:
    """Classify a baked agent for A2A wiring from its boundary states.

    - `to_<peer>` / `from_<peer>` states name a peer; `_safe_service_name(suffix)`
      is matched against the swarm's service names. Peers NOT in `service_names`
      (e.g. a non-agentic `from_<Human>` handoff) are ignored -- that's how the
      entry stays the entry despite an inbound boundary.
    - human_facing / a2a_server flags (see ``_facing_flags``): ``a2a_server`` iff it has
      >=1 inbound peer that IS a service; ``human_facing`` is authoritative from
      ``agent._human_facing`` (the BPMN start-event derivation) and falls back to the
      "no inbound peer => entry" heuristic when the flag is absent. ``role`` is derived
      from it. An agent can be BOTH (a human-facing merge owner).
    - prompt = the first LLMReply prompt found on a non-boundary state, else a default.
    """
    # `self_service` is the artifact's service name (passed by the bake loop), so a
    # self-referential `from_<self>` boundary (the editor labels a lane's own start
    # handoff with the lane's name) does NOT count as an inbound peer. Standalone
    # callers (tests) fall back to the agent name's safe form.
    self_id = self_service or _safe_service_name(agent.name)
    to_peers, from_peers = [], []
    for st in agent.states:
        if st.name.startswith('to_'):
            peer = _safe_service_name(st.name[3:])
            if peer in service_names and peer != self_id:
                to_peers.append(peer)
        elif st.name.startswith('from_'):
            peer = _safe_service_name(st.name[5:])
            if peer in service_names and peer != self_id:
                from_peers.append(peer)
    human_facing, a2a_server, role = _facing_flags(agent, bool(from_peers))
    sorted_peers = sorted(set(to_peers))
    descriptor = {
        'role': role,
        'human_facing': human_facing,
        'a2a_server': a2a_server,
        'agent_id': self_id,
        'to_peers': sorted_peers,
        # The convention carries no edge kind, so every peer renders as a plain
        # channel (kind=None): a broadcast fan-out.
        'peers': [{'service': p, 'kind': None, 'order': i, 'state': ''}
                  for i, p in enumerate(sorted_peers)],
        'source': 'convention',
        'outbound_edges': [
            {'service': _safe_service_name(st.name[3:]), 'state': st.name, 'kind': None}
            for st in agent.states if st.name.startswith('to_')
            and _safe_service_name(st.name[3:]) in sorted_peers
        ],
        'inbound_edges': [
            {'service': _safe_service_name(st.name[5:]), 'target_state': st.name}
            for st in agent.states if st.name.startswith('from_')
            and _safe_service_name(st.name[5:]) in from_peers
        ],
        'prompt': _first_llm_prompt(agent, skip_boundary_states=True),
    }
    return _complete_descriptor(descriptor, agent, service_names, self_id)


def _resolve_peer_service(edge: dict, service_names: set):
    """Map an a2a edge's (ref|peer) to a swarm service name, else None.

    `ref` (the peer's AgentDiagram UUID) is the authoritative link, but the bake loop
    keys services by `_safe_service_name(artifact.name)`, not by UUID — so unless a
    {uuid → svc} index is threaded in, address by `peer` name, matching how
    `_a2a_descriptor` already resolves to_/from_ peers. `ref` is recorded on the edge
    for traceability and future UUID-keyed addressing.
    """
    peer = _safe_service_name(edge.get("peer", ""))
    return peer if peer in service_names else None


def _a2a_descriptor_from_tags(agent, service_names: set, self_service: str = None) -> dict:
    """Build an A2A descriptor from the ``agent._a2a`` tags -- the preferred path.

    Same contract as ``_a2a_descriptor`` plus ``peers`` (ordered, with kind) and
    ``inbound`` for the per-kind template. Peers not in `service_names` (dangling
    ref/name) are dropped, like the convention's ``from_<Human>`` handoff.
    """
    tags = agent._a2a
    self_id = self_service or _safe_service_name(agent.name)

    peers, seen = [], set()                       # ordered, deduped, self-filtered
    for edge in tags.get('outbound', []):         # already order-sorted by the parser
        svc = _resolve_peer_service(edge, service_names)
        if svc and svc != self_id and svc not in seen:
            seen.add(svc)
            peers.append({'service': svc, 'kind': edge.get('kind'),
                          'order': edge.get('order', UNLIMITED_MAX_MULTIPLICITY),
                          'state': edge.get('state', ''),
                          'flow': edge.get('flow'),
                          # The governed gateway this outbound edge feeds (stamped from
                          # the BPMN flow -> gateway map); the producer tags its PUSH
                          # message with it so the owner routes to the right merge
                          # state. None for non-merge edges.
                          'target_gateway': edge.get('target_gateway')})

    inbound_peers = {
        _resolve_peer_service(e, service_names)
        for e in tags.get('inbound', [])
    } - {None, self_id}
    human_facing, a2a_server, role = _facing_flags(agent, bool(inbound_peers))
    descriptor = {
        'role': role,
        'human_facing': human_facing,
        'a2a_server': a2a_server,
        'agent_id': self_id,
        'to_peers': [p['service'] for p in peers],
        'peers': peers,
        'inbound': sorted(inbound_peers),
        'source': 'tags',
        # Keep every authored edge: the service-deduped topology list cannot
        # represent two sends to the same peer at different states.
        'outbound_edges': [dict(e, service=_resolve_peer_service(e, service_names))
                           for e in tags.get('outbound', [])
                           if _resolve_peer_service(e, service_names) not in (None, self_id)],
        'inbound_edges': [dict(e, service=_resolve_peer_service(e, service_names))
                          for e in tags.get('inbound', [])
                          if _resolve_peer_service(e, service_names) not in (None, self_id)],
        'prompt': _first_llm_prompt(agent, skip_boundary_states=False),
    }
    return _complete_descriptor(descriptor, agent, service_names, self_id)


def _descriptor_for(agent, service_names: set, service: str) -> dict:
    """Explicit editor ``a2a:`` tags win; otherwise the ``to_``/``from_`` state convention."""
    if getattr(agent, '_a2a', None):
        return _a2a_descriptor_from_tags(agent, service_names, self_service=service)
    return _a2a_descriptor(agent, service_names, self_service=service)


class DockerComposeGenerator(GeneratorInterface):
    """Generate a docker-compose.yml from a UML DeploymentModel.

    Maps UML Deployment elements to Compose services and networks following
    the deployment-to-Compose mapping:

    - Artifact → service (locality decides ``build:`` vs ``image:``)
    - DeploymentRelation.multiplicity.max → ``deploy.replicas`` (when > 1)
    - Node → named network under ``networks:``
    - CommunicationPath → bridging ``<a>_<b>_link`` network both nodes join
    - DeploymentDependency (Artifact → Artifact) → ``depends_on:``
    - Interface / InterfaceProvided / InterfaceRequired → not mapped
    - DeploymentComponent → not a service (it is the Component an Artifact
      manifests, shown on the diagram)

    ``Artifact.manifests`` is emitted as a ``# manifests:`` comment only; it is
    not resolved against the Component model.

    Tracing: ``traced_files`` holds ``docker-compose.yml`` with the lines of each service (its artifact) and
    network (its node), each ``<service>/Dockerfile`` with its artifact as source, and the traces of each
    baked agent's :class:`BAFGenerator` under ``<service>/``. The traces of a baked file an LLM
    personalization wrote are left out and the file is listed in ``ai_files`` instead.

    Raises:
        ValueError: (from ``generate``) when two artifacts normalise to the same
            Compose service name, or, when agent models are supplied, when an
            agent artifact has no Agent diagram to bake its build context from.
    """

    def __init__(self, model: DeploymentModel, output_dir: str = None,
                 agent_models_by_id: dict = None,
                 agent_configs_by_id: dict = None,
                 agent_config_yamls_by_id: dict = None):
        super().__init__(model, output_dir)
        # {AgentDiagram id → BUML Agent model}, supplied by the project-level
        # router handler. None on the single-diagram path, in which case no
        # build contexts are baked (compose-only behavior).
        self.bakes_agents = agent_models_by_id is not None
        self.agent_models_by_id = agent_models_by_id or {}
        self.agent_configs_by_id = deepcopy(agent_configs_by_id or {})
        self.agent_config_yamls_by_id = dict(agent_config_yamls_by_id or {})
        self._runtime_by_service = {}
        # The model elements the last _build_view turned into each service / network, by compose name.
        self._service_elements = {}
        self._network_elements = {}

    def generate(self):
        file_path = self.build_generation_path(file_name="docker-compose.yml")
        templates_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "templates"
        )
        env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True)
        # entry/human-facing — the set whose service publishes host ports + runs the UI;
        # a2a_servers — the set whose service runs the A2A server (≥1 inbound peer). The two
        # are decoupled: a hybrid (a human-facing merge owner) is in BOTH.
        self._check_agent_build_contexts()
        human_facing_services, a2a_server_services = self._compute_service_flags()
        self._prepare_runtime_configs(human_facing_services)
        services, networks = self._build_view(self.model, human_facing_services)
        template = env.get_template("docker-compose.yml.j2")
        self._write_traced("docker-compose.yml", template.render(
            services=services, networks=networks,
            service_elements=self._service_elements, network_elements=self._network_elements))
        logger.info("docker-compose.yml generated at %s", file_path)
        # Bake a BAF build context per resolvable agentic LOCAL artifact.
        self._bake_agent_contexts(env, human_facing_services, a2a_server_services)

    def _check_agent_build_contexts(self) -> None:
        """Reject agent artifacts whose ``build:`` context could not be baked.

        A LOCAL agent artifact is emitted as ``build: ./<service>``. When agent
        models are supplied, that folder is baked from the artifact's Agent
        diagram; without one the compose file would point at a missing folder.
        An artifact is an agent when it carries ``agent_model_ref`` or manifests
        a ``DeploymentComponent`` with an agent-category stereotype.
        """
        if not self.bakes_agents:
            return
        agent_tokens = {c.value for c in AgentCategory if c is not AgentCategory.NONE}
        agentic = {
            id(rel.source)
            for rel in self.model.relationships
            if isinstance(rel, DeploymentDependency)
            and isinstance(rel.source, Artifact)
            and isinstance(rel.target, DeploymentComponent)
            and agent_tokens.intersection(rel.target.stereotypes)
        }
        missing = [
            art.name
            for art in sort_by_timestamp(self.model.all_artifacts())
            if art.locality == Locality.LOCAL
            and not isinstance(art, DeploymentComponent)
            and (art.agent_model_ref or id(art) in agentic)
            and art.agent_model_ref not in self.agent_models_by_id
        ]
        if missing:
            names = ", ".join(f"'{name}'" for name in missing)
            raise ValueError(
                f"No Agent diagram found for {names}. Open the agent's lane in the BPMN "
                f"diagram and use 'Define agent behavior' before generating Docker Compose."
            )

    def _agent_artifacts(self) -> list:
        """``(artifact, ref, agent)`` for every artifact that gets a baked BAF agent.

        The single filter every agent loop uses: a LOCAL deployable Artifact (not a
        ``DeploymentComponent``) whose ``agent_model_ref`` resolves to an Agent
        diagram of the project. Unresolvable references are logged and skipped.
        Ordered by timestamp, so the host-port allocation is deterministic.
        """
        result = []
        for art in sort_by_timestamp(self.model.all_artifacts()):
            if (art.locality != Locality.LOCAL or isinstance(art, DeploymentComponent)
                    or not art.agent_model_ref):
                continue
            agent = self.agent_models_by_id.get(art.agent_model_ref)
            if agent is None:
                logger.warning(
                    "[docker_compose] artifact '%s' references agent '%s' but no "
                    "matching AgentDiagram was found; skipping its build context.",
                    art.name, art.agent_model_ref)
                continue
            result.append((art, art.agent_model_ref, agent))
        return result

    def _prepare_runtime_configs(self, entry_services: set) -> None:
        """Resolve per-service settings and allocate distinct human-facing host ports."""
        self._runtime_by_service = {}
        used_host_ports = set()
        for art, ref, agent in self._agent_artifacts():
            service = _safe_service_name(art.name)
            config = deepcopy(self.agent_configs_by_id.get(ref))
            config_yaml, ports = resolve_runtime_yaml(self.agent_config_yamls_by_id.get(ref))
            published = []
            if service in entry_services:
                for preferred_host, container_port in human_listener_ports(agent, config, ports):
                    host = preferred_host
                    while host in used_host_ports:
                        host += 1
                    if host > 65535:
                        raise ValueError('No available generated host port for agent UI')
                    used_host_ports.add(host)
                    published.append(f'{host}:{container_port}')
            self._runtime_by_service[service] = {
                'config': config, 'config_yaml': config_yaml,
                'a2a_port': ports['a2a'], 'published_ports': published,
            }

    def _bake_agent_contexts(self, env: Environment, entry_services: set = None,
                             a2a_server_services: set = None) -> None:
        """For each LOCAL Artifact carrying a resolvable ``agent_model_ref``,
        bake a build context (``<output_dir>/<svc_name>/``) containing the BAF
        ``agent.py`` + ``config.yaml`` (via BAFGenerator) and a ``Dockerfile``.

        The directory name is ``_safe_service_name(art.name)`` — identical to the
        ``build: ./<svc_name>`` the compose emits for this artifact, so the two
        line up. No-ops when ``agent_models_by_id`` is empty (single-diagram
        path). LOCAL artifacts with no/unresolvable ref are skipped (logged).
        """
        if not self.agent_models_by_id:
            return
        base_dir = os.path.dirname(
            self.build_generation_path(file_name="docker-compose.yml")
        )
        dockerfile_tpl = env.get_template("Dockerfile.j2")

        agent_artifacts = self._agent_artifacts()
        # The swarm's service names, so peer boundary states resolve to real
        # services (and non-service handoffs like `from_<Human>` are ignored).
        service_names = {_safe_service_name(art.name) for art, _, _ in agent_artifacts}

        for art, ref, agent in agent_artifacts:
            svc_name = _safe_service_name(art.name)
            ctx_dir = os.path.join(base_dir, svc_name)
            os.makedirs(ctx_dir, exist_ok=True)

            # Extend the normal BAF render with the resolved A2A topology. THIS
            # service's name is passed so a `from_<self>` boundary cannot demote the
            # entry to a worker.
            descriptor = _descriptor_for(agent, service_names, svc_name)
            # A service that runs NO A2A server has nothing listening for /a2a — any peer
            # edge pointing at it always "Connection refused"s. Drop those services from
            # every agent's peers. A PURE entry (human-facing, no inbound peers) is such a
            # service; but a HYBRID (human-facing AND a2a_server — e.g. a merge owner that
            # also owns the BPMN start event) DOES listen, so it must NOT be dropped. Hence
            # the drop is keyed on "no A2A server", not on "is human-facing": in a legacy
            # render (no hybrids) the two sets coincide, so this stays byte-identical.
            no_server = service_names - (a2a_server_services or set())
            if no_server:
                descriptor['peers'] = [p for p in descriptor.get('peers', [])
                                       if p.get('service') not in no_server]
                descriptor['to_peers'] = [s for s in descriptor.get('to_peers', [])
                                          if s not in no_server]
                for key in ('outbound_edges', 'merge_sends'):
                    descriptor[key] = [e for e in descriptor.get(key, [])
                                       if e.get('service') not in no_server]
            has_boundaries = bool(descriptor['to_peers']) or descriptor['a2a_server']
            descriptor['peer_ports'] = {
                service: runtime['a2a_port']
                for service, runtime in sorted(self._runtime_by_service.items())
            }
            runtime = self._runtime_by_service[svc_name]
            baf = BAFGenerator(
                agent,
                output_dir=ctx_dir,
                config=runtime['config'],
                config_yaml=runtime['config_yaml'],
                a2a_descriptor=descriptor if has_boundaries else None,
                deployment_component_metadata=True,
                bind_host=CONTAINER_BIND_HOST,
            )
            baf.generate()
            # A file the agent's LLM personalization wrote joins ai_files, without its regions.
            self._merge_traced_files(baf, svc_name)
            if has_boundaries:
                logger.info("[docker_compose] A2A-wired (%s): %s -> to_peers=%s",
                            descriptor['role'], svc_name, descriptor['to_peers'])

            # Dockerfile referencing the agent script (name unchanged).
            agent_script = f"{agent.name}.py"
            with open(os.path.join(ctx_dir, agent_script), encoding="utf-8") as f:
                dependency_extras = baf_dependency_extras(f.read())
            self._write_traced(f"{svc_name}/Dockerfile", dockerfile_tpl.render(
                agent_script=agent_script, dependency_extras=dependency_extras, baf_version=BAF_VERSION,
                pyarrow_requirement=PYARROW_REQUIREMENT),
                trace_source(art, "Dockerfile.j2#dockerfile"))
            logger.info("[docker_compose] baked build context: %s", ctx_dir)

    def _compute_service_flags(self) -> tuple:
        """Return ``(human_facing_services, a2a_server_services)`` — the two decoupled
        capability sets, keyed by service name.

        - ``human_facing_services`` — agents that run the websocket/Streamlit UI and get
          the published host ports. Authoritative via ``agent._human_facing`` (the BPMN
          start-event derivation); falls back to the legacy no-inbound-peer heuristic.
        - ``a2a_server_services`` — agents that run the headless A2A server (≥1 inbound
          peer). Used to decide which peer edges are reachable (the bake-loop drop).

        Mirrors the LOCAL+resolvable filter in _bake_agent_contexts(). When
        agent_models_by_id is empty (single-diagram path) returns two empty sets.

        Emits a generation-time warning when there ARE resolvable agentic services but NONE
        is human-facing — a closed worker-only swarm has no user-facing trigger: nothing
        publishes a port and nothing initiates (check the BPMN has a start event in an
        agentic lane).
        """
        if not self.agent_models_by_id:
            return set(), set()
        agent_artifacts = self._agent_artifacts()
        service_names = {_safe_service_name(art.name) for art, _, _ in agent_artifacts}
        human_facing: set = set()
        a2a_servers: set = set()
        for art, _, agent in agent_artifacts:
            svc = _safe_service_name(art.name)
            # Same descriptor source as the bake loop, so the split (and the
            # published ports) agree with what is baked.
            descriptor = _descriptor_for(agent, service_names, svc)
            if descriptor['human_facing']:
                human_facing.add(svc)
            if descriptor['a2a_server']:
                a2a_servers.add(svc)
        if agent_artifacts and not human_facing:
            logger.warning(
                "[a2a] no entry/human-facing agent derived — the swarm has no user-facing "
                "trigger; check the BPMN has a start event in an agentic lane")
        return human_facing, a2a_servers

    def _build_view(self, model: DeploymentModel,
                    entry_services: set = None) -> tuple:
        """Resolve the metamodel into ordered dicts the template renders.

        Doing the graph walk here keeps the template declarative and lets tests
        assert on the view dicts directly.  Returns ``(services, networks)`` —
        plain-dict lists, deterministic order via ``sort_by_timestamp``.
        """
        all_artifacts = list(sort_by_timestamp(model.all_artifacts()))
        all_nodes = list(sort_by_timestamp(model.all_nodes()))
        all_rels = list(sort_by_timestamp(model.relationships))

        node_to_net = {id(n): _safe_service_name(n.name) for n in all_nodes}

        # ----- Pass 1: artifact → set of node python-ids it's deployed on ---
        # Sources: explicit DeploymentRelations AND containment (parent).
        art_nodes_map: dict = {id(a): set() for a in all_artifacts}

        for rel in all_rels:
            if isinstance(rel, DeploymentRelation):
                src_key = id(rel.source)
                if src_key in art_nodes_map:
                    art_nodes_map[src_key].add(id(rel.target))

        for art in all_artifacts:
            if art.parent is not None:
                art_nodes_map[id(art)].add(id(art.parent))

        # ----- Pass 2: networks per artifact (from node membership) ----------
        art_nets: dict = {id(a): [] for a in all_artifacts}

        def _add_net(art_key: int, net: str) -> None:
            if net not in art_nets[art_key]:
                art_nets[art_key].append(net)

        for art in all_artifacts:
            for node_id in art_nodes_map[id(art)]:
                net = node_to_net.get(node_id)
                if net:
                    _add_net(id(art), net)

        # ----- Pass 3: replicas from DeploymentRelation.multiplicity ---------
        art_replicas: dict = {}
        for rel in all_rels:
            if isinstance(rel, DeploymentRelation):
                src_key = id(rel.source)
                if src_key not in art_replicas:
                    mult = rel.multiplicity
                    # "*" sets no upper bound: run as many as the model asks for at least.
                    replicas = mult.min if mult.max == UNLIMITED_MAX_MULTIPLICITY else mult.max
                    if replicas > 1:
                        art_replicas[src_key] = replicas

        # ----- Pass 4a: DeploymentDependency → depends_on -------------------
        # source depends_on target (source must start after target is running).
        art_depends: dict = {id(a): [] for a in all_artifacts}
        for rel in all_rels:
            if isinstance(rel, DeploymentDependency):
                if isinstance(rel.source, Artifact) and isinstance(rel.target, Artifact):
                    # Compose refuses a depends_on that names no service. A DeploymentComponent
                    # (the Artifact -> Component manifest arrow) may also share the artifact's
                    # name and become a self-reference; those are skipped too.
                    if not _is_service(rel.target):
                        continue
                    svc_target = _safe_service_name(rel.target.name)
                    if svc_target == _safe_service_name(rel.source.name):
                        continue
                    deps = art_depends[id(rel.source)]
                    if svc_target not in deps:
                        deps.append(svc_target)

        # ----- Pass 5: CommunicationPath → bridging networks ----------------
        cp_nets: list = []
        seen_cp: set = set()
        for rel in all_rels:
            if isinstance(rel, CommunicationPath):
                src_id = id(rel.source)
                tgt_id = id(rel.target)
                src_net = node_to_net.get(src_id, _safe_service_name(rel.source.name))
                tgt_net = node_to_net.get(tgt_id, _safe_service_name(rel.target.name))
                link = f"{src_net}_{tgt_net}_link"
                if link not in seen_cp:
                    seen_cp.add(link)
                    cp_nets.append(link)
                for art in all_artifacts:
                    if (src_id in art_nodes_map[id(art)]
                            or tgt_id in art_nodes_map[id(art)]):
                        _add_net(id(art), link)

        # ----- Build service dicts -------------------------------------------
        _entry = entry_services or set()

        services = []
        service_owner: dict = {}
        for art in all_artifacts:
            if not _is_service(art):
                continue

            svc_name = _safe_service_name(art.name)
            if svc_name in service_owner:
                raise ValueError(
                    f"Artifacts '{service_owner[svc_name]}' and '{art.name}' both map to "
                    f"the Docker Compose service name '{svc_name}'; rename one of them."
                )
            service_owner[svc_name] = art.name
            art_key = id(art)

            if art.locality == Locality.LOCAL:
                build = f"./{svc_name}"
                image = None
                is_hybrid = False
            elif art.locality == Locality.EXTERNAL:
                build = None
                image = f"{svc_name}:latest"
                is_hybrid = False
            else:  # HYBRID
                build = None
                image = f"{svc_name}:latest"
                is_hybrid = True

            self._service_elements[svc_name] = art
            services.append({
                'name': svc_name,
                'build': build,
                'image': image,
                'is_hybrid': is_hybrid,
                'networks': art_nets.get(art_key, []),
                'replicas': art_replicas.get(art_key),
                'depends_on': art_depends.get(art_key, []),
                'ports': (self._runtime_by_service[svc_name]['published_ports']
                          if svc_name in self._runtime_by_service else
                          (['5001:5000', '8765:8765'] if svc_name in _entry else [])),
                'stereotypes': _yaml_comment_text(', '.join(art.stereotypes)),
                'manifests': _yaml_comment_text(', '.join(art.manifests)),
            })

        # ----- Build network dicts ------------------------------------------
        seen_nets: set = set()
        networks = []
        for node in all_nodes:
            net_name = node_to_net[id(node)]
            if net_name not in seen_nets:
                seen_nets.add(net_name)
                kind_comment = f"  # kind: {node.kind.value}" if node.kind else ""
                self._network_elements[net_name] = node
                networks.append({'name': net_name, 'kind_comment': kind_comment})
        for link in cp_nets:
            if link not in seen_nets:
                seen_nets.add(link)
                networks.append({'name': link, 'kind_comment': ""})

        return services, networks
