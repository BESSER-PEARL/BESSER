import ast
import copy
import logging
import os
import textwrap
from collections import defaultdict
from enum import Enum
from typing import Optional

from jinja2 import Environment
import json
import keyword
import re
import tempfile

from besser.BUML.metamodel.state_machine.agent import (
    RAG, Agent, AgentState, Auto, GUIReplyAction, Intent, IntentMatcher, LLMWrapper, RAGReply,
    SimpleIntentClassifierConfiguration, llm_provider_key,
)
from besser.BUML.metamodel.state_machine.state_machine import Body, Condition, CustomCodeAction, Transition
from besser.utilities.app_name import readable_name
from besser.utilities.template_escaping import register_escaping_filters, shell_word
from besser.BUML.metamodel.structural import Method
from besser.BUML.metamodel.traceability import LLM
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import InvalidIdentifierError, path_inside

from besser.generators.agents.agent_dependencies import baf_requirements
from besser.generators.agents.agent_personalization import (
    DEFAULT_OPENAI_MODEL, configure_agent, flatten_agent_config_structure, is_on_telegram, personalization_uses_llm,
)
from besser.generators.agents.coding_agent_guide import CODING_AGENT_GUIDE
from besser.generators.agents.deployment_components import materialize_deployment_components
from besser.generators.agents.module_names import (
    any_condition, condition_argument, defined_function, equals_a_value, module_problems, names_read,
    needs_set_variable, resource_variables,
    takes_params,  # noqa: F401 (imported from here by others)
)

# BESSER utilities
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.common import identifier_part, safe_var_name
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.generation_trace import extract_trace_regions, trace_source, traced_environment
from besser.utilities.path_utils import normalize_relative_path

logger = logging.getLogger(__name__)


def llm_variables(agent: Agent) -> dict[str, str]:
    """The variable of each LLM of ``agent`` in the generated module, by its name (see ``resource_variables``)."""
    return resource_variables(agent)["llm"]


def api_key_of(llm: LLMWrapper) -> Optional[tuple[str, str, str]]:
    """Whose API key ``llm`` needs, and where BAF reads it: the section under ``nlp`` in ``config.yaml`` and the field.
    None for a model that runs on the user's computer."""
    provider = llm_provider_key(llm)
    if provider in ("ollama", "huggingface"):
        return None
    if provider == "huggingface_api":
        return "Hugging Face", "huggingface", "token"
    return type(llm).__name__.removeprefix("LLM"), provider, "api_key"


def embeds_with_openai(rag: RAG) -> bool:
    """Whether the generated agent embeds the documents of ``rag`` with OpenAI, which needs its key."""
    return not (rag.vector_store and rag.vector_store.embedding_provider == "ollama")


# Keys that represent personalization content. These mirror the structured
# sections in ``default_config.json`` (``presentation`` + ``modality``) plus
# their flattened equivalents produced by ``flatten_agent_config_structure``.
# Presence of any of these in the config warrants running the personalization
# pipeline (``configure_agent`` + ``personalized_agent_model.py`` emission).
# System-level runtime settings (platform, LLM, intent recognition, languages,
# API key) do NOT appear here — they are applied via normal template rendering.
# Inverting the check (allowlist personalization keys instead of denying
# system keys) prevents typo'd system keys from silently triggering the
# personalization pass.
_PERSONALIZATION_CONFIG_KEYS = frozenset({
    # Structured top-level sections (post-flatten still kept as keys on the
    # original dict by ``flatten_agent_config_structure``).
    "presentation",
    "modality",
    "content",
    # Flattened presentation fields.
    "agentLanguage",
    "agentStyle",  # Legacy saved configuration
    "conversationalTone",
    "explanationStyle",
    "languageComplexity",
    "sentenceLength",
    "interfaceStyle",
    "voiceStyle",
    "avatar",
    "useAbbreviations",
    # Flattened modality fields.
    "inputModalities",
    "outputModalities",
    # Flattened content fields (user-profile-driven reply rewriting).
    "adaptContentToUserProfile",
    "userProfileName",
    "userProfileModel",
})


def _config_has_personalization_content(config) -> bool:
    """Return True when ``config`` contains fields that warrant running the
    personalization pass (``configure_agent`` + ``personalized_agent_model.py``
    emission). A config with only system-level runtime settings does not.
    """
    if not config or not isinstance(config, dict):
        return False
    if config.get("personalizationMapping"):
        return True
    if config.get("personalizationrules"):
        return True
    for key in config:
        if key in _PERSONALIZATION_CONFIG_KEYS:
            return True
    return False


def json_literal(value, indent: int = 2) -> str:
    r"""JSON for a ``json.loads(r'''...''')`` literal in generated code.

    Unlike Jinja's ``tojson`` it keeps ``<``, ``>`` and ``&`` readable (``age > 65``,
    not ``age \u003e 65``); only ``'`` is escaped, so the raw string cannot close early.
    """
    return json.dumps(value, indent=indent, ensure_ascii=False).replace("'", r"\u0027")


def extract_braced_vars(template: str) -> list[str]:
    """Return the unique ``{identifier}`` placeholders of *template*, in order of first appearance.

    Used by the agent template to emit one ``session.get(...)`` substitution per
    session variable referenced in a message or prompt.

    Args:
        template (str): Message or prompt text; ``None`` is treated as empty.

    Returns:
        list[str]: Placeholder names without braces, e.g. ``["name", "user_message"]``.
    """
    return list(dict.fromkeys(re.findall(r'\{(\w+)\}', template or '')))


_SQL_ITEM_HEADER = re.compile(r'^(\s*)-\s+[\w-]+\s*:\s*$')
_SQLITE_DIALECT = re.compile(r'^\s*dialect\s*:\s*["\']?sqlite')
_FILE_KEY = re.compile(r'^\s*file\s*:')
_DATABASE_KEY = re.compile(r'^(\s*)database(\s*:)')


def sqlite_database_to_file(config_yaml: str) -> str:
    """Rename ``database:`` to ``file:`` in sqlite ``db.sql`` entries of *config_yaml*.

    BAF reads a sqlite path from ``file``; older editor builds wrote ``database``.
    """
    lines = config_yaml.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        header = _SQL_ITEM_HEADER.match(lines[i])
        i += 1
        if not header:
            continue
        start = i
        while i < len(lines) and (not lines[i].strip() or
                                  len(lines[i]) - len(lines[i].lstrip()) > len(header.group(1))):
            i += 1
        block = range(start, i)
        if (any(_SQLITE_DIALECT.match(lines[j]) for j in block)
                and not any(_FILE_KEY.match(lines[j]) for j in block)):
            for j in block:
                if _DATABASE_KEY.match(lines[j]):
                    lines[j] = _DATABASE_KEY.sub(r'\1file\2', lines[j], count=1)
                    break
    return ''.join(lines)


_SESSION_PARAMETER = re.compile(r'(def\s+\w+\s*\(\s*session\b)(\s*:\s*[^,)=]+)?')


def session_typed(code: str) -> str:
    """The source of a body function with its parameter written ``session: Session``.

    BAF compares the signature of a body with its own and raises ``BodySignatureError``, when the agent
    starts, for any other annotation: none, ``AgentSession`` or a quoted one.
    """
    return _SESSION_PARAMETER.sub(r'\1: Session', textwrap.dedent(code), count=1)


def body_function_name(body: Body) -> str:
    """The name of the function generated for ``body``, which runs its actions in order.

    Functions of the user are defined beside it: a body that is named after one of them gets another name.
    """
    functions = {defined_function(action.code) for action in body.actions if isinstance(action, CustomCodeAction)}
    return f"{body.name}_actions" if len(body.actions) > 1 and body.name in functions else body.name


def rag_folder(name: str, index: int = 0) -> str:
    """The generated folder that takes the PDF files of the RAG ``name``, the agent's ``index``-th."""
    return (name or '').strip().lower().replace(' ', '_').replace('-', '_') or f"rag_{index}"


DEFAULT_DB_NAME = 'db1'
"""``db.sql`` entry that a ``DBReply`` with ``db_selection_type='default'`` queries."""

_PLACEHOLDER_PREFIX = 'YOUR-'


def _find_sql_db(data, db_name: str):
    """Return the ``db.sql.<db_name>`` entry of a parsed BAF config, or ``None``.

    ``db.sql`` may be a list of single-key mappings (the generated layout) or a
    mapping; BAF flattens both to ``db.sql.<name>.<key>``.
    """
    db = data.get('db') if isinstance(data, dict) else None
    sql = db.get('sql') if isinstance(db, dict) else None
    if isinstance(sql, dict):
        return sql.get(db_name)
    if isinstance(sql, list):
        for item in sql:
            if isinstance(item, dict) and len(item) == 1 and db_name in item:
                return item[db_name]
    return None


def _is_placeholder_db(entry) -> bool:
    """True when a ``db.sql`` entry is missing, empty or still holds a ``YOUR-...`` placeholder."""
    if not isinstance(entry, dict) or not entry:
        return True
    return any(isinstance(v, str) and v.strip().startswith(_PLACEHOLDER_PREFIX) for v in entry.values())


def yaml_scalar(value) -> str:
    """*value* as a YAML scalar; strings are double-quoted (a JSON string is valid YAML)."""
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def link_default_database(config_yaml: str, db_entry: dict, db_name: str = DEFAULT_DB_NAME) -> str:
    """Point ``db.sql.<db_name>`` of a user-supplied *config_yaml* at *db_entry*.

    The entry is replaced only when it is missing or still holds ``YOUR-...``
    placeholders, so a database the user configured on purpose is kept. The
    ``- <db_name>:`` list item under ``db:`` -> ``sql:`` is rewritten in place,
    keeping the rest of the text (comments included); an item of that name under
    any other key is left alone. Otherwise, or if the in-place edit would not
    parse to exactly the intended change, the YAML is parsed, updated and dumped.
    Text that is not a YAML mapping is returned unchanged.

    Args:
        config_yaml (str): The ``config.yaml`` text.
        db_entry (dict): The connection properties, e.g. ``{"dialect": "sqlite", "file": "..."}``.
        db_name (str): The ``db.sql`` entry to set. Defaults to ``db1``.

    Returns:
        str: The updated ``config.yaml`` text.
    """
    try:
        import yaml  # pylint: disable=import-outside-toplevel
    except ImportError:  # pragma: no cover - PyYAML ships with the backend requirements
        return config_yaml
    try:
        data = yaml.safe_load(config_yaml) if config_yaml.strip() else {}
    except yaml.YAMLError:
        return config_yaml
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return config_yaml
    if not _is_placeholder_db(_find_sql_db(data, db_name)):
        return config_yaml

    expected = copy.deepcopy(data)
    db = expected.get('db')
    if not isinstance(db, dict):
        db = expected['db'] = {}
    sql = db.get('sql')
    if isinstance(sql, dict):
        sql[db_name] = dict(db_entry)
    else:
        others = [item for item in (sql if isinstance(sql, list) else [])
                  if not (isinstance(item, dict) and db_name in item)]
        db['sql'] = [{db_name: dict(db_entry)}] + others

    rewritten = _rewrite_sql_list_item(config_yaml, db_entry, db_name)
    if rewritten is not None:
        # Keep the in-place edit only when it means exactly the intended
        # change; anything the line scan misread falls back to a re-dump.
        try:
            if yaml.safe_load(rewritten) == expected:
                return rewritten
        except yaml.YAMLError:
            pass
    return yaml.safe_dump(expected, sort_keys=False)


def listener_address(config_yaml: str, platform: str, default_port: int) -> tuple[str, int]:
    """Host, as a URL writes it, and port at which a program on the agent's computer reaches ``platform`` (``websocket``
    or ``a2a``), as BAF reads them from ``config.yaml``: without a usable port it takes its default one."""
    import yaml  # pylint: disable=import-outside-toplevel
    try:
        settings = yaml.safe_load(config_yaml)
    except yaml.YAMLError:
        settings = None
    for key in ('platforms', platform):
        settings = settings.get(key) if isinstance(settings, dict) else None
    settings = settings if isinstance(settings, dict) else {}
    try:
        port = int(settings.get('port'))
    except (TypeError, ValueError):
        port = default_port
    host = str(settings.get('host') or 'localhost')
    if host in ('0.0.0.0', '::'):  # it listens on every interface
        host = 'localhost'
    return f'[{host}]' if ':' in host else host, port  # an IPv6 address


def start_command(agent_name: str, web_app_port: int | None = None) -> str:
    """The shell command that starts an agent from its folder; with ``web_app_port``, listening on the network on that
    port.

    That one leaves ``config.yaml``, the user's file, as it is: BAF reads host and port when the agent runs, so they
    are set just before that.
    """
    file = f'{agent_name}.py'
    if web_app_port is None:
        return f"python {file if agent_name.isidentifier() else shell_word(file)}"
    return ("""python -c "import runpy, sys; agent = runpy.run_path(sys.argv[1])['agent']; """
            "from baf.platforms import websocket as ws; agent.set_property(ws.WEBSOCKET_HOST, '0.0.0.0'); "
            f"""agent.set_property(ws.WEBSOCKET_PORT, {web_app_port}); agent.run()" {shell_word(file)}""")


# A block-style ``key:`` or ``- key:`` line; group 5 is whatever follows the colon.
_YAML_KEY_LINE = re.compile(r'''^(\s*)(-\s+)?(["']?)([^\s#"':][^#"':]*?)\3\s*:(?:\s+(.*))?$''')


def _rewrite_sql_list_item(config_yaml: str, db_entry: dict, db_name: str):
    """Rewrite the ``- <db_name>:`` block item of ``db.sql`` in *config_yaml*, in place.

    Block-style YAML is scanned line by line, tracking the chain of open parent
    keys by indentation, so only the item whose parents are exactly the
    top-level ``db`` then ``sql`` is touched; a ``- db1:`` under any other key
    is not the agent's database. The rest of the text, comments included, is
    kept. Returns ``None`` when there is no such item.
    """
    text = config_yaml if config_yaml.endswith('\n') else config_yaml + '\n'
    lines = text.splitlines(keepends=True)
    parents: list = []  # (indent, key) of each open block key above the line
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        indent = len(line) - len(line.lstrip())
        is_item = stripped.startswith('-')
        # A block sequence may sit at its parent key's own indentation.
        parents = [(ind, key) for ind, key in parents if ind < indent or (is_item and ind == indent)]
        match = _YAML_KEY_LINE.match(line.rstrip('\r\n'))
        if not match:
            continue
        key, value = match.group(4).strip(), (match.group(5) or '').strip()
        opens_block = not value or value.startswith('#')
        if (is_item and key == db_name and opens_block
                and [k for _, k in parents] == ['db', 'sql'] and parents[0][0] == 0):
            end = i + 1
            while end < len(lines) and (not lines[end].strip()
                                        or len(lines[end]) - len(lines[end].lstrip()) > indent):
                end += 1
            body = [f"{' ' * (indent + 4)}{k}: {yaml_scalar(v)}\n" for k, v in db_entry.items()]
            return ''.join(lines[:i + 1] + body + lines[end:])
        if opens_block:
            key_indent = indent + len(match.group(2)) if is_item else indent
            parents.append((key_indent, key))
    return None


def workspace_rel_dir(path: str, name: str) -> str:
    """Return the directory of a workspace relative to the generated agent's folder.

    Test sessions run the generated agent inside an isolated folder, so every
    declared workspace is created relative to it. A blank *path* falls back to
    the workspace *name* (as a safe identifier).

    Args:
        path (str): The workspace path declared in the model (absolute or relative).
        name (str): The workspace name.

    Returns:
        str: A POSIX path relative to the output directory.

    Raises:
        ValueError: If *path* would resolve outside the output directory
            (``..`` segments) or has no relative component (e.g. ``/``).
    """
    if not path.strip():
        return safe_var_name(name)
    try:
        return normalize_relative_path(path)
    except ValueError as exc:
        raise ValueError(
            f"Workspace '{name}' has path {path!r}, which cannot be created inside the "
            f"generated agent's folder: {exc}"
        ) from exc


def collect_gui_modules(agent: Agent) -> dict[str, GUIReplyAction]:
    """Map each ``guis/<module>.py`` module name to the GUIReplyAction it serves.

    Walks the body and fallback body of every state and keeps the first
    GUIReplyAction per ``gui_id``; the module name is ``safe_var_name(gui_id)``.

    Args:
        agent (Agent): The agent model.

    Returns:
        dict[str, GUIReplyAction]: Module name to action, in declaration order.

    Raises:
        ValueError: If two different ``gui_id`` values map to the same module name.
    """
    modules: dict[str, GUIReplyAction] = {}
    for state in agent.states:
        for body in (state.body, state.fallback_body):
            if body is None:
                continue
            for action in body.actions:
                if not isinstance(action, GUIReplyAction):
                    continue
                module = safe_var_name(action.gui_id)
                existing = modules.get(module)
                if existing is None:
                    modules[module] = action
                elif existing.gui_id != action.gui_id:
                    raise ValueError(
                        f"GUI ids {existing.gui_id!r} and {action.gui_id!r} both map to the "
                        f"generated module 'guis/{module}.py'; rename one of them."
                    )
    return modules


def profile_slug(name: str) -> str:
    """The suffix that keeps the states and intents of personalization profile *name* apart."""
    return re.sub(r'\W', '_', name)


def require_agent_identifiers(agent: Agent) -> None:
    """Refuse an agent whose states, intents, entities or bodies could not be Python names.

    The generated agent uses these names as written, so ``ask?`` does not parse
    and ``f();x`` would run as code.

    Raises:
        InvalidIdentifierError: With every offending name, one per line.
    """
    bodies = [body for state in agent.states for body in (state.body, state.fallback_body) if body]
    named = [("State", agent.states), ("Intent", agent.intents), ("Entity", agent.entities), ("Body", bodies)]
    errors = [
        f"{label} name {element.name!r} cannot be used in the generated Python code. Use letters, "
        f"digits and '_' only, not starting with a digit, and no Python keyword."
        for label, elements in named for element in elements
        if not element.name.isidentifier() or keyword.iskeyword(element.name)
    ]
    if errors:
        raise InvalidIdentifierError("Cannot generate the agent:\n" + "\n".join(errors))


def require_parsing(file_name: str, code: str) -> None:
    """Refuse a generated file that does not parse, such as one with a syntax error in a code action.

    Raises:
        ValueError: With the line that does not parse.
    """
    try:
        ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(
            f"The generated file '{file_name}' is not valid Python: {exc.msg} "
            f"(line {exc.lineno}: {(exc.text or '').strip()!r}). Check the custom code of the agent."
        ) from exc


class GenerationMode(Enum):
    FULL = "full"
    PERSONALIZED_ONLY = "personalized_only"
    CODE_ONLY = "code_only"


def _received_intents(inbound_edges: list[dict]) -> set[tuple]:
    """The transitions that another agent triggers: source state, target state and intent."""
    return {(edge.get('source_state'), edge.get('target_state'), edge.get('intent')) for edge in inbound_edges}


def _has_phrase(intent: Intent) -> bool:
    """Whether ``intent`` has a training phrase; an empty one says nothing."""
    return any(str(sentence).strip() for sentence in intent.training_sentences)


def _phrases_from_names(awaited: list[list[Intent]]) -> dict[str, list[str]]:
    """The phrases for each intent without one, by its name: the name and the words in it, ``Say_goodbye`` and
    ``Say goodbye``. ``awaited`` has the intents that each state waits for: words that are a phrase of another intent
    there stay with that one."""
    def words(text) -> tuple[str, ...]:  # what the classifier compares
        return tuple(re.findall(r'\w+', str(text).lower()))

    taken = set()
    for intents in awaited:
        said = defaultdict(set)
        for intent in intents:
            for sentence in intent.training_sentences:
                said[words(sentence)].add(intent.name)
        taken |= {intent.name for intent in intents if said[words(readable_name(intent.name))] - {intent.name}}
    names = sorted({intent.name for intents in awaited for intent in intents if not _has_phrase(intent)})
    return {name: [name] if name in taken else list(dict.fromkeys([name, readable_name(name) or name]))
            for name in names}


def _conditions(transition: Transition) -> list[Condition]:
    return transition.conditions if isinstance(transition.conditions, list) else [transition.conditions]


def _only_peers_of(agent: Agent) -> list[str]:
    """The other agents, when the model lets ``agent`` talk to nobody else: every message it waits for, and every
    one it sends, has the editor's tag of an agent (``Agent._a2a``). A peer without a ``ref`` may be a person."""
    tags = getattr(agent, '_a2a', None) or {}
    inbound = tags.get('inbound', [])
    edges = [*inbound, *tags.get('outbound', [])]
    peers = {edge.get('peer') for edge in edges}
    received = _received_intents(inbound)
    for state in agent.states:
        for transition in state.transitions:
            intents = [condition.intent.name for condition in _conditions(transition)
                       if isinstance(condition, IntentMatcher)]
            if not transition.is_auto() and not any(
                    (state.name, transition.dest.name, intent) in received for intent in intents):
                return []
    known = {edge.get('peer') for edge in edges if edge.get('ref')}
    return sorted(peers) if inbound and peers == known and not agent.global_initial_states else []


class BAFGenerator(GeneratorInterface):
    """
    BAFGenerator is a class that implements the GeneratorInterface and is responsible for generating
    the agent code, using the BESSER Agent Framework (BAF), based on an input agent model.

    Args:
        model (Agent): A agent model.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
        generation_mode (GenerationMode | str, optional): Controls which pipeline stages run.
            - GenerationMode.FULL (default): personalization (if config) + templated code.
            - GenerationMode.PERSONALIZED_ONLY: run personalization JSON/model export only.
            - GenerationMode.CODE_ONLY: skip personalization helpers, render templates immediately.
        a2a_descriptor (dict, optional): Resolved deployment topology and governance.
            Extends the authored agent graph when peers or an A2A server are present.
        bind_host (str, optional): Interface the websocket and Streamlit servers bind to in
            the default ``config.yaml``. Defaults to ``"localhost"`` so a standalone agent is
            not exposed on the network; container builds (e.g. ``DockerComposeGenerator``)
            pass ``"0.0.0.0"`` so the published ports reach the servers. A supplied
            ``config_yaml`` is written as-is.
        default_db (dict, optional): Connection properties of ``db1``, the database a
            ``DBReply`` with ``db_selection_type='default'`` queries (e.g.
            ``{"dialect": "sqlite", "file": "/app/webapp_data/app.db"}``). ``None`` (the
            default) keeps the ``YOUR-DB-*`` placeholders. A supplied ``config_yaml`` is
            changed only when its ``db1`` is missing or still holds placeholders (see
            :func:`link_default_database`). ``WebAppGenerator`` uses it to connect the
            agent to the web app's database.
        web_app_port (int, optional): The port at which the web app that the agent belongs to looks for it, whatever
            its ``config.yaml`` has. ``readme.txt`` then starts the agent there, unless it is on Telegram. ``None`` (the
            default) for an agent on its own.
        web_app_chat (bool, optional): Whether that web app shows the agent's chat, so that ``readme.txt`` does not
            say that the agent has none. Defaults to False.

    Attributes:
        on_telegram (bool): After ``generate()``, whether the agent answers on Telegram, and so opens no WebSocket.
        traced_files (dict[str, FileTrace]): After ``generate()``, each file written with the elements it
            was rendered from: in ``<agent>.py`` the lines of each intent, entity, state (its creation and
            its behaviour) with its body, fallback body and transitions, in ``tools.py`` those of each
            tool; ``config.yaml`` and ``readme.txt`` name the agent as source, a skill file its skill, a
            ``guis/`` module its GUI model. Only elements with an ``id`` are recorded.
        ai_files (set[str]): The files, by path relative to the output directory, an LLM produced or
            modified in this run: the personalization step (``configure_agent`` with an OpenAI key)
            rewrites the agent's replies and training sentences, so ``personalized_agent_model.py``,
            ``personalized_agent_model.json`` and ``<agent>.py`` are listed when it asked the LLM
            (``personalization_uses_llm``). Their regions are not deterministic template output:
            pass this set as ``ai_files`` to ``build_generation_trace``, which records them as AI
            evidence of an LLM call instead of a rule. Empty when no LLM was involved.
        ai_llm (LLM): The LLM the personalization step asked (OpenAI's ``DEFAULT_OPENAI_MODEL``), when
            ``ai_files`` is not empty; pass it as ``llm`` to ``build_generation_trace``.
    """
    # A personalized agent is the exception: see _regeneration_refusal.
    regenerable = True
    agent_guide = CODING_AGENT_GUIDE

    def __init__(
        self,
        model: Agent,
        output_dir: str = None,
        config_path: str = None,
        config: dict = None,
        openai_api_key: str = None,
        generation_mode: GenerationMode | str = GenerationMode.FULL,
        config_yaml: Optional[str] = None,
        test_mode: bool = False,
        a2a_descriptor: Optional[dict] = None,
        deployment_component_metadata: bool = False,
        bind_host: str = "localhost",
        default_db: Optional[dict] = None,
        web_app_port: Optional[int] = None,
        web_app_chat: bool = False,
    ):
        super().__init__(model, output_dir)
        self.ai_files: set[str] = set()
        self.bind_host = bind_host
        self.default_db = dict(default_db) if default_db else None
        self.web_app_port = web_app_port
        self.web_app_chat = web_app_chat
        self.on_telegram = False
        self.config = flatten_agent_config_structure(config) if isinstance(config, dict) else config
        self.config_yaml = config_yaml
        self.openai_api_key = openai_api_key
        self.test_mode = test_mode
        self.deployment_component_metadata = deployment_component_metadata
        self.a2a_descriptor = (
            a2a_descriptor if a2a_descriptor and
            (a2a_descriptor.get('to_peers') or a2a_descriptor.get('a2a_server')) else None
        )
        if self.a2a_descriptor and sum(bool(state.initial) for state in model.states) != 1:
            raise ValueError('A2A generation requires exactly one authored initial state')
        if isinstance(generation_mode, GenerationMode):
            self.generation_mode = generation_mode
        elif isinstance(generation_mode, str):
            normalized_mode = generation_mode.strip().lower()
            self.generation_mode = next(
                (mode for mode in GenerationMode if mode.value == normalized_mode),
                GenerationMode.FULL,
            )
        else:
            self.generation_mode = GenerationMode.FULL
        if config_path:
            with open(config_path, 'r', encoding='utf-8') as f:
                loaded_config = json.load(f)
                self.config = (
                    flatten_agent_config_structure(loaded_config)
                    if isinstance(loaded_config, dict)
                    else loaded_config
                )

    @classmethod
    def check_model(cls, model: Agent, **options) -> list[str]:
        """Why no agent that runs can be generated from ``model``; empty when one can."""
        with tempfile.TemporaryDirectory(prefix="besser_agent_") as folder:
            try:
                cls(model, output_dir=folder, **options).generate()
            except ValueError as exc:
                return [str(exc)]
        return []

    def _write_agent_module(self, agent_file: str, rendered: str) -> str:
        """Write the rendered agent module and return its code.

        Raises:
            ValueError: It would not run (see ``require_parsing`` and ``module_problems``).
        """
        code, _ = extract_trace_regions(rendered)
        require_parsing(agent_file, code)
        problems = module_problems(code, self.model)
        if problems:
            raise ValueError("; ".join(problems))
        self._write_traced(agent_file, rendered, trace_source(self.model, "baf_agent_template.py.j2#agent"))
        return code

    def _regeneration_refusal(self) -> Optional[str]:
        if _config_has_personalization_content(self.config):
            return "personalization calls an LLM and draws random ids, so each run writes another agent"
        if self.config_yaml is not None:
            return "its config.yaml is yours, and the record would keep a copy of the keys in it"
        return None

    def _intent_classifier_llm_name(self) -> str:
        """Name of the LLM the default LLM intent classifier uses; ``''`` when none is configured."""
        config = self.config if isinstance(self.config, dict) else {}
        llm_config = config.get('llm') if isinstance(config.get('llm'), dict) else {}
        if llm_config.get('name'):
            return llm_config['name']
        if self.model.default_llm_name:
            return self.model.default_llm_name
        if self.model.llms:
            return self.model.llms[0].name
        if llm_config.get('model'):
            return llm_config['model']
        return 'gpt-4o-mini' if self.a2a_descriptor else ''

    def _uses_classical_ic_fallback(self, ic_llm_name: str) -> bool:
        """True when no intent classifier is chosen and no LLM is configured for one.

        BAF's LLM classifier looks the LLM up by name and swallows the KeyError
        of an empty name, so every message would fall back; the template then
        emits BAF's classical (PyTorch) classifier instead.
        """
        config = self.config if isinstance(self.config, dict) else {}
        technology_chosen = config.get('intentRecognitionTechnology') in ('llm-based', 'classical')
        return not technology_chosen and self.model.default_ic_config is None and not ic_llm_name

    def _uses_classical_ic(self, ic_llm_name: str, state: Optional[AgentState] = None) -> bool:
        """True when BAF's classical classifier matches the intents of ``state``: by the state's own configuration,
        else by the default of the agent (chosen or as fallback), which is also the answer without a state."""
        ic_config = state.ic_config if state is not None and state.ic_config is not None \
            else self.model.default_ic_config
        if ic_config is not None:
            return isinstance(ic_config, SimpleIntentClassifierConfiguration)
        config = self.config if isinstance(self.config, dict) else {}
        return (config.get('intentRecognitionTechnology') == 'classical'
                or self._uses_classical_ic_fallback(ic_llm_name))

    def _api_key_places(self) -> dict[str, str]:
        """Where ``config.yaml`` holds the API keys the generated agent needs, as BAF names them -> the environment
        variable the provider's client reads as well, "" when it has none. BAF reaches most providers with OpenAI's
        client, which reads the variable of OpenAI for each of them."""
        keys = [api_key_of(llm) for llm in self.model.llms]
        if any(embeds_with_openai(rag) for rag in self.model.rags) or (self.a2a_descriptor and not keys):
            keys.append(("OpenAI", "openai", "api_key"))  # A2A: the LLM an agent without one gets
        variables = {"anthropic": "ANTHROPIC_API_KEY", "replicate": "REPLICATE_API_TOKEN", "huggingface": ""}
        return {f"nlp.{key[1]}.{key[2]}": variables.get(key[1], "OPENAI_API_KEY") for key in sorted(filter(None, keys))}

    def _only_peers(self) -> list[str]:
        """The other agents, when neither the agent nor a personalized variant of it talks to anybody else."""
        peers = [_only_peers_of(agent) for agent in self._agent_and_variants()]
        return sorted(set().union(*peers)) if all(peers) else []

    def _agent_and_variants(self) -> list[Agent]:
        """The agent and its personalized variants, which are generated into the same module."""
        mappings = self.config.get('personalizationMapping') if isinstance(self.config, dict) else None
        variants = (mapping.get('agent_model', mapping.get('model')) for mapping in mappings or [])
        return [self.model, *(variant for variant in variants if variant)]

    def _intents_of_classical_ic(self, ic_llm_name: str) -> list[list[Intent]]:
        """The intents that each state with the classical classifier, which learns from their training phrases, waits for.

        An intent that another agent sends (A2A) is left out: BAF never classifies it.
        """
        received = _received_intents((self.a2a_descriptor or {}).get('inbound_edges', []))
        with_global_intents = self._states_with_global_intents()
        global_intents = [intent for _, intent in self.model.global_initial_states]
        awaited = [global_intents] if None in with_global_intents and self._uses_classical_ic(ic_llm_name) else []
        for state in (state for agent in self._agent_and_variants() for state in agent.states):
            if self._uses_classical_ic(ic_llm_name, state):
                awaited.append([
                    condition.intent for transition in state.transitions for condition in _conditions(transition)
                    if isinstance(condition, IntentMatcher) and condition.intent.name != 'fallback_intent'
                    and (state.name, transition.dest.name, condition.intent.name) not in received
                ] + (global_intents if any(state is other for other in with_global_intents) else []))
        return [intents for intents in awaited if intents]

    def _states_with_global_intents(self) -> list[Optional[AgentState]]:
        """The states to which BAF adds the global intents when the agent starts, None for the one that routes to the
        variants: all that wait for something, except the global states and those they lead to.

        In a personalized agent, a state also waits for the other profiles. With A2A, one that goes on by itself waits
        too: it holds for the decision of a person. BAF notes where a global state leads while the module adds the
        transitions, so their order counts."""
        def goes_on(state: AgentState) -> bool:
            return any(transition.is_auto() or any(isinstance(condition, Auto) for condition in _conditions(transition))
                       for transition in state.transitions)

        def waits(state: AgentState, switches: bool) -> bool:
            return bool(self.a2a_descriptor) or not goes_on(state) and (switches or bool(state.transitions))

        mappings = (self.config.get('personalizationMapping') if isinstance(self.config, dict) else None) or []
        profiles = {mapping.get('name', index) for index, mapping in enumerate(mappings)}
        base, *variants = self._agent_and_variants()
        reached = {state.name for state, _ in base.global_initial_states}
        routes = bool(variants)
        for state in base.states:
            if state.name in reached:
                reached.update(transition.dest.name for transition in state.transitions)
                routes = routes and goes_on(state)  # any other state switches to the profiles through the router
        return [
            *(state for state in base.states if state.name not in reached and waits(state, bool(profiles))),
            # The copy of a global state in a variant is no global state, and no state switches to its own profile.
            *(state for variant in variants for state in variant.states if waits(state, len(profiles) > 1)),
            *([None] if routes else []),
        ]

    def generate(self):
        """
        Generates the BAF agent code and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output
        folder.
        """

        # TODO: TelegramPlatform.add_handler() not implemented in generator
        # TODO: Verify imports are added when necessary
        # TODO: Platform name not safe (hardcoded 'websocket_platform' and 'telegram_platform' in
        #       jinja template), when accessed from body can be different name
        # TODO: Global variables?
        # -->   (OPTION 1) agent.create_global_var(name: str, type: type, value: Any) --> not
        #       supports "custom" values (e.g. x = agent.get_name() )
        # -->   (OPTION 2) agent.add_code_line('x = agent.get_name()')

        def is_class(obj, name):
            return obj.__class__.__name__ == name

        def is_type(obj, type_name: str):
            return type(obj).__name__ == type_name

        def uses_action(name: str) -> bool:
            """Whether a state of the agent, or of a personalized variant of it, runs an action of this class."""
            return any(is_class(action, name) for agent in self._agent_and_variants() for state in agent.states
                       for body in (state.body, state.fallback_body) if body for action in body.actions)

        def replace_agent_session_with_session_in_signature(func: Method) -> str:
            if func:
                # Replace 'AgentSession' with 'Session' in the code
                code = session_typed(func.code.replace('AgentSession', 'Session'))
                # Extract function name using regex (the first parameter is named 'session').
                match = re.search(r'def\s+(\w+)\s*\(\s*session\b', code)
                if match:
                    code = code + "\n" + f"{func.name} = {match.group(1)}\n"
                return code
            else:
                return None

        def resolve_rag_var_name(agent: Agent, rag_db_name: str) -> str:
            """Return the generated RAG variable name for ``rag_db_name``.

            The template falls back to ``session.run_rag(...)`` when this helper
            returns an empty string.
            """
            if not rag_db_name:
                logger.warning(
                    "RAGReply in agent '%s' has empty rag_db_name. Falling back to session.run_rag().",
                    agent.name,
                )
                return ''

            for rag in agent.rags:
                if rag.name == rag_db_name:
                    return env.globals['rag_variables'][rag.name]

            logger.warning(
                "RAGReply in agent '%s' references unknown rag_db_name '%s'. Falling back to session.run_rag().",
                agent.name,
                rag_db_name,
            )
            return ''

        def llm_var(name: str) -> str:
            """Return the variable of the LLM called *name*."""
            variable = env.globals['llm_variables'].get(name)
            if variable is None:
                raise ValueError(
                    f"The agent refers to LLM {name!r}, which is not registered on agent '{self.model.name}'.")
            return variable

        def llms_asked(body: Body) -> list[str]:
            """The variables of the LLMs that ``body`` asks: by its actions, and in the code of the user."""
            variables = env.globals['llm_variables']
            asked = []
            for action in body.actions:
                if isinstance(action, CustomCodeAction):
                    asked += [name for name in names_read(action.code) if name in {*variables.values(), 'default_llm'}]
                elif isinstance(action, RAGReply):
                    asked += [variables.get(rag.llm_name, 'default_llm') for rag in self.model.rags
                              if rag.name == action.rag_db_name]
                elif hasattr(action, 'llm_name') and getattr(action, 'db_query_mode', None) != 'sql':
                    asked.append(llm_var(action.llm_name) if action.llm_name else 'default_llm')
            return sorted(set(asked))

        generate_personalized_assets = self.generation_mode in (
            GenerationMode.FULL,
            GenerationMode.PERSONALIZED_ONLY,
        )
        generate_code_assets = self.generation_mode in (
            GenerationMode.FULL,
            GenerationMode.CODE_ONLY,
        )

        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True)
        env.globals['is_class'] = is_class
        env.globals['is_type'] = is_type
        env.globals['replace_bot_session_with_session_in_signature'] = replace_agent_session_with_session_in_signature
        env.globals['extract_function_name'] = defined_function
        env.globals['body_function_name'] = body_function_name
        env.globals['session_typed'] = session_typed
        env.globals['needs_set_variable'] = needs_set_variable
        env.globals['uses_action'] = uses_action
        env.globals['equals_a_value'] = equals_a_value
        env.globals['any_condition'] = any_condition
        # Shared helper so generated identifiers match the code builder and are
        # always valid Python (handles leading digits, dashes, dots, spaces, …).
        env.globals['safe_var_name'] = safe_var_name
        env.globals['llm_var'] = llm_var
        env.globals['llms_asked'] = llms_asked
        env.globals['api_key_of'] = api_key_of
        env.globals['embeds_with_openai'] = embeds_with_openai
        env.globals['condition_argument'] = condition_argument
        env.globals['resolve_rag_var_name'] = resolve_rag_var_name
        env.globals['extract_braced_vars'] = extract_braced_vars
        env.globals['has_phrase'] = _has_phrase
        env.filters['python_repr'] = repr
        env.filters['json_literal'] = json_literal
        env.filters['yaml_scalar'] = yaml_scalar
        env.filters['profile_slug'] = profile_slug
        env.filters['shell_word'] = shell_word
        env.globals['start_command'] = start_command
        register_escaping_filters(env)
        agent_template = env.get_template('baf_agent_template.py.j2')
        if generate_code_assets:
            require_agent_identifiers(self.model)
        gui_modules = collect_gui_modules(self.model)
        agent_file = f"{self.model.name}.py"
        personalized_agent_path = self.build_generation_path(file_name="personalized_agent_model.py")
        personalized_json_path = self.build_generation_path(file_name="personalized_agent_model.json")
        config_for_personalization = dict(self.config) if self.config else None
        if (
            generate_personalized_assets
            and _config_has_personalization_content(config_for_personalization)
            and self.generation_mode != GenerationMode.CODE_ONLY
        ):
            # Legacy ``personalizationrules`` (flat rule list) was the first
            # personalization format; it has been superseded by the structured
            # config consumed by ``configure_agent``. We no longer ship a
            # generator for the legacy format, so skip the pass entirely when
            # only legacy rules are present.
            llm_personalized = False
            if 'personalizationrules' not in config_for_personalization:
                configure_agent(
                    self.model,
                    config_for_personalization,
                    openai_api_key=self.openai_api_key,
                )
                llm_personalized = personalization_uses_llm(config_for_personalization)
            if llm_personalized:
                # The model now holds LLM-written text: record it, so a trace does not call it deterministic.
                self.ai_files.update((agent_file, "personalized_agent_model.py"))
                self.ai_llm = LLM(DEFAULT_OPENAI_MODEL, "openai")

            # Persist personalized agent python for downstream conversion.
            agent_model_to_code(self.model, personalized_agent_path)

            # Emit JSON representation of the personalized agent for downstream
            # tooling (frontend preview, debugging). A conversion failure here
            # is non-fatal — the .py model is already on disk.
            try:
                # Imported here, not at module level: the web editor backend
                # registers this generator in ``config.generators``, so a
                # module-level import would make ``import BAFGenerator`` circular.
                from besser.utilities.web_modeling_editor.backend.services.converters import (
                    agent_buml_to_json,
                )

                with open(personalized_agent_path, "r", encoding="utf-8") as f:
                    personalized_code = f.read()
                personalized_json = agent_buml_to_json(personalized_code)
                with open(personalized_json_path, "w", encoding="utf-8") as jf:
                    json.dump(personalized_json, jf, indent=2)
                if llm_personalized:
                    self.ai_files.add("personalized_agent_model.json")
                logger.info("Personalized agent JSON generated at %s", personalized_json_path)
            except Exception:
                logger.exception("Failed to convert personalized agent to JSON")
                # Remove any partial JSON written before the failure so a stale
                # file from a prior run is not mistaken for a successful export.
                if os.path.exists(personalized_json_path):
                    try:
                        os.remove(personalized_json_path)
                    except OSError:
                        logger.warning(
                            "Could not remove partial personalized JSON at %s",
                            personalized_json_path,
                        )

        if not generate_code_assets:
            return

        deployment_component_bindings = None
        if self.deployment_component_metadata and generate_code_assets:
            deployment_component_bindings = materialize_deployment_components(
                self.model, self.build_generation_dir())

        # Resolved after personalization, which can change the model's LLMs.
        variables = resource_variables(self.model)
        env.globals['llm_variables'], env.globals['rag_variables'] = variables['llm'], variables['rag']
        env.globals['api_key_places'] = self._api_key_places()
        has_chat = not self.a2a_descriptor or bool(self.a2a_descriptor.get('human_facing'))
        self.on_telegram = has_chat and is_on_telegram(self.model, self.config)
        env.globals['opens_websocket'] = has_chat and not self.on_telegram
        env.globals['rag_needs_openai'] = any(embeds_with_openai(rag) for rag in self.model.rags)
        ic_llm_name = self._intent_classifier_llm_name()
        classical_ic_fallback = self._uses_classical_ic_fallback(ic_llm_name)
        if classical_ic_fallback:
            logger.warning(
                "Agent '%s' has no intent classifier set and no LLM configured: it uses BAF's classical "
                "intent classifier, which needs PyTorch.",
                self.model.name,
            )
        classical_intents = self._intents_of_classical_ic(ic_llm_name)
        # BAF does not start when no intent of a state has a phrase: the template gives these their name as one.
        intents_known_by_name = _phrases_from_names(classical_intents)
        if intents_known_by_name:
            logger.warning(
                "The classical intent classifier of agent '%s' recognizes these intents only by their name, because "
                "they have no training phrase: %s. Add phrases to them, or choose the LLM-based intent classifier.",
                self.model.name, ", ".join(intents_known_by_name),
            )

        if config_for_personalization and 'personalizationMapping' in config_for_personalization:
            for mapping in config_for_personalization['personalizationMapping']:
                profile_agent = mapping.get('agent_model', mapping.get('model'))
                if profile_agent:
                    require_agent_identifiers(profile_agent)
            logger.info("Generating agent with personalization mappings")
            rendered = agent_template.render(
                agent=self.model,
                config=self.config,
                personalization_mapping=config_for_personalization['personalizationMapping'],
                test_mode=self.test_mode,
                gui_modules=list(gui_modules),
                a2a=self.a2a_descriptor,
                deployment_component_bindings=deployment_component_bindings,
                ic_llm_name=ic_llm_name,
                classical_ic_fallback=classical_ic_fallback,
                intents_known_by_name=intents_known_by_name,
            )
            agent_code = self._write_agent_module(agent_file, rendered)
        else:
            # TODO: how to handle llm variable names that are used in bodies?
            rendered = agent_template.render(
                agent=self.model,
                config=self.config,
                test_mode=self.test_mode,
                gui_modules=list(gui_modules),
                a2a=self.a2a_descriptor,
                deployment_component_bindings=deployment_component_bindings,
                ic_llm_name=ic_llm_name,
                classical_ic_fallback=classical_ic_fallback,
                intents_known_by_name=intents_known_by_name,
            )
            agent_code = self._write_agent_module(agent_file, rendered)
            logger.info("Agent script generated at %s", self.build_generation_path(agent_file))
        if generate_code_assets:
            config_path = self.build_generation_path(file_name="config.yaml")
            if self.config_yaml is not None:
                config_yaml = sqlite_database_to_file(self.config_yaml)
                if self.default_db:
                    config_yaml = link_default_database(config_yaml, self.default_db)
                self._write_file("config.yaml", config_yaml, trace_source(self.model, "config.yaml#agent"))
            else:
                config_template = env.get_template('baf_config_template.py.j2')
                properties = sorted(self.model.properties, key=lambda prop: prop.section)
                config_yaml = self._write_traced("config.yaml", config_template.render(
                    properties=properties, agent=self.model, bind_host=self.bind_host, default_db=self.default_db),
                    trace_source(self.model, "baf_config_template.py.j2#config"))
            logger.info("Agent config file generated at %s", config_path)
            # Generate readme.txt using the Jinja2 template
            readme_template = env.get_template('readme.txt.j2')
            readme_path = self.build_generation_path(file_name="readme.txt")
            self._write_traced("readme.txt", readme_template.render(
                agent=self.model, classical_ic_fallback=classical_ic_fallback, classical_ic=bool(classical_intents),
                intents_known_by_name=intents_known_by_name, requirements=baf_requirements(agent_code),
                config=self.config, a2a=self.a2a_descriptor, in_docker_compose=self.deployment_component_metadata,
                websocket_address="ws://%s:%s" % listener_address(config_yaml, 'websocket', 8765),
                a2a_port=listener_address(config_yaml, 'a2a', 8000)[1], only_peers=self._only_peers(),
                on_telegram=self.on_telegram, web_app_port=None if self.on_telegram else self.web_app_port,
                web_app_chat=self.web_app_chat),
                trace_source(self.model, "readme.txt.j2#readme"))
            logger.info("Agent readme file generated at %s", readme_path)

            # Generate tools.py — one file containing all tool function definitions
            tools = getattr(self.model, 'tools', []) or []
            if tools and not self.deployment_component_metadata:
                tools_path = self.build_generation_path(file_name="tools.py")
                require_parsing("tools.py", self._write_traced(
                    "tools.py", env.get_template('tools.py.j2').render(tools=tools)))
                logger.info("Tools file generated at %s", tools_path)

            # Generate skills/ directory — one .md file per skill
            skills = getattr(self.model, 'skills', []) or []
            if skills and not self.deployment_component_metadata:
                skills_dir = os.path.join(self.build_generation_dir(), "skills")
                os.makedirs(skills_dir, exist_ok=True)
                for skill in skills:
                    self._write_file(f"skills/{identifier_part(skill.name)}.md", skill.content,
                                       trace_source(skill, "skill.md#skill"))
                logger.info("Skills directory generated at %s", skills_dir)

            # Test sessions run generated agents in an isolated sandbox folder.
            # Pre-create declared workspaces there so tooling can rely on them.
            if self.test_mode and self.model.workspaces:
                base_dir = self.build_generation_dir()
                for ws in self.model.workspaces:
                    ws_dir = workspace_rel_dir(ws.path, ws.name)
                    os.makedirs(os.path.join(base_dir, ws_dir), exist_ok=True)
                logger.info("Workspace directories generated for test mode in %s", base_dir)

            rag_configs = getattr(self.model, 'rags', []) or []
            if rag_configs:
                rag_base_dir = self.build_generation_dir()
                for idx, rag in enumerate(rag_configs):
                    target_dir = path_inside(rag_base_dir, rag_folder(getattr(rag, "name", ""), idx))
                    os.makedirs(target_dir, exist_ok=True)
                    readme_path = os.path.join(target_dir, "README.txt")
                    if not os.path.exists(readme_path):
                        with open(readme_path, "w", encoding="utf-8") as readme_file:
                            readme_file.write(
                                "Place your PDF documents for this RAG database inside this "
                                "folder before running the agent.\n"
                            )

            if gui_modules:
                self._generate_guis(env, gui_modules)

    def _generate_guis(self, env: Environment, gui_modules: dict[str, GUIReplyAction]):
        """Write the ``guis`` package: one module per GUIReplyAction exposing ``gui``.

        Each module holds the BUML code of the referenced ``Agent.gui_models``
        entry (``gui_model``) followed by the ``AgentGUI`` wrapper rendered from
        ``agent_gui.py.j2``.

        Raises:
            ValueError: If a GUIReplyAction references a ``gui_id`` that has no
                entry in ``Agent.gui_models``.
        """
        guis_dir = os.path.join(self.build_generation_dir(), "guis")
        os.makedirs(guis_dir, exist_ok=True)
        with open(os.path.join(guis_dir, "__init__.py"), "w", encoding="utf-8"):
            pass
        gui_template = env.get_template('agent_gui.py.j2')
        for module, gui_action in gui_modules.items():
            gui_model = self.model.gui_models.get(gui_action.gui_id)
            if gui_model is None:
                raise ValueError(
                    f"GUIReplyAction references gui_id {gui_action.gui_id!r}, but agent "
                    f"'{self.model.name}' has no GUI model with that id in gui_models."
                )
            gui_file_path = os.path.join(guis_dir, f"{module}.py")
            gui_model_to_code(gui_model, gui_file_path, model_var_name="gui_model")
            with open(gui_file_path, mode="a", encoding="utf-8") as gf:
                gf.write(gui_template.render(gui_action=gui_action))
            with open(gui_file_path, encoding="utf-8", newline="") as gf:
                gui_code = gf.read()
            self._write_traced(f"guis/{module}.py", gui_code, trace_source(gui_model, "agent_gui.py.j2#gui"))
        logger.info("GUIs directory generated at %s", guis_dir)
