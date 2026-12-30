"""The Render blueprint of one standalone chatbot: a generated BAF agent at the root of its repository.

The web-app blueprint is in ``render_blueprint``.
"""

import logging
import os
import re
import uuid
from typing import Sequence

import yaml

from besser.generators.agents.baf_version import BAF_VERSION, PYARROW_REQUIREMENT
from besser.generators.agents.agent_dependencies import baf_dependency_extras
from besser.generators.web_app.web_app_generator import resolve_intent_recognition_technology
from besser.utilities.buml_code_builder.common import safe_var_name
from besser.utilities.web_modeling_editor.backend.services.deployment.render_blueprint import (
    PYTHON_VERSION,
    fit_service_name,
)

logger = logging.getLogger(__name__)

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
STREAMLIT_DB_HOST_ENV = "STREAMLIT_DB_HOST"

# The ``name: <app>-chatbot-<suffix>`` line of a chatbot's render.yaml, so a redeploy keeps its service.
CHATBOT_NAME_RE = re.compile(
    r"^\s*name:\s*\S+-chatbot-([a-f0-9]{4,16})\s*$",
    re.MULTILINE,
)
# In every render.yaml this module writes, and in nobody else's.
_CHATBOT_COMMENT = "# Standalone chatbot service (WebSocket + Streamlit UI)"


def is_chatbot_blueprint(render_yaml: str) -> bool:
    """Whether BESSER wrote this render.yaml for a standalone chatbot."""
    return _CHATBOT_COMMENT in render_yaml


# What the generated code of an agent with a document store (RAG) imports, from BAF's ``extras``.
_RAG_IMPORT_RE = re.compile(r"^from langchain_", re.MULTILINE)


def agent_build_command(base_dir: str, agent_file: str, ic_tech: str, *requirements: str) -> str:
    """The build command of a Render service for the generated agent at ``agent_file`` (relative to ``base_dir``):
    BAF with what the agent's document store and PyTorch component need, if it has them, and ``requirements``."""
    needs_torch, has_rag = _agent_needs(base_dir, agent_file, ic_tech)
    packages = [f"besser-agentic-framework[{'extras,llms' if has_rag else 'llms'}]=={BAF_VERSION}", *requirements]
    if needs_torch:
        # One pip call, so PyTorch CPU comes from its own index and the rest from PyPI. BAF's extras bring a newer
        # scikit-learn than the one pinned here, and refuse this one.
        packages = ["torch==2.6.0+cpu", *([] if has_rag else ["scikit-learn==1.6.1"]), *packages,
                    "--extra-index-url https://download.pytorch.org/whl/cpu"]
    return (f"pip install {' '.join(packages)} "
            '&& python -c "import nltk; nltk.download(\'punkt\', quiet=True); nltk.download(\'punkt_tab\', quiet=True)"')


def _agent_needs(base_dir: str, agent_file: str, ic_tech: str) -> tuple[bool, bool]:
    """Whether the generated agent at ``agent_file`` builds a PyTorch component, and whether it has a document store.

    The BAF generator also emits the classical (PyTorch) intent classifier for an
    agent with no intent classifier set and no LLM, so the config alone is not enough.
    ``agent_file`` is derived from the user's agent name, so a path that resolves
    outside ``base_dir`` is never opened.
    """
    root = os.path.realpath(base_dir)
    agent_path = os.path.realpath(os.path.join(root, agent_file))
    if not agent_path.startswith(root + os.sep):
        logger.warning("Agent file %r is outside the generation directory; installing PyTorch only for classical IC",
                       agent_file)
        return ic_tech == "classical", False
    try:
        with open(agent_path, encoding="utf-8") as agent_source:
            code = agent_source.read()
        return "torch" in baf_dependency_extras(code), bool(_RAG_IMPORT_RE.search(code))
    except OSError:
        logger.warning("Generated agent %s not found; installing PyTorch only for classical IC", agent_file)
        return ic_tech == "classical", False


# The parts of config.yaml that a start command sets values in.
_PARTS_SET = (("platforms", "websocket"), ("db", "monitoring"), ("db", "streamlit"), ("nlp", "openai"))


def load_config_code(base_dir: str, config_file: str, settings: Sequence[str] = ()) -> str:
    """The Python of a start command that reads ``config.yaml`` into ``c``, with every part the command sets values in:
    the editor leaves out what is off. ``config_file`` is the generated file, relative to ``base_dir``. ``settings``
    names the environment variables whose values take the place of the ``${NAME}`` texts in it; one that is not set
    stays a text.

    It stands between double quotes of a shell in a plain YAML text: no ``$``, no ``"`` and no colon before a space.
    """
    if not settings and _has_parts_set(base_dir, config_file):
        return "c = yaml.safe_load(open('config.yaml')); "
    load = "c = yaml.safe_load(open('config.yaml')) or {}; "
    if settings:
        load = (
            "f = lambda v:({k:f(x) for k, x in v.items()} if isinstance(v, dict) else [f(x) for x in v] "
            "if isinstance(v, list) else os.path.expandvars(v) if isinstance(v, str) else v); "
            "c = f(yaml.safe_load(open('config.yaml'))); ")
    return (f"{load}[c.update({{a:c.get(a) or {{}}}}) or c[a].update({{b:c[a].get(b) or {{}}}}) "
            f"for a, b in {_PARTS_SET}]; ")


def _has_parts_set(base_dir: str, config_file: str) -> bool:
    """Whether ``config_file`` has every part a start command sets values in. As in ``_agent_needs``, a path that
    resolves outside ``base_dir`` is never opened."""
    root = os.path.realpath(base_dir)
    config_path = os.path.realpath(os.path.join(root, config_file))
    if not config_path.startswith(root + os.sep):
        logger.warning("Config file %r is outside the generation directory; the agent's start command takes it as it is",
                       config_file)
        return True
    try:
        with open(config_path, encoding="utf-8") as source:
            config = yaml.safe_load(source)
        return all(isinstance(config[section][part], dict) for section, part in _PARTS_SET)
    except (KeyError, TypeError):
        return False
    except (OSError, yaml.YAMLError):
        logger.warning("%s cannot be read; the agent's start command takes it as it is", config_path)
        return True


def _has_personalization(agent_config: object) -> bool:
    """Return True if the agent config carries a non-empty personalization mapping.

    Mirrors the condition the BAF generator uses to emit ``authenticate_users=True``
    on ``use_websocket_platform``, so the generated chatbot will try to connect to
    a Streamlit user DB whenever personalization is configured.
    """
    if not isinstance(agent_config, dict):
        return False
    mapping = agent_config.get("personalizationMapping")
    if not isinstance(mapping, list):
        return False
    return any(isinstance(entry, dict) for entry in mapping)


def fit_chatbot_service_name(app_name: str, service_suffix: str) -> str:
    """Build a Render-safe service name for standalone chatbot deployments."""
    app_host = app_name.replace("_", "-")
    return fit_service_name(
        f"{app_host}-chatbot-{service_suffix}",
        stable_key=f"{app_name}:chatbot",
    )


def _fit_chatbot_db_name(app_name: str, service_suffix: str) -> str:
    """Build a Render-safe database name for the chatbot's user/profile DB."""
    app_host = app_name.replace("_", "-")
    return fit_service_name(
        f"{app_host}-userdb-{service_suffix}",
        stable_key=f"{app_name}:userdb",
    )


def add_chatbot_deployment_configs(
    directory: str,
    app_name: str,
    agent_model,
    agent_config: object = None,
    service_suffix: str | None = None,
    settings: Sequence[str] = (),
) -> None:
    """Add a Render blueprint for deploying one standalone chatbot service.

    When the agent is configured with a ``personalizationMapping``, the BAF
    generator emits ``authenticate_users=True`` on the websocket platform, which
    requires a PostgreSQL instance at runtime for login + profile persistence.
    In that case we also provision a Render-managed Postgres in the blueprint
    and wire its credentials into ``STREAMLIT_DB_*`` env vars on the web service
    so the deployed agent can connect without any manual setup.

    ``settings`` names the environment variables ``config.yaml`` takes keys from (``${NAME}``):
    Render asks for each.
    """
    if not service_suffix:
        service_suffix = uuid.uuid4().hex[:6]

    chatbot_service_name = fit_chatbot_service_name(app_name, service_suffix)
    ic_tech = resolve_intent_recognition_technology(agent_config)
    needs_user_db = _has_personalization(agent_config)
    db_name = _fit_chatbot_db_name(app_name, service_suffix) if needs_user_db else None

    # The BAFGenerator writes the agent file as f"{model.name}.py" with the
    # name normalized through safe_var_name(name, lowercase=False) (case
    # preserved, spaces and special chars → underscores). agent_slug() lowercases,
    # which mismatches the actual file on disk: e.g. "Greeting Agent" → file
    # "Greeting_Agent.py" but agent_slug → "greeting_agent" — Render then fails
    # to find the script. Mirror the BAFGenerator's transformation here.
    raw_agent_name = getattr(agent_model, "name", "agent")
    agent_script = f"{safe_var_name(raw_agent_name, lowercase=False)}.py"

    build_cmd = agent_build_command(directory, agent_script, ic_tech, PYARROW_REQUIREMENT)

    # Bind Streamlit to Render's $PORT and populate db.streamlit.* from the
    # STREAMLIT_DB_* env vars Render injects from the managed Postgres. When no
    # DB env vars are present (e.g. no personalization), keep the DB disabled.
    yaml_patch = (
        "import yaml, os; "
        f"{load_config_code(directory, 'config.yaml', settings)}"
        "c['platforms']['websocket']['host'] = '0.0.0.0'; "
        "c['platforms']['websocket']['port'] = 8765; "
        "ws = c['platforms']['websocket']; "
        "streamlit_cfg = ws.setdefault('streamlit', {}); "
        "streamlit_cfg['host'] = '0.0.0.0'; "
        "streamlit_cfg['port'] = int(os.environ['PORT']); "
        "c['db']['monitoring']['enabled'] = False; "
        "sdb = c['db'].setdefault('streamlit', {}); "
        f"db_host = os.environ.get('{STREAMLIT_DB_HOST_ENV}'); "
        "sdb['enabled'] = bool(db_host); "
        "sdb['dialect'] = os.environ.get('STREAMLIT_DB_DIALECT', 'postgresql'); "
        "sdb['host'] = db_host or 'localhost'; "
        "sdb['port'] = int(os.environ.get('STREAMLIT_DB_PORT') or 5432); "
        "sdb['database'] = os.environ.get('STREAMLIT_DB_NAME', ''); "
        "sdb['username'] = os.environ.get('STREAMLIT_DB_USER', ''); "
        "sdb['password'] = os.environ.get('STREAMLIT_DB_PASSWORD', ''); "
        "nlp_cfg = c.setdefault('nlp', {}); "
        "openai_cfg = nlp_cfg.setdefault('openai', {}); "
        f"api_key = os.environ.get('{OPENAI_API_KEY_ENV}'); "
        "openai_cfg['api_key'] = api_key if api_key else openai_cfg.get('api_key', ''); "
        "yaml.safe_dump(c, open('config.yaml','w'))"
    )
    start_cmd = f'python -c "{yaml_patch}" && python -u "{agent_script}"'

    env_var_lines: list[str] = [
        "      - key: PYTHON_VERSION",
        f"        value: {PYTHON_VERSION}",
    ]
    if ic_tech != "classical":
        env_var_lines += [
            f"      - key: {OPENAI_API_KEY_ENV}",
            "        sync: false",
        ]
    if needs_user_db:
        for env_key, prop in (
            ("STREAMLIT_DB_HOST", "host"),
            ("STREAMLIT_DB_PORT", "port"),
            ("STREAMLIT_DB_NAME", "database"),
            ("STREAMLIT_DB_USER", "user"),
            ("STREAMLIT_DB_PASSWORD", "password"),
        ):
            env_var_lines += [
                f"      - key: {env_key}",
                "        fromDatabase:",
                f"          name: {db_name}",
                f"          property: {prop}",
            ]

    for name in settings:
        if f"      - key: {name}" not in env_var_lines:
            env_var_lines += [f"      - key: {name}", "        sync: false"]

    env_vars_block = "\n".join(env_var_lines)

    databases_block = ""
    if needs_user_db:
        databases_block = (
            "databases:\n"
            "  # Managed Postgres for Streamlit user auth + personalization profiles.\n"
            f"  - name: {db_name}\n"
            "    plan: free\n"
            "    postgresMajorVersion: \"16\"\n"
        )

    render_config = (
        f"{databases_block}"
        "services:\n"
        f"  {_CHATBOT_COMMENT}\n"
        "  - type: web\n"
        f"    name: {chatbot_service_name}\n"
        "    runtime: python\n"
        "    plan: free\n"
        f"    buildCommand: {build_cmd}\n"
        f"    startCommand: {start_cmd}\n"
        "    envVars:\n"
        f"{env_vars_block}\n"
    )

    render_path = os.path.join(directory, "render.yaml")
    with open(render_path, "w", encoding="utf-8") as f:
        f.write(render_config)
