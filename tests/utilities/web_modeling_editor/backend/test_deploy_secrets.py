"""Publishing an agent from the editor commits none of its keys.

The generated ``config.yaml`` was committed with the API keys, bot tokens and database passwords the user typed.
It names an environment variable for each now, ``render.yaml`` asks for them, and its start command puts their
values into the file where the agent runs. A project without keys is published as before.
"""

import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import (
    AGENT_DIAGRAM, GUI_DIAGRAM, _WebAppGenerator,
)
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call, _write
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

API_KEY = "sk-proj-" + "Ab1" * 12
BOT_TOKEN = "7123456789:AAH" + "x9Y" * 10
PASSWORD = "S3cret: it's #1 {x} $HOME"
KEYS = {"OPENAI_API_KEY": API_KEY, "TELEGRAM_TOKEN": BOT_TOKEN, "SQL_SHOP_DB_PASSWORD": PASSWORD}


def _config(api_key="YOUR-API-KEY", token="YOUR-BOT-TOKEN", password="YOUR-DB-PASSWORD") -> str:
    """The ``configYaml`` the editor's form writes: a part that is switched off is left out."""
    quoted = {name: "'" + value.replace("'", "''") + "'" for name, value in
              (("api_key", api_key), ("token", token), ("password", password))}
    return """agent:
  check_transitions_delay: 5

nlp:
  language: en
  pre_processing: True
  openai:
    api_key: {api_key}
  mistral:
    api_key: YOUR-API-KEY

platforms:
  websocket:
    host: localhost
    port: 8765
    streamlit:
      host: localhost
      port: 5000
  telegram:
    token: {token}

db:
  sql:
    - shop:
        dialect: postgresql
        database: shop
        host: db.shop.lu
        port: 5432
        username: ana
        password: {password}""".format(**quoted)


WITH_KEYS = _config(API_KEY, BOT_TOKEN, PASSWORD)


def _agent(config_yaml, title="Helper") -> dict:
    return {**copy.deepcopy(AGENT_DIAGRAM), "id": title, "title": title, "configYaml": config_yaml}


def _publish(fake, agents, target, after=None):
    """Publish as the editor does, again when ``after`` is the answer of the last time; returns the answer and the
    files of the repository, by path."""
    diagrams = {"AgentDiagram": agents}
    if target == "webapp":
        gui = copy.deepcopy(GUI_DIAGRAM)
        gui["model"]["pages"][0]["frames"][0]["component"]["components"] += [
            {"type": "agent-component", "attributes": {"id": f"chat{place}", "agent-name": agent["title"]}}
            for place, agent in enumerate(agents)]
        diagrams.update({"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                         "GUINoCodeDiagram": [gui]})
    indices = {key: 0 for key in diagrams}
    again = {"use_existing": True, "deploy_commit_shas": [after["own_commit_sha"]]} if after else {}
    answer = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "bot", "diagrams": diagrams, "currentDiagramIndices": indices,
        "projectExport": {"version": "2.0.0", "exportedAt": "2026-12-01T00:00:00Z", "project": {
            "id": "p1", "type": "BesserProject", "name": "bot", "createdAt": "2026-12-01T00:00:00Z",
            "diagrams": diagrams, "currentDiagramIndices": indices}},
        "deploy_config": {"target": target, "repo_name": "bot", **again},
    })
    assert answer.status_code == 200, answer.text
    return answer.json(), {path: content for path, (_, content) in fake.files(fake.repos["ana/bot"]).items()}


def _holding(files, *keys) -> list:
    """The files that hold one of ``keys``, as it is or as YAML, JSON or Python write it."""
    forms = {form.encode() for key in keys for form in (
        key, key.replace("'", "''"), json.dumps(key)[1:-1], key.replace("'", "\\'"))}
    return [path for path, content in files.items() if any(form in content for form in forms)]


def _service(files, name_part) -> dict:
    [service] = [service for service in yaml.safe_load(files["render.yaml"])["services"] if name_part in service["name"]]
    return service


def _asked(service) -> list:
    return [variable["key"] for variable in service["envVars"] if variable.get("sync") is False]


def _started(files, service, tmp_path, script, environment) -> dict:
    """The ``config.yaml`` the agent reads after Render's start command ran with ``environment``; ``script`` is
    replaced by one that does nothing."""
    host = tmp_path / "host"
    for path, content in files.items():
        _write(str(host), path, content.decode("utf-8", errors="replace"))
    (host / script).write_text("", encoding="utf-8")
    python = tmp_path / "bin" / "python"
    python.parent.mkdir(exist_ok=True)
    if not python.exists():
        python.symlink_to(sys.executable)
    run = subprocess.run(
        ["sh", "-c", service["startCommand"]], cwd=host, capture_output=True, text=True, timeout=60, check=False,
        env={"PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}", "PORT": "10000", "HOME": "/home/render",
             "PYTHONPATH": os.pathsep.join(sys.path), **environment})
    assert run.returncode == 0, run.stderr
    return yaml.safe_load((host / script).with_name("config.yaml").read_text(encoding="utf-8"))


needs_sh = pytest.mark.skipif(os.name == "nt", reason="runs the start command of a Linux host")


@needs_sh
@pytest.mark.parametrize("target, folder, name_part", [
    ("agent", "", "-chatbot-"), ("webapp", "agents/helper/", "-helper-agent-")])
def test_the_keys_of_an_agent_come_from_the_environment_of_the_host(
        github, tmp_path, target, folder, name_part):  # noqa: F811
    """With the real generators."""
    answer, files = _publish(github, [_agent(WITH_KEYS)], target)

    assert _holding(files, *KEYS.values()) == []
    service = _service(files, name_part)
    assert _asked(service) == list(KEYS)
    # The person is told: in the answer, and in the README beside the button that publishes the repository.
    [told] = answer["warnings"]
    assert f"{service['name']}: OPENAI_API_KEY, TELEGRAM_TOKEN, SQL_SHOP_DB_PASSWORD" in told and "Render" in told
    assert told in files["README.md"].decode()

    config = _started(files, service, tmp_path, f"{folder}Helper.py", KEYS)

    assert config["nlp"]["openai"]["api_key"] == API_KEY
    assert config["platforms"]["telegram"]["token"] == BOT_TOKEN
    assert config["db"]["sql"][0]["shop"] == {
        "dialect": "postgresql", "database": "shop", "host": "db.shop.lu", "port": 5432, "username": "ana",
        "password": PASSWORD}
    # What was no key is as the user wrote it.
    assert config["nlp"]["mistral"]["api_key"] == "YOUR-API-KEY" and config["nlp"]["pre_processing"] is True


@pytest.mark.parametrize("target, path", [("agent", "config.yaml"), ("webapp", "agents/helper/config.yaml")])
def test_the_agent_starts_on_a_computer_after_what_the_repository_says(github, target, path):  # noqa: F811
    """Only Render's start command fills in the keys: ``python Helper.py`` and Docker read the file as it is."""
    answer, files = _publish(github, [_agent(WITH_KEYS)], target)
    config, readme = files[path].decode(), files["README.md"].decode()

    [told] = answer["warnings"]
    assert f"write each value over its ${{NAME}} in {path}, and do not commit that" in told
    assert ("docker-compose up needs --build" in told) is (target == "webapp")
    # Before the commands, and once.
    assert readme.count(told) == 1 and readme.index(told) < readme.index("## Local Development")
    assert config.startswith("# Each ${NAME} below stands for a key")

    # Done as the file says.
    for name, value in KEYS.items():
        assert config.count(f"${{{name}}}") == 1
        config = config.replace(f"${{{name}}}", value.replace("'", "''"))
    assert yaml.safe_load(config) == yaml.safe_load(WITH_KEYS)


@pytest.fixture
def stub_web_app(monkeypatch):
    """A web app generator that writes the agents' configuration only."""
    class Generator(_WebAppGenerator):
        def __init__(self, buml_model, gui_model, output_dir, **kwargs):
            super().__init__(buml_model, gui_model, output_dir)
            self.yamls = kwargs["agent_config_yamls"]

        def generate(self):
            super().generate()
            for name, text in self.yamls.items():
                _write(self.output_dir, f"agents/{name.lower()}/config.yaml", text or "")

    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=Generator))


def test_each_agent_of_a_web_app_asks_for_its_own_keys(github, stub_web_app):  # noqa: F811
    answer, files = _publish(github, [
        _agent(_config(token=BOT_TOKEN), "Sales"), _agent(_config(password=PASSWORD), "Support"), _agent(None, "Plain"),
    ], "webapp")

    assert _holding(files, *KEYS.values()) == []
    assert _asked(_service(files, "-sales-agent-")) == ["OPENAI_API_KEY", "TELEGRAM_TOKEN"]
    assert _asked(_service(files, "-support-agent-")) == ["OPENAI_API_KEY", "SQL_SHOP_DB_PASSWORD"]
    assert "expandvars" not in _service(files, "-plain-agent-")["startCommand"]
    assert len(answer["warnings"]) == 1


@pytest.mark.parametrize("target", ["agent", "webapp"])
@pytest.mark.parametrize("config_yaml", [None, "", _config()])
def test_an_agent_without_keys_is_published_as_before(github, monkeypatch, target, config_yaml):  # noqa: F811
    """The generator gets the text as the user wrote it, and render.yaml asks for nothing more."""
    given = []
    real = github_deploy_api.get_generator_info

    def info(name):
        generator_class = real(name).generator_class

        def make(*args, **kwargs):
            given.extend([kwargs["config_yaml"]] if name == "agent" else kwargs["agent_config_yamls"].values())
            return generator_class(*args, **kwargs)
        return SimpleNamespace(generator_class=make)

    monkeypatch.setattr(github_deploy_api, "get_generator_info", info)
    answer, files = _publish(github, [_agent(config_yaml)], target)

    assert given == [config_yaml] and answer["warnings"] == []
    service = _service(files, "-chatbot-" if target == "agent" else "-helper-agent-")
    assert _asked(service) == ["OPENAI_API_KEY"]
    assert "expandvars" not in service["startCommand"]
    assert "Keys of the agent" not in files["README.md"].decode()


@needs_sh
@pytest.mark.parametrize("target, folder, name_part", [
    ("agent", "", "-chatbot-"), ("webapp", "agents/helper/", "-helper-agent-")])
@pytest.mark.parametrize("config_yaml, whole", [
    (None, True), (_config(), False), ("", False), ("nlp:\n  language: fr\nplatforms:\ndb:\n", False)],
    ids=["the generator's own", "without a database", "empty", "empty parts"])
def test_an_agent_starts_whatever_its_configuration_leaves_out(
        github, tmp_path, target, folder, name_part, config_yaml, whole):  # noqa: F811
    """The start command set ``db.monitoring`` of a config.yaml that has none, as the editor writes it, and stopped."""
    _, files = _publish(github, [_agent(config_yaml)], target)
    service = _service(files, name_part)

    assert ("c = yaml.safe_load(open('config.yaml')); c['platforms']" in service["startCommand"]) is whole
    config = _started(files, service, tmp_path, f"{folder}Helper.py", {"OPENAI_API_KEY": API_KEY})

    assert config["db"]["monitoring"]["enabled"] is False and config["db"]["streamlit"]["enabled"] is False
    assert config["nlp"]["openai"]["api_key"] == API_KEY and config["platforms"]["websocket"]["host"] == "0.0.0.0"
    if config_yaml and "fr" in config_yaml:
        assert config["nlp"]["language"] == "fr"


def test_publishing_again_replaces_the_keys_and_still_asks_for_them(github):  # noqa: F811
    """The second time the project comes from the repository, where its model file has [REDACTED] for each key."""
    first, _ = _publish(github, [_agent(WITH_KEYS)], "agent")
    repo = github.repos["ana/bot"]
    github.commit_files(repo, {"README.md": "# Ours\n"}, "Our own README")

    agent = _agent(_config(*["[REDACTED]"] * 3).replace("language: en", "language: fr"))
    again, files = _publish(github, [agent], "agent", after=first)

    assert again["success"] and again["warnings"] == first["warnings"]
    assert yaml.safe_load(files["config.yaml"])["nlp"]["language"] == "fr"
    assert _asked(_service(files, "-chatbot-")) == list(KEYS)
    assert yaml.safe_load(files["config.yaml"])["platforms"]["telegram"]["token"] == "${TELEGRAM_TOKEN}"
    assert files["README.md"] == b"# Ours\n"


def test_publishing_over_an_agent_that_was_published_with_its_keys(github, monkeypatch):  # noqa: F811
    with monkeypatch.context() as earlier_version:
        earlier_version.setattr(github_deploy_api, "_without_keys", lambda diagram: diagram)
        first, before = _publish(github, [_agent(WITH_KEYS)], "agent")
    assert _holding(before, API_KEY) == ["config.yaml"]

    answer, files = _publish(github, [_agent(WITH_KEYS)], "agent", after=first)

    assert answer["success"] and answer["conflict_branch"] is None
    assert _holding(files, *KEYS.values()) == [] and _asked(_service(files, "-chatbot-")) == list(KEYS)


def test_a_key_in_the_code_of_a_tool_is_not_committed_and_the_user_is_told(github):  # noqa: F811
    agent = _agent(None)
    agent["model"]["nodes"][0]["data"]["bodies"] = [
        {"id": "b1", "name": f"def call(session):\n    session.reply('{API_KEY}')\n", "replyType": "code"}]

    answer, files = _publish(github, [agent], "agent")

    assert _holding(files, API_KEY) == []
    assert b"[REDACTED]" in files["Helper.py"]
    [told] = answer["warnings"]
    assert "environment variable" in told and told.endswith("(Helper.py).")


def test_the_key_that_personalizes_the_agent_still_reaches_the_generator(github, monkeypatch):  # noqa: F811
    given = {}

    class Generator:
        def __init__(self, _agent, output_dir, **kwargs):
            given.update(kwargs)
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "agent.py", "# agent\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=Generator))
    agent = {**_agent(None), "config": {"system": {"openaiApiKey": API_KEY}, "agentLanguage": "french"}}

    _, files = _publish(github, [agent], "agent")

    assert given["openai_api_key"] == API_KEY and given["config"]["agentLanguage"] == "french"
    assert _holding(files, API_KEY) == []


@pytest.mark.parametrize("config_yaml, names", [
    ("db:\n  monitoring:\n    password: '[REDACTED]'\n  streamlit:\n    password: '[REDACTED]'\n",
     ["MONITORING_DB_PASSWORD", "STREAMLIT_DB_PASSWORD"]),
    ("db:\n  sql:\n  - a:\n      password: '[REDACTED]'\n  - a:\n      password: '[REDACTED]'\n",
     ["SQL_A_DB_PASSWORD", "SQL_A_DB_PASSWORD_2"]),
    ("api_key: '[REDACTED]'\nmy:\n  own-part é:\n    token: '[REDACTED]'\n", ["API_KEY", "OWN_PART_TOKEN"]),
    ("db:\n  sql:\n    main:\n      url: 'postgresql://ana:[REDACTED]@db.shop.lu/shop'\n", ["SQL_MAIN_DB_URL"]),
    ("nlp: [unclosed\nopenai_api_key: '[REDACTED]'\n", []),
])
def test_the_names_of_the_settings(config_yaml, names):
    text, found = github_deploy_api._keys_as_settings(config_yaml)

    assert found == names
    assert [name for name in names if f"${{{name}}}" not in text] == []
    assert ("[REDACTED]" in text) is not bool(names)


@needs_sh
def test_a_managed_database_keeps_the_password_render_gives_it(tmp_path):
    """A personalized chatbot gets its user database from Render, so nobody is asked for its password."""
    from besser.utilities.web_modeling_editor.backend.services.deployment.chatbot_blueprint import (
        add_chatbot_deployment_configs,
    )
    (tmp_path / "Helper.py").write_text("", encoding="utf-8")
    text, names = github_deploy_api._keys_as_settings("db:\n  streamlit:\n    password: '[REDACTED]'\n")
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    add_chatbot_deployment_configs(str(tmp_path), "bot", SimpleNamespace(name="Helper"),
                                   {"personalizationMapping": [{}]}, "a1b2c3", names)
    files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    service = _service(files, "-chatbot-")

    assert _asked(service) == ["OPENAI_API_KEY"]
    assert [variable["key"] for variable in service["envVars"]].count("STREAMLIT_DB_PASSWORD") == 1
    config = _started(files, service, tmp_path, "Helper.py", {"STREAMLIT_DB_PASSWORD": "made-by-render", "STREAMLIT_DB_HOST": "db"})
    assert config["db"]["streamlit"]["password"] == "made-by-render" and config["db"]["streamlit"]["enabled"] is True


@pytest.mark.parametrize("target", ["agent", "webapp"])
def test_nothing_of_the_agents_configuration_is_in_the_log(github, monkeypatch, caplog, target):  # noqa: F811
    """Not the keys, and not what the user wrote: a password can stand in any of its texts."""
    class Generator(_WebAppGenerator):
        def __init__(self, model, *_args, output_dir, **_kwargs):
            super().__init__(model, None, output_dir)

    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=Generator))
    agent = {**_agent(WITH_KEYS), "config": {
        "system": {"openaiApiKey": API_KEY}, "agentLanguage": "french",
        "content": {"greeting": "Hello Ana, the door code is 4711"}}}
    with caplog.at_level("DEBUG", logger="besser"):
        _publish(github, [agent], target)

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert [text for text in (*KEYS.values(), "4711", "greeting", "agentLanguage") if text in logged] == []
