"""A generated web app finds its API and its agents on the host it was opened on.

Every address was ``localhost``, fixed when the app was built. On a phone, localhost is the phone:
the page showed "Error loading data" and no chat connected.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import AgentComponent, Table
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator

PHONE = "192.168.1.20"
# Names the editor accepts; a space or a hyphen of a diagram's title is an underscore in the agent's name.
TITLES = ["Q&A Agent", "Sales (EU)", "O'Brien", "Café", "Help me!", "Ca$h-Desk", 'say "hi"', "it's $5"]
NAMES = [title.replace(" ", "_").replace("-", "_") for title in TITLES]


def _generate(output_dir, *agent_names, chats=None, **options):
    """An app with a table of books and the chat of each agent, or of ``chats``, in the reverse of the agents' order."""
    domain = DomainModel(name="Catalogue", types={Class(name="Book", attributes={
        Property(name="title", type=StringType)})})
    elements = {Table(name="books")} | {AgentComponent(name=f"chat_{name}".replace(" ", "_"), agent_name=name)
                                        for name in reversed(agent_names if chats is None else chats)}
    screen = Screen(name="Home", description="Home", is_main_page=True, view_elements=elements)
    gui = GUIModel(name="CatalogueGUI", package="", versionCode="1", versionName="1.0",
                   modules={Module(name="M", screens={screen})}, description="")
    agents = [Agent(name) for name in agent_names]
    for agent in agents:
        agent.new_state("initial", initial=True)
    WebAppGenerator(domain, gui, output_dir=str(output_dir), agent_models=agents, **options).generate()
    return output_dir


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("app"), "Alpha", "Beta")


@pytest.fixture(scope="module")
def named_app(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("named"), *NAMES)


@pytest.fixture(scope="module")
def one_agent_app(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("one"), "Alpha")


def _read(app, *parts):
    return app.joinpath(*parts).read_text(encoding="utf-8")


def _node():
    node = shutil.which("node")
    if node is None or subprocess.run([node, "--experimental-strip-types", "-e", ""],
                                      capture_output=True, check=False).returncode:
        pytest.skip("needs Node.js 22.6+ to run TypeScript")
    return node


def _evaluate(tmp_path, source, result, host, env):
    """``result`` after running the TypeScript ``source``, built with ``env``, in a page opened on ``host``
    (None: in no page)."""
    node = _node()
    script = tmp_path / "address.ts"
    page = "" if host is None else (f"const location = {{ hostname: {json.dumps(host)} }};\n"
                                    "Object.assign(globalThis, { location, window: { location } });\n")
    script.write_text(page + f"const ENV: any = {json.dumps(env)};\n"
                      + source.replace("import.meta.env", "ENV").replace("export const", "const")
                      + f"\nconsole.log({result});\n", encoding="utf-8")
    return subprocess.run([node, "--experimental-strip-types", "--no-warnings", str(script)],
                          capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize("host, env, address", [
    (PHONE, {}, f"http://{PHONE}:8000"),
    ("localhost", {}, "http://localhost:8000"),
    (None, {}, "http://localhost:8000"),
    # The image built without the argument: the Dockerfile's ENV leaves it empty.
    (PHONE, {"VITE_API_URL": ""}, f"http://{PHONE}:8000"),
    (PHONE, {"VITE_API_URL": "https://api.example.com/"}, "https://api.example.com"),
])
def test_the_app_calls_the_host_it_was_opened_on_unless_built_with_an_address(app, tmp_path, host, env, address):
    client = _read(app, "frontend", "src", "api", "generated", "client.ts")
    definition = next(line for line in client.splitlines() if line.startswith("export const API_BASE_URL"))

    assert _evaluate(tmp_path, definition, "API_BASE_URL", host, env) == address


def _chat_address(app, tmp_path, agent, env):
    component = _read(app, "frontend", "src", "components", "AgentComponent.tsx")
    constants = "\n".join(re.findall(r"^const .+;$", component, re.MULTILINE))
    choose = re.search(r"const agentUrl = useMemo\((.*?), \[agentName\]\);", component, re.DOTALL).group(1)
    return _evaluate(tmp_path, f"{constants}\nconst agentName: string = {json.dumps(agent)};\nconst choose = {choose};",
                     "choose()", PHONE, env)


def _dev_server(app, tmp_path, *, computer="my-mac", **env):
    """The app's Vite config on a ``computer`` of that name, and the variables ``npm run dev`` started with ``env``
    gives the app.

    Runs vite.config.ts itself, with stand-ins for the packages it imports."""
    project = tmp_path / "started" / "frontend"
    shutil.rmtree(project.parent, ignore_errors=True)
    for package, source in (
            ("vite", "export const defineConfig = (config) => config;\n"
                     "export const loadEnv = (mode, folder, prefix) => Object.fromEntries("
                     "Object.entries(process.env).filter(([name]) => name.startsWith(prefix)));\n"),
            ("@vitejs/plugin-react", "export default () => ({});\n"),
            ("@tailwindcss/vite", "export default () => ({});\n")):
        folder = project / "node_modules" / package
        folder.mkdir(parents=True)
        (folder / "package.json").write_text('{"type": "module", "exports": "./index.js"}', encoding="utf-8")
        (folder / "index.js").write_text(source, encoding="utf-8")
    shutil.copy(app / "frontend" / "vite.config.ts", project)
    (project / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    shutil.copy(app / "docker-compose.yml", project.parent)
    (project / "start.mjs").write_text(
        'import os from "node:os";\nimport { syncBuiltinESMExports } from "node:module";\n'
        f"os.hostname = () => {json.dumps(computer)};\nsyncBuiltinESMExports();\n"
        'const { default: config } = await import("./vite.config.ts");\n'
        'const added = config.plugins.map((plugin) => plugin.config?.({}, { mode: "development" })?.define ?? {});\n'
        "console.log(JSON.stringify({ server: config.server, define: Object.assign({}, ...added) }));\n",
        encoding="utf-8")
    inherited = {name: value for name, value in os.environ.items() if not name.startswith("VITE_")}
    out = subprocess.run([_node(), "--experimental-strip-types", "--no-warnings", "start.mjs"], cwd=project,
                         env={**inherited, **env}, capture_output=True, text=True, check=True).stdout
    started = json.loads(out)
    variables = {name.removeprefix("import.meta.env."): json.loads(value)
                 for name, value in started["define"].items()}
    return started["server"], {**env, **variables}


def _compose_arguments(app):
    yaml = pytest.importorskip("yaml")
    arguments = yaml.safe_load(_read(app, "docker-compose.yml"))["services"]["frontend"]["build"]["args"]
    return dict(argument.partition("=")[::2] for argument in arguments)


def _readme_commands(app):
    section = _read(app, "README.md").split("## Run it without Docker\n")[1].split("\n## ")[0]
    return re.findall(r"```bash\n(.*?)```", section, re.DOTALL)


def test_each_chat_connects_to_its_own_agent_on_that_host(app, tmp_path):
    with_docker = {"VITE_AGENT_URLS": _compose_arguments(app)["VITE_AGENT_URLS"]}
    _, without_docker = _dev_server(app, tmp_path)
    # Pointing the app at another backend changes nothing for its agents.
    _, other_backend = _dev_server(app, tmp_path, VITE_API_URL="https://api.example.com")

    for env in (with_docker, without_docker, other_backend):
        assert _chat_address(app, tmp_path, "Alpha", env) == f"ws://{PHONE}:8765"
        assert _chat_address(app, tmp_path, "Beta", env) == f"ws://{PHONE}:8766"


def test_a_chat_finds_its_agent_whatever_its_name(named_app, tmp_path):
    """The GUI holds the title as typed. A title with a hyphen fell back to the first agent."""
    _, env = _dev_server(named_app, tmp_path)

    for place, title in enumerate(TITLES):
        assert _chat_address(named_app, tmp_path, title, env) == f"ws://{PHONE}:{8765 + place}", title


@pytest.mark.parametrize("env", [{"VITE_AGENT_URLS": '{"Beta": "wss://beta.example.com"}'},
                                 {"VITE_AGENT_URL": "wss://beta.example.com"}])
def test_an_agent_address_that_is_set_wins_over_the_compose_file(app, tmp_path, env):
    _, started = _dev_server(app, tmp_path, **env)

    assert started == env
    assert _chat_address(app, tmp_path, "Beta", started) == "wss://beta.example.com"


def test_the_readme_starts_the_frontend_with_a_command_every_shell_takes(app):
    """``NAME=value npm run dev`` is no command in the shells of Windows."""
    assert "cd frontend\nnpm install\nnpm run dev\n" in _readme_commands(app)


def test_the_frontend_readme_says_where_each_chat_connects(app):
    readme = " ".join(_read(app, "frontend", "README.md").split())

    assert "Each chat connects to its own agent there, on the port that `docker-compose.yml`" in readme
    assert "port 8765 for its agent" not in readme


def test_the_frontend_readme_gives_docker_its_addresses_where_docker_reads_them(app, tmp_path):
    """It named frontend/.env only, and the image hides an address set there: its Dockerfile sets each of these
    variables, empty when Docker Compose passes none, and Vite takes a variable that is set over the file's."""
    file_part, _, docker_part = _read(app, "frontend", "README.md").partition("Docker Compose does not use")
    in_the_file = set(re.findall(r"\bVITE_\w+(?==)", file_part))
    set_by_the_image = set(re.findall(r"^ENV (VITE_\w+)=", _read(app, "frontend", "Dockerfile"), re.MULTILINE))

    assert "`npm run dev` and `npm run build`" in file_part
    assert in_the_file == set_by_the_image == {"VITE_API_URL", "VITE_AGENT_URL", "VITE_AGENT_URLS"}

    # The API's address: in the shell, which Compose passes on for an argument without a value.
    assert "```bash\nVITE_API_URL=https://api.example.com docker compose up --build\n```" in docker_part
    assert _compose_arguments(app)["VITE_API_URL"] == ""

    # An agent's: in docker-compose.yml, in place of its port.
    address = re.search(r'`("wss://[^`]+")` in place of its port', " ".join(docker_part.split())).group(1)
    agent_urls = _compose_arguments(app)["VITE_AGENT_URLS"].replace("8766", address)
    env = {"VITE_AGENT_URLS": agent_urls, "VITE_AGENT_URL": ""}
    assert _chat_address(app, tmp_path, "Beta", env) == json.loads(address)
    assert _chat_address(app, tmp_path, "Alpha", env) == f"ws://{PHONE}:8765"


def test_a_chat_uses_a_full_address_as_it_is(app, tmp_path):
    """What the Render deployment writes."""
    env = {"VITE_AGENT_URLS": '{"Beta": "wss://beta.example.com"}', "VITE_AGENT_URL": "wss://alpha.example.com"}

    assert _chat_address(app, tmp_path, "Beta", env) == "wss://beta.example.com"
    assert _chat_address(app, tmp_path, "Alpha", env) == "wss://alpha.example.com"


@pytest.mark.parametrize("names", [("Helper", "Greeter"), ("Greeter", "Helper"), ("Greeter",)], ids="-".join)
def test_a_chat_with_an_agent_on_telegram_connects_to_nothing(tmp_path, names):
    """Without an address, the chat of Greeter connected to port 8765: Helper answered in it."""
    app = _generate(tmp_path / "app", *names, agent_configs={"Greeter": {"agentPlatform": "telegram"}})
    readme = _read(app, "frontend", "README.md")
    port = 8765 + ("Helper" in names and names.index("Helper"))
    own, one = f"ws://{PHONE}:{port}", "wss://helper.example.com"

    for env, address in (
            ({"VITE_AGENT_URLS": _compose_arguments(app).get("VITE_AGENT_URLS", "")}, own),  # with Docker Compose
            (_dev_server(app, tmp_path)[1], own),
            ({"VITE_AGENT_URL": one}, one),
            ({"VITE_AGENT_URLS": json.dumps({"Helper": one})}, one),
            ({"VITE_AGENT_URLS": json.dumps({"Helper": one}), "VITE_AGENT_URL": one}, one)):
        assert _chat_address(app, tmp_path, "Greeter", env) == "null", env
        if "Helper" in names:
            assert _chat_address(app, tmp_path, "Helper", env) == address, env
    assert "to nothing, and say why on the page:\n\n- Greeter is on Telegram. It has no chat here.\n\n" in readme
    assert ("Each chat connects to its own agent" in readme) == ("VITE_AGENT_URL" in readme) == ("Helper" in names)


@pytest.mark.parametrize("names, chat, why", [
    (("Alpha", "Beta"), "Old name", 'This app has no agent called "Old name".'), (("Alpha", "Beta"), "", None),
    # The editor keeps the old name in a chat when its agent is renamed.
    (("Alpha",), "Old name", None), (("Alpha",), "", None),
    (("On_Phone",), "Old name", "On_Phone is on Telegram. It has no chat here."),
    (("On_Phone", "Alpha"), "", "On_Phone is on Telegram. It has no chat here."),
    (("Alpha", "On_Phone"), "On Phone", "On Phone is on Telegram. It has no chat here."),
])
def test_a_chat_that_does_not_have_the_name_of_an_agent(tmp_path, caplog, names, chat, why):
    """It talks to the first agent when it has no name, and to the only one: ``why`` it connects to nothing else."""
    app = _generate(tmp_path / "app", *names, chats=[chat], agent_configs={
        name: {"agentPlatform": "telegram" if name == "On_Phone" else "websocket"} for name in names})

    _, env = _dev_server(app, tmp_path)
    assert _chat_address(app, tmp_path, chat, env) == ("null" if why else f"ws://{PHONE}:8765")
    assert re.findall(r"^- (.+)", _read(app, "frontend", "README.md"), re.MULTILINE) == ([why] if why else [])
    warned = [message for message in caplog.messages if "connects to nothing" in message]
    assert warned == ([f"The chat with agent '{chat}' connects to nothing: {why}"] if why else [])
    readme_of_the_agent = _read(app, "agents", "alpha", "readme.txt") if "Alpha" in names else ""
    assert ("The web app shows the chat of this agent." in readme_of_the_agent) == (why is None)


def test_the_only_agent_needs_no_setting(one_agent_app, tmp_path):
    assert _chat_address(one_agent_app, tmp_path, "Alpha", {}) == f"ws://{PHONE}:8765"
    assert "npm install\nnpm run dev\n" in _read(one_agent_app, "README.md")


def test_no_source_file_of_the_frontend_fixes_localhost(app):
    fixed = [path.name for path in (app / "frontend" / "src").rglob("*.ts*")
             if "://localhost" in path.read_text(encoding="utf-8")]

    assert fixed == []


@pytest.mark.parametrize("name, names", [
    ("My-Mac.local", ["my-mac.local", "my-mac"]),
    ("DESKTOP-7", ["desktop-7", "desktop-7"]),
    ("my-mac.example.org", ["my-mac.example.org", "my-mac"]),
])
def test_the_dev_server_is_reachable_from_the_network(app, tmp_path, name, names):
    """By the computer's address, or by its own name in the network: http://my-mac.local:3000 or http://my-mac:3000.
    Other names stay refused, and a browser sends a name in small letters."""
    server, _ = _dev_server(app, tmp_path, computer=name)

    assert server == {"port": 3000, "host": True, "allowedHosts": [".local", *names]}


def test_the_compose_file_fixes_no_address_and_passes_the_shells_api_url_on(app):
    frontend = _read(app, "docker-compose.yml").split("\n  backend:")[0]

    assert "localhost" not in frontend
    # Without a value, Docker Compose passes on what the shell sets.
    assert _compose_arguments(app)["VITE_API_URL"] == ""


def test_the_compose_file_is_valid_whatever_an_agent_is_called(named_app):
    """Compose refuses the whole file over a service called café_agent, and reads "$" as a variable."""
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load(_read(named_app, "docker-compose.yml"))
    agents = [name for name in compose["services"] if name not in ("frontend", "backend")]

    assert agents == ["q_a_agent_agent", "sales_eu_agent", "o_brien_agent", "agent-4", "help_me_agent",
                      "ca_h_desk_agent", "say_hi_agent", "it_s_5_agent"]
    assert all(re.fullmatch(r"[a-zA-Z0-9._-]+", name) for name in (*compose["services"], *compose["volumes"]))
    assert compose["services"]["backend"]["depends_on"] == agents
    for name in agents:
        volumes = [volume.split(":")[0] for volume in compose["services"][name]["volumes"]]
        assert set(volumes) <= set(compose["volumes"])
        assert (named_app / compose["services"][name]["build"]["context"] / "Dockerfile").is_file()
    agent_urls = _compose_arguments(named_app)["VITE_AGENT_URLS"]
    assert "$" not in agent_urls.replace("$$", "")
    assert list(json.loads(agent_urls.replace("$$", "$"))) == NAMES


def test_agents_whose_names_differ_only_in_capitals_each_start(tmp_path):
    """The README sent both to the folder of the first, and Compose refused the file: 'my_bot_agent already defined'."""
    yaml = pytest.importorskip("yaml")
    names = ["My_Bot", "my_bot", "my_bot_2"]
    app = _generate(tmp_path, *names)
    services = yaml.safe_load(_read(app, "docker-compose.yml"))["services"]
    commands = [block for block in _readme_commands(app) if block.startswith("cd agents/")]

    assert list(services) == ["frontend", "backend", "my_bot_agent", "my_bot_2_agent", "my_bot_2_2_agent"]
    assert services["frontend"]["depends_on"] == list(services)[1:]
    for name, service, command in zip(names, list(services.values())[2:], commands):
        folder = app / service["build"]["context"]
        # By listing it: a file system may take my_bot.py for My_Bot.py.
        assert f"{name}.py" in os.listdir(folder)
        assert service["command"] == ["python", f"{name}.py"]
        assert (folder / service["build"]["dockerfile"]).is_file()
        assert command.startswith(f"cd agents/{folder.name}\n") and command.endswith(f' "{name}.py"\n')


# Stands in for the agent framework, which is not installed with BESSER: an agent that keeps its settings as BAF
# 4.6.1 does (config.yaml flattened, read when it runs) and says which it runs with. Every other module is a mock.
FRAMEWORK = {
    "baf/__init__.py": """
import importlib.machinery
import sys
from unittest.mock import MagicMock

class Mocks:
    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.startswith("baf.") else None

    def create_module(self, spec):
        return MagicMock(__all__=[])

    def exec_module(self, module):
        pass

sys.meta_path.append(Mocks())
""",
    "baf/platforms/websocket.py": """
from types import SimpleNamespace

WEBSOCKET_HOST = SimpleNamespace(name="platforms.websocket.host", type=str)
WEBSOCKET_PORT = SimpleNamespace(name="platforms.websocket.port", type=int)
""",
    "baf/core/agent.py": """
import json
from unittest.mock import MagicMock

import yaml

class Agent:
    def __init__(self, name, **options):
        pass

    def __getattr__(self, name):
        return MagicMock()

    def load_properties(self, path):
        self.settings = {}
        with open(path, encoding="utf-8") as config:
            self._flatten(yaml.safe_load(config) or {}, "")

    def _flatten(self, value, name):
        if isinstance(value, dict):
            for key, inner in value.items():
                self._flatten(inner, f"{name}.{key}" if name else key)
        else:
            self.settings[name] = value

    def set_property(self, prop, value):
        assert isinstance(value, prop.type)
        self.settings[prop.name] = value

    def run(self):
        print(json.dumps(self.settings))
""",
}


@pytest.fixture(scope="module")
def framework(tmp_path_factory):
    """The environment of a shell in which the agent framework is installed."""
    pytest.importorskip("yaml")
    folder = tmp_path_factory.mktemp("framework")
    for name, source in FRAMEWORK.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(source, encoding="utf-8")
    return {**os.environ, "PYTHONPATH": str(folder)}


def _started_with(run):
    """The settings the agent runs with. It ran once: a second start would print them again."""
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _start(app, block, env):
    """Run the README's commands of one agent; return the settings the agent runs with."""
    folder, *commands = block.splitlines()
    for command in commands:
        python, *arguments = shlex.split(command)
        assert python == "python"
        run = subprocess.run([sys.executable, *arguments], cwd=app / folder.removeprefix("cd "), env=env,
                             capture_output=True, text=True, check=False)
    return _started_with(run)


def _address(settings):
    return settings["platforms.websocket.host"], settings["platforms.websocket.port"]


def _address_in_the_image(agent_dir):
    """Run the step of the agent's Dockerfile that changes config.yaml, which the image has a copy of."""
    yaml = pytest.importorskip("yaml")
    command = re.search(r'^RUN python -c "(.*config\.yaml.*)"$', _read(agent_dir, "Dockerfile"), re.MULTILINE)
    subprocess.run([sys.executable, "-c", command.group(1)], cwd=agent_dir, check=True)
    websocket = yaml.safe_load((agent_dir / "config.yaml").read_text(encoding="utf-8"))["platforms"]["websocket"]
    return websocket["host"], websocket["port"]


def test_the_readme_starts_each_agent_on_the_network_on_its_own_port(app, framework):
    blocks = [block for block in _readme_commands(app) if block.startswith("cd agents/")]

    assert [block.splitlines()[0] for block in blocks] == ["cd agents/alpha", "cd agents/beta"]
    assert [_address(_start(app, block, framework)) for block in blocks] == [("0.0.0.0", 8765), ("0.0.0.0", 8766)]


def test_the_readme_starts_an_agent_whatever_its_name(named_app, framework, tmp_path):
    """``python Q&A_Agent.py`` runs ``python Q``, and then a command the shell does not have."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("needs bash to run the README's commands")
    (tmp_path / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    (tmp_path / "python").chmod(0o755)
    env = {**framework, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    blocks = [block for block in _readme_commands(named_app) if block.startswith("cd agents/")]

    assert len(blocks) == len(NAMES)
    for place, block in enumerate(blocks):
        run = subprocess.run([bash, "-ec", block], cwd=named_app, env=env, capture_output=True, text=True, check=False)
        assert _address(_started_with(run)) == ("0.0.0.0", 8765 + place)
    # An interactive shell reads "!" inside double quotes as a command of its history.
    assert blocks[NAMES.index("Help_me!")].endswith(" 'Help_me!.py'\n")


@pytest.mark.parametrize("config", [
    "# mine\nnlp:\n  openai:\n    api_key: 'x'  # the team's key\n",
    "nlp: {openai: {api_key: x}}\nplatforms:\n  websocket:\n    # this computer only\n    host: localhost\n"
    "    port: 9000  # 8765 is taken\n",
    "platforms:\n",
    "# nothing yet\n",
])
def test_the_readme_starts_an_agent_with_its_own_config_and_leaves_the_file_alone(tmp_path, framework, config):
    """The command wrote config.yaml anew, without its comments. The user's file may have no ``platforms``."""
    app = _generate(tmp_path, "Alpha")
    agent_dir = app / "agents" / "alpha"
    (agent_dir / "config.yaml").write_text(config, encoding="utf-8")
    block = next(block for block in _readme_commands(app) if block.startswith("cd agents/"))

    settings = _start(app, block, framework)

    assert _address(settings) == ("0.0.0.0", 8765)
    assert settings.get("nlp.openai.api_key") == ("x" if "api_key" in config else None)
    assert _read(agent_dir, "config.yaml") == config
    assert _address_in_the_image(agent_dir) == ("0.0.0.0", 8765)


def test_the_api_contract_names_no_localhost_address(app):
    """Coding agents read these files, and would write the old address back into the app."""
    base_url = json.loads(_read(app, "backend", "api_contract.json"))["base_url"]
    line = _read(app, "backend", "API.md").split("- Base URL: ")[1].split("\n- ")[0]

    assert base_url == {"env": "VITE_API_URL", "default": "http://<host the page was opened on>:8000", "port": 8000}
    assert "`VITE_API_URL`, else port 8000 of the host the page was opened on" in line
    assert "http://localhost" not in line


def test_the_compose_file_gives_the_frontend_image_no_api_address(app):
    """What the Spec-Driven Agent's screen check relies on to trust its own build (docs: validation.rst)."""
    from besser.spec_driven_agent.repair.scaffold_repair import _image_api_url

    assert _image_api_url(str(app), str(app / "frontend")) == ""


def test_the_scaffold_repair_of_the_spec_driven_agent_changes_nothing(tmp_path):
    """It rewrites localhost addresses and adds missing files: a generated app has neither."""
    from besser.spec_driven_agent.repair.scaffold_repair import ensure_frontend_scaffold

    app = _generate(tmp_path, "Alpha", "Beta")
    before = {path: path.read_bytes() for path in app.rglob("*") if path.is_file()}

    assert ensure_frontend_scaffold(str(app)) == []
    assert {path: path.read_bytes() for path in app.rglob("*") if path.is_file()} == before


def test_the_spec_driven_agent_finds_nothing_wrong_with_the_frontends_imports(app):
    """It took 'node:fs' of vite.config.ts for a missing package and advised to declare it: npm refuses that."""
    from besser.spec_driven_agent.validation.frontend_resolution import collect_frontend_resolution_issues

    assert collect_frontend_resolution_issues(str(app)) == []


def _imported_files(source):
    return re.findall(r'^(?:import|export) .*? from "(\./[^"]+)";', source, re.MULTILINE)


def test_an_app_without_screens_opens(tmp_path):
    """Its App.tsx imported ./pages/Home and ./data/ui_components.json, which nobody writes: the page stayed blank."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    gui = GUIModel(name="Empty", package="", versionCode="1", versionName="1.0", modules=set(), description="")
    WebAppGenerator(DomainModel(name="Catalogue", types={book}), gui, output_dir=str(tmp_path)).generate()
    src = tmp_path / "frontend" / "src"
    imported = _imported_files((src / "App.tsx").read_text(encoding="utf-8"))

    assert imported
    for path in imported:
        assert any((src / f"{path}{ending}").is_file() for ending in ("", ".tsx", ".ts")), path


def test_the_types_of_a_model_without_classes_are_a_module(app, tmp_path):
    """client.ts imports types.ts. TypeScript refuses the import of a file that exports nothing."""
    gui = GUIModel(name="Empty", package="", versionCode="1", versionName="1.0", modules=set(), description="")
    WebAppGenerator(DomainModel(name="Empty"), gui, output_dir=str(tmp_path)).generate()

    def exports(folder):
        return re.findall(r"^export .*", _read(folder, "frontend", "src", "api", "generated", "types.ts"), re.MULTILINE)

    assert [line.split(";")[0] for line in exports(tmp_path)] == ["export {}"]
    assert exports(app) and not any("{}" in line for line in exports(app))


def test_the_documentation_gives_the_commands_of_the_readme(tmp_path):
    app = _generate(tmp_path, "Helper")
    docs = Path(__file__).parents[3] / "docs" / "source" / "generators" / "full_web_app.rst"
    section = docs.read_text(encoding="utf-8").split("Without Docker\n^^^")[1].split("\nCustomization\n---")[0]
    blocks = re.findall(r"\.\. code-block:: bash\n\n((?:   .+\n)+)", section)

    assert [re.sub(r"^   ", "", block, flags=re.MULTILINE) for block in blocks] == _readme_commands(app)


def test_the_readme_says_how_to_open_the_app_on_a_phone(app):
    before_the_commands = _read(app, "README.md").split("## Run it without Docker")[0]

    assert "On a phone" in before_the_commands and "http://<address of this computer>:3000" in before_the_commands


def test_the_frontend_image_uses_a_supported_node_version(app):
    """Node.js 20 is past its end of life (2026-04-30)."""
    version = re.match(r"FROM node:(\d+)-alpine\n", _read(app, "frontend", "Dockerfile")).group(1)

    assert int(version) >= 22
