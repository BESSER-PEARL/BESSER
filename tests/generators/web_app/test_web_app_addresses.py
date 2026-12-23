"""A generated web app finds its API and its agents on the host it was opened on.

Every address was ``localhost``, fixed when the app was built. On a phone, localhost is the phone:
the page showed "Error loading data" and no chat connected.
"""
import json
import re
import shutil
import subprocess
import sys

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import AgentComponent, Table
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator

PHONE = "192.168.1.20"


def _generate(output_dir, *agent_names):
    """An app with a table of books and the chat of each agent, in the reverse of the agents' order."""
    domain = DomainModel(name="Catalogue", types={Class(name="Book", attributes={
        Property(name="title", type=StringType)})})
    elements = {Table(name="books")} | {AgentComponent(name=f"chat_{name}", agent_name=name)
                                        for name in reversed(agent_names)}
    screen = Screen(name="Home", description="Home", is_main_page=True, view_elements=elements)
    gui = GUIModel(name="CatalogueGUI", package="", versionCode="1", versionName="1.0",
                   modules={Module(name="M", screens={screen})}, description="")
    agents = [Agent(name) for name in agent_names]
    for agent in agents:
        agent.new_state("initial", initial=True)
    WebAppGenerator(domain, gui, output_dir=str(output_dir), agent_models=agents).generate()
    return output_dir


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("app"), "Alpha", "Beta")


@pytest.fixture(scope="module")
def one_agent_app(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("one"), "Alpha")


def _read(app, *parts):
    return app.joinpath(*parts).read_text(encoding="utf-8")


def _evaluate(tmp_path, source, result, host, env):
    """``result`` after running the TypeScript ``source``, built with ``env``, in a page opened on ``host``
    (None: in no page)."""
    node = shutil.which("node")
    if node is None or subprocess.run([node, "--experimental-strip-types", "-e", ""],
                                      capture_output=True, check=False).returncode:
        pytest.skip("needs Node.js 22.6+ to run TypeScript")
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
    helper = next(line for line in component.splitlines() if line.startswith("const agentOnThisHost"))
    choose = re.search(r"const agentUrl = useMemo\((.*?), \[agentName\]\);", component, re.DOTALL).group(1)
    return _evaluate(tmp_path, f"{helper}\nconst agentName: string = {json.dumps(agent)};\nconst choose = {choose};",
                     "choose()", PHONE, env)


def _compose_arguments(app):
    yaml = pytest.importorskip("yaml")
    arguments = yaml.safe_load(_read(app, "docker-compose.yml"))["services"]["frontend"]["build"]["args"]
    return dict(argument.partition("=")[::2] for argument in arguments)


def _readme_commands(app):
    section = _read(app, "README.md").split("## Run it without Docker\n")[1].split("\n## ")[0]
    return re.findall(r"```bash\n(.*?)```", section, re.DOTALL)


def test_each_chat_connects_to_its_own_agent_on_that_host(app, tmp_path):
    with_docker = _compose_arguments(app)["VITE_AGENT_URLS"]
    frontend = next(block for block in _readme_commands(app) if block.startswith("cd frontend\n"))
    without_docker = re.search(r"^VITE_AGENT_URLS='(.*)' npm run dev$", frontend, re.MULTILINE).group(1)

    for agent_urls in (with_docker, without_docker):
        env = {"VITE_AGENT_URLS": agent_urls}
        assert _chat_address(app, tmp_path, "Alpha", env) == f"ws://{PHONE}:8765"
        assert _chat_address(app, tmp_path, "Beta", env) == f"ws://{PHONE}:8766"


def test_a_chat_uses_a_full_address_as_it_is(app, tmp_path):
    """What the Render deployment writes."""
    env = {"VITE_AGENT_URLS": '{"Beta": "wss://beta.example.com"}', "VITE_AGENT_URL": "wss://alpha.example.com"}

    assert _chat_address(app, tmp_path, "Beta", env) == "wss://beta.example.com"
    assert _chat_address(app, tmp_path, "Alpha", env) == "wss://alpha.example.com"


def test_the_only_agent_needs_no_setting(one_agent_app, tmp_path):
    assert _chat_address(one_agent_app, tmp_path, "Alpha", {}) == f"ws://{PHONE}:8765"
    assert "npm install\nnpm run dev\n" in _read(one_agent_app, "README.md")


def test_no_source_file_of_the_frontend_fixes_localhost(app):
    fixed = [path.name for path in (app / "frontend" / "src").rglob("*.ts*")
             if "://localhost" in path.read_text(encoding="utf-8")]

    assert fixed == []


def test_the_dev_server_is_reachable_from_the_network(app):
    server = _read(app, "frontend", "vite.config.ts").split("server: {")[1].split("}")[0]

    assert "port: 3000," in server and "host: true," in server


def test_the_compose_file_fixes_no_address_and_passes_the_shells_api_url_on(app):
    frontend = _read(app, "docker-compose.yml").split("\n  backend:")[0]

    assert "localhost" not in frontend
    # Without a value, Docker Compose passes on what the shell sets.
    assert _compose_arguments(app)["VITE_API_URL"] == ""


def _config_after(command, agent_dir):
    yaml = pytest.importorskip("yaml")
    subprocess.run([sys.executable, "-c", command], cwd=agent_dir, check=True)
    websocket = yaml.safe_load((agent_dir / "config.yaml").read_text(encoding="utf-8"))["platforms"]["websocket"]
    return websocket["host"], websocket["port"]


def test_the_readme_starts_each_agent_on_the_network_on_its_own_port(tmp_path):
    app = _generate(tmp_path, "Alpha", "Beta")
    for slug, script, port in (("alpha", "Alpha.py", 8765), ("beta", "Beta.py", 8766)):
        block = next(block for block in _readme_commands(app) if block.startswith(f"cd agents/{slug}\n"))
        _, listen, start = block.splitlines()
        agent_dir = app / "agents" / slug

        assert start == f"python {script}" and (agent_dir / script).is_file()
        assert _config_after(re.fullmatch(r'python -c "(.*)"', listen).group(1), agent_dir) == ("0.0.0.0", port)

        # An image built after that still listens on the port docker-compose.yml publishes.
        in_image = re.search(r'^RUN python -c "(.*config\.yaml.*)"$', _read(agent_dir, "Dockerfile"), re.MULTILINE)
        assert _config_after(in_image.group(1), agent_dir) == ("0.0.0.0", 8765)


def test_the_readme_says_how_to_open_the_app_on_a_phone(app):
    before_the_commands = _read(app, "README.md").split("## Run it without Docker")[0]

    assert "On a phone" in before_the_commands and "http://<address of this computer>:3000" in before_the_commands


def test_the_frontend_image_uses_a_supported_node_version(app):
    """Node.js 20 is past its end of life (2026-04-30)."""
    version = re.match(r"FROM node:(\d+)-alpine\n", _read(app, "frontend", "Dockerfile")).group(1)

    assert int(version) >= 22
