import json
import os
import pytest
import yaml
from besser.BUML.metamodel.structural import (
    Class, DomainModel, Property, StringType, IntegerType,
    BinaryAssociation, Multiplicity
)
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.generators.regeneration import RECORD_FILENAME, preview_regeneration
from besser.generators.web_app import WebAppGenerator
from besser.spec_driven_agent.pipeline.constants import REGENERATED_PATHS


@pytest.fixture
def domain_model():
    """Create a minimal domain model for testing."""
    name_prop = Property(name="name", type=StringType)
    email_prop = Property(name="email", type=StringType)
    user = Class(name="User", attributes={name_prop, email_prop})

    title_prop = Property(name="title", type=StringType)
    item = Class(name="Item", attributes={title_prop})

    user_end = Property(name="user_end", type=user, multiplicity=Multiplicity(1, 1))
    item_end = Property(name="item_end", type=item, multiplicity=Multiplicity(0, "*"))
    assoc = BinaryAssociation(name="UserItem", ends={user_end, item_end})

    model = DomainModel(
        name="TestModel",
        types={user, item},
        associations={assoc},
    )
    return model


@pytest.fixture
def gui_model():
    """Create a minimal GUI model for testing."""
    text1 = Text(name="title_text", content="Welcome")
    screen1 = Screen(
        name="Dashboard",
        description="Main dashboard",
        view_elements={text1},
        is_main_page=True,
    )
    module1 = Module(name="AppModule", screens={screen1})
    gui = GUIModel(
        name="TestApp",
        package="com.test.app",
        versionCode="1",
        versionName="1.0",
        modules={module1},
        description="Test web application",
    )
    return gui


def test_web_app_generator_instantiation(domain_model, gui_model):
    """Test that the WebAppGenerator can be instantiated."""
    generator = WebAppGenerator(model=domain_model, gui_model=gui_model)
    assert generator is not None
    assert generator.gui_model is gui_model
    assert generator.agent_model is None


def test_web_app_generator_generate(domain_model, gui_model, tmpdir):
    """Test that generate() runs without errors and produces output."""
    output_dir = tmpdir.mkdir("output")
    generator = WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    # Verify the output directory has content
    generated_files = []
    for root, dirs, files in os.walk(str(output_dir)):
        for f in files:
            generated_files.append(os.path.join(root, f))

    assert len(generated_files) > 0, "WebAppGenerator should produce output files"


def test_web_app_generator_creates_frontend_and_backend(domain_model, gui_model, tmpdir):
    """Test that the generator creates both frontend and backend directories."""
    output_dir = tmpdir.mkdir("output")
    generator = WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    frontend_dir = os.path.join(str(output_dir), "frontend")
    backend_dir = os.path.join(str(output_dir), "backend")

    assert os.path.isdir(frontend_dir), "WebAppGenerator should create a frontend directory"
    assert os.path.isdir(backend_dir), "WebAppGenerator should create a backend directory"


def test_web_app_generator_creates_docker_compose(domain_model, gui_model, tmpdir):
    """Test that generate() creates a docker-compose.yml."""
    output_dir = tmpdir.mkdir("output")
    generator = WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    docker_compose = os.path.join(str(output_dir), "docker-compose.yml")
    assert os.path.isfile(docker_compose), "docker-compose.yml should be generated"

    with open(docker_compose, "r", encoding="utf-8") as f:
        content = f.read()

    assert len(content) > 0, "docker-compose.yml should not be empty"
    # Compose warns on every command that "the attribute `version` is obsolete".
    assert "version:" not in content


def test_web_app_generator_creates_dockerfiles(domain_model, gui_model, tmpdir):
    """Test that Dockerfiles are generated for frontend and backend."""
    output_dir = tmpdir.mkdir("output")
    generator = WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    frontend_dockerfile = os.path.join(str(output_dir), "frontend", "Dockerfile")
    backend_dockerfile = os.path.join(str(output_dir), "backend", "Dockerfile")

    assert os.path.isfile(frontend_dockerfile), "Frontend Dockerfile should be generated"
    assert os.path.isfile(backend_dockerfile), "Backend Dockerfile should be generated"


def _host_binding_agent(name):
    from besser.BUML.metamodel.state_machine.agent import Agent, WebSocketPlatform
    agent = Agent(name)
    agent.platforms.append(WebSocketPlatform())
    agent.new_state(name="initial", initial=True)
    return agent


def _run_dockerfile_config_patch(agent_dir):
    """Run the agent Dockerfile's config.yaml RUN step in ``agent_dir``; return the result."""
    import re
    import subprocess
    import sys
    import yaml

    with open(os.path.join(agent_dir, "Dockerfile"), encoding="utf-8") as f:
        match = re.search(r'^RUN python -c "(.*config\.yaml.*)"$', f.read(), re.MULTILINE)
    assert match, "agent Dockerfile has no config.yaml patch step"
    subprocess.run([sys.executable, "-c", match.group(1)], cwd=agent_dir, check=True)
    with open(os.path.join(agent_dir, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


# Editor-shaped config.yaml (AgentConfigYamlEditor defaults bind localhost).
_EDITOR_AGENT_YAML = """agent:
  check_transitions_delay: 5

platforms:
  websocket:
    host: localhost
    port: 8765
    streamlit:
      host: localhost
      port: 5000
"""


@pytest.mark.parametrize("config_yaml", [None, _EDITOR_AGENT_YAML], ids=["template", "editor_yaml"])
def test_compose_agent_binds_all_interfaces(domain_model, gui_model, tmpdir, config_yaml):
    """A localhost-bound agent is unreachable through the compose port mapping."""
    pytest.importorskip("yaml")
    output_dir = str(tmpdir.mkdir("output"))
    agent = _host_binding_agent("helper")
    WebAppGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=output_dir,
        agent_models=[agent],
        agent_config_yamls={"helper": config_yaml} if config_yaml else None,
    ).generate()

    cfg = _run_dockerfile_config_patch(os.path.join(output_dir, "agents", "helper"))
    ws = cfg["platforms"]["websocket"]
    assert ws["host"] == "0.0.0.0"
    assert ws["streamlit"]["host"] == "0.0.0.0"
    assert ws["port"] == 8765


def test_standalone_agent_config_stays_on_localhost(tmpdir):
    """Outside docker-compose the agent keeps binding localhost."""
    yaml = pytest.importorskip("yaml")
    from besser.generators.agents.baf_generator import BAFGenerator

    output_dir = str(tmpdir.mkdir("output"))
    BAFGenerator(_host_binding_agent("helper"), output_dir=output_dir).generate()
    with open(os.path.join(output_dir, "config.yaml"), encoding="utf-8") as f:
        ws = yaml.safe_load(f)["platforms"]["websocket"]
    assert ws["host"] == "localhost"
    assert ws["streamlit"]["host"] == "localhost"


def test_the_model_output_alone_holds_every_backend_and_client_file(domain_model, gui_model, tmp_path):
    """generate() wrote backend/.dockerignore and generate_model_output() did not. The Spec-Driven Agent checks
    a stored backend against the latter, so it dropped every store and merged no edited file after a model change."""
    def written(folder):
        return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}

    WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path / "all")).generate()
    WebAppGenerator(domain_model, None, output_dir=str(tmp_path / "model")).generate_model_output()

    prefixes = REGENERATED_PATHS["generate_web_app"]
    expected = {rel: content for rel, content in written(tmp_path / "all").items()
                if f"web_app/{rel}".startswith(prefixes)}
    assert written(tmp_path / "model") == expected


IGNORE_FILES = (".gitignore", "frontend/.dockerignore", "backend/.dockerignore")


def test_the_ignore_files_keep_the_lines_of_the_user(domain_model, gui_model, tmp_path):
    """generate() replaced them, so a file of secrets the user had listed could be committed."""
    files = [tmp_path / name for name in IGNORE_FILES]

    def generate():
        WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path)).generate()
        return [file.read_bytes() for file in files]

    first = generate()
    assert generate() == first
    for file, content in zip(files, first):
        file.write_bytes(content + b"\n# Ours\nsecrets.json\n!demo.log\n")
    edited = [file.read_bytes() for file in files]
    assert generate() == edited


def test_an_ignore_file_of_the_user_gets_the_generated_lines_above_its_own(domain_model, gui_model, tmp_path):
    """The last line that matches a file decides: a file the user tracks stays tracked."""
    file = tmp_path / ".gitignore"
    WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path / "new")).generate()
    generated = (tmp_path / "new" / ".gitignore").read_text(encoding="utf-8").splitlines()

    # As Notepad saves it, with a name in another encoding
    file.write_bytes(b"\xef\xbb\xbfsecrets.json\n*.db\n!demo.db\ncaf\xe9/\n")
    WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path)).generate()

    lines = file.read_bytes().splitlines()
    assert lines[-4:] == [b"secrets.json", b"*.db", b"!demo.db", b"caf\xe9/"]
    assert lines[:-4] == [line.encode() for line in generated if line != "*.db"]


def test_an_app_recorded_before_there_were_ignore_files_keeps_those_of_the_user(domain_model, gui_model, tmp_path):
    """BESSER 9.0.3 wrote none, so regenerate() wrote conflict markers into the user's own."""
    def generator(folder="app"):
        return WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path / folder))

    generator().regenerate()
    generated = {name: (tmp_path / "app" / name).read_bytes() for name in IGNORE_FILES}
    record = tmp_path / "app" / RECORD_FILENAME
    data = json.loads(record.read_text(encoding="utf-8"))
    for name in IGNORE_FILES:
        del data["files"][name]
        (tmp_path / "app" / name).write_bytes(b"secrets/\r\nnode_modules/\r\n!keep.db\r\ncaf\xe9/\r\n")
    record.write_text(json.dumps(data), encoding="utf-8")

    preview = preview_regeneration(generator())
    report = generator().regenerate()

    assert preview == report
    assert (sorted(report.merged), report.conflicted, report.not_merged) == (sorted(IGNORE_FILES), [], [])
    for name in IGNORE_FILES:
        lines = (tmp_path / "app" / name).read_bytes().splitlines()
        assert lines[-4:] == [b"secrets/", b"node_modules/", b"!keep.db", b"caf\xe9/"], name
        assert lines[:-4] == [line for line in generated[name].splitlines() if line != b"node_modules/"], name

    # From here on it is an edited file like any other: a line that the user deletes stays deleted
    ours = tmp_path / "app" / ".gitignore"
    ours.write_bytes(ours.read_bytes().replace(b"!keep.db\r\n", b"").replace(b"*.db\r\n", b""))
    edited = ours.read_bytes()
    report = generator().regenerate()
    assert ours.read_bytes() == edited and b"*.db" not in edited.splitlines()
    assert not (report.merged or report.conflicted or report.written)


def test_the_compose_file_carries_the_name_of_the_app_only_when_it_has_one(domain_model, gui_model, tmp_path):
    """Compose names the volume after the project. Without a name of its own an app keeps the one it has: its records."""
    def compose(folder, **options):
        WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path / folder), **options).generate()
        return (tmp_path / folder / "docker-compose.yml").read_text(encoding="utf-8")

    unnamed, named = compose("one"), compose("two", docker_name="library-1a2b3c")
    assert "name" not in yaml.safe_load(unnamed)
    assert yaml.safe_load(named) == {"name": "library-1a2b3c", **yaml.safe_load(unnamed)}
    assert named.endswith(unnamed[unnamed.index("services:"):])


@pytest.mark.parametrize("docker_name", ["", "My Library", "Library", "-library", "a\nservices: {}", "bibliothèque"])
def test_a_name_that_docker_refuses_is_refused_with_a_sentence(domain_model, gui_model, docker_name):
    with pytest.raises(ValueError, match="docker_name must be lowercase letters, digits"):
        WebAppGenerator(domain_model, gui_model, docker_name=docker_name)
