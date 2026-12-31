"""One setting gives the same files wherever it is given: Python, ``--option``, ``besser.toml`` and the web editor."""
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from besser.cli import commands
from besser.cli.loading import load_models
from besser.generators.generated_header import without_header
from besser.generators.registry import get_generator
from besser.utilities.web_modeling_editor.backend.backend import app


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """The starter with pages, as a project of the editor."""
    path = tmp_path_factory.mktemp("project") / "shop.json"
    assert commands.new(str(path), kind="gui", agent_files=False).exit_code == 0
    return path


# What the command and the editor add to say how the code was made.
_RECORDS = {".besser_generated.json", "BESSER_GENERATION.md"}


def _files(folder) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): without_header(path.read_bytes()) for path in folder.rglob("*")
            if path.is_file() and path.name not in _RECORDS}


def _from_python(generator_id, project, options, folder):
    spec, loaded = get_generator(generator_id), load_models(str(project))
    spec.load_class()(*(loaded.of_kind(kind)[0].model for kind in spec.models), output_dir=str(folder), **options).generate()


def _from_the_command(generator_id, project, options, folder):
    result = commands.generate(generator_id, str(project), str(folder), commands.option_assignments(options))
    assert result.exit_code == 0, result.errors


def _from_besser_toml(generator_id, project, options, folder):
    def toml(value):
        return json.dumps(value)
    config = folder.with_suffix(".toml")
    given = ", ".join(f"{name} = {toml(value)}" for name, value in options.items())
    config.write_text(f'model = {toml(project.as_posix())}\n[output.app]\ngenerator = "{generator_id}"\n'
                      f'dir = "{folder.name}"\noptions = {{ {given} }}\n', encoding="utf-8")
    result = commands.build(config_path=str(config))
    assert result.exit_code == 0, result.errors


def _from_the_editor(generator_id, project, options, folder):
    exported = json.loads(project.read_text(encoding="utf-8"))
    # The editor titles a web app after the project, the others after the model: the same name here
    name = load_models(str(project)).of_kind("domain")[0].model.name
    request = {**exported.get("project", exported), "name": name, "settings": {"generator": generator_id, "config": options}}
    answer = TestClient(app).post("/besser_api/generate-output-from-project", json=request)
    assert answer.status_code == 200, answer.text
    zipfile.ZipFile(io.BytesIO(answer.content)).extractall(folder)


@pytest.mark.parametrize("generator_id", ["backend", "web_app"])
@pytest.mark.parametrize("options", [
    {},
    {"extra_routes": "none"},
    {"extra_routes": "auto", "docker": False},
    {"extra_routes": ["bulk", "links"], "tests": True, "docker": True},
    {"extra_routes": ["paginated"], "http_methods": ["GET", "POST", "PUT", "DELETE"], "tests": False},
], ids=str)
def test_a_setting_gives_the_same_files_everywhere(tmp_path, project, generator_id, options):
    written = {}
    for ask in (_from_python, _from_the_command, _from_besser_toml, _from_the_editor):
        folder = tmp_path / ask.__name__.strip("_")
        ask(generator_id, project, options, folder)
        written[ask.__name__] = _files(folder)

    first = written.pop("_from_python")
    assert len(first) > 10
    for name, files in written.items():
        assert sorted(files) == sorted(first), name
        assert [path for path in files if files[path] != first[path]] == [], name


def test_fewer_methods_give_the_same_backend_everywhere(tmp_path, project):
    test_a_setting_gives_the_same_files_everywhere(
        tmp_path, project, "backend", {"http_methods": ["GET"], "extra_routes": ["links"], "tests": True})


def test_the_components_named_in_the_editors_request_are_written(tmp_path, project):
    path = "frontend/src/components/runtime/{}.tsx"
    written = {}
    for names in ([], ["FormBlock", "TableBlock"]):
        folder = tmp_path / str(len(names))
        _from_the_editor("web_app", project, {"components": names}, folder)
        written[len(names)] = set(_files(folder))
    assert path.format("FormBlock") not in written[0]
    assert {path.format("FormBlock"), path.format("TableBlock")} <= written[2]
