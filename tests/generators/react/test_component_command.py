"""``besser component``: a component for code of your own, added by one command, and the unused files taken out."""
import json
import tomllib

import pytest

from besser.cli import commands
from besser.cli.component_command import _Refused, _with_component, add_component, remove_unused

CHART = "web_app/frontend/src/components/charts/BarChartComponent.tsx"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A new project with web pages, built."""
    monkeypatch.chdir(tmp_path)
    assert commands.init(".", kind="gui").exit_code == 0
    assert commands.build().exit_code == 0
    return tmp_path


def snapshot(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_a_component_comes_with_what_it_needs_and_stays(project):
    before = snapshot(project)
    assert CHART not in before

    added = add_component("BarChartComponent")
    assert (added.exit_code, added.errors) == (0, [])
    after = snapshot(project)
    assert set(before) < set(after) and CHART in after
    assert "recharts" in json.loads(after["web_app/frontend/package.json"])["dependencies"]
    assert "node_modules/recharts" in json.loads(after["web_app/frontend/package-lock.json"])["packages"]
    assert b".recharts" in after["web_app/frontend/src/index.css"]
    assert b".recharts" not in before["web_app/frontend/src/index.css"]
    assert tomllib.loads(after["besser.toml"].decode())["output"]["web_app"]["options"]["components"] == [
        "BarChartComponent"]

    again = add_component("BarChartComponent")
    assert (again.exit_code, again.files) == (0, [])
    assert snapshot(project) == after
    assert commands.build().files == []
    assert remove_unused().data["unused"] == []


def test_a_component_you_deleted_comes_back_when_you_ask_for_it(project):
    add_component("BarChartComponent")
    whole = snapshot(project)
    for name in ("BarChartComponent.tsx", "ChartFrame.tsx"):
        (project / CHART).with_name(name).unlink()
    commands.build()
    assert CHART not in snapshot(project)
    assert add_component("BarChartComponent").exit_code == 0
    assert snapshot(project) == whole


def test_the_unused_files_are_listed_and_leave_with_yes_only(project):
    clean, config = snapshot(project), (project / "besser.toml").read_bytes()
    add_component("BarChartComponent")
    (project / "besser.toml").write_bytes(config)
    before = snapshot(project)

    listed = remove_unused()
    assert CHART in listed.data["unused"] and CHART in listed.text
    assert snapshot(project) == before
    assert remove_unused(delete=True).data["deleted"] == listed.data["unused"]
    assert snapshot(project) == clean


def test_a_component_and_fewer_routes_go_together(project):
    """The command changes nothing about the routes that the settings leave out, or that the app keeps."""
    routes = "web_app/backend/api_contract.json"
    client = "web_app/frontend/src/api/generated/client.ts"
    toml = (project / "besser.toml").read_text(encoding="utf-8")
    assert 'extra_routes = "auto"' in toml
    (project / "besser.toml").write_text(toml.replace(', extra_routes = "auto"', ""), encoding="utf-8")
    assert commands.build().exit_code == 0  # an app from before that option: every route
    whole = snapshot(project)
    assert b"/book/bulk/" in whole[routes] and b"/book/bulk/" in whole[client]
    (project / "besser.toml").write_text(toml.replace('"auto"', '"none"'), encoding="utf-8")
    assert commands.build().exit_code == 0
    assert add_component("BarChartComponent").exit_code == 0
    kept = snapshot(project)
    assert CHART in kept and (kept[routes], kept[client]) == (whole[routes], whole[client])

    (project / "besser.toml").write_text(
        (project / "besser.toml").read_text(encoding="utf-8").replace("tests = true", "tests = true, remove_left_out = true"),
        encoding="utf-8")
    assert commands.build().exit_code == 0
    fewer = snapshot(project)
    assert CHART in fewer and b"/book/bulk/" not in fewer[routes] and b"/book/bulk/" not in fewer[client]
    assert remove_unused().data["unused"] == []


def test_other_changes_waiting_for_a_build_are_not_taken_along(project):
    toml = (project / "besser.toml").read_text(encoding="utf-8")
    assert "tests = true" in toml
    (project / "besser.toml").write_text(toml.replace("tests = true", "tests = false"), encoding="utf-8")
    before = snapshot(project)
    refused = remove_unused(delete=True)
    assert refused.exit_code == 2 and "besser build" in refused.errors[0]
    assert snapshot(project) == before


def test_a_component_that_cannot_be_built_is_not_remembered(project):
    (project / "model.py").write_text("nothing = 1\n", encoding="utf-8")
    before = snapshot(project)
    assert add_component("BarChartComponent").exit_code != 0
    assert snapshot(project) == before


def test_a_name_that_is_no_component_lists_them(project):
    refused = add_component("Chart")
    assert refused.exit_code == 2 and "BarChartComponent" in refused.errors[0]


@pytest.mark.parametrize("options", [
    "",
    "options = {}\n",
    'options = { tests = true, docker_name = "a" }  # mine\n',
    'options = { components = [], tests = true }\n',
    'options = { components = ["FormBlock"] }\n',
    '\n[output.app.options]\ntests = true  # mine\n',
    '\n[output.app.options]\ncomponents = [\n  "FormBlock",  # mine\n]\n',
])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_only_the_option_changes_in_the_configuration(options, newline):
    text = ('# my project\nmodel = "model.py"\n\n[output.api]\ngenerator = "backend"\ndir = "api"\noptions = { tests = true }\n\n'
            f'[output.app]\ngenerator = "web_app"\ndir = "app"\n{options}\n[output.db]\ngenerator = "sql"\ndir = "db"\n'
            ).replace("\n", newline)
    edited = _with_component(text, "app", "MapBlock")
    data, expected = tomllib.loads(edited), tomllib.loads(text)
    names = expected["output"]["app"].setdefault("options", {}).get("components", [])
    expected["output"]["app"]["options"]["components"] = ["MapBlock", *names]
    assert data == expected
    assert edited.count("#") == text.count("#")
    assert edited.count("\n") == edited.count(newline)


def test_options_it_cannot_edit_are_left_to_you():
    with pytest.raises(_Refused, match='components = \\["MapBlock"\\]'):
        _with_component('output = { app = { generator = "web_app", dir = "app" } }\n', "app", "MapBlock")
