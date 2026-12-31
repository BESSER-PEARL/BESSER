"""``besser plan``, the options of ``besser.toml`` as they are typed, and the lean project of ``besser init``."""

import json
import re

import pytest

from besser.cli.commands import parse_options
from besser.generators.registry import GeneratorSpec, get_generator

EXTRA = re.compile(r"/(bulk|paginated)/|\}/\w+/")
# besser.toml as 'besser init' wrote it before there were extra_routes.
EARLIER = ('model = "library.py"\n[output.backend]\ngenerator = "backend"\ndir = "backend"\n'
           "options = { tests = true, uniform_responses = true }\n")


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _tree(folder) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts}


def _routes(folder) -> set[str]:
    contract = json.loads((folder / "api_contract.json").read_text(encoding="utf-8"))
    return {f"{route['method']} {route['path']}" for route in contract["routes"]}


@pytest.mark.parametrize("kind, output", [("domain", "backend"), ("gui", "web_app")])
def test_plan_lists_what_build_then_writes_and_writes_nothing(besser, tmp_path, kind, output):
    besser("init", "--kind", kind)
    before = _tree(tmp_path)
    run = besser("plan", "--json")

    assert run.returncode == 0 and _tree(tmp_path) == before and run.json["files"] == []
    (planned,) = run.json["outputs"]
    assert all(entry["reason"] for part in ("files", "routes", "packages") for entry in planned[part])
    assert {file["path"] for file in planned["files"]} == set(besser("build", "--json").json["outputs"][0]["files"])
    backend = tmp_path / output if kind == "domain" else tmp_path / output / "backend"
    assert {f"{route['method']} {route['path']}" for route in planned["routes"]} == _routes(backend)
    assert {"fastapi", "sqlalchemy"} <= {package["name"] for package in planned["packages"]}

    text = besser("plan").stdout
    assert "GET     /book/ " in text and "fastapi " in text and "unchanged  " in text and " new " not in text


def test_a_project_keeps_what_the_options_leave_out_until_its_owner_agrees(besser, write, model, tmp_path):
    write("besser.toml", EARLIER)
    besser("build")
    routes, before = _routes(tmp_path / "backend"), _tree(tmp_path / "backend")
    assert "no file changed" in besser("build").stdout and _tree(tmp_path / "backend") == before

    lean = EARLIER.replace(" }", ', extra_routes = "none" }')
    write("besser.toml", lean)
    kept = besser("plan")
    listed = kept.stdout[:kept.stdout.index(" files:")]
    assert "kept until you set remove_left_out = true" in listed and "POST /book/bulk/" in listed
    assert "remove_left_out=true" not in kept.stderr  # the text has the list
    built = besser("build", "--json").json
    assert _routes(tmp_path / "backend") == routes and _tree(tmp_path / "backend") == before
    assert [warning for warning in built["warnings"] if "POST /book/bulk/" in warning and "remove_left_out=true" in warning]
    forced = besser("generate", "backend", model, "-o", "backend", "--force", "--option", "extra_routes=none",
                    "--option", "uniform_responses=true")
    assert forced.returncode == 0 and _tree(tmp_path / "backend").keys() == before.keys()
    assert _routes(tmp_path / "backend") == routes

    write("besser.toml", lean.replace(" }", ", remove_left_out = true }"))
    removed = besser("plan", "--json").json["outputs"][0]["removed"]
    besser("build")
    assert set(removed) == routes - _routes(tmp_path / "backend") == {route for route in routes if EXTRA.search(route)}


def test_plan_says_what_becomes_of_edited_deleted_and_removed_files(besser, write, model, tmp_path):
    write("besser.toml", EARLIER)
    besser("build")
    with (tmp_path / "backend/database.py").open("a", encoding="utf-8") as file:
        file.write("MINE = 1\n")
    (tmp_path / "backend/API.md").unlink()
    write("besser.toml", EARLIER.replace("tests = true", "tests = false"))
    (planned,) = besser("plan", "--json").json["outputs"]

    states = {file["path"]: file["state"] for file in planned["files"]}
    assert states["backend/tests/test_generated_api.py"] == "deleted" and states["backend/database.py"] == "unchanged"
    assert "backend/API.md" not in states and planned["removed"] == ["tests/test_generated_api.py (tests)"]
    besser("build")
    assert not (tmp_path / "backend/tests/test_generated_api.py").exists()


def test_plan_reports_what_build_refuses(besser, write, model):
    write("besser.toml", EARLIER.replace("tests = true", 'extra_routes = ["none", "bulk"]') +
          '[output.code]\ngenerator = "python"\ndir = "code"\n')
    run = besser("plan", "--json")
    assert run.returncode == 2 and "backend: extra_routes=none stands by itself" in run.json["errors"][0]
    assert [output["name"] for output in run.json["outputs"]] == ["code"]
    assert [output["name"] for output in besser("plan", "code", "--json").json["outputs"]] == ["code"]
    assert besser("plan", "nope").returncode == 2


@pytest.mark.parametrize("kind, extra", [("domain", "none"), ("gui", "auto")])
def test_a_new_project_stores_the_lean_defaults_and_info_lists_its_routes(besser, tmp_path, kind, extra):
    besser("init", "--kind", kind)
    assert f'extra_routes = "{extra}"' in (tmp_path / "besser.toml").read_text(encoding="utf-8")
    said = besser("info", "--json").json["models"][0]["backend_endpoints"]
    besser("build")

    backend = tmp_path / ("backend" if kind == "domain" else "web_app/backend")
    routes = {route for route in _routes(backend) if route.split()[1] not in ("/", "/health", "/statistics")}
    assert {route for of_class in said.values() for route in of_class} == routes
    assert not any(EXTRA.search(route) for route in routes)
    answers = besser("info", "--class", "Book", "--json").json["classes"][0]["backend_answers"]
    assert answers and not any("bulk" in answer or "paginated" in answer for answer in answers)


def test_info_takes_the_model_of_the_project(besser, write, model):
    none = besser("info")
    assert none.returncode == 2 and "there is no besser.toml here" in none.stderr
    write("besser.toml", EARLIER)
    assert besser("info").stdout == besser("info", model).stdout and "class Book" in besser("info", "--class", "Book").stdout
    two = '[output.{0}]\ngenerator = "python"\ndir = "{0}"\nmodel = "{0}.py"\n'
    write("besser.toml", two.format("a") + two.format("b"))
    assert "name a model file: besser.toml names a.py, b.py" in besser("info").stderr


def test_a_typed_option_is_not_read_as_text():
    names = {"names": {"type": "array", "items": {"type": "string"}}}
    spec = GeneratorSpec(id="mine", class_path="a:B", category="project", output_type="zip", file_extension=".zip",
                         extra_options=names)
    assert parse_options(spec, {"names": ["a, b", "c"]}) == {"names": ["a, b", "c"]}


@pytest.mark.parametrize("generator, given, read", [
    ("backend", {"http_methods": "GET, POST", "tests": "true"}, {"http_methods": ["GET", "POST"], "tests": True}),
    ("backend", {"docker_image": True, "extra_routes": "auto"}, {"docker": True, "extra_routes": ["auto"]}),
    ("spring", {"java_version": 21}, {"java_version": "21"}),
    ("sql", {"dialect": "mysql"}, {"sql_dialect": "mysql"}),
    ("qiskit", {"backend": "aer_simulator", "shots": "10"}, {"backend_type": "aer_simulator", "shots": 10}),
])
def test_what_an_earlier_besser_toml_could_say_is_still_read(generator, given, read):
    assert parse_options(get_generator(generator), given) == read
