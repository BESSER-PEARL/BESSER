"""The settings of the backend generator: which routes and files it writes, and what an app keeps."""
import json
import logging
import re
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, IntegerType, Method, MethodImplementationType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.endpoints import class_endpoints
from besser.generators.react.api_client import api_client_context, client_functions
from besser.generators.runner import GeneratorInputError, plan_generator, regenerate_generator, run_generator

from .generated_app import booted, route_failures

EXTRAS = {"bulk": ("POST /book/bulk/", "DELETE /book/bulk/"), "paginated": ("GET /book/paginated/",),
          "links": ("GET /book/authors/", "POST /book/authors/", "DELETE /book/authors/")}


def _shop(key=None) -> DomainModel:
    """Books with many authors, whose ``key`` is an attribute of that type; else a number."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType), Property(name="pages", type=IntegerType)}
                 | ({Property(name="code", type=key, is_id=True)} if key else set()))
    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    return DomainModel(name="Shop", types={book, author}, associations={BinaryAssociation(name="wrote", ends={
        Property(name="authors", type=author, multiplicity=Multiplicity(0, 9999)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, 9999))})})


def _generate(folder, model=None, **options):
    BackendGenerator(model or _shop(), output_dir=str(folder), **options).generate()
    return folder


def _contract(folder) -> set[str]:
    routes = json.loads((folder / "api_contract.json").read_text(encoding="utf-8"))["routes"]
    return {f"{route['method']} {route['path']}" for route in routes}


def _served(folder) -> set[str]:
    """The routes of the running app, by its own OpenAPI document."""
    with booted(folder) as (client, _):
        paths = client.get("/openapi.json").json()["paths"]
    return {f"{method.upper()} {path}" for path, methods in paths.items() for method in methods}


def _groups(routes) -> set[str]:
    named = {"bulk": r"/bulk/$", "paginated": r"/paginated/$", "links": r"/book/\{\w+\}/authors/"}
    return {group for group, pattern in named.items() if any(re.search(pattern, route) for route in routes)}


def test_an_empty_choice_of_methods_is_refused(tmp_path):
    with pytest.raises(ValueError, match="http_methods is empty.* name at least one of GET, POST, PUT, DELETE, or leave"):
        BackendGenerator(_shop(), output_dir=str(tmp_path / "app"), http_methods=[])
    with pytest.raises(ValueError, match="http_methods is empty"):
        run_generator("backend", {"domain": _shop()}, str(tmp_path / "app"), {"http_methods": []})
    assert not (tmp_path / "app").exists()


@pytest.mark.parametrize("extra, groups", [
    (None, {"bulk", "paginated", "links"}), ("auto", {"bulk", "paginated", "links"}), (["auto"], {"bulk", "paginated", "links"}),
    ("none", set()), ([], set()), (["bulk"], {"bulk"}), (["paginated", "links"], {"paginated", "links"}),
])
def test_extra_routes_reach_the_routers_the_contract_the_docs_and_the_tests(tmp_path, extra, groups):
    pytest.importorskip("fastapi.testclient")
    _generate(tmp_path, tests=True, extra_routes=extra)

    assert _groups(_contract(tmp_path)) == groups
    assert _served(tmp_path) == _contract(tmp_path)
    listed = set(re.findall(r"^- `(\w+ /\S*)`", (tmp_path / "API.md").read_text(encoding="utf-8"), re.MULTILINE))
    assert listed == _contract(tmp_path)
    left_out = "left_out" in (tmp_path / "tests" / "test_generated_api.py").read_text(encoding="utf-8")
    assert left_out == (groups != {"bulk", "paginated", "links"})
    assert route_failures(tmp_path) == []


@pytest.mark.parametrize("key", [None, StringType])
def test_a_left_out_route_answers_404_or_405(tmp_path, key):
    """Without its own route, /book/paginated/ would be read as the id of a book: 422."""
    pytest.importorskip("fastapi.testclient")
    _generate(tmp_path, _shop(key), tests=True, extra_routes="none")

    with booted(tmp_path) as (client, samples):
        book, author = samples.make(client, "Book"), samples.make(client, "Author")
        key_of = book["code" if key else "id"]
        for method, path in [("GET", "/book/paginated/"), ("POST", "/book/bulk/"), ("DELETE", "/book/bulk/"),
                             ("GET", f"/book/{key_of}/authors/"), ("POST", f"/book/{key_of}/authors/{author['id']}/")]:
            assert client.request(method, path, json=[]).status_code in (404, 405), (method, path)
        assert client.get(f"/book/{key_of}/").status_code == 200


OWN_ROUTES = '''
def setup(app):
    @app.get("/book/paginated/")
    def page():
        return "my page"

    @app.delete("/book/bulk/")
    def bulk():
        return "my bulk"
'''


@pytest.mark.parametrize("key", [None, DateType])
def test_a_route_of_the_user_answers_where_one_is_left_out(tmp_path, key):
    """A left-out route answered 404 before the route that ``setup`` of extensions.py added at its path."""
    pytest.importorskip("fastapi.testclient")
    _generate(tmp_path, _shop(key), tests=True, extra_routes="none")
    (tmp_path / "extensions.py").write_text(OWN_ROUTES, encoding="utf-8")

    with booted(tmp_path) as (client, samples):
        main_api = sys.modules["main_api"]
        assert client.get("/book/paginated/").json() == "my page"
        assert client.delete("/book/bulk/").json() == "my bulk"
        assert main_api._shadowed_routes(main_api._flat_routes(), main_api._generated_route_count) == []
        assert client.get("/book/bulky/").status_code == 422  # still read as an id
        path = f"/book/{samples.make(client, 'Book')['code' if key else 'id']}/"
        assert client.get(path).status_code == client.delete(path).status_code == 200
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


@pytest.mark.parametrize("extra", [None, ["bulk", "paginated", "links"]])  # the web editor sends the defaults
def test_get_only_writes_no_other_link_route(tmp_path, extra):
    pytest.importorskip("fastapi.testclient")
    _generate(tmp_path, tests=True, http_methods=["GET"], extra_routes=extra)

    assert {route.split()[0] for route in _contract(tmp_path)} == {"GET"}
    assert _served(tmp_path) == _contract(tmp_path)
    assert "GET /book/{book_id}/authors/" in _contract(tmp_path)
    model = _shop()
    assert {route.split()[0] for cls in model.get_classes() for route in class_endpoints(cls, model, ["GET"])} == {"GET"}


def test_a_method_can_still_call_the_function_of_a_left_out_route(tmp_path):
    """The code of a method calls the function of the route: only the route goes, or the app does not start."""
    pytest.importorskip("fastapi.testclient")
    model = _shop()
    book = model.get_class_by_name("Book")
    book.methods = {Method(name="credit", parameters=[], implementation_type=MethodImplementationType.CODE, code=(
        "async def credit(self):\n    await add_authors_to_book(self.id, 1, database)\n"))}
    _generate(tmp_path, model, tests=True, extra_routes="none")

    router = (tmp_path / "routers" / "book.py").read_text(encoding="utf-8")
    assert "async def add_authors_to_book(" in router and "remove_authors_from_book" not in router
    assert "/authors/" not in " ".join(_served(tmp_path))


def test_the_client_has_no_function_for_a_route_that_does_not_exist(tmp_path):
    from besser.generators.react import ReactGenerator

    generator = BackendGenerator(_shop(), http_methods=["GET", "PUT"], extra_routes=["links"], output_dir=str(tmp_path))
    choice = generator._choose_routes()
    react = ReactGenerator(_shop(), None, output_dir=str(tmp_path), route_choice=choice)
    react.generate_api_client()
    client = (tmp_path / "src" / "api" / "generated" / "client.ts").read_text(encoding="utf-8")

    assert "listPage" not in client and "bulk" not in client.replace("bulk/. */", "")
    assert not re.search(r"^\s+(create|delete|add|remove): ", client, re.MULTILINE)
    assert re.search(r"^\s+update: ", client, re.MULTILINE)
    assert set(client_functions(api_client_context(_shop(), choice=choice)["api_contract"])) == {
        f"{name}Api.{function}" for name, end in (("book", "authors"), ("author", "books"))
        for function in ("list", "listDetailed", "count", "search", "get", "update", f"relations.{end}.list")}


def test_a_function_that_the_client_lacks_is_not_listed():
    """A class without links has no detailed list, but was said to have one."""
    lone = DomainModel(name="One", types={Class(name="Note", attributes={Property(name="text", type=StringType)})})
    assert "noteApi.listDetailed" not in client_functions(api_client_context(lone)["api_contract"])


@pytest.mark.parametrize("providers", [(), ("google",)])
def test_the_contract_holds_the_sign_in_routes(tmp_path, providers):
    pytest.importorskip("fastapi.testclient")
    pytest.importorskip("argon2")
    if providers:
        pytest.importorskip("jwt")
    _generate(tmp_path, tests=True, accounts=True, sign_in_providers=providers)

    source = "".join((tmp_path / name).read_text(encoding="utf-8") for name in ("accounts.py", "sign_in_providers.py")
                     if (tmp_path / name).exists())
    written = {f"{method.upper()} /auth{path}" for method, path in re.findall(r'@router\.(\w+)\("([^"]+)"', source)}
    assert {route for route in _contract(tmp_path) if "/auth/" in route} == written
    assert "## Sign-in" in (tmp_path / "API.md").read_text(encoding="utf-8")
    with booted(tmp_path) as (client, _):
        schemas = client.get("/openapi.json").json()
        documented = {(method.upper(), path): operation for path, methods in schemas["paths"].items()
                      for method, operation in methods.items() if path.startswith("/auth/")}
    for route in json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))["routes"]:
        operation = documented.get((route["method"], route["path"]))
        if route["group"] != "auth" or operation is None:  # a browser is sent to it: not in the schema
            continue
        body = operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
        fields = {field["name"] for field in (route["body"] or {}).get("fields", ())}
        assert fields == set(_properties(schemas, body)), route["path"]
        answer = next(value for code, value in operation["responses"].items() if code.startswith("2"))
        shape = answer.get("content", {}).get("application/json", {}).get("schema")
        shape = shape.get("items", shape) if shape else None
        assert {key["name"] for key in route["response"].get("keys", ())} == set(_properties(schemas, shape)), route["path"]


def _properties(document, schema):
    return document["components"]["schemas"][schema["$ref"].rpartition("/")[2]]["properties"] if schema and "$ref" in schema else {}


@pytest.mark.parametrize("options, message", [
    ({"extra_routes": ["pages"]}, "extra_routes must be one of auto, none, bulk, paginated, links, got 'pages'"),
    ({"extra_routes": "bulk"}, "extra_routes must be a list, got str"),
    ({"extra_routes": ["none", "bulk"]}, "extra_routes=none stands by itself"),
    ({"extra_routes": ["bulk"], "http_methods": ["GET"]}, "add one of them to http_methods, or leave bulk out"),
    ({"http_methods": ["GET", "FETCH"]}, "http_methods must be one of GET, POST, PUT, DELETE, PATCH, got 'FETCH'"),
    ({"http_methods": "GET"}, "http_methods must be a list, got str"),
    ({"docker": "yes"}, "docker must be true or false, got str"),
    ({"tests": 1}, "tests must be true or false, got int"),
    ({"docker": True, "launcher": False}, "also give docker=False, or leave the launcher on"),
])
def test_settings_that_cannot_work_are_refused_before_a_file_is_written(tmp_path, options, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        BackendGenerator(_shop(), output_dir=str(tmp_path / "out"), **options)
    with pytest.raises(GeneratorInputError, match=re.escape(message)):
        run_generator("backend", {"domain": _shop()}, str(tmp_path / "out"), options)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("option, files", [
    ("tests", {"tests/conftest.py", "tests/samples.py", "tests/test_generated_api.py"}),
    ("docker", {"Dockerfile", ".dockerignore", "create_docker_image.py"}),
    ("docs", {"API.md", "README.md"}),
])
def test_a_switch_adds_and_leaves_out_its_files(tmp_path, option, files):
    on, off = (_generate(tmp_path / str(value), **{option: value}) for value in (True, False))

    def tree(folder):
        return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    assert tree(on) - tree(off) == files and tree(off) < tree(on)


def test_without_the_launcher_the_readme_starts_it_with_uvicorn(tmp_path):
    _generate(tmp_path / "on"), _generate(tmp_path / "off", launcher=False)

    assert "__main__" in (tmp_path / "on" / "main_api.py").read_text(encoding="utf-8")
    assert "__main__" not in (tmp_path / "off" / "main_api.py").read_text(encoding="utf-8")
    readme = (tmp_path / "off" / "README.md").read_text(encoding="utf-8")
    assert "python main_api.py" not in readme and "python -m uvicorn main_api:app --port 8000" in readme


@pytest.mark.parametrize("name", ["docker", "docker_image"])
def test_the_earlier_name_of_docker_still_works(tmp_path, name):
    assert "Dockerfile" in run_generator("backend", {"domain": _shop()}, str(tmp_path / "run"), {name: True})
    assert (_generate(tmp_path / "call", **{name: True}) / "Dockerfile").exists()


LEAN = {"extra_routes": ["none"], "http_methods": ["GET"], "docs": False}


@pytest.mark.parametrize("older", [False, True])
def test_an_app_keeps_its_routes_and_files_until_its_owner_agrees(tmp_path, caplog, older):
    """``older``: generated before there was an api_contract.json."""
    models = {"domain": _shop()}
    regenerate_generator("backend", models, str(tmp_path), {"tests": True})
    routes = _contract(tmp_path)
    if older:
        record = json.loads((tmp_path / ".besser_generated.json").read_text(encoding="utf-8"))
        del record["files"]["api_contract.json"]
        (tmp_path / ".besser_generated.json").write_text(json.dumps(record), encoding="utf-8")
        (tmp_path / "api_contract.json").unlink()

    with caplog.at_level(logging.WARNING):
        report = regenerate_generator("backend", models, str(tmp_path), LEAN)
    assert _contract(tmp_path) == routes and not report.deleted
    assert "DELETE /book/bulk/" in caplog.text and "tests/test_generated_api.py (tests)" in caplog.text
    assert "remove_left_out=true" in caplog.text

    seen = plan_generator("backend", models, str(tmp_path), LEAN)["kept"]
    agreed = {**LEAN, "remove_left_out": True}
    assert plan_generator("backend", models, str(tmp_path), agreed)["removed"] == seen
    regenerate_generator("backend", models, str(tmp_path), agreed)
    assert {route.split()[0] for route in _contract(tmp_path)} == {"GET"} and not _groups(_contract(tmp_path))
    assert not (tmp_path / "tests" / "test_generated_api.py").exists() and not (tmp_path / "API.md").exists()


@pytest.mark.parametrize("option, file", [("tests", "tests/samples.py"), ("docker", "Dockerfile"),
                                          ("docker_image", "Dockerfile")])
def test_the_tests_and_docker_files_go_when_they_are_turned_off_by_name(tmp_path, option, file):
    """As before there was remove_left_out: ``tests = false`` in besser.toml."""
    models = {"domain": _shop()}
    regenerate_generator("backend", models, str(tmp_path), {option: True})
    regenerate_generator("backend", models, str(tmp_path), {})
    assert (tmp_path / file).exists()
    assert len(plan_generator("backend", models, str(tmp_path), {option: False})["removed"]) == 1
    regenerate_generator("backend", models, str(tmp_path), {option: False})
    assert not (tmp_path / file).exists()


def test_a_dockerfile_of_the_user_is_not_taken_for_a_setting(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    _generate(tmp_path)
    assert (tmp_path / "Dockerfile").read_text(encoding="utf-8") == "FROM scratch\n"


def test_the_plan_names_what_a_run_writes_with_a_reason_and_writes_nothing(tmp_path):
    options, out = {"extra_routes": ["bulk"], "accounts": True, "tests": True}, tmp_path / "out"
    plan = plan_generator("backend", {"domain": _shop()}, str(out), options)

    assert not out.exists()
    assert {file["path"] for file in plan["files"]} == set(run_generator("backend", {"domain": _shop()}, str(out), options))
    assert {f"{route['method']} {route['path']}" for route in plan["routes"]} == _contract(out)
    assert {"fastapi", "sqlalchemy", "argon2-cffi"} <= {package["name"] for package in plan["packages"]}
    assert all(entry["reason"] for part in ("files", "routes", "packages") for entry in plan[part])
    assert next(route["reason"] for route in plan["routes"] if route["path"] == "/book/bulk/") == "extra_routes: bulk"
    assert (plan["kept"], plan["removed"]) == ([], [])
