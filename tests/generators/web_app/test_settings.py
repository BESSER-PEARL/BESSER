"""The settings of the web app generator: they reach the backend and the typed client, and no page loses its routes."""
import json
import logging
import re

import pytest

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import Table
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.runner import GeneratorInputError, plan_generator, regenerate_generator
from besser.generators.web_app import WebAppGenerator

from ..backend.generated_app import booted, route_failures


def _models(action_buttons=False, linked=False, endpoint=None):
    """Books with many authors, and a page with a table: of the books, or of the authors of the open book."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType), Property(name="pages", type=IntegerType)})
    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    authors = Property(name="authors", type=author, multiplicity=Multiplicity(0, 9999))
    domain = DomainModel(name="Shop", types={book, author}, associations={BinaryAssociation(name="wrote", ends={
        authors, Property(name="books", type=book, multiplicity=Multiplicity(0, 9999))})})
    binding = DataBinding(domain_concept=author if linked else book, context_end=authors if linked else None,
                          endpoint=endpoint)
    table = Table(name="list", data_binding=binding, action_buttons=action_buttons)
    screen = Screen(name="shelf", description="Shelf", view_elements={table}, is_main_page=not linked,
                    record_class=book if linked else None)
    screens = {screen} if not linked else {screen, Screen(name="home", description="Home", view_elements=set(),
                                                          is_main_page=True)}
    return domain, GUIModel(name="Gui", package="", versionCode="1", versionName="1", modules={Module("m", screens)},
                            description="")


def _generate(folder, models, **options):
    WebAppGenerator(*models, output_dir=str(folder), **options).generate()
    return folder


def _routes(folder):
    routes = json.loads((folder / "backend" / "api_contract.json").read_text(encoding="utf-8"))["routes"]
    return {f"{route['method']} {route['path']}" for route in routes}


def _extras(folder):
    return {route for route in _routes(folder) if re.search(r"/(bulk|paginated|authors|books)/", route)}


def _called_by_client(folder):
    """The routes that the functions of the typed client call: each is headed by its route."""
    client = (folder / "frontend" / "src" / "api" / "generated" / "client.ts").read_text(encoding="utf-8")
    return {route.partition("?")[0] for route in re.findall(r"^ {2,}/\*\* ((?:GET|POST|PUT|DELETE) /\S*?)[:.]?(?= |$)", client, re.MULTILINE)}


@pytest.mark.parametrize("extra, extras", [
    ("auto", set()), ("none", set()),
    (["paginated"], {"GET /book/paginated/", "GET /author/paginated/"}),
    (["bulk"], {f"{method} /{name}/bulk/" for method in ("POST", "DELETE") for name in ("book", "author")}),
])
def test_extra_routes_reach_the_backend_and_the_client(tmp_path, extra, extras):
    pytest.importorskip("fastapi.testclient")
    _generate(tmp_path, _models(action_buttons=True), extra_routes=extra, tests=True)

    assert _extras(tmp_path) == extras
    assert _called_by_client(tmp_path) <= _routes(tmp_path)
    assert route_failures(tmp_path / "backend") == []
    with booted(tmp_path / "backend") as (client, _):
        assert client.get("/book/paginated/").status_code == (200 if "GET /book/paginated/" in extras else 404)


@pytest.mark.parametrize("action_buttons, methods", [(False, {"GET"}), (True, {"GET", "POST", "DELETE"})])
def test_auto_keeps_the_link_routes_that_a_page_uses(tmp_path, action_buttons, methods):
    _generate(tmp_path, _models(action_buttons, linked=True), extra_routes="auto")

    assert {route.split()[0] for route in _extras(tmp_path)} == methods
    assert all("/book/{book_id}/authors/" in route for route in _extras(tmp_path))
    assert "/book/{book_id}/authors/" in (tmp_path / "frontend" / "src" / "pages" / "Shelf.tsx").read_text(encoding="utf-8")


def test_auto_keeps_a_route_that_a_component_reads_by_its_path(tmp_path):
    _generate(tmp_path, _models(endpoint="/book/paginated/?limit=5"), extra_routes="auto")
    assert _extras(tmp_path) == {"GET /book/paginated/"}


def test_a_read_only_app(tmp_path):
    _generate(tmp_path, _models(), http_methods=["GET"])
    assert {route.split()[0] for route in _routes(tmp_path) | _called_by_client(tmp_path)} == {"GET"}


@pytest.mark.parametrize("models, options, message", [
    ({"action_buttons": True}, {"http_methods": ["GET"]},
     "The page shelf needs DELETE for list: add DELETE to http_methods, or turn the action_buttons of the table off"),
    ({}, {"http_methods": ["POST"]}, "The page shelf needs GET for list"),
    ({"linked": True}, {"extra_routes": "none"},
     "The page shelf needs GET /book/{book_id}/authors/ for list: give extra_routes=auto, add links to extra_routes"),
    ({}, {"launcher": False}, "also give docker=False"),
    ({}, {"extra_routes": "all"}, "extra_routes must be a list"),
])
def test_settings_that_cannot_work_are_refused_before_a_file_is_written(tmp_path, models, options, message):
    domain, gui = _models(**models)
    with pytest.raises(ValueError, match=re.escape(message)):
        WebAppGenerator(domain, gui, output_dir=str(tmp_path / "out"), **options)
    with pytest.raises(GeneratorInputError, match=re.escape(message)):
        plan_generator("web_app", {"domain": domain, "gui": gui}, str(tmp_path / "out"), options)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("options, gone, readme_without", [
    ({"docker": False}, {"docker-compose.yml", "backend/Dockerfile", "backend/.dockerignore", "frontend/Dockerfile",
                         "frontend/.dockerignore"}, "docker compose"),
    ({"docker": False, "launcher": False}, {"start.py", "docker-compose.yml", "backend/Dockerfile", "frontend/Dockerfile",
                                            "backend/.dockerignore", "frontend/.dockerignore"}, "start.py"),
    ({"docs": False}, {"README.md", "backend/API.md"}, None),
])
def test_a_switch_leaves_out_its_files_and_the_readme_does_not_name_them(tmp_path, options, gone, readme_without):
    usual, without = _generate(tmp_path / "usual", _models()), _generate(tmp_path / "without", _models(), **options)

    def tree(folder):
        return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    assert tree(usual) - tree(without) == gone and tree(without) < tree(usual)
    if readme_without:
        assert readme_without not in (without / "README.md").read_text(encoding="utf-8")


def test_generating_without_the_pages_writes_the_same_client(tmp_path):
    """With list_search, the client that was written without the pages lacked the search of the lists."""
    options = {"list_search": True, "extra_routes": ["paginated"]}
    _generate(tmp_path / "whole", _models(), **options)
    WebAppGenerator(*_models(), output_dir=str(tmp_path / "part"), **options).generate_model_output()
    for name in ("client.ts", "types.ts"):
        path = f"frontend/src/api/generated/{name}"
        assert (tmp_path / "part" / path).read_bytes() == (tmp_path / "whole" / path).read_bytes()


def test_an_app_keeps_its_routes_and_files_until_its_owner_agrees(tmp_path, caplog):
    domain, gui = _models()
    models, folder = {"domain": domain, "gui": gui}, tmp_path / "app"
    lean = {"http_methods": ["GET"], "extra_routes": "auto", "docker": False, "docs": False, "launcher": False}
    regenerate_generator("web_app", models, str(folder), {"tests": True})
    routes = _routes(folder)

    with caplog.at_level(logging.WARNING):
        report = regenerate_generator("web_app", models, str(folder), lean)
    assert _routes(folder) == routes and not report.deleted
    assert caplog.text.count("the settings leave out what this app has") == 1
    for kept in ("DELETE /book/{book_id}/", "docker-compose.yml (docker)", "README.md (docs)", "start.py (launcher)",
                 "backend/tests/test_generated_api.py (tests)"):
        assert kept in caplog.text

    regenerate_generator("web_app", models, str(folder), {**lean, "remove_left_out": True})
    assert {route.split()[0] for route in _routes(folder)} == {"GET"}
    left = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    assert not left & {"docker-compose.yml", "README.md", "start.py", "backend/tests/test_generated_api.py"}


def test_the_plan_of_an_app_has_the_pages_and_the_packages_of_both_parts(tmp_path):
    domain, gui = _models(linked=True)
    plan = plan_generator("web_app", {"domain": domain, "gui": gui}, str(tmp_path / "out"), {"extra_routes": "auto"})

    assert not (tmp_path / "out").exists()
    reasons = {file["path"]: file["reason"] for file in plan["files"]}
    assert reasons["frontend/src/pages/Shelf.tsx"] == "the GUI model: a page"
    assert {package["file"] for package in plan["packages"]} == {"backend/requirements.txt", "frontend/package.json"}
    assert [route["reason"] for route in plan["routes"] if route["path"].endswith("/authors/")] == [
        "extra_routes: a page uses it"]
