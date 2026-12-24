"""``main_api.py`` loads hand-written code from ``extensions.py``, so it never goes into a generated file.

``before_routers(app)`` adds routes that win over the generated ones with the same path;
``setup(app)`` adds the rest after them. Without the file the app is the generated one.
A route ``setup`` adds that a generated route answers first is dead code: the app starts and says so.
"""
import json
import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

EXTENSIONS = textwrap.dedent("""
    from fastapi import APIRouter

    router = APIRouter()


    @router.get("/book/search/")
    def search():
        return {"custom": True}


    def before_routers(app):
        app.include_router(router)


    def setup(app):
        @app.get("/hello")
        def hello():
            return {"hello": "world"}
""")

CLIENT_SCRIPT = textwrap.dedent("""
    import json
    import main_api
    from fastapi.testclient import TestClient

    with TestClient(main_api.app) as client:
        print(json.dumps({
            "search": client.get("/book/search/").json(),
            "hello": client.get("/hello").status_code,
            "create": client.post("/book/", json={"title": "Dune"}).status_code,
        }))
""")


# Routes added in setup(), after the generated ones: three that a generated route answers first
# (the same path, the same path with another parameter name, a fixed path under /book/{book_id}/)
# and two that are reached.
SHADOWED_EXTENSIONS = textwrap.dedent("""
    def setup(app):
        @app.get("/book/")
        def books():
            return {"custom": True}

        @app.put("/book/{id}/")
        def rename(id: int):
            return {"custom": True}

        @app.get("/book/latest/")
        def latest():
            return {"custom": True}

        @app.get("/book/{book_id}/summary/")
        def summary(book_id: int):
            return {"custom": True}

        @app.post("/book/latest/")
        def post_latest():
            return {"custom": True}
""")


def _process(out) -> subprocess.CompletedProcess:
    run = subprocess.run([sys.executable, "-c", CLIENT_SCRIPT], cwd=str(out),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return run


def _run(out) -> dict:
    return json.loads(_process(out).stdout.strip().splitlines()[-1])


def _shadow_warnings(run: subprocess.CompletedProcess) -> list:
    return [line for line in run.stderr.splitlines() if line.startswith("WARNING") and "never called" in line]


def test_the_dockerfile_copies_the_extensions(tmp_path):
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    BackendGenerator(model=DomainModel(name="Shelf", types={book}), output_dir=str(tmp_path),
                     docker_image=True).generate()

    lines = (tmp_path / "Dockerfile").read_text().splitlines()
    [copy] = [line for line in lines if line.startswith("COPY main_api.py")]
    assert "extensions.py*" in copy.split()


@pytest.fixture
def backend(tmp_path):
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    BackendGenerator(model=DomainModel(name="Shelf", types={book}), output_dir=str(tmp_path)).generate()
    return tmp_path


def test_extensions_override_a_generated_route_and_add_their_own(backend):
    (backend / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    assert _run(backend) == {"search": {"custom": True}, "hello": 200, "create": 200}


def test_without_extensions_the_app_is_the_generated_one(backend):
    result = _run(backend)

    assert result["search"] != {"custom": True} and result["hello"] == 404 and result["create"] == 200


def test_the_port_comes_from_the_environment(backend):
    assert 'port=int(os.environ.get("PORT", 8000))' in (backend / "main_api.py").read_text()


def test_a_setup_route_that_a_generated_route_answers_first_is_reported(backend):
    (backend / "extensions.py").write_text(SHADOWED_EXTENSIONS, encoding="utf-8")

    run = _process(backend)

    # The app starts and the generated routes answer.
    assert json.loads(run.stdout.strip().splitlines()[-1])["create"] == 200
    warnings = _shadow_warnings(run)
    assert len(warnings) == 3, run.stderr
    by_route = {route: line for line in warnings
                for route in ("GET /book/ ", "PUT /book/{id}/ ", "GET /book/latest/ ") if route in line}
    assert len(by_route) == 3, warnings
    # Each line names the route that answers instead and where to put the override.
    assert "GET /book/{book_id}/" in by_route["GET /book/latest/ "]
    assert all("before_routers(app)" in line and "extensions.py" in line for line in warnings)


def test_an_override_in_before_routers_and_new_routes_are_not_reported(backend):
    (backend / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")
    assert _shadow_warnings(_process(backend)) == []

    (backend / "extensions.py").unlink()
    assert _shadow_warnings(_process(backend)) == []
