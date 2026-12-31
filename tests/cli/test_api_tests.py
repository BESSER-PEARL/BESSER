"""The API tests a ``besser init`` project gets: generated with the backend, run by ``besser apply``.

The point is what a coding agent no longer writes: the tests of the generated create, read, update and
delete routes, and the fixture its own tests start from.
"""

import importlib.util
import re
import subprocess
import sys

import pytest

from besser.cli.starters import starter_source

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("pytest", "fastapi", "httpx")),
    reason="the generated API tests need pytest, fastapi and httpx",
)

# One line, ending with what pytest said: "tests: 3 passed in 1.92s".
_APPLY_OK = re.compile(r"^OK: 1 output, 0 failed: \[backend\] .*; tests: (\d+) passed(?:, \d+ warnings?)? in [\d.]+s\n$")

USER_TEST = '''\
def test_a_library_is_listed_after_it_is_created(client):
    body = client.post("/library/", json={"name": "City", "address": "Main St"}).json()
    library = body.get("library", body)
    assert [item["id"] for item in client.get("/library/").json()] == [library["id"]]
'''


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _passed(run) -> int:
    match = _APPLY_OK.match(run.stdout)
    assert match, run.stdout + run.stderr
    return int(match.group(1))


def test_init_generates_the_api_tests_and_apply_runs_them(besser, tmp_path):
    init = besser("init", output=None)
    applied = besser("apply", output=None)

    config = (tmp_path / "besser.toml").read_text()
    assert 'test = "python -m pytest -q"' in config.splitlines()[1]
    assert 'options = { tests = true, uniform_responses = true, extra_routes = "none" }' in config
    assert init.stdout.startswith("Set up .: wrote model.py, besser.toml, conftest.py, AGENTS.md")
    assert (tmp_path / "conftest.py").read_text().endswith("from backend.tests.conftest import client  # noqa: F401\n")
    # The starter's Library, Book and Author: written by nobody but besser.
    assert applied.returncode == 0 and _passed(applied) == 4
    assert {path.name for path in (tmp_path / "backend" / "tests").glob("*.py")} == {
        "conftest.py", "samples.py", "test_generated_api.py"}


def test_a_test_of_the_project_uses_the_client_fixture_with_no_setup(besser, write, tmp_path):
    besser("init")
    write("tests/test_library.py", USER_TEST)
    applied = besser("apply", output=None)
    plain = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                           cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False)

    assert _passed(applied) == 5
    assert plain.returncode == 0 and "1 passed" in plain.stdout, plain.stdout + plain.stderr


def test_the_tests_follow_the_model_through_add_rename_and_remove(besser, tmp_path):
    besser("init")
    besser("apply")
    tests = tmp_path / "backend" / "tests" / "test_generated_api.py"

    assert besser("model", "add-class", "Shelf", "label:str", "capacity:int").returncode == 0
    added = besser("apply", output=None)
    assert _passed(added) == 5 and "def test_shelf(client):" in tests.read_text()

    assert besser("model", "rename", "Shelf", "Rack").returncode == 0
    renamed = besser("apply", output=None)
    assert _passed(renamed) == 5
    assert "def test_rack(client):" in tests.read_text() and "shelf" not in tests.read_text()

    assert besser("model", "remove", "Rack").returncode == 0
    removed = besser("apply", output=None)
    assert _passed(removed) == 4 and "rack" not in tests.read_text()


def test_init_for_a_gui_project_tests_the_web_app_s_backend(besser, tmp_path):
    besser("init", "--kind", "gui")
    applied = besser("apply", output=None)

    config = (tmp_path / "besser.toml").read_text()
    assert 'options = { tests = true, uniform_responses = true, extra_routes = "auto", docker_name = ' in config
    assert "from web_app.backend.tests.conftest import client" in (tmp_path / "conftest.py").read_text()
    assert applied.returncode == 0, applied.stdout + applied.stderr
    assert re.search(r"; tests: 3 passed(, \d+ warnings?)? in [\d.]+s$", applied.stdout.strip()), applied.stdout


@pytest.mark.parametrize("kind", ["domain", "gui", "project"])
def test_the_generated_tests_pass_on_each_starter(kind, besser, write, tmp_path):
    write("model.py", starter_source(kind, "model.py"))
    generated = besser("generate", "backend", "model.py", "-o", "api", "--option", "tests=true")
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "api"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False)

    assert generated.returncode == 0, generated.stderr
    assert run.returncode == 0 and " passed" in run.stdout and "skipped" not in run.stdout, run.stdout


# Runs 'besser init' with pytest and fastapi unimportable, as on a fresh install without them.
_INIT_WITHOUT_TEST_PACKAGES = (
    "import sys; sys.modules['pytest'] = sys.modules['fastapi'] = None; "
    "from besser.cli.main import main; sys.exit(main(['init']))"
)


def test_init_without_the_test_packages_leaves_test_commented_and_says_what_to_install(besser, tmp_path):
    init = subprocess.run([sys.executable, "-c", _INIT_WITHOUT_TEST_PACKAGES], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120, check=False)
    applied = besser("apply", output=None)

    assert init.returncode == 0, init.stderr
    assert "to run the generated API tests: pip install pytest fastapi, then uncomment 'test' in besser.toml" in (
        init.stdout)
    config = (tmp_path / "besser.toml").read_text()
    assert config.splitlines()[1].startswith('# test = "python -m pytest -q"')
    assert 'options = { tests = true, uniform_responses = true, extra_routes = "none" }' in config
    # The first apply builds and does not fail on a package the user did not choose.
    assert applied.returncode == 0
    assert applied.stdout.rstrip("\n").endswith("; tests: none (set 'test' in besser.toml)")


def test_the_project_conftest_says_what_to_run_before_the_first_build(besser, write, tmp_path):
    besser("init")
    write("tests/test_library.py", USER_TEST)
    before = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=300, check=False)

    assert before.returncode != 0
    assert ("backend/tests/conftest.py (the client fixture) is written by 'besser apply' from the output "
            "'backend' of besser.toml (option tests = true): run it first") in before.stdout + before.stderr
    assert _passed(besser("apply", output=None)) == 5


# A project's own backend/, with a file named like a generated one or not, and its test.
_OWN_BACKENDS = {"same names": ("main_api", "settings"), "other names": ("app", "utils")}


@pytest.mark.parametrize("modules", _OWN_BACKENDS.values(), ids=_OWN_BACKENDS)
def test_init_beside_your_own_backend_leaves_it_yours(modules, besser, write, tmp_path):
    """Before: .ignore hid the folder from searches, the project's tests stopped on an ImportError, and
    'besser apply' refused for ever or wrote 15 generated files into it."""
    for module in modules:
        write(f"backend/{module}.py", "def handler():\n    return 1\n")
    write("tests/test_mine.py", f"from backend.{modules[0]} import handler\n\n\ndef test_mine():\n"
                                "    assert handler() == 1\n")

    init = besser("init", output=None)
    plain = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                           cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False)
    applied = besser("apply", output=None)

    assert init.stdout.startswith("Set up .: wrote model.py") and init.stdout.splitlines()[0].endswith(
        "; the generated code goes to generated/backend/, as backend/ holds your own files.")
    assert "/backend/*" not in (tmp_path / ".ignore").read_text().splitlines()
    assert "/generated/backend/*" in (tmp_path / ".ignore").read_text().splitlines()
    assert "`generated/backend/extensions.py`" in (tmp_path / "AGENTS.md").read_text()
    assert plain.returncode == 0 and "1 passed" in plain.stdout, plain.stdout + plain.stderr
    assert _passed(applied) == 5
    assert {path.stem for path in (tmp_path / "backend").glob("*.*")} == set(modules)


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_build_does_not_generate_into_a_folder_that_holds_your_files(dry_run, besser, write, tmp_path):
    besser("init")
    write("backend/app.py", "mine = True\n")

    refused = besser("build", *dry_run, output=None)

    assert refused.returncode == 2
    assert ("backend holds files (backend/app.py, ...) and no .besser_generated.json: if they are yours, give "
            "[output.backend] another dir; if BESSER generated them, record them once with the model they came from: "
            "'besser regenerate backend <that model> -o backend ") in refused.stderr
    assert [path.name for path in (tmp_path / "backend").iterdir()] == ["app.py"]


def test_an_extensions_file_written_before_the_first_build_is_no_obstacle(besser, write, tmp_path):
    besser("init")
    write("backend/extensions.py", "def setup(app):\n    app.get('/hello/')(lambda: 'hi')\n")
    write("tests/test_hello.py", "def test_hello(client):\n    assert client.get('/hello/').json() == 'hi'\n")

    assert "dir = \"backend\"" in (tmp_path / "besser.toml").read_text()
    assert _passed(besser("apply", output=None)) == 5


def test_init_in_a_project_whose_backend_has_no_tests_writes_no_conftest_and_says_how(besser, write, tmp_path):
    """A conftest.py importing a fixture the besser.toml in place does not generate breaks every test."""
    write("model.py", starter_source("domain", "model.py"))
    write("besser.toml", 'model = "model.py"\ntest = "python -m pytest -q"\n\n'
                         '[output.backend]\ngenerator = "backend"\ndir = "backend"\n')
    write("tests/test_mine.py", "def test_mine():\n    assert True\n")

    init = besser("init", "--json")
    applied = besser("apply", output=None)

    assert not (tmp_path / "conftest.py").exists()
    assert "no conftest.py: no output of besser.toml generates the API tests and their client fixture " \
           "(options = { tests = true } on a backend or web_app output)" in init.json["notes"]
    assert applied.returncode == 0 and "tests: 1 passed" in applied.stdout, applied.stdout + applied.stderr


def test_init_points_the_conftest_at_the_dir_of_besser_toml(besser, write, tmp_path):
    write("besser.toml", 'model = "model.py"\ntest = "python -m pytest -q"\n\n[output.api]\ngenerator = "backend"\n'
                         'dir = "api"\noptions = { tests = true }\n')
    besser("init")

    assert (tmp_path / "conftest.py").read_text().endswith("from api.tests.conftest import client  # noqa: F401\n")
    applied = besser("apply", output=None)
    assert applied.returncode == 0 and "tests: 3 passed" in applied.stdout, applied.stdout + applied.stderr


def test_init_keeps_a_conftest_and_says_what_it_lacks(besser, write, tmp_path):
    besser("init")
    again = besser("init", "--json")
    write("conftest.py", "import pytest\n")
    mine = besser("init", "--json")

    assert "kept conftest.py: it exists" in again.json["notes"]
    assert ("kept conftest.py: it exists; for the generated client fixture add "
            "'from backend.tests.conftest import client' to it") in mine.json["notes"]


_WEB_APP_ADVICE = (
    'warning: no output of besser.toml builds the pages (web_app: the backend and the React pages); change '
    '[output.backend] to generator = "web_app", dir = "web_app", extra_routes = "auto": \'besser apply\' then moves '
    'backend/ there, with your code in it\n')
# Which backend answers: the web app's, with the user's extensions.py in it.
_WHOSE_BACKEND_TEST = """\
import pathlib


def test_whose_backend(client):
    import main_api
    folder = pathlib.Path(main_api.__file__).parent
    assert (folder.parent.name, folder.name) == ("web_app", "backend")
    assert client.get("/hello/").json() == "hi"
"""


def _backend_project_with_a_screen(besser, write, tmp_path):
    """A new project, built, with the user's code in it, that just got its first screen; the warning it gave."""
    besser("init")
    write("backend/extensions.py", "def setup(app):\n    app.get('/hello/')(lambda: 'hi')\n")
    assert _passed(besser("apply", output=None)) == 4
    router = tmp_path / "backend/routers/book.py"
    router.write_text(router.read_text() + "\n# my edit\n")
    return besser("model", "add-screen", "Book").stderr


def _use_web_app(tmp_path):
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace('generator = "backend"\ndir = "backend"',
                                                 'generator = "web_app"\ndir = "web_app"')
                      .replace('extra_routes = "none"', 'extra_routes = "auto"'))


def test_the_change_the_first_screen_advises_makes_the_backend_a_web_app(besser, write, tmp_path):
    """Before: it advised a second output beside the backend, and every apply then failed on two test modules
    of one name, whatever was done to besser.toml."""
    advice = _backend_project_with_a_screen(besser, write, tmp_path)
    write("tests/test_mine.py", _WHOSE_BACKEND_TEST)
    _use_web_app(tmp_path)

    previewed = besser("build", "--dry-run")
    assert "would move backend/ to web_app/backend/ first" in previewed.stdout and (tmp_path / "backend").is_dir()
    applied = besser("apply", output=None)
    again = besser("apply", output=None)

    assert advice == _WEB_APP_ADVICE
    assert applied.returncode == 0, applied.stdout + applied.stderr
    assert "[backend] moved backend/ to web_app/backend/; Regenerated web_app with the 'web_app'" in applied.stdout
    # The starter's three classes, the left-out routes and the user's test: not each class twice.
    assert "; tests: 5 passed" in applied.stdout and "; tests: 5 passed" in again.stdout
    assert "web_app is up to date" in again.stdout
    assert not (tmp_path / "backend").exists()
    assert (tmp_path / "web_app/backend/routers/book.py").read_text().endswith("\n# my edit\n")
    assert (tmp_path / "conftest.py").read_text().endswith("from web_app.backend.tests.conftest import client  # noqa: F401\n")


def test_a_second_configuration_leaves_the_project_as_besser_toml_has_it(besser, write, tmp_path):
    """It moved backend/ into its own output, and the next plain build made a new one without the user's code."""
    _backend_project_with_a_screen(besser, write, tmp_path)
    write("web.toml", 'model = "model.py"\n\n[output.web]\ngenerator = "web_app"\ndir = "web"\n')
    besser("build")
    kept = {name: (tmp_path / name).read_bytes() for name in (
        "AGENTS.md", ".ignore", "conftest.py", "backend/extensions.py", "backend/routers/book.py")}

    built = besser("build", "-c", "web.toml")

    assert "moved" not in built.stdout and (tmp_path / "web/backend/main_api.py").is_file()
    assert {name: (tmp_path / name).read_bytes() for name in kept} == kept
    assert "backend is up to date" in besser("build").stdout


def test_code_written_before_the_first_build_moves_too(besser, write, tmp_path):
    besser("init")
    write("backend/extensions.py", "def setup(app):\n    app.get('/hello/')(lambda: 'hi')\n")
    write("tests/test_mine.py", _WHOSE_BACKEND_TEST)

    advice = besser("model", "add-screen", "Book").stderr
    _use_web_app(tmp_path)
    applied = besser("apply", output=None)

    assert advice == _WEB_APP_ADVICE
    assert applied.returncode == 0 and "; tests: 5 passed" in applied.stdout, applied.stdout + applied.stderr
    assert not (tmp_path / "backend").exists()


def test_what_you_added_to_the_conftest_stays_when_the_backend_moves(besser, write, tmp_path):
    _backend_project_with_a_screen(besser, write, tmp_path)
    conftest = tmp_path / "conftest.py"
    conftest.write_text(conftest.read_text() + "\n\n@pytest.fixture\ndef mine():\n    return 1\n")
    write("tests/test_mine.py", "def test_mine(client, mine):\n    assert client.get('/hello/').json() == 'hi' and mine\n")
    _use_web_app(tmp_path)

    applied = besser("apply", output=None)

    assert applied.returncode == 0 and "; tests: 5 passed" in applied.stdout, applied.stdout + applied.stderr


def test_an_old_backend_that_cannot_move_is_named(besser, write, tmp_path):
    """The web app was built beside the backend first: there are two, and which code is the user's is theirs to say."""
    _backend_project_with_a_screen(besser, write, tmp_path)
    config = tmp_path / "besser.toml"
    backend_alone = config.read_text()
    _use_web_app(tmp_path)
    web_app = config.read_text()
    web_app_output = web_app[web_app.index("[output."):].replace("output.backend", "output.web_app")
    config.write_text(f"{backend_alone}\n{web_app_output}")
    besser("build")
    config.write_text(web_app)

    built = besser("build", output=None)

    assert built.returncode == 0
    assert ("backend/ is no output of besser.toml any more: move your own code out of it and delete it, or its "
            "tests run too") in built.stderr
    assert (tmp_path / "backend/extensions.py").is_file()


def test_apply_says_why_pytest_could_not_collect_a_module(besser, write):
    """Before: 'ERROR two/test_same.py' and no cause."""
    besser("init")
    for folder in ("one", "two"):
        write(f"{folder}/test_same.py", "def test_same():\n    assert True\n")

    failed = besser("apply", output=None)

    assert failed.returncode == 1
    assert failed.stdout.startswith("import file mismatch:\nimported module 'test_same' has this __file__ attribute:\n")
    assert "\nERROR two/test_same.py\n" in failed.stdout


def test_a_second_output_with_tests_is_a_warning_that_says_how_to_go_on(besser, tmp_path):
    """Before: only pytest's 'import file mismatch', which names neither besser.toml nor a way out."""
    assert besser("init").returncode == 0
    assert besser("model", "add-screen", "Book").returncode == 0
    config = tmp_path / "besser.toml"
    second = ('\n[output.app]\ngenerator = "web_app"\ndir = "web_app"\n'
              'options = { tests = true, uniform_responses = true }\n')
    config.write_text(config.read_text(encoding="utf-8") + second, encoding="utf-8")

    build = besser("build", "--json")

    warning = next(text for text in build.json["warnings"] if "cannot run in one pytest run" in text)
    assert "backend and app" in warning and "remove [output.backend] and its folder" in warning
    # The other way out keeps both, and the fixture of the project follows the one that has tests.
    config.write_text(config.read_text(encoding="utf-8").replace("tests = true", "tests = false", 1), encoding="utf-8")
    applied = besser("apply")
    assert applied.returncode == 0, applied.stdout + applied.stderr
    assert "one pytest run" not in applied.stderr
    assert "from web_app.backend.tests.conftest import client" in (tmp_path / "conftest.py").read_text()
