"""An app that asks people to sign in goes on doing so when it is generated again, until its owner turns that off; and
an editor project's own choice for "People sign in" counts."""

import copy
import json

import pytest

from tests.cli.conftest import LIBRARY_MODEL_WITH_ISBN, PROJECT_EXPORT

INSTALLED = "accounts.install(app)"
OPEN = "everybody who reaches the app can read and change its data"

GUI_MODEL = LIBRARY_MODEL_WITH_ISBN + '''
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent

parts = {Text(name="hello", content="Hello"), LoginComponent("login")}
gui_model = GUIModel("App", "app", "1", "1", {Module("m", {Screen("Home", "Home", parts, is_main_page=True)})}, "")
'''
GUI_WITHOUT_LOGIN = GUI_MODEL.replace(', LoginComponent("login")', "")


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


@pytest.fixture
def gui_model(write):
    return write("app.py", GUI_WITHOUT_LOGIN)


def _signs_in(folder):
    """Whether the app in ``folder`` asks people to sign in, in its backend and, when it has one, its pages."""
    pages = folder / "frontend" / "src" / "index.tsx"
    backend = folder / "backend" if pages.is_file() else folder
    closed = INSTALLED in (backend / "main_api.py").read_text(encoding="utf-8")
    if pages.is_file():
        assert ("<AccountGate>" in pages.read_text(encoding="utf-8")) is closed
    return closed


def _said(run):
    """The lines about sign-in, which are printed in a script's terse output too."""
    return [line for line in run.stderr.splitlines() if "sign in" in line]


AGAIN = [("regenerate",), ("generate", "--force"), ("generate", "--keep-edits")]


@pytest.mark.parametrize("again", AGAIN, ids=" ".join)
@pytest.mark.parametrize("generator", ["backend", "web_app"])
def test_an_app_made_again_without_the_option_keeps_its_sign_in(besser, gui_model, tmp_path, generator, again):
    command, *flags = again
    assert besser("generate", generator, gui_model, "-o", "out", "--option", "accounts=true").returncode == 0

    planned = besser(command, generator, gui_model, "-o", "out", *flags, "--dry-run", "--json").json
    assert not [path for path, what in planned["would_write"].items() if what not in ("unchanged",)]
    for _ in range(2):  # what it kept is recorded, so the next run keeps it too
        run = besser(command, generator, gui_model, "-o", "out", *flags, output=None)
        assert run.returncode == 0 and _signs_in(tmp_path / "out")
        [said] = _said(run)
        assert "people still sign in" in said and "accounts=false" in said


@pytest.mark.parametrize("again", AGAIN, ids=" ".join)
@pytest.mark.parametrize("generator", ["backend", "web_app"])
def test_the_option_turns_it_off_and_says_who_gets_in(besser, gui_model, tmp_path, generator, again):
    command, *flags = again
    besser("generate", generator, gui_model, "-o", "out", "--option", "accounts=true")
    run = besser(command, generator, gui_model, "-o", "out", *flags, "--option", "accounts=false", output=None)
    assert run.returncode == 0 and not _signs_in(tmp_path / "out")
    [said] = _said(run)
    assert OPEN in said

    # It stays off, also where accounts.py is left over, and nothing is said about it again.
    run = besser(command, generator, gui_model, "-o", "out", *flags)
    assert run.returncode == 0 and not _signs_in(tmp_path / "out") and _said(run) == []


@pytest.mark.parametrize("again", AGAIN, ids=" ".join)
def test_removing_the_last_login_component_keeps_the_sign_in(besser, write, tmp_path, again):
    command, *flags = again
    besser("generate", "web_app", write("app.py", GUI_MODEL), "-o", "out")
    run = besser(command, "web_app", write("app.py", GUI_WITHOUT_LOGIN), "-o", "out", *flags)
    assert run.returncode == 0 and _signs_in(tmp_path / "out")
    assert "people still sign in" in _said(run)[0]


def test_build_keeps_it_with_and_without_overwrite(besser, model, write, tmp_path):
    config = '[output.api]\nmodel = "library.py"\ngenerator = "backend"\ndir = "api"\n'
    write("besser.toml", config + "options = { accounts = true }\n")
    assert besser("build").returncode == 0 and _signs_in(tmp_path / "api")
    for more in ("", "overwrite = true\n"):
        write("besser.toml", config + more)
        for arguments in (("build", "--dry-run"), ("build",)):
            run = besser(*arguments, output=None)
            assert run.returncode == 0 and _signs_in(tmp_path / "api")
            assert "people still sign in" in _said(run)[0]
    write("besser.toml", config + "options = { accounts = false }\n")
    assert OPEN in _said(besser("build"))[0] and not _signs_in(tmp_path / "api")


def test_a_run_that_is_refused_says_nothing_about_sign_in(besser, model, tmp_path):
    besser("generate", "backend", model, "-o", "out", "--option", "accounts=true")
    run = besser("regenerate", "backend", model, "-o", "out", "--adopt", "--option", "accounts=false")
    assert run.returncode == 2 and _said(run) == [] and _signs_in(tmp_path / "out")


def _open_by_python(write, folder):
    """Turn the sign-in off as a Python script does: ``generate()`` does not renew the record."""
    from besser.generators.backend import BackendGenerator

    scope = {}
    exec(LIBRARY_MODEL_WITH_ISBN, scope)  # the test's own text
    model = next(value for value in scope.values() if type(value).__name__ == "DomainModel")
    BackendGenerator(model, output_dir=str(folder), accounts=False).generate()


@pytest.mark.parametrize("again", AGAIN, ids=" ".join)
def test_an_app_opened_in_python_stays_open_and_no_line_says_otherwise(besser, write, tmp_path, again):
    command, *flags = again
    write("lib.py", LIBRARY_MODEL_WITH_ISBN)
    besser("generate", "backend", "lib.py", "-o", "out", "--option", "accounts=true")
    _open_by_python(write, tmp_path / "out")

    planned = besser(command, "backend", "lib.py", "-o", "out", *flags, "--dry-run")
    assert "would not ask people to sign in any more" in _said(planned)[0]
    run = besser(command, "backend", "lib.py", "-o", "out", *flags)
    assert run.returncode == 0 and not _signs_in(tmp_path / "out")
    [said] = _said(run)
    assert "does not ask people to sign in any more" in said and OPEN in said and "accounts=true" in said
    run = besser(command, "backend", "lib.py", "-o", "out", *flags)
    assert _said(run) == [] and not _signs_in(tmp_path / "out")
    run = besser(command, "backend", "lib.py", "-o", "out", *flags, "--option", "accounts=true")
    assert run.returncode == 0 and _signs_in(tmp_path / "out")


def test_build_says_what_the_app_does(besser, write, tmp_path):
    write("lib.py", LIBRARY_MODEL_WITH_ISBN)
    write("besser.toml", '[output.api]\nmodel = "lib.py"\ngenerator = "backend"\ndir = "api"\n')
    besser("generate", "backend", "lib.py", "-o", "api", "--option", "accounts=true")
    _open_by_python(write, tmp_path / "api")
    run = besser("build")
    assert run.returncode == 0 and not _signs_in(tmp_path / "api")
    assert "does not ask people to sign in any more" in _said(run)[0]


def test_a_saved_choice_is_not_said_to_close_an_app_that_an_edit_keeps_open(besser, write, tmp_path):
    write("saved.json", _export(backend={"accounts": True}))
    besser("generate", "backend", "saved.json", "-o", "out")
    main = tmp_path / "out" / "main_api.py"
    main.write_text(main.read_text(encoding="utf-8").replace(INSTALLED + "\n", ""), encoding="utf-8")
    chosen, said = _said(besser("regenerate", "backend", "saved.json", "-o", "out"))
    assert not _signs_in(tmp_path / "out")
    assert "is generated to have people sign in, as saved in saved.json" in chosen
    assert "people do not sign in although accounts=true" in said and OPEN in said


def test_a_run_that_is_refused_does_not_say_which_choice_it_used(besser, write, tmp_path):
    write("saved.json", _export(backend={"accounts": True}))
    besser("generate", "backend", "saved.json", "-o", "out")
    run = besser("regenerate", "backend", "saved.json", "-o", "out", "--adopt")
    assert run.returncode == 2 and _said(run) == []


# ── An editor project ───────────────────────────────────────────────────────


def _export(**generator_options):
    export = copy.deepcopy(PROJECT_EXPORT)
    export["project"]["settings"] = {"generatorOptions": generator_options}
    return export


@pytest.mark.parametrize("bare", [False, True], ids=["export", "bare project"])
def test_the_choice_saved_in_the_project_is_used(besser, write, tmp_path, bare):
    export = _export(backend={"accounts": True}, web_app={"accounts": False})
    write("saved.json", export["project"] if bare else export)
    run = besser("generate", "backend", "saved.json", "-o", "out", output=None)
    assert run.returncode == 0 and _signs_in(tmp_path / "out")
    [said] = _said(run)
    assert "saved in saved.json" in said and "accounts=false" in said


def test_an_option_wins_over_the_saved_choice(besser, write, tmp_path):
    write("saved.json", _export(backend={"accounts": True}))
    run = besser("generate", "backend", "saved.json", "-o", "off", "--option", "accounts=false")
    assert not _signs_in(tmp_path / "off") and "not the one saved in saved.json" in _said(run)[0]
    write("saved.json", _export(backend={"accounts": False}))
    run = besser("generate", "backend", "saved.json", "-o", "on", "--option", "accounts=true")
    assert _signs_in(tmp_path / "on") and "not the one saved in saved.json" in _said(run)[0]


def test_a_saved_off_is_said_and_does_not_open_an_app_that_asks_people_to_sign_in(besser, write, tmp_path):
    write("saved.json", _export(backend={"accounts": False}))
    run = besser("generate", "backend", "saved.json", "-o", "new")
    assert not _signs_in(tmp_path / "new") and OPEN in _said(run)[0] and "saved in saved.json" in _said(run)[0]

    besser("generate", "backend", "saved.json", "-o", "app", "--option", "accounts=true")
    run = besser("regenerate", "backend", "saved.json", "-o", "app")
    assert _signs_in(tmp_path / "app") and ["people still sign in" in line for line in _said(run)] == [True]


def test_a_login_component_wins_over_off(besser, write, tmp_path):
    run = besser("generate", "web_app", write("app.py", GUI_MODEL), "-o", "out", "--option", "accounts=false")
    assert _signs_in(tmp_path / "out")
    [said] = _said(run)
    assert "login component" in said


def test_a_saved_value_that_is_no_choice_is_refused(besser, write, tmp_path):
    write("saved.json", _export(backend={"accounts": "yes"}))
    run = besser("generate", "backend", "saved.json", "-o", "out")
    assert run.returncode == 2 and "accounts must be true or false" in run.stderr and not (tmp_path / "out").exists()


@pytest.mark.parametrize("settings", [None, {}, {"generatorOptions": None}, {"generatorOptions": {"backend": {"tests": True}}},
                                      {"generatorOptions": {"web_app": {"accounts": True}}}], ids=json.dumps)
def test_a_project_without_a_choice_for_the_generator_is_generated_as_before(besser, write, tmp_path, settings):
    write("plain.json", PROJECT_EXPORT)
    besser("generate", "backend", "plain.json", "-o", "plain")
    export = copy.deepcopy(PROJECT_EXPORT)
    export["project"]["settings"] = settings
    write("saved.json", export)
    run = besser("generate", "backend", "saved.json", "-o", "out")
    assert run.returncode == 0 and _said(run) == []
    for path in (tmp_path / "plain").rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (tmp_path / "out" / path.relative_to(tmp_path / "plain")).read_bytes()
