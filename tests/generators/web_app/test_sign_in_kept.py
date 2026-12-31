"""Generating over an app that asks people to sign in keeps that, unless ``accounts=False`` says otherwise; and a backend
without sign-in says at its start that its database has accounts."""
import json
import logging
import sqlite3
import subprocess
import sys

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator
from besser.generators.regeneration import RECORD_FILENAME, move_output, record_output
from besser.generators.runner import preview_generator, regenerate_generator, run_generator
from besser.generators.web_app import WebAppGenerator


def _model(*attributes):
    return DomainModel(name="Library", types={Class(name="Book", attributes={
        Property(name=name, type=StringType) for name in ("title", *attributes)})})


def _screens(*components):
    home = Screen("Home", "Home", {Text(name="hello", content="Hello"), *components}, is_main_page=True)
    return GUIModel("App", "app", "1", "1", {Module("m", {home})}, "")


def _backend(folder, *attributes, **options):
    return BackendGenerator(_model(*attributes), output_dir=str(folder), **options)


def _web_app(folder, *attributes, screens=None, **options):
    return WebAppGenerator(_model(*attributes), screens or _screens(), output_dir=str(folder), **options)


def _signs_in(folder):
    main = folder / "backend" / "main_api.py"
    return "accounts.install(app)" in (main if main.is_file() else folder / "main_api.py").read_text(encoding="utf-8")


@pytest.fixture(params=[_backend, _web_app], ids=["backend", "web app"])
def generator(request):
    return request.param


@pytest.mark.parametrize("first", ["record", "no record"])
def test_generate_and_regenerate_keep_the_sign_in(generator, tmp_path, caplog, first):
    app = generator(tmp_path / "app", accounts=True)
    record_output(app) if first == "record" else app.generate()
    caplog.clear()

    generator(tmp_path / "app", "shelf").generate()
    assert _signs_in(tmp_path / "app")
    [said] = [record for record in caplog.records if "sign in" in record.getMessage()]
    assert said.levelno == logging.WARNING and "accounts=false" in said.getMessage()
    if first == "record":
        generator(tmp_path / "app", "shelf").regenerate()
        assert _signs_in(tmp_path / "app")

    caplog.clear()
    generator(tmp_path / "app", accounts=False).generate()
    assert not _signs_in(tmp_path / "app")
    assert "everybody who reaches the app can read and change its data" in caplog.text


@pytest.mark.parametrize("generator_id", ["backend", "web_app"])
def test_the_runner_keeps_it(tmp_path, generator_id):
    models, folder = {"domain": _model(), "gui": _screens()}, str(tmp_path / "app")
    run_generator(generator_id, models, folder, {"accounts": True}, record=True)
    assert set(preview_generator(generator_id, models, folder).values()) == {"unchanged"}
    assert regenerate_generator(generator_id, models, folder, dry_run=True).deleted == []
    assert regenerate_generator(generator_id, models, folder).deleted == []
    run_generator(generator_id, models, folder, {"tests": True}, record=True)
    assert _signs_in(tmp_path / "app")
    regenerate_generator(generator_id, models, folder, {"accounts": False})
    assert not _signs_in(tmp_path / "app")


def test_the_last_login_component_goes_and_the_sign_in_stays(tmp_path):
    record_output(_web_app(tmp_path / "app", screens=_screens(LoginComponent("login", ["google"]))))
    _web_app(tmp_path / "app").regenerate()
    assert _signs_in(tmp_path / "app")
    # Its buttons were part of the component: people sign in with a user name and a password.
    assert not (tmp_path / "app" / "backend" / "sign_in_providers.py").exists()


def test_the_record_counts_when_the_entry_point_is_gone(generator, tmp_path):
    record_output(generator(tmp_path / "app", accounts=True))
    for main in (tmp_path / "app").rglob("main_api.py"):
        main.unlink()
    generator(tmp_path / "app").generate()
    assert _signs_in(tmp_path / "app")


def test_a_file_that_is_left_over_or_of_the_users_own_turns_nothing_on(tmp_path):
    record_output(_backend(tmp_path / "old", accounts=True))
    leftover = (tmp_path / "old" / "accounts.py").read_text(encoding="utf-8")
    record_output(_backend(tmp_path / "app"))
    (tmp_path / "app" / "accounts.py").write_text(leftover, encoding="utf-8")
    _backend(tmp_path / "app").generate()
    assert not _signs_in(tmp_path / "app")

    # An own module of that name, installed by an edit of main_api.py
    main = tmp_path / "app" / "main_api.py"
    (tmp_path / "app" / "accounts.py").write_text("def install(app):\n    pass\n", encoding="utf-8")
    main.write_text(main.read_text(encoding="utf-8") + "import accounts\naccounts.install(app)\n", encoding="utf-8")
    _backend(tmp_path / "app").generate()
    assert not _signs_in(tmp_path / "app")


def test_a_record_that_cannot_be_read_leaves_what_the_app_does(tmp_path):
    record_output(_backend(tmp_path / "app", accounts=True))
    (tmp_path / "app" / RECORD_FILENAME).write_text("{", encoding="utf-8")
    _backend(tmp_path / "app").generate()
    assert _signs_in(tmp_path / "app")


def test_a_backend_that_became_a_web_app_keeps_it(tmp_path):
    record_output(_backend(tmp_path / "api", accounts=True))
    move_output(str(tmp_path / "api"), str(tmp_path / "app"), "backend", "WebAppGenerator")
    _web_app(tmp_path / "app").regenerate()
    assert _signs_in(tmp_path / "app")


def test_a_new_folder_and_the_screens_alone_are_open_as_before(generator, tmp_path, caplog):
    generator(tmp_path / "app").generate()
    assert not _signs_in(tmp_path / "app") and "sign in" not in caplog.text
    record_output(generator(tmp_path / "app"))
    assert "accounts.py" not in json.loads((tmp_path / "app" / RECORD_FILENAME).read_text(encoding="utf-8"))["files"]


# ── The start of a backend without sign-in ──────────────────────────────────


def _log_of_a_start(folder):
    done = subprocess.run([sys.executable, "-c", "import main_api; print(main_api.app.title)"], cwd=folder,
                          capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0 and "Library API" in done.stdout, done.stderr
    return done.stderr


def test_a_backend_without_sign_in_says_that_its_database_has_accounts(tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    app = tmp_path / "app"
    _backend(app, accounts=True).generate()
    assert "WARNING" not in _log_of_a_start(app)
    # A table without accounts: nobody has signed in yet
    _backend(app, accounts=False).generate()
    assert "accounts=true" not in _log_of_a_start(app)

    with sqlite3.connect(app / "data" / "Library.db") as database:
        database.execute("INSERT INTO besser_account (username, password_hash, role, created_at) "
                         "VALUES ('ada', 'x', 'administrator', '2026-01-01 00:00:00')")
    database.close()
    for _ in range(2):  # at every start
        [said] = [line for line in _log_of_a_start(app).splitlines() if "accounts=true" in line]
        assert said.startswith("WARNING:main_api:") and "Everybody who reaches this app can read and change its data" in said

    _backend(app, accounts=True).generate()
    assert "Everybody who reaches" not in _log_of_a_start(app)


@pytest.mark.parametrize("accounts", [True, False])
def test_the_readme_says_before_the_first_command_who_gets_at_the_data(generator, tmp_path, accounts):
    generator(tmp_path / "app", accounts=accounts).generate()
    before = " ".join((tmp_path / "app" / "README.md").read_text(encoding="utf-8").partition("```")[0].split())
    said = (["Make the first account before you share the", "The first person to register becomes the administrator, then sign-up closes",
             "Everyone signed in sees and changes all records", "Open without an account"] if accounts else
            ["can read and change its data", "`accounts`"])
    assert all(sentence in before for sentence in said)
    assert ("Everyone who reaches" in before) is not accounts
