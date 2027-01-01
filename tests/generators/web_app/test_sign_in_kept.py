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
from besser.generators.regeneration import (
    RECORD_FILENAME, move_output, preview_output, preview_regeneration, record_output,
)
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


# ── What is said is what the app does after the run ─────────────────────────

STILL, OPEN = "people still sign in", "everybody who reaches the app can read and change its data"
INSTALL = "accounts.install(app)\n"


def _main(folder):
    main = folder / "backend" / "main_api.py"
    return main if main.is_file() else folder / "main_api.py"


def _change(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _said(caplog, run):
    """What ``run`` logs about the sign-in: one line, or None."""
    caplog.clear()
    run()
    lines = [record.getMessage() for record in caplog.records if record.name.endswith("sign_in")]
    assert len(lines) < 2, lines
    return lines[0] if lines else None


def _again(how, generator):
    """Generate over the app in the way ``how``."""
    return {"generate": generator.generate, "record": lambda: record_output(generator),
            "regenerate": generator.regenerate}[how]


HOW = ["generate", "record", "regenerate"]


@pytest.mark.parametrize("how", HOW)
def test_sign_in_turned_off_in_python_stays_off(generator, tmp_path, caplog, how):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    assert OPEN in _said(caplog, generator(app, accounts=False).generate)
    # The record still has the app that asked: what is on disk counts, and the line says what that means.
    said = _said(caplog, lambda: preview_regeneration(generator(app)))
    assert "would not ask people to sign in any more" in said and str(app) in said
    said = _said(caplog, _again(how, generator(app)))
    assert not _signs_in(app)
    assert "does not ask people to sign in any more" in said and OPEN in said and "accounts=true" in said
    if how != "generate":  # now the record says so too
        assert _said(caplog, generator(app).regenerate) is None and not _signs_in(app)
        generator(app, accounts=True).regenerate()
    else:
        generator(app, accounts=True).generate()
    assert _signs_in(app)


@pytest.mark.parametrize("how", HOW)
def test_sign_in_taken_out_by_hand_stays_out(generator, tmp_path, caplog, how):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    _change(_main(app), INSTALL, "")
    said = _said(caplog, _again(how, generator(app)))
    assert not _signs_in(app) and STILL not in said and OPEN in said


def test_an_edit_that_keeps_the_app_open_is_said_when_the_option_asks_for_sign_in(generator, tmp_path, caplog):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    _change(_main(app), INSTALL, "")
    for run in (lambda: preview_regeneration(generator(app, accounts=True)), generator(app, accounts=True).regenerate):
        said = _said(caplog, run)
        assert not _signs_in(app)
        assert "people do not sign in although accounts=true" in said and "main_api.py" in said and OPEN in said
    # What the line says to do
    generator(app, accounts=True).generate()
    assert _signs_in(app)


def test_an_edit_that_keeps_the_sign_in_is_said_when_the_option_turns_it_off(generator, tmp_path, caplog):
    app = tmp_path / "app"
    record_output(generator(app))
    generator(app, accounts=True).generate()
    said = _said(caplog, generator(app, accounts=False).regenerate)
    assert _signs_in(app) and "people still sign in although accounts=false" in said and OPEN not in said
    generator(app, accounts=False).generate()
    assert not _signs_in(app)


@pytest.mark.parametrize("accounts", [None, False])
def test_an_edit_elsewhere_changes_nothing_of_it(generator, tmp_path, caplog, accounts):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    _main(app).write_text(_main(app).read_text(encoding="utf-8") + "\n# mine\n", encoding="utf-8")
    said = _said(caplog, generator(app, "shelf", accounts=accounts).regenerate)
    assert "# mine" in _main(app).read_text(encoding="utf-8")
    assert _signs_in(app) is (accounts is None) and (STILL in said) is (accounts is None)


def test_a_conflict_in_the_sign_in_is_said_to_be_open(generator, tmp_path, caplog):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    _change(_main(app), INSTALL, INSTALL + "print('mine')\n")
    report = []
    said = _said(caplog, lambda: preview_regeneration(generator(app, accounts=False)))
    assert "would depend on how you resolve the conflict in" in said
    said = _said(caplog, lambda: report.append(generator(app, accounts=False).regenerate()))
    assert [path.endswith("main_api.py") for path in report[0].conflicted] == [True]
    assert "depends on how you resolve the conflict in" in said and OPEN in said


def test_a_conflict_elsewhere_leaves_the_sign_in_clear(generator, tmp_path, caplog):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    title = "title='Library API'"
    _change(_main(app), title, "title='Mine'")
    model = _model()
    model.name = "Books"
    again = (BackendGenerator(model, output_dir=str(app)) if generator is _backend else
             WebAppGenerator(model, _screens(), output_dir=str(app)))
    said = _said(caplog, again.regenerate)
    assert "<<<<<<< your edit" in _main(app).read_text(encoding="utf-8") and STILL in said


def test_a_dry_run_says_what_the_run_would_do(generator, tmp_path, caplog):
    app = tmp_path / "app"
    record_output(generator(app, accounts=True))
    for preview in (preview_output, preview_regeneration):
        assert STILL in _said(caplog, lambda preview=preview: preview(generator(app)))
        said = _said(caplog, lambda preview=preview: preview(generator(app, accounts=False)))
        assert "would not ask people to sign in any more" in said and str(app) + ":" in said and _signs_in(app)


def test_a_run_that_stops_says_nothing(tmp_path, caplog):
    record_output(_backend(tmp_path / "app", accounts=True))
    nameless = BackendGenerator(DomainModel(name="a/b"), output_dir=str(tmp_path / "app"))
    with pytest.raises(ValueError):
        _said(caplog, nameless.generate)
    assert not [record for record in caplog.records if record.name.endswith("sign_in")]


def test_an_app_without_its_accounts_file_still_counts_as_closed(generator, tmp_path):
    record_output(generator(tmp_path / "app", accounts=True))
    (_main(tmp_path / "app").parent / "accounts.py").unlink()  # it does not start: nobody opened it
    generator(tmp_path / "app").generate()
    assert _signs_in(tmp_path / "app")


@pytest.mark.parametrize("how", HOW)
def test_the_line_names_the_providers_that_go_with_the_login_component(tmp_path, caplog, how):
    app = tmp_path / "app"
    record_output(_web_app(app, screens=_screens(LoginComponent("login", ["google", "microsoft"]))))
    said = _said(caplog, _again(how, _web_app(app)))
    assert _signs_in(app) and "people still sign in, but no longer with Google or Microsoft" in said
    assert "an account added by e-mail needs a link from the administrator to choose a password" in said and "accounts=false" in said
    # Once: the app has none any more
    assert "Google" not in _said(caplog, _again(how, _web_app(app)))


@pytest.mark.parametrize("accounts", [None, True])
@pytest.mark.parametrize("how", HOW)
def test_the_line_names_the_providers_a_backend_loses(tmp_path, caplog, how, accounts):
    app = tmp_path / "app"
    record_output(_backend(app, accounts=True, sign_in_providers=["google"]))
    assert _said(caplog, _again(how, _backend(app, accounts=True, sign_in_providers=["google"]))) is None
    said = _said(caplog, _again(how, _backend(app, accounts=accounts, sign_in_providers=[])))
    assert "no longer with Google:" in said and "needs a link from the administrator to choose a password" in said
    assert _said(caplog, _backend(app, accounts=True).generate) is None


@pytest.mark.parametrize("accounts", [None, True])
@pytest.mark.parametrize("how", HOW)
def test_a_backend_keeps_the_providers_that_are_not_named(tmp_path, caplog, how, accounts):
    app = tmp_path / "app"
    record_output(_backend(app, accounts=True, sign_in_providers=["google"]))
    said = _said(caplog, _again(how, _backend(app, accounts=accounts)))
    assert "no longer" not in (said or "")
    assert "GOOGLE_CLIENT_ID" in (app / "sign_in_providers.py").read_text(encoding="utf-8")
    assert _backend(app, accounts=False).sign_in_providers == ()


def test_sign_in_turned_on_by_a_plain_generate_is_no_conflict_later(generator, tmp_path):
    """generate() neither records nor adds the header of a recorded file, and its files are not the user's either."""
    pytest.importorskip("pygit2")
    app = tmp_path / "app"
    record_output(generator(app))
    generator(app, accounts=True).generate()
    report = generator(app).regenerate()
    assert not report.conflicted and _signs_in(app)
    (_main(app).parent / "accounts.py").write_text("# mine\n" + (_main(app).parent / "accounts.py").read_text())
    assert not generator(app).regenerate().conflicted
    assert (_main(app).parent / "accounts.py").read_text().startswith("# mine")


def test_the_backend_of_another_app_in_a_subfolder_does_not_count(tmp_path, caplog):
    record_output(_web_app(tmp_path / "app", accounts=True))
    assert _said(caplog, _backend(tmp_path / "app").generate) is None
    assert "accounts.install(app)" not in (tmp_path / "app" / "main_api.py").read_text(encoding="utf-8")
    assert _signs_in(tmp_path / "app")  # the web app's own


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
    assert "database has the accounts" not in _log_of_a_start(app)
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
    said = (["Make the first account first", "It is the administrator, who adds the others",
             "Everyone signed in sees and changes all records", "Open without an account"] if accounts else
            ["can read and change its data", "`accounts`"])
    assert all(sentence in before for sentence in said)
    # "As generated": the Spec-Driven Agent can give the app a sign-in of its own, and this text stays.
    assert ("As generated, everyone who reaches this" in before) is not accounts
