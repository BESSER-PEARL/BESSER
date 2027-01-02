"""A Django project the run delivers is started: ``manage.py check``, ``makemigrations`` and
``migrate`` on SQLite, in the sandbox, on a scratch copy (S44).

Before, only the FastAPI backends the constructibility probe drives were ever started. A Django
project whose model has a broken field (a relation to a model that does not exist, a
``ForeignKey`` with no ``on_delete``) ended ``completed`` with the note "no check can start this kind of
backend". Now a failed command is an ``application startup:`` blocker, so the run is not
completed; a check that could not run (a package the server lacks, the time cap) is a runtime
note that is not confirmed; and a project that starts and migrates has its runtime evidence,
while no check creates a record in it (``RECORDS_NOT_CHECKABLE``).
"""

from __future__ import annotations

import importlib.util
import os

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.validation import django_check
from besser.spec_driven_agent.validation.issues import (
    RECORDS_NOT_CHECKABLE,
    RUNTIME_CHECK_UNVERIFIED,
    RUNTIME_NOT_CHECKABLE,
    _classify_issue,
    is_completion_issue,
    unresolved_defects,
)
from tests.spec_driven_agent.test_not_verified_state import _Client, _stop

pytestmark = pytest.mark.skipif(importlib.util.find_spec("django") is None, reason="Django is not installed")

_MANAGE = '''#!/usr/bin/env python
import os
import sys


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "shopsite.settings")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
'''
_SETTINGS = '''from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = "not-a-secret"
DEBUG = True
INSTALLED_APPS = ["django.contrib.contenttypes", "django.contrib.auth", "shop"{extra_apps}]
DATABASES = {databases}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
'''
_SQLITE = '{"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": BASE_DIR / "db.sqlite3"}}'
# What the generator writes with containerization on: a server the check has no access to.
_POSTGRES = ('{"default": {"ENGINE": "django.db.backends.postgresql", "NAME": "shop", "USER": "u", '
             '"PASSWORD": "p", "HOST": "db", "PORT": 5432}}')
GOOD_MODELS = '''from django.db import models


class Shelf(models.Model):
    label = models.CharField(max_length=100)


class Item(models.Model):
    name = models.CharField(max_length=100)
    shelf = models.ForeignKey(Shelf, on_delete=models.CASCADE, related_name="items")
'''


def _write(root, files: dict) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _project(root, models: str = GOOD_MODELS, *, databases: str = _SQLITE, extra_apps: str = "",
             files: dict | None = None) -> None:
    """A minimal Django project at ``root/shopsite`` laid out like ``startproject`` + ``startapp``."""
    _write(root, {
        "shopsite/manage.py": _MANAGE,
        "shopsite/shopsite/__init__.py": "",
        "shopsite/shopsite/settings.py": _SETTINGS.format(databases=databases, extra_apps=extra_apps),
        "shopsite/shop/__init__.py": "",
        "shopsite/shop/models.py": models,
        "shopsite/shop/migrations/__init__.py": "",
        **(files or {}),
    })


def _tree(root) -> set[str]:
    return {os.path.relpath(os.path.join(folder, name), root)
            for folder, _dirs, names in os.walk(root) for name in names}


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------

def test_a_project_that_starts_and_migrates_passes_and_the_workspace_is_untouched(tmp_path):
    _project(tmp_path)
    before = _tree(tmp_path)

    report = django_check.collect_django_report(str(tmp_path))

    assert report == {"issues": [], "projects": [{"project": "shopsite", "boot": "ok"}]}
    assert _tree(tmp_path) == before  # no db.sqlite3, no migration, no bytecode written here


@pytest.mark.parametrize("exception", ["RuntimeError", "ValueError", "OSError"])
def test_a_fault_after_reading_a_required_secret_stays_a_blocker(tmp_path, exception):
    _project(tmp_path, files={"shopsite/shopsite/settings.py":
        "import os\nSECRET_KEY = os.environ['JWT_SECRET']\n"
        f"raise {exception}('adapter is broken')\n"})

    report = django_check.collect_django_report(str(tmp_path))

    assert report["projects"] == [{"project": "shopsite", "boot": "failed"}]
    assert len(report["issues"]) == 1
    assert _classify_issue(report["issues"][0]).severity == "blocker"
    assert f"{exception}: adapter is broken" in report["issues"][0]


# A relation to a class the model renamed: Django refuses it at start (fields.E300).
BROKEN_FIELD = GOOD_MODELS.replace("models.ForeignKey(Shelf,", 'models.ForeignKey("Shelve",')


def test_a_relation_to_a_missing_model_is_a_startup_blocker(tmp_path):
    _project(tmp_path, BROKEN_FIELD)

    report = django_check.collect_django_report(str(tmp_path))

    [finding] = report["issues"]
    assert finding.startswith("application startup: shopsite: manage.py check failed")
    assert "shop.Item.shelf: (fields.E300)" in finding
    assert report["projects"] == [{"project": "shopsite", "boot": "failed"}]
    issue = _classify_issue(finding)
    assert is_completion_issue(issue) and unresolved_defects([issue]) == [issue]


def test_a_foreign_key_with_no_on_delete_names_the_file_and_line(tmp_path):
    _project(tmp_path, GOOD_MODELS.replace(", on_delete=models.CASCADE", ""))

    [finding] = django_check.collect_django_report(str(tmp_path))["issues"]

    assert finding.startswith("application startup: shopsite/shop/models.py line 10: manage.py check failed")
    assert "TypeError" in finding and "on_delete" in finding
    assert str(tmp_path) not in finding  # the scratch copy's path is never shown


def test_a_migration_that_fails_on_the_database_is_a_startup_blocker(tmp_path):
    """``check`` loads no migration: only running them shows the schema cannot be built."""
    _project(tmp_path, files={"shopsite/shop/migrations/0001_initial.py": (
        "from django.db import migrations\n\n\n"
        "class Migration(migrations.Migration):\n"
        "    initial = True\n"
        "    dependencies = []\n"
        "    operations = [migrations.RunSQL('CREATE TABLE broken (')]\n")})

    [finding] = django_check.collect_django_report(str(tmp_path))["issues"]

    assert finding.startswith("application startup: shopsite")
    assert "manage.py migrate failed" in finding and "OperationalError" in finding


def test_the_database_is_sqlite_whatever_the_settings_name(tmp_path):
    _project(tmp_path, databases=_POSTGRES)
    assert django_check.collect_django_report(str(tmp_path))["issues"] == []


def test_a_package_the_server_lacks_is_a_check_that_did_not_run(tmp_path):
    _project(tmp_path, extra_apps=', "besser_no_such_package"')

    report = django_check.collect_django_report(str(tmp_path))

    [note] = report["issues"]
    assert note.startswith("validation: the Django startup check did not run (shopsite: ")
    assert "No module named 'besser_no_such_package'" in note
    assert report["projects"] == [{"project": "shopsite", "boot": "missing_dependency"}]
    assert not is_completion_issue(_classify_issue(note))


def test_a_module_missing_from_the_projects_own_package_is_a_startup_blocker(tmp_path):
    """An import of a project file the run never wrote is a defect an edit fixes, not a package
    the server lacks: before, it ended as a check that did not run."""
    _project(tmp_path, "from .helpers import shelf_label  # noqa: F401\n" + GOOD_MODELS)

    report = django_check.collect_django_report(str(tmp_path))

    [finding] = report["issues"]
    assert finding.startswith("application startup: shopsite/shop/models.py line 1: manage.py check failed")
    assert "No module named 'shop.helpers'" in finding
    assert report["projects"] == [{"project": "shopsite", "boot": "failed"}]


def test_a_manage_py_naming_a_settings_module_that_is_not_there_is_a_startup_blocker(tmp_path):
    _project(tmp_path, files={"shopsite/manage.py": _MANAGE.replace("shopsite.settings", "shopsite.setting")})

    [finding] = django_check.collect_django_report(str(tmp_path))["issues"]

    # The check's own settings wrapper, where the import fails, is never named: the project has no such file.
    assert finding.startswith("application startup: shopsite: manage.py check failed")
    assert "No module named 'shopsite.setting'" in finding


@pytest.mark.parametrize("folder", ["data", "build", "dist"])
def test_a_package_named_like_an_output_folder_is_copied(tmp_path, folder):
    _project(tmp_path / "web", GOOD_MODELS + f"\nfrom shop.{folder} import units\n")
    _write(tmp_path / "web", {f"shopsite/shop/{folder}/__init__.py": "units = ['kg']\n"})

    assert django_check.collect_django_report(str(tmp_path)) == {
        "issues": [], "projects": [{"project": "web/shopsite", "boot": "ok"}]}


def test_settings_that_need_a_secret_are_checked_with_one(tmp_path):
    settings = tmp_path / "web/shopsite/shopsite/settings.py"
    _project(tmp_path / "web")
    needs = settings.read_text() + "\nimport os\nSECRET_KEY = os.environ['DJANGO_SECRET_KEY']\n"
    settings.write_text(needs)
    assert django_check.collect_django_report(str(tmp_path))["issues"] == []

    settings.write_text(needs + "DEBUG = undefined_name\n")
    [issue] = django_check.collect_django_report(str(tmp_path))["issues"]
    assert _classify_issue(issue).severity == "blocker" and "NameError" in issue

    # Pydantic's message has several lines, and the last one is only a web address.
    for rejects in ("PORT = int(os.environ['MAIL_PORT'])\n",
                    "raise ValueError(f\"1 error\\n  input={os.environ['MAIL_PORT']}\\n    For more visit x\")\n"):
        settings.write_text(needs + rejects)
        [issue] = django_check.collect_django_report(str(tmp_path))["issues"]
        assert _classify_issue(issue).severity == "warning" and "did not run" in issue


@pytest.mark.parametrize("stop", ["raise RuntimeError('no database, see the README')", "sys.exit(1)"])
def test_settings_may_say_in_their_own_words_that_the_database_cannot_be_opened(tmp_path, stop):
    """Also without a word: a silent end was taken for a start that worked."""
    settings = tmp_path / "web/shopsite/shopsite/settings.py"
    _project(tmp_path / "web")
    settings.write_text(settings.read_text() + "\nimport os\nimport sys\n"
                        f"if '://' not in os.environ['POSTGRES_URL']:\n    {stop}\n")

    assert django_check.collect_django_report(str(tmp_path))["issues"] == []


def test_the_check_has_a_wall_time_cap(tmp_path, monkeypatch):
    _project(tmp_path, "import time\n\ntime.sleep(60)\n" + GOOD_MODELS)
    monkeypatch.setattr(django_check, "_CHECK_SECONDS", 3)

    report = django_check.collect_django_report(str(tmp_path))

    [note] = report["issues"]
    assert note.startswith("validation: the Django startup check did not run (shopsite: ")
    assert "timed out after 3s" in note
    assert report["projects"] == [{"project": "shopsite", "boot": "probe_error"}]


def test_only_a_manage_py_that_names_its_settings_is_a_project(tmp_path):
    _write(tmp_path, {"django/manage.py": "import sys\n", "tools/manage.py": "print('not django')\n"})
    assert django_check.django_projects(str(tmp_path)) == []


# ---------------------------------------------------------------------------
# What the run reports
# ---------------------------------------------------------------------------

@pytest.fixture
def orch(simple_library_book_model, tmp_path):
    orchestrator = LLMOrchestrator(
        llm_client=_Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )
    orchestrator._validation_issues = []
    orchestrator._generator_used = "generate_django"
    return orchestrator


def _phase3(orch) -> list:
    """The findings Phase 3 records for the delivered tree, as it classifies them."""
    orch._validation_issues = [_classify_issue(message) for message in orch._collect_execution_issues()]
    return orch._validation_issues


def _incomplete(issues) -> bool:
    return bool(unresolved_defects([issue for issue in issues if is_completion_issue(issue)]))


def test_a_broken_model_field_leaves_the_run_not_completed(orch, tmp_path):
    _project(tmp_path, BROKEN_FIELD)

    issues = _phase3(orch)

    startup = [issue for issue in issues if issue.message.startswith("application startup:")]
    assert len(startup) == 1 and startup[0].severity == "blocker"
    assert _incomplete(issues)
    gaps = orch.verification_gaps()
    assert not any(reason == RUNTIME_NOT_CHECKABLE for _kind, reason, _off in gaps)
    facts = _stop(gaps, incomplete=True, blockers=1)
    assert facts.outcome == "completed_with_blockers"


def test_a_project_that_starts_and_migrates_completes_with_records_left_to_its_kind(orch, tmp_path):
    _project(tmp_path)

    issues = _phase3(orch)

    assert not _incomplete(issues)
    assert not any(issue.message.startswith((RUNTIME_CHECK_UNVERIFIED, "application startup:")) for issue in issues)
    gaps = orch.verification_gaps()
    assert gaps == [("records", RECORDS_NOT_CHECKABLE, True)]
    assert _stop(gaps).outcome == "completed"


def test_a_pass_on_an_earlier_tree_is_not_evidence_for_the_delivered_one(orch, tmp_path):
    _project(tmp_path)
    _phase3(orch)
    with open(tmp_path / "shopsite" / "shop" / "models.py", "a", encoding="utf-8") as handle:
        handle.write("\n# edited after the check\n")

    assert orch.verification_gaps() == [("runtime", "the delivered version was not started", False)]


def test_a_project_the_check_could_not_start_is_not_verified(orch, tmp_path):
    _project(tmp_path, extra_apps=', "besser_no_such_package"')

    issues = _phase3(orch)

    assert not _incomplete(issues)
    assert any(issue.message.startswith(RUNTIME_CHECK_UNVERIFIED) and "Django startup check" in issue.message
               for issue in issues)
    gaps = orch.verification_gaps()
    assert gaps == [("runtime", "a dependency it needs is missing", False)]
    assert _stop(gaps, not_confirmed=1).outcome == "completed_unverified"


def test_the_check_is_off_with_the_startup_check(orch, tmp_path, monkeypatch):
    _project(tmp_path, BROKEN_FIELD)
    orch.enable_import_smoke_check = False
    monkeypatch.setattr(django_check, "collect_django_report",
                        lambda output_dir: pytest.fail("the Django check ran with the startup check off"))

    issues = _phase3(orch)

    assert not any(issue.message.startswith("application startup:") for issue in issues)
    assert orch.verification_gaps() == [("runtime", "the startup check is off on this server", True)]


# ---------------------------------------------------------------------------
# BESSER's own generator output (needs the admin theme it lists, django-jazzmin)
# ---------------------------------------------------------------------------

def _generate(root, model, **options) -> str:
    from besser.generators.django import DjangoGenerator

    DjangoGenerator(model, project_name="lib_project", app_name="lib_app", output_dir=str(root),
                    **options).generate()
    return str(root / "lib_project" / "lib_app" / "models.py")


@pytest.mark.parametrize("containerization", [False, True])
def test_the_generators_output_starts_and_migrates(library_book_author_model, tmp_path, containerization):
    pytest.importorskip("jazzmin")
    _generate(tmp_path, library_book_author_model, containerization=containerization)

    report = django_check.collect_django_report(str(tmp_path))

    assert report == {"issues": [], "projects": [{"project": "lib_project", "boot": "ok"}]}


def test_the_generators_output_with_a_broken_field_is_a_startup_blocker(library_book_author_model, tmp_path):
    pytest.importorskip("jazzmin")
    models = _generate(tmp_path, library_book_author_model)
    with open(models, encoding="utf-8") as handle:
        source = handle.read()
    assert "'Library', related_name=" in source
    with open(models, "w", encoding="utf-8") as handle:
        handle.write(source.replace("'Library', related_name=", "'Libary', related_name=", 1))

    [finding] = django_check.collect_django_report(str(tmp_path))["issues"]

    assert finding.startswith("application startup: lib_project: manage.py check failed")
    assert "(fields.E300)" in finding
    assert is_completion_issue(_classify_issue(finding))
