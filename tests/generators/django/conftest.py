"""A generated project that Django itself starts and uses."""

import json
import subprocess
import sys

import pytest

from besser.generators.django import DjangoGenerator
from besser.utilities.subprocess_env import safe_subprocess_env

# Two packages are not in the test environment; the database is in memory.
_SETTINGS = """
from site_.settings import *
INSTALLED_APPS = [app for app in INSTALLED_APPS if app != "jazzmin"]
MIDDLEWARE = [name for name in MIDDLEWARE if not name.startswith("whitenoise")]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
"""
_SHELL = """
import json, sys
import django
from django.core.management import call_command
django.setup()
from django.contrib.auth import get_user_model
from django.test import Client
from django.test.utils import setup_test_environment
from shop.models import *
call_command("check", stdout=sys.stderr)
call_command("makemigrations", "shop", stdout=sys.stderr)
call_command("migrate", verbosity=0)
setup_test_environment()
client = Client(raise_request_exception=False)
client.force_login(get_user_model().objects.create_superuser("root"))

def post(path, **values):
    \"\"\"The status of a form sent to the admin, or what it says is wrong.\"\"\"
    answer = client.post("/admin/shop/" + path, values)
    if answer.status_code == 200 and "adminform" in answer.context:
        return answer.context["adminform"].form.errors
    return answer.status_code

def messages(path, **values):
    answer = client.post("/admin/shop/" + path, values, follow=True)
    return [str(message) for message in answer.context["messages"]]
"""


@pytest.fixture
def run_site(tmp_path):
    """``run_site(model, code)``: the JSON that ``code`` prints in the project generated from ``model``, after Django's
    check and migrations, with a superuser signed in to ``client``."""
    pytest.importorskip("django")

    def run(model, code="print(json.dumps(True))", **options):
        DjangoGenerator(model, project_name="site_", app_name="shop", output_dir=str(tmp_path), **options).generate()
        project = tmp_path / "site_"
        (project / "test_settings.py").write_text(_SETTINGS, encoding="utf-8")
        done = subprocess.run([sys.executable, "-c", _SHELL + code], cwd=project, capture_output=True, text=True,
                              timeout=120, env={**safe_subprocess_env(), "DJANGO_SETTINGS_MODULE": "test_settings"})
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout)

    return run
