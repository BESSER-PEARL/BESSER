"""The Django generator's child processes never receive the server's secrets.

``generate()`` runs ``python -m django startproject`` and ``manage.py
startapp``. In the web backend the parent environment holds provider API keys
and OAuth secrets, so the child must get an allowlisted environment
(``besser.utilities.subprocess_env.safe_subprocess_env``), not ``os.environ``.
"""

import os
import re
import subprocess

from besser.BUML.metamodel.structural import Class, DomainModel, Property
from besser.generators.django import DjangoGenerator

_SECRET_NAME = re.compile(r"(_API_KEY|_SECRET|_TOKEN)$", re.IGNORECASE)


def _domain_model():
    item = Class(name="Item", attributes=[Property(name="name", type="int")])
    return DomainModel(name="model", types={item}, associations=set())


def _capturing_run(envs):
    """Record each child's env and scaffold just enough for generate()."""

    def fake_run(cmd, *args, cwd=None, env=None, **kwargs):
        envs.append(env)
        if "startproject" in cmd:
            name = cmd[cmd.index("startproject") + 1]
            pkg_dir = os.path.join(cwd, name, name)
            os.makedirs(pkg_dir)
            with open(os.path.join(cwd, name, "manage.py"), "w", encoding="utf-8") as f:
                f.write("# stub\n")
            with open(os.path.join(pkg_dir, "settings.py"), "w", encoding="utf-8") as f:
                f.write("INSTALLED_APPS = [\n    'django.contrib.admin',\n]\n")
            with open(os.path.join(pkg_dir, "urls.py"), "w", encoding="utf-8") as f:
                f.write("urlpatterns = []\n")
        elif "startapp" in cmd:
            os.makedirs(os.path.join(cwd, cmd[cmd.index("startapp") + 1]))
        return subprocess.CompletedProcess(cmd, 0)

    return fake_run


def test_child_env_has_no_server_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fake")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "gh-secret-fake")
    monkeypatch.setenv("PYTHONPATH", "/app")
    envs = []
    monkeypatch.setattr(subprocess, "run", _capturing_run(envs))

    DjangoGenerator(
        model=_domain_model(),
        project_name="env_project",
        app_name="env_app",
        output_dir=str(tmp_path / "out"),
    ).generate()

    assert len(envs) == 2
    for env in envs:
        assert env is not None, "the child must get an explicit env, not inherit os.environ"
        leaked = sorted(name for name in env if _SECRET_NAME.search(name))
        assert leaked == []
        assert "fake" not in " ".join(env.values())
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        # What the child needs to run survives the allowlist (containers set PYTHONPATH=/app).
        assert env["PATH"]
        assert env["PYTHONPATH"] == "/app"
