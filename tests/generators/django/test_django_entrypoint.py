"""The start script of the containerized project, run by ``sh`` with stand-ins for ``python`` and ``pg_isready``."""
import os
import subprocess

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.django import DjangoGenerator

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")


def _started(tmp_path, failing):
    """The exit code of the script and the ``manage.py`` commands it ran, when the command ``failing`` fails."""
    model = DomainModel("Shop", types={Class("Item", attributes={Property("title", StringType)})})
    generator = DjangoGenerator(model, project_name="site", app_name="shop", containerization=True,
                                output_dir=str(tmp_path))
    generator.create_file_from_template("entrypoint.sh.j2", "entrypoint.sh")
    [script] = tmp_path.rglob("entrypoint.sh")
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, body in {"pg_isready": "", "python": f'echo "$2" >> "{tmp_path}/ran"\n[ "$2" != "{failing}" ]\n'}.items():
        (commands / name).write_text(f"#!/bin/sh\n{body}")
        (commands / name).chmod(0o755)
    done = subprocess.run(["sh", str(script)], env={**os.environ, "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}"},
                          capture_output=True, text=True, timeout=30)
    return done.returncode, (tmp_path / "ran").read_text().split()


@pytest.mark.parametrize("failing", ["makemigrations", "migrate"])
def test_the_app_is_not_served_without_its_migrations(tmp_path, failing):
    """A project generated again gets a required column. Without a terminal ``makemigrations`` cannot ask for its
    value and fails; the script went on and served pages that failed with "no such column"."""
    code, ran = _started(tmp_path, failing)
    assert code != 0
    assert ran[-1] == failing


def test_the_app_starts_again_when_the_superuser_exists(tmp_path):
    code, ran = _started(tmp_path, "createsuperuser")
    assert (code, ran) == (0, ["makemigrations", "migrate", "createsuperuser", "runserver"])
