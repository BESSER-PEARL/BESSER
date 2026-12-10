"""Shared helper: run a client against a freshly generated backend."""
import json
import subprocess
import sys
import textwrap

import pytest

from besser.generators.backend import BackendGenerator

_PREAMBLE = textwrap.dedent("""
    import json
    import logging
    import main_api
    from fastapi.testclient import TestClient

    class _Records(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(f"{record.levelname}:{record.name}:{record.getMessage()}")

    log = _Records()
    logging.getLogger().addHandler(log)
    client = TestClient(main_api.app, raise_server_exceptions=False)
""")


@pytest.fixture
def run_generated_backend(tmp_path):
    """Generate the backend of ``model`` and run ``script`` against it in a fresh process.

    The script has ``client`` (a TestClient of the generated app) and ``log``
    (``log.lines``: every log record as ``LEVEL:logger:message``), and prints
    one JSON document as its last line, which is returned. The generated files
    are in ``tmp_path``.
    """
    def run(model, script: str, **generator_options):
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        BackendGenerator(model=model, output_dir=str(tmp_path), **generator_options).generate()
        result = subprocess.run([sys.executable, "-c", _PREAMBLE + textwrap.dedent(script)], cwd=str(tmp_path),
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout.strip().splitlines()[-1])

    return run


@pytest.fixture
def marketplace_user_model():
    """The User and Listing of campaign runs b06-a4 / b16-a4 (an app with login): User stores a
    ``passwordHash``, a Listing has one owner, and an Admin is a User."""
    from besser.BUML.metamodel.structural import (
        BinaryAssociation, Class, DateTimeType, DomainModel, Generalization, Multiplicity, Property, StringType,
    )

    user = Class(name="User", attributes={
        Property(name="id", type=StringType), Property(name="username", type=StringType),
        Property(name="email", type=StringType), Property(name="passwordHash", type=StringType),
        Property(name="displayName", type=StringType, is_optional=True),
        Property(name="createdAt", type=DateTimeType),
        Property(name="lastLoginAt", type=DateTimeType, is_optional=True),
    })
    admin = Class(name="Admin", attributes={Property(name="level", type=StringType)})
    listing = Class(name="Listing", attributes={
        Property(name="id", type=StringType), Property(name="title", type=StringType)})
    owner = BinaryAssociation(name="owner", ends={
        Property(name="listings", type=listing, multiplicity=Multiplicity(0, "*")),
        Property(name="owner", type=user, multiplicity=Multiplicity(1, 1), is_composite=True)})
    return DomainModel(name="Marketplace", types={user, admin, listing}, associations={owner},
                       generalizations={Generalization(general=user, specific=admin)})
