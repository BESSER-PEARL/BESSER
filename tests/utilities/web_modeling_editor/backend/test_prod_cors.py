"""docker-compose.prod.yml: both backend containers grant CORS credentials to
the editor origin only.

Before this, neither ``besser-wme-backend`` nor ``besser-wme-smartgen`` set
``CORS_ORIGINS``, so unless the host's ``.env`` did, production fell back to
``DEFAULT_CORS_ORIGINS``: six localhost origins besides the editor, all with
``allow_credentials=True``.

The allow-list is built by ``backend.py`` at import time, so each value is
checked in a fresh interpreter that imports the real app with that
``CORS_ORIGINS`` and sends a preflight through it.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

_REPO = Path(__file__).resolve().parents[4]
_COMPOSE = _REPO / "docker-compose.prod.yml"
_SERVICES = ["besser-wme-backend", "besser-wme-smartgen"]
_EDITOR = "https://editor.besser-pearl.org"
_DEV = "http://localhost:5173"

# Compose interpolation: ${VAR}, ${VAR:-default}, ${VAR-default}.
_VAR = re.compile(r"\$\{(\w+)(?::?-([^}]*))?\}")

_PREFLIGHT = """
import asyncio, json, sys
import httpx
from besser.utilities.web_modeling_editor.backend.backend import app

async def grant(origin):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        r = await c.options("/besser_api/", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST"})
        return r.headers.get("access-control-allow-origin")

print(json.dumps({o: asyncio.run(grant(o)) for o in sys.argv[1:]}))
"""


def _env(service: dict) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(item.split("=", 1) for item in env if "=" in item)


def _unoverridden(value: str | None) -> str | None:
    """The value compose gives with nothing set in the shell or ``.env``."""
    if value is None:
        return None
    return _VAR.sub(lambda m: m.group(2) or "", value)


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))


_grants_cache: dict[str | None, dict[str, str | None]] = {}


def _grants(cors_origins: str | None) -> dict[str, str | None]:
    if cors_origins not in _grants_cache:
        env = {k: v for k, v in os.environ.items() if k != "CORS_ORIGINS"}
        if cors_origins is not None:
            env["CORS_ORIGINS"] = cors_origins
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_REPO), env.get("PYTHONPATH")]))
        out = subprocess.run(
            [sys.executable, "-c", _PREFLIGHT, _DEV, _EDITOR],
            cwd=_REPO, env=env, capture_output=True, text=True, timeout=120, check=True,
        )
        _grants_cache[cors_origins] = json.loads(out.stdout.strip().splitlines()[-1])
    return _grants_cache[cors_origins]


@pytest.mark.parametrize("service", _SERVICES)
def test_prod_compose_grants_cors_to_the_editor_only(compose, service):
    value = _unoverridden(_env(compose["services"][service]).get("CORS_ORIGINS"))
    grants = _grants(value)
    assert grants[_EDITOR] == _EDITOR, f"{service}: {grants}"
    assert grants[_DEV] is None, f"{service} grants {_DEV} (CORS_ORIGINS={value!r})"


@pytest.mark.parametrize("service", _SERVICES)
def test_prod_cors_origin_stays_overridable(compose, service):
    # The editor origin is the deployment's public URL: an operator sets it in .env.
    raw = _env(compose["services"][service]).get("CORS_ORIGINS", "")
    assert raw.startswith("${CORS_ORIGINS:-"), raw
