"""docker-compose.prod.yml: the Spec-Driven worker has container ceilings and
its run store does not share the run workspaces' volume.

Before this, ``besser-wme-smartgen`` (the one container running LLM-authored
code for every user) had no ``mem_limit`` / ``pids_limit`` / ``cpus`` while the
agent simulator had all three, and ``BESSER_LLM_RUN_STORE_PATH`` pointed into
``/workspace/runs``: a run that filled its workspace stopped
``SqliteRunEventStore.append`` for every run.
"""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

_COMPOSE = Path(__file__).resolve().parents[4] / "docker-compose.prod.yml"
_WORKER = "besser-wme-smartgen"


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))


def _env(service: dict) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(item.split("=", 1) for item in env if "=" in item)


def _mounts(service: dict) -> list[tuple[str, str]]:
    """``(source, target)`` of each short-syntax volume entry."""
    mounts = []
    for entry in service.get("volumes") or []:
        source, _, rest = entry.partition(":")
        mounts.append((source, rest.split(":", 1)[0]))
    return mounts


def _volume_holding(service: dict, path: str) -> tuple[str, str] | None:
    """The mount whose target is the deepest ancestor of ``path``."""
    holding = [(s, t) for s, t in _mounts(service)
               if path == t or path.startswith(t.rstrip("/") + "/")]
    return max(holding, key=lambda m: len(m[1]), default=None)


@pytest.mark.parametrize("key", ["mem_limit", "pids_limit", "cpus"])
def test_the_worker_has_container_ceilings_overridable_from_env(compose, key):
    value = str(compose["services"][_WORKER].get(key, ""))
    assert value, f"{_WORKER} has no {key}"
    # Sized for a host we cannot see: the operator overrides from ./.env.
    assert value.startswith("${SMARTGEN_") and ":-" in value, value


def test_the_run_store_is_on_a_declared_volume_of_its_own(compose):
    worker = compose["services"][_WORKER]
    env = _env(worker)
    store = env["BESSER_LLM_RUN_STORE_PATH"]
    runs = env["BESSER_LLM_RUN_WORKSPACE_ROOT"]

    store_mount = _volume_holding(worker, store)
    runs_mount = _volume_holding(worker, runs)
    assert store_mount is not None, f"{store} is on the container's own layer"
    assert runs_mount is not None
    assert store_mount[0] != runs_mount[0], "the run store shares the run workspaces' volume"
    assert not store.startswith(runs.rstrip("/") + "/")
    assert store_mount[0] in (compose.get("volumes") or {}), "the store's volume is not declared"


def test_the_backend_does_not_mount_the_run_store(compose):
    # The store belongs to the worker alone; the backend sets no store path.
    worker = compose["services"][_WORKER]
    backend = compose["services"]["besser-wme-backend"]
    store_volume = _volume_holding(worker, _env(worker)["BESSER_LLM_RUN_STORE_PATH"])[0]
    assert store_volume not in [s for s, _ in _mounts(backend)]
    assert "BESSER_LLM_RUN_STORE_PATH" not in _env(backend)
