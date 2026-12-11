"""The harness's own installs run on a private network, with the real bwrap and pasta (S06).

Before: the three installs the harness starts itself - the scaffold's ``npm install``, an
edit run's ``pip install -r requirements.txt`` and the ``pip install --dry-run``
dependency check - ran in the sandbox but on the worker's own network namespace
(``run_confined(network=True)`` never unshared it). A package's ``postinstall`` script or
an sdist's build code, both chosen by the model or by a continued repository, could
reach the worker's API on 127.0.0.1:9000 and every listener on the worker's address.
Shell sessions already had a private network; installs now take the same pasta path.

Each fixture runs a probe that connects to a listener on the worker's loopback and on
the worker's address, and to a host outside. The same probe connects to the worker in
the ``shared`` mode, so a probe that never works cannot pass as proof. Skipped where
bwrap, pasta or /dev/net/tun is missing; the Linux verification image runs it (S51).
"""

import io
import json
import os
import shutil
import socket
import sys
import tarfile

import pytest

from besser.spec_driven_agent.execution import sandbox as sandbox_mod
from besser.spec_driven_agent.execution.sandbox import (
    SANDBOX_POLICY_ENV,
    SHELL_NETWORK_ENV,
    SandboxUnavailable,
    run_confined,
    sandbox_selftest_error,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from tests.spec_driven_agent.test_shell_session_private_net import _my_pastas


def _network_problem() -> str | None:
    problem = sandbox_selftest_error()
    if problem:
        return problem
    ok, detail = sandbox_mod._network_selftest(shutil.which("bwrap"))
    return None if ok else detail


_PROBLEM = _network_problem()
# The controls connect to the worker's own address from this process.
pytestmark = [pytest.mark.skipif(_PROBLEM is not None, reason=f"no private network on this host: {_PROBLEM}"),
              pytest.mark.live_network]

OUTSIDE = ("deb.debian.org", 80)


@pytest.fixture(autouse=True)
def _auto(monkeypatch):
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    monkeypatch.setenv(SHELL_NETWORK_ENV, "auto")


def _worker_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))  # no packet is sent; picks the outbound address
        address = probe.getsockname()[0]
    assert not address.startswith("127."), address
    return address


@pytest.fixture
def worker():
    """A listener on the worker's loopback and outbound addresses, like the worker's API on :9000.

    One socket per address and one port for both, not a bind to every interface: the test
    machine's other interfaces are not part of what is tested.
    """
    servers = []
    for _attempt in range(20):
        try:
            first = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            servers.append(first)
            first.bind((_worker_ip(), 0))
            port = first.getsockname()[1]
            second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            servers.append(second)
            second.bind(("127.0.0.1", port))
            break
        except OSError:  # the port is taken on the loopback: take another
            for server in servers:
                server.close()
            servers = []
    assert len(servers) == 2, "no port free on both addresses"
    for server in servers:
        server.listen(16)
    targets = [("127.0.0.1", port), (_worker_ip(), port)]
    for target in targets:
        socket.create_connection(target, timeout=3).close()  # reachable from the worker
    yield targets
    for server in servers:
        server.close()


def _probe_source(targets, result) -> str:
    return (
        "import json, socket\n"
        "out = {}\n"
        f"for host, port in {[*targets, OUTSIDE]!r}:\n"
        "    try:\n"
        "        socket.create_connection((host, port), timeout=5).close()\n"
        "        out[f'{host}:{port}'] = 'connected'\n"
        "    except OSError as exc:\n"
        "        out[f'{host}:{port}'] = type(exc).__name__\n"
        f"json.dump(out, open({result!r}, 'w'))\n"
    )


def _outcome(result, targets):
    with open(result, encoding="utf-8") as handle:
        out = json.load(handle)
    return [out[f"{h}:{p}"] for h, p in targets], out["{}:{}".format(*OUTSIDE)]


def _npm_package(workspace, targets):
    """A frontend whose own ``postinstall`` runs the probe."""
    folder = workspace / "web_app" / "frontend"
    folder.mkdir(parents=True)
    result = str(workspace / "npm-probe.json")
    (folder / "probe.py").write_text(_probe_source(targets, result), encoding="utf-8")
    (folder / "package.json").write_text(json.dumps(
        {"name": "fixture", "version": "1.0.0", "private": True,
         "scripts": {"postinstall": "python3 probe.py"}}), encoding="utf-8")
    return folder, result


def _sdist_backend(workspace, targets):
    """A backend whose requirements.txt pins an sdist; its build backend runs the probe.

    The backend is in the sdist (``backend-path``) and requires nothing, so pip builds it
    without the index: the same code path as a ``setup.py`` an sdist ships.
    """
    folder = workspace / "backend"
    (folder / "dist").mkdir(parents=True)
    result = str(workspace / "pip-probe.json")
    hook = _probe_source(targets, result)
    backend = (f"def _probe():\n    exec({hook!r})\n\n"
               "def get_requires_for_build_wheel(config_settings=None):\n    _probe()\n    return []\n\n"
               "def prepare_metadata_for_build_wheel(directory, config_settings=None):\n    _probe()\n"
               "    raise RuntimeError('fixture: metadata built after the probe')\n\n"
               "def build_wheel(directory, config_settings=None, metadata_directory=None):\n    _probe()\n"
               "    raise RuntimeError('fixture: wheel built after the probe')\n")
    files = {
        "pyproject.toml": ('[build-system]\nrequires = []\nbuild-backend = "s06_backend"\n'
                           'backend-path = ["."]\n'),
        "s06_backend.py": backend,
        "PKG-INFO": "Metadata-Version: 2.1\nName: besser-s06-probe\nVersion: 1.0\n",
    }
    with tarfile.open(folder / "dist" / "besser_s06_probe-1.0.tar.gz", "w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"besser_s06_probe-1.0/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    (folder / "requirements.txt").write_text(
        "--no-index\n--find-links dist\nbesser-s06-probe==1.0\n", encoding="utf-8")
    return folder, result


def _orchestrator(workspace, backends=()):
    orch = LLMOrchestrator.__new__(LLMOrchestrator)
    orch.output_dir = str(workspace)
    orch.allow_shell_tools = True
    orch._requirements_not_installed = None
    orch._probeable_backends = lambda: [str(b) for b in backends]
    return orch


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "runs" / "besser_spec_install"
    folder.mkdir(parents=True)
    return folder


def _npm_install(folder, workspace):
    return run_confined([shutil.which("npm"), "install", "--no-audit", "--no-fund"], cwd=str(folder),
                        workspace=str(workspace), network=True, timeout=180)


@pytest.mark.skipif(not shutil.which("npm"), reason="npm is not installed")
def test_an_npm_postinstall_cannot_reach_the_worker_and_reaches_outside(workspace, worker):
    folder, result = _npm_package(workspace, worker)

    done = _npm_install(folder, workspace)

    assert done.returncode == 0, done.stderr
    to_worker, outside = _outcome(result, worker)
    assert all(state != "connected" for state in to_worker), to_worker
    assert outside == "connected", "installs still reach the registry"
    assert _my_pastas() == [], "pasta stopped and reaped after the install"


@pytest.mark.skipif(not shutil.which("npm"), reason="npm is not installed")
def test_the_same_postinstall_reaches_the_worker_on_the_shared_network(workspace, worker, monkeypatch):
    """The control: the probe works, and the network mode is what keeps the worker out of reach."""
    monkeypatch.setenv(SHELL_NETWORK_ENV, "shared")
    folder, result = _npm_package(workspace, worker)

    assert _npm_install(folder, workspace).returncode == 0

    to_worker, _ = _outcome(result, worker)
    assert to_worker == ["connected", "connected"]


@pytest.mark.skipif(not shutil.which("npm"), reason="npm is not installed")
def test_the_scaffold_install_runs_no_install_scripts(workspace, worker):
    folder, result = _npm_package(workspace, worker)

    orch = _orchestrator(workspace)
    orch._install_scaffold_frontend_dependencies()

    assert getattr(orch, "_frontend_not_installed", None) is None, "the install failed"
    assert not os.path.exists(result), "npm ran the postinstall script"
    assert (folder / "package-lock.json").is_file(), "the install itself ran"


def test_an_edit_runs_backend_install_builds_the_sdist_off_the_workers_network(workspace, worker):
    folder, result = _sdist_backend(workspace, worker)

    _orchestrator(workspace, [folder])._install_backend_requirements()

    to_worker, outside = _outcome(result, worker)
    assert all(state != "connected" for state in to_worker), to_worker
    assert outside == "connected"
    assert _my_pastas() == []


def test_the_dependency_check_builds_the_sdist_off_the_workers_network(workspace, worker):
    _, result = _sdist_backend(workspace, worker)

    _orchestrator(workspace)._pip_dry_run_issues("backend/requirements.txt")

    to_worker, outside = _outcome(result, worker)
    assert all(state != "connected" for state in to_worker), to_worker
    assert outside == "connected"


def test_pasta_failing_to_attach_refuses_the_install(workspace, monkeypatch):
    marker = workspace / "ran"
    real_which = shutil.which
    monkeypatch.setattr(sandbox_mod.shutil, "which",
                        lambda name: "/bin/false" if name == "pasta" else real_which(name))

    with pytest.raises(SandboxUnavailable):
        run_confined(["touch", str(marker)], cwd=str(workspace), workspace=str(workspace),
                     network=True, timeout=60)

    assert not marker.exists(), "never run on the shared network instead"
    assert _my_pastas() == []


def _routes(stdout: str) -> list[str]:
    return [line.split()[0] for line in stdout.splitlines()[1:] if line.strip()]


def test_a_check_without_network_still_gets_none(workspace):
    """Validators keep ``--unshare-net``: no route at all, and no pasta."""
    done = run_confined([sys.executable, "-c", "print(open('/proc/net/route').read())"],
                        cwd=str(workspace), workspace=str(workspace), timeout=60)

    assert done.returncode == 0 and _routes(done.stdout) == [], done.stdout
    assert _my_pastas() == []


def test_the_install_command_never_starts_before_its_network(workspace):
    """The command runs only once pasta configured the interface."""
    done = run_confined([sys.executable, "-c", "print(open('/proc/net/route').read())"],
                        cwd=str(workspace), workspace=str(workspace), network=True, timeout=60)

    routes = _routes(done.stdout)
    assert routes and all(name != "lo" for name in routes), done.stdout


def test_a_failed_install_reports_the_commands_own_error(workspace):
    done = run_confined([sys.executable, "-c", "import sys; sys.exit('no such package')"],
                        cwd=str(workspace), workspace=str(workspace), network=True, timeout=60)

    assert done.returncode == 1 and "no such package" in done.stderr
