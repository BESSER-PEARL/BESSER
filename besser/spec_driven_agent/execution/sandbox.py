"""Namespace sandbox for the model-authored shell (``run_command``).

Two confinement holes in an unsandboxed shared worker:

* the cwd lock constrains tool *arguments* (``path``, ``working_dir``), not
  the command string, so ``cd /workspace/runs/<other_run>`` could read and
  write a concurrent user's run;
* the worker is root in a single shared PID namespace, so ``/proc/1/environ``
  exposes the container's own tokens past the ``_safe_subprocess_env`` scrub.

Both close with the same measure: run the command in a mount namespace where
only this run's directory is bound, and a PID namespace where PID 1 is the
sandbox's own init. Per-run containers would be the stronger isolation.

bubblewrap over nsjail: ``bubblewrap`` is one package in Debian main, whereas
nsjail has to be built from source (protobuf, libnl, bison, flex), growing the
image. Both provide the namespaces.

Bubblewrap needs an unprivileged user namespace, and Docker's default seccomp
profile gates ``unshare`` / ``mount`` / ``pivot_root`` on CAP_SYS_ADMIN — so the
worker runs with ``seccomp=unconfined`` (plus ``apparmor=unconfined``, since the
docker-default AppArmor profile carries ``deny mount``). Neither grants a
capability. See ``docker-compose.prod.yml``.

Fail closed: when the sandbox is mandatory and cannot start, ``run_command``
refuses. It never falls back to an unconfined shell. Phase 3 validators that
execute generated code go through :func:`run_confined` under the same policy,
with the network unshared: a check that cannot be confined is skipped.

A shell session's network (:data:`SHELL_NETWORK_ENV`): with ``pasta`` (passt)
and ``/dev/net/tun`` it gets a network namespace of its own with outbound NAT
and no forwarding in either direction, so its ``localhost`` is private and the
worker's own listeners and other runs' servers are out of reach. Otherwise it
shares the worker's namespace. The installs the harness runs itself
(:func:`run_confined` with ``network=True``) follow the same setting.

Callers that confine more than one run directory (the lab) add mount rules with
:class:`SandboxMounts`: read-write binds in place of the workspace, read-only
binds and masked (empty tmpfs) paths. A long-lived sandbox is forked through
:func:`spawn_long_lived`.
"""

import errno
import ipaddress
import json
import logging
import os
import queue
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TypeVar

from besser.spec_driven_agent.execution.process import (
    _safe_subprocess_env,
    apply_child_limits,
    run_bounded,
)
from besser.spec_driven_agent.settings import AgentSettings

logger = logging.getLogger(__name__)


# auto (default): sandbox mandatory wherever the platform can provide one.
# off: explicit operator opt-out, for a Linux host whose kernel forbids
# unprivileged user namespaces. Never set this on a multi-tenant host.
SANDBOX_POLICY_ENV = AgentSettings.model_fields["llm_shell_sandbox"].validation_alias

# Mounted fresh rather than bound: a private /proc (so --unshare-pid actually
# hides the host PID 1) and a private /dev, plus scratch space nothing outside
# the sandbox should see.
# /dev/shm is listed because bwrap's --dev builds a minimal device tree that
# does not include it, and POSIX shared memory (multiprocessing, some npm and
# browser toolchains) fails without it.
_TMPFS_PATHS = ("/tmp", "/run", "/var/tmp", "/dev/shm")

# Top-level entries the mount plan never binds from the outside.
_VIRTUAL_TOPLEVEL = frozenset({"/proc", "/dev", "/tmp", "/run"})

# Every user's run telemetry. It lives under /app, which is otherwise bound
# read-only, so an empty tmpfs is mounted over it. Same default as telemetry.py.
_TELEMETRY_DIR_ENV = "BESSER_TELEMETRY_DIR"
_TELEMETRY_DIR_DEFAULT = "/app/telemetry"
# Same for the incident log: it names other runs, and a run id fetches output.
_INCIDENT_DIR_ENV = "BESSER_INCIDENT_LOG_DIR"
_INCIDENT_DIR_DEFAULT = "/app/incidents"
# And the durable run store's directory: it holds every run's events. Under
# the run workspaces' root it is hidden with them; docker-compose.prod.yml puts
# it on a volume of its own. Same variable as BackendSettings.llm_run_store_path.
_RUN_STORE_PATH_ENV = "BESSER_LLM_RUN_STORE_PATH"

_SANDBOX_TIMEOUT = 30

# The pid numbers one sandbox may use (S20, A1): a fork past them fails with
# EAGAIN in that sandbox only, whereas the container's pids_limit is shared by
# every run and the worker. The sandbox's root is the worker's root, which the
# kernel exempts from RLIMIT_NPROC, so the bound is the pid_max of the
# sandbox's own PID namespace. It counts processes and threads: at most 1023 at
# once, 723 once the namespace's pid numbers have wrapped (the kernel then
# skips the first 300).
SANDBOX_PID_MAX = 1024
# pid_max is per PID namespace from Linux 6.14. On an older kernel the same
# write would set the host's pid_max, so it is never attempted there.
_NAMESPACE_PID_MAX_KERNEL = (6, 14)
_SET_PID_MAX = f"mount -t proc proc /proc && echo {SANDBOX_PID_MAX} > /proc/sys/kernel/pid_max"
# NS_GET_USERNS (<linux/nsfs.h>): an fd of the user namespace that owns a namespace.
_NS_GET_USERNS = 0xB701
# How often a sandbox's uid_map is read while bwrap has not written it yet (a write
# that follows the pid report within a scheduling slice).
_UID_MAP_POLL_SECONDS = 0.001

# auto (default): private when the network selftest passes, else shared with
# one warning. private: unavailable -> commands refused. shared: the worker's
# own namespace.
SHELL_NETWORK_ENV = AgentSettings.model_fields["llm_shell_network"].validation_alias
# pasta answers DNS sent here and forwards it to the container's nameserver,
# which the sandbox cannot reach when it is a loopback address (Docker's
# embedded 127.0.0.11).
_DNS_FORWARD_ADDR = "169.254.1.53"
_RESOLV_CONF = "/etc/resolv.conf"
_TUN_DEVICE = "/dev/net/tun"
# How long a sandbox waits for pasta to configure its interface.
NETWORK_WAIT_SECONDS = 2.0

# True once an interface other than lo has a route: pasta finished
# --config-net. /proc, not /sys: the sandbox's /sys is the container's.
# Needs `time` imported by the including source.
NETWORK_WAIT_SOURCE = r'''
def wait_for_network(seconds):
    deadline = time.monotonic() + seconds
    while True:
        for path, col in (("/proc/net/route", 0), ("/proc/net/ipv6_route", -1)):
            try:
                with open(path) as handle:
                    if any(line.split()[col] not in ("lo", "Iface")
                           for line in handle if line.strip()):
                        return True
            except OSError:
                pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
'''

# Runs inside a sandbox on a private network: waits for pasta's interface, then
# execs the command; without one it never starts the command.
_NO_NETWORK_EXIT = 125
_NO_NETWORK_MARKER = "sandbox: the private network did not come up"
_NETWORK_THEN_EXEC = ("import os, sys, time\n" + NETWORK_WAIT_SOURCE +
                      "if not wait_for_network(float(sys.argv[1])):\n"
                      f"    sys.stderr.write({_NO_NETWORK_MARKER!r} + '\\n')\n"
                      f"    sys.exit({_NO_NETWORK_EXIT})\n"
                      "os.execvp(sys.argv[2], sys.argv[2:])\n")

_selftest_result: tuple[bool, str] | None = None
_network_selftest_result: tuple[bool, str] | None = None
_unconfined_warned = False
_shared_network_warned = False
_no_pid_ceiling_warned = False


class SandboxUnavailable(RuntimeError):
    """The sandbox could not be prepared. The command must NOT be run.

    ``str()`` is model-safe: it reaches findings and tool results the model
    reads. The cause, including the operator override, is ``detail`` and is
    logged here once; the model tried to set the override when it saw it.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("the shell sandbox is unavailable on this server")
        self.detail = detail
        logger.error("Shell sandbox unavailable: %s", detail)


@dataclass(frozen=True)
class SandboxMounts:
    """Mount rules added to a sandbox's plan; ``SandboxMounts()`` changes nothing.

    Mounted in this order: ``masked``, then ``writable``, then ``read_only``.
    A masked path may be an ancestor of a bind (it hides the bind's siblings);
    a masked or read-only path inside a read-write one, or a masked path
    inside a read-only one, raises ``ValueError``.
    """

    # Replaces the workspace as the read-write binds; () binds none.
    writable: tuple[str, ...] | None = None
    # --ro-bind p p, after the read-write binds.
    read_only: tuple[str, ...] = ()
    # --tmpfs p for each existing directory, unless a hidden top level already
    # hides it and no bind lies under it.
    masked: tuple[str, ...] = ()


@dataclass(frozen=True)
class SandboxedCommand:
    """How to hand one model-authored command to :func:`subprocess.run`."""

    argv: "list[str] | str"
    use_shell: bool
    mode: str  # "bwrap" | "unconfined-platform" | "unconfined-override"
    # bwrap unshares the network; the caller attaches pasta (shell sessions,
    # run_confined's installs).
    private_network: bool = False

    @property
    def sandboxed(self) -> bool:
        return self.mode == "bwrap"

    def startup_error(self, returncode: int, stderr: str) -> str | None:
        """The sandbox's own failure to start, as opposed to the command's.

        bwrap reports setup failures as a ``bwrap: ...`` line and exits
        non-zero without ever running the command. Reported as a sandbox
        error so the model is not sent chasing a compile error that never
        happened.
        """
        if not self.sandboxed or returncode == 0:
            return None
        first = (stderr or "").strip().splitlines()[:1]
        if first and first[0].startswith("bwrap: "):
            return first[0]
        return None


def _policy() -> str:
    raw = (AgentSettings().llm_shell_sandbox or "auto").strip().lower()
    if raw not in {"auto", "off"}:
        logger.warning(
            "%s=%r is not a known policy; using 'auto'", SANDBOX_POLICY_ENV, raw,
        )
        return "auto"
    return raw


def sandbox_supported_platform() -> bool:
    """True where a namespace sandbox is available in principle."""
    return sys.platform.startswith("linux")


def _warn_unconfined(reason: str) -> None:
    global _unconfined_warned
    if _unconfined_warned:
        return
    _unconfined_warned = True
    logger.warning(
        "Model-authored shell commands are running UNSANDBOXED: %s. Sibling "
        "run workspaces and /proc/1 are in view of every command.", reason,
    )


def _within(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def _top_level(path: str) -> str:
    """``/workspace/runs/x`` -> ``/workspace``; the entry we must not bind."""
    parts = os.path.realpath(path).lstrip("/").split("/", 1)
    return "/" + parts[0]


def sandbox_home(workspace: str) -> str:
    """The run's own writable ``$HOME``, beside its workspace.

    /usr/local and /root stay read-only: shared between runs, a ``pip
    install`` in one run would land in every later run and in the worker
    itself. pip falls back to a user install under this ``$HOME``, and the
    npm / cargo caches follow it. Outside the workspace so it is never
    packaged, pushed or snapshotted; the ``besser_llm_`` prefix it inherits
    puts it under the run-root cleanup.
    """
    return workspace.rstrip("/\\") + ".sandbox-home"


def _check_mount_order(writable: Sequence[str], read_only: Sequence[str],
                       masked: Sequence[str]) -> None:
    """Refuse a rule a later mount would undo.

    Read-write binds come after the masks and read-only binds after both, so
    a mask inside either kind of bind would be shown again. A read-only bind
    inside a read-write one is refused too: renaming an ancestor directory
    (allowed for anything but the mount point itself) moves it out of the way.
    """
    writable = [os.path.realpath(path) for path in writable]
    for path in masked:
        for outer, kind in [*((p, "read-write") for p in writable),
                            *((p, "read-only") for p in read_only)]:
            if _within(path, outer):
                raise ValueError(f"masked path {path} is inside the {kind} path {outer}")
    for path in read_only:
        for outer in writable:
            if _within(path, outer):
                raise ValueError(f"read-only path {path} is inside the read-write path {outer}")


def _mount_args(workspace: str, writable: "Sequence[str] | None" = None,
                read_only: Sequence[str] = (), masked: Sequence[str] = ()) -> list[str]:
    """Bind the container filesystem minus this run's siblings.

    Everything the toolchain needs stays visible, read-only — a compile check,
    ``pip show`` and the app's own test suite must keep working — but the
    top-level directory the run workspaces live under is left out entirely.
    ``writable`` (default: the workspace) is bound back read-write, plus the
    run's :func:`sandbox_home`. ``masked`` paths get an empty tmpfs before the
    read-write binds, ``read_only`` paths are bound after them (see
    :class:`SandboxMounts`).
    """
    writable = [workspace] if writable is None else list(writable)
    hidden = {_top_level(path) for path in (workspace, *writable)}
    home = sandbox_home(workspace)
    read_only = [os.path.realpath(path) for path in read_only]
    masks = [os.path.realpath(path) for path in masked]
    _check_mount_order([*writable, home], read_only, masks)
    args: list[str] = []
    for entry in sorted(os.listdir("/")):
        path = "/" + entry
        if path in _VIRTUAL_TOPLEVEL or path in hidden:
            continue
        if os.path.islink(path):
            # Debian's merged /usr: /bin, /lib, /lib64 are symlinks into /usr.
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    # /proc/sys read-only: the sandbox's root is the worker's root (uid 0), which
    # the kernel lets write any sysctl through a writable /proc, the host-wide ones
    # and the sandbox's own pid_max (SANDBOX_PID_MAX) included. bwrap leaves it
    # writable here (measured, S20). A sysctl shows the reader's own namespaces
    # whichever /proc it is read through.
    args += ["--proc", "/proc", "--ro-bind", "/proc/sys", "/proc/sys", "--dev", "/dev"]
    for path in _TMPFS_PATHS:
        args += ["--tmpfs", path]
    for env_name, default in ((_TELEMETRY_DIR_ENV, _TELEMETRY_DIR_DEFAULT),
                              (_INCIDENT_DIR_ENV, _INCIDENT_DIR_DEFAULT)):
        masked = os.path.realpath((os.environ.get(env_name) or "").strip() or default)
        if os.path.isdir(masked) and not any(_within(masked, h) for h in hidden):
            args += ["--tmpfs", masked]
    binds = [*writable, *read_only]
    for path in masks:
        # Under a hidden top level only as a bind's ancestor: bwrap then creates
        # the bind's target in this tmpfs, which hides everything else there.
        if os.path.isdir(path) and (not any(_within(path, h) for h in hidden)
                                    or any(_within(bind, path) for bind in binds)):
            args += ["--tmpfs", path]
    store = (os.environ.get(_RUN_STORE_PATH_ENV) or "").strip()
    if store:
        store_dir = os.path.dirname(os.path.realpath(store))
        if os.path.isdir(store_dir) and not any(_within(store_dir, h) for h in hidden):
            args += ["--tmpfs", store_dir]
    args += ["--bind", home, home, "--setenv", "HOME", home]
    # rustup finds its toolchains under $HOME/.rustup; keep the image's
    # (read-only) now that $HOME moved.
    rustup = os.environ.get("RUSTUP_HOME") or os.path.join(
        os.path.expanduser("~"), ".rustup")
    if os.path.isdir(rustup) and not any(_within(rustup, h) for h in hidden):
        args += ["--setenv", "RUSTUP_HOME", rustup]
    for path in writable:
        args += ["--bind", path, path]
    for path in read_only:
        args += ["--ro-bind", path, path]
    return args


def _runs_as_root() -> bool:
    """Whether this process is root (always true where there are no user ids, which has no sandbox anyway)."""
    return not hasattr(os, "geteuid") or os.geteuid() == 0


def _isolation_args(network: bool = True, *, private: bool = False) -> list[str]:
    """``private``: pasta will attach a private network to this sandbox."""
    return [
        # Validators get no network: generated code must not reach the
        # worker's neighbours or the internet while it is being checked.
        # A private shell session or install unshares it too, then pasta attaches.
        *([] if network else ["--unshare-net"]),
        # A user namespace is what buys the rest without any capability.
        "--unshare-user",
        # The point of the exercise: PID 1 becomes bwrap's own init, so
        # /proc/1/environ is the sandbox's scrubbed environment.
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
        # The 120s timeout kills bwrap; this takes the whole PID namespace
        # with it instead of orphaning the command's children.
        "--die-with-parent",
        "--new-session",
        # An unprivileged caller's bwrap makes two nested user namespaces (root in the first to mount
        # /dev, back to the caller's uid in the second) and leaves the network namespace owned by the
        # first, which pasta, joining the second, cannot enter. Mapping the caller to root inside keeps
        # it to one. It is root only inside the sandbox: outside it is still the unprivileged caller.
        *(["--uid", "0", "--gid", "0"] if private and not _runs_as_root() else []),
    ]


def _selftest(bwrap: str) -> tuple[bool, str]:
    """Can this kernel / container actually give us the namespaces?

    Cached: the answer cannot change inside one worker process, and every
    run_command would otherwise pay for it.
    """
    global _selftest_result
    if _selftest_result is not None:
        return _selftest_result
    probe = [
        bwrap, *_isolation_args(),
        "--ro-bind", "/", "/", "--proc", "/proc", "--", "/bin/true",
    ]
    try:
        result = subprocess.run(
            probe, capture_output=True, text=True, timeout=_SANDBOX_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _selftest_result = (False, f"bwrap could not be executed: {exc}")
        return _selftest_result
    if result.returncode == 0:
        _selftest_result = (True, "")
    else:
        detail = (result.stderr or "").strip().splitlines()[-1:] or ["no output"]
        _selftest_result = (False, detail[0])
    return _selftest_result


def sandbox_selftest_error() -> str | None:
    """``None`` when a sandbox can be started here, else why it cannot.

    Operator check after a deploy::

        docker exec besser-wme-smartgen python -c \\
          "from besser.spec_driven_agent.execution.sandbox import sandbox_selftest_error as e; print(e() or 'sandbox OK')"
    """
    if not sandbox_supported_platform():
        return f"no namespace sandbox on {sys.platform}"
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return "bubblewrap (bwrap) is not installed"
    ok, detail = _selftest(bwrap)
    return None if ok else detail


def _network_mode() -> str:
    raw = (AgentSettings().llm_shell_network or "auto").strip().lower()
    if raw not in {"auto", "private", "shared"}:
        logger.warning("%s=%r is not a known mode; using 'auto'", SHELL_NETWORK_ENV, raw)
        return "auto"
    return raw


def _container_nameserver() -> str | None:
    try:
        with open(_RESOLV_CONF, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "nameserver":
                    return parts[1]
    except OSError:
        pass
    return None


def _loopback_nameserver() -> str | None:
    """The container's nameserver when the sandbox cannot reach it directly."""
    server = _container_nameserver()
    try:
        loopback = server and ipaddress.ip_address(server.split("%")[0]).is_loopback
    except ValueError:
        return None
    return server if loopback else None


def _sandbox_resolv_conf() -> str:
    """A resolv.conf naming pasta's DNS forwarder, bound over the sandbox's."""
    path = os.path.join(tempfile.gettempdir(), "besser-sandbox-resolv.conf")
    if not os.path.isfile(path):
        fd, tmp = tempfile.mkstemp(prefix="besser-sandbox-resolv-", dir=os.path.dirname(path))
        with os.fdopen(fd, "w") as handle:
            handle.write(f"nameserver {_DNS_FORWARD_ADDR}\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    return path


def _forward_port(port: int) -> str:
    """One TCP port as pasta's option value; a range or a spec is refused."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"not a TCP port to forward: {port!r}")
    return str(port)


def pasta_argv(pasta: str, pid: int, dns_host: str | None = None, *,
               tcp_in: Sequence[tuple[str, int]] = (), tcp_out: Sequence[int] = ()) -> list[str]:
    """pasta for the network namespace of ``pid``: outbound NAT, and only the named ports.

    By default every forwarding option is pinned to ``none``: -t/-u would
    publish sandbox ports on the worker, -T/-U would expose the worker's
    loopback to the sandbox, and without --no-map-gw the gateway address maps
    to the worker. ``tcp_in`` publishes each ``(host address, port)`` (one
    ``-t addr/port`` each, replacing ``-t none``); ``tcp_out`` lets the sandbox
    reach each host loopback port (``-T port``, replacing ``-T none``). UDP
    stays closed both ways.
    """
    inbound = [f"{ipaddress.ip_address(addr)}/{_forward_port(port)}" for addr, port in tcp_in]
    outbound = [_forward_port(port) for port in tcp_out]
    argv = [
        pasta, "-f", "-q", "--config-net",
        # As root, pasta would drop to nobody, which cannot join the userns. An unprivileged caller
        # owns the sandbox's user namespace and joins it as itself (it could not become root first).
        *(["--runas", "0:0"] if _runs_as_root() else []),
        *[arg for spec in inbound or ["none"] for arg in ("-t", spec)],
        "-u", "none",
        *[arg for spec in outbound or ["none"] for arg in ("-T", spec)],
        "-U", "none",
        "--no-map-gw",
    ]
    if dns_host:
        argv += ["--dns-forward", _DNS_FORWARD_ADDR, "--dns-host", dns_host]
    return [*argv, str(pid)]


def start_pasta(pid: int, stderr, *, tcp_in: Sequence[tuple[str, int]] = (),
                tcp_out: Sequence[int] = ()) -> subprocess.Popen:
    """Attach pasta to ``pid``'s network namespace in the foreground; the
    caller waits on it (pasta's daemon mode leaves zombies under PID 1).
    ``tcp_in`` / ``tcp_out``: the ports forwarded, see :func:`pasta_argv`."""
    pasta = shutil.which("pasta")
    if not pasta:
        raise SandboxUnavailable("pasta (passt) is not installed")
    try:
        return subprocess.Popen(
            pasta_argv(pasta, pid, _loopback_nameserver(), tcp_in=tcp_in, tcp_out=tcp_out),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=stderr, env=_safe_subprocess_env(),
            preexec_fn=apply_child_limits,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxUnavailable(f"pasta could not be executed: {exc}") from None


def read_child_pid(fd: int, timeout: float) -> int:
    """The sandbox's pid, from bwrap's ``--info-fd`` JSON."""
    deadline = time.monotonic() + timeout
    buf = b""
    while True:
        try:
            return int(json.loads(buf)["child-pid"])
        except (ValueError, KeyError, TypeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxUnavailable("bwrap did not report its sandbox pid in time")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            raise SandboxUnavailable("bwrap exited before reporting its sandbox pid")
        buf += chunk


# Runs in the sandbox first: wait for pasta's interface, then become the command.
_NETWORK_WAIT_EXEC = ("import os, sys, time\n" + NETWORK_WAIT_SOURCE +
                      "if not wait_for_network(float(sys.argv[1])):\n"
                      "    sys.exit('the sandbox network did not come up')\n"
                      "os.execvp(sys.argv[2], sys.argv[2:])\n")


def network_wait_argv(plan_argv: Sequence[str], command: Sequence[str], info_fd: int) -> list[str]:
    """The bwrap ``plan_argv`` (ending with ``command``) reporting its pid on ``info_fd``, the command run once
    pasta has configured the sandbox's interface (exit with a message after :data:`NETWORK_WAIT_SECONDS`).

    ``sys.executable`` runs the wait inside the sandbox, so it must be visible there.
    """
    head = list(plan_argv[:len(plan_argv) - len(command)])
    return [head[0], "--info-fd", str(info_fd), *head[1:],
            sys.executable, "-I", "-S", "-c", _NETWORK_WAIT_EXEC, str(NETWORK_WAIT_SECONDS), *command]


def _kernel_has_namespace_pid_max() -> bool:
    if not sandbox_supported_platform():
        return False
    numbers = os.uname().release.split("-")[0].split(".")[:2]
    try:
        return tuple(int(n) for n in numbers) >= _NAMESPACE_PID_MAX_KERNEL
    except ValueError:
        return False


def _wait_for_uid_map(pid: int) -> None:
    """Return once sandbox ``pid``'s user namespace has its uid_map.

    bwrap reports the pid on ``--info-fd`` before the sandbox writes its own uid_map.
    A helper that joins the user namespace in between has an unmapped uid, so the
    kernel drops its capabilities at exec (user_namespaces(7)) and ``unshare -m``
    fails with EPERM. A written map of ``pid``'s namespace means the owner of its PID
    namespace is mapped too: a nested user namespace needs a mapped creator. This
    waits for bwrap's one write, bounded like the wait for the pid itself; it retries
    nothing.
    """
    deadline = time.monotonic() + _SANDBOX_TIMEOUT
    while True:
        with open(f"/proc/{pid}/uid_map", encoding="ascii") as handle:
            if handle.read().strip():
                return
        if time.monotonic() >= deadline:
            raise OSError(errno.ETIMEDOUT, "the sandbox did not write its uid_map in time")
        time.sleep(_UID_MAP_POLL_SECONDS)


def _pid_namespace_fds(pid: int) -> tuple[int, int]:
    """Fds of the user namespace that owns sandbox ``pid``'s PID namespace, and of
    that PID namespace, once that user namespace can be joined with its capabilities
    kept (:func:`_wait_for_uid_map`). The caller closes both."""
    import fcntl  # POSIX only; this runs on Linux alone

    pid_ns = os.open(f"/proc/{pid}/ns/pid", os.O_RDONLY | os.O_CLOEXEC)
    try:
        _wait_for_uid_map(pid)
        return fcntl.ioctl(pid_ns, _NS_GET_USERNS), pid_ns
    except OSError:
        os.close(pid_ns)
        raise


def limit_sandbox_processes(pid: int) -> None:
    """Set :data:`SANDBOX_PID_MAX` in the PID namespace of sandbox ``pid`` (bwrap's
    ``--info-fd`` child pid). Callers hold the sandbox's command until this returns.

    The worker created the user namespace that owns the sandbox's PID namespace, so
    it holds every capability there: it joins both, mounts a /proc of its own in a
    private mount namespace and writes pid_max. The sandbox cannot raise it back:
    its /proc/sys is read-only (:func:`_mount_args`).

    That user namespace is found from the PID namespace, not read from ``pid``: for
    a worker that is not root, bwrap sets the sandbox up as uid 0 of the user
    namespace it creates, then moves the command into a nested one that maps the
    worker's uid back, and joining that nested one gives no right over the PID
    namespace (``nsenter: reassociate to namespace 'ns/pid' failed``).

    Raises :class:`SandboxUnavailable` when the write fails. On a kernel without a
    per-namespace pid_max it warns once and returns: the container's pids_limit
    stays the only bound on a run's processes.
    """
    global _no_pid_ceiling_warned
    if not _kernel_has_namespace_pid_max():
        if not _no_pid_ceiling_warned:
            _no_pid_ceiling_warned = True
            logger.warning(
                "Kernel %s has no per-namespace pid_max (Linux 6.14+): a run's processes "
                "are bounded only by the container's pids_limit, which every run shares.",
                os.uname().release)
        return
    nsenter, unshare = shutil.which("nsenter"), shutil.which("unshare")
    if not (nsenter and unshare):
        raise SandboxUnavailable("nsenter and unshare (util-linux) are needed to bound "
                                 "the sandbox's processes")
    try:
        user_ns, pid_ns = _pid_namespace_fds(pid)
    except OSError as exc:
        raise SandboxUnavailable(f"the sandbox's process limit could not be set: {exc}") from None
    try:
        result = subprocess.run(
            [nsenter, f"--user=/proc/self/fd/{user_ns}", f"--pid=/proc/self/fd/{pid_ns}",
             "--preserve-credentials", "--",
             unshare, "-m", "--propagation", "private", "/bin/sh", "-c", _SET_PID_MAX],
            capture_output=True, text=True, timeout=_SANDBOX_TIMEOUT, pass_fds=(user_ns, pid_ns),
            env=_safe_subprocess_env(), preexec_fn=apply_child_limits,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxUnavailable(f"the sandbox's process limit could not be set: {exc}") from None
    finally:
        os.close(user_ns)
        os.close(pid_ns)
    if result.returncode != 0:
        detail = (result.stderr or "").strip().splitlines()[-1:] or [f"exit status {result.returncode}"]
        raise SandboxUnavailable(f"the sandbox's process limit could not be set: {detail[0]}")


def stop_process(proc: "subprocess.Popen | None") -> None:
    """SIGTERM, then SIGKILL; always reaped."""
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Spawning: bwrap's --die-with-parent is a PR_SET_PDEATHSIG, which fires when
# the THREAD that forked it exits. Tools run on a per-turn ThreadPoolExecutor
# and lab requests on request threads, so a sandbox forked there would be
# killed when that thread ends. Every long-lived sandbox (shell sessions,
# preview services) and its pasta is forked from this one thread, which lives
# as long as the worker process.
# --------------------------------------------------------------------------- #
_T = TypeVar("_T")
_spawn_queue: "queue.SimpleQueue" = queue.SimpleQueue()
_spawner: threading.Thread | None = None
_spawner_guard = threading.Lock()


def _spawner_loop() -> None:
    while True:
        factory, future = _spawn_queue.get()
        try:
            future.set_result(factory())
        except BaseException as exc:  # handed to the caller
            future.set_exception(exc)


def spawn_long_lived(factory: Callable[[], _T]) -> _T:
    """Run ``factory`` (which forks the process) on the long-lived spawner thread."""
    global _spawner
    with _spawner_guard:
        if _spawner is None or not _spawner.is_alive():
            _spawner = threading.Thread(target=_spawner_loop, name="besser-shell-spawner",
                                        daemon=True)
            _spawner.start()
    future: Future = Future()
    _spawn_queue.put((factory, future))
    return future.result()


def _network_selftest(bwrap: str) -> tuple[bool, str]:
    """Can a sandbox get a private network here? Cached like :func:`_selftest`."""
    global _network_selftest_result
    if _network_selftest_result is not None:
        return _network_selftest_result
    if not shutil.which("pasta"):
        _network_selftest_result = (False, "pasta (passt) is not installed")
        return _network_selftest_result
    if not os.path.exists(_TUN_DEVICE):
        _network_selftest_result = (False, f"{_TUN_DEVICE} is not available")
        return _network_selftest_result
    probe = ("import sys, time\n" + NETWORK_WAIT_SOURCE +
             f"sys.exit(0 if wait_for_network({NETWORK_WAIT_SECONDS}) else 3)\n")
    info_r, info_w = os.pipe()
    proc = pasta = None
    try:
        with tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.Popen(
                    [bwrap, "--info-fd", str(info_w), *_isolation_args(network=False, private=True),
                     "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
                     "--", sys.executable, "-I", "-S", "-c", probe],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                    pass_fds=(info_w,), preexec_fn=apply_child_limits,
                )
            finally:
                os.close(info_w)
            pasta = start_pasta(read_child_pid(info_r, _SANDBOX_TIMEOUT), err)
            if proc.wait(timeout=_SANDBOX_TIMEOUT) == 0:
                _network_selftest_result = (True, "")
            else:
                err.seek(0)
                lines = err.read(8192).decode("utf-8", "replace").strip().splitlines()
                _network_selftest_result = (
                    False, lines[-1] if lines else "the sandbox's interface did not come up")
    except SandboxUnavailable as exc:
        _network_selftest_result = (False, exc.detail)
    except (OSError, subprocess.SubprocessError) as exc:
        _network_selftest_result = (False, f"network selftest failed: {exc}")
    finally:
        os.close(info_r)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        stop_process(pasta)
    return _network_selftest_result


def _shell_network_private(bwrap: str) -> bool:
    """Whether a shell session gets a private network, per :data:`SHELL_NETWORK_ENV`.

    Decided once per worker (the selftest is cached), never per session: a
    session never falls back to the shared namespace.
    """
    global _shared_network_warned
    mode = _network_mode()
    if mode == "shared":
        return False
    ok, detail = _network_selftest(bwrap)
    if ok:
        return True
    if mode == "private":
        raise SandboxUnavailable(
            f"{SHELL_NETWORK_ENV}=private but a private network cannot be set up "
            f"({detail}). Install 'passt' and give the container {_TUN_DEVICE}")
    if not _shared_network_warned:
        _shared_network_warned = True
        logger.warning(
            "Shell sessions and installs share the worker's network namespace (%s): runs can "
            "reach each other's servers and the worker's own ports. Install 'passt' "
            "and give the container %s, or set %s.", detail, _TUN_DEVICE, SHELL_NETWORK_ENV)
    return False


def shell_network_is_private() -> bool:
    """True when ``run_command`` sessions get their own network namespace here."""
    if not sandbox_supported_platform() or _policy() == "off":
        return False
    bwrap = shutil.which("bwrap")
    if not bwrap or not _selftest(bwrap)[0]:
        return False
    try:
        return _shell_network_private(bwrap)
    except SandboxUnavailable:
        return False


def sandboxed_command(
    command: "str | list[str]", *, workspace: str, cwd: str,
    network: bool = True, writable: "Sequence[str] | None" = None,
    shell_network: bool = False, read_only: Sequence[str] = (),
    masked: Sequence[str] = (), private_network: bool = False,
) -> SandboxedCommand:
    """Wrap one model-authored command for execution.

    ``command`` is a shell string, or an argv run without a shell.
    ``writable`` replaces the workspace as the read-write binds (a probe's
    scratch copy; ``()`` binds none); the workspace's top level stays hidden
    either way. ``read_only`` and ``masked`` add the rules of
    :class:`SandboxMounts`. ``shell_network`` applies
    :data:`SHELL_NETWORK_ENV` (shell sessions and :func:`run_confined`'s
    installs): a private network is unshared here and the caller attaches
    pasta. ``private_network`` asks for one whatever that setting says
    (preview services, sandboxed installs).

    Raises :class:`SandboxUnavailable` when a sandbox is mandatory here and
    cannot be started — the caller must refuse the command rather than run it
    unconfined — and ``ValueError`` for a mount rule a later mount would undo.
    """
    use_shell = isinstance(command, str)
    if not sandbox_supported_platform():
        _warn_unconfined(f"no namespace sandbox exists on {sys.platform}")
        return SandboxedCommand(command, use_shell, "unconfined-platform")

    if _policy() == "off":
        _warn_unconfined(f"{SANDBOX_POLICY_ENV}=off was set explicitly")
        return SandboxedCommand(command, use_shell, "unconfined-override")

    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable(
            "bubblewrap (bwrap) is not installed, so this command cannot be "
            "confined to its own run directory. Install the 'bubblewrap' "
            f"package, or set {SANDBOX_POLICY_ENV}=off on a single-tenant host"
        )
    ok, detail = _selftest(bwrap)
    if not ok:
        raise SandboxUnavailable(
            f"bubblewrap cannot create a sandbox here ({detail}). In Docker "
            "this needs security_opt seccomp=unconfined and "
            f"apparmor=unconfined; on a single-tenant host set "
            f"{SANDBOX_POLICY_ENV}=off"
        )

    if private_network:
        ok, detail = _network_selftest(bwrap)
        if not ok:
            raise SandboxUnavailable(
                f"a private network cannot be set up here ({detail}). Install 'passt' "
                f"and give the container {_TUN_DEVICE}")
        private = True
    else:
        private = network and shell_network and _shell_network_private(bwrap)
    dns = (["--ro-bind", _sandbox_resolv_conf(), _RESOLV_CONF]
           if private and _loopback_nameserver() else [])
    # Without extra rules, the two-argument call it always was (existing tests stub that signature).
    mounts = (_mount_args(workspace, writable, read_only, masked) if read_only or masked
              else _mount_args(workspace, writable))
    os.makedirs(sandbox_home(workspace), exist_ok=True)
    argv = [
        bwrap,
        *_isolation_args(network and not private, private=private),
        *mounts,
        *dns,
        "--chdir", cwd,
        "--", *(["/bin/sh", "-c", command] if use_shell else command),
    ]
    return SandboxedCommand(argv, False, "bwrap", private_network=private)


def run_confined(
    argv: list[str], *, workspace: str, cwd: str, timeout: float,
    env: "dict[str, str] | None" = None, input: "str | None" = None,
    writable: "Sequence[str] | None" = None, network: bool = False, require_sandbox: bool = False,
    read_only: Sequence[str] = (), masked: Sequence[str] = (),
) -> subprocess.CompletedProcess:
    """Run a validator's command over generated code: sandboxed, no network
    unless the check cannot work without it (``network=True``: the installs).
    ``writable``, ``read_only`` and ``masked``: see :func:`sandboxed_command`.

    Same policy as ``run_command``: where the sandbox is mandatory (Linux,
    unless :data:`SANDBOX_POLICY_ENV` is ``off``) and cannot start, this raises
    :class:`SandboxUnavailable` and the caller skips the check - it never runs
    unconfined. On a platform with no namespaces it runs with a warning, unless
    ``require_sandbox``: then it raises :class:`SandboxUnavailable` there too,
    and with the policy ``off``. Raises ``subprocess.TimeoutExpired`` like :func:`run_bounded`.

    ``network=True`` follows :data:`SHELL_NETWORK_ENV` like a shell session: a
    package's install script or an sdist's build code gets outbound NAT through
    pasta, never the worker's loopback or address. A private network that does
    not come up raises :class:`SandboxUnavailable`; the command never starts.
    """
    plan = sandboxed_command(argv, workspace=workspace, cwd=cwd, network=network, writable=writable,
                             read_only=read_only, masked=masked, shell_network=network)
    if require_sandbox and not plan.sandboxed:
        raise SandboxUnavailable(f"no sandbox confines the command here ({plan.mode})")
    # Never inherit the worker's environment (provider keys, tokens).
    if env is None:
        env = _safe_subprocess_env()
    if plan.sandboxed:
        result = _run_in_sandbox(plan.argv, private_network=plan.private_network,
                                 timeout=timeout, cwd=cwd, env=env, input=input)
    else:
        result = run_bounded(plan.argv, timeout=timeout, cwd=cwd, env=env,
                             shell=plan.use_shell, input=input)
    startup_error = plan.startup_error(result.returncode, result.stderr)
    if startup_error:
        raise SandboxUnavailable(startup_error)
    return result


def _run_in_sandbox(argv: list[str], *, private_network: bool, timeout: float, cwd: str,
                    env: dict[str, str], input: "str | None") -> subprocess.CompletedProcess:
    """``argv`` (a bwrap plan) with its process limit set before the command starts,
    and pasta attached when the plan unshares the network (``private_network``).

    bwrap reports the sandbox's pid on ``--info-fd`` and holds the command on
    ``--block-fd`` until :func:`limit_sandbox_processes` and pasta are done; a
    private command then starts once the interface is up (:data:`_NETWORK_THEN_EXEC`).
    pasta is stopped and reaped when the command ends, however it ends.
    """
    split = argv.index("--") + 1
    info_r, info_w = os.pipe()
    block_r, block_w = os.pipe()
    open_fds = [info_r, info_w, block_r, block_w]
    pasta: "subprocess.Popen | None" = None

    def close(fd: int) -> None:
        if fd in open_fds:
            open_fds.remove(fd)
            os.close(fd)

    def attach(_proc: subprocess.Popen) -> None:
        nonlocal pasta
        close(info_w)  # so a bwrap that exits early ends the read at once
        close(block_r)
        pid = read_child_pid(info_r, _SANDBOX_TIMEOUT)
        limit_sandbox_processes(pid)
        if private_network:
            pasta = start_pasta(pid, subprocess.DEVNULL)
        os.write(block_w, b"1")

    network_wait = ([sys.executable, "-I", "-S", "-c", _NETWORK_THEN_EXEC, str(NETWORK_WAIT_SECONDS)]
                    if private_network else [])
    wrapped = [argv[0], "--info-fd", str(info_w), "--block-fd", str(block_r), *argv[1:split],
               *network_wait, *argv[split:]]
    try:
        # If attach raises, run_bounded kills bwrap before the block fd closes.
        result = run_bounded(wrapped, timeout=timeout, cwd=cwd, env=env, shell=False, input=input,
                             pass_fds=(info_w, block_r), started=attach)
    finally:
        for fd in list(open_fds):
            close(fd)
        stop_process(pasta)
    if (private_network and result.returncode == _NO_NETWORK_EXIT
            and result.stderr.startswith(_NO_NETWORK_MARKER)):
        raise SandboxUnavailable(f"the sandbox's private network did not come up within "
                                 f"{NETWORK_WAIT_SECONDS} s")
    return result
