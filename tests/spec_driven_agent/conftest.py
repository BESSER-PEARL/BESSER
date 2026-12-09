"""Shared fixtures for the LLM harness tests."""

import ipaddress
import os
import socket
import warnings

import pytest


def pytest_configure(config):
    """Keep the shell tests runnable where no namespace sandbox can start.

    ``run_command`` fails closed when the sandbox is mandatory and bubblewrap
    cannot run — no package, or a kernel/container that forbids unprivileged
    user namespaces. That is the right production behaviour and the wrong one
    for a developer box, where it would turn every pre-existing shell test red
    for a reason that has nothing to do with the test. ``test_shell_sandbox``
    sets the policy explicitly and is unaffected either way.
    """
    from besser.spec_driven_agent.execution import sandbox

    if os.environ.get(sandbox.SANDBOX_POLICY_ENV):
        return
    if not sandbox.sandbox_supported_platform():
        return
    problem = sandbox.sandbox_selftest_error()
    if problem:
        os.environ[sandbox.SANDBOX_POLICY_ENV] = "off"
        warnings.warn(
            "No shell sandbox on this host "
            f"({problem}); running the shell tests unconfined.",
            stacklevel=1,
        )


def _is_loopback_host(host) -> bool:
    """True for 127.0.0.0/8, ::1 (also IPv4-mapped) and the name ``localhost``.

    Any other name is refused without resolving it: resolving would itself be
    a DNS query, and the guard does not intercept ``getaddrinfo``.
    """
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return (mapped or address).is_loopback


@pytest.fixture(autouse=True)
def _network_guard(request, monkeypatch):
    """Fail any test here that opens a socket to a non-loopback address.

    An offline test that reached a model provider would spend or flake
    silently. Loopback, Unix sockets and local test servers keep working; a
    test that must reach the network carries ``@pytest.mark.live_network``.
    The connect raises, and the test also fails at teardown, so code that
    swallows the ``OSError`` cannot hide the attempt. Not covered: DNS
    lookups (``getaddrinfo``) and fixtures scoped wider than a function.
    Yields the list of refused attempts; a test of the guard clears it.
    """
    refused = []
    if request.node.get_closest_marker("live_network"):
        yield refused
        return

    def check(family, address):
        if family not in (socket.AF_INET, socket.AF_INET6) or _is_loopback_host(address[0]):
            return
        target = f"{address[0]}:{address[1]}"
        refused.append(target)
        raise OSError(
            f"network guard: {request.node.nodeid} tried to connect to {target}; tests in "
            "tests/spec_driven_agent may reach only loopback and Unix sockets. Stub the call, "
            "or mark an opt-in live test with @pytest.mark.live_network."
        )

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_create_connection = socket.create_connection

    def connect(self, address):
        check(self.family, address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(self.family, address)
        return real_connect_ex(self, address)

    def create_connection(address, *args, **kwargs):
        # Refuse a name before its getaddrinfo resolves it; an IP literal is
        # checked by ``connect`` below, under any guard a test layers on top.
        try:
            ipaddress.ip_address(str(address[0]).split("%", 1)[0])
        except ValueError:
            check(socket.AF_INET, address)
        return real_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    yield refused
    if refused:
        pytest.fail(
            f"network guard: this test tried to reach {', '.join(refused)}; "
            "stub the call or mark it @pytest.mark.live_network.",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _no_shell_session_outlives_its_test():
    """A test that ran a shell command without closing its executor would leave
    that run's session (and its processes) up until the idle timeout."""
    yield
    from besser.spec_driven_agent.execution import shell_session
    shell_session._close_all()


@pytest.fixture(autouse=True)
def _no_model_catalog(monkeypatch):
    """Never resolve a context window from the network in tests.

    ``effective_threshold`` consults the keyless tier's model catalog once per
    process. On a host with ``BESSER_FREE_LLM_BASE_URL`` exported that would be
    a real request, and its answer would change every threshold assertion in
    this directory. Pin the cache as already loaded and empty; a test that
    wants a catalog resets ``_CATALOG_LOADED`` and injects ``_fetch_catalog``.
    """
    import besser.spec_driven_agent.agent.compaction as compaction
    monkeypatch.setattr(compaction, "_CATALOG", {}, raising=False)
    monkeypatch.setattr(compaction, "_CATALOG_LOADED", True, raising=False)


@pytest.fixture(autouse=True)
def _no_tokenizer_download(monkeypatch):
    """Never download tiktoken's ``cl100k_base`` vocabulary in tests.

    The first ``_count_tokens`` call fetches it from the network unless it is
    cached in ``TIKTOKEN_CACHE_DIR``, so counts would depend on the host and
    an offline run would stall. Pin the tokenizer as loaded and absent: counts
    use the characters/4 fallback everywhere. A test of the loader itself
    resets ``_TOKENIZER_LOADED`` and stubs ``tiktoken.get_encoding``.
    """
    import besser.spec_driven_agent.agent.compaction as compaction
    monkeypatch.setattr(compaction, "_TOKENIZER", None)
    monkeypatch.setattr(compaction, "_TOKENIZER_LOADED", True)
