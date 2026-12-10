"""The suite-wide network guard in ``conftest.py`` (S02b).

An offline test that reaches a model provider would spend money or flake
silently. The guard refuses any socket connect to a non-loopback address and
fails the test, even when the code under test swallows the error; loopback,
Unix sockets and tests marked ``live_network`` are untouched.

The refusing cases run in a child pytest, so this file can assert that such a
test really fails rather than only that an exception was raised.
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

_ORIGINAL_CONNECT = socket.socket.connect
_ORIGINAL_CREATE_CONNECTION = socket.create_connection
_TEST_NET = ("192.0.2.1", 443)  # RFC 5737 TEST-NET-1: the guard refuses before any packet
_CHILD_ENV = "BESSER_NETWORK_GUARD_CHILD"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not os.environ.get(_CHILD_ENV), reason="run by test_public_connect_fails_the_test")
def test_child_public_connect():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        sock.connect(_TEST_NET)


@pytest.mark.skipif(not os.environ.get(_CHILD_ENV), reason="run by test_public_connect_fails_the_test")
def test_child_public_connect_swallowed():
    """Code that treats any OSError as 'offline' must not hide the attempt."""
    try:
        socket.create_connection(_TEST_NET, timeout=1)
    except OSError:
        pass


def test_public_connect_fails_the_test():
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-p", "no:xdist",
            f"{__file__}::test_child_public_connect",
            f"{__file__}::test_child_public_connect_swallowed",
        ],
        cwd=_REPO_ROOT,
        env={**os.environ, _CHILD_ENV: "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "1 failed" in output and "error" in output, output
    assert "network guard" in output and "192.0.2.1:443" in output, output
    assert "test_child_public_connect_swallowed" in output, output


def test_public_connect_is_refused_in_process(_network_guard):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(OSError, match="network guard"):
            sock.connect(_TEST_NET)
        with pytest.raises(OSError, match="network guard"):
            sock.connect_ex(_TEST_NET)
    with pytest.raises(OSError, match="network guard"):
        socket.create_connection(("api.example.com", 443), timeout=1)
    _network_guard.clear()  # the refusals above were the point of this test


def _serve_once(family, host):
    server = socket.socket(family, socket.SOCK_STREAM)
    server.bind((host, 0))
    server.listen(1)

    def accept():
        conn, _ = server.accept()
        conn.sendall(b"ok")
        conn.close()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    return server, thread


def test_loopback_connect_is_allowed():
    server, thread = _serve_once(socket.AF_INET, "127.0.0.1")
    try:
        port = server.getsockname()[1]
        with socket.create_connection(("localhost", port), timeout=5) as sock:
            assert sock.recv(2) == b"ok"
    finally:
        thread.join(5)
        server.close()


@pytest.mark.skipif(not socket.has_ipv6, reason="no IPv6 on this host")
def test_ipv6_loopback_connect_is_allowed():
    try:
        server, thread = _serve_once(socket.AF_INET6, "::1")
    except OSError:
        pytest.skip("::1 is not configured on this host")
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.getsockname()[:2])
            assert sock.recv(2) == b"ok"
    finally:
        thread.join(5)
        server.close()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix sockets on this host")
def test_unix_socket_connect_is_allowed():
    # sun_path holds ~104 bytes and macOS's default temp dir is longer, so use /tmp
    directory = tempfile.mkdtemp(prefix="besser_", dir="/tmp" if os.path.isdir("/tmp") else None)
    path = os.path.join(directory, "s")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(path)
            server.listen(1)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(path)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.mark.live_network
def test_live_network_marker_lifts_the_guard():
    assert socket.socket.connect is _ORIGINAL_CONNECT
    assert socket.create_connection is _ORIGINAL_CREATE_CONNECTION
