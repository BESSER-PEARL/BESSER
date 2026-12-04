"""The AI reading of a repository import stops at the socket when the import stops waiting for it.

``_read_repo_with_ai`` awaits ``propose_model_with_ai`` in a worker thread. A
timeout or a cancelled request used to leave that thread blocked in its model
call on the server-paid tier, which kept spending after the request was gone
(security critique §3d item 7, plan S53). Here the keyless tier points at a
local server that takes the request and never answers.
"""

import asyncio
import os
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from besser.utilities.web_modeling_editor.backend.models.spec_driven import ImportGitHubRunRequest
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.code_reverse import CodeAnalysis
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync

# The server holds a request at most this long; a reading still blocked after the
# import returned would otherwise wait for the client's 75 s request timeout.
_STALL_SECONDS = 30.0
# How soon after the import gave up the reading thread must be gone.
_STOPPED_WITHIN_SECONDS = 2.0

_PRISMA = """
model Customer {
  id     Int     @id
  email  String
}
"""


@pytest.fixture
def stalled_model():
    """A local OpenAI-compatible endpoint that takes the request and never answers.

    Yields ``(base_url, stalled, closed, release)``: ``stalled`` is set once a
    request is held, ``closed`` once the client closed that connection, and
    ``release`` ends every hold.
    """
    stalled, closed, release = threading.Event(), threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if release.is_set():
                self.close_connection = True
                return
            stalled.set()
            conn = self.connection
            give_up = time.monotonic() + _STALL_SECONDS
            try:
                while not release.is_set() and time.monotonic() < give_up:
                    readable, _, _ = select.select([conn], [], [], 0.1)
                    if readable and not conn.recv(1):
                        closed.set()
                        break
            except OSError:
                closed.set()
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", stalled, closed, release
    finally:
        release.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def reading(monkeypatch, tmp_path, stalled_model):
    """The keyless tier on the stalled endpoint, a repo to read, and a record of the reading thread."""
    base_url, stalled, closed, release = stalled_model
    for name in list(os.environ):
        if name.startswith(("BESSER_FREE_LLM_", "BESSER_SPONSORED_LLM_")) or name == "BESSER_MODEL_CATALOG":
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", base_url)
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "free-model")
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "test-token")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)

    repo = tmp_path / "repo"
    (repo / "prisma").mkdir(parents=True)
    (repo / "README.md").write_text("# Shop\nCustomers.\n", encoding="utf-8")
    (repo / "prisma" / "schema.prisma").write_text(_PRISMA, encoding="utf-8")

    ended = threading.Event()
    real = github_sync.propose_model_with_ai

    def recorded(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        finally:
            ended.set()

    monkeypatch.setattr(github_sync, "propose_model_with_ai", recorded)
    request = ImportGitHubRunRequest(owner="me", repo="shop", allow_ai_reading=True)
    return {"request": request, "repo": str(repo), "stalled": stalled, "closed": closed,
            "release": release, "ended": ended}


def _read(reading):
    return github_sync._read_repo_with_ai(reading["request"], reading["repo"], CodeAnalysis(), "me", "shop")


def test_a_timed_out_reading_stops_its_model_call(monkeypatch, reading):
    monkeypatch.setattr(github_sync, "AI_READ_TIMEOUT_SECONDS", 1.0)

    async def scenario():
        try:
            model, analysis, message = await _read(reading)
            assert model is None and analysis.ai is False and "could not read a model" in message
            assert reading["stalled"].is_set(), "the model call never reached the local server"
            return reading["ended"].wait(_STOPPED_WITHIN_SECONDS), reading["closed"].wait(_STOPPED_WITHIN_SECONDS)
        finally:
            reading["release"].set()  # on failure: let the blocked thread end before the loop closes

    ended, closed = asyncio.run(scenario())

    assert ended, "the reading thread was still blocked in its model call after the import returned"
    assert closed, "the model server never saw the connection closed"


def test_a_cancelled_import_stops_its_model_call(monkeypatch, reading):
    monkeypatch.setattr(github_sync, "AI_READ_TIMEOUT_SECONDS", 60.0)

    async def scenario():
        try:
            task = asyncio.ensure_future(_read(reading))
            assert await asyncio.to_thread(reading["stalled"].wait, 10), "the model call never reached the server"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return reading["ended"].wait(_STOPPED_WITHIN_SECONDS), reading["closed"].wait(_STOPPED_WITHIN_SECONDS)
        finally:
            reading["release"].set()

    ended, closed = asyncio.run(scenario())

    assert ended, "the reading thread was still blocked in its model call after the request was cancelled"
    assert closed, "the model server never saw the connection closed"
