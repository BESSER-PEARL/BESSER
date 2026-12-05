"""Tests for SmartGenerationRunner — asyncio queue bridge, cost emitter, cleanup."""

import asyncio
import json
import os
import threading
import time
import types
from typing import Callable, Optional

import pytest

from besser.utilities.web_modeling_editor.backend.models.spec_driven import (
    SmartGenerateRequest,
)
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from besser.spec_driven_agent.execution.deadline import Deadline
from besser.spec_driven_agent.execution.sandbox import sandbox_home
from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import (
    CLASS_DIAGRAM_MODEL,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven._fake_outcome import fake_run_outcome


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _build_request(**overrides) -> SmartGenerateRequest:
    project = ProjectInput(
        id="test-project",
        type="BesserProject",
        name="TestProject",
        createdAt="2026-04-15T00:00:00Z",
        diagrams={
            "ClassDiagram": [
                {
                    "id": "cd1",
                    "title": "Library",
                    "model": CLASS_DIAGRAM_MODEL,
                }
            ]
        },
        currentDiagramIndices={"ClassDiagram": 0},
    )
    defaults = dict(
        project=project,
        instructions="Build a simple backend",
        api_key="sk-ant-test-NEVER-LEAK-1234567890",
        provider="anthropic",
        llm_model="claude-sonnet-4-5",
        max_cost_usd=1.0,
        max_runtime_seconds=60,
    )
    defaults.update(overrides)
    return SmartGenerateRequest(**defaults)


class _FakeUsage:
    def __init__(self):
        self.estimated_cost = 0.0


class _FakeClient:
    def __init__(self):
        self.usage = _FakeUsage()


class _FakeOrchestrator:
    """Stub that mimics the real orchestrator's callback firing pattern.

    The real orchestrator runs synchronously in a worker thread and calls
    on_progress / on_text from that same thread. This stub replicates
    that behaviour so the queue bridge is exercised end-to-end.
    """

    def __init__(
        self,
        *,
        llm_client,
        domain_model,
        output_dir,
        on_progress: Optional[Callable] = None,
        on_text: Optional[Callable] = None,
        **kwargs,
    ):
        self.client = llm_client
        self.domain_model = domain_model
        self.output_dir = output_dir
        self.on_tool_activity = kwargs.get("on_tool_activity")
        self.on_progress = on_progress
        self.on_text = on_text
        self.total_turns = 0
        self.max_turns = kwargs.get("max_turns")
        # The runner constructs the orchestrator directly, so expose
        # a run(instructions) method like the real class.
        _LAST_ORCHESTRATORS.append(self)

    def check_resumable(self, instructions: str) -> None:
        """Accept every checkpoint; a subclass refuses by raising, as the real class does."""

    def run(self, instructions: str) -> str:
        # Simulate the ordered callback sequence the real orchestrator
        # fires: phase 1 (select/generate), phase 2 tool loop, phase 3
        # validation. We're on a worker thread here (via asyncio.to_thread),
        # so these callbacks go through loop.call_soon_threadsafe.
        if self.on_progress:
            self.on_progress(0, "fastapi_backend", "generating")
        if self.on_text:
            self.on_text("Analyzing the domain model...")
        if self.on_progress:
            self.on_progress(1, "__customize_step__", "Summarized earlier work.")
            self.on_tool_activity(1, "write_file", "call-a", "executing", "path=main.py")
            self.on_tool_activity(1, "write_file", "call-a", "done", None)
        if self.on_text:
            self.on_text(" done.")
        if self.on_progress:
            self.on_progress(2, "validation", "0 issues")

        # Simulate cost accrual
        self.client.usage.estimated_cost = 0.02
        self.total_turns = 3

        # Write one output file so _package_result emits a single-file
        # (not zipped) done event.
        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, "main.py"), "w", encoding="utf-8") as fh:
            fh.write("# fake generated content\nprint('hello')\n")
        # And a recipe
        with open(
            os.path.join(self.output_dir, ".besser_recipe.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump({"instructions": instructions, "usage": {"input_tokens": 10}}, fh)

        return self.output_dir

    run_outcome = fake_run_outcome


class _FailingOrchestrator(_FakeOrchestrator):
    def run(self, instructions: str) -> str:
        raise RuntimeError("Claude API call failed: upstream 503")


class _EmptyOutputOrchestrator(_FakeOrchestrator):
    """Returns normally but produces no output files."""

    def run(self, instructions: str) -> str:
        self.client.usage.estimated_cost = 0.01
        os.makedirs(self.output_dir, exist_ok=True)
        # Only write an internal artefact; `_package_result` should
        # filter `.besser_*` out and then raise EmptyGenerationError.
        with open(
            os.path.join(self.output_dir, ".besser_recipe.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump({"instructions": instructions}, fh)
        return self.output_dir


class _MultiFileOrchestrator(_FakeOrchestrator):
    """Writes multiple files so _package_result produces a zip."""

    def run(self, instructions: str) -> str:
        self.client.usage.estimated_cost = 0.03
        os.makedirs(self.output_dir, exist_ok=True)
        for name, content in [
            ("app/main.py", "# main\nprint('hi')\n"),
            ("app/auth.py", "# auth stub\n"),
            ("Dockerfile", "FROM python:3.11\n"),
        ]:
            full = os.path.join(self.output_dir, name)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)
        with open(
            os.path.join(self.output_dir, ".besser_recipe.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump({"instructions": instructions, "files": 3}, fh)
        return self.output_dir


_LAST_ORCHESTRATORS: list[_FakeOrchestrator] = []


@pytest.fixture(autouse=True)
def clear_registry_and_orchestrators():
    _LAST_ORCHESTRATORS.clear()
    # Reset the global registry between tests.
    asyncio.run(_clear_registry())
    yield
    asyncio.run(_clear_registry())


async def _clear_registry():
    async with current_runtime().registry._lock:
        for entry in list(current_runtime().registry._entries.values()):
            runner_module._remove_run_dir(entry.temp_dir)  # and the download dir beside it
        current_runtime().registry._entries.clear()


@pytest.fixture
def stub_orchestrator(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    # Also stub create_llm_client so no real API client is built.
    def _fake_client(**kwargs):
        if kwargs.get("api_key", "").startswith("bad"):
            raise ValueError("No Anthropic API key found. Set ANTHROPIC_API_KEY.")
        return _FakeClient()
    monkeypatch.setattr(runner_module, "create_llm_client", _fake_client)


@pytest.fixture
def failing_orchestrator(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FailingOrchestrator)
    def _fake_client(**kwargs):
        return _FakeClient()
    monkeypatch.setattr(runner_module, "create_llm_client", _fake_client)


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------


async def _collect_frames(runner: SmartGenerationRunner) -> list[bytes]:
    frames: list[bytes] = []
    async for frame in runner.generate_and_stream():
        frames.append(frame)
    return frames


def _parse_frame(frame: bytes) -> dict:
    text = frame.decode("utf-8")
    data_line = next(line for line in text.splitlines() if line.startswith("data: "))
    return json.loads(data_line[len("data: "):])


class TestBaseUrlSsrfGate:
    """The 'PIA'/'local' providers send a custom OpenAI-compatible base_url.
    On a shared deploy the server must NOT open an arbitrary user URL (SSRF)."""

    def test_custom_base_url_rejected_when_flag_off(self, stub_orchestrator, monkeypatch):
        monkeypatch.setattr(get_settings(), "llm_allow_custom_base_url", False)
        request = _build_request(
            provider="openai", api_key="sk-test", llm_model="gpt-4o",
            base_url="http://localhost:11434/v1",
        )
        parsed = [_parse_frame(f) for f in asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))]
        assert any(p.get("event") == "error" and p.get("code") == "BAD_REQUEST" for p in parsed)
        assert "done" not in [p.get("event") for p in parsed]

    def test_custom_base_url_allowed_when_flag_on(self, stub_orchestrator, monkeypatch):
        monkeypatch.setattr(get_settings(), "llm_allow_custom_base_url", True)
        request = _build_request(
            provider="openai", api_key="sk-test", llm_model="gpt-4o",
            base_url="http://localhost:11434/v1",
        )
        parsed = [_parse_frame(f) for f in asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))]
        assert not any(p.get("code") == "BAD_REQUEST" for p in parsed)
        assert "done" in [p.get("event") for p in parsed]

    def test_no_base_url_unaffected_when_flag_off(self, stub_orchestrator, monkeypatch):
        monkeypatch.setattr(get_settings(), "llm_allow_custom_base_url", False)
        request = _build_request()  # anthropic, no base_url
        parsed = [_parse_frame(f) for f in asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))]
        assert not any(p.get("code") == "BAD_REQUEST" for p in parsed)
        assert "done" in [p.get("event") for p in parsed]


class TestHappyPath:
    def test_happy_path_event_ordering(self, stub_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        parsed = [_parse_frame(f) for f in frames]

        event_names = [p["event"] for p in parsed]
        # First event must always be `start`
        assert event_names[0] == "start"
        # phase(select) must come before any tool_call/text
        first_phase_idx = event_names.index("phase")
        assert parsed[first_phase_idx]["phase"] == "select"
        # Last event should be `done`
        assert event_names[-1] == "done"
        # A text delta and a tool_call must appear
        assert "text" in event_names
        started = next(e for e in parsed if e["event"] == "tool_call")
        finished = next(e for e in parsed if e["event"] == "tool_finished")
        assert started["callId"] == finished["callId"] == "call-a"
        assert finished["status"] == "done"
        step = next(e for e in parsed if e["event"] == "step")
        assert step["phase"] == "customize" and step["message"] == "Summarized earlier work."
        row = next(i for i, e in enumerate(parsed) if e["event"] == "phase" and e["phase"] == "customize")
        assert row < event_names.index("step") < event_names.index("tool_call")

    def test_start_event_never_contains_api_key(self, stub_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        for frame in frames:
            # The literal api-key string must not appear anywhere.
            assert b"sk-ant-test-NEVER-LEAK" not in frame

    def test_done_event_registers_download(self, stub_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        done = _parse_frame(frames[-1])
        assert done["event"] == "done"
        assert done["downloadUrl"].startswith("/besser_api/spec-driven/download/")
        assert done["fileName"] == "main.py"  # single file, not zipped
        assert done["isZip"] is False
        assert done["recipe"]["instructions"] == request.instructions


class TestFreeTierStartEventModel:
    """The start event's llmModel must name the model the run is actually
    served by: the primary by default, the fallback or an alt model only when
    the request explicitly picked it — mirroring create_llm_client's
    allowlist."""

    def _configure_free_env(self, monkeypatch):
        monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://cloud.example/v1")
        monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "meituan/LongCat-2.0:free")
        monkeypatch.setenv(
            "BESSER_FREE_LLM_FALLBACK_BASE_URL", "https://ollama.example/v1"
        )
        monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", "qwen3.8:27b")
        monkeypatch.delenv("BESSER_FREE_LLM_ALT_MODELS", raising=False)

    def _start_event(self, request) -> dict:
        frames = asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))
        start = _parse_frame(frames[0])
        assert start["event"] == "start"
        return start

    def test_default_free_run_reports_primary(self, stub_orchestrator, monkeypatch):
        self._configure_free_env(monkeypatch)
        request = _build_request(provider="free", llm_model=None)
        assert self._start_event(request)["llmModel"] == "meituan/LongCat-2.0:free"

    def test_explicit_fallback_choice_reported_truthfully(
        self, stub_orchestrator, monkeypatch
    ):
        self._configure_free_env(monkeypatch)
        request = _build_request(provider="free", llm_model="qwen3.8:27b")
        assert self._start_event(request)["llmModel"] == "qwen3.8:27b"

    def test_arbitrary_model_reported_as_primary(self, stub_orchestrator, monkeypatch):
        self._configure_free_env(monkeypatch)
        request = _build_request(provider="free", llm_model="gpt-4o")
        assert self._start_event(request)["llmModel"] == "meituan/LongCat-2.0:free"

    def test_fallback_choice_without_fallback_configured(
        self, stub_orchestrator, monkeypatch
    ):
        self._configure_free_env(monkeypatch)
        monkeypatch.delenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", raising=False)
        request = _build_request(provider="free", llm_model="qwen3.8:27b")
        assert self._start_event(request)["llmModel"] == "meituan/LongCat-2.0:free"

    def test_explicit_alt_choice_reported_truthfully(
        self, stub_orchestrator, monkeypatch
    ):
        # An alt model (same endpoint as the primary, e.g. the unmetered
        # Laguna) must show up on the run card, not be masked as the primary.
        self._configure_free_env(monkeypatch)
        monkeypatch.setenv("BESSER_FREE_LLM_ALT_MODELS", "poolside/laguna-s-2.1-free")
        request = _build_request(provider="free", llm_model="poolside/laguna-s-2.1-free")
        assert self._start_event(request)["llmModel"] == "poolside/laguna-s-2.1-free"

    def test_alt_choice_not_configured_reported_as_primary(
        self, stub_orchestrator, monkeypatch
    ):
        self._configure_free_env(monkeypatch)
        request = _build_request(provider="free", llm_model="poolside/laguna-s-2.1-free")
        assert self._start_event(request)["llmModel"] == "meituan/LongCat-2.0:free"


class TestErrorPaths:
    def test_invalid_api_key(self, stub_orchestrator):
        request = _build_request(api_key="bad-key")
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        parsed = [_parse_frame(f) for f in frames]
        errors = [p for p in parsed if p["event"] == "error"]
        assert len(errors) >= 1
        assert errors[-1]["code"] == "INVALID_KEY"

    def test_upstream_llm_error(self, failing_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        parsed = [_parse_frame(f) for f in frames]
        errors = [p for p in parsed if p["event"] == "error"]
        assert any(e["code"] == "UPSTREAM_LLM" for e in errors)
        # No done event on upstream failure
        assert not any(p["event"] == "done" for p in parsed)


class TestCleanup:
    def test_request_turn_cap_is_forwarded_to_orchestrator(self, stub_orchestrator):
        request = _build_request(max_turns=7)
        asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))
        assert _LAST_ORCHESTRATORS[-1].max_turns == 7

    def test_temp_dir_cleaned_on_upstream_error(self, failing_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        asyncio.run(_collect_frames(runner))
        # Runner cleans up on failure
        assert runner.temp_dir is None or not os.path.isdir(runner.temp_dir)

    def test_temp_dir_preserved_on_success_for_download(self, stub_orchestrator):
        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        asyncio.run(_collect_frames(runner))
        # Temp dir must still exist because the download endpoint will serve it
        assert runner.temp_dir is not None
        assert os.path.isdir(runner.temp_dir)


class TestMultiFileZip:
    def test_multi_file_output_is_zipped(self, monkeypatch):
        """When the orchestrator produces >1 user file, _package_result zips them."""
        monkeypatch.setattr(runner_module, "LLMOrchestrator", _MultiFileOrchestrator)
        monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        done = [_parse_frame(f) for f in frames if _parse_frame(f)["event"] == "done"]
        assert len(done) == 1
        assert done[0]["isZip"] is True
        assert done[0]["fileName"].startswith("besser_smart_")
        assert done[0]["fileName"].endswith(".zip")

        # Verify the zip is valid and contains the expected files
        import zipfile
        entry_path = None
        async def _find():
            return await current_runtime().registry.pop(runner.run_id)
        entry = asyncio.run(_find())
        assert entry is not None
        entry_path = entry.file_path
        with zipfile.ZipFile(entry_path, "r") as zf:
            names = set(zf.namelist())
        assert any("main.py" in n for n in names)
        assert any("auth.py" in n for n in names)
        assert any("Dockerfile" in n for n in names)

    def test_download_zip_removes_secret_env_and_redacts_text(self, tmp_path):
        token = "sk-ant-REALSECRET0123456789abcdef"
        result_path = tmp_path / "result"
        result_path.mkdir()
        (result_path / ".env").write_text(
            f"ANTHROPIC_API_KEY={token}\n", encoding="utf-8"
        )
        (result_path / ".env.example").write_text(
            f"ANTHROPIC_API_KEY={token}\n", encoding="utf-8"
        )
        (result_path / "main.py").write_text(
            f'BROKEN_EXAMPLE = "{token}"\n', encoding="utf-8"
        )
        (result_path / ".besser_recipe.json").write_text(
            json.dumps({"debug": f"provider rejected {token}"}), encoding="utf-8"
        )

        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)
        done, entry = runner._package_result(str(result_path))

        import zipfile
        with zipfile.ZipFile(entry.file_path, "r") as archive:
            names = set(archive.namelist())
            assert ".env" not in names
            assert ".env.example" in names
            assert token not in archive.read(".env.example").decode("utf-8")
            assert token not in archive.read("main.py").decode("utf-8")
        assert done.recipe["secret_findings"] == 4
        assert token not in json.dumps(done.recipe)

    def test_the_written_recipe_is_redacted_after_the_in_memory_copy_replaces_the_scrubbed_file(self, tmp_path):
        """Packaging scrubbed the recipe on disk, then wrote the orchestrator's unscrubbed in-memory copy over
        it (BESSER@5741caad5 runner.py:2791-2837): a key no pattern matches came back into the pushed recipe."""
        key = "zq7NOPATTERNkey0123456789abcdef"
        result_path = tmp_path / "result"
        result_path.mkdir()
        (result_path / "main.py").write_text("print(1)\n", encoding="utf-8")
        (result_path / "app.py").write_text("print(2)\n", encoding="utf-8")
        (result_path / ".besser_recipe.json").write_text(json.dumps({"instructions": key}), encoding="utf-8")
        runner = SmartGenerationRunner(_build_request(api_key=key), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)
        runner._t_orchestrator = types.SimpleNamespace(saved_recipe={
            "instructions": f"use the key {key}",
            "history": [{"run_id": "a" * 32, "instructions": f"use the key {key}"}],
        })

        done, _entry = runner._package_result(str(result_path))

        written = (result_path / ".besser_recipe.json").read_text(encoding="utf-8")
        assert key not in written
        assert key not in json.dumps(done.recipe)
        assert json.loads(written)["secret_findings_detail"]["recipe_redactions"] == 2

    def test_secret_findings_name_the_files_and_kinds_never_the_values(self, tmp_path):
        """quizapplication@989fde5 and @09cbcaa recipes say ``secret_findings: 1`` and nothing else, so a
        reader cannot check what was redacted where."""
        token = "sk-ant-REALSECRET0123456789abcdef"
        result_path = tmp_path / "result"
        result_path.mkdir()
        (result_path / ".env").write_text(f"ANTHROPIC_API_KEY={token}\n", encoding="utf-8")
        (result_path / "main.py").write_text(f'BROKEN_EXAMPLE = "{token}"\n', encoding="utf-8")
        (result_path / "app.py").write_text("print(2)\n", encoding="utf-8")
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)

        done, _entry = runner._package_result(str(result_path))

        detail = done.recipe["secret_findings_detail"]
        assert detail["count"] == done.recipe["secret_findings"] == 2
        assert detail["removed_files"] == [".env"]
        assert detail["redacted_files"] == ["main.py"]
        assert "env_file" in detail["kinds"] and "provider_token" in detail["kinds"]
        assert token not in json.dumps(detail)

    def test_the_run_section_lists_what_the_download_and_push_leave_out(self, tmp_path):
        """pockindle@e9264fd shipped .ruff_cache/ and nothing in the repo said what a delivery leaves out."""
        result_path = tmp_path / "result"
        (result_path / "backend" / ".ruff_cache").mkdir(parents=True)
        (result_path / "backend" / ".ruff_cache" / "CACHEDIR.TAG").write_text("x", encoding="utf-8")
        (result_path / "backend" / "main.py").write_text("print(1)\n", encoding="utf-8")
        (result_path / "backend" / "app.db").write_text("x", encoding="utf-8")
        (result_path / "README.md").write_text("# app\n", encoding="utf-8")
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)

        done, entry = runner._package_result(str(result_path))

        assert done.recipe["run"]["excluded_from_delivery"] == {
            "paths": ["backend/.ruff_cache/", "backend/app.db"], "count": 2}
        import zipfile
        with zipfile.ZipFile(entry.file_path) as archive:
            assert not any(".ruff_cache" in name for name in archive.namelist())

    def test_the_download_carries_the_runs_model_and_what_a_hand_push_needs(self, tmp_path):
        """quizapplication@989fde5 (a hand push "after downloading") holds a buml/diagrams.json unchanged since
        57f1cea, and @8a840f4 lost the run trailers: the zip had no model, marker or commit message."""
        result_path = tmp_path / "result"
        (result_path / "buml").mkdir(parents=True)
        (result_path / "buml" / "diagrams.json").write_text('{"stale": true}', encoding="utf-8")
        (result_path / "main.py").write_text("print(1)\n", encoding="utf-8")
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)

        _done, entry = runner._package_result(str(result_path))

        import zipfile
        with zipfile.ZipFile(entry.file_path) as archive:
            names = archive.namelist()
            model = json.loads(archive.read("buml/diagrams.json"))
            delivery = json.loads(archive.read(".besser/delivery.json"))
            message = archive.read(".besser/COMMIT_MSG").decode("utf-8")
            link = json.loads(archive.read(".besser/project.json"))
        assert names.count("buml/diagrams.json") == 1
        assert model["project"]["diagrams"]["ClassDiagram"][0]["id"] == "cd1"
        assert "buml/domain_model.py" in names
        assert link["diagrams"][0]["buml_source"] == "buml/domain_model.py"
        assert delivery["run_id"] == runner.public_run_id and delivery["delivered_as"] == "zip"
        assert f"BESSER-Run: {runner.public_run_id}" in message and message.rstrip().endswith("BESSER-Origin: spec-driven-agent")

    def test_the_recipe_names_files_relative_to_the_workspace_not_by_the_servers_path(self, tmp_path):
        """The quiz recipe (quizapplication@b72825e) carried absolute server paths; a recipe names the run's
        files relative to its workspace."""
        result_path = tmp_path / "result"
        result_path.mkdir()
        (result_path / "main.py").write_text("print(1)\n", encoding="utf-8")
        (result_path / "app.py").write_text("print(2)\n", encoding="utf-8")
        (result_path / ".besser_recipe.json").write_text("{}", encoding="utf-8")
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        runner.temp_dir = str(tmp_path)
        runner._t_orchestrator = types.SimpleNamespace(saved_recipe={
            "tool_calls": [{"tool": "run_command", "input": {"command": f"cd {result_path}/backend && pytest"}}],
        })

        done, _entry = runner._package_result(str(result_path))

        written = (result_path / ".besser_recipe.json").read_text(encoding="utf-8")
        assert str(tmp_path) not in written and os.path.realpath(tmp_path) not in written
        assert done.recipe["tool_calls"][0]["input"]["command"] == "cd backend && pytest"


class TestEmptyOutput:
    def test_no_output_files_yields_internal_error(self, monkeypatch):
        """An orchestrator that completes but writes no user files is a backend
        error, not an upstream LLM error."""
        monkeypatch.setattr(runner_module, "LLMOrchestrator", _EmptyOutputOrchestrator)
        monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

        request = _build_request()
        runner = SmartGenerationRunner(request, runtime=current_runtime())

        frames = asyncio.run(_collect_frames(runner))
        parsed = [_parse_frame(f) for f in frames]
        errors = [p for p in parsed if p["event"] == "error"]
        assert len(errors) >= 1
        # Must be INTERNAL (backend issue), not UPSTREAM_LLM (provider issue)
        assert errors[-1]["code"] == "INTERNAL"
        assert not any(p["event"] == "done" for p in parsed)
        # Temp dir should be cleaned up
        assert runner.temp_dir is None or not os.path.isdir(runner.temp_dir)


class _InstallingOrchestrator(_FakeOrchestrator):
    """Leaves what Phase 3 installs and builds: dependencies, build output and the sandbox $HOME's caches."""

    resumable = False

    def run(self, instructions: str) -> str:
        out = super().run(instructions)
        for folder in (("frontend", "node_modules", "react"), ("backend", ".venv", "lib"),
                       ("frontend", "dist", "assets"), ("crate", "target", "debug"), ("site", ".next", "cache")):
            os.makedirs(os.path.join(out, *folder))
        os.makedirs(os.path.join(sandbox_home(self.workspace), ".npm"))
        if type(self).resumable:
            with open(os.path.join(self.workspace, CHECKPOINT_FILENAME), "w", encoding="utf-8") as fh:
                fh.write("{}")
        return out


_INSTALLED = (("frontend", "node_modules"), ("backend", ".venv"), ("frontend", "dist"), ("crate", "target"),
              ("site", ".next"))


class TestInstalledDependencies:
    def _run(self, monkeypatch, resumable=False):
        monkeypatch.setattr(runner_module, "LLMOrchestrator", _InstallingOrchestrator)
        monkeypatch.setattr(_InstallingOrchestrator, "resumable", resumable)
        monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        monkeypatch.setattr(_InstallingOrchestrator, "workspace", property(lambda self: runner.temp_dir),
                            raising=False)
        frames = asyncio.run(_collect_frames(runner))
        assert _parse_frame(frames[-1])["event"] == "done"
        return runner, _LAST_ORCHESTRATORS[-1].output_dir

    def test_a_packaged_run_drops_what_it_installed_and_built_once_released(self, monkeypatch):
        """Hundreds of MB per run that nothing reads once the download exists."""
        runner, out = self._run(monkeypatch)
        # Still there while the run holds its slot: the stream does not wait on a large delete.
        assert os.path.isdir(os.path.join(out, "frontend", "node_modules"))

        asyncio.run(runner.release_disk())

        assert os.path.isfile(os.path.join(out, "main.py"))
        assert os.path.isfile(os.path.join(out, ".besser_recipe.json"))
        for folder in _INSTALLED:
            assert not os.path.exists(os.path.join(out, *folder)), folder
        assert not os.path.exists(sandbox_home(runner.temp_dir))
        entry = asyncio.run(current_runtime().registry.get(runner.run_id))
        assert entry is not None and os.path.isfile(entry.file_path)

    def test_a_resumable_run_drops_them_too_and_says_so_for_a_resume(self, monkeypatch):
        """Nothing in the editor resumes a packaged run; its checkpoint records the removal."""
        from besser.spec_driven_agent.state.checkpoint import load_checkpoint

        runner, out = self._run(monkeypatch, resumable=True)
        with open(os.path.join(runner.temp_dir, CHECKPOINT_FILENAME), "w", encoding="utf-8") as fh:
            json.dump({"schema_version": 1, "instructions": "x", "phase": "phase2"}, fh)

        asyncio.run(runner.release_disk())

        for folder in _INSTALLED:
            assert not os.path.exists(os.path.join(out, *folder)), folder
        assert not os.path.exists(sandbox_home(runner.temp_dir))
        assert load_checkpoint(runner.temp_dir).dependencies_removed is True

    @pytest.mark.parametrize("resume", [False, True])
    def test_a_failed_run_kept_for_resume_drops_them_too(self, tmp_path, resume):
        """A failed run is not in the registry, so release_disk never reaches it: only the
        24 h temp cleanup would have removed what it installed."""
        from besser.spec_driven_agent.state.checkpoint import load_checkpoint

        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
        workspace = tmp_path / "besser_llm_run"
        for folder in _INSTALLED:
            (workspace / "out" / os.path.join(*folder)).mkdir(parents=True)
        (workspace / "out" / "main.py").write_text("print('app')\n", encoding="utf-8")
        os.makedirs(os.path.join(sandbox_home(str(workspace)), ".npm"))
        (workspace / CHECKPOINT_FILENAME).write_text(
            json.dumps({"schema_version": 1, "instructions": "x", "phase": "phase2"}), encoding="utf-8")
        runner.temp_dir = str(workspace)
        if resume:
            # A resume that was accepted, ran and failed; one refused before that
            # changes nothing (test_harness_lifecycle.py, refused resume byte-identical).
            runner._resume_run_id = "an-interrupted-run"
            runner.resume_accepted = True

        runner._cleanup_temp_dir()

        assert runner.temp_dir == str(workspace)
        assert (workspace / "out" / "main.py").is_file()
        for folder in _INSTALLED:
            assert not (workspace / "out" / os.path.join(*folder)).exists(), folder
        assert not os.path.exists(sandbox_home(str(workspace)))
        assert load_checkpoint(str(workspace)).dependencies_removed is True


class TestRegistrySweep:
    def test_sweep_expires_entries_older_than_ttl(self):
        """Periodic sweep removes entries past their TTL and rmtrees their temp dirs."""
        import tempfile
        registry = runner_module.SmartRunRegistry()

        async def _test():
            tmp1 = tempfile.mkdtemp(prefix="besser_llm_test_")
            tmp2 = tempfile.mkdtemp(prefix="besser_llm_test_")
            try:
                # Entry 1: old enough to expire
                with open(os.path.join(tmp1, "a.txt"), "w") as fh:
                    fh.write("old")
                entry1 = runner_module.SmartRunEntry(
                    file_path=os.path.join(tmp1, "a.txt"),
                    file_name="a.txt",
                    is_zip=False,
                    temp_dir=tmp1,
                    created_at=time.time() - 10_000,  # 10000s ago
                )
                await registry.put("a" * 32, entry1)

                # Entry 2: fresh
                with open(os.path.join(tmp2, "b.txt"), "w") as fh:
                    fh.write("fresh")
                entry2 = runner_module.SmartRunEntry(
                    file_path=os.path.join(tmp2, "b.txt"),
                    file_name="b.txt",
                    is_zip=False,
                    temp_dir=tmp2,
                    created_at=time.time(),
                )
                await registry.put("b" * 32, entry2)

                # Trigger one sweep cycle manually by calling the inner logic
                # (we can't wait for periodic_sweep's sleep — too slow for a test).
                async with registry._lock:
                    now = time.time()
                    ttl = 1800
                    expired = [
                        (rid, e)
                        for rid, e in list(registry._entries.items())
                        if max(0.0, now - e.created_at) > ttl
                    ]
                    for rid, _ in expired:
                        registry._entries.pop(rid, None)
                for _, e in expired:
                    import shutil as _sh
                    _sh.rmtree(e.temp_dir, ignore_errors=True)

                # The old entry is gone; the fresh one remains
                assert "a" * 32 not in registry._entries
                assert "b" * 32 in registry._entries
                assert not os.path.isdir(tmp1)
                assert os.path.isdir(tmp2)
            finally:
                import shutil as _sh
                _sh.rmtree(tmp1, ignore_errors=True)
                _sh.rmtree(tmp2, ignore_errors=True)

        asyncio.run(_test())

    def test_sweep_handles_backwards_clock_movement(self):
        """An entry whose created_at is in the future (clock skew) is NOT
        considered expired immediately and does NOT live forever — it is
        treated as age 0 and expires normally once TTL elapses."""
        registry = runner_module.SmartRunRegistry()

        async def _test():
            import tempfile
            tmp = tempfile.mkdtemp(prefix="besser_llm_test_future_")
            try:
                entry = runner_module.SmartRunEntry(
                    file_path=os.path.join(tmp, "x.txt"),
                    file_name="x.txt",
                    is_zip=False,
                    temp_dir=tmp,
                    created_at=time.time() + 10_000,  # 10000s in the future!
                )
                await registry.put("c" * 32, entry)

                async with registry._lock:
                    now = time.time()
                    age = max(0.0, now - entry.created_at)
                # max(0, negative) == 0, so the entry is treated as age 0
                assert age == 0.0
            finally:
                runner_module._remove_run_dir(tmp)

        asyncio.run(_test())


class _BlockedOrchestrator(_FakeOrchestrator):
    """Inside a call that only a cancel pushed to the run's deadline ends."""

    started = threading.Event()
    stopped_by_cancel: Optional[bool] = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.deadline = Deadline(lambda: None)

    def run(self, instructions: str) -> str:
        type(self).started.set()
        type(self).stopped_by_cancel = self.deadline.wait(30)
        return super().run(instructions)


class TestCancelReachesTheWorker:
    def test_a_cancel_stops_the_call_in_flight_not_the_next_turn(self, monkeypatch):
        monkeypatch.setattr(runner_module, "LLMOrchestrator", _BlockedOrchestrator)
        monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
        _BlockedOrchestrator.started.clear()
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())

        async def scenario() -> float:
            frames = asyncio.create_task(_collect_frames(runner))
            assert await asyncio.to_thread(_BlockedOrchestrator.started.wait, 10)
            asked = time.monotonic()
            assert await current_runtime().active_runs.request_cancellation(runner.run_id)
            await frames
            return time.monotonic() - asked

        elapsed = asyncio.run(scenario())

        assert _BlockedOrchestrator.stopped_by_cancel is True
        assert elapsed < 5, f"the cancel took {elapsed:.1f}s to reach the running call"
