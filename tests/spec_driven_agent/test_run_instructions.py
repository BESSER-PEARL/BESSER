"""Every output says how to run it.

The two-service writer of ``ensure_frontend_scaffold`` writes a README only for
a FastAPI backend beside a Vite frontend with no Docker files. A backend on its
own, or an app started by one Compose file, reached the user with no word on
how to start it. The commands asserted here are read back from the output.
"""
import re

import pytest

from besser.spec_driven_agent.repair.scaffold_repair import (
    README_MARKER, ensure_frontend_scaffold, ensure_run_instructions,
)
from tests.spec_driven_agent.test_frontend_scaffold_repair import _MAIN_API_PY, _flat_app


def _backend(root, entry="main_api.py", source=_MAIN_API_PY):
    backend = root / "backend"
    backend.mkdir(parents=True)
    (backend / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
    (backend / entry).write_text(source, encoding="utf-8")
    return backend


def _commands(readme):
    return [line for block in re.findall(r"```bash\n(.*?)```", readme, re.DOTALL)
            for line in block.strip().splitlines()]


def test_a_backend_on_its_own_gets_a_readme_with_its_commands(tmp_path):
    backend = _backend(tmp_path)

    assert ensure_run_instructions(str(tmp_path), app_name="Order Desk") == ["README.md"]
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    commands = _commands(readme)

    assert readme.splitlines()[0] == "# Order Desk"
    assert commands[0] == "cd backend" and (tmp_path / "backend").is_dir()
    assert "python -m venv .venv" in commands
    assert "pip install -r requirements.txt" in commands and (backend / "requirements.txt").is_file()
    assert commands[-1] == "python main_api.py"
    assert "http://localhost:8000/docs" in readme
    assert "python -m uvicorn main_api:app --port 8080" in readme


def test_the_port_is_the_one_the_entry_file_serves_on(tmp_path):
    _backend(tmp_path, source=_MAIN_API_PY.replace("port=8000", "port=8100"))
    ensure_run_instructions(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert _commands(readme)[-1] == "python main_api.py"
    assert "http://localhost:8100/docs" in readme and "localhost:8000" not in readme


def test_an_entry_that_does_not_run_itself_is_started_with_uvicorn(tmp_path):
    _backend(tmp_path, entry="server.py", source="from fastapi import FastAPI\napp = FastAPI()\n")
    ensure_run_instructions(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert _commands(readme)[-1] == "python -m uvicorn server:app --port 8000"
    assert "http://localhost:8000/docs" in readme


def test_a_backend_at_the_output_root_needs_no_cd(tmp_path):
    (tmp_path / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    (tmp_path / "main_api.py").write_text(_MAIN_API_PY, encoding="utf-8")
    ensure_run_instructions(str(tmp_path))
    commands = _commands((tmp_path / "README.md").read_text(encoding="utf-8"))

    assert not [line for line in commands if line.startswith("cd ")]
    assert commands[-1] == "python main_api.py"


def test_an_existing_readme_is_kept(tmp_path):
    _backend(tmp_path)
    (tmp_path / "readme.md").write_text("mine\n", encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path)) == []
    assert not (tmp_path / "README.md").exists() or (tmp_path / "README.md").read_text(encoding="utf-8") == "mine\n"


def test_the_two_service_readme_is_unchanged(tmp_path):
    _flat_app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    before = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path)) == []
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == before


def test_a_frontend_the_two_service_writer_skipped_gets_no_backend_only_readme(tmp_path):
    """Instructions for half an app would read as the whole of it."""
    frontend = _flat_app(tmp_path)
    (frontend / "Dockerfile").write_text("FROM node:22\n", encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path)) == []


_COMPOSE = """\
services:
  frontend:
    build:
      context: ./frontend
      args:
        VITE_API_URL: http://localhost:8000
    ports:
      - "3000:3000"
  backend:
    build: ./backend
    ports:
      - "127.0.0.1:8000:8000"
  worker:
    build: ./worker
    ports:
      - "9000"
"""


def test_an_app_started_by_one_compose_file_gets_its_commands_and_addresses(tmp_path):
    app = tmp_path / "web_app"
    _backend(app)
    (app / "frontend").mkdir()
    (app / "docker-compose.yml").write_text(_COMPOSE, encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path), app_name="Book Shelf") == ["README.md"]
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert readme.splitlines()[0] == "# Book Shelf"
    assert _commands(readme) == ["cd web_app", "docker compose up --build"]
    assert "| frontend | http://localhost:3000 |" in readme
    assert "| backend | http://localhost:8000 |" in readme
    assert "worker" not in readme  # publishes no fixed port
    assert "`web_app/docker-compose.yml`" in readme and "VITE_API_URL" in readme


def test_a_later_run_rewrites_the_readme_besser_wrote(tmp_path):
    """Run 1 delivers a backend; a modify run adds a frontend. The README must describe both."""
    _backend(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    assert "A FastAPI backend (`backend/`):" in (tmp_path / "README.md").read_text(encoding="utf-8")

    _flat_app(tmp_path, with_backend=False)
    ensure_frontend_scaffold(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert "and a React + Vite frontend (`frontend/`)" in readme
    assert "docker compose up --build" in readme and "cd frontend" in _commands(readme)
    ensure_frontend_scaffold(str(tmp_path))
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == readme


def test_a_readme_without_besser_s_line_is_never_touched(tmp_path):
    _backend(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    own = "\n".join(line for line in text.splitlines() if "<!--" not in line) + "\nmy notes\n"
    (tmp_path / "README.md").write_text(own, encoding="utf-8")

    _flat_app(tmp_path, with_backend=False)
    ensure_frontend_scaffold(str(tmp_path))
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == own


def test_a_backend_beside_another_frontend_app_gets_no_half_readme(tmp_path):
    _backend(tmp_path)
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text('{"dependencies": {"next": "14"}}', encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path)) == []
    assert not (tmp_path / "README.md").exists()


def test_an_entry_module_python_cannot_import_gets_no_readme(tmp_path):
    _backend(tmp_path, entry="main-api.py", source="from fastapi import FastAPI\napp = FastAPI()\n")
    assert ensure_run_instructions(str(tmp_path)) == []


_COMPOSE_WITH_STORES = """\
services:
  web:
    build: ./web
    ports:
      - "${WEB_PORT:-3000}:80"
  api:
    build: ./backend
    ports: ["8000:8000"]
  db:
    image: postgres:16
    ports: ["5432:5432"]
  cache:
    image: redis:7
    ports: ["6379:6379"]
"""


def test_the_compose_table_lists_the_app_s_own_services(tmp_path):
    (tmp_path / "docker-compose.yml").write_text(_COMPOSE_WITH_STORES, encoding="utf-8")
    ensure_run_instructions(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert "| web | http://localhost:3000 |" in readme and "| api | http://localhost:8000 |" in readme
    assert "5432" not in readme and "6379" not in readme


def test_a_compose_file_compose_cannot_read_gets_no_readme(tmp_path):
    (tmp_path / "docker-compose.yml").write_text("services: [web, api\n", encoding="utf-8")
    assert ensure_run_instructions(str(tmp_path)) == []


def test_a_rewrite_keeps_the_name_an_edit_gave_the_readme(tmp_path):
    """An edit renamed the app in the README BESSER wrote; the next rewrite took the project's name
    again and undid the rename the user asked for."""
    _backend(tmp_path)
    ensure_run_instructions(str(tmp_path), app_name="Order Desk")
    readme = tmp_path / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("# Order Desk", "# Order Hub", 1), encoding="utf-8")
    (tmp_path / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path), app_name="Order Desk") == ["README.md"]
    text = readme.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# Order Hub" and "http://localhost:8100/docs" in text


def test_a_readme_with_the_neutral_name_takes_the_project_s_name(tmp_path):
    root = tmp_path / "besser_llm_run"  # a run folder names no app
    _backend(root)
    ensure_run_instructions(str(root))
    assert (root / "README.md").read_text(encoding="utf-8").splitlines()[0] == "# Generated app"

    ensure_run_instructions(str(root), app_name="Order Desk")
    assert (root / "README.md").read_text(encoding="utf-8").splitlines()[0] == "# Order Desk"


def _readme_named(root, name):
    _backend(root)
    ensure_run_instructions(str(root), app_name=name)
    return root / "README.md"


def test_renaming_the_project_renames_the_readme_the_previous_run_wrote(tmp_path):
    """Review of ef9f2fe9a: every heading other than the neutral one was kept, so renaming the
    project in the editor no longer renamed the README BESSER owns."""
    readme = _readme_named(tmp_path, "Order Desk")

    assert ensure_run_instructions(str(tmp_path), app_name="Order Hub", previous_app_name="Order Desk") == [
        "README.md"]
    assert readme.read_text(encoding="utf-8").splitlines()[0] == "# Order Hub"


def test_a_heading_someone_edited_stays_when_the_project_is_renamed(tmp_path):
    readme = _readme_named(tmp_path, "Order Desk")
    readme.write_text(readme.read_text(encoding="utf-8").replace("# Order Desk", "# Desk Pro", 1), encoding="utf-8")

    ensure_run_instructions(str(tmp_path), app_name="Order Hub", previous_app_name="Order Desk")
    assert readme.read_text(encoding="utf-8").splitlines()[0] == "# Desk Pro"


def test_an_edit_run_passes_the_name_its_seed_recorded_to_the_readme_rewrite(tmp_path):
    """The orchestrator reads the seed's app name and its build repair renames the README with the project."""
    import json

    from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator

    root = tmp_path
    readme = _readme_named(root, "Order Desk")  # the seed is in the workspace before the run starts
    orch = _build_orchestrator(tmp_path)
    (root / ".besser_recipe.json").write_text(json.dumps({"run": {"app_name": {
        "name": "Order Desk", "source": "project"}}}), encoding="utf-8")
    orch._seed_generator_files_from_recipe()
    orch._source_project_export = {"name": "Order Hub"}

    orch._repair_build_configuration()

    assert readme.read_text(encoding="utf-8").splitlines()[0] == "# Order Hub"


# ------------------------------------------------------- a README the run's agent rewrote

_AGENTS_README = "# Order Desk\n\nInstall the desktop app from `installer/`, then start the backend.\n"


def _run_on(root, name="Order Desk"):
    """A run started on ``root`` as it is now."""
    from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator

    orch = _build_orchestrator(root)
    orch._source_project_export = {"name": name}
    return orch


@pytest.mark.parametrize("marker", [README_MARKER, ""], ids=["marker kept", "marker dropped"])
def test_a_readme_the_agent_rewrote_is_not_replaced(tmp_path, marker):
    """Production run bf3e7b1d: the agent read the README, rewrote it around the app it built and kept
    the last line; the next check wrote the run instructions over it."""
    readme = _readme_named(tmp_path, "Order Desk")
    orch = _run_on(tmp_path)
    readme.write_text(_AGENTS_README + (f"\n{marker}\n" if marker else ""), encoding="utf-8")

    orch._repair_build_configuration()
    assert readme.read_text(encoding="utf-8") == _AGENTS_README

    # Nor by a later run, which started from it.
    _run_on(tmp_path, "Order Hub")._repair_build_configuration()
    assert readme.read_text(encoding="utf-8") == _AGENTS_README


def test_a_small_edit_of_the_agent_stays_too(tmp_path):
    readme = _readme_named(tmp_path, "Order Desk")
    orch = _run_on(tmp_path)
    readme.write_text(readme.read_text(encoding="utf-8").replace("## Run it", "Print labels with F8.\n\n## Run it", 1),
                      encoding="utf-8")
    (tmp_path / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")
    orch._repair_build_configuration()
    assert "Print labels with F8." in readme.read_text(encoding="utf-8")


def test_a_readme_the_agent_only_renamed_still_follows_the_output(tmp_path):
    readme = _readme_named(tmp_path, "Order Desk")
    orch = _run_on(tmp_path)
    readme.write_text(readme.read_text(encoding="utf-8").replace("# Order Desk", "# Desk Pro", 1), encoding="utf-8")
    (tmp_path / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")
    orch._repair_build_configuration()
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Desk Pro\n") and "http://localhost:8100/docs" in text and README_MARKER in text


def test_bessers_own_readme_is_refreshed_on_every_check_of_a_run(tmp_path):
    """Also after a rollback put back the README of an earlier check."""
    orch = _run_on(tmp_path)
    _backend(tmp_path)
    readme, main = tmp_path / "README.md", tmp_path / "backend" / "main_api.py"
    orch._repair_build_configuration()
    first = readme.read_text(encoding="utf-8")
    main.write_text(_MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")
    orch._repair_build_configuration()
    assert "http://localhost:8100/docs" in readme.read_text(encoding="utf-8")

    readme.write_text(first, encoding="utf-8")
    main.write_text(_MAIN_API_PY.replace("port=8000", "port=8200"), encoding="utf-8")
    orch._repair_build_configuration()
    assert "http://localhost:8200/docs" in readme.read_text(encoding="utf-8")

    main.unlink()
    orch._repair_build_configuration()
    assert not readme.exists()  # no run instructions fit any more


def test_a_rolled_back_rewrite_leaves_the_readme_bessers(tmp_path):
    readme = _readme_named(tmp_path, "Order Desk")
    orch = _run_on(tmp_path)
    assert orch._create_snapshot()
    readme.write_text(_AGENTS_README + f"\n{README_MARKER}\n", encoding="utf-8")
    orch._repair_build_configuration()
    assert orch._restore_snapshot()
    (tmp_path / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")
    orch._repair_build_configuration()
    text = readme.read_text(encoding="utf-8")
    assert README_MARKER in text and "http://localhost:8100/docs" in text


def test_a_resumed_run_keeps_the_readme_the_interrupted_attempt_wrote(tmp_path, simple_library_book_model):
    """The resumed run starts on the agent's README: what is on disk then is not what BESSER wrote."""
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from tests.spec_driven_agent.test_resume import _ScriptedClient, _end_turn, _tool_use

    class _Crasher(_ScriptedClient):
        def chat(self, *args, **kwargs):
            reply = super().chat(*args, **kwargs)
            if len(self.calls) >= 2:
                raise RuntimeError("crash")
            return reply

    def run(client):
        return LLMOrchestrator(llm_client=client, domain_model=simple_library_book_model,
                               output_dir=str(tmp_path), max_turns=10, use_streaming=False)

    written = _AGENTS_README + f"\n{README_MARKER}\n"
    run(_Crasher([_tool_use("c1", "write_file", path="README.md", content=written), _tool_use("c2")])).run("Build it")
    (tmp_path / "README.md").write_text(written, encoding="utf-8")  # as before any check ran

    run(_ScriptedClient([_end_turn()])).resume("Build it")
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == _AGENTS_README


@pytest.mark.parametrize("calls", [
    [{"tool": "write_file", "input": {"path": "README.md"}, "success": True, "rolled_back": True}],
    [{"tool": "modify_file", "input": {"path": "README.md"}, "success": True}],
], ids=["rewrite rolled back", "heading renamed"])
def test_a_resumed_run_still_refreshes_bessers_readme(tmp_path, simple_library_book_model, calls):
    """The log names a write of the README; what is on disk is the text BESSER wrote."""
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from tests.spec_driven_agent.test_resume import _ScriptedClient, _end_turn

    def run():
        return LLMOrchestrator(llm_client=_ScriptedClient([_end_turn()]), domain_model=simple_library_book_model,
                               output_dir=str(tmp_path), max_turns=10, use_streaming=False)

    first = run()
    backend = _backend(tmp_path)
    first._repair_build_configuration()
    first._instructions = "Build it"
    first._project_fingerprint = first._compute_project_fingerprint("Build it")
    first.tool_calls_log = calls
    first._save_checkpoint_for_turn(turn=1, messages=[], instructions="Build it")
    (backend / "main_api.py").write_text(_MAIN_API_PY.replace("port=8000", "port=8100"), encoding="utf-8")

    run().resume("Build it")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert README_MARKER in text and "http://localhost:8100/docs" in text


def _generated_backend_at_the_root(root, model):
    from besser.generators.backend import BackendGenerator

    BackendGenerator(model, output_dir=str(root)).generate()
    readme = root / "README.md"
    assert readme.read_text(encoding="utf-8").startswith("# ")
    return readme


def test_the_readme_of_a_generated_backend_gives_way_to_the_run_instructions(tmp_path, simple_library_book_model):
    readme = _generated_backend_at_the_root(tmp_path, simple_library_book_model)

    assert ensure_run_instructions(str(tmp_path), app_name="Shop") == ["README.md"]
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Shop\n") and text.rstrip().endswith(README_MARKER)
    assert "main_api" in _commands(text)[-1]
    assert ensure_run_instructions(str(tmp_path), app_name="Shop") == []


def test_a_run_on_a_generated_backend_owns_its_readme_until_the_agent_rewrites_it(tmp_path, simple_library_book_model):
    from besser.generators.generated_header import README_MARKER as generator_marker

    readme = _generated_backend_at_the_root(tmp_path, simple_library_book_model)
    generated = readme.read_text(encoding="utf-8")
    _run_on(tmp_path, "Shop")._repair_build_configuration()
    assert readme.read_text(encoding="utf-8").startswith("# Shop\n")

    readme.write_text(generated, encoding="utf-8")
    orch = _run_on(tmp_path, "Shop")
    readme.write_text(_AGENTS_README + f"\n{generator_marker}\n", encoding="utf-8")
    orch._repair_build_configuration()
    assert readme.read_text(encoding="utf-8") == _AGENTS_README


def test_a_users_readme_beside_a_generated_backend_is_kept(tmp_path, simple_library_book_model):
    readme = _generated_backend_at_the_root(tmp_path, simple_library_book_model)
    readme.write_text("# Ours\n", encoding="utf-8")

    assert ensure_run_instructions(str(tmp_path), app_name="Shop") == []
    assert readme.read_text(encoding="utf-8") == "# Ours\n"
