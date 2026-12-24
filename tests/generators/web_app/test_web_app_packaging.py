"""What a generated web app ships besides its pages.

The output carried leftovers of the project template it grew from (a test
with no test runner, an unused stylesheet, a lint configuration without the
linter), an agent chat widget in apps without an agent, a link to an icon that
does not exist, and no README telling how to run it.
"""
import asyncio
import io
import json
import os
import re
import zipfile

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import AgentComponent, Table
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator
from besser.utilities.provenance import get_besser_version
from besser.utilities.web_modeling_editor.backend.models import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.generation import generate_from_project


def _models(*extra_elements):
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    domain = DomainModel(name="Catalogue", types={book})
    screen = Screen(name="Home", description="Home", is_main_page=True,
                    view_elements={Text(name="welcome", content="Welcome"), *extra_elements})
    gui = GUIModel(name="CatalogueGUI", package="", versionCode="1", versionName="1.0",
                   modules={Module(name="M", screens={screen})}, description="")
    return domain, gui


def _generate(tmp_path, *extra_elements, **options):
    domain, gui = _models(*extra_elements)
    WebAppGenerator(model=domain, gui_model=gui, output_dir=str(tmp_path), **options).generate()
    return tmp_path


def _read(*parts):
    with open(os.path.join(*map(str, parts)), encoding="utf-8") as handle:
        return handle.read()


def test_the_app_has_a_readme_that_tells_how_to_run_it(tmp_path):
    out = _generate(tmp_path, app_name="Book_Catalogue")
    readme = _read(out, "README.md")

    assert readme.startswith("# Book Catalogue\n")
    assert "docker compose up --build" in readme
    assert "pip install -r requirements.txt" in readme and "python main_api.py" in readme
    assert "npm install" in readme and "npm run dev" in readme
    # The commands match what the generator ships.
    assert "uvicorn.run(app" in _read(out, "backend", "main_api.py")
    assert '"dev": "vite"' in _read(out, "frontend", "package.json")
    assert "agents/" not in readme


def test_the_backend_is_installed_in_a_virtual_environment(tmp_path):
    """The Python of Homebrew refuses to install packages outside one ("externally-managed-environment")."""
    out = _generate(tmp_path)
    steps = _read(out, "README.md").split("## Run it without Docker\n")[1]

    assert steps.split("```bash\n")[1].split("```")[0].splitlines() == [
        "cd backend", "python3 -m venv .venv", "source .venv/bin/activate", "pip install -r requirements.txt",
        "python main_api.py"]
    # Without activating: PowerShell runs no activation script unless its execution policy was changed.
    assert steps.split("```bat\n")[1].split("```")[0].splitlines() == [
        "cd backend", "py -m venv .venv", r".venv\Scripts\python -m pip install -r requirements.txt",
        r".venv\Scripts\python main_api.py"]
    # It goes neither into the user's repository nor into the image.
    assert ".venv/" in _read(out, ".gitignore").splitlines()
    assert "**/.venv" in _read(out, "backend", ".dockerignore").splitlines()


def test_the_api_is_titled_after_the_app(tmp_path):
    out = _generate(tmp_path, app_name="Book_Catalogue")

    assert "title='Book Catalogue API'," in _read(out, "backend", "main_api.py")


def test_without_an_app_name_the_app_is_titled_after_the_model(tmp_path):
    out = _generate(tmp_path)

    assert _read(out, "README.md").startswith("# Catalogue\n")
    assert "title='Catalogue API'," in _read(out, "backend", "main_api.py")
    assert "<title>Catalogue</title>" in _read(out, "frontend", "index.html")


def test_an_editor_default_never_names_the_app(tmp_path):
    """quizapplication@57f1cea (project New_Project, class diagram "Class Diagram 3"): 'Class_Diagram_3 API',
    Class_Diagram_3.db in database.py, sql_alchemy.py and docker-compose.yml, and the tab read "BESSER App"."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    domain = DomainModel(name="Class_Diagram_3", types={book})
    _, gui = _models()
    WebAppGenerator(model=domain, gui_model=gui, output_dir=str(tmp_path), app_name="New_Project").generate()

    assert _read(tmp_path, "README.md").startswith("# Generated app\n")
    assert "title='Generated app API'," in _read(tmp_path, "backend", "main_api.py")
    assert "<title>Generated app</title>" in _read(tmp_path, "frontend", "index.html")
    # The SQLite file keeps the model's name: renaming it would move an existing app's data.
    for path in (("backend", "database.py"), ("backend", "sql_alchemy.py"), ("docker-compose.yml",)):
        assert "sqlite:///./data/Class_Diagram_3.db" in _read(tmp_path, *path), path
    named = [("README.md",), ("backend", "main_api.py"), ("frontend", "index.html"), ("frontend", "README.md")]
    for path in named:
        text = _read(tmp_path, *path)
        for default in ("Class_Diagram", "Class Diagram", "New_Project", "New Project", "BESSER App"):
            assert default not in text, (path, default)


def test_a_project_name_left_at_the_default_gives_way_to_the_model_name(tmp_path):
    """rectracker@5a070bc: a reused class diagram named the app; with the project name left at
    New_Project the model's own name is the next best, never the project default."""
    out = _generate(tmp_path, app_name="New_Project")

    assert _read(out, "README.md").startswith("# Catalogue\n")
    assert "<title>Catalogue</title>" in _read(out, "frontend", "index.html")
    assert "sqlite:///./data/Catalogue.db" in _read(out, "backend", "database.py")


def test_the_page_names_its_generator_and_links_back_to_besser(tmp_path):
    """index.html carried only <meta name="description" content="Generated by BESSER"> and the app no visible mark."""
    out = _generate(tmp_path, app_name="Book_Catalogue")
    index = _read(out, "frontend", "index.html")
    app = _read(out, "frontend", "src", "App.tsx")

    assert f'<meta name="generator" content="BESSER {get_besser_version()}" />' in index
    assert "<title>Book Catalogue</title>" in index
    assert 'href="https://github.com/BESSER-PEARL/BESSER"' in app and "Built with BESSER" in app

    plain = _generate(tmp_path / "plain", built_with_besser=False)
    assert "Built with BESSER" not in _read(plain, "frontend", "src", "App.tsx")


def test_the_browser_tab_shows_the_app_name(tmp_path):
    out = _generate(tmp_path, app_name="Books & <More>")
    index = _read(out, "frontend", "index.html")

    assert "<title>Books &amp; &lt;More&gt;</title>" in index
    assert "favicon.ico" not in index and '<link rel="icon" href="data:," />' in index
    assert _read(out, "frontend", "README.md").startswith("# Books & <More> frontend\n")


def test_no_file_of_an_unused_toolchain_is_shipped(tmp_path):
    out = _generate(tmp_path)
    src = os.path.join(str(out), "frontend", "src")

    for leftover in ("App.test.tsx", "setupTests.ts", "reportWebVitals.ts", "App.css"):
        assert not os.path.exists(os.path.join(src, leftover)), leftover
    assert "reportWebVitals" not in _read(src, "index.tsx")
    package = json.loads(_read(out, "frontend", "package.json"))
    assert "eslintConfig" not in package
    unused = [name for name in package["dependencies"]
              if name.startswith("@testing-library/") or name in ("@types/jest", "web-vitals")]
    assert unused == []
    # Every import of the shipped sources still resolves to a shipped file or a dependency.
    assert "import './index.css';" in _read(src, "index.tsx") and os.path.exists(os.path.join(src, "index.css"))


def test_the_agent_widget_ships_only_with_an_agent_component(tmp_path):
    plain = _generate(tmp_path / "plain")
    widget = os.path.join("frontend", "src", "components", "AgentComponent.tsx")
    image = os.path.join("frontend", "public", "img", "agent_back.png")

    assert not os.path.exists(plain / widget) and not os.path.exists(plain / image)
    assert "VITE_AGENT_URL" not in _read(plain, "frontend", "README.md")

    chat = AgentComponent(name="helper", agent_name="Helper")
    with_agent = _generate(tmp_path / "agent", chat)

    assert os.path.exists(with_agent / widget) and os.path.exists(with_agent / image)
    assert "VITE_AGENT_URL=wss://agent.example.com" in _read(with_agent, "frontend", "README.md")
    assert 'import { AgentComponent } from "../components/AgentComponent";' in _read(
        with_agent, "frontend", "src", "pages", "Home.tsx")


def _unresolved_imports(src):
    """``file: import`` for each relative import of the shipped sources that names no shipped file."""
    unresolved = []
    for path in sorted(src.rglob("*.ts*")):
        for target in re.findall(r"""^(?:import|export)\b[^;]*?["'](\.[^"']+)["'];""", path.read_text(encoding="utf-8"), re.M):
            base = path.parent / target
            if not any(candidate.is_file() for candidate in (
                    base, *(base.with_name(base.name + suffix) for suffix in (".ts", ".tsx")), base / "index.ts")):
                unresolved.append(f"{path.relative_to(src)}: {target}")
    return unresolved


@pytest.mark.parametrize("elements, has_table", [((), False), ((Table(name="books"),), True)])
def test_every_import_of_the_shipped_sources_resolves(tmp_path, elements, has_table):
    """An app without a table shipped TableBlock.tsx without the table component it imports: a type check
    failed, and the Spec-Driven Agent's validation blocked untouched generator output."""
    src = _generate(tmp_path, *elements) / "frontend" / "src"

    assert _unresolved_imports(src) == []
    assert (src / "components" / "runtime" / "TableBlock.tsx").exists() == has_table
    assert (src / "components" / "table" / "TableComponent.tsx").exists() == has_table


@pytest.fixture
def _isolate_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_the_editor_passes_the_project_name(_isolate_cwd):
    class_model = {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "assessments": {},
                   "nodes": [{"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                              "data": {"name": "Book", "stereotype": None, "attributes": [], "methods": []}}]}
    gui_model = {"pages": [{"id": "home", "name": "Home", "frames": [{"component": {
        "type": "wrapper", "components": [{"tagName": "p", "content": "Welcome"}]}}]}], "styles": []}
    project = ProjectInput(
        id="p1", type="Project", name="Reading_List", createdAt="2026-01-01T00:00:00Z",
        currentDiagramType="GUINoCodeDiagram",
        diagrams={
            "ClassDiagram": [{"id": "d1", "title": "Class Diagram", "model": class_model}],
            "GUINoCodeDiagram": [{"id": "d2", "title": "GUI Diagram", "model": gui_model}],
        },
        settings={"generator": "web_app", "config": {}},
    )

    generation = asyncio.run(generate_from_project(project))

    with zipfile.ZipFile(io.BytesIO(generation.output.content.getvalue())) as archive:
        assert "<title>Reading List</title>" in archive.read("frontend/index.html").decode("utf-8")
        assert archive.read("README.md").decode("utf-8").startswith("# Reading List\n")
        assert "title='Reading List API'," in archive.read("backend/main_api.py").decode("utf-8")
