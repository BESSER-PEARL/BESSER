"""Checking a file of blank lines, or an unfinished one, takes time in proportion to its size.

Every run of a server is checked in a thread of the one server process, and a regular expression
holds the interpreter lock while it searches: a slow one stops every other run, and the cancel button.
"""
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.agent.design_system import design_system_section
from besser.spec_driven_agent.agent.prompt_builder import build_endpoint_manifest
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.repair.scaffold_repair import _dockerignore_for
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.frontend_contract import _has_use_server_directive

_REACT = '{"dependencies": {"react": "18", "vite": "5"}}'


class _NoModel:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **_kwargs):
        raise AssertionError("no model call")


@pytest.mark.parametrize("name, head, beside", [
    ("api/Dockerfile", "FROM scratch\n", {}),
    ("main.py", "", {}),
    ("web/src/App.jsx", "", {"web/package.json": _REACT}),
    ("web/src/api.ts", "", {"web/package.json": _REACT}),
    ("web/index.html", "", {"web/package.json": _REACT}),
    ("svc/src/main/java/A.java", "", {"svc/pom.xml": "<project/>"}),
    ("svc/src/main/kotlin/A.kt", "", {"svc/pom.xml": "<project/>"}),
    ("docker-compose.yml", "", {}),
    ("requirements.txt", "", {}),
])
def test_the_whole_check_of_a_project(tmp_path, assert_scales_linearly, name, head, beside):
    made = iter(range(10_000))

    def check(size):
        workspace = tmp_path / str(next(made))
        for path, text in {**beside, name: head + "\n" * size}.items():
            file = workspace / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        orchestrator = LLMOrchestrator(
            llm_client=_NoModel(), domain_model=DomainModel(name="M", types={Class(name="A")}),
            output_dir=str(workspace), enable_tracing=False, enable_checkpointing=False)
        return orchestrator._collect_validation_issues

    assert_scales_linearly(check, 12_000, repeats=1)


@pytest.mark.parametrize("edit", [
    lambda blank: ("modify_file", {"old_text": "key: 1", "new_text": "key: 2"}),
    # The first and the last line change, and a line is added among equal ones.
    lambda blank: ("write_file", {"content": "top: 2\n" + blank + "\nkey: 2\n"}),
], ids=["one line", "both ends"])
def test_an_edit_of_a_file_with_mixed_line_endings(tmp_path, assert_scales_linearly, edit):
    made = iter(range(10_000))

    def make(size):
        workspace = tmp_path / str(next(made))
        workspace.mkdir()
        blank = "\n" * size
        (workspace / "a.yml").write_bytes(b"top: 1\n" + blank.encode() + b"key: 1\r\n")
        executor = ToolExecutor(workspace=str(workspace))
        executor.execute_typed("read_file", {"path": "a.yml"})
        tool, arguments = edit(blank)

        def work():
            result = executor.execute_typed(tool, {"path": "a.yml", **arguments}).payload
            assert "error" not in result, result
        return work

    assert_scales_linearly(make, 500, repeats=1)


def _stylesheet(tmp_path, tail):
    def make(size):
        folder = tmp_path / str(size) / "src"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "design.css").write_text(".btn { color: red }\n" + (tail * size)[:size], encoding="utf-8")
        return lambda: design_system_section(str(folder.parent))
    return make


@pytest.mark.parametrize("tail", ["\n", "words ", "/*"])
def test_the_design_section_of_an_unfinished_stylesheet(tmp_path, assert_scales_linearly, tail):
    assert_scales_linearly(_stylesheet(tmp_path, tail), 4_000, repeats=1)


def test_the_route_list_of_a_blank_main(tmp_path, assert_scales_linearly):
    def make(size):
        backend = tmp_path / str(size)
        (backend / "routers").mkdir(parents=True, exist_ok=True)
        (backend / "routers" / "item.py").write_text(
            "from fastapi import APIRouter\nrouter = APIRouter()\n@router.get('/item/')\ndef items(): ...\n")
        (backend / "main.py").write_text(
            "from fastapi import FastAPI\n" + "\n" * size + "app = FastAPI()\n", encoding="utf-8")
        return lambda: build_endpoint_manifest(str(backend))

    assert_scales_linearly(make, 4_000, repeats=1)


def test_a_maven_file_of_unclosed_dependencies(tmp_path, assert_scales_linearly):
    def make(size):
        module = tmp_path / str(size)
        module.mkdir(exist_ok=True)
        (module / "pom.xml").write_text("<dependency>" * size, encoding="utf-8")
        return lambda: toolchain._kotlin_module_has_external_deps(str(module))

    assert_scales_linearly(make, 2_000, repeats=1)


def test_what_the_patterns_find_is_unchanged(tmp_path):
    assert "**/node_modules" in _dockerignore_for("FROM node\n\n\n  RUN npm ci\n\n\t COPY . .\n")
    assert _dockerignore_for("FROM scratch\n\n\n  COPY a b\n") == ""

    assert _has_use_server_directive("a.ts", "\n\n  'use server';\n")
    assert _has_use_server_directive("a.ts", "async function f() { 'use server'; }\n")
    assert _has_use_server_directive("a.ts", "async function f() {\n\n  'use server'\n}\n")
    assert not _has_use_server_directive("a.ts", "// 'use server'\nconst a = 1;\n")

    (tmp_path / "pom.xml").write_text(
        "<project><dependencyManagement/><dependencies>\n<dependency>\n<groupId>org.x</groupId>\n</dependency>"
        "</dependencies></project>", encoding="utf-8")
    assert toolchain._kotlin_module_has_external_deps(str(tmp_path))
    (tmp_path / "pom.xml").write_text(
        "<project><groupId>me</groupId><dependencies><dependency><groupId>org.jetbrains.kotlin</groupId>"
        "<artifactId>kotlin-stdlib</artifactId></dependency></dependencies></project>", encoding="utf-8")
    assert not toolchain._kotlin_module_has_external_deps(str(tmp_path))

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "design.css").write_text(
        "/* .old { } */\n@media print { .card { a: b } }\n.btn.primary, .link { color: red }\n.nav > .item { }\n",
        encoding="utf-8")
    section = design_system_section(str(tmp_path))
    assert "`btn` (+primary)" in section and "`card`" in section and "`link`" in section and "`nav`" in section
    assert "old" not in section
