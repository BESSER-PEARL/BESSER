"""Every ``generate_*`` tool runs through one path built from its registry entry.

Pinned before the 19 hand-written ``_gen_*`` handlers were deleted: each tool
writes exactly the bytes its generator writes when called the way the handler
called it (``_HANDLER_CALLS`` below is that record), in the same folder, with the
same result. A generator that raises part-way used to leave its files behind,
outside ``_generator_files``, where attribution later credited them to the model;
now the folder is put back as it was.
"""

from __future__ import annotations

import importlib.util
import os
import re

import pytest

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel
from besser.BUML.metamodel.quantum import ClassicalRegister, HadamardGate, Measurement, QuantumCircuit
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.registry import agent_tools
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.constants import _APPLICATION_OUTPUT_DIRS
from tests.bpmn_models import _gateway_model
from tests.generators.regenerable_builders import _agent, _editor_models, _network

_DEFAULT_METHODS = ["GET", "POST", "PUT", "DELETE"]


def _object_model():
    name = Property(name="name", type=StringType)
    person = Class(name="Person", attributes={name})
    DomainModel(name="People", types={person})
    alice = Object(name="alice", classifier=person,
                   slots=[AttributeLink(attribute=name, value=DataValue(classifier=StringType, value="Alice"))])
    return ObjectModel(name="Objects", objects={alice})


def _circuit():
    circuit = QuantumCircuit("Circuit", qubits=1)
    circuit.add_creg(ClassicalRegister("c", 1))
    circuit.add_operation(HadamardGate(target_qubit=0))
    circuit.add_operation(Measurement(target_qubit=0, output_bit=0))
    return circuit


@pytest.fixture(scope="module")
def models():
    domain, gui = _editor_models()
    return {"domain_model": domain, "gui_model": gui, "agent_model": _agent(), "quantum_circuit": _circuit(),
            "object_model": _object_model(), "bpmn_model": _gateway_model(), "nn_model": _network(),
            "app_name": "Book_Shelf"}


# How each deleted handler called its generator: (folder, call(models, args, out)).
# The call builds the generator and runs it exactly as the handler did.
def _new(cls_path, **kwargs):
    module, _, name = cls_path.partition(":")
    return getattr(importlib.import_module(module), name)(**kwargs)


def _run(cls_path, generate_kwargs=None, **kwargs):
    _new(cls_path, **kwargs).generate(**(generate_kwargs or {}))


_HANDLER_CALLS = {
    "generate_pydantic": ("pydantic", lambda m, a, out: _run(
        "besser.generators.pydantic_classes:PydanticGenerator", model=m["domain_model"], output_dir=out,
        backend=a.get("backend", False), nested_creations=a.get("nested_creations", False))),
    "generate_sqlalchemy": ("sqlalchemy", lambda m, a, out: _run(
        "besser.generators.sql_alchemy:SQLAlchemyGenerator", {"dbms": a.get("dbms", "sqlite")},
        model=m["domain_model"], output_dir=out)),
    "generate_fastapi_backend": ("backend", lambda m, a, out: _run(
        "besser.generators.backend:BackendGenerator", model=m["domain_model"], output_dir=out,
        http_methods=a.get("http_methods", _DEFAULT_METHODS))),
    "generate_django": ("django", lambda m, a, out: _run(
        "besser.generators.django:DjangoGenerator", model=m["domain_model"],
        project_name=a.get("project_name", "myproject"), app_name=a.get("app_name", "myapp"),
        gui_model=m["gui_model"], output_dir=out)),
    "generate_python_classes": ("python", lambda m, a, out: _run(
        "besser.generators.python_classes:PythonGenerator", model=m["domain_model"], output_dir=out)),
    "generate_qiskit": ("qiskit", lambda m, a, out: _run(
        "besser.generators.qiskit.qiskit_generator:QiskitGenerator", model=m["quantum_circuit"], output_dir=out,
        backend_type=a.get("backend_type", "aer_simulator"), shots=int(a.get("shots", 1024)))),
    "generate_supabase": ("supabase", lambda m, a, out: _run(
        "besser.generators.supabase.supabase_generator:SupabaseGenerator", model=m["domain_model"],
        output_dir=out, user_root=a.get("user_root", "User"))),
    "generate_json_object": ("json_object", lambda m, a, out: _run(
        "besser.generators.json.json_object_generator:JSONObjectGenerator", model=m["object_model"],
        output_dir=out)),
    "generate_baf": ("baf", lambda m, a, out: _run(
        "besser.generators.agents.baf_generator:BAFGenerator", model=m["agent_model"], output_dir=out)),
    "generate_bpmn": ("bpmn", lambda m, a, out: _run(
        "besser.generators.bpmn.bpmn_generator:BPMNGenerator", model=m["bpmn_model"], output_dir=out)),
    "generate_pytorch": ("pytorch", lambda m, a, out: _run(
        "besser.generators.nn.pytorch.pytorch_code_generator:PytorchGenerator", model=m["nn_model"],
        output_dir=out, generation_type=a.get("generation_type", "subclassing"))),
    "generate_tensorflow": ("tensorflow", lambda m, a, out: _run(
        "besser.generators.nn.tf.tf_code_generator:TFGenerator", model=m["nn_model"], output_dir=out,
        generation_type=a.get("generation_type", "subclassing"))),
    "generate_java_classes": ("java", lambda m, a, out: _run(
        "besser.generators.java_classes:JavaGenerator", model=m["domain_model"], output_dir=out)),
    "generate_sql": ("sql", lambda m, a, out: _run(
        "besser.generators.sql:SQLGenerator", model=m["domain_model"], output_dir=out)),
    "generate_json_schema": ("jsonschema", lambda m, a, out: _run(
        "besser.generators.json:JSONSchemaGenerator", model=m["domain_model"], output_dir=out,
        mode=a.get("mode", "regular"))),
    "generate_rest_api": ("rest_api", lambda m, a, out: _run(
        "besser.generators.rest_api:RESTAPIGenerator", model=m["domain_model"], output_dir=out,
        http_methods=a.get("http_methods", _DEFAULT_METHODS))),
    "generate_react": ("react", lambda m, a, out: _run(
        "besser.generators.react:ReactGenerator", model=m["domain_model"], gui_model=m["gui_model"],
        output_dir=out, app_name=m["app_name"])),
    # The GUI uses no agent, so the handler left the project's agent out.
    "generate_web_app": ("web_app", lambda m, a, out: _run(
        "besser.generators.web_app:WebAppGenerator", model=m["domain_model"], gui_model=m["gui_model"],
        output_dir=out, agent_model=None, agent_config=None, app_name=m["app_name"])),
    "generate_rdf": ("rdf", lambda m, a, out: _run(
        "besser.generators.rdf:RDFGenerator", model=m["domain_model"], output_dir=out)),
}
# Only these four handlers returned their modification guide.
_RETURNS_GUIDE = {"generate_pydantic", "generate_sqlalchemy", "generate_fastapi_backend", "generate_django"}

# Each tool with options runs once with none and once with every option off its default.
_NON_DEFAULT_ARGS = {
    "generate_pydantic": {"backend": True, "nested_creations": True},
    "generate_sqlalchemy": {"dbms": "postgresql"},
    "generate_fastapi_backend": {"http_methods": ["GET", "PATCH"]},
    "generate_django": {"project_name": "shelfsite", "app_name": "shelfapp"},
    "generate_qiskit": {"backend_type": "fake_backend", "shots": "2048"},
    "generate_supabase": {"user_root": "Guest"},
    "generate_pytorch": {"generation_type": "sequential"},
    "generate_tensorflow": {"generation_type": "sequential"},
    "generate_json_schema": {"mode": "smart_data"},
    "generate_rest_api": {"http_methods": ["GET"]},
}
_CASES = [(tool, {}) for tool in _HANDLER_CALLS] + list(_NON_DEFAULT_ARGS.items())


# django-admin startproject writes a random key into settings.py on every call.
_DJANGO_SECRET_KEY = re.compile(rb"^SECRET_KEY = .*$", re.MULTILINE)


def _tree(folder: str) -> dict[str, bytes]:
    files = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                files[os.path.relpath(path, folder).replace(os.sep, "/")] = handle.read()
    return files


def _comparable(files: dict[str, bytes]) -> dict[str, bytes]:
    return {rel: _DJANGO_SECRET_KEY.sub(b"SECRET_KEY = <random>", data) for rel, data in files.items()}


def test_the_pin_covers_every_generator_tool():
    assert set(_HANDLER_CALLS) == {tool.name for tool in agent_tools()}


def test_application_folders_agree_with_the_registry():
    by_name = {tool.name: tool for tool in agent_tools()}
    for name, folder in _APPLICATION_OUTPUT_DIRS.items():
        assert by_name[name].output_dir == folder
    for name, (folder, _) in _HANDLER_CALLS.items():
        assert by_name[name].output_dir == folder


@pytest.mark.parametrize("tool, args", _CASES, ids=[f"{t}-{'options' if a else 'defaults'}" for t, a in _CASES])
def test_a_generator_tool_writes_what_its_handler_wrote(tmp_path, models, tool, args):
    if tool == "generate_django" and not importlib.util.find_spec("django"):
        pytest.skip("DjangoGenerator runs python -m django startproject")
    folder, call = _HANDLER_CALLS[tool]
    workspace, direct = tmp_path / "run", tmp_path / "direct"
    workspace.mkdir()
    executor = ToolExecutor(workspace=str(workspace), **models)

    result = executor.execute_typed(tool, dict(args))

    assert result.status == "ok", result.payload
    call(models, args, str(direct / folder))
    expected = _comparable(_tree(str(direct / folder)))
    assert expected, "the direct call wrote nothing"
    assert _comparable(_tree(str(workspace / folder))) == expected
    assert list(result.payload) == ["status", "files", "guide"] if tool in _RETURNS_GUIDE else ["status", "files"]
    assert {entry["path"] for entry in result.payload["files"]} == {f"{folder}/{rel}" for rel in expected}
    if tool in _RETURNS_GUIDE:
        assert result.payload["guide"] == ToolExecutor._MODIFICATION_GUIDES[tool]


@pytest.mark.parametrize("tool", sorted(_HANDLER_CALLS))
def test_a_generator_tool_without_its_model_writes_nothing(tmp_path, tool):
    executor = ToolExecutor(workspace=str(tmp_path))

    result = executor.execute_typed(tool, {})

    assert result.status == "error"
    assert "requires" in result.payload["error"]
    assert os.listdir(tmp_path) == []


def _python_tool(tmp_path, models):
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=models["domain_model"])
    return executor, tmp_path / "python"


def _fail_after_writing(monkeypatch, error):
    from besser.generators.python_classes import PythonGenerator

    def generate(self, *args):
        os.makedirs(os.path.join(self.output_dir, "pkg"), exist_ok=True)
        for rel in ("classes.py", "pkg/extra.py"):
            with open(os.path.join(self.output_dir, rel), "w", encoding="utf-8") as handle:
                handle.write("# partial\n")
        raise error

    monkeypatch.setattr(PythonGenerator, "generate", generate)


def test_a_raising_generator_leaves_no_folder_it_created(tmp_path, models, monkeypatch):
    executor, folder = _python_tool(tmp_path, models)
    _fail_after_writing(monkeypatch, RuntimeError("template exploded"))

    result = executor.execute_typed("generate_python_classes", {})

    assert result.status == "error"
    assert result.payload["error"] == "generate_python_classes failed: template exploded"
    assert not folder.exists()
    assert executor._generator_files == set()
    assert executor._pre_generation == {} and executor._generation_started == {}


def test_a_raising_generator_puts_an_existing_folder_back(tmp_path, models, monkeypatch):
    """A re-run that fails keeps the earlier generator output and the model's own file as they were."""
    executor, folder = _python_tool(tmp_path, models)
    assert executor.execute_typed("generate_python_classes", {}).status == "ok"
    (folder / "notes.py").write_text("# the model's own file\n", encoding="utf-8")
    before = _tree(str(folder))
    generated = set(executor._generator_files)
    _fail_after_writing(monkeypatch, RuntimeError("template exploded"))

    result = executor.execute_typed("generate_python_classes", {})

    assert result.status == "error"
    assert _tree(str(folder)) == before
    assert not (folder / "pkg").exists()
    assert executor._generator_files == generated
    assert {f"python/{rel}" for rel in _tree(str(folder))} - generated == {"python/notes.py"}


def test_a_failed_restore_neither_hides_the_generator_error_nor_stops_the_cleanup(tmp_path, models, monkeypatch):
    """A full disk can fail the restore too: the model still learns why the generator failed,
    and the files the call created are still removed."""
    import besser.spec_driven_agent.agent.tool_executor as tool_executor

    executor, folder = _python_tool(tmp_path, models)
    assert executor.execute_typed("generate_python_classes", {}).status == "ok"
    _fail_after_writing(monkeypatch, RuntimeError("template exploded"))

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tool_executor, "write_atomic_plain_bytes", disk_full)

    result = executor.execute_typed("generate_python_classes", {})

    assert result.payload["error"] == "generate_python_classes failed: template exploded"
    assert not (folder / "pkg").exists()


@pytest.mark.parametrize("tool", ["generate_python_classes", "generate_pytorch"])
def test_a_missing_library_is_the_harness_s_fault(tmp_path, models, monkeypatch, tool):
    from besser.generators.registry import GENERATORS

    spec = next(s for s in GENERATORS if s.agent_tool is not None and s.agent_tool.name == tool)

    def generate(self, *args):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(spec.load_class(), "generate", generate)
    executor = ToolExecutor(workspace=str(tmp_path), **models)

    result = executor.execute_typed(tool, {})

    assert result.status == "error"
    assert result.payload["cause"] == "harness"
    assert "No module named 'torch'" in result.payload["error"]
    assert not (tmp_path / spec.agent_tool.output_dir).exists()
