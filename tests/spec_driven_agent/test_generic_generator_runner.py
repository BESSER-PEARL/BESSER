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
        http_methods=a.get("http_methods", _DEFAULT_METHODS), readme=False)),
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
        # Without the option the generator's own default applies (every method): the tool passes none.
        "besser.generators.rest_api:RESTAPIGenerator", model=m["domain_model"], output_dir=out,
        **({"http_methods": a["http_methods"]} if "http_methods" in a else {}))),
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
def test_a_generator_tool_writes_what_its_handler_wrote(tmp_path, monkeypatch, models, tool, args):
    if tool == "generate_django" and not importlib.util.find_spec("django"):
        pytest.skip("DjangoGenerator runs python -m django startproject")
    if tool == "generate_supabase":
        # The migration's file name carries datetime.now() to the second: both runs read one clock,
        # or the comparison fails whenever they fall on either side of a second.
        import besser.generators.supabase.supabase_generator as supabase
        now = supabase.datetime.now()
        monkeypatch.setattr(supabase, "datetime", type(
            "_OneClock", (supabase.datetime,), {"now": classmethod(lambda cls, tz=None: now)}))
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


def _link(target, link) -> None:
    """A directory link, or a skip where this account cannot create one (Windows without the right)."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link here: {exc}")


@pytest.fixture
def outside(tmp_path):
    """A workspace and, beside it, a folder holding a file no generator call may touch."""
    (tmp_path / "ws").mkdir()
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "classes.py").write_text("# ORIGINAL outside file\n", encoding="utf-8")
    return tmp_path / "ws", folder


def _assert_refused_and_untouched(executor, tool, outside_folder, names, payload=None):
    if payload is None:
        result = executor.execute_typed(tool, {})
        assert result.status == "error"
        payload = result.payload

    assert payload["error"].startswith(f"{tool} refused: ")
    for name in names:
        assert name in payload["error"]
    assert _tree(str(outside_folder)) == {"classes.py": b"# ORIGINAL outside file\n"}
    assert executor._generator_files == set()
    assert executor._pre_generation == {} and executor._generation_started == {}


def test_a_generator_refuses_an_output_folder_that_is_a_link(models, outside):
    """``ln -s ../outside python`` from the agent's shell: the generator must not write there."""
    workspace, folder = outside
    _link(folder, workspace / "python")
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    _assert_refused_and_untouched(executor, "generate_python_classes", folder, ["python", "symbolic link"])
    assert os.path.islink(workspace / "python")  # the link is the agent's to remove, not followed or deleted


def test_a_generator_refuses_an_output_folder_below_a_link(models, outside):
    """A link at a parent component of the output folder leads out as well."""
    import dataclasses

    from besser.generators.registry import GENERATORS

    workspace, folder = outside
    _link(folder, workspace / "nested")
    spec = next(s for s in GENERATORS if s.agent_tool and s.agent_tool.name == "generate_python_classes")
    spec = dataclasses.replace(spec, agent_tool=dataclasses.replace(spec.agent_tool, output_dir="nested/python"))
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    payload = executor._run_generator(spec, {})

    _assert_refused_and_untouched(executor, "generate_python_classes", folder, ["nested", "symbolic link"], payload)
    assert os.listdir(folder) == ["classes.py"]  # no python/ created through the link


def test_a_generator_refuses_a_link_inside_its_output_folder(models, outside, monkeypatch):
    """A generator that writes into a subfolder must not follow a link planted at that subfolder."""
    from besser.generators.python_classes import PythonGenerator

    workspace, folder = outside
    (workspace / "python").mkdir()
    (workspace / "python" / "notes.py").write_text("# the model's own file\n", encoding="utf-8")
    _link(folder, workspace / "python" / "pkg")

    def generate(self, *args):
        os.makedirs(os.path.join(self.output_dir, "pkg"), exist_ok=True)
        with open(os.path.join(self.output_dir, "pkg", "classes.py"), "w", encoding="utf-8") as handle:
            handle.write("# generated\n")

    monkeypatch.setattr(PythonGenerator, "generate", generate)
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    _assert_refused_and_untouched(executor, "generate_python_classes", folder, ["python/pkg", "symbolic link"])
    assert (workspace / "python" / "notes.py").read_text(encoding="utf-8") == "# the model's own file\n"


def test_a_generator_keeps_a_link_that_stays_inside_the_workspace(models, outside):
    """npm's ``node_modules/.bin`` links and the like: a link inside the output folder that
    resolves inside the workspace is not a refusal."""
    workspace, _ = outside
    (workspace / "python").mkdir()
    (workspace / "shared").mkdir()
    _link(workspace / "shared", workspace / "python" / "shared")
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    assert executor.execute_typed("generate_python_classes", {}).status == "ok"
    assert (workspace / "python" / "classes.py").is_file()


def test_a_generator_runs_again_over_its_own_plain_folder(tmp_path, models):
    """The pre-check changes nothing for a first run or a rerun over an existing plain folder."""
    executor, folder = _python_tool(tmp_path, models)

    first = executor.execute_typed("generate_python_classes", {})
    written = _tree(str(folder))
    second = executor.execute_typed("generate_python_classes", {})

    assert first.status == "ok" and second.status == "ok"
    assert first.payload["files"] and _tree(str(folder)) == written


def test_a_generator_refuses_a_file_link_and_a_link_deep_inside_its_output_folder(models, outside):
    """A link at a file the generator would overwrite, and a link several folders down."""
    workspace, folder = outside
    (workspace / "python").mkdir()
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    try:
        os.symlink(folder / "classes.py", workspace / "python" / "classes.py")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link here: {exc}")
    _assert_refused_and_untouched(executor, "generate_python_classes", folder,
                                  ["python/classes.py", "leads outside the workspace"])

    os.remove(workspace / "python" / "classes.py")
    (workspace / "python" / "a" / "b").mkdir(parents=True)
    _link(folder, workspace / "python" / "a" / "b" / "c")
    _assert_refused_and_untouched(executor, "generate_python_classes", folder,
                                  ["python/a/b/c", "leads outside the workspace"])


def test_a_generator_refuses_a_link_reached_through_a_link_that_stays_inside(models, outside, monkeypatch):
    """Two links instead of one: ``python/pkg`` leads to a workspace folder, and that folder
    holds the link that leads out. The generator would follow both."""
    from besser.generators.python_classes import PythonGenerator

    workspace, folder = outside
    (workspace / "python").mkdir()
    (workspace / "shared").mkdir()
    _link(workspace / "shared", workspace / "python" / "pkg")
    _link(folder, workspace / "shared" / "sub")

    def generate(self, *args):
        os.makedirs(os.path.join(self.output_dir, "pkg", "sub"), exist_ok=True)
        with open(os.path.join(self.output_dir, "pkg", "sub", "classes.py"), "w", encoding="utf-8") as handle:
            handle.write("# generated\n")

    monkeypatch.setattr(PythonGenerator, "generate", generate)
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    _assert_refused_and_untouched(executor, "generate_python_classes", folder,
                                  ["shared/sub", "leads outside the workspace"])


def test_a_generator_refuses_an_output_folder_that_is_a_link_inside_or_a_file(models, outside):
    """The output folder itself is a real folder or nothing: not a link to another workspace
    folder, not a file."""
    workspace, folder = outside
    (workspace / "elsewhere").mkdir()
    _link(workspace / "elsewhere", workspace / "python")
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    _assert_refused_and_untouched(executor, "generate_python_classes", folder, ["python is a symbolic link"])
    assert os.listdir(workspace / "elsewhere") == []

    os.remove(workspace / "python")
    (workspace / "python").write_text("a file\n", encoding="utf-8")
    _assert_refused_and_untouched(executor, "generate_python_classes", folder, ["python is not a folder"])
    assert (workspace / "python").read_text(encoding="utf-8") == "a file\n"


def _venv(folder, interpreter):
    """What ``python -m venv`` leaves on POSIX: ``pyvenv.cfg`` and ``bin/python*`` links to the interpreter."""
    (folder / "bin").mkdir(parents=True)
    (folder / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    try:
        os.symlink(interpreter, folder / "bin" / "python3.12")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link here: {exc}")
    os.symlink("python3.12", folder / "bin" / "python3")
    os.symlink("python3.12", folder / "bin" / "python")


def test_a_generator_runs_again_beside_a_virtualenv_in_its_folder(models, outside):
    """``cd backend && python -m venv .venv`` is what the generated README says to do. The
    interpreter links of a virtualenv lead outside every workspace and are no refusal."""
    workspace, folder = outside
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])
    assert executor.execute_typed("generate_python_classes", {}).status == "ok"
    for name in (".venv", "env"):
        _venv(workspace / "python" / name, folder / "classes.py")

    result = executor.execute_typed("generate_python_classes", {})

    assert result.status == "ok", result.payload
    assert os.path.islink(workspace / "python" / ".venv" / "bin" / "python3.12")
    assert _tree(str(folder)) == {"classes.py": b"# ORIGINAL outside file\n"}


@pytest.mark.parametrize("plant, named", [
    # An interpreter name outside a virtualenv's bin/ is an ordinary link.
    (lambda py, out: os.remove(py / ".venv" / "pyvenv.cfg"), "python/.venv/bin/python"),
    # Any other name in a virtualenv's bin/ is one too.
    (lambda py, out: os.symlink(out / "classes.py", py / ".venv" / "bin" / "classes.py"),
     "python/.venv/bin/classes.py"),
    (lambda py, out: os.symlink(out / "classes.py", py / ".venv" / "bin" / "python_app.py"),
     "python/.venv/bin/python_app.py"),
    (lambda py, out: (os.mkdir(py / ".venv" / "share"),
                      os.symlink(out / "classes.py", py / ".venv" / "share" / "python3")),
     "python/.venv/share/python3"),
    # A folder link is never an interpreter.
    (lambda py, out: os.symlink(out, py / ".venv" / "bin" / "python3.13", target_is_directory=True),
     "python/.venv/bin/python3.13"),
    # A virtualenv does not hide the links beside its interpreter.
    (lambda py, out: os.symlink(out, py / ".venv" / "lib", target_is_directory=True), "python/.venv/lib"),
])
def test_only_the_interpreter_links_of_a_virtualenv_are_let_through(models, outside, plant, named):
    workspace, folder = outside
    (workspace / "python").mkdir()
    _venv(workspace / "python" / ".venv", folder / "classes.py")
    plant(workspace / "python", folder)
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    _assert_refused_and_untouched(executor, "generate_python_classes", folder,
                                  [named, "leads outside the workspace"])


def test_links_that_loop_inside_the_workspace_do_not_hang_the_check(models, outside):
    workspace, _ = outside
    (workspace / "python").mkdir()
    _link("..", workspace / "python" / "up")
    _link("b", workspace / "python" / "a")
    _link("a", workspace / "python" / "b")
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    assert executor.execute_typed("generate_python_classes", {}).status == "ok"


def test_a_generator_refuses_a_folder_it_cannot_list(models, outside, monkeypatch):
    """``chmod 311 python/pkg`` hides the link in it from the check, not from the generator:
    writing ``pkg/sub/classes.py`` needs only search permission on ``pkg``."""
    from besser.generators.python_classes import PythonGenerator

    workspace, folder = outside
    hidden = workspace / "python" / "pkg"
    hidden.mkdir(parents=True)
    _link(folder, hidden / "sub")
    os.chmod(hidden, 0o311)
    if os.access(hidden, os.R_OK):  # root, or a file system without permission bits
        os.chmod(hidden, 0o755)
        pytest.skip("this account can list a folder without read permission")

    def generate(self, *args):
        with open(os.path.join(self.output_dir, "pkg", "sub", "classes.py"), "w", encoding="utf-8") as handle:
            handle.write("# generated\n")

    monkeypatch.setattr(PythonGenerator, "generate", generate)
    executor = ToolExecutor(workspace=str(workspace), domain_model=models["domain_model"])

    try:
        _assert_refused_and_untouched(executor, "generate_python_classes", folder,
                                      ["python/pkg", "cannot be listed"])
    finally:
        os.chmod(hidden, 0o755)
