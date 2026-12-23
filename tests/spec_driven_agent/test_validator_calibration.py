"""Validator calibration corpus v1: false positives on known-good output, recall on seeded defects.

Step-up plan S14 (WS1 M1.3, evidence critique E5). The deterministic checks that decide a run
(``LLMOrchestrator._verify_workspace``, run as ``validate_app`` runs it and as the Phase 3 sweep
runs it) measured three ways, offline and without a model call:

1. Untouched ``generate_fastapi_backend`` output of the conftest models, Shelf (with and without a
   modelled method, and with an invariant) and Clinic, and of ``generate_web_app`` with an agent, gets no
   blocker, on a tree the runtime probe booted.
2. The recorded ``web_app`` trees, backends real runs delivered, get the findings recorded in
   ``fixtures/calibration/corpus.json``; every blocker there names the evidence that it is real.
3. One seeded defect per blocker kind reachable on that output yields its prefix as a blocker.
   The kinds no backend tree can reach offline are listed, with the reason, in
   ``fixtures/calibration/finding_prefixes.json``.

``finding_prefixes.json`` also lists every prefix a validator module can emit (a static scan of
its string literals) with its severity: a literal prefix added to ``besser/spec_driven_agent/
validation/`` fails here until it is listed.

The calibration found one false positive, fixed in ``validation/contract_checks.py``: an instance
method with a body, which the generator runs through ``wrapper(...)``, was a "fake success"
blocker (``test_an_instance_method_that_runs_its_body_is_not_a_fake_success``).

Private names (test tax): ``_verify_workspace``; ``_generator_used``, set as Phase 1 sets it;
``_runtime_probe_verdict``, which says the probe booted the tree; and ``_modify_mode`` with
``_model_change``, which the model-conformance check needs.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import besser.spec_driven_agent.validation as validation_package
from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import AgentComponent, Table
from besser.BUML.metamodel.gui.binding import DataBinding
from besser.BUML.metamodel.state_machine.agent import Agent, AgentReply, WebSocketPlatform
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Method, MethodImplementationType,
    Multiplicity, Property, StringType,
)
from besser.spec_driven_agent.pipeline.constants import _RUNTIME_OK
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.model_change import compare_models, model_summary
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.contract_checks import build_data_contract, lint_file
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.python_imports import _unresolvable_local_imports
from tests.spec_driven_agent.scripts.benchmark_clinic import clinic_model
from tests.spec_driven_agent.test_action_probe import account_model
from tests.spec_driven_agent.test_probes_natural_keys import natural_key_model
from tests.spec_driven_agent.shelf_app import GENERATOR, shelf_model

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

FIXTURES = Path(__file__).parent / "fixtures"
CALIBRATION = FIXTURES / "calibration"
PREFIXES = json.loads((CALIBRATION / "finding_prefixes.json").read_text(encoding="utf-8"))
CORPUS = json.loads((CALIBRATION / "corpus.json").read_text(encoding="utf-8"))
FINDING_PREFIXES = {prefix: entry["severity"] for prefix, entry in PREFIXES["prefixes"].items()
                    if "severity" in entry}
MODES = (("validate_app", False), ("sweep", True))


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self) -> None:
        self.usage = UsageTracker("mock-model")

    def chat(self, *args, **kwargs):  # pragma: no cover - the corpus makes no model call
        raise AssertionError("no LLM call expected")


def _orchestrator(workspace: Path, **models) -> LLMOrchestrator:
    return LLMOrchestrator(
        llm_client=_Client(), output_dir=str(workspace), enable_checkpointing=False,
        enable_tracing=False, enable_toolchain_validation=False, enable_requirements_ledger=False,
        **models)


def _generated(workspace: Path, model, generator: str = GENERATOR, **models) -> LLMOrchestrator:
    """Phase 1 of a run: the scaffold, and the generator recorded as used."""
    orch = _orchestrator(workspace, domain_model=model, **models)
    result = json.loads(orch.executor.execute(generator, {}))
    assert result["status"] == "ok", result
    orch._generator_used = generator
    return orch


def _prefix(message: str) -> str:
    """The listed prefix (or marker) a finding carries; a finding none opens fails the corpus."""
    lower = message.strip().lower()
    listed = [prefix for prefix in FINDING_PREFIXES if lower.startswith(prefix)]
    if listed:
        return max(listed, key=len)
    marker = next((marker for marker in PREFIXES["markers"] if marker in lower), None)
    assert marker, f"a finding no listed prefix or marker opens: {message[:300]}"
    return marker


def _findings(orch: LLMOrchestrator) -> dict[str, Counter]:
    """``'<severity> <prefix>'`` counts, as validate_app and as the Phase 3 sweep see the tree."""
    return {mode: Counter(f"{issue.severity} {_prefix(issue.message)}"
                          for issue in orch._verify_workspace(sweep=sweep))
            for mode, sweep in MODES}


# ------------------------------------------------------------------ untouched generator output

UNTOUCHED = {
    "library_book_author": lambda request: request.getfixturevalue("library_book_author_model"),
    "employee_self_assoc": lambda request: request.getfixturevalue("employee_self_assoc_model"),
    "simple_library_book": lambda request: request.getfixturevalue("simple_library_book_model"),
    "player_team": lambda request: request.getfixturevalue("player_team_domain_model"),
    "shelf": lambda _request: shelf_model(),
    "shelf_with_method": lambda _request: shelf_model(library_method=True),
    "shelf_with_rule": lambda _request: shelf_model(pages_rule=True),
    "clinic": lambda _request: clinic_model(),
    "natural_key": lambda _request: natural_key_model(),
    "method_parameters": lambda _request: account_model(),
}


@pytest.mark.parametrize("name", sorted(UNTOUCHED))
def test_untouched_generator_output_gets_no_blocker(name, request, tmp_path):
    orch = _generated(tmp_path, UNTOUCHED[name](request))
    found = _findings(orch)
    expected = CORPUS["untouched_fastapi_backend"]
    for mode, _sweep in MODES:
        assert sorted(found[mode]) == expected[mode], (mode, found[mode])
    # The probe booted the backend and created a record of every class: no blocker is a verdict.
    assert orch._runtime_probe_verdict == _RUNTIME_OK


@pytest.mark.parametrize("name", sorted(UNTOUCHED))
def test_untouched_rest_api_output_gets_no_blocker(name, request, tmp_path):
    """Every class was a blocker: its list and by-id routes were functions of one name (ruff F811)."""
    orch = _generated(tmp_path, UNTOUCHED[name](request), "generate_rest_api")
    for mode, found in _findings(orch).items():
        assert [finding for finding in found if finding.startswith("blocker")] == [], (mode, found)


MANY = Multiplicity(0, "*")


def _accented_model(subject_name: str) -> DomainModel:
    """Classes and association ends named outside ASCII, whose ids the handlers read through an alias."""
    student = Class("Étudiant", attributes={Property("nom", StringType)}, methods={
        Method("activer", implementation_type=MethodImplementationType.CODE, code="def activer(self):\n    return self.nom")})
    group = Class("Équipe", attributes={Property("titre", StringType)})
    subject = Class(subject_name, attributes={Property("code", StringType, is_id=True)})
    member = BinaryAssociation("member", {Property("membres", student, multiplicity=MANY),
                                          Property("équipes", group, multiplicity=MANY)})
    enrolled = BinaryAssociation("enrolled", {Property("élève", student, multiplicity=MANY),
                                              Property("matière", subject, multiplicity=MANY)})
    grade = AssociationClass("Évaluation", {Property("note", IntegerType, is_optional=True)}, enrolled)
    return DomainModel("Ecole", types={student, group, subject, grade}, associations={member, enrolled})


@pytest.mark.parametrize("subject", ["Matière", "Annotated", "typing"])
def test_untouched_output_of_names_outside_ascii_gets_no_blocker(subject, tmp_path):
    """The id of ``Étudiant.activer`` (``étudiant_id``, read from ``{etudiant_id}``) was reported as a value the
    caller must send; beside a class called Annotated, each alias was an undefined name as well."""
    for mode, found in _findings(_generated(tmp_path, _accented_model(subject))).items():
        assert [finding for finding in found if finding.startswith("blocker")] == [], (mode, found)


def test_untouched_web_app_with_an_agent_gets_no_blocker(tmp_path):
    """The agent's module imports ``baf``, which its own Dockerfile installs: every web app with an
    agent started Phase 3 with a "missing module ... this app cannot start" blocker on correct code."""
    agent = Agent("Helper")
    agent.platforms.append(WebSocketPlatform())
    agent.new_state(name="initial", initial=True).set_body(Body("greet", actions=[AgentReply("Hi")]))
    model = shelf_model()
    books = Table(name="books", data_binding=DataBinding(domain_concept=model.get_class_by_name("Book")))
    home = Screen(name="Home", description="Home", is_main_page=True,
                  view_elements={AgentComponent(name="helper", agent_name="Helper"), books})
    gui = GUIModel(name="Shelf", package="org.shelf", versionCode="1", versionName="1.0", description="Shelf",
                   modules={Module(name="Main", screens={home})})
    orch = _generated(tmp_path, model, "generate_web_app", gui_model=gui, agent_model=agent)
    assert (tmp_path / "web_app/agents/helper/Helper.py").is_file()
    for mode, found in _findings(orch).items():
        assert [finding for finding in found if finding.startswith("blocker")] == [], (mode, found)
    assert orch._runtime_probe_verdict == _RUNTIME_OK

    # The backend's image does not install the framework, so there the import is a real blocker.
    main_api = tmp_path / "web_app/backend/main_api.py"
    main_api.write_text("import baf.core.agent\n" + main_api.read_text(encoding="utf-8"), encoding="utf-8")
    assert _unresolvable_local_imports(str(tmp_path)) == [
        "missing module: web_app/backend/main_api.py imports 'baf', which the app does not provide where "
        "it is used - this app cannot start"]


@pytest.mark.parametrize("is_async, awaits", [("", ""), ("async ", "await ")], ids=["plain", "awaited"])
def test_an_instance_method_that_runs_its_body_is_not_a_fake_success(is_async, awaits):
    """The generator runs an instance method's body through ``wrapper(...)``, awaited in the apps generated
    when every route was a coroutine and in methods whose own code awaits, then answers
    "executed". Calibration found every such method a "fake success" blocker, while the runtime
    probe called it and saw the record change (shelf_with_method above)."""
    content = (
        f"{is_async}def execute_library_open(library_id: int, database=None):\n"
        f"    {is_async}def wrapper(_library_object):\n"
        "        _library_object.name = _library_object.name\n"
        f"    result = {awaits}wrapper(_library_object)\n"
        '    return {"library_id": library_id, "method": "open", "status": "executed"}\n'
    )
    findings = lint_file("backend/routers/library_methods.py", content, build_data_contract(shelf_model()))
    assert [f.message for f in findings if "fake success" in f.message] == []


def test_an_executed_answer_with_no_body_run_is_still_a_fake_success():
    """The other side of the same rule: nothing ran, yet the route says it did."""
    content = ('def execute_library_open(library_id: int):\n    def wrapper(_library_object):\n        pass\n'
               '    return {"status": "executed"}\n')
    [finding] = lint_file("backend/routers/library_methods.py", content, build_data_contract(shelf_model()))
    assert finding.blocker and "fake success" in finding.message


# ------------------------------------------------------------------ recorded web_app trees

RECORDED = sorted(name for name in CORPUS["recorded_web_app"] if name.startswith("run_"))


@pytest.mark.parametrize("run", RECORDED)
def test_a_recorded_tree_gets_its_recorded_findings(run, tmp_path):
    shutil.copytree(FIXTURES / run, tmp_path, dirs_exist_ok=True)
    # The recorded runs' domain models are not in the fixtures; a model is required to construct.
    orch = _orchestrator(tmp_path, state_machines=[SimpleNamespace(name="Recorded")])
    found = _findings(orch)
    for mode, _sweep in MODES:
        assert dict(found[mode]) == CORPUS["recorded_web_app"][run]["findings"], (mode, found[mode])


# ------------------------------------------------------------------ seeded defects

_CREATE = "def create_book(book_data: BookCreate, database: Session = Depends(get_db)) -> Book:\n"
_READ = "def get_book(book_id: int, database: Session = Depends(get_db)) -> Book:\n"
_EXECUTE = "    # Library.open: execute\n"


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"the seed anchor is not in {path.name}: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def _placeholder_body(backend: Path) -> None:
    """Library.open's body (the file's last handler) back to the scaffold's HTTP 501 placeholder."""
    router = backend / "routers/library_methods.py"
    text = router.read_text(encoding="utf-8")
    router.write_text(text[:text.index(_EXECUTE) + len(_EXECUTE)]
                      + '    raise HTTPException(status_code=501, detail="Library.open is not implemented")\n',
                      encoding="utf-8")


def _drop_pages_validator(backend: Path) -> None:
    """The validator the generator wrote for ``inv positivePages: self.pages > 0``: the rule stops holding."""
    schemas = backend / "pydantic_classes.py"
    [block] = re.findall(r"    @field_validator\('pages'\)\n.*?        return v\n", schemas.read_text(encoding="utf-8"), re.S)
    _replace(schemas, block, "")


def _drop_isbn_column(backend: Path) -> None:
    orm = backend / "sql_alchemy.py"
    [line] = re.findall(r"    isbn: Mapped_\[str\][^\n]*\n", orm.read_text(encoding="utf-8"))
    _replace(orm, line, "")


# name -> (Shelf variant, seed on backend/, the blocker it must yield, other blockers the same defect
# yields). One defect is sometimes two blockers: a static check and the probe that ran the line.
MUTATIONS = {
    "syntax_error": ({}, lambda b: _replace(b / "routers/book.py", _CREATE, _CREATE + "    if (:\n"),
                     "syntax error in", {"application startup:"}),
    "undefined_name": ({}, lambda b: _append(b / "routers/book.py", "\n\ndef seeded():\n    return seeded_helper()\n"),
                       "python contract:", set()),
    "redefinition": ({}, lambda b: _append(b / "routers/book.py", "\n\ndef seeded():\n    return 1\n\n\n"
                                                                    "def seeded():\n    return 2\n"),
                     "ruff:", set()),
    "missing_module": ({}, lambda b: _replace(b / "routers/book.py", "from fastapi import",
                                              "from seeded_helpers import helper\nfrom fastapi import"),
                       "missing module:", set()),
    "broken_mapper": ({}, lambda b: _replace(b / "sql_alchemy.py", "# Database connection",
                                             'Book.seeded = relationship("NoSuchClass")\n\n# Database connection'),
                      "mapper config:", set()),
    "startup_failure": ({}, lambda b: _append(b / "main_api.py", '\nraise RuntimeError("seeded startup failure")\n'),
                        "application startup:", set()),
    "create_500": ({}, lambda b: _replace(b / "routers/book.py", _CREATE,
                                          _CREATE + '    raise RuntimeError("seeded create failure")\n'),
                   "create contract:", set()),
    "read_500": ({}, lambda b: _replace(b / "routers/book.py", _READ,
                                        _READ + '    raise RuntimeError("seeded read failure")\n'),
                 "read contract:", set()),
    "undeclared_schema_field": ({}, lambda b: _replace(b / "routers/book.py", _CREATE,
                                                       _CREATE + "    seeded = book_data.seededField\n"),
                                "data contract:", {"create contract:"}),
    "dockerfile_missing_manifest": ({}, lambda b: (b / "Dockerfile").write_text(
        "FROM python:3.12-slim\nCOPY package.json ./\nCOPY . .\n", encoding="utf-8"),
                                    "but it doesn't exist", set()),
    "action_500": ({"library_method": True}, lambda b: _replace(
        b / "routers/library_methods.py", _EXECUTE, _EXECUTE + '    raise RuntimeError("seeded action failure")\n'),
                   "action call:", set()),
    "action_placeholder": ({"library_method": True}, _placeholder_body, "action contract:", set()),
    "model_conformance_drop": ({"isbn": True}, _drop_isbn_column, "model conformance:", {"create contract:"}),
    "rule_dropped": ({"pages_rule": True}, _drop_pages_validator, "rule:", set()),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_a_seeded_defect_yields_its_blocker(name, tmp_path):
    variant, seed, expected, collateral = MUTATIONS[name]
    orch = _generated(tmp_path, shelf_model(**variant))
    if name == "model_conformance_drop":
        # A modify run that added Book.isbn: the scaffold has it, the seed takes it out of the ORM.
        orch._modify_mode = True
        orch._model_change = compare_models(model_summary(shelf_model()), model_summary(shelf_model(**variant)))
        assert not any(i.message.startswith("model conformance:") for i in orch._verify_workspace())
    seed(tmp_path / "backend")
    for mode, blockers in _findings(orch).items():
        kinds = {key.removeprefix("blocker ") for key in blockers if key.startswith("blocker ")}
        assert kinds == {expected} | collateral, (mode, blockers)


# ------------------------------------------------------------------ the prefix list

# Case-insensitive like the classifier, and with '-' (``tsc-advisory [``).
_COLON = re.compile(r"^([a-z][a-z0-9 -]{0,40}?):(?:\s|$)", re.IGNORECASE)
_BRACKET = re.compile(r"^([a-z][a-z0-9 -]{0,40}? \[)", re.IGNORECASE)
_IN = re.compile(r"^([a-z][a-z ]{2,40} in) $", re.IGNORECASE)


def _literal_prefixes(module: Path) -> set[str]:
    """Prefix-shaped heads of the string literals in ``module`` (docstrings excluded)."""
    tree = ast.parse(module.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            head, formatted = node.value, False
        elif isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
            head, formatted = node.values[0].value, len(node.values) > 1
        else:
            continue
        if match := _COLON.match(head):
            found.add(match.group(1).lower() + ":")
        elif match := _BRACKET.match(head):
            found.add(match.group(1).lower())
        elif formatted and (match := _IN.match(head)):
            found.add(match.group(1).lower())
    return found


def test_every_literal_prefix_of_a_validator_module_is_listed():
    scanned = set().union(*map(_literal_prefixes, sorted(Path(validation_package.__file__).parent.glob("*.py"))))
    listed = set(PREFIXES["prefixes"])
    assert scanned - listed == set(), "new prefix: list it in fixtures/calibration/finding_prefixes.json"
    assert listed - scanned == set(), "no module emits it any more: remove it from finding_prefixes.json"


def test_the_scan_sees_a_new_prefix_and_skips_docstrings(tmp_path):
    module = tmp_path / "new_check.py"
    module.write_text('"""docstring: not a finding."""\nPREFIX = "late kind:"\n\n\n'
                      'def found(rel):\n    """Returns: nothing."""\n    return [f"new kind: {rel}", f"Odd error in {rel}",\n'
                      '            f"tsc-strict [{rel}]: x", "ui-probe: x", f"Upper Kind: {rel}"]\n',
                      encoding="utf-8")
    # Hyphenated and upper-case-led heads are findings too: the classifier lower-cases the message.
    new = {"late kind:", "new kind:", "odd error in", "tsc-strict [", "ui-probe:", "upper kind:"}
    assert _literal_prefixes(module) == new
    assert new.isdisjoint(PREFIXES["prefixes"])


def test_each_listed_prefix_has_the_severity_the_classifier_gives_it():
    for prefix, severity in FINDING_PREFIXES.items():
        sample = f"{prefix}p]: x" if prefix.endswith("[") else f"{prefix} x"
        assert _classify_issue(sample).severity == severity, prefix
    for marker, entry in PREFIXES["markers"].items():
        assert _classify_issue(f"x {marker}").severity == entry["severity"], marker


def test_every_blocker_kind_is_seeded_or_says_why_not():
    blockers = {prefix for prefix, severity in FINDING_PREFIXES.items() if severity == "blocker"}
    blockers |= {marker for marker, entry in PREFIXES["markers"].items() if entry["severity"] == "blocker"}
    seeded = {expected for _variant, _seed, expected, _collateral in MUTATIONS.values()}
    not_seeded = set(PREFIXES["blockers_not_seeded"])
    assert seeded & not_seeded == set()
    # ruff is a blocker for some rules only; it is seeded with F811.
    assert blockers | {"ruff:"} == seeded | not_seeded


def test_the_emitted_prefix_list_is_what_the_corpus_emits():
    emitted = PREFIXES["emitted_by_corpus"]
    untouched = {key.split(" ", 1)[1] for keys in CORPUS["untouched_fastapi_backend"].values()
                 if isinstance(keys, list) for key in keys}
    recorded = {key.split(" ", 1)[1] for run in RECORDED for key in CORPUS["recorded_web_app"][run]["findings"]}
    seeded = set().union(*({expected} | collateral for _variant, _seed, expected, collateral in MUTATIONS.values()))
    assert sorted(untouched) == emitted["untouched_fastapi_backend"]
    assert sorted(recorded) == emitted["recorded_web_app"]
    assert sorted(seeded) == emitted["seeded_mutations"]
