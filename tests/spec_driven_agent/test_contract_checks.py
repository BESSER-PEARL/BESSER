"""Tests for the model-derived data-contract checks.

Covers the three consumers of ``contract_checks``:

1. the pure lint (``build_data_contract`` / ``lint_file``),
2. the per-write feedback in ``ToolExecutor`` (violations appear in the
   write_file/modify_file result the model reads next turn),
3. the Phase-3 sweep (``_collect_data_contract_issues``) and its
   blocker/advisory classification,
4. the prompt section (``## Data contract``) in ``build_system_prompt``.

Precision matters more than recall (a false blocker burns billable
auto-fix turns), so the no-false-positive cases are pinned as tightly
as the true positives.
"""

import json
import types

import pytest

from besser.BUML.metamodel.structural import (
    Class,
    DomainModel,
    PrimitiveDataType,
    Property,
)
from besser.spec_driven_agent.validation.contract_checks import (
    build_data_contract,
    lint_file,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, _classify_issue
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

StringType = PrimitiveDataType("str")
IntegerType = PrimitiveDataType("int")


def _string_id_model() -> DomainModel:
    reservation = Class(name="Reservation")
    reservation.attributes = {
        Property(name="id", type=StringType, is_id=True),
        Property(name="date", type=StringType),
    }
    guest = Class(name="Guest")
    guest.attributes = {
        Property(name="id", type=StringType, is_id=True),
    }
    return DomainModel(name="Hotel", types={reservation, guest})


def _mixed_id_model() -> DomainModel:
    order = Class(name="Order")
    order.attributes = {Property(name="id", type=StringType, is_id=True)}
    item = Class(name="Item")
    item.attributes = {Property(name="id", type=IntegerType, is_id=True)}
    return DomainModel(name="Shop", types={order, item})


# --------------------------------------------------------------------------- #
# Contract extraction
# --------------------------------------------------------------------------- #
def test_contract_from_none_model_is_none():
    assert build_data_contract(None) is None


def test_contract_extracts_string_ids():
    contract = build_data_contract(_string_id_model())
    assert contract.string_id_classes == ["Guest", "Reservation"]
    assert contract.pk_types["Reservation"] == ("id", "str")
    assert not contract.has_int_ids


def test_contract_mixed_ids():
    contract = build_data_contract(_mixed_id_model())
    assert contract.string_id_classes == ["Order"]
    assert contract.has_int_ids


# --------------------------------------------------------------------------- #
# Frontend lint
# --------------------------------------------------------------------------- #
def test_parseint_on_id_is_blocker_when_all_ids_are_strings():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "frontend/src/pages/Reservations.tsx",
        "const rid = parseInt(reservationId);\nconst n = Number(params.id);\n",
        contract,
    )
    assert len(findings) == 2
    assert all(f.blocker for f in findings)


def test_parseint_on_id_is_advisory_when_model_also_has_int_ids():
    contract = build_data_contract(_mixed_id_model())
    findings = lint_file(
        "frontend/src/api.ts", "const x = parseInt(itemId);", contract,
    )
    assert len(findings) == 1
    assert not findings[0].blocker


def test_parseint_is_advisory_when_a_class_has_a_surrogate_int_id():
    """Author declares no id, so it gets the server's integer `id` and
    `parseInt(authorId)` may be right."""
    book = Class(name="Book")
    book.attributes = {Property(name="isbn", type=StringType, is_id=True)}
    author = Class(name="Author")
    author.attributes = {Property(name="name", type=StringType)}
    contract = build_data_contract(DomainModel(name="Lib", types={book, author}))
    assert contract.has_int_ids
    findings = lint_file(
        "frontend/src/pages/Authors.tsx", "const id = parseInt(authorId, 10);", contract,
    )
    assert [f.blocker for f in findings] == [False]


def test_an_inherited_string_id_is_not_a_surrogate_int():
    from besser.BUML.metamodel.structural import Generalization
    person = Class(name="Person")
    person.attributes = {Property(name="code", type=StringType, is_id=True)}
    clerk = Class(name="Clerk")
    contract = build_data_contract(DomainModel(
        name="Staff", types={person, clerk},
        generalizations={Generalization(general=person, specific=clerk)}))
    assert not contract.has_int_ids


def test_parseint_on_non_id_is_not_flagged():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "frontend/src/api.ts",
        "const total = parseInt(countStr); const p = Number(price);",
        contract,
    )
    assert findings == []


def test_post_with_id_in_payload_is_advisory():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "frontend/src/api.ts",
        "await api.post('/reservations', { id: newId, date });",
        contract,
    )
    assert len(findings) == 1
    assert not findings[0].blocker


# --------------------------------------------------------------------------- #
# Python lint
# --------------------------------------------------------------------------- #
def test_fake_executed_is_blocker():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "backend/routers/reservation.py",
        'return {"status": "executed"}\n',
        contract,
    )
    assert len(findings) == 1
    assert findings[0].blocker
    assert "501" in findings[0].message


def test_create_schema_with_server_owned_fields_is_blocker():
    # Reservation declares no id, so its `id` is the server's surrogate. (A
    # DECLARED `id` is client-supplied: see the scaffold test below.)
    reservation = Class(name="Reservation")
    reservation.attributes = {Property(name="date", type=StringType)}
    contract = build_data_contract(DomainModel(name="Hotel", types={reservation}))
    content = (
        "class ReservationCreate(BaseModel):\n"
        "    id: str\n"
        "    created_at: datetime\n"
        "    date: str\n"
    )
    findings = lint_file("backend/pydantic_classes.py", content, contract)
    flagged = sorted(f.message.split("`")[1] for f in findings)
    assert flagged == ["created_at", "id"]
    assert all(f.blocker for f in findings)


@pytest.mark.parametrize("id_type", [IntegerType, StringType])
def test_scaffold_create_schema_with_declared_id_is_not_flagged(tmp_path, id_type):
    """The generator puts a declared `id` in OrderCreate and its create
    endpoint reads `order_data.id`; flagging it asks for an edit that the
    router check then reports as a 500."""
    order = Class(name="Order")
    order.attributes = {
        Property(name="id", type=id_type, is_id=True),
        Property(name="label", type=StringType),
    }
    model = DomainModel(name="Shop", types={order})
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=model)
    assert json.loads(executor.execute("generate_fastapi_backend", {}))["status"] == "ok"
    pydantic = (tmp_path / "backend" / "pydantic_classes.py").read_text(encoding="utf-8")
    assert f"    id: {id_type.name}  # the id" in pydantic
    shim = types.SimpleNamespace(output_dir=str(tmp_path), domain_model=model)
    assert LLMOrchestrator._collect_data_contract_issues(shim) == []


def test_declared_id_exempts_only_its_own_create_schema():
    order = Class(name="Order")
    order.attributes = {Property(name="id", type=StringType, is_id=True)}
    item = Class(name="OrderItem")  # surrogate id: server-owned
    item.attributes = {Property(name="sku", type=StringType)}
    contract = build_data_contract(DomainModel(name="Shop", types={order, item}))
    content = (
        "class OrderCreate(BaseModel):\n"
        "    id: str\n"
        "class OrderItemCreate(BaseModel):\n"
        "    id: int\n"
    )
    findings = lint_file("backend/pydantic_classes.py", content, contract)
    assert [(f.line, f.blocker) for f in findings] == [(4, True)]


def test_a_field_the_server_does_not_fill_is_not_flagged():
    """A ``createdAt`` that is a number and an ``id`` beside a declared key are in the generated create schema:
    nothing else gives them a value. Asking to remove them leaves a class no record can be made of."""
    event = Class(name="Event")
    event.attributes = {Property(name="createdAt", type=IntegerType), Property(name="updated_at", type=StringType)}
    item = Class(name="Item")
    item.attributes = {Property(name="code", type=StringType, is_id=True), Property(name="id", type=IntegerType)}
    contract = build_data_contract(DomainModel(name="Shop", types={event, item}))
    content = (
        "class EventCreate(BaseModel):\n"
        "    createdAt: int\n"
        "    updated_at: str\n"
        "    id: int\n"
        "class ItemCreate(BaseModel):\n"
        "    code: str\n"
        "    id: int\n"
    )
    findings = lint_file("backend/pydantic_classes.py", content, contract)
    assert [(f.line, f.message.split("`")[1]) for f in findings] == [(4, "id")]


def test_create_schema_server_owned_check_reads_fields_not_text():
    contract = build_data_contract(_string_id_model())
    content = (
        "class OrderItemCreate(BaseModel):\n"
        '    """Payload for a new item.\n'
        "    created_at: set by the server\n"
        '    """\n'
        "    # updated_at: never sent\n"
        "    name: str\n"
    )
    assert lint_file("backend/pydantic_classes.py", content, contract) == []


def test_create_schema_with_natural_key_is_not_flagged():
    contract = build_data_contract(_string_id_model())
    content = (
        "class BookCreate(BaseModel):\n"
        "    isbn: str\n"
        "    title: str\n"
    )
    assert lint_file("backend/pydantic_classes.py", content, contract) == []


def test_int_typed_fk_param_for_string_id_class_is_blocker():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "backend/sql_alchemy.py",
        'reservation_id: int\n'
        'guest_id = Column(Integer, ForeignKey("guest.id"))\n',
        contract,
    )
    assert len(findings) == 2
    assert all(f.blocker for f in findings)


def test_integer_fk_to_a_table_that_only_starts_with_a_string_id_class_is_not_flagged():
    order = Class(name="Order")
    order.attributes = {Property(name="code", type=StringType, is_id=True)}
    item = Class(name="OrderItem")
    item.attributes = {Property(name="id", type=IntegerType, is_id=True)}
    contract = build_data_contract(DomainModel(name="Shop", types={order, item}))
    findings = lint_file(
        "backend/sql_alchemy.py",
        'orderitem_id = Column(Integer, ForeignKey("orderitem.id"))\n'
        'order_id = Column(Integer, ForeignKey("order.code"))\n',
        contract,
    )
    assert [(f.line, f.blocker) for f in findings] == [(2, True)]


def test_string_fk_column_is_not_flagged():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "backend/sql_alchemy.py",
        'guest_id = Column(String, ForeignKey("guest.id"))\n',
        contract,
    )
    assert findings == []


def test_id_int_in_entity_named_file_is_blocker():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "backend/routers/reservation.py",
        'def get_reservation(id: int):\n    pass\n',
        contract,
    )
    assert len(findings) == 1
    assert findings[0].blocker


def test_id_type_checks_skip_comments_and_docstrings():
    contract = build_data_contract(_string_id_model())
    content = (
        'def get_reservation(reservation_id: str):\n'
        '    """Was `id: int` and `guest_id: int` before the ids became strings."""\n'
        '    # old: guest_id = Column(Integer, ForeignKey("guest.id"))\n'
        '    return reservation_id  # reservation_id: int broke edits\n'
        'def get_guest(id: int):\n'
        '    pass\n'
    )
    findings = lint_file("backend/routers/reservation.py", content, contract)
    assert [(f.line, f.blocker) for f in findings] == [(5, True)]


def test_id_int_in_unrelated_file_is_not_flagged():
    contract = build_data_contract(_string_id_model())
    findings = lint_file(
        "backend/utils.py", "def helper(id: int):\n    pass\n", contract,
    )
    assert findings == []


# --------------------------------------------------------------------------- #
# Per-write feedback in ToolExecutor
# --------------------------------------------------------------------------- #
def test_write_file_result_carries_contract_warnings(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_string_id_model())
    result = json.loads(executor.execute("write_file", {
        "path": "frontend/src/api.ts",
        "content": "export const load = (rid) => parseInt(rid.id);",
    }))
    assert result["status"] == "written"
    assert "DATA-CONTRACT VIOLATIONS" in result["contract_warnings"]


def test_clean_write_has_no_warnings(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_string_id_model())
    result = json.loads(executor.execute("write_file", {
        "path": "frontend/src/api.ts",
        "content": "export const ok = true;",
    }))
    assert "contract_warnings" not in result


def test_modify_file_result_carries_contract_warnings(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_string_id_model())
    (tmp_path / "api.ts").write_text("const x = 1;", encoding="utf-8")
    result = json.loads(executor.execute("modify_file", {
        "path": "api.ts",
        "old_text": "const x = 1;",
        "new_text": "const x = parseInt(reservationId);",
    }))
    assert result["status"] == "modified"
    assert "parseInt" in result["contract_warnings"]


# --------------------------------------------------------------------------- #
# Phase-3 sweep + classification
# --------------------------------------------------------------------------- #
def test_phase3_sweep_finds_and_classifies(tmp_path):
    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / "backend" / "routers" / "reservation.py").write_text(
        'def run(id: int):\n    return {"status": "executed"}\n',
        encoding="utf-8",
    )
    shim = types.SimpleNamespace(
        output_dir=str(tmp_path), domain_model=_string_id_model(),
    )
    issues = LLMOrchestrator._collect_data_contract_issues(shim)
    assert len(issues) == 2
    assert all(i.startswith("data contract:") for i in issues)
    assert all(_classify_issue(i).severity == "blocker" for i in issues)


def test_advisory_findings_classify_as_warning():
    issue = _classify_issue(
        "data contract (advisory): frontend/src/api.ts line 3: create "
        "request appears to send an `id`"
    )
    assert issue.severity == "warning"


def test_sweep_without_domain_model_is_empty(tmp_path):
    shim = types.SimpleNamespace(output_dir=str(tmp_path), domain_model=None)
    assert LLMOrchestrator._collect_data_contract_issues(shim) == []


# --------------------------------------------------------------------------- #
# Prompt section
# --------------------------------------------------------------------------- #
def test_prompt_contains_data_contract_section():
    prompt = build_system_prompt(
        domain_model=_string_id_model(),
        gui_model=None,
        agent_model=None,
        inventory="",
        instructions="Build the app",
        max_turns=20,
    )
    assert "## Data contract" in prompt
    assert "`Reservation.id`: **str** (TypeScript: `string`)" in prompt
    assert "HTTP 501" in prompt


def test_prompt_has_no_contract_section_without_domain_model():
    prompt = build_system_prompt(
        domain_model=None,
        gui_model=None,
        agent_model=None,
        inventory="",
        instructions="Build the app",
        max_turns=20,
    )
    assert "## Data contract" not in prompt


def test_executed_with_real_impl_in_file_is_not_flagged():
    """The generated method endpoint answers "executed" after actually
    running the modeled body via a _impl function — that's honest."""
    contract = build_data_contract(_string_id_model())
    content = (
        "def _check_in_impl(database):\n"
        "    return 1\n"
        "result = _check_in_impl(database)\n"
        'return {"status": "executed", "result": result}\n'
    )
    assert lint_file("backend/routers/reservation.py", content, contract) == []


def test_string_pk_scaffold_mints_ids_and_types_fks(tmp_path):
    """A string-PK scaffold must mint the
    id server-side (uuid default) and type relationship fields str."""
    import json as _json
    guest = Class(name="Guest")
    guest.attributes = {
        Property(name="id", type=StringType, is_id=True),
        Property(name="name", type=StringType),
    }
    reservation = Class(name="Reservation")
    reservation.attributes = {
        Property(name="id", type=StringType, is_id=True),
        Property(name="date", type=StringType),
    }
    from besser.BUML.metamodel.structural import BinaryAssociation, Multiplicity, UNLIMITED_MAX_MULTIPLICITY
    assoc = BinaryAssociation(name="Guest_Reservation", ends={
        Property(name="guest", type=guest, multiplicity=Multiplicity(1, 1)),
        Property(name="reservations", type=reservation,
                 multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)),
    })
    model = DomainModel(name="Hotel", types={guest, reservation}, associations={assoc})
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=model)
    result = _json.loads(executor.execute("generate_fastapi_backend", {}))
    assert result["status"] == "ok"

    sqla = (tmp_path / "backend" / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "default=_new_str_id" in sqla          # server mints string ids
    assert "def _new_str_id" in sqla
    pyd = (tmp_path / "backend" / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "guest: str" in pyd                     # FK field typed str, not int
    assert "reservations: Optional[List[str]]" in pyd


def test_framework_switch_is_blocked_phase3(tmp_path):
    """Observed live: qwen rewrote a FastAPI scaffold into Flask.
    Phase 3 must report it as a blocker."""
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "app.py").write_text(
        "from flask import Flask\napp = Flask(__name__)\n", encoding="utf-8")
    shim = types.SimpleNamespace(
        output_dir=str(tmp_path), _generator_used="generate_fastapi_backend",
        _scaffold_family=lambda: "fastapi",
        _instructions="Build a hotel booking API",   # never named Flask
    )
    issues = LLMOrchestrator._collect_framework_switch_issues(shim)
    assert len(issues) == 1
    assert "framework switch" in issues[0]
    assert _classify_issue(issues[0]).severity == "blocker"


def test_no_framework_switch_for_from_scratch_runs(tmp_path):
    """No deterministic scaffold -> the model may pick any framework."""
    (tmp_path / "app.py").write_text("from flask import Flask\n", encoding="utf-8")
    shim = types.SimpleNamespace(
        output_dir=str(tmp_path), _generator_used=None,
        _scaffold_family=lambda: None,
        _instructions="Build something in Flask",
    )
    assert LLMOrchestrator._collect_framework_switch_issues(shim) == []


def test_write_time_framework_switch_warning(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.set_scaffold_family("fastapi")
    result = json.loads(executor.execute("write_file", {
        "path": "backend/app.py",
        "content": "from flask import Flask\napp = Flask(__name__)\n",
    }))
    assert "FRAMEWORK SWITCH" in result["contract_warnings"]
    clean = json.loads(executor.execute("write_file", {
        "path": "backend/ok.py",
        "content": "from fastapi import APIRouter\n",
    }))
    assert "contract_warnings" not in clean


class TestAFrameworkTheUserAskedForIsNotASwitch:
    """"Build a Flask REST API" must not be a hard-constraint violation.

    The generator selector's keyword fallback maps "backend" / "API" / "REST"
    to FastAPI and has no Flask generator, so a Flask request got a FastAPI
    scaffold. Both enforcement sites then compared generated imports
    against the scaffold ALONE: the write-time lint warned the model it was
    violating a hard constraint, and Phase 3 raised a blocker telling it to
    "Remove the rewrite and extend the existing fastapi app" -- for doing
    exactly what the user asked.

    The gap sanitizer already drew this line (``r not in low_instr``). The rule
    now lives in one place, stack_metadata.effective_rivals, so the two
    enforcing sites cannot drift from it again.

    This does NOT fix the selector choosing FastAPI for a Flask request; it
    stops the user being told their own request is a violation.
    """

    FLASK = "from flask import Flask\napp = Flask(__name__)\n"

    def _shim(self, tmp_path, instructions):
        return types.SimpleNamespace(
            output_dir=str(tmp_path), _generator_used="generate_fastapi_backend",
            _scaffold_family=lambda: "fastapi", _instructions=instructions,
        )

    @pytest.mark.parametrize("instructions", [
        "Build me a Flask REST API for a small inventory",
        "build a flask api",                       # case
        "Use Flask, not FastAPI, for the backend",
        "Do not use Flask anywhere",                # suppressing is the safe direction
    ])
    def test_phase3_does_not_block_a_requested_framework(self, tmp_path, instructions):
        """The regression."""
        (tmp_path / "backend").mkdir()
        (tmp_path / "backend" / "app.py").write_text(self.FLASK, encoding="utf-8")

        shim = self._shim(tmp_path, instructions)

        assert LLMOrchestrator._collect_framework_switch_issues(shim) == []

    def test_the_original_incident_is_still_blocked(self, tmp_path):
        """A free model rewrote a FastAPI scaffold into an
        unbootable Flask hybrid. Nothing in that request said Flask."""
        (tmp_path / "backend").mkdir()
        (tmp_path / "backend" / "app.py").write_text(self.FLASK, encoding="utf-8")

        shim = self._shim(tmp_path, "Build a hotel booking system with rooms and bookings")
        issues = LLMOrchestrator._collect_framework_switch_issues(shim)

        assert len(issues) == 1
        assert "framework switch" in issues[0]
        assert _classify_issue(issues[0]).severity == "blocker"

    def test_only_the_named_rival_is_excused(self, tmp_path):
        """Asking for Flask does not licence a Django rewrite as well."""
        (tmp_path / "backend").mkdir()
        (tmp_path / "backend" / "d.py").write_text(
            "from django.db import models\n", encoding="utf-8")

        shim = self._shim(tmp_path, "Build me a Flask REST API")
        issues = LLMOrchestrator._collect_framework_switch_issues(shim)

        assert len(issues) == 1 and "django" in issues[0]

    def test_the_write_time_lint_agrees_with_phase3(self, tmp_path):
        """The two must not disagree: warned at write, blocked at validation,
        for the same file, is the worst of both."""
        executor = ToolExecutor(workspace=str(tmp_path))
        executor.set_scaffold_family("fastapi", "Build me a Flask REST API")

        result = json.loads(executor.execute("write_file", {
            "path": "backend/app.py", "content": self.FLASK,
        }))

        assert "FRAMEWORK SWITCH" not in (result.get("contract_warnings") or "")

    def test_the_write_time_lint_still_catches_an_unrequested_switch(self, tmp_path):
        executor = ToolExecutor(workspace=str(tmp_path))
        executor.set_scaffold_family("fastapi", "Build a hotel booking API")

        result = json.loads(executor.execute("write_file", {
            "path": "backend/app.py", "content": self.FLASK,
        }))

        assert "FRAMEWORK SWITCH" in result["contract_warnings"]
