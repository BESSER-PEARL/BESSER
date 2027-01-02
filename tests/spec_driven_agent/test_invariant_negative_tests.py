"""OCL invariants the generator enforces are tested with a request that breaks them (step-up plan S43).

The FastAPI scaffold turns a simple invariant (``context Room inv: self.capacity > 0``) into a
validator on the Create schema. Phase 2 edits that file and the create handler freely, and before
S43 no check would see a rule that stopped holding: the constructibility probe only sends inputs
that should be accepted. Now, after it has created a record of the class, the probe sends the same
create once more with only the rule's attributes changed to values that break it (found by
evaluating the generator's own validator expression) and reads the class's count before and after:

* refused (4xx) and not stored: nothing to report;
* created, or refused but stored, or a server error where the same request without the violation
  creates a record: a ``rule:`` blocker naming the route, the rule and the input;
* a rule the generator does not enforce (not translatable, or rejected by the OCL converter), or
  one no violating request could be built or sent for: ``rule unverified:``, a finding not confirmed.

Kill rule (WS4): untouched scaffolds of models with invariants (Shelf, a hotel, the conference
model) get no ``rule:`` finding; there the check is run before it may block anything.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DateType, DomainModel, Generalization, IntegerType, Multiplicity, Property,
    StringType, TimeDeltaType,
)
from besser.spec_driven_agent.pipeline.phase3_repair import Phase3RepairMixin
from besser.spec_driven_agent.validation import constructibility
from besser.spec_driven_agent.validation.constructibility import _issues_from_report, collect_constructibility_report
from besser.spec_driven_agent.validation.invariant_rules import valid_values
from besser.spec_driven_agent.validation.issues import (
    _classify_issue, finding_families, is_completion_issue, is_not_confirmed,
)
from besser.spec_driven_agent.validation.ui_probe import _payload_texts
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.prompt_budget import conference_model
from tests.spec_driven_agent.shelf_app import generate_backend, shelf_model

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _invariant(cls: Class, name: str, body: str) -> Constraint:
    return Constraint(name=name, context=cls, expression=f"context {cls.name} inv {name}: {body}", language="OCL")


def _room_model(*rules: str) -> DomainModel:
    room = Class(name="Room", attributes={Property(name="name", type=StringType),
                                          Property(name="capacity", type=IntegerType)})
    model = DomainModel(name="Hotel", types={room})
    model.constraints = {_invariant(room, f"rule{n}", body) for n, body in enumerate(rules or ("self.capacity > 0",))}
    return model


def _hotel_model() -> DomainModel:
    """A field rule, a compound field rule, a two-attribute date rule and a rule across a link."""
    room = Class(name="Room", attributes={Property(name="number", type=StringType),
                                          Property(name="capacity", type=IntegerType)})
    booking = Class(name="Booking", attributes={Property(name="guests", type=IntegerType),
                                                Property(name="checkIn", type=DateType),
                                                Property(name="checkOut", type=DateType)})
    holds = BinaryAssociation(name="Holds", ends={
        Property(name="rooms", type=room, multiplicity=Multiplicity(0, "*")),
        Property(name="booking", type=booking, multiplicity=Multiplicity(0, 1))})
    model = DomainModel(name="Hotel", types={room, booking}, associations={holds})
    model.constraints = {
        _invariant(room, "positiveCapacity", "self.capacity > 0"),
        _invariant(booking, "guestRange", "self.guests >= 1 and self.guests <= 8"),
        _invariant(booking, "datesInOrder", "self.checkIn <= self.checkOut"),
        _invariant(booking, "guestsFit", "self.guests <= self.rooms->collect(capacity)->sum()"),
    }
    return model


def _hotel_where_a_booking_without_rooms_is_fine() -> DomainModel:
    model = _hotel_model()
    booking = next(cls for cls in model.get_classes() if cls.name == "Booking")
    model.constraints = {rule for rule in model.constraints if rule.name != "guestsFit"} | {
        _invariant(booking, "guestsFit", "self.rooms->isEmpty() or self.guests <= self.rooms->collect(capacity)->sum()")}
    return model


def _shelf_with_rules() -> DomainModel:
    model = shelf_model()
    book = next(cls for cls in model.get_classes() if cls.name == "Book")
    model.constraints = {_invariant(book, "positivePages", "self.pages > 0"),
                         _invariant(book, "titled", "self.title <> ''")}
    return model


def _conference_with_rules() -> DomainModel:
    model = conference_model()
    classes = {cls.name: cls for cls in model.get_classes()}
    model.constraints = {
        _invariant(classes["Venue"], "positiveCapacity", "self.capacity > 0"),
        _invariant(classes["Review"], "scoreRange", "self.score >= 1 and self.score <= 5"),
        _invariant(classes["Ticket"], "freeOrPaid", "self.price >= 0.0"),
        _invariant(classes["Conference"], "endsAfterStart", "self.startDate <= self.endDate"),
        _invariant(classes["Sponsor"], "named", "self.name <> ''"),
        _invariant(classes["Room"], "fitsVenue", "self.seats <= self.venue.capacity"),
    }
    return model


def _probe(tmp_path: Path, model: DomainModel, seed=None) -> dict:
    generate_backend(tmp_path, model)
    if seed:
        seed(tmp_path / "backend")
    return collect_constructibility_report(str(tmp_path), model)


def _rule_findings(report: dict) -> list[str]:
    return [issue for issue in report["issues"] if issue.startswith(("rule:", "rule unverified:"))]


def _without_validator(field: str):
    """Seed: delete the Create schema's validator for ``field`` (the rule stops holding)."""
    def seed(backend: Path) -> None:
        schemas = backend / "pydantic_classes.py"
        text = schemas.read_text(encoding="utf-8")
        pattern = rf"    @field_validator\('{field}'\)\n    @classmethod\n    def validate_\w+_{field}_\d+\(cls, v\):\n.*?        return v\n"
        stripped, count = re.subn(pattern, "", text, flags=re.S)
        assert count == 1, f"the {field} validator is not in the scaffold"
        schemas.write_text(stripped, encoding="utf-8")
    return seed


# ------------------------------------------------------------------ the ticket's fixture


def test_an_enforced_invariant_passes_on_the_untouched_scaffold(tmp_path):
    report = _probe(tmp_path, _room_model())
    assert _rule_findings(report) == []
    [rule] = report["backends"][0]["rules"]
    assert (rule["entity"], rule["constraint"], rule["verdict"]) == ("Room", "rule0", "refused")
    assert rule["status"] == 422 and rule["payload"]["capacity"] <= 0


def test_a_removed_validator_is_a_rule_blocker(tmp_path):
    report = _probe(tmp_path, _room_model(), _without_validator("capacity"))
    [finding] = _rule_findings(report)
    assert finding.startswith("rule: backend: POST /room/ - ")
    assert "rule0" in finding and "self.capacity > 0" in finding and '"capacity": 0' in finding
    issue = _classify_issue(finding)
    assert issue.severity == "blocker" and is_completion_issue(issue)
    assert report["backends"][0]["rules"][0]["verdict"] == "accepted"
    assert user_sentence(finding) == "The rule rule0 of Room does not hold: in the test run, a Room that breaks it " \
                                     "was not refused."


def test_a_violation_that_crashes_the_handler_is_a_rule_blocker(tmp_path):
    def seed(backend: Path) -> None:
        _without_validator("capacity")(backend)
        router = backend / "routers" / "room.py"
        head = "async def create_room(room_data: RoomCreate, database: Session = Depends(get_db)) -> Room:\n"
        text = router.read_text(encoding="utf-8")
        assert head in text
        router.write_text(text.replace(head, head + "    assert room_data.capacity > 0\n", 1), encoding="utf-8")

    report = _probe(tmp_path, _room_model(), seed)
    [finding] = _rule_findings(report)
    assert finding.startswith("rule: backend: POST /room/ - ") and "server error" in finding
    assert report["backends"][0]["rules"][0]["verdict"] == "crashed"


def test_a_rule_the_generator_does_not_enforce_is_rule_unverified(tmp_path):
    model = _room_model("self.capacity > 0", "self.name.size() > 2")
    model.conversion_issues = [{"context": "Room", "name": "known", "expression": "context Room inv known: self.size > 1",
                                "reason": "Property 'size' not found in class 'Room'"}]
    findings = _rule_findings(_probe(tmp_path, model))
    assert len(findings) == 2, findings
    assert all(f.startswith("rule unverified: backend: ") for f in findings)
    assert any("rule1" in f and "self.name.size() > 2" in f and "does not enforce" in f for f in findings)
    assert any("known" in f and "rejected" in f for f in findings)
    for finding in findings:
        issue = _classify_issue(finding)
        assert issue.severity == "warning" and is_not_confirmed(issue)
    assert {user_sentence(f) for f in findings} == {
        f"The rule {name} of Room was not tested with a request that breaks it." for name in ("rule1", "known")}


def test_rules_past_the_time_cap_are_not_sent_and_read_unverified(monkeypatch):
    sent = []

    async def request(path, payload, variant):
        sent.append(variant)
        if variant[0] == "rule control":
            return None, {"status": 201, "outcome": "created", "body": "{}"}
        return None, {"status": 422, "outcome": "invalid", "body": ""}

    async def read_state(_read_path, _entity_id, _count_routes):
        return {"entity": None, "counts": {}}

    schemas = {"RoomCreate": {"properties": {"capacity": {"type": "integer"}}, "required": ["capacity"]}}
    case = {"entity": "Room", "constraint": "rule0", "expression": "self.capacity > 0", "values": {"capacity": 0}}
    args = (request, read_state, {"paths": {}}, schemas, {"Room": {}}, {}, {}, {"Room": ("/room/", "RoomCreate")},
            {"Room": ("base",)}, {"Room": 1}, 0, [case])
    [entry], _ = asyncio.run(constructibility._probe_rules(*args))
    assert entry["verdict"] == "refused" and sent == [("rule", "rule0"), ("rule control", "rule0")]
    monkeypatch.setattr(constructibility, "_RULE_CHECK_SECONDS", -1)
    [entry], _ = asyncio.run(constructibility._probe_rules(*args))
    assert entry["verdict"] == "untested" and "stops sending requests after" in entry["reason"]
    assert len(sent) == 2
    [finding] = _issues_from_report({"boot": "ok", "entities": {}, "rules": [entry]}, "backend")
    assert finding.startswith("rule unverified: backend: POST /room/ - Room invariant rule0")


def test_a_rule_finding_of_an_entity_first_created_by_the_attempt_is_newly_visible():
    """A repair that makes a class creatable lets the rule check run on it for the first time; the
    keep rule must not revert that attempt for the rule finding it reveals."""
    report = {"boot": "ok", "entities": {"Room": {"path": "/room/", "verdict": "created", "attempts": []}},
              "rules": [{"entity": "Room", "constraint": "rule0", "expression": "self.capacity > 0", "path": "/room/",
                         "values": {"capacity": 0}, "payload": {"capacity": 0}, "status": 200, "body": "{}",
                         "verdict": "accepted"}]}
    [issue] = _issues_from_report(report, "backend")
    assert finding_families(issue) == {("runtime", ""), ("dependent", "")}
    before = [{"boot": "ok", "entities": {"Room": {"path": "/room/", "verdict": "rejected"}}}]
    assert Phase3RepairMixin._newly_reachable(before, [{"backend": "backend", **report}])[0](issue)
    created_before = [{"boot": "ok", "entities": {"Room": {"path": "/room/", "verdict": "created"}}}]
    assert not Phase3RepairMixin._newly_reachable(created_before, [{"backend": "backend", **report}])[0](issue)


# ------------------------------------------------------------------ kill rule: untouched scaffolds


@pytest.mark.parametrize("name, model, unverified", [
    ("shelf", _shelf_with_rules, set()),
    ("hotel", _hotel_where_a_booking_without_rooms_is_fine, {"guestsFit"}),
    # The backend refuses the sample booking, which has no rooms: its rules stay unverified, and none is called broken.
    ("hotel, rooms needed", _hotel_model, {"guestsFit", "guestRange", "datesInOrder"}),
    ("conference", _conference_with_rules, {"fitsVenue"}),
])
def test_untouched_scaffolds_get_no_rule_blocker(name, model, unverified, tmp_path):
    report = _probe(tmp_path, model())
    findings = _rule_findings(report)
    assert [f for f in findings if f.startswith("rule:")] == [], name
    assert {rule["constraint"] for rule in report["backends"][0]["rules"]
            if rule["verdict"] == "untested"} == unverified, report["backends"][0]["rules"]
    assert len(findings) == len(unverified)
    tested = [rule for rule in report["backends"][0]["rules"] if rule["verdict"] != "untested"]
    assert tested and all(rule["verdict"] == "refused" for rule in tested), tested


def test_a_refusal_for_another_reason_does_not_pass_the_rule(tmp_path):
    """A booking app refuses a booking whose dates overlap one already stored (409). The rule check's
    create is built like the accepted one, so it carries the same dates: its refusal says nothing
    about the guests rule, here no longer enforced. The rule reads unverified, not passed."""
    def seed(backend: Path) -> None:
        _without_validator("guests")(backend)
        router = backend / "routers" / "booking.py"
        head = "async def create_booking(booking_data: BookingCreate, database: Session = Depends(get_db)) -> Booking:\n"
        text = router.read_text(encoding="utf-8")
        assert head in text
        router.write_text(text.replace(head, head + (
            "    if database.query(Booking).filter(Booking.checkIn == booking_data.checkIn).first():\n"
            "        raise HTTPException(status_code=409, detail='the dates overlap another booking')\n"), 1),
            encoding="utf-8")

    report = _probe(tmp_path, _hotel_where_a_booking_without_rooms_is_fine(), seed)
    guests = next(rule for rule in report["backends"][0]["rules"] if rule["constraint"] == "guestRange")
    assert guests["verdict"] == "untested", guests
    assert "without the violation" in guests["reason"] and "409" in guests["reason"]
    assert any(f.startswith("rule unverified: backend: POST /booking/ - Booking invariant guestRange")
               for f in _rule_findings(report))


def test_a_refused_create_that_was_stored_is_a_rule_blocker(tmp_path):
    """The handler writes the record, then refuses it: the client sees a 4xx, the record stays."""
    def seed(backend: Path) -> None:
        _without_validator("capacity")(backend)
        router = backend / "routers" / "room.py"
        text = router.read_text(encoding="utf-8")
        commit = "    database.commit()\n    database.refresh(db_room)\n    return db_room\n"
        assert commit in text
        router.write_text(text.replace(commit, commit.replace("    return db_room\n", (
            "    if db_room.capacity <= 0:\n"
            "        raise HTTPException(status_code=400, detail='capacity must be positive')\n"
            "    return db_room\n")), 1), encoding="utf-8")

    report = _probe(tmp_path, _room_model(), seed)
    [finding] = _rule_findings(report)
    assert finding.startswith("rule: backend: POST /room/ - ") and "yet stored the Room" in finding
    assert report["backends"][0]["rules"][0]["verdict"] == "stored"


def _member_model() -> DomainModel:
    """The rule is on an abstract parent; its subclass's Create schema inherits the validator."""
    person = Class(name="Person", is_abstract=True, attributes={Property(name="age", type=IntegerType)})
    patron = Class(name="Patron", attributes={Property(name="card", type=StringType)})
    model = DomainModel(name="Club", types={person, patron},
                        generalizations={Generalization(general=person, specific=patron)})
    model.constraints = {_invariant(person, "adult", "self.age >= 0")}
    return model


def test_a_rule_of_an_abstract_parent_is_tested_on_its_subclass(tmp_path):
    [rule] = _probe(tmp_path, _member_model())["backends"][0]["rules"]
    assert (rule["entity"], rule["path"], rule["verdict"]) == ("Person", "/patron/", "refused"), rule

    report = _probe(tmp_path / "removed", _member_model(), _without_validator("age"))
    [finding] = _rule_findings(report)
    assert finding.startswith("rule: backend: POST /patron/ - Person invariant adult ")


def _club_model() -> DomainModel:
    """Rules that refuse the probe's usual samples: a 1, a low that is not under its high, and a serial
    number that is the class's id. Every Visit needs a Member, so it is reached only through one."""
    party = Class(name="Party", is_abstract=True, attributes={Property(name="score", type=IntegerType)})
    firm = Class(name="Firm", attributes={Property(name="name", type=StringType)})
    member = Class(name="Member", attributes={Property(name="age", type=IntegerType)})
    visit = Class(name="Visit", attributes={Property(name="length", type=TimeDeltaType)})
    gauge = Class(name="Gauge", attributes={
        Property(name="serial", type=IntegerType, is_id=True), Property(name="low", type=IntegerType),
        Property(name="high", type=IntegerType)})
    visits = BinaryAssociation(name="Visits", ends={
        Property(name="member", type=member, multiplicity=Multiplicity(1, 1)),
        Property(name="visits", type=visit, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel(name="Club", types={party, firm, member, visit, gauge}, associations={visits},
                        generalizations={Generalization(general=party, specific=firm)})
    model.constraints = {
        _invariant(party, "goodScore", "self.score > 5"), _invariant(member, "adult", "self.age >= 18"),
        _invariant(gauge, "longSerial", "self.serial >= 1000"), _invariant(gauge, "spread", "self.low + 3 < self.high"),
    }
    return model


def test_a_class_whose_rule_excludes_the_usual_sample_is_created_and_its_rule_tested(tmp_path):
    report = _probe(tmp_path, _club_model())
    backend = report["backends"][0]
    assert {name: entry["verdict"] for name, entry in backend["entities"].items()} == {
        name: "created" for name in ("Firm", "Member", "Visit", "Gauge")}
    assert {rule["constraint"]: rule["verdict"] for rule in backend["rules"]} == {
        name: "refused" for name in ("goodScore", "adult", "longSerial", "spread")}, backend["rules"]
    assert report["issues"] == []


def test_a_broken_create_of_a_class_with_a_rule_is_found(tmp_path):
    def seed(backend: Path) -> None:
        router = backend / "routers" / "member.py"
        text = router.read_text(encoding="utf-8")
        head = "async def create_member(member_data: MemberCreate, database: Session = Depends(get_db)) -> Member:\n"
        assert head in text
        router.write_text(text.replace(head, head + "    raise RuntimeError('broken')\n", 1), encoding="utf-8")

    assert any(issue.startswith("create contract:") and "POST /member/" in issue
               for issue in _probe(tmp_path, _club_model(), seed)["issues"])


def test_values_that_abide_by_the_rules_are_not_made_from_an_expression_that_could_exhaust_memory():
    room = Class(name="Room", attributes={Property(name="code", type=StringType)})
    model = DomainModel(name="Hotel", types={room})
    model.constraints = {_invariant(room, "pattern", "self.code.matches('(?:(?:x?){300}){300}')")}
    assert valid_values(model) == {}
    model.constraints = {_invariant(room, "pattern", "self.code.matches('[A-Z][0-9]{3}')")}
    [values] = valid_values(model)["Room"]
    assert re.fullmatch("[A-Z][0-9]{3}", values["code"])


def _stricter_schema(**fields: str):
    """Seed: the app's Create schema asks more of a field than the model's rule does."""
    def seed(backend: Path) -> None:
        schemas = backend / "pydantic_classes.py"
        text = "from pydantic import Field\n" + schemas.read_text(encoding="utf-8")
        for field, limits in fields.items():
            text, count = re.subn(rf"^    {field}: (\w+)$", rf"    {field}: \1 = Field({limits})", text, flags=re.M)
            assert count == 1, f"{field} is not a plain required field of the scaffold"
        schemas.write_text(text, encoding="utf-8")
    return seed


@pytest.mark.parametrize("rules, limits", [
    (["self.capacity > 0"], {"capacity": "ge=10"}),
    (["self.capacity > 0"], {"capacity": "multiple_of=5"}),
    (["self.name <> ''"], {"name": "min_length=20"}),
    (["self.capacity >= 18"], {"capacity": "ge=21"}),
    (["self.capacity >= 18", "self.name <> ''"], {"name": "min_length=20"}),
], ids=["minimum", "step", "length", "minimum-above-the-rules", "one-field-each"])
def test_a_class_whose_schema_is_stricter_than_its_rule_is_created(tmp_path, rules, limits):
    report = _probe(tmp_path, _room_model(*rules), _stricter_schema(**limits))
    backend = report["backends"][0]
    assert backend["entities"]["Room"]["verdict"] == "created"
    assert {rule["verdict"] for rule in backend["rules"]} == {"refused"}
    assert report["issues"] == []


@pytest.mark.parametrize("rules", [("self.name <> ''",), ("self.name <> ''", "self.capacity >= 18")])
def test_a_text_that_satisfies_its_rule_stays_one_the_screen_check_can_look_for(tmp_path, rules):
    [entry] = _probe(tmp_path, _room_model(*rules))["backends"][0]["entities"].values()
    assert [attempt["outcome"] for attempt in entry["attempts"]] == ["created"]
    assert _payload_texts(entry["attempts"][0]) == ({"p1-room-name"}, {"p1-room-name"})
