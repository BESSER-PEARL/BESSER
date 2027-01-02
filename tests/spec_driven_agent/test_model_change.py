"""How a modify run's model relates to the one its base app was built from (#659).

Live second-run tests: with the same class names but changed attributes, the
modify run kept old and new attributes side by side and reported clean; told
nothing, it applied none of 5 attribute changes in 3/3 runs (hotel case m).
Given the full change list in the inventory and as a Phase 2 issue, it applied
all of them in 6/6 runs. Nothing compared the two models: the recipe stored
class names only.
"""
import json

import os

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    Multiplicity, PrimitiveDataType, Property, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.spec_driven_agent.planning.model_change import (
    LARGE, SMALL, UNRELATED, compare_models, compare_with_base, compare_with_recipe, describe_model_change,
    model_summary, pair_elements,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

# The hotel base model of the live test, reduced: {class: {attribute: type}}.
HOTEL = {
    "Booking": {"arrivalDate": "date", "bookingNumber": "str", "departureDate": "date"},
    "Employee": {"position": "str"},
    "Person": {"email": "str", "familyName": "str", "firstName": "str", "phone": "str"},
    "Room": {"description": "str", "maxOccupancy": "int", "roomNumber": "str"},
}


def _domain(classes: dict, optional=(), handled_by_min=1, enums=None) -> DomainModel:
    """``classes``: {class: {attribute: type}}; ``optional``: {"Class.attr"}."""
    built = {}
    for name, attrs in classes.items():
        built[name] = Class(name=name, attributes={
            Property(name=a, type=PrimitiveDataType(t), is_optional=f"{name}.{a}" in optional)
            for a, t in attrs.items()
        })
    types = set(built.values())
    for enum_name, literals in (enums or {}).items():
        types.add(Enumeration(enum_name, literals={EnumerationLiteral(lit) for lit in literals}))
    associations = set()
    if "Booking" in built and "Employee" in built:
        associations.add(BinaryAssociation(name="handledBy", ends={
            Property(name="handledBy", type=built["Employee"],
                     multiplicity=Multiplicity(handled_by_min, 1)),
            Property(name="bookingsHandled", type=built["Booking"],
                     multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)),
        }))
    return DomainModel(name="Hotel", types=types, associations=associations)


def _changed(**edits) -> dict:
    classes = {c: dict(a) for c, a in HOTEL.items()}
    for cls, attrs in edits.items():
        classes[cls] = attrs
    return classes


def _summary(classes, **kw) -> dict:
    return model_summary(_domain(classes, **kw))


# The live case m, minus the attributes not needed here.
CASE_M = _changed(
    Booking={"arrivalDate": "date", "bookingNumber": "int", "departureDate": "date"},
    Person={"dateOfBirth": "date", "email": "str", "familyName": "str", "firstName": "str"},
    Room={"amenities": "str", "floor": "int", "maxOccupancy": "int", "roomNumber": "str"},
)


# ----------------------------------------------------------------------
# The change list
# ----------------------------------------------------------------------


def test_case_m_lists_every_change_with_types_and_association_ends():
    lines = describe_model_change(_summary(HOTEL), _summary(CASE_M, handled_by_min=0))
    assert lines == [
        "Booking.bookingNumber type str -> int",
        "Person.dateOfBirth: date added",
        "Person.phone removed",
        "Room.amenities: str added",
        "Room.floor: int added",
        "Room.description removed",
        # Ends named by their owning class: handledBy points at Employee and
        # belongs to Booking.
        "association handledBy: Booking.handledBy[1..1] - Employee.bookingsHandled[0..*]"
        " -> Booking.handledBy[0..1] - Employee.bookingsHandled[0..*]",
    ]


def test_optionality_changes_are_listed():
    old = _summary(HOTEL, optional={"Person.phone"})
    new = _summary(HOTEL, optional={"Person.email"})
    assert describe_model_change(old, new) == [
        "Person.email required -> optional",
        "Person.phone optional -> required",
    ]
    added = _changed(Room={**HOTEL["Room"], "floor": "int"})
    assert describe_model_change(old, _summary(added, optional={"Person.phone", "Room.floor"})) == [
        "Room.floor: int (optional) added",
    ]


def test_value_range_changes_are_listed():
    def with_ranges(**ranges):
        model = _domain(HOTEL)
        for key, (low, high) in ranges.items():
            cls_name, attr_name = key.split("__")
            attr = next(a for a in model.get_class_by_name(cls_name).attributes if a.name == attr_name)
            attr.min_value, attr.max_value = low, high
        return model_summary(model)

    plain = with_ranges()
    assert "range" not in plain["classes"]["Room"]["attributes"]["maxOccupancy"]
    bounded = with_ranges(Room__maxOccupancy=(1, 8))
    assert bounded["classes"]["Room"]["attributes"]["maxOccupancy"]["range"] == "1..8"
    assert describe_model_change(plain, bounded) == ["Room.maxOccupancy value range none -> 1..8"]
    assert describe_model_change(bounded, with_ranges(Room__maxOccupancy=(1, None))) == [
        "Room.maxOccupancy value range 1..8 -> 1..",
    ]
    assert describe_model_change(bounded, plain) == ["Room.maxOccupancy value range 1..8 -> none"]
    assert describe_model_change(bounded, bounded) == []


def test_max_length_changes_are_listed():
    def with_lengths(**lengths):
        model = _domain(HOTEL)
        for key, length in lengths.items():
            cls_name, attr_name = key.split("__")
            attr = next(a for a in model.get_class_by_name(cls_name).attributes if a.name == attr_name)
            attr.max_length = length
        return model_summary(model)

    plain = with_lengths()
    assert "max_length" not in plain["classes"]["Person"]["attributes"]["email"]
    short = with_lengths(Person__email=50)
    assert short["classes"]["Person"]["attributes"]["email"]["max_length"] == 50
    assert describe_model_change(plain, short) == ["Person.email max length none -> 50"]
    assert describe_model_change(short, with_lengths(Person__email=100)) == [
        "Person.email max length 50 -> 100",
    ]
    assert describe_model_change(short, plain) == ["Person.email max length 50 -> none"]
    assert describe_model_change(short, short) == []


def test_precision_and_scale_changes_are_listed():
    def with_price(**kwargs):
        price = Property(name="price", type=PrimitiveDataType("float"), **kwargs)
        return model_summary(DomainModel(name="Shop", types={Class(name="Item", attributes={price})}))

    plain = with_price()
    assert "precision" not in plain["classes"]["Item"]["attributes"]["price"]
    money = with_price(precision=10, scale=2)
    entry = money["classes"]["Item"]["attributes"]["price"]
    assert (entry["precision"], entry["scale"]) == (10, 2)
    assert describe_model_change(plain, money) == ["Item.price precision and scale none -> (10, 2)"]
    assert describe_model_change(money, with_price(precision=12, scale=2)) == [
        "Item.price precision and scale (10, 2) -> (12, 2)",
    ]
    assert describe_model_change(money, plain) == ["Item.price precision and scale (10, 2) -> none"]
    assert describe_model_change(money, money) == []


def test_a_bound_written_as_int_or_as_float_is_the_same_range():
    def rating(low, high):
        model = _domain({"Room": {"rating": "float"}})
        attr = next(iter(model.get_class_by_name("Room").attributes))
        attr.min_value, attr.max_value = low, high
        return model_summary(model)

    assert describe_model_change(rating(0.0, 5.0), rating(0, 5)) == []
    assert describe_model_change(rating(-1.0, None), rating(-1, None)) == []
    assert describe_model_change(rating(None, 1e22), rating(None, 10 ** 22)) == []
    assert describe_model_change(rating(0.0, 5.0), rating(0, 5.5)) == ["Room.rating value range 0.0..5.0 -> 0..5.5"]
    assert describe_model_change(rating(0.0, None), rating(None, 0)) == ["Room.rating value range 0.0.. -> ..0"]


def _shelf(default=None, read_only=False, composite=False, navigable=True, enum_default=False) -> DomainModel:
    genre = Enumeration("Genre", literals={EnumerationLiteral("NOVEL"), EnumerationLiteral("ESSAY")})
    if enum_default:
        default = next(lit for lit in genre.literals if lit.name == "NOVEL")
    book = Class("Book", attributes={Property(
        "pages", genre if enum_default else PrimitiveDataType("int"), default_value=default, is_read_only=read_only)})
    shelf = Class("Shelf", attributes={Property("name", PrimitiveDataType("str"))})
    holds = BinaryAssociation("holds", ends={
        Property("books", book, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY), is_navigable=navigable),
        Property("shelf", shelf, multiplicity=Multiplicity(0, 1), is_composite=composite)})
    return DomainModel("Shelves", types={book, shelf, genre}, associations={holds})


@pytest.mark.parametrize("before, after, line", [
    ({}, {"default": 10}, "Book.pages default none -> '10'"),
    ({"default": 10}, {"default": 12}, "Book.pages default '10' -> '12'"),
    ({"default": 10}, {}, "Book.pages default '10' -> none"),
    ({}, {"read_only": True}, "Book.pages is now read-only"),
    ({}, {"composite": True}, "association holds: Book.shelf is now composite"),
    ({"composite": True}, {}, "association holds: Book.shelf is no longer composite"),
    ({}, {"navigable": False}, "association holds: Shelf.books is no longer navigable"),
])
def test_default_read_only_and_end_flag_changes_are_listed(before, after, line):
    """These change the generated code, but the comparison did not record them: the edit run saw no
    model change, regenerated nothing and said nothing (a composite end kept its books after the delete)."""
    old, new = json.loads(json.dumps(model_summary(_shelf(**before)))), model_summary(_shelf(**after))
    assert describe_model_change(old, new) == [line]
    assert compare_models(old, new).verdict == SMALL
    assert describe_model_change(new, new) == []


def test_an_enumeration_default_is_stored_by_its_literal_name():
    summary = model_summary(_shelf(enum_default=True))
    assert json.loads(json.dumps(summary)) == summary
    assert summary["classes"]["Book"]["attributes"]["pages"]["default"] == "NOVEL"


def test_a_recipe_from_before_these_were_recorded_gives_no_change():
    """An absent key says nothing about the old model, so it is no change."""
    old = json.loads(json.dumps(model_summary(_shelf())))
    pages = old["classes"]["Book"]["attributes"]["pages"]
    del pages["default"], pages["read_only"], old["associations"]["holds"]["end_flags"]
    for changed in ({"default": 10, "read_only": True, "composite": True}, {"navigable": False}):
        assert describe_model_change(old, model_summary(_shelf(**changed))) == []


def test_a_renamed_class_is_no_change_of_its_ends():
    old, renamed = model_summary(_shelf(composite=True)), _shelf(composite=True)
    renamed.get_class_by_name("Shelf").name = "Rack"
    lines = describe_model_change(old, model_summary(renamed))
    assert "class Shelf renamed to Rack" in lines and not [line for line in lines if "composite" in line], lines


@pytest.mark.parametrize("stored, shown", [("abc", "abc"), ("nan..5", "nan..5"), (5, "5"), ("1..2..3", "1..2..3")])
def test_a_recipe_range_that_is_not_two_numbers_is_compared_as_written(stored, shown):
    model = _domain({"Room": {"rating": "float"}})
    attr = next(iter(model.get_class_by_name("Room").attributes))
    attr.min_value, attr.max_value = 0, 5
    recorded = model_summary(model)
    recorded["classes"]["Room"]["attributes"]["rating"]["range"] = stored

    change = compare_with_recipe(json.dumps({"model": recorded}), model)

    assert change is not None and change.changes == (f"Room.rating value range {shown} -> 0..5",)
    assert describe_model_change(recorded, recorded) == []


def test_enumerations_classes_and_associations_added_or_removed():
    old = _summary(HOTEL, enums={"Status": ["OPEN", "CLOSED"], "Old": ["A"]})
    new_classes = {c: a for c, a in HOTEL.items() if c != "Employee"}
    new_classes["Invoice"] = {"total": "float"}
    new = _summary(new_classes, enums={"Status": ["OPEN", "PAID"], "Kind": ["X"]})
    assert describe_model_change(old, new) == [
        "class Invoice added",
        "class Employee removed",
        "enumeration Kind added: X",
        "enumeration Old removed",
        "enumeration Status literals CLOSED, OPEN -> OPEN, PAID",
        "association handledBy: Booking.handledBy[1..1] - Employee.bookingsHandled[0..*] -> removed",
    ]


def test_unchanged_model_has_no_change_lines():
    assert describe_model_change(_summary(HOTEL), _summary(HOTEL)) == []


# ----------------------------------------------------------------------
# Element ids: a rename reads as a rename
# ----------------------------------------------------------------------


def _with_ids(domain: DomainModel, ids: dict) -> DomainModel:
    """Set ``id`` on elements by name ("Class" / "Class.attr"), as the editor does."""
    for cls in domain.get_classes():
        if cls.name in ids:
            cls.id = ids[cls.name]
        for attr in cls.attributes:
            if f"{cls.name}.{attr.name}" in ids:
                attr.id = ids[f"{cls.name}.{attr.name}"]
    return domain


def test_renames_matched_by_id():
    base_ids = {"Room": "c-room", "Room.description": "a-desc", "Person": "c-person",
                "Booking": "c-booking", "Employee": "c-emp"}
    old = model_summary(_with_ids(_domain(HOTEL), base_ids))
    renamed = {c: dict(a) for c, a in HOTEL.items()}
    renamed["Guest"] = renamed.pop("Person")
    renamed["Room"]["amenities"] = renamed["Room"].pop("description")
    new_ids = {**base_ids, "Guest": "c-person", "Room.amenities": "a-desc"}
    new = model_summary(_with_ids(_domain(renamed), new_ids))

    assert old["classes"]["Room"]["attributes"]["description"]["id"] == "a-desc"
    assert describe_model_change(old, new) == [
        "class Person renamed to Guest",
        "Room.description renamed to Room.amenities",
    ]
    change = compare_models(old, new)
    # The class rename is kept; the attribute rename counts as gone.
    assert change.verdict == SMALL and change.gone == pytest.approx(1 / 15)
    assert change.removed == () and change.added == ()
    assert change.to_dict()["renamed"] == [
        {"from": "Person", "to": "Guest"},
        {"from": "Room.description", "to": "Room.amenities"},
    ]


def test_renaming_most_attributes_in_place_is_large_even_with_ids():
    # Hotel second-run case b: the classes stay, their attributes are renamed in
    # place. With ids every attribute pairs; the code still changes everywhere.
    ids = {f"{c}.{a}": f"{c}-{a}" for c, attrs in HOTEL.items() for a in attrs}
    old = model_summary(_with_ids(_domain(HOTEL), ids))
    renamed = {c: {f"{a}New": t for a, t in attrs.items()} for c, attrs in HOTEL.items()}
    new_ids = {f"{c}.{a}New": i for c_a, i in ids.items() for c, a in [c_a.split(".")]}
    change = compare_models(old, model_summary(_with_ids(_domain(renamed), new_ids)))
    assert change.verdict == LARGE and len(change.renamed) == 11
    assert change.removed == () and change.added == ()


def test_without_ids_the_same_rename_reads_as_remove_and_add():
    renamed = {c: dict(a) for c, a in HOTEL.items()}
    renamed["Room"]["amenities"] = renamed["Room"].pop("description")
    old, new = _summary(HOTEL), _summary(renamed)
    assert describe_model_change(old, new) == ["Room.amenities: str added", "Room.description removed"]
    change = compare_models(old, new)
    assert change.gone > 0 and change.removed == ("Room.description",)
    assert change.to_dict()["renamed"] == []


def test_an_id_on_one_side_only_falls_back_to_names():
    old = model_summary(_with_ids(_domain(HOTEL), {"Room": "c-room"}))
    assert describe_model_change(old, _summary(HOTEL)) == []


# The matching rule shared with the frontend and the modeling-agent.
def _entries(**ids):
    return {name: ({"id": i} if i else {}) for name, i in ids.items()}


def test_matching_rule():
    # 1. ids decide when both sides carry one: a swap of names is two renames,
    #    and the same name under a different id is another element.
    assert pair_elements(_entries(A="1", B="2"), _entries(A="2", B="1")) == [("A", "B"), ("B", "A")]
    assert pair_elements(_entries(Room="r1"), _entries(Room="r2")) == []
    # 2. otherwise by name, then by name ignoring case.
    assert pair_elements(_entries(Room="r1"), _entries(Room=None)) == [("Room", "Room")]
    assert pair_elements(_entries(Room=None), _entries(room=None)) == [("Room", "room")]
    # Never pair one element twice (a duplicated id).
    assert pair_elements(_entries(Room="x"), _entries(Room="x", Suite="x")) == [("Room", "Room")]
    # 3. classes only: the one unpaired class with the same attribute names.
    same = {"attributes": {"title": {}, "done": {}}}
    sig = lambda e: frozenset(e.get("attributes", {}))  # noqa: E731
    assert pair_elements({"Task": same}, {"Todo": same}, signature=sig) == [("Task", "Todo")]
    assert pair_elements({"Task": same}, {"Todo": same, "Chore": same}, signature=sig) == []


def test_verdict_change_list_and_renamed_agree_on_a_name_only_class_rename():
    renamed = {c: dict(a) for c, a in HOTEL.items()}
    renamed["Customer"] = renamed.pop("Person")
    change = compare_models(_summary(HOTEL), _summary(renamed))
    assert change.verdict == SMALL and change.gone == 0
    assert change.changes == ("class Person renamed to Customer",)
    assert change.renamed == (("Person", "Customer"),)
    assert change.removed == () and change.added == ()


def test_inheritance_and_abstract_changes_are_listed():
    def model(parent: bool, abstract: bool) -> DomainModel:
        person = Class(name="Person", attributes={Property(name="name", type=PrimitiveDataType("str"))},
                       is_abstract=abstract)
        employee = Class(name="Employee", attributes={Property(name="salary", type=PrimitiveDataType("float"))})
        generalizations = {Generalization(general=person, specific=employee)} if parent else set()
        return DomainModel(name="M", types={person, employee}, generalizations=generalizations)

    old, new = model_summary(model(False, False)), model_summary(model(True, True))
    assert describe_model_change(old, new) == [
        "class Employee: parent Person added",
        "class Person is now abstract",
    ]


# ----------------------------------------------------------------------
# Verdict (thresholds from the large-change experiment, by name)
# ----------------------------------------------------------------------


def test_added_attribute_is_small():
    change = compare_models(_summary(HOTEL), _summary(_changed(Room={**HOTEL["Room"], "floor": "int"})))
    assert change.verdict == SMALL and change.gone == 0
    assert change.added == ("Room.floor",)


def test_name_only_class_changes_are_small():
    renamed = {c: dict(a) for c, a in HOTEL.items()}
    renamed["Customer"] = renamed.pop("Person")
    assert compare_models(_summary(HOTEL), _summary(renamed)).verdict == SMALL
    lowered = {c.lower(): a for c, a in HOTEL.items()}
    assert compare_models(_summary(HOTEL), _summary(lowered)).verdict == SMALL


def test_same_classes_everything_else_changed_is_large():
    new = {
        "Booking": {"checkIn": "date", "checkOut": "date", "reference": "str"},
        "Employee": {"role": "str"},
        "Person": {"email": "str", "givenName": "str", "lastName": "str"},
        "Room": {"capacity": "int", "label": "str", "number": "str"},
    }
    change = compare_models(_summary(HOTEL), _summary(new))
    assert change.verdict == LARGE
    assert "Room.description" in change.removed and "Room.label" in change.added


def test_unrelated_model():
    new = {"Book": {"isbn": "str", "title": "str"}, "Loan": {"dueDate": "date"},
           "Fine": {"amount": "float", "paid": "bool"}}
    assert compare_models(_summary(HOTEL), _summary(new)).verdict == UNRELATED


def test_deleting_classes_is_large_not_another_app():
    kept = {c: HOTEL[c] for c in ("Person", "Room")}
    assert compare_models(_summary(HOTEL), _summary(kept)).verdict == LARGE
    assert compare_models(_summary(HOTEL), _summary({})).verdict == LARGE


def test_older_recipes():
    new = _summary(HOTEL)
    # Class names only (model-sync classes included): a verdict, no change list.
    assert compare_models({"classes": sorted(HOTEL)}, new).verdict == SMALL
    change = compare_models({"classes": sorted(HOTEL) + ["User"]}, new)
    assert change.basis == "classes" and change.removed == ("User",) and change.changes == ()
    # Malformed or empty: unknown.
    assert compare_models({"classes": "Room"}, new) is None
    assert compare_models({}, new) is None


def test_unknown_base_is_none(tmp_path):
    assert compare_with_base(str(tmp_path), None) is None
    assert compare_with_base(str(tmp_path), _domain(HOTEL)) is None  # no recipe


def test_a_linked_recipe_is_not_read(tmp_path):
    outside = tmp_path / "other_run"
    outside.mkdir()
    (outside / ".besser_recipe.json").write_text(
        json.dumps({"model": {"user_model": _summary(HOTEL)}}), encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    try:
        os.symlink(outside / ".besser_recipe.json", run / ".besser_recipe.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    assert compare_with_base(str(run), _domain(CASE_M)) is None


# ----------------------------------------------------------------------
# Wiring: the recipe records the user's model, a modify run lists the change
# ----------------------------------------------------------------------


class _Usage:
    estimated_cost = 0.0

    def summary(self):
        return {"api_calls": 0, "cost_usd": 0.0}


class _Client:
    model = "test-model"
    usage = _Usage()
    max_tokens = 4096

    def chat(self, system=None, messages=None, tools=None, **kwargs):
        from types import SimpleNamespace
        return {"stop_reason": "end_turn", "content": [SimpleNamespace(type="text", text="done")]}


def _orch(workspace, domain) -> LLMOrchestrator:
    return LLMOrchestrator(
        llm_client=_Client(), domain_model=domain, output_dir=str(workspace),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
    )


def test_recipe_records_the_users_full_model(tmp_path):
    _orch(tmp_path, _domain(HOTEL, optional={"Person.phone"}))._save_recipe("build it", elapsed=1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    user_model = recipe["model"]["user_model"]
    assert user_model["classes"]["Person"]["attributes"]["phone"] == {
        "type": "str", "optional": True, "default": None, "read_only": False}
    assert user_model["associations"]["handledBy"]["ends"] == (
        "Booking.handledBy[1..1] - Employee.bookingsHandled[0..*]")
    assert compare_with_base(str(tmp_path), _domain(HOTEL, optional={"Person.phone"})).changes == ()


def _modify(tmp_path, monkeypatch, recorded: dict, new_domain) -> tuple[LLMOrchestrator, dict]:
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"model": recorded}), encoding="utf-8")
    orch = _orch(tmp_path, new_domain)
    seen = {}
    for name in ("_validate_phase1_output", "_run_phase3_validation", "_create_snapshot",
                 "_remove_snapshot"):
        monkeypatch.setattr(orch, name, lambda *a, **k: [])
    monkeypatch.setattr(orch, "_run_phase2",
                        lambda instr, extra_issues=None: seen.update(instr=instr, issues=extra_issues))
    monkeypatch.setattr(orch, "_save_recipe", lambda instr, elapsed: None)
    monkeypatch.setattr(orch._trace, "write", lambda event, **kw: seen.setdefault(event, kw))
    orch.modify("Update the app to the updated class diagram")
    return orch, seen


def test_modify_gets_the_change_list_in_the_inventory_and_as_a_phase2_issue(tmp_path, monkeypatch):
    orch, seen = _modify(tmp_path, monkeypatch, {"user_model": _summary(HOTEL)},
                         _domain(CASE_M, handled_by_min=0))
    note = seen["issues"][0]
    assert note.startswith("The class model changed since the last run. Model change: "
                           "Booking.bookingNumber type str -> int; Person.dateOfBirth: date added; "
                           "Person.phone removed;")
    assert "association handledBy: Booking.handledBy[1..1]" in note
    assert note.endswith("Update the code (generated and hand-written files) to this model change. "
                         "The new model wins: do not bring back removed or renamed elements.")
    assert f"## Model change since the last run\n{note}" in orch._inventory
    # Context, not the user's words.
    assert seen["instr"] == "Update the app to the updated class diagram"
    assert seen["run_start"]["model_change"]["changes"][0] == "Booking.bookingNumber type str -> int"


def test_in_a_fix_run_the_reported_failure_leads_and_the_model_change_follows(tmp_path, monkeypatch):
    from besser.spec_driven_agent.pipeline.modify_run import ModifyRunMixin

    monkeypatch.setattr(ModifyRunMixin, "_fix_run_scoped_issues",
                        lambda self: ["The user reported this failure: X", "finding 1"])
    orch, seen = _modify(tmp_path, monkeypatch, {"user_model": _summary(HOTEL)},
                         _domain(CASE_M, handled_by_min=0))
    assert seen["issues"][0] == "The user reported this failure: X"
    assert seen["issues"][1].startswith("The class model changed since the last run.")
    assert seen["issues"][-1] == "finding 1"


def test_modify_without_a_model_change_adds_nothing(tmp_path, monkeypatch):
    orch, seen = _modify(tmp_path, monkeypatch, {"user_model": _summary(HOTEL)}, _domain(HOTEL))
    assert "Model change" not in orch._inventory
    assert not any("Model change" in issue for issue in seen["issues"])
    assert seen["run_start"]["model_change"]["verdict"] == SMALL


def test_no_change_list_from_an_older_class_only_recipe(tmp_path, monkeypatch):
    # Such a recipe lists model-sync classes too; a missing one proves nothing.
    orch, seen = _modify(tmp_path, monkeypatch, {"classes": sorted(HOTEL) + ["User"]},
                         _domain(CASE_M))
    assert orch._model_change.removed == ("User",)
    assert "Model change" not in orch._inventory and orch._render_model_change() == ""


def test_model_sync_classes_are_not_reported_removed_next_run(tmp_path):
    # Run 2 ("add login") model-synced a User class into the run's model; the
    # editor never received it. Run 3 with the unchanged editor model must not
    # read User as removed and tell the agent to delete it.
    orch = _orch(tmp_path, _domain(HOTEL))
    orch._modify_mode = True
    assert orch._apply_new_classes([{"name": "User", "attributes": [{"name": "username", "type": "str"}]}]) == 1
    orch._save_recipe("add login", elapsed=1.0)

    change = compare_with_base(str(tmp_path), _domain(HOTEL))
    assert change.verdict == SMALL and change.removed == () and change.changes == ()


def _regenerated(tmp_path, monkeypatch) -> LLMOrchestrator:
    """A modify run whose model change regeneration rewrote, merged, moved and removed files."""
    from besser.spec_driven_agent.pipeline import modify_run
    from besser.spec_driven_agent.pipeline.regeneration import Regeneration

    for name in ("a.py", "b.py", "c.py", "new.py"):
        (tmp_path / name).write_text("x = 1" + chr(10), encoding="utf-8")
    regeneration = Regeneration(
        generator="backend", replaced=["b.py"], added=["a.py"], merged=["c.py"],
        moved=[("old.py", "new.py")], removed=["gone.py"])
    monkeypatch.setattr(modify_run, "regenerate", lambda *a, **k: (regeneration, ""))
    orch = _orch(tmp_path, _domain(HOTEL))
    orch._modify_mode = True
    orch._seed_generator_used = "backend"
    orch._model_change = compare_models(model_summary(_domain(HOTEL)), model_summary(_domain(CASE_M)))
    orch._regenerate_generated_files()
    return orch


def _recorded(tmp_path) -> list:
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    return recipe.get("regenerated_files")


def test_a_modify_recipe_records_the_files_the_regeneration_changed(tmp_path, monkeypatch):
    _regenerated(tmp_path, monkeypatch)._save_recipe("rename a class", elapsed=1.0)
    # A moved file is one file, under its new path.
    assert _recorded(tmp_path) == ["a.py", "b.py", "c.py", "gone.py", "new.py"]


def test_a_resumed_modify_run_keeps_the_files_the_regeneration_changed(tmp_path, monkeypatch):
    state = _regenerated(tmp_path, monkeypatch)._modify_checkpoint_state()
    resumed = _orch(tmp_path, _domain(HOTEL))
    resumed._restore_modify_state(json.loads(json.dumps(state)))

    resumed._save_recipe("rename a class", elapsed=1.0)
    assert _recorded(tmp_path) == ["a.py", "b.py", "c.py", "gone.py", "new.py"]


def test_a_recipe_without_a_regeneration_has_no_regenerated_files(tmp_path):
    _orch(tmp_path, _domain(HOTEL))._save_recipe("build it", elapsed=1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert "regenerated_files" not in recipe

