"""What each concept of a class diagram means, said once for all generators.

A concept is a small model and what must hold for the code generated from it: functions whose name is the
sentence they check, and that answer True or False. They speak to an
:class:`~tests.generators.conformance.app.App`, the generated code behind a few verbs (make a record, read it,
delete it), so none of them mentions a generator.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from besser.BUML.metamodel.structural import (
    AnyType, Association, AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateTimeType, DateType,
    DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization, IntegerType, Metadata,
    Method, Multiplicity, Package, Parameter, Property, StringType, TimeDeltaType, TimeType,
)
from tests.generators.conformance.app import App

Check = Callable[[App], bool]


@dataclass(frozen=True)
class Concept:
    """One row of the table: ``model()`` builds the diagram, ``meaning`` are the checks of what it says."""

    id: str
    model: Callable[[], DomainModel]
    meaning: tuple[Check, ...]


CONCEPTS: dict[str, Concept] = {}


def concept(id: str, model: Callable[[], DomainModel], *meaning: Check) -> None:
    CONCEPTS[id] = Concept(id, model, meaning)


def sentence(check: Check) -> str:
    return check.__name__.replace("_", " ")


# ── small models ───────────────────────────────────────────────────────────

def item(*attributes, types=(), methods=(), constraints=(), **options) -> DomainModel:
    """One class ``Item`` with a ``label`` and the given attributes."""
    cls = Class("Item", attributes={Property("label", StringType), *attributes}, methods=set(methods), **options)
    return DomainModel("Shop", types={cls, *types}, constraints={rule(cls) for rule in constraints})


def named(name: str, *attributes, **options) -> Class:
    return Class(name, attributes={Property("name", StringType), *attributes}, **options)


def label(app, **values):
    return app.make("Item", label="a", **values)


def _saying(name: str, check: Check) -> Check:
    check.__name__ = name
    return check


def keeps(name: str, *values, as_="a_value_is_kept") -> Check:
    return _saying(as_, lambda app: all(app.get(label(app, **{name: value}), name) == value for value in values))


def refuses(name: str, *values, as_="a_value_of_another_type_is_refused") -> Check:
    return _saying(as_, lambda app: all(app.refuses("Item", label="a", **{name: value}) for value in values))


def left_out(name: str, value, as_="a_value_left_out_is_the_default") -> Check:
    return _saying(as_, lambda app: app.get(label(app), name) == value)


def a_record_without_the_value_is_refused(app):
    return app.refuses("Item", label="a")


# ── attributes ─────────────────────────────────────────────────────────────

_TYPES = {  # type, values to keep, the default as the editor stores it, that default, values to refuse
    "str": (StringType, ("text", 'it\'s "é" \\ 1'), "word", "word", (5,)),
    "int": (IntegerType, (42, 0, -7), "7", 7, ("many", 1.5)),
    "float": (FloatType, (1.5, 0.0), "9.99", 9.99, ("much",)),
    "bool": (BooleanType, (True, False), "true", True, ("maybe",)),
    "date": (DateType, (date(2024, 2, 29),), "2024-01-31", date(2024, 1, 31), ("someday",)),
    "time": (TimeType, (time(8, 30, 15),), "08:30:15", time(8, 30, 15), ("noon",)),
    "datetime": (DateTimeType, (datetime(2024, 2, 29, 8, 30, 15),), "2024-01-31T08:30:15",
                 datetime(2024, 1, 31, 8, 30, 15), ("someday",)),
    "timedelta": (TimeDeltaType, (timedelta(days=1, hours=2, seconds=5),), "1 day, 2:00:05",
                  timedelta(days=1, hours=2, seconds=5), ("long",)),
}
for _name, (_type, _kept, _raw, _default, _wrong) in _TYPES.items():
    concept(f"type_{_name}", lambda type_=_type: item(Property("value", type_)),
            keeps("value", *_kept), refuses("value", *_wrong), a_record_without_the_value_is_refused)
    concept(f"default_{_name}", lambda type_=_type, raw=_raw: item(Property("value", type_, default_value=raw)),
            left_out("value", _default), keeps("value", *_kept, as_="a_given_value_wins"))
concept("type_any", lambda: item(Property("value", AnyType)),
        keeps("value", "text", as_="a_text_is_kept"), keeps("value", 5, as_="a_number_is_kept"))


def values_left_out_are_empty(app):
    record = label(app)
    return [app.get(record, name) for name in ("note", "size", "day")] == [None, None, None]


concept("optional", lambda: item(Property("note", StringType, is_optional=True),
                                 Property("size", IntegerType, multiplicity=Multiplicity(0, 1)),
                                 Property("day", DateType, is_optional=True)),
        values_left_out_are_empty, keeps("size", 3))


def several_numbers_are_kept_in_order(app):
    return app.get(label(app, tags=[], sizes=[3, 1]), "sizes") == [3, 1]


def one_of_another_type_is_refused(app):
    return app.refuses("Item", label="a", tags=[], sizes=[1, "many"])


concept("many_values", lambda: item(Property("tags", StringType, multiplicity=Multiplicity(0, "*")),
                                    Property("sizes", IntegerType, multiplicity=Multiplicity(0, "*"))),
        keeps("tags", ["b", "a, c"], [], as_="several_texts_are_kept_in_order"), several_numbers_are_kept_in_order,
        one_of_another_type_is_refused, left_out("tags", [], as_="values_left_out_are_an_empty_list"))
concept("many_values_bounds", lambda: item(Property("tags", StringType, multiplicity=Multiplicity(1, 3))),
        keeps("tags", ["a"], ["a", "b", "c"], as_="values_within_the_bounds_are_kept"),
        refuses("tags", [], as_="fewer_values_are_refused"),
        refuses("tags", ["a", "b", "c", "d"], as_="more_values_are_refused"))


def with_status(**options) -> Callable[[], DomainModel]:
    def model() -> DomainModel:
        status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
        return item(Property("status", status, **options), types=[status])
    return model


_another_word_is_refused = refuses("status", "LOST", as_="another_word_is_refused")
concept("enumeration", with_status(), keeps("status", "OPEN", "DONE", as_="a_literal_is_kept"),
        _another_word_is_refused, a_record_without_the_value_is_refused)
concept("enumeration_default", with_status(default_value="DONE"),
        left_out("status", "DONE"), keeps("status", "OPEN", as_="a_given_literal_wins"))
concept("enumeration_optional", with_status(is_optional=True),
        left_out("status", None, as_="a_value_left_out_is_empty"), keeps("status", "OPEN", as_="a_literal_is_kept"))
concept("enumeration_many", with_status(multiplicity=Multiplicity(0, "*")),
        keeps("status", ["DONE", "OPEN"], [], as_="several_literals_are_kept"),
        refuses("status", ["OPEN", "LOST"], as_="another_word_is_refused"))
concept("max_length", lambda: item(Property("code", StringType, max_length=5)),
        keeps("code", "12345", as_="a_text_of_that_length_is_kept"),
        refuses("code", "123456", as_="a_longer_text_is_refused"))


def a_single_bound_holds(app):
    return app.refuses("Item", label="a", age=1, price=0.4)


def an_empty_optional_value_is_accepted(app):
    return app.get(label(app, age=1), "price") is None


concept("value_range", lambda: item(Property("age", IntegerType, min_value=0, max_value=130),
                                    Property("price", FloatType, min_value=0.5, is_optional=True)),
        keeps("age", 0, 130, as_="the_bounds_are_kept"),
        refuses("age", -1, 131, as_="a_value_outside_the_bounds_is_refused"),
        a_single_bound_holds, an_empty_optional_value_is_accepted)


def the_value_cannot_be_changed(app):
    return app.cannot_change(label(app), state="old")


concept("read_only", lambda: item(Property("state", StringType, is_read_only=True, default_value="new")),
        left_out("state", "new"), the_value_cannot_be_changed)


def a_record_is_made_without_the_value(app):
    return app.get(label(app), "label") == "a"


concept("derived", lambda: item(Property("total", IntegerType, is_derived=True)), a_record_is_made_without_the_value)


def the_class_works_with_the_value(app):
    return app.get(label(app, pin="1", open="o"), "open") == "o"


def the_value_is_not_public(app):
    return not app.shows_publicly(label(app, pin="1", open="o"), "pin")


concept("private", lambda: item(Property("pin", StringType, visibility="private"), Property("open", StringType)),
        the_class_works_with_the_value, the_value_is_not_public)

# ── identity ───────────────────────────────────────────────────────────────


def a_second_record_with_the_value_is_refused(app):
    label(app, sku="a1")
    return app.refuses_a_twin("Item", label="b", sku="a1")


concept("external_id", lambda: item(Property("sku", StringType, is_external_id=True)),
        keeps("sku", "a0"), a_second_record_with_the_value_is_refused)


def records_that_share_one_part_are_accepted(app):
    return app.get(label(app, country="LU", number=1), "number") != app.get(label(app, country="LU", number=2), "number")


def a_second_record_with_the_same_pair_is_refused(app):
    label(app, country="FR", number=1)
    return app.refuses_a_twin("Item", label="b", country="FR", number=1)


concept("external_id_pair", lambda: item(Property("country", StringType, is_external_id=True),
                                         Property("number", IntegerType, is_external_id=True)),
        records_that_share_one_part_are_accepted, a_second_record_with_the_same_pair_is_refused)


def shelves(key_type) -> Callable[[], DomainModel]:
    def model() -> DomainModel:
        shelf, book = named("Shelf", Property("code", key_type, is_id=True)), named("Book")
        return DomainModel("Library", types={shelf, book}, associations={BinaryAssociation("holds", {
            Property("shelf", shelf), Property("books", book, multiplicity=Multiplicity(0, "*"))})})
    return model


def no_record_is_without_an_identifier(app):
    """It is refused, or gets one: a database numbers the records of a whole-number key itself."""
    return app.refuses("Shelf", name="s") or app.get(app.all("Shelf")[-1], "code") is not None


def identified_by(*keys) -> tuple[Check, ...]:
    def the_given_identifier_is_kept(app):
        return app.get(app.make("Shelf", code=keys[0], name="s"), "code") == keys[0]

    def a_second_record_with_it_is_refused(app):
        app.make("Shelf", code=keys[1], name="s")
        return app.refuses_a_twin("Shelf", code=keys[1], name="t")

    def a_link_leads_to_the_record(app):
        shelf = app.make("Shelf", code=keys[2], name="s")
        return app.get(app.make("Book", name="b", shelf=shelf), "shelf") == shelf

    return the_given_identifier_is_kept, a_second_record_with_it_is_refused, a_link_leads_to_the_record


concept("identifier_int", shelves(IntegerType), *identified_by(7, 8, 9), no_record_is_without_an_identifier)
concept("identifier_str", shelves(StringType), *identified_by("K-7", "K-8", "K-9"),
        no_record_is_without_an_identifier)


# ── classes ────────────────────────────────────────────────────────────────

def animals(levels: int = 1, abstract: bool = False, owned: bool = False) -> DomainModel:
    animal = named("Animal", is_abstract=abstract)
    dog = Class("Dog", attributes={Property("breed", StringType)})
    types, generalizations, associations = {animal, dog}, {Generalization(animal, dog)}, set()
    if levels > 1:
        puppy = Class("Puppy", attributes={Property("weeks", IntegerType)})
        types.add(puppy)
        generalizations.add(Generalization(dog, puppy))
    if owned:
        owner = named("Owner")
        types.add(owner)
        associations.add(BinaryAssociation("has", {
            Property("owner", owner, multiplicity=Multiplicity(0, 1)),
            Property("animals", animal, multiplicity=Multiplicity(0, "*"))}))
    return DomainModel("Zoo", types=types, generalizations=generalizations, associations=associations)


def _dog(app, **values):
    return app.make("Dog", name="Rex", breed="corgi", **values)


def no_record_of_the_class_itself_is_made(app):
    return app.refuses("Animal", name="x")


def a_subclass_has_the_inherited_attributes_and_its_own(app):
    record = _dog(app)
    return (app.get(record, "name"), app.get(record, "breed")) == ("Rex", "corgi")


def an_inherited_attribute_stays_required(app):
    return app.refuses("Dog", breed="corgi")


def a_record_of_a_subclass_is_one_of_the_class(app):
    return _dog(app) in app.all("Animal")


concept("abstract_class", lambda: animals(abstract=True),
        no_record_of_the_class_itself_is_made, a_subclass_has_the_inherited_attributes_and_its_own)
concept("inheritance", animals, a_subclass_has_the_inherited_attributes_and_its_own,
        an_inherited_attribute_stays_required, a_record_of_a_subclass_is_one_of_the_class)


def _puppy(app):
    return app.make("Puppy", name="Tim", breed="corgi", weeks=3)


def a_class_has_the_attributes_of_all_levels(app):
    record = _puppy(app)
    return [app.get(record, name) for name in ("name", "breed", "weeks")] == ["Tim", "corgi", 3]


def its_record_is_one_of_every_class_above(app):
    record = _puppy(app)
    return record in app.all("Dog") and record in app.all("Animal")


concept("inheritance_levels", lambda: animals(levels=2), a_class_has_the_attributes_of_all_levels,
        its_record_is_one_of_every_class_above)


def a_subclass_has_the_inherited_link(app):
    owner = app.make("Owner", name="Ann")
    return app.get(_dog(app, owner=owner), "owner") == owner


def a_link_to_the_class_accepts_a_subclass(app):
    record = _dog(app)
    return app.get(app.make("Owner", name="Ann", animals=[record]), "animals") == [record]


concept("inheritance_link", lambda: animals(owned=True), a_subclass_has_the_inherited_link,
        a_link_to_the_class_accepts_a_subclass)


def two_parents() -> DomainModel:
    swimmer = Class("Swimmer", attributes={Property("depth", IntegerType)}, is_abstract=True)
    flyer = Class("Flyer", attributes={Property("height", IntegerType)}, is_abstract=True)
    duck = named("Duck")
    return DomainModel("Pond", types={swimmer, flyer, duck},
                       generalizations={Generalization(swimmer, duck), Generalization(flyer, duck)})


def the_class_has_the_attributes_of_both(app):
    record = app.make("Duck", name="D", depth=2, height=30)
    return [app.get(record, name) for name in ("name", "depth", "height")] == ["D", 2, 30]


concept("inheritance_two_parents", two_parents, the_class_has_the_attributes_of_both)


# ── associations ───────────────────────────────────────────────────────────

def linked(team_end: tuple, players_end: tuple, **team_options) -> Callable[[], DomainModel]:
    """``Team`` and ``Player``, with the multiplicity of the ends ``team`` and ``players``."""
    def model() -> DomainModel:
        team, player = named("Team"), named("Player")
        return DomainModel("League", types={team, player}, associations={BinaryAssociation("plays", {
            Property("team", team, multiplicity=Multiplicity(*team_end), **team_options),
            Property("players", player, multiplicity=Multiplicity(*players_end))})})
    return model


def _player(app, name="p", **ends):
    return app.make("Player", name=name, **ends)


def _team(app, **ends):
    return app.make("Team", name="t", **ends)


def a_link_made_on_the_one_side_is_seen_from_both(app):
    player = _player(app)
    team = _team(app, players=[player])
    return app.get(team, "players") == [player] and app.get(player, "team") == team


def a_link_made_on_the_many_side_is_seen_from_both(app):
    team = _team(app)
    player = _player(app, team=team)
    return app.get(team, "players") == [player] and app.get(player, "team") == team


def a_player_exists_without_a_team(app):
    return app.get(_player(app), "team") is None


def a_team_exists_without_players(app):
    return app.get(_team(app), "players") == []


def a_player_without_its_required_team_is_refused(app):
    return app.refuses("Player", name="p")


def a_team_without_a_required_player_is_refused(app):
    return app.refuses("Team", name="t", players=[])


concept("one_to_many_optional", linked((0, 1), (0, "*")), a_link_made_on_the_one_side_is_seen_from_both,
        a_link_made_on_the_many_side_is_seen_from_both, a_player_exists_without_a_team, a_team_exists_without_players)
concept("one_to_many_required", linked((1, 1), (0, "*")), a_link_made_on_the_many_side_is_seen_from_both,
        a_player_without_its_required_team_is_refused, a_team_exists_without_players)
concept("one_to_many_min_one", linked((0, 1), (1, "*")), a_link_made_on_the_one_side_is_seen_from_both,
        a_team_without_a_required_player_is_refused)


def a_link_between_many_is_seen_from_both(app):
    player = _player(app)
    team = _team(app, players=[player])
    return app.get(team, "players") == [player] and app.get(player, "team") == [team]


def several_links_are_kept_on_both_sides(app):
    players = [_player(app, name) for name in "pq"]
    teams = [_team(app, players=players) for _ in range(2)]
    return [len(app.get(team, "players")) for team in teams] == [2, 2] and len(app.get(players[0], "team")) == 2


concept("many_to_many_optional", linked((0, "*"), (0, "*")), a_link_between_many_is_seen_from_both,
        several_links_are_kept_on_both_sides, a_team_exists_without_players)
concept("many_to_many_required", linked((0, "*"), (1, "*")), a_link_between_many_is_seen_from_both,
        a_team_without_a_required_player_is_refused)


def a_link_of_one_to_one_is_seen_from_both(app):
    team = _team(app)
    player = _player(app, team=team)
    return app.get(player, "team") == team and app.get(team, "players") == player


def a_second_link_to_the_same_record_is_not_kept(app):
    team = _team(app)
    _player(app, team=team)
    return app.refuses("Player", name="q", team=team) or app.get(team, "players") == app.all("Player")[-1]


def both_exist_without_a_link(app):
    return app.get(_team(app), "players") is None and app.get(_player(app), "team") is None


concept("one_to_one_optional", linked((0, 1), (0, 1)), a_link_of_one_to_one_is_seen_from_both,
        a_second_link_to_the_same_record_is_not_kept, both_exist_without_a_link)
concept("one_to_one_required", linked((1, 1), (0, 1)), a_link_of_one_to_one_is_seen_from_both,
        a_second_link_to_the_same_record_is_not_kept, a_player_without_its_required_team_is_refused)


def links_within_the_bounds_are_kept(app):
    return len(app.get(_team(app, players=[_player(app, name) for name in "pq"]), "players")) == 2


def fewer_links_are_refused(app):
    return app.refuses("Team", name="t", players=[_player(app)])


def more_links_are_refused(app):
    return app.refuses("Team", name="t", players=[_player(app, name) for name in "pqrs"])


concept("link_bounds", linked((0, "*"), (2, 3)), links_within_the_bounds_are_kept, fewer_links_are_refused,
        more_links_are_refused)


def the_navigable_end_is_offered(app):
    return app.offers("Team", "players")


def the_other_end_is_not(app):
    return not app.offers("Player", "team")


concept("navigability", linked((0, 1), (0, "*"), is_navigable=False), the_navigable_end_is_offered, the_other_end_is_not)


def orders(low: int, composite: bool) -> Callable[[], DomainModel]:
    def model() -> DomainModel:
        order, line = named("Order"), named("Line")
        return DomainModel("Sales", types={order, line}, associations={BinaryAssociation("has", {
            Property("order", order, multiplicity=Multiplicity(low, 1), is_composite=composite),
            Property("lines", line, multiplicity=Multiplicity(0, "*"))})})
    return model


def _order_and_line(app):
    order = app.make("Order", name="o")
    return order, app.make("Line", name="l", order=order)


def a_part_knows_its_whole(app):
    order, line = _order_and_line(app)
    return app.get(line, "order") == order and app.get(order, "lines") == [line]


def deleting_the_whole_deletes_its_parts(app):
    order, line = _order_and_line(app)
    app.delete(order)
    return not app.exists(order) and not app.exists(line)


def deleting_a_part_keeps_the_whole(app):
    order, line = _order_and_line(app)
    app.delete(line)
    return app.exists(order) and not app.exists(line)


def a_part_exists_without_a_whole(app):
    return app.get(app.make("Line", name="l"), "order") is None


def a_part_outlives_the_whole(app):
    """Deleting the whole lets the part go, or is refused as long as there is a part."""
    order, line = _order_and_line(app)
    return app.exists(line) if app.cannot_delete(order) else app.get(line, "order") is None


concept("composition", orders(1, True), a_part_knows_its_whole, deleting_the_whole_deletes_its_parts,
        deleting_a_part_keeps_the_whole)
concept("composition_optional", orders(0, True), a_part_knows_its_whole, a_part_exists_without_a_whole,
        deleting_the_whole_deletes_its_parts)
# The editor draws it with a diamond; the model holds an association like any other.
concept("aggregation", orders(0, False), a_part_knows_its_whole, a_part_outlives_the_whole)


def enrolments() -> DomainModel:
    student, course = named("Student"), named("Course")
    takes = BinaryAssociation("takes", {Property("students", student, multiplicity=Multiplicity(0, "*")),
                                        Property("courses", course, multiplicity=Multiplicity(0, "*"))})
    enrollment = AssociationClass("Enrollment", {Property("grade", IntegerType)}, takes)
    return DomainModel("School", types={student, course, enrollment}, associations={takes})


def _enrolled(app):
    student, course = app.make("Student", name="s"), app.make("Course", name="c")
    return student, course, app.make("Enrollment", grade=5, students=student, courses=course)


def a_link_keeps_its_attribute_and_both_ends(app):
    student, course, link = _enrolled(app)
    return [app.get(link, name) for name in ("grade", "students", "courses")] == [5, student, course]


def a_linked_record_is_seen_from_the_other(app):
    student, course, _ = _enrolled(app)
    return app.get(student, "courses") == [course] and app.get(course, "students") == [student]


def a_second_link_between_the_same_records_is_refused(app):
    student, course, _ = _enrolled(app)
    return app.refuses_a_twin("Enrollment", grade=1, students=student, courses=course)


def no_link_outlives_a_record_it_joins(app):
    student, course, link = _enrolled(app)
    return app.cannot_delete(student) or (not app.exists(link) and app.exists(course))


concept("association_class", enrolments, a_link_keeps_its_attribute_and_both_ends,
        a_linked_record_is_seen_from_the_other, a_second_link_between_the_same_records_is_refused,
        no_link_outlives_a_record_it_joins)


def visits() -> DomainModel:
    classes = [named("Doctor"), named("Patient"), named("Room")]
    ends = {Property(cls.name.lower(), cls, multiplicity=Multiplicity(0, "*")) for cls in classes}
    return DomainModel("Clinic", types=set(classes), associations={Association("visit", ends)})


def the_classes_work_on_their_own(app):
    return app.get(app.make("Doctor", name="d"), "name") == "d"


def a_link_joins_one_record_of_each(app):
    ends = {name.lower(): app.make(name, name="x") for name in ("Doctor", "Patient", "Room")}
    return app.keeps_link("visit", ends)


concept("three_ends", visits, the_classes_work_on_their_own, a_link_joins_one_record_of_each)


def nodes(parents, children="*") -> Callable[[], DomainModel]:
    def model() -> DomainModel:
        node = named("Node")
        return DomainModel("Tree", types={node}, associations={BinaryAssociation("nests", {
            Property("parent", node, multiplicity=Multiplicity(0, parents)),
            Property("children", node, multiplicity=Multiplicity(0, children))})})
    return model


def each_end_leads_the_right_way(app):
    parent = app.make("Node", name="a")
    child = app.make("Node", name="b", parent=parent)
    return (app.get(child, "parent") == parent and app.get(parent, "children") == [child]
            and app.get(child, "children") == [] and app.get(parent, "parent") is None)


def each_end_of_many_leads_the_right_way(app):
    parent = app.make("Node", name="a")
    child = app.make("Node", name="b", parent=[parent])
    return (app.get(child, "parent") == [parent] and app.get(parent, "children") == [child]
            and app.get(child, "children") == [] and app.get(parent, "parent") == [])


def each_end_of_one_leads_the_right_way(app):
    parent = app.make("Node", name="a")
    child = app.make("Node", name="b", parent=parent)
    return (app.get(child, "parent") == parent and app.get(parent, "children") == child
            and app.get(child, "children") is None and app.get(parent, "parent") is None)


concept("self_association_one", nodes(1, 1), each_end_of_one_leads_the_right_way)
concept("self_association", nodes(1), each_end_leads_the_right_way)
concept("self_association_many", nodes("*"), each_end_of_many_leads_the_right_way)


def flights() -> DomainModel:
    flight, airport = named("Flight"), named("Airport")
    return DomainModel("Air", types={flight, airport}, associations={
        BinaryAssociation(name, {Property(name, airport), Property(rows, flight, multiplicity=Multiplicity(0, "*"))})
        for name, rows in (("origin", "departures"), ("destination", "arrivals"))})


def each_association_keeps_its_own_links(app):
    here, there = app.make("Airport", name="LUX"), app.make("Airport", name="PAR")
    flight = app.make("Flight", name="f", origin=here, destination=there)
    return ([app.get(flight, name) for name in ("origin", "destination")] == [here, there]
            and [app.get(here, name) for name in ("departures", "arrivals")] == [[flight], []])


concept("two_associations", flights, each_association_keeps_its_own_links)

# ── behaviour and rules ────────────────────────────────────────────────────


def adder() -> DomainModel:
    return item(Property("size", IntegerType), methods=[Method(
        "add", type=IntegerType,
        parameters=[Parameter("n", IntegerType), Parameter("times", IntegerType, default_value=2)],
        code="def add(self, n: int, times: int = 2) -> int:\n    return self.size + n * times")])


def the_code_runs_with_its_parameters(app):
    return app.call(label(app, size=1), "add", n=2, times=3) == 7


def a_parameter_left_out_is_its_default(app):
    return app.call(label(app, size=1), "add", n=2) == 5


concept("method_code", adder, the_code_runs_with_its_parameters, a_parameter_left_out_is_its_default)


def the_method_is_offered(app):
    return app.get(label(app), "label") == "a" and app.offers("Item", "send")


concept("method_signature", lambda: item(methods=[
    Method("send", parameters=[Parameter("to", StringType)], type=StringType)]), the_method_is_offered)


def ruled(expression: str) -> Callable[[], DomainModel]:
    return lambda: item(Property("low", IntegerType), Property("high", IntegerType), constraints=[
        lambda cls: Constraint("rule", cls, f"context Item inv rule: {expression}", "OCL")])


def a_record_that_keeps_the_rule_is_accepted(app):
    return app.get(label(app, low=1, high=2), "low") == 1


def a_record_that_breaks_it_is_refused(app):
    return app.refuses("Item", label="a", low=0, high=-1)


concept("invariant", ruled("self.low > 0"), a_record_that_keeps_the_rule_is_accepted, a_record_that_breaks_it_is_refused)
concept("invariant_two_attributes", ruled("self.low <= self.high"), a_record_that_keeps_the_rule_is_accepted,
        a_record_that_breaks_it_is_refused)

# ── what describes the model ───────────────────────────────────────────────


def says(text: str, as_: str) -> Check:
    return _saying(as_, lambda app: app.says(text))


concept("description", lambda: item(
    Property("size", IntegerType, metadata=Metadata(description="Measured in millimetres")),
    metadata=Metadata(description="Something that is for sale")),
    says("Something that is for sale", "the_text_about_the_class_is_in_the_code"),
    says("Measured in millimetres", "the_text_about_the_attribute_is_in_the_code"))
concept("synonyms", lambda: item(metadata=Metadata(synonyms=["Merchandise"])),
        says("Merchandise", "the_synonym_is_in_the_code"))


def packaged() -> DomainModel:
    model = item()
    model.packages = {Package("catalogue", set(model.get_classes()))}
    return model


concept("package", packaged, a_record_is_made_without_the_value, says("catalogue", "its_name_is_in_the_code"))
