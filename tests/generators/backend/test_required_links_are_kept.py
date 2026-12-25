"""The generated API never takes away a link the model requires and answers as if nothing happened.

A required link that a first record can wait for is an empty column in the database, which therefore no longer
refuses to empty it again: deleting a category emptied the parent of its children, ``"parent": null`` was answered
with 200 and ignored. Every request that would leave a record without a link it needs is refused, and changes nothing.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property,
    StringType,
)

MANY = "*"


def _class(name, *numbers):
    return Class(name, attributes={Property("name", StringType), *(Property(number, IntegerType) for number in numbers)})


def _link(name, near, far):
    """``near`` and ``far``: ``(role, class, least, most)``, with ``False`` added when it cannot be navigated."""
    def end(role, cls, least, most, navigable=True):
        return Property(role, cls, multiplicity=Multiplicity(least, most), is_navigable=navigable)
    return BinaryAssociation(name, ends={end(*near), end(*far)})


def _model(classes, links, generalizations=()):
    return DomainModel("Shop", types=set(classes), associations=set(links), generalizations=set(generalizations))


def _category(least=1, most_children=MANY, from_parent=True):
    category = _class("Category")
    return _model([category], [_link(
        "tree", ("children", category, 0, most_children, from_parent), ("parent", category, least, 1))])


def _team(least_players=0, least_team=1):
    """A team also needs a captain, so that the team of a player can wait."""
    team, player = _class("Team"), _class("Player")
    return _model([team, player], [
        _link("squad", ("team", team, least_team, 1), ("players", player, least_players, MANY)),
        _link("leads", ("leads", team, 0, MANY), ("captain", player, 1 if least_team else 0, 1))])


@pytest.fixture
def answers(run_generated_backend):
    """Sends ``(method, path, body)`` one after the other; the status and the body, or the message, of each answer."""
    def send(model, *requests):
        return run_generated_backend(model, f"""
            answers = []
            for method, path, body in json.loads({json.dumps(requests)!r}):
                answer = client.request(method, path, json=body)
                answers.append([answer.status_code, answer.json().get("detail") if answer.status_code >= 400
                                else answer.json()])
            print(json.dumps(answers))
        """)
    return send


def _add(entity, **links):
    return ("POST", f"/{entity}/", {"name": "x", **links})


def _change(entity, key, **links):
    return ("PUT", f"/{entity}/{key}/", {"name": "x", **links})


def _all(entity):
    return ("GET", f"/{entity}/", None)


#: Food is its own parent; Bread is in it, and Rolls are in Bread.
CATEGORIES = [_add("category"), _change("category", 1, parent=1), _add("category", parent=1), _add("category", parent=2)]


def _parents(answer):
    return {row["id"]: row["parent_id"] for row in answer[1]}


def test_a_parent_whose_children_require_it_is_not_deleted(answers):
    refused, after = answers(_category(), *CATEGORIES, ("DELETE", "/category/2/", None), _all("category"))[-2:]

    assert refused == [409, "Cannot delete Category 2: Category 3 requires at least 1 parent"]
    assert _parents(after) == {1: 1, 2: 1, 3: 2}


def test_a_category_without_children_or_with_only_itself_is_deleted(answers):
    *deleted, after = answers(
        _category(), *CATEGORIES, *(("DELETE", f"/category/{key}/", None) for key in (3, 2, 1)), _all("category"))[-4:]

    assert [status for status, _ in deleted] == [200, 200, 200]
    assert after == [200, []]


def test_a_bulk_delete_follows_the_same_rule(answers):
    """All or none: a child deleted in the same request does not hold its parent, one that stays does."""
    leaf_and_parent, unchanged, together, after = answers(
        _category(), *CATEGORIES, _add("category", parent=1), _add("category", parent=4),
        ("DELETE", "/category/bulk/", [3, 4]), _all("category"), ("DELETE", "/category/bulk/", [2, 3, 99]),
        _all("category"))[-4:]

    assert leaf_and_parent == [409, "Cannot delete Category 4: Category 5 requires at least 1 parent"]
    assert _parents(unchanged) == {1: 1, 2: 1, 3: 2, 4: 1, 5: 4}
    assert (together[0], together[1]["deleted_count"], together[1]["not_found"]) == (200, 2, [99])
    assert _parents(after) == {1: 1, 4: 1, 5: 4}


def test_an_optional_parent_is_deleted_and_removed_as_before(answers):
    model = _category(least=0)
    *_, deleted, after, bulk, removed, left = answers(
        model, _add("category"), _add("category", parent=1), _add("category", parent=2), _add("category", parent=3),
        ("DELETE", "/category/2/", None), _all("category"), ("DELETE", "/category/bulk/", [1]),
        _change("category", 4, parent=None), _all("category"))

    assert deleted[0] == bulk[0] == removed[0] == 200
    assert _parents(after) == {1: None, 3: None, 4: 3}
    assert _parents(left) == {3: None, 4: None}


@pytest.mark.parametrize("least_children", [0, 1])
def test_a_record_that_is_its_own_optional_parent_is_deleted(answers, least_children):
    """The database refused it (500). With a child required, the link could not be emptied before the delete either."""
    category = _class("Category")
    model = _model([category], [_link("tree", ("children", category, least_children, MANY), ("parent", category, 0, 1))])

    *_, own_parent, deleted, after = answers(
        model, _add("category"), _change("category", 1, parent=1), ("DELETE", "/category/1/", None), _all("category"))

    assert (own_parent[0], deleted[0], after[1]) == (200, 200, [])


@pytest.mark.parametrize("least, delete", [
    (0, ("DELETE", "/category/bulk/", [1, 2])), (1, ("DELETE", "/category/bulk/", [1, 2])),
    (0, ("DELETE", "/category/1/", None))], ids=["optional, both", "required, both", "optional, one of them"])
def test_two_records_that_are_each_others_parent_are_deleted(answers, least, delete):
    *_, deleted, after = answers(
        _category(least=least), _add("category"), _add("category", parent=1), _change("category", 1, parent=2),
        delete, _all("category"))

    assert deleted[0] == 200
    assert _parents(after) == ({} if delete[2] else {2: None})


@pytest.mark.parametrize("least_contacts", [0, 1])
def test_an_employee_whose_required_contact_is_a_person_is_deleted(answers, least_contacts):
    """An employee is a person too. The delete emptied the contact first, which the database refuses."""
    person, employee = _class("Person"), Class("Employee")
    model = _model([person, employee], [_link(
        "contacts", ("contact_of", employee, least_contacts, MANY), ("contact", person, 1, 1))],
        [Generalization(general=person, specific=employee)])

    *_, single, bulk, own_contact, own_deleted, contact, after = answers(
        model, _add("person"), *[_add("employee", contact=1)] * 4, ("DELETE", "/employee/3/", None),
        ("DELETE", "/employee/bulk/", [4]), _change("employee", 5, contact=5), ("DELETE", "/employee/5/", None),
        ("DELETE", "/person/1/", None), _all("employee"))

    assert (single[0], bulk[0], own_contact[0], own_deleted[0]) == (200, 200, 200, 200)
    assert contact == [409, "Cannot delete Person 1: Employee 2 requires at least 1 contact"]
    assert [row["id"] for row in after[1]] == [2]


def _mentors():
    person = _class("Person")
    link = _link("mentoring", ("mentees", person, 0, MANY), ("mentors", person, 1, MANY))
    return _model([person, AssociationClass("Mentoring", attributes=set(), association=link)], [link])


def _inherited():
    """The tree is that of the parent class; the records are of a subclass."""
    node, folder = _class("Node"), Class("Folder")
    return _model([node, folder], [_link("tree", ("children", node, 0, MANY), ("parent", node, 1, 1))],
                  [Generalization(general=node, specific=folder)])


def _circle_one_way():
    """Alpha names its Beta, Beta its Gamma, Gamma its Alpha; nobody lists who names it."""
    classes = [_class(name) for name in ("Alpha", "Beta", "Gamma")]
    return _model(classes, [
        _link(f"link{i}", (f"from_{i}", cls, 0, MANY, False), (f"to_{i}", classes[(i + 1) % 3], 1, 1))
        for i, cls in enumerate(classes)])


def _knows():
    person = _class("Person")
    return _model([person], [_link("knows", ("known_by", person, 0, MANY), ("knows", person, 1, MANY))])


@pytest.mark.parametrize("model, before, key, needed", [
    (_category(from_parent=False), [_add("category"), _add("category", parent=1)], "category/1", "parent"),
    (_category(most_children=1), [_add("category"), _add("category", parent=1)], "category/1", "parent"),
    (_knows(), [_add("person"), _add("person", knows=[1])], "person/1", "knows"),
    (_mentors(), [_add("person"), _add("person", mentors=[1])], "person/1", "mentors"),
    (_inherited(), [_add("folder"), _add("folder", parent=1)], "folder/1", "parent"),
    (_circle_one_way(), [_add("gamma"), _add("beta", to_1=1), _add("alpha", to_0=1), _change("gamma", 1, to_2=1)],
     "alpha/1", "to_2"),
], ids=["one way", "one child at most", "many to many", "through a class", "inherited", "one way, circle of three"])
def test_a_record_that_another_one_requires_is_not_deleted(answers, model, before, key, needed):
    entity, _, number = key.partition("/")
    *sent, single, bulk = answers(
        model, *before, ("DELETE", f"/{key}/", None), ("DELETE", f"/{entity}/bulk/", [int(number)]))

    assert [status for status, _ in sent] == [200] * len(before), sent
    assert single == bulk
    assert single[0] == 409 and single[1].endswith(f" requires at least 1 {needed}")


def test_a_record_deleted_as_one_of_its_parent_class_is_needed_all_the_same(answers):
    """The route of the parent class did not look at the links that only the subclass has."""
    person, employee, team = _class("Person"), Class("Employee"), _class("Team")
    model = _model([person, employee, team], [_link("staff", ("team", team, 0, 1), ("members", employee, 1, MANY))],
                   [Generalization(general=person, specific=employee)])

    *_, single, bulk, other, after = answers(
        model, _add("person"), _add("team"), _add("employee", team=1), ("DELETE", "/person/2/", None),
        ("DELETE", "/person/bulk/", [1, 2]), ("DELETE", "/person/1/", None), _all("person"))

    assert single == bulk == [409, "Cannot delete Person 2: Team 1 requires at least 1 members"]
    assert other[0] == 200
    assert [row["id"] for row in after[1]] == [2]


def test_null_for_the_required_parent_is_refused(answers):
    refused, kept, after = answers(
        _category(), *CATEGORIES, ("PUT", "/category/2/", {"name": "Bread", "parent": None}),
        ("PUT", "/category/2/", {"name": "Breads"}), _all("category"))[-3:]

    assert refused == [409, "Category 2 requires a parent: reassign it instead of removing it"]
    assert kept[0] == 200
    assert [(row["name"], row["parent_id"]) for row in after[1]] == [("x", 1), ("Breads", 1), ("x", 2)]


def test_null_is_accepted_while_the_link_is_still_missing(answers):
    """The edit form sends it for a field nobody filled in yet."""
    assert answers(_category(), _add("category"), _change("category", 1, parent=None))[-1][0] == 200


def test_null_for_a_required_link_to_another_class_is_refused(answers):
    *_, missing, linked, refused, kept, after = answers(
        _team(), _add("player"), _add("team", captain=1), _change("player", 1, team=None),
        _change("player", 1, team=1), _change("player", 1, team=None), _change("player", 1), _all("player"))

    assert (missing[0], linked[0], kept[0]) == (200, 200, 200)
    assert refused == [409, "Player 1 requires a team: reassign it instead of removing it"]
    assert after[1][0]["team_id"] == 1


def test_null_for_a_required_list_is_an_empty_list(answers):
    refused, after = answers(
        _knows(), _add("person"), _add("person", knows=[1]), _change("person", 2, knows=None),
        ("GET", "/person/2/", None))[-2:]

    assert refused == [400, "At least 1 Person(s) required"]
    assert after[1]["knows_ids"] == [1]


def test_a_class_between_two_others_keeps_the_link_it_requires(answers):
    """An enrollment needs a teacher and a teacher a favourite enrollment. The column of a teacher that can wait
    was required in the table of such a class, so that no enrollment could be saved at all."""
    student, course, teacher = (_class(name) for name in ("Student", "Course", "Teacher"))
    enrolls = _link("enrolls", ("students", student, 0, MANY), ("courses", course, 0, MANY))
    enrollment = AssociationClass("Enrollment", attributes=set(), association=enrolls)
    model = _model([student, course, teacher, enrollment], [
        enrolls, _link("teaches", ("grades", enrollment, 0, MANY), ("teacher", teacher, 1, 1)),
        _link("prefers", ("fans", teacher, 0, MANY), ("favourite", enrollment, 1, 1))])
    pair = {"students": 1, "courses": 1}

    *sent, refused, kept, after = answers(
        model, _add("student"), _add("course"), ("POST", "/enrollment/", pair), _add("teacher", favourite=1),
        ("PUT", "/enrollment/1/1/", {**pair, "teacher": 1}), ("PUT", "/enrollment/1/1/", {**pair, "teacher": None}),
        ("PUT", "/enrollment/1/1/", pair), _all("enrollment"))

    assert [status for status, _ in sent] == [200] * 5, sent
    assert refused == [409, "Enrollment 1, 1 requires a teacher: reassign it instead of removing it"]
    assert kept[0] == 200 and after[1][0]["teacher_id"] == 1


def test_a_child_is_not_taken_from_the_parent_it_requires(answers):
    """One child at most: naming another child on the parent's side took the parent from the first one."""
    refused, after = answers(
        _category(most_children=1), _add("category"), _add("category", parent=1), _add("category"),
        _change("category", 1, children=3), _all("category"))[-2:]

    assert refused == [409, "Category 2 requires a parent: reassign it instead of removing it"]
    assert _parents(after) == {1: None, 2: 1, 3: None}


@pytest.mark.parametrize("request_, status, message", [
    (_change("team", 1, players=[]), 400, "At least 1 Player(s) required"),
    (_change("team", 1, players=None), 400, "At least 1 Player(s) required"),
    (_change("player", 1, team=None), 409, "Team 1 requires at least 1 players"),
    (_change("player", 1, team=2), 409, "Team 1 requires at least 1 players"),
    (_change("team", 2, players=[1, 2]), 409, "Team 1 requires at least 1 players"),
    (_add("team", players=[1]), 409, "Team 1 requires at least 1 players"),
], ids=["empty list", "null", "the player leaves", "the player moves", "another team takes it", "a new team takes it"])
def test_the_last_player_of_a_team_that_needs_one_stays(answers, request_, status, message):
    """The team of a player is optional, a player of the team is not."""
    *_, refused, after = answers(
        _team(least_players=1, least_team=0), _add("team"), _add("team"), _add("player", team=1),
        _add("player", team=2), request_, _all("player"))

    assert refused == [status, message]
    assert [row["team_id"] for row in after[1]] == [1, 2]


def test_a_player_who_is_not_the_last_one_leaves_or_moves(answers):
    *_, moved, left, unchanged, after = answers(
        _team(least_players=1, least_team=0), _add("team"), _add("team"), _add("player", team=1),
        _add("player", team=1), _add("player", team=1), _change("player", 1, team=2), _change("player", 2, team=None),
        _change("player", 3, team=1), _all("player"))

    assert (moved[0], left[0], unchanged[0]) == (200, 200, 200)
    assert [row["team_id"] for row in after[1]] == [2, None, 1]


def test_a_record_named_twice_in_a_list_is_counted_once(answers):
    """Counted twice, the library seemed to lose the book that stays, and the request was refused with 409."""
    library, book = _class("Library"), _class("Book")
    model = _model([library, book], [_link("shelf", ("library", library, 0, 1), ("books", book, 1, MANY))])
    *_, taken, last, after = answers(
        model, _add("library"), _add("book", library=1), _add("book", library=1), _add("library", books=[1, 1]),
        _add("library", books=[2, 2]), _all("book"))

    assert taken[0] == 200, taken
    assert last == [409, "Library 1 requires at least 1 books"]
    assert [row["library_id"] for row in after[1]] == [2, 1]


def _guests(most_bookings=1):
    """The guests of a booking are not in its API: its number of guests has the name."""
    booking, guest = _class("Booking", "guests"), _class("Guest")
    return _model([booking, guest], [_link(
        "stay", ("booking", booking, 0, most_bookings), ("guests", guest, 1, MANY, False))])


@pytest.mark.parametrize("most_bookings, at", [(1, lambda key: key), (MANY, lambda key: [key])],
                         ids=["one booking", "many bookings"])
def test_a_link_is_kept_whose_other_end_has_the_name_of_an_attribute(answers, most_bookings, at):
    """Every guest who moved to another booking was answered with 500: the number of guests was read as their list."""
    booking = ("POST", "/booking/", {"name": "x", "guests": 2})
    *_, moved, last_moves, last_deleted, last_in_bulk, deleted = answers(
        _guests(most_bookings), booking, booking, _add("guest", booking=at(1)), _add("guest", booking=at(1)),
        _add("guest", booking=at(2)), _change("guest", 1, booking=at(2)), _change("guest", 2, booking=at(2)),
        ("DELETE", "/guest/2/", None), ("DELETE", "/guest/bulk/", [1, 2]), ("DELETE", "/guest/1/", None))

    needed = "Booking 1 requires at least 1 guests"
    assert (moved[0], deleted[0]) == (200, 200)
    assert last_moves == [409, needed]
    assert last_deleted == last_in_bulk == [409, f"Cannot delete Guest 2: {needed}"]


def test_a_guest_leaves_a_booking_whose_number_of_guests_has_the_name_of_their_list(answers):
    booking = ("POST", "/booking/", {"name": "x", "guests": 2})
    *_, left, last = answers(
        _guests(MANY), booking, _add("guest", booking=[1]), _add("guest", booking=[1]),
        ("DELETE", "/guest/1/booking/1/", None), ("DELETE", "/guest/2/booking/1/", None))

    assert left[0] == 200
    assert last == [409, "Booking 1 requires at least 1 guests"]


def test_a_library_takes_books_that_have_a_number_called_library(answers):
    """The other way round: the list can be navigated, the way back has the name of an attribute."""
    library, book = _class("Library"), _class("Book", "library")
    model = _model([library, book], [_link("shelf", ("library", library, 0, 1, False), ("books", book, 1, MANY))])
    *_, created, taken, last_taken, last_in_new, last_deleted, after = answers(
        model, *[("POST", "/book/", {"name": "x", "library": 7})] * 3, _add("library", books=[1, 2]),
        _add("library", books=[3]), _change("library", 2, books=[2, 3]), _change("library", 2, books=[1, 2, 3]),
        _add("library", books=[1]), ("DELETE", "/book/1/", None), ("GET", "/library/2/", None))

    needed = "Library 1 requires at least 1 books"
    assert (created[0], taken[0]) == (200, 200)
    assert last_taken == last_in_new == [409, needed]
    assert last_deleted == [409, f"Cannot delete Book 1: {needed}"]
    assert after[1]["books_ids"] == [2, 3]


def test_a_class_between_two_others_moves_where_an_attribute_has_the_name_of_its_list(answers):
    student, course, teacher = _class("Student"), _class("Course"), _class("Teacher", "grades")
    enrolls = _link("enrolls", ("students", student, 0, MANY), ("courses", course, 0, MANY))
    enrollment = AssociationClass("Enrollment", attributes=set(), association=enrolls)
    model = _model([student, course, teacher, enrollment], [
        enrolls, _link("teaches", ("grades", enrollment, 1, MANY, False), ("teacher", teacher, 1, 1))])
    teacher_ = ("POST", "/teacher/", {"name": "x", "grades": 3})

    *sent, moved, last = answers(
        model, teacher_, teacher_, _add("student"), _add("course"), _add("course"),
        *(("POST", "/enrollment/", {"students": 1, "courses": course, "teacher": 1}) for course in (1, 2)),
        *(("PUT", f"/enrollment/{course}/1/", {"students": 1, "courses": course, "teacher": 2}) for course in (1, 2)))

    assert [status for status, _ in sent] == [200] * 7, sent
    assert moved[0] == 200
    assert last == [409, "Teacher 1 requires at least 1 grades"]


def _friends(near):
    """A person names its friends; the end called ``near`` cannot be navigated."""
    person = _class("Person")
    return _model([person], [_link("knows", (near, person, 0, MANY, False), ("friends", person, 0, MANY))])


@pytest.mark.parametrize("model, entity, links, stored", [
    (_category(from_parent=False), "category", {"parent": 1}, lambda row: row["category"]["parent_id"] == 1),
    (_friends("a"), "person", {"friends": [1]}, lambda row: row["friends_ids"] == [1]),
    (_friends("z"), "person", {"friends": [1]}, lambda row: row["friends_ids"] == [1]),
], ids=["one parent", "many, first by name", "many, last by name"])
def test_a_link_to_the_own_class_that_only_one_end_names_is_stored(answers, model, entity, links, stored):
    """It was answered with 200, and stored or not depending on the names of the two ends."""
    *_, created, read = answers(model, _add(entity), _add(entity, **links), ("GET", f"/{entity}/2/", None))

    assert created[0] == 200 and stored(read[1]), read
