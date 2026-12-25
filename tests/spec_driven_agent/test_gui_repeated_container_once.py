"""A container that several screens repeat is written once in the GUI section of the prompt.

A real project of 25 December 2026 (bench case 2: seven screens made in the editor) carries the
same navigation block in every screen, under names the editor numbered per screen (``nav_6``,
``nav_3``, ``link_29``, ``link_14``): 348 characters seven times, 2,088 of the 6,854 characters of
the GUI section that every turn of the run sends again. The first screen keeps it in full; a later
one keeps the container's type and name and says which one it repeats.
"""

from __future__ import annotations

import copy
import json

from besser.spec_driven_agent.model_serializer import _write_repeated_containers_once


def _nav(n: int, labels=("People", "Overview", "Machines", "Bookings")) -> dict:
    """The navigation as the editor writes it into screen ``n``: its own names, any order."""
    links = [{"type": "Link", "name": f"link_{n}{i}", "label": label} for i, label in enumerate(labels)]
    return {"type": "ViewContainer", "name": f"nav_{n}", "children": [
        {"type": "Text", "name": f"h2_{n}"},
        {"type": "ViewContainer", "name": f"Component_{n}", "children": links[::-1] if n % 2 else links}]}


def _screen(n: int, table: str, **nav) -> dict:
    return {"name": f"wrapper_{n}", "components": [{"type": "ViewContainer", "name": f"root_{n}", "children": [
        _nav(n, **nav),
        {"type": "ViewContainer", "name": f"main_{n}", "children": [
            {"type": "Table", "name": f"table_{table}", "data_source": {"class": table}}]}]}]}


def _modules(*screens) -> list[dict]:
    return [{"name": "GUI_Module", "screens": list(screens)}]


def _size(modules) -> int:
    return len(json.dumps(modules, separators=(",", ":")))


def test_the_navigation_of_every_screen_is_written_once():
    modules = _modules(_screen(1, "Person"), _screen(2, "Machine"), _screen(3, "Booking"))
    before = _size(modules)

    _write_repeated_containers_once(modules)

    first, second, third = (screen["components"][0]["children"] for screen in modules[0]["screens"])
    assert first[0] == _nav(1), "the first screen keeps the block in full"
    assert second[0] == {"type": "ViewContainer", "name": "nav_2", "same_as": "nav_1 of screen wrapper_1"}
    assert third[0] == {"type": "ViewContainer", "name": "nav_3", "same_as": "nav_1 of screen wrapper_1"}
    assert _size(modules) < before


def test_what_differs_between_screens_is_kept_in_full():
    """Each screen's own content, and a navigation with another entry, are not the same thing."""
    other = _screen(2, "Machine", labels=("People", "Overview", "Machines", "Reports"))
    modules = _modules(_screen(1, "Person"), other)
    expected = copy.deepcopy(modules)

    _write_repeated_containers_once(modules)

    assert modules == expected
    assert "same_as" not in json.dumps(modules)


def test_the_tables_and_forms_of_a_screen_are_never_folded():
    """Two screens that show the same class keep both their tables: only what has parts is compared,
    and a container is folded only as a whole."""
    modules = _modules(_screen(1, "Person"), _screen(2, "Person"))

    _write_repeated_containers_once(modules)

    second = modules[0]["screens"][1]["components"][0]
    assert second == {"type": "ViewContainer", "name": "root_2", "same_as": "root_1 of screen wrapper_1"}, (
        "a whole screen that repeats another one says so once")
    first = modules[0]["screens"][0]["components"][0]
    assert first["children"][1]["children"][0] == {"type": "Table", "name": "table_Person",
                                                   "data_source": {"class": "Person"}}


def test_a_repeat_inside_one_screen_is_left_alone():
    screen = {"name": "wrapper_1", "components": [_nav(1), _nav(3)]}
    modules = _modules(screen)
    expected = copy.deepcopy(modules)

    _write_repeated_containers_once(modules)

    assert modules == expected


def test_a_model_with_nothing_repeated_is_the_same_bytes():
    modules = _modules({"name": "home", "components": [
        {"type": "ViewContainer", "name": "main", "children": [{"type": "Text", "name": "h1"}]}]})
    before = json.dumps(modules)

    _write_repeated_containers_once(modules)

    assert json.dumps(modules) == before
