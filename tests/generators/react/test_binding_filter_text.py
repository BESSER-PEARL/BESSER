"""The text form of a binding's filter keeps a quoted value and a list in one piece.

The text was cut at every comma and every "and" before anything else was read: ``status in (Draft, OnSale)``
looked for the value "(Draft" and ``t = 'Research and Development'`` for "'Research", so a chart was
empty and a metric card showed 0.
"""
import json

import pytest

CLASSES = {"Task": [("name", "str")]}
PAGES = {"Tasks": [{"type": "metric-card", "attributes": {"data-source": "cls-Task", "aggregation": "count"}}]}
ROWS = [
    {"id": 1, "s": "Draft", "t": "Research and Development", "n": 1},
    {"id": 2, "s": "OnSale", "t": "Smith, John", "n": 2},
    {"id": 3, "s": "Sold", "t": "Made in Italy", "n": 3},
    {"id": 4, "s": "Draft", "t": "O'Brien", "n": 4},
    {"id": 5, "s": "x (a, b)", "t": "it contains salt; really", "n": 5},
]


@pytest.fixture
def kept_of(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")

    def run(rows, filters):
        """The ids of the rows each filter keeps."""
        kept = run_ts(
            f'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n{source}\n'
            f"console.log(JSON.stringify({json.dumps(filters)}.map((filter: string) =>"
            f" applyFilter({json.dumps(rows)}, parseFilterExpression(filter)).map((row: any) => row.id))));\n")
        return dict(zip(filters, kept))

    return run


@pytest.fixture
def kept(kept_of):
    return lambda filters: kept_of(ROWS, filters)


def test_a_list_and_a_quoted_value_are_read_whole(kept):
    expected = {
        "s in (Draft, OnSale)": [1, 2, 4],
        "s in [Draft, OnSale]": [1, 2, 4],
        "s not in (Draft, OnSale)": [3, 5],
        "s NOT  IN ('Draft', \"OnSale\") and n > 3": [5],
        "t in ('Smith, John', 'Made in Italy')": [2, 3],
        "t = 'Research and Development'": [1],
        "t = 'Smith, John' and n = 2": [2],
        "t == 'Made in Italy'": [3],
        "t contains 'in Italy'": [3],
        "t = 'it contains salt; really'": [5],
        "s = 'x (a, b)'": [5],
        "n > 1, s in (Draft, Sold); n < 4": [3],
    }
    assert kept(list(expected)) == expected


def test_what_worked_before_still_does(kept):
    expected = {
        "s = 'Draft'": [1, 4],
        "s=Draft": [1, 4],
        "n > 2": [3, 4, 5],
        "n > 2 and s == Draft": [4],
        "s in (Draft)": [1, 4],
        "s in Draft": [1, 4],
        "n >= 4 && n != 5": [4],
        "t = O'Brien": [4],
        "t = O'Brien and n = 4": [4],
        "t contains ital": [3],
        '{"t": ["Smith, John", "O\'Brien"]}': [2, 4],
    }
    assert kept(list(expected)) == expected


def test_a_condition_in_parentheses_is_applied(kept):
    """The parentheses were taken for a value list, so no operator was found and the condition was dropped:
    "(n > 2)" let every row through and a metric card counted them all."""
    expected = {
        "(n > 2)": [3, 4, 5],
        "(n > 2) and s = Draft": [4],
        "(s = 'Draft') && (n > 2)": [4],
        "((n > 2) and (s in (Draft, Sold)))": [3, 4],
        "(s=Draft)&&(n=1)": [1],
        "(s = 'x (a, b)')": [5],
        # Not part of the syntax: no row, never all of them.
        "not (n > 2)": [],
        "(n > 2) or not (n = 1)": [],
    }
    assert kept(list(expected)) == expected


def test_or_keeps_the_rows_of_either_side(kept):
    """No row passed: the comparison was not read. "and" binds closer than "or"."""
    expected = {
        "(n > 3) or (s = Sold)": [3, 4, 5],
        "s = 'Sold' or n = 1": [1, 3],
        "n = 1 or s = Draft and n > 2": [1, 4],
        "(n = 1 or n = 4) and t contains O'B": [4],
        "n = 1 || n = 2": [1, 2],
        "n = 1 or s in (Sold, OnSale) or n = 5": [1, 2, 3, 5],
        # A word of the value, not of the filter
        "t = 'War or Peace'": [],
        "t contains ital or": [],
    }
    assert kept(list(expected)) == expected


def test_a_value_without_quotes_can_hold_the_word_or(kept_of):
    rows = [{"id": 1, "t": "War or Peace"}, {"id": 2, "t": "War"}]
    assert kept_of(rows, ["t = War or Peace", "t = War or t = Peace"]) == {"t = War or Peace": [1], "t = War or t = Peace": [2]}


def test_a_word_or_beside_another_condition_is_still_part_of_the_value(kept_of):
    """"Peace" was dropped from its side of the "or", so the filter kept rows it had left out."""
    rows = [{"id": 1, "t": "War or Peace", "n": 2}, {"id": 2, "t": "War", "n": 1},
            {"id": 3, "t": "Peace", "n": 3}, {"id": 4, "t": "Peace or War", "n": 9}]
    expected = {
        "t = War or Peace and n = 2": [1],
        "n = 2 and t = War or Peace": [1],
        "t = Peace or War, n = 1": [],
        "(t = War or Peace and n = 2) or n = 9": [1, 4],
        "(t = War or Peace) or n = 1": [1, 2],
        "(t = War and n = 1) or (t = Peace and n = 3)": [2, 3],
    }
    assert kept_of(rows, list(expected)) == expected


def test_an_or_without_spaces_is_no_query_string(kept):
    expected = {"n=1||n=2": [1, 2], "s=Draft&n=1": [1]}
    assert kept(list(expected)) == expected


def test_what_the_editor_writes_is_read_back(kept_of):
    """The texts the editor's "Only show records where" rows write (conditionTrait.test.ts pins the same ones)."""
    rows = [
        {"id": 1, "status": "Open", "total": 11, "paid": False, "note": "O'Brien", "customer": {"full_name": "Smith, John and co"}},
        {"id": 2, "status": "Done", "total": 10.5, "paid": True, "note": "12' 3\"", "customer": {"full_name": "Ana"}},
    ]
    expected = {
        "status = 'Open'": [1],
        "total > 10.5 and paid != true": [1],
        "paid = true": [2],
        "customer.full_name contains 'Smith, John and co'": [1],
        'note = "O\'Brien"': [1],
        '[{"field":"note","op":"=","value":"12\' 3\\""}]': [2],
    }
    assert kept_of(rows, list(expected)) == expected


def test_a_condition_on_a_to_many_relation_reads_every_related_record(kept_of):
    """Only the first related record was read: a visit tagged a and b was not one tagged b."""
    rows = [
        {"id": 1, "tags": [{"title": "a", "weight": 1}, {"title": "b", "weight": 9}]},
        {"id": 2, "tags": [{"title": "b", "weight": 9}]},
        {"id": 3, "tags": [{"title": "a", "weight": 1}, {"title": None, "weight": 2, "group": {"names": [{"n": "x"}, {"n": "y"}]}}]},
        {"id": 4, "tags": []},
    ]
    expected = {
        "tags.title = 'b'": [1, 2],
        "tags.title != 'b'": [3, 4],
        "tags.title in (b, c)": [1, 2],
        "tags.title not in (b, c)": [3, 4],
        "tags.title contains 'B'": [1, 2],
        # Not in one tag: the texts of two are not read as one.
        "tags.title contains 'a b'": [],
        "tags.weight > 5": [1, 2],
        "tags.weight <= 2": [1, 3],
        "tags.group.names.n = 'y'": [3],
    }
    assert kept_of(rows, list(expected)) == expected


def test_a_condition_on_one_value_still_reads_a_missing_one(kept_of):
    rows = [
        {"id": 1, "note": None, "customer": {"name": "Ana"}},
        {"id": 2, "note": "x", "customer": None},
    ]
    expected = {
        "note = null": [1],
        "note != 'x'": [1],
        "note contains x": [2],
        "customer.name = 'Ana'": [1],
        "customer.name != 'Ana'": [2],
        "customer.name contains 'null'": [],
    }
    assert kept_of(rows, list(expected)) == expected


def test_a_time_is_compared_as_a_time(kept_of):
    """The API writes seconds and the editor's time picker does not; both were compared as text or not at all."""
    rows = [
        {"id": 1, "starts": "09:00:00"},
        {"id": 2, "starts": "10:15:00"},
        {"id": 3, "starts": "08:30:00.250000"},
        {"id": 4, "starts": None},
    ]
    expected = {
        "starts = '09:00'": [1],
        "starts != '09:00'": [2, 3, 4],
        "starts > '09:00'": [2],
        "starts >= '09:00'": [1, 2],
        "starts < '09:00'": [3],
        "starts <= '09:00:00'": [1, 3],
        "starts in ('10:15', '09:00')": [1, 2],
    }
    assert kept_of(rows, list(expected)) == expected
