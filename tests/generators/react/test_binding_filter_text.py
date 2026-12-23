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
def kept(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")

    def run(filters):
        rows = run_ts(
            f'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n{source}\n'
            f"const rows = {json.dumps(ROWS)};\n"
            f"console.log(JSON.stringify({json.dumps(filters)}.map((filter: string) =>"
            f" applyFilter(rows, parseFilterExpression(filter)).map((row) => row.id))));\n")
        return dict(zip(filters, rows))

    return run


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
        "(n > 2) or (s = Draft)": [],
        "(n != 2) or (s = Draft)": [],
        "not (n > 2)": [],
    }
    assert kept(list(expected)) == expected
