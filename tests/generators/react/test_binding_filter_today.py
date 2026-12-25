"""A condition on a date can name a day that moves with the calendar: ``due < today``, ``start >= today-7``.

A date condition took one fixed date, so "overdue", "the next seven days" and "the last thirty days" could not
be asked of a table, a card list, a key figure or a chart: ``due < 'today'`` kept no record.
"""
import json
from datetime import date, timedelta

import pytest

CLASSES = {"Task": [("name", "str")]}
PAGES = {"Tasks": [{"type": "metric-card", "attributes": {"data-source": "cls-Task", "aggregation": "count"}}]}
TODAY = date.today()


def _day(offset):
    return (TODAY + timedelta(days=offset)).isoformat()


ROWS = [
    {"id": 1, "due": _day(-10), "at": f"{_day(-10)}T09:30:00", "note": "today"},
    {"id": 2, "due": _day(-1), "at": f"{_day(-1)}T09:30:00", "note": "tomorrow"},
    {"id": 3, "due": _day(0), "at": f"{_day(0)}T09:30:00", "note": "today+1"},
    {"id": 4, "due": _day(3), "at": f"{_day(3)}T09:30:00", "note": ""},
    {"id": 5, "due": None, "at": None, "note": "no date"},
]


@pytest.fixture
def kept(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")

    def run(filters):
        ids = run_ts(
            f'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n{source}\n'
            f"console.log(JSON.stringify({json.dumps(filters)}.map((filter: string) =>"
            f" applyFilter({json.dumps(ROWS)}, parseFilterExpression(filter)).map((row: any) => row.id))));\n")
        return dict(zip(filters, ids))

    return run


def test_a_date_is_compared_with_today_and_with_days_from_it(kept):
    expected = {
        "due < 'today'": [1, 2],          # overdue
        "due <= today": [1, 2, 3],
        "due = 'today'": [3],
        "due != 'today'": [1, 2, 4, 5],
        "due >= 'today' and due <= 'today+7'": [3, 4],   # the next seven days
        "due >= 'today-7'": [2, 3, 4],    # since a week ago
        "due > 'today + 2'": [4],
        "due in (today, 'today-1')": [2, 3],
        # Written as the editor writes it, with other conditions
        "note != 'no date' and due < 'TODAY'": [1, 2],
    }
    assert kept(list(expected)) == expected


def test_a_date_with_a_time_is_compared_with_the_start_of_the_day(kept):
    expected = {"at < 'today-1'": [1], "at >= 'today+1'": [4], "at >= 'today'": [3, 4], "at < 'today'": [1, 2]}
    assert kept(list(expected)) == expected


def test_a_date_with_a_time_is_a_day_from_midnight_to_midnight(kept):
    """"Is today" never matched a date with a time, and "is not today" always did; "is after today" began today.
    The same held for a fixed date."""
    expected = {
        "at = 'today'": [3],
        "at != 'today'": [1, 2, 4, 5],
        "at > 'today'": [4],
        "at <= 'today'": [1, 2, 3],
        "at in ('today', 'today-1')": [2, 3],
        f"at = {_day(-1)}": [2],
        f"at > '{_day(-1)}'": [3, 4],
        f"at <= '{_day(-1)}'": [1, 2],
    }
    assert kept(list(expected)) == expected


def test_the_day_starts_at_midnight_where_the_app_is_used(build_app, run_ts, ts_modules):
    """Half past midnight belongs to today on every clock: the day was taken to start at midnight in Greenwich."""
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")
    filters = ["at >= 'today'", "at < 'today'", "at >= 'today' and at < 'today+1'", "at = 'today'", "at > 'today'"]

    for zone in ("Pacific/Auckland", "America/Los_Angeles", "UTC"):
        kept = run_ts(
            f'process.env.TZ = "{zone}";\n'
            'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n'
            f"{source}\n"
            "const at = (days: number, time: string) => `${resolveDay(days < 0 ? `today${days}` : `today+${days}`)}T${time}`;\n"
            "const rows = [{ id: 1, at: at(0, '00:30:00') }, { id: 2, at: at(-1, '23:30:00') },\n"
            "  { id: 3, at: at(0, '23:30:00') }, { id: 4, at: at(1, '00:30:00') }];\n"
            f"console.log(JSON.stringify({json.dumps(filters)}.map((filter: string) =>"
            " applyFilter(rows, parseFilterExpression(filter)).map((row: any) => row.id))));\n", name=f"{zone[:3]}.ts")
        assert kept == [[1, 3, 4], [2], [1, 3], [1, 3], [4]], zone


def test_a_text_that_says_today_is_still_found_by_that_word(kept):
    expected = {
        "note = 'today'": [1],
        "note = today": [1],
        "note != 'today'": [2, 3, 4, 5],
        "note contains 'today'": [1, 3],
        "note = 'today+1'": [3],
        "note in (today, tomorrow)": [1, 2],
    }
    assert kept(list(expected)) == expected


def test_a_fixed_date_means_what_it_meant(kept):
    expected = {f"due < '{_day(0)}'": [1, 2], f"due = {_day(3)}": [4], f"due >= '{_day(-1)}'": [2, 3, 4]}
    assert kept(list(expected)) == expected


def test_the_day_is_the_one_of_the_calendar_where_the_app_is_used(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")
    days = run_ts(
        f'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n{source}\n'
        "const late = new Date(2026, 11, 31, 23, 30);\n"
        "console.log(JSON.stringify(['today', 'today+1', 'Today - 31', 'today+0', 'yesterday', 'today+x', 7, null]"
        ".map((value: any) => resolveDay(value, late))));\n")
    assert days == ["2026-12-31", "2027-01-01", "2026-11-30", "2026-12-31", "yesterday", "today+x", 7, None]
