"""What a chart draws from the records it is bound to (components/runtime/chartData.ts).

Records with the same label overwrote each other, so "cost by state" showed the cost of the last visit
of each state; a relation's records were cut to the first one; dates came in the order of the records and
as ISO text; and a timestamp as label gave one bar per record.
"""
import json

import pytest

CLASSES = {"Task": [("name", "str")]}
PAGES = {"Tasks": [{"type": "metric-card", "attributes": {"data-source": "cls-Task", "aggregation": "count"}}]}

VISITS = [
    {"state": "PLANNED", "cost": 10, "day": "2026-03-02", "at": "2026-03-02T09:00:00"},
    {"state": "DONE", "cost": 5, "day": "2025-12-30", "at": "2025-12-30T10:00:00"},
    {"state": "PLANNED", "cost": 30, "day": "2026-03-02", "at": "2026-03-02T18:30:00"},
    {"state": None, "cost": 1, "day": None, "at": None},
]
ORDERS = [
    {"no": 1, "customer": {"name": "Ana"}, "products": [
        {"category": "Toys", "price": 3}, {"category": "Toys", "price": 4}, {"category": "Food", "price": 10}]},
    {"no": 2, "customer": {"name": "Ben"}, "products": []},
    {"no": 3, "customer": {"name": "Ana"}, "products": [{"category": "Food", "price": 1}]},
]


@pytest.fixture
def drawn(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), *(
        f"components/runtime/{name}.ts" for name in ("aggregate", "humanize", "chartData")))

    def run(records, *series, language="en-GB", **options):
        """[[label, value of each series], ...] of the rows a chart draws."""
        series = [{"name": f"s{index}", **one} for index, one in enumerate(series)]
        rows = run_ts(
            # The same text on every machine, whatever its language.
            f'for (const format of ["DateTimeFormat", "DisplayNames"]) {{\n  const Format = (Intl as any)[format];\n'
            f'  (Intl as any)[format] = function (_: any, options: any) {{ return new Format("{language}", options); }};\n}}\n'
            f"{source}\nconst records: any = {{}};\nconst series = {json.dumps(series)};\n"
            f"series.forEach((one: any) => {{ records[one.name] = {json.dumps(records)}; }});\n"
            f"console.log(JSON.stringify(chartRows(series, records, {json.dumps(options)})));\n")
        return [[row["name"], *(row.get(one["name"]) for one in series)] for row in rows]

    return run


def test_records_with_the_same_label_are_summed(drawn):
    by_state = {"labelField": "state", "labelType": "enum", "dataField": "cost"}
    assert drawn(VISITS, by_state) == [["PLANNED", 40], ["DONE", 5], ["No value", 1]]
    assert drawn(VISITS, {**by_state, "aggregation": "avg"}, {**by_state, "aggregation": "max"}) == [
        ["PLANNED", 20, 30], ["DONE", 5, 5], ["No value", 1, 1]]


def test_without_a_field_the_records_are_counted(drawn):
    assert drawn(VISITS, {"labelField": "state"}) == [["PLANNED", 2], ["DONE", 1], ["No value", 1]]
    # "Average of the number of records" has no meaning.
    assert drawn(VISITS, {"labelField": "state", "aggregation": "avg"})[0] == ["PLANNED", 2]


def test_the_rows_of_an_endpoint_of_its_own_are_drawn_as_they_come(drawn):
    rows = [{"name": "b", "value": 2}, {"name": "a", "value": 1}]
    assert drawn(rows, {"customEndpoint": True, "aggregation": "sum"}) == [["b", 2], ["a", 1]]
    assert drawn(rows, {"customEndpoint": True, "dataField": "value"}) == [["b", 2], ["a", 1]]


def test_all_records_of_a_relation_are_used(drawn):
    assert drawn(ORDERS, {"labelField": "customer.name", "dataField": "products.price"}) == [["Ana", 18], ["Ben", 0]]
    assert drawn(ORDERS, {"labelField": "customer.name", "dataField": "products.price", "aggregation": "min"}) == [
        ["Ana", 1], ["Ben", None]]


def test_a_record_counts_once_under_each_of_its_labels(drawn):
    assert drawn(ORDERS, {"labelField": "products.category"}) == [["Toys", 1], ["Food", 2], ["No value", 1]]


def test_a_related_value_goes_to_the_label_of_the_same_related_record(drawn):
    assert drawn(ORDERS, {"labelField": "products.category", "dataField": "products.price"}) == [["Toys", 7], ["Food", 11]]


def test_dates_and_numbers_are_in_order_and_readable(drawn):
    assert drawn(VISITS, {"labelField": "day", "labelType": "date", "dataField": "cost"}) == [
        ["30 Dec 2025", 5], ["2 Mar 2026", 40], ["No value", 1]]
    assert drawn([{"n": 10}, {"n": 9}, {"n": 10}], {"labelField": "n", "labelType": "int"}) == [["9", 1], ["10", 2]]
    assert drawn([{"b": True}, {"b": False}], {"labelField": "b", "labelType": "bool"}) == [["Yes", 1], ["No", 1]]


def test_timestamps_are_counted_per_day_but_a_measurement_keeps_its_time(drawn):
    assert drawn(VISITS, {"labelField": "at", "labelType": "datetime"}) == [
        ["30 Dec 2025", 1], ["2 Mar 2026", 2], ["No value", 1]]
    assert [label for label, _ in drawn(VISITS[:3], {"labelField": "at", "labelType": "datetime", "dataField": "cost"})] == [
        "30 Dec 2025, 10:00", "2 Mar 2026, 09:00", "2 Mar 2026, 18:30"]


@pytest.mark.parametrize("period, expected", [
    ("week", [["Week 1, 2026", 1], ["Week 10, 2026", 2]]),
    ("month", [["Dec 2025", 1], ["Mar 2026", 2]]),
    ("year", [["2025", 1], ["2026", 2]]),
])
def test_dates_can_be_put_together_by_period(drawn, period, expected):
    assert drawn(VISITS[:3], {"labelField": "at", "labelType": "datetime", "groupBy": period}) == expected


def test_a_line_shows_the_periods_in_which_nothing_happened(drawn):
    by_month = {"labelField": "at", "labelType": "datetime", "dataField": "cost", "groupBy": "month"}
    assert drawn(VISITS, by_month, {**by_month, "aggregation": "avg"}, fillPeriods=True) == [
        ["Dec 2025", 5, 5], ["Jan 2026", 0, None], ["Feb 2026", 0, None], ["Mar 2026", 40, 20], ["No value", 1, 1]]


def test_a_week_is_named_in_the_language_of_the_browser_like_the_dates(drawn):
    by_week = {"labelField": "day", "labelType": "date", "groupBy": "week"}
    assert [name for name, _ in drawn(VISITS, by_week)][:2] == ["Week 1, 2026", "Week 10, 2026"]
    assert [name for name, _ in drawn(VISITS, by_week, language="fr")][:2] == ["Semaine 1, 2026", "Semaine 10, 2026"]


def test_a_text_label_is_no_date_whatever_the_period_says(drawn):
    """``Date.parse`` reads "Room 5" as May 2001: the next period of it threw while the page was drawn, which
    left the whole app blank."""
    visits = [{"room": "Room 5", "day": "2026-01-02"}, {"room": "Room 7", "day": "2026-03-02"},
              {"room": "2026-13-45", "day": "2026-13-45"}]
    by_room, by_day = {"labelField": "room", "labelType": "str"}, {"labelField": "day", "labelType": "date"}

    assert drawn(visits, {**by_room, "groupBy": "month"}, fillPeriods=True) == [
        ["Room 5", 1], ["Room 7", 1], ["2026-13-45", 1]]
    # The type of a label from an endpoint of its own is not known
    assert drawn(visits, {"labelField": "room", "groupBy": "month"}, fillPeriods=True) == [
        ["2026-13-45", 1], ["Room 5", 1], ["Room 7", 1]]
    assert drawn(visits, by_day, by_room) == [
        ["2 Jan 2026", 1, None], ["2 Mar 2026", 1, None], ["2026-13-45", 1, 1], ["Room 5", None, 1], ["Room 7", None, 1]]
