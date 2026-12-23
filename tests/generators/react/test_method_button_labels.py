"""A method's button and its parameter dialog read like a person wrote them.

The dialog labelled a parameter with its identifier and its type
("min_pages (int)"), and its selects said "-- Select min_pages --".
A button of an older project is labelled with the method's code name, "+ decrease_stock".
"""
import pytest

from tests.generators.react.test_method_button_keys import _button, _build

CLASSES = {"Order": [("reference", "str")]}


def test_parameters_are_shown_by_a_readable_label_without_their_type(build_app):
    app = build_app(CLASSES, {"Orders": [
        {"type": "table", "attributes": {"id": "orders", "data-source": "cls-Order"}}]})
    button = app.file("components", "MethodButton.tsx")

    label = button[button.index("{parameters.map(param => ("):]
    label = label[label.index("<label"):label.index("</label>")]
    assert "{humanize(param.name)}" in label
    assert "param.type" not in label and "{param.name}" not in label
    assert "-- Select {param.name} --" not in button
    assert button.count("-- Select {humanize(param.name)} --") == 2

    # One label rule for the table dialog and the method dialog.
    shared = app.file("components", "runtime", "humanize.ts")
    table = app.file("components", "table", "TableComponent.tsx")
    assert "export const humanize = (value: string): string =>" in shared
    assert 'import { humanize } from "./runtime/humanize";' in button
    assert 'import { formatValue, humanize } from "../runtime/humanize";' in table
    assert "const humanize = (" not in table


def test_the_label_rule_reads_like_a_person_wrote_it(build_app, run_ts):
    app = build_app(CLASSES, {"Orders": [
        {"type": "table", "attributes": {"id": "orders", "data-source": "cls-Order"}}]})
    humanize = app.file("components", "runtime", "humanize.ts")

    names = ["min_pages", "orderDate", "due-at", "customerID", "Shipping Address", ""]
    labels = run_ts(humanize + f"\nconsole.log(JSON.stringify({names!r}.map(humanize)));\n")
    # Snake and camel case read alike; an acronym and a label written with spaces are kept.
    assert labels == ["Min pages", "Order date", "Due at", "Customer ID", "Shipping Address", ""]


@pytest.mark.parametrize("label, shown", [
    ("+ mark_as_sold", "Mark as sold"), ("mark_as_sold", "Mark as sold"), ("+ Sold", "+ Sold"), ("mark_as sold", "mark_as sold"),
])
@pytest.mark.parametrize("where", ["setting", "attribute"])
def test_a_button_without_a_typed_label_names_its_method_in_words(tmp_path, label, shown, where):
    assert f'label="{shown}"' in _button(_build(tmp_path, key=None, method="mark_as_sold", label=label, where=where))
