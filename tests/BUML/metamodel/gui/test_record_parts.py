"""Record pages and the components that show records: defaults, and values the setters refuse."""
import pytest

from besser.BUML.metamodel.gui import DataBinding, DataList, Form, GUIModel, RecordDetails, Screen
from besser.BUML.metamodel.gui.dashboard import ExpressionColumn, FieldColumn, LookupColumn, Table
from besser.BUML.metamodel.structural import Class, Property, StringType

TITLE = Property(name="title", type=StringType)
BOOK = Class(name="Book", attributes={TITLE})
PAGE = Screen(name="BookPage", description="", view_elements=set(), record_class=BOOK)


def _screen():
    return Screen(name="S", description="", view_elements=set())


def _gui_model(**kwargs):
    return GUIModel(name="G", package="", versionCode="1", versionName="1", modules=set(), description="", **kwargs)


def _form():
    return Form(name="F", description="", inputFields=set())


@pytest.mark.parametrize("element, defaults", [
    (_screen(), {"record_class": None}),
    (Table(name="T"), {"row_screen": None, "sort_field": None, "sort_direction": "asc", "searchable": True}),
    (DataList(name="L"), {"row_screen": None, "sort_field": None, "sort_direction": "asc", "layout": "cards",
                          "title_field": None, "subtitle_field": None, "badge_field": None, "image_field": None,
                          "list_sources": set(), "data_binding": None}),
    (RecordDetails(name="D"), {"fields": [], "data_binding": None}),
    (_form(), {"mode": "create", "success_screen": None, "success_message": None}),
    (DataBinding(domain_concept=BOOK), {"context_end": None}),
    (FieldColumn("Title", TITLE), {"format": "auto"}),
    (LookupColumn("Title", TITLE, TITLE), {"format": "auto"}),
    (ExpressionColumn("Title", "1 + 1"), {"format": "auto"}),
    (_gui_model(), {"currency": "USD"}),
], ids=lambda value: type(value).__name__ if not isinstance(value, dict) else "")
def test_defaults(element, defaults):
    assert {name: getattr(element, name) for name in defaults} == defaults


@pytest.mark.parametrize("element, attribute, value, error", [
    (_screen(), "record_class", "Book", TypeError),
    (Table(name="T"), "row_screen", "BookPage", TypeError),
    (Table(name="T"), "sort_field", "title", TypeError),
    (Table(name="T"), "sort_direction", "up", ValueError),
    (DataList(name="L"), "row_screen", BOOK, TypeError),
    (DataList(name="L"), "layout", "grid", ValueError),
    (DataList(name="L"), "title_field", "title", TypeError),
    (DataList(name="L"), "subtitle_field", "title", TypeError),
    (DataList(name="L"), "badge_field", "title", TypeError),
    (DataList(name="L"), "image_field", "title", TypeError),
    (RecordDetails(name="D"), "fields", ["title"], TypeError),
    (_form(), "mode", "update", ValueError),
    (_form(), "success_screen", "BookPage", TypeError),
    (_form(), "success_message", 3, TypeError),
    (DataBinding(domain_concept=BOOK), "context_end", "author", TypeError),
    (FieldColumn("Title", TITLE), "format", "percentage", ValueError),
    (_gui_model(), "currency", "euro", ValueError),
    (_gui_model(), "currency", None, ValueError),
], ids=lambda value: value if isinstance(value, str) else type(value).__name__)
def test_a_bad_value_is_refused_and_changes_nothing(element, attribute, value, error):
    before = getattr(element, attribute)

    with pytest.raises(error):
        setattr(element, attribute, value)

    assert getattr(element, attribute) == before


def test_good_values_are_kept():
    table = Table(name="T", row_screen=PAGE, sort_field=TITLE, sort_direction="desc", searchable=False,
                  columns=[FieldColumn("Title", TITLE, format="badge")])
    details = RecordDetails(name="D", fields=[TITLE], data_binding=DataBinding(domain_concept=BOOK))

    assert (table.row_screen, table.sort_field, table.sort_direction, table.searchable) == (PAGE, TITLE, "desc", False)
    assert table.columns[0].format == "badge"
    assert details.fields == [TITLE]
    assert _gui_model(currency="eur").currency == "EUR"
