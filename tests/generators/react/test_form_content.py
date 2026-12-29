"""What a designer draws inside a form reaches the generated page, and what a user enters reaches the backend.

The generator kept only the inputs of a form, one below the other: headings, columns and a second button were
lost, the settings of an input (rows, default, maximum length, colours) had no effect, and a rating, a group of
checkboxes or a multi-select saved nothing or one value.
"""
import json
import logging
import re
from pathlib import Path

import pytest

from besser.BUML.metamodel.gui import Form
from tests.generators.react.conftest import jsx_tag

CLASSES = {
    "Author": [("name", "str")],
    "Library": [("name", "str")],
    "Book": [("title", "str"), ("price", "float"), ("pages", "int", {"isOptional": True}), ("stars", "int"),
             ("lent", "bool"), ("colours", "str", {"isOptional": True}), ("notes", "str", {"isOptional": True})],
}
ASSOCIATIONS = [
    ("writes", ("Author", "authors", "1..*"), ("Book", "books", "0..*")),
    ("has", ("Library", "library", "1"), ("Book", "books", "0..*")),
]


def _text(content):
    return {"type": "textnode", "content": content}


def _block(kind, gui_type, field, **attributes):
    return {"type": f"gui-input-{kind}", "tagName": "div", "components": [], "attributes": {
        "id": f"w-{field}", "data-gui-type": gui_type, "data-field-name": field,
        **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _button(label, html_type="button", **attributes):
    return {"tagName": "button", "type": "button", "attributes": {"type": html_type, **attributes},
            "components": [_text(label)]}


def _book_form(*components, **attributes):
    return {"type": "gui-form", "tagName": "form", "components": list(components), "attributes": {
        "id": "book-form", "data-gui-type": "Form", "data-source": "cls-Book",
        **{key.replace("_", "-"): value for key, value in attributes.items()}}}


@pytest.fixture
def page(build_app):
    def build(*components, **attributes):
        app = build_app(CLASSES, {"Books": [_book_form(*components, **attributes)], "Shelf": []}, ASSOCIATIONS)
        build.app = app
        build.form = next(e for m in app.gui_model.modules for s in m.screens for e in s.view_elements
                          if isinstance(e, Form))
        return app.page("Books")
    return build


def _prop(source, name):
    block = jsx_tag(source, "FormBlock")
    return json.JSONDecoder().raw_decode(block[block.index(f"{name}={{") + len(name) + 2:])[0]


def test_the_content_of_a_form_stays_where_it_was_drawn(page):
    source = page(
        {"tagName": "h2", "type": "text", "components": [_text("Book details")]},
        {"tagName": "div", "attributes": {"id": "columns"}, "components": [
            _block("text", "text", "title"), _block("number", "number", "price")]},
        {"tagName": "div", "components": [_button("Save book", "submit"), _button("Help")]},
        {"tagName": "p", "type": "text", "components": [_text("We never share this")]},
    )

    places = [source.index(part) for part in (
        '{"Book details"}', 'id="columns"', 'id="title"', 'id="price"', "<FormSubmit />", '{"Help"}',
        '{"We never share this"}')]
    assert places == sorted(places)
    assert 'submitLabel="Save book"' in source and "appendSubmit={false}" in source


def test_the_styles_and_the_loose_text_of_a_form_reach_the_app(page):
    """Element styles are rules of design.css, those of the submit button and of a choice of records as well."""
    save = _button("Save", "submit", id="save")
    save["style"] = {"background-color": "tomato"}
    author = {"tagName": "input", "attributes": {"id": "pick", "name": "authors"}, "style": {"width": "50%"}}
    source = page(_text("Please "), {"tagName": "b", "components": [_text("answer")]}, author, save)
    css = page.app.file("design.css")

    assert source.index('{"Please "}') < source.index('{"answer"}</b>') < source.index("<LookupMultiSelect")
    assert "#save{background:tomato}" in css and "#pick{width:50%}" in css
    assert 'submitId="save"' in source and "style=" not in jsx_tag(source, "LookupMultiSelect")


def test_the_default_look_of_inputs_is_stronger_than_the_page_defaults(page):
    """The page defaults (layer base, ``all: revert-layer``) took the look of every input away."""
    page()
    base, components = page.app.file("index.css").split("@layer components", 2)[:2]
    assert "revert-layer" in base
    assert ".bsr-control {" in components and ".bsr-submit {" in components


def test_the_button_that_does_nothing_else_submits_the_form(page):
    """The first button won, so a "Cancel" that opens a page became the submit button."""
    cancel = _button("Cancel", **{"data-action-type": "navigate", "data-target-screen": "page:page-shelf"})
    source = page(_block("text", "text", "title"), cancel, _button("Save"))

    assert 'submitLabel="Save"' in source and "appendSubmit" not in source
    assert 'onClick={() => navigate("/shelf")}' in source
    # A field the form needs and does not show goes above the buttons
    assert source.index('id="library"') < source.index('{"Cancel"}')


def test_the_settings_of_an_input_reach_the_page(page):
    source = page(
        _block("text", "text", "title", data_default_value="Untitled", data_max_length="20"),
        _block("number", "number", "price"),
        _block("textarea", "TextArea", "notes", data_rows="6"),
    )

    title = jsx_tag(source, "input", 'id="title"')
    assert 'defaultValue="Untitled"' in title and "maxLength={20}" in title
    # 9.99 was refused: a number control without a step takes whole numbers only
    assert 'step="any"' in jsx_tag(source, "input", 'id="price"')
    assert "rows={6}" in jsx_tag(source, "textarea")


def test_a_field_is_required_when_the_class_requires_it(page):
    source = page(_block("number", "number", "price"), _block("number", "number", "pages"))

    assert "required={true}" in jsx_tag(source, "input", 'id="price"')
    assert "required" not in jsx_tag(source, "input", 'id="pages"')


def test_a_relationship_to_many_records_is_a_choice_of_several(page):
    source = page(_block("text", "text", "title"))

    # Every book needs an author: without a control the backend refused each new book
    assert 'entity="Author"' in jsx_tag(source, "LookupMultiSelect")
    assert {"name": "authors", "field": "authors", "type": "int", "multiple": "list",
            "target": "id"} in _prop(source, "fields")


def test_the_label_typed_on_the_canvas_is_the_label(page):
    typed = {**_block("text", "text", "title"), "components": [
        {"tagName": "label", "components": [_text("Name of the book")]}]}
    untouched = {**_block("number", "number", "price"), "components": [
        {"tagName": "label", "components": [_text("Number")]}]}
    source = page(typed, untouched)

    assert '{"Name of the book"}' in source
    assert '{"Price"}' in source and '{"Number"}' not in source


def test_a_label_saved_by_the_editor_without_its_tag_is_a_label(page):
    """GrapesJS saves its own label type without ``tagName``: a radio group was labelled by its first option."""
    label = {"type": "label", "components": [_text("Radio Group")]}
    option = {"tagName": "label", "components": [{"tagName": "input"}, _text(" Red")]}
    source = page(
        {**_block("radio", "RadioGroup", "colours", data_options="Red, Blue"), "components": [
            label, {"tagName": "div", "components": [option]}]},
        {"type": "label", "components": [_text("Name of the book")]},
        {"tagName": "input", "type": "input", "attributes": {"id": "t", "name": "title"}})

    assert '{"Colours"}' in source
    assert source.count('{"Name of the book"}') == 1 and '{"Title"}' not in source


def test_an_input_with_only_a_placeholder_keeps_its_design(page):
    source = page({"tagName": "input", "attributes": {"type": "text", "name": "title", "placeholder": "Title"}})

    title = jsx_tag(source, "input", 'aria-label="Title"')
    assert "<label" not in source[:source.index('aria-label="Title"')]
    assert 'placeholder="Title"' in title


@pytest.mark.parametrize("kind, gui_type", [
    ("dropdown", "Dropdown"), ("radio", "RadioGroup"), ("checkbox-group", "CheckboxGroup")])
def test_a_choice_with_an_accent_is_sent_as_written(page, kind, gui_type):
    """JSX attributes know no ``\\u`` escapes: the app sent the escape instead of the letter."""
    source = page(_block(kind, gui_type, "colours", data_options='Français, 7" & more'))

    assert re.findall(r"<(?:option|input)[^>]* value=(\"Français\"|\{[^}]*\})", source) == [
        '"Français"', '{"7\\" & more"}']


def test_a_field_named_by_its_label_is_connected(page, caplog):
    with caplog.at_level(logging.WARNING):
        source = page(_block("text", "text", "", data_label="Title"), _block("text", "text", "", data_label="Mood"))

    assert "title" in [field["field"] for field in _prop(source, "fields")]
    assert "'Mood' of form" in caplog.text and "not connected" in caplog.text


def test_after_saving_the_form_shows_the_message_or_opens_the_page(page):
    source = page(_block("text", "text", "title"), data_success_message="Thanks!")
    assert 'successMessage="Thanks!"' in jsx_tag(source, "FormBlock")

    source = page(_block("text", "text", "title"), data_success_screen="page:page-shelf")
    assert 'successPath="/shelf"' in jsx_tag(source, "FormBlock")


def test_an_edit_form_loads_the_record_and_keeps_what_it_does_not_show(page):
    source = page(_block("text", "text", "title"), _block("dropdown", "Dropdown", "library"), data_mode="edit")

    form = jsx_tag(source, "FormBlock")
    assert 'mode="edit"' in form and "appendSubmit" not in form
    kept = {value["field"]: value for value in _prop(source, "kept")}
    assert set(kept) == {"price", "pages", "stars", "lent", "colours", "notes", "authors"}
    assert kept["authors"] == {"field": "authors", "target": "id", "many": True}
    assert 'defaultValue={initial["title"]}' in jsx_tag(source, "input", 'id="title"')
    # Nothing is added to the form: it changes what it shows
    assert "LookupMultiSelect" not in source


def test_an_edit_form_starts_again_when_the_record_changes(build_app):
    """After the method "Cancel" the form still held the old status, and saving it undid the cancel."""
    form = build_app(CLASSES, {"Books": []}).file("components", "runtime", "FormBlock.tsx")
    assert "JSON.stringify(open.record ? initialValues(fields, open.record) : {})" in form
    assert "const controls = editing ? `${open.id}${open.query} ${stored}` : String(added);" in form
    assert "<React.Fragment key={controls}>" in form


def test_a_form_set_to_the_old_update_action_says_that_it_adds_records(page, caplog):
    with caplog.at_level(logging.WARNING):
        page(_block("text", "text", "title"), data_form_action="update")

    assert page.form.mode == "create"
    assert "never worked" in caplog.text


@pytest.fixture
def form_data(build_app, tmp_path, run_ts):
    app = build_app(CLASSES, {"Home": []})
    (tmp_path / "formData.ts").write_text(app.file("components", "runtime", "formData.ts"), encoding="utf-8")

    def run(code):
        return run_ts('import { formPayload, keptPayload, initialValues } from "./formData.ts";\n'
                      "const data = (entries: any[]) => { const d = new FormData(); "
                      "entries.forEach(([k, v]) => d.append(k, v)); return d; };\n"
                      f"console.log(JSON.stringify({code}));")
    return run


def test_every_chosen_value_is_sent(form_data):
    assert form_data("""formPayload([
      { name: "colours", field: "colours", type: "str", multiple: "text" },
      { name: "authors", field: "authors", type: "int", multiple: "list", target: "id" },
      { name: "tags", field: "tags", type: "str", multiple: "list" },
      { name: "lent", field: "lent", type: "bool" }, { name: "price", field: "price", type: "float" },
    ], data([["colours", "Red"], ["colours", "Blue"], ["authors", "1"], ["authors", "2"],
             ["tags", "a, b"], ["lent", "on"], ["price", "9.99"]]))""") == {
        "colours": "Red, Blue", "authors": [1, 2], "tags": ["a", "b"], "lent": True, "price": 9.99}


def test_a_tags_box_opens_with_the_stored_values(build_app, run_ts):
    """It took one text only: the page of a record with several values stayed blank."""
    source = build_app(CLASSES, {"Home": []}).file("components", "InputComponents.tsx")
    start = re.search(r"const \[tags, setTags\] = useState<string\[\]>\((.*?)\);\n", source, re.DOTALL).group(1)
    assert run_ts(f"const start = (defaultValue: string | string[]) => ({start})();\n"
                  "console.log(JSON.stringify([start(['a, \"b\"', 'c']), start([]), start('a, b,'), start('')]));") == [
        ['a, "b"', "c"], [], ["a", "b"], []]


def test_a_number_is_saved_as_typed_or_not_at_all(form_data):
    """A number was cut at the first character that is no digit and saved without a word: "1,5" as 1,
    "12 000" as 12, "1e3" (which a number field accepts) as 1; and whatever was typed for a yes/no was "yes"."""
    def sent(kind, text):
        return form_data(f"""formPayload([{{ name: "x", field: "x", type: "{kind}" }}], data([["x", {json.dumps(text)}]]))""")

    assert [sent("int", text) for text in ("12", " 12 ", "-3", "1e3")] == [{"x": 12}, {"x": 12}, {"x": -3}, {"x": 1000}]
    assert [sent("float", text) for text in ("1.5", ".5", "1e3", "2")] == [{"x": 1.5}, {"x": 0.5}, {"x": 1000}, {"x": 2}]
    # Sent as typed: the server answers which field is wrong, and the app says "enter a number"
    for kind, text in (("float", "1,5"), ("float", "1.234,5"), ("int", "12 000"), ("int", "12abc"), ("int", "2.5"),
                       ("int", "0x10"), ("float", "1e999")):
        assert sent(kind, text) == {"x": text}
    # Left empty it is missing, not 0
    assert sent("int", "") == {} and sent("float", "  ") == {} and sent("int", "0") == {"x": 0}
    assert [sent("bool", text) for text in ("on", "true", "false", "no")] == [
        {"x": True}, {"x": True}, {"x": False}, {"x": "no"}]
    assert form_data('formPayload([{ name: "x", field: "x", type: "bool" }], data([]))') == {"x": False}


def test_an_update_clears_only_what_the_user_emptied(form_data):
    """PUT replaces the record: whatever the form does not show has to be sent back."""
    assert form_data("""{
      ...keptPayload([{ field: "notes" }, { field: "library", target: "id" },
                      { field: "authors", target: "id", many: true }],
        { notes: "keep", library_id: 3, authors: [{ id: 1 }, { id: 2 }] }),
      ...formPayload([{ name: "p", field: "pages", type: "int", nullable: true },
                      { name: "t", field: "title", type: "str" }], data([["p", ""], ["t", ""]]),
                     { record: {}, untouched: data([["p", "9"], ["t", "Dune"]]) }),
    }""") == {"notes": "keep", "library": 3, "authors": [1, 2], "pages": None}


def test_saving_an_edit_form_unchanged_keeps_every_stored_value(form_data):
    """Not every control can show what is stored: a slider without a value sent its middle, a file nothing, a date
    lost its microseconds, a choice outside the list and an empty yes/no were overwritten."""
    record = {"effort": None, "photo": "cat.png", "at": "2026-01-02T10:00:00.123456", "kind": "Odd", "urgent": None,
              "labels": "Red,Blue", "note": "", "authors": [{"id": 1}], "library_id": 3, "title": "Dune"}
    fields = [
        {"field": "effort", "type": "int", "nullable": True}, {"field": "photo", "type": "str", "nullable": True},
        {"field": "at", "type": "datetime"}, {"field": "kind", "type": "enum", "nullable": True},
        {"field": "urgent", "type": "bool", "nullable": True},
        {"field": "labels", "type": "str", "nullable": True, "multiple": "text"},
        {"field": "note", "type": "str", "nullable": True},
        {"field": "authors", "type": "int", "multiple": "list", "target": "id"},
        {"field": "library", "type": "int", "target": "id"}, {"field": "title", "type": "str"}]
    # What the browser submits for that record: no value for "photo", "kind", "urgent" and "labels"
    shown = [["effort", "5"], ["photo", ""], ["at", "2026-01-02T10:00:00"], ["kind", ""], ["note", ""],
             ["authors", "1"], ["library", "3"]]
    entered = [["title", "Dune 2"]]
    result = form_data(f"""formPayload({json.dumps([{"name": f["field"], **f} for f in fields])},
      data({json.dumps(shown + entered)}),
      {{ record: {json.dumps(record)}, untouched: data({json.dumps(shown + [["title", "Dune"]])}) }})""")
    del record["library_id"]
    assert result == {**record, "authors": [1], "library": 3, "title": "Dune 2"}


def test_a_chosen_file_is_saved_as_its_name(form_data):
    assert form_data("""formPayload([{ name: "photo", field: "photo", type: "str" },
      { name: "papers", field: "papers", type: "str", multiple: "text" }],
      data([["photo", new File(["x"], "dog.png")], ["papers", new File(["x"], "a.pdf")],
            ["papers", new File(["x"], "b.pdf")]]))""") == {"photo": "dog.png", "papers": "a.pdf, b.pdf"}


def test_several_files_are_all_saved(page):
    fields = {field["name"]: field for field in _prop(page(
        _block("file", "File", "notes", data_multiple="true"), _block("text", "text", "title")), "fields")}
    assert fields["notes"]["multiple"] == "text"
    assert "multiple" not in fields["title"]


def test_only_the_buttons_of_the_form_save_it(build_app):
    """A button without a type saves the form around it, and so did the dialog of a table inside the form."""
    app = build_app(CLASSES, {"Books": []})
    for path in Path(app.src).rglob("*.tsx"):
        for tag in re.findall(r"<button\b(?:[^>{]|\{[^}]*\}|=>)*", path.read_text(encoding="utf-8")):
            assert "type=" in tag, f"{path.name}: {tag}"

    form = app.file("components", "runtime", "FormBlock.tsx")
    assert "if (event.target !== event.currentTarget) return;" in form
    assert "onKeyPress={handleKeyPress}" in form
    # A browser runs no submit handler for a form inside a form: the page was loaded again
    method = app.file("components", "MethodButton.tsx")
    assert method.count("&& createPortal((") == method.count("), document.body)}") == 4


def test_a_slider_without_a_stored_value_shows_none(page):
    source = page(_block("slider", "Slider", "pages"), data_mode="edit")
    assert '=== "" ? null : Number(' in jsx_tag(source, "SliderInput")


def test_the_label_of_a_yes_or_no_stands_beside_it(page):
    source = page(_block("checkbox", "Checkbox", "lent"), _block("text", "text", "title"))
    row = source.split('<div className="bsr-check">')
    assert len(row) == 2
    assert row[1].index('type="checkbox"') < row[1].index('className="bsr-label"')
    # The look of a text field drew a second box around it on a phone
    assert "className" not in jsx_tag(source, 'input type="checkbox"') and "ds-input" in jsx_tag(source, 'input type="text"')


def test_a_long_list_of_choices_scrolls_and_fields_follow_the_theme(build_app):
    app = build_app(CLASSES, {"Books": []})
    assert 'maxHeight: "170px", overflowY: "auto"' in app.file("components", "InputComponents.tsx")
    rule = app.file("index.css").split(".bsr-control {")[1].split("}")[0]
    assert "background-color: var(--ds-surface" in rule and "color: var(--ds-text" in rule


def test_the_controls_show_the_record(form_data):
    assert form_data("""initialValues([
      { name: "a", field: "authors", target: "id", multiple: "list" }, { name: "l", field: "library", target: "id" },
      { name: "c", field: "colours", multiple: "text" }, { name: "v", field: "lent", type: "bool" },
      { name: "d", field: "opened", type: "datetime" }, { name: "n", field: "notes" },
    ], { authors: [{ id: 1 }], library_id: 3, colours: "Red, Blue", lent: true,
         opened: "2026-01-02T10:00:00.123", notes: null })""") == {
        "a": ["1"], "l": "3", "c": ["Red", "Blue"], "v": True, "d": "2026-01-02T10:00:00", "n": ""}


def test_a_float_with_a_precision_takes_the_step_and_range_of_its_column(build_app):
    """A form field of a DECIMAL(5, 2) attribute takes hundredths and no more than 999.99."""
    classes = {"Book": [("title", "str"), ("price", "float", {"precision": 5, "scale": 2}),
                        ("weight", "float")]}
    app = build_app(classes, {"Books": [_book_form(_block("number", "number", "price"),
                                                     _block("number", "number", "weight"))], "Shelf": []})
    source = app.page("Books")

    price = jsx_tag(source, "input", 'id="price"')
    assert 'step="0.01"' in price and "min={-999.99}" in price and "max={999.99}" in price
    weight = jsx_tag(source, "input", 'id="weight"')
    assert 'step="any"' in weight and "min=" not in weight


def test_a_slider_and_a_rating_do_not_take_the_range_of_the_column(build_app):
    """They got a range of -99999999.99 to 99999999.99, and one star for each number the column holds."""
    decimal = {"precision": 10, "scale": 2}
    classes = {"Book": [("price", "float", decimal), ("stars", "float", decimal), ("size", "float", decimal)]}
    app = build_app(classes, {"Books": [_book_form(
        _block("slider", "Slider", "price"), _block("rating", "Rating", "stars"),
        _block("number", "Number", "size", data_step="0.5"))], "Shelf": []})
    source = app.page("Books")

    slider = jsx_tag(source, "SliderInput")
    assert "min=" not in slider and "max=" not in slider and "step={0.01}" in slider  # a number, as its type says
    assert "maxStars={5}" in jsx_tag(source, "RatingInput")
    size = jsx_tag(source, "input", 'id="size"')
    assert "step={0.5}" in size and "min=" not in size  # halves are not counted from -99999999.99
