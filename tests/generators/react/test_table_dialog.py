"""The table's Add/Edit dialog keeps empty optional values empty."""
import json
import re

import pytest

from besser.BUML.metamodel.gui import (
    DataBinding, Form, GUIModel, InputField, InputFieldType, Module, Screen,
)
from besser.BUML.metamodel.gui.dashboard import FieldColumn, Table
from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, IntegerType,
    Multiplicity, Property, StringType, TimeType,
)
from besser.generators.react import ReactGenerator

CLASSES = {"Order": [
    ("reference", "str"),
    ("note", "str", {"isOptional": True}),
    ("quantity", "int", {"isOptional": True}),
    ("shipped_on", "date", {"isOptional": True}),
]}
PAGES = {"Orders": [
    {"type": "table", "attributes": {"id": "orders", "data-source": "cls-Order", "action-buttons": "true"}},
]}


def _flat(source):
    return re.sub(r"\s+", " ", source)


def _submit_handler(table):
    start = table.index("// Process form values based on column types")
    return _flat(table[start:table.index("if (modalMode === 'add') {", start)])


def _table_charts(generator):
    payload = json.loads(generator._build_generation_context()["components_json"])
    return [node["chart"] for page in payload["pages"] for node in page["components"]
            if "formColumns" in node.get("chart", {})]


def _form_columns(generator):
    return {column["field"]: column for column in _table_charts(generator)[0]["formColumns"]}


def _gui(table):
    return GUIModel(name="App", package="", versionCode="1", versionName="1.0", description="App",
                    modules={Module(name="M", screens={Screen(name="Main", description="Main",
                                                              view_elements={table}, is_main_page=True)})})


def test_only_an_optional_attribute_is_nullable():
    """The backend accepts null only for an ``is_optional`` attribute; a 0..1
    attribute that is not optional (an external identifier) is not required in the
    dialog but rejects null."""
    reference = Property(name="reference", type=StringType)
    note = Property(name="note", type=StringType, is_optional=True)
    code = Property(name="code", type=StringType, multiplicity=Multiplicity(0, 1), is_external_id=True)
    order = Class(name="Order", attributes={reference, note, code})
    table = Table(name="OrderTable", title="Orders", action_buttons=True,
                  data_binding=DataBinding(name="order_binding", domain_concept=order))
    gui_model = GUIModel(name="OrdersApp", package="", versionCode="1", versionName="1.0", description="Orders",
                         modules={Module(name="M", screens={Screen(name="Orders", description="Orders",
                                                                   view_elements={table}, is_main_page=True)})})
    columns = _form_columns(ReactGenerator(model=DomainModel(name="Orders", types={order}), gui_model=gui_model))

    assert (columns["reference"]["required"], columns["reference"]["nullable"]) == (True, False)
    assert (columns["note"]["required"], columns["note"]["nullable"]) == (False, True)
    assert (columns["code"]["required"], columns["code"]["nullable"]) == (False, False)


def test_an_empty_nullable_value_is_sent_as_null(build_app):
    """Saving a record whose optional note was null, without touching it, sent
    ``"note": ""``; an empty optional number was sent as 0."""
    app = build_app(CLASSES, PAGES)
    table = app.file("components", "table", "TableComponent.tsx")
    assert "nullable: Boolean((col as any).nullable)," in _flat(table)

    submit = _submit_handler(table)
    sends_null = submit.index(
        "if (col.nullable && col.type !== 'list' && col.type !== 'bool' && col.type !== 'boolean' "
        "&& (value === undefined || value === null || value === '')) { "
        "// An optional field left empty has no value: null, not \"\" or 0 processedValues[col.field] = null;")
    # Before the value is sent as text or as a number.
    assert sends_null < submit.index("processedValues[col.field] = toValue(col.type, typed);")
    assert sends_null < submit.index("processedValues[col.field] = value;")


def test_dialog_labels_do_not_show_type_names(build_app):
    """A field was labelled "Quantity (int)" or "Shipped on (date)"; the input
    already says what it takes."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    label = table[table.rindex("<label htmlFor={`modal-input-${col.field}`}"):]
    label = label[:label.index("</label>")]

    assert "col.type)" not in label and ": col.type" not in label
    assert "{col.type === 'list' && (" in label and "(comma-separated)" in label


def test_the_dialog_names_the_class_as_a_reader_would(build_app, run_ts):
    """The Add/Edit dialog, its button, the empty text and the delete prompt said
    "Add ProgressEntry": the class name as written in the model."""
    app = build_app({"ProgressEntry": [("note", "str")]}, {"Entries": [
        {"type": "table", "attributes": {"id": "entries", "data-source": "cls-ProgressEntry", "action-buttons": "true"}},
    ]})
    table = app.file("components", "table", "TableComponent.tsx")

    assert not [literal for literal in re.findall(r"`[^`]*`", table) if "${dataBinding?.entity" in literal]
    assert 'const entityLabel = humanize(dataBinding?.entity || "");' in table
    for text in ("`Add ${entityLabel || 'Register'}`", "`Edit ${entityLabel || 'Register'}`",
                 "`Delete ${describeRow(row)}? This cannot be undone.`"):
        assert text in table

    humanize = app.file("components", "runtime", "humanize.ts")
    shown = run_ts(humanize + '\nconsole.log(JSON.stringify(humanize("ProgressEntry")));\n')
    assert shown == "Progress entry"


RANGE_CLASSES = {"Person": [
    ("name", "str"),
    ("age", "int", {"minValue": 0, "maxValue": 130}),
    ("score", "float", {"minValue": -1.5}),
    ("level", "int", {"maxValue": 9}),
    ("shoe", "int"),
]}
RANGE_PAGES = {"People": [
    {"type": "table", "attributes": {"id": "people", "data-source": "cls-Person", "action-buttons": "true"}},
]}


def test_a_value_range_is_a_form_column_bound_only_when_set():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    score = Property(name="score", type=FloatType, min_value=-1.5)
    shoe = Property(name="shoe", type=IntegerType)
    person = Class(name="Person", attributes={age, score, shoe})
    table = Table(name="PersonTable", title="People", action_buttons=True,
                  data_binding=DataBinding(name="person_binding", domain_concept=person))
    gui_model = GUIModel(name="PeopleApp", package="", versionCode="1", versionName="1.0", description="People",
                         modules={Module(name="M", screens={Screen(name="People", description="People",
                                                                   view_elements={table}, is_main_page=True)})})
    columns = _form_columns(ReactGenerator(model=DomainModel(name="People", types={person}), gui_model=gui_model))

    assert (columns["age"]["minValue"], columns["age"]["maxValue"]) == (0, 130)
    assert columns["score"]["minValue"] == -1.5 and "maxValue" not in columns["score"]
    assert "minValue" not in columns["shoe"] and "maxValue" not in columns["shoe"]


def test_a_value_range_is_a_table_column_bound():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    shoe = Property(name="shoe", type=IntegerType)
    person = Class(name="Person", attributes={age, shoe})
    table = Table(name="PersonTable", title="People", action_buttons=True,
                  columns=[FieldColumn(label="Age", field=age), FieldColumn(label="Shoe", field=shoe)],
                  data_binding=DataBinding(name="person_binding", domain_concept=person))
    generator = ReactGenerator(model=DomainModel(name="People", types={person}), gui_model=_gui(table))
    columns = {column["field"]: column for column in _table_charts(generator)[0]["columns"]}

    assert (columns["age"]["minValue"], columns["age"]["maxValue"]) == (0, 130)
    assert "minValue" not in columns["shoe"] and "maxValue" not in columns["shoe"]


def test_a_multi_valued_or_derived_attribute_has_no_bound_in_the_table():
    sizes = Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), min_value=0)
    total = Property(name="total", type=IntegerType, is_derived=True, min_value=0, max_value=9)
    box = Class(name="Box", attributes={sizes, total, Property(name="label", type=StringType)})
    table = Table(name="BoxTable", title="Boxes", action_buttons=True,
                  columns=[FieldColumn(label="Sizes", field=sizes), FieldColumn(label="Total", field=total)],
                  data_binding=DataBinding(name="box_binding", domain_concept=box))
    chart = _table_charts(ReactGenerator(model=DomainModel(name="Boxes", types={box}), gui_model=_gui(table)))[0]

    assert {column["field"] for column in chart["columns"]} == {"sizes", "total"}
    for column in [*chart["columns"], *chart["formColumns"]]:
        assert "minValue" not in column and "maxValue" not in column, column


def test_the_dialog_of_a_table_takes_several_values(tmp_path):
    """The dialog sent one text for an attribute with several values."""
    tags = Property(name="tags", type=StringType, multiplicity=Multiplicity(0, "*"), default_value=["new", "red"])
    box = Class(name="Box", attributes={tags, Property(name="label", type=StringType)})
    table = Table(name="BoxTable", title="Boxes", action_buttons=True, columns=[FieldColumn(label="Tags", field=tags)],
                  data_binding=DataBinding(name="box_binding", domain_concept=box))
    generator = ReactGenerator(model=DomainModel(name="Boxes", types={box}), gui_model=_gui(table),
                               output_dir=str(tmp_path))
    columns = {column["field"]: column for column in _table_charts(generator)[0]["formColumns"]}
    assert (columns["tags"]["type"], columns["tags"]["nullable"], columns["tags"]["defaultValue"]) \
        == ("list", False, "new, red")
    assert columns["label"]["type"] == "str"

    generator.generate()
    runtime = tmp_path / "src/components/runtime"
    assert "Array.isArray(value)" in (runtime / "humanize.ts").read_text(encoding="utf-8")
    assert "too_long: `choose at most ${ctx.max_length}`" in (runtime / "errorText.ts").read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", [StringType, IntegerType, FloatType, BooleanType, DateType, DateTimeType, TimeType,
                                  Enumeration("Kind", {EnumerationLiteral("News"), EnumerationLiteral("None")})],
                         ids=lambda kind: kind.name)
@pytest.mark.parametrize("default", [None, "", []], ids=["none", "empty text", "empty list"])
def test_several_values_without_a_default_start_empty(kind, default):
    """The fields opened with the text "None", which was refused, or stored as a tag."""
    values = Property(name="values", type=kind, multiplicity=Multiplicity(0, "*"))
    values.default_value = default
    box = Class(name="Box", attributes={values, Property(name="label", type=StringType)})
    binding = DataBinding(name="box_binding", domain_concept=box)
    types = {box} | ({kind} if isinstance(kind, Enumeration) else set())
    table = Table(name="BoxTable", title="Boxes", action_buttons=True, data_binding=binding,
                  columns=[FieldColumn(label="Values", field=values)])
    column = _form_columns(ReactGenerator(model=DomainModel(name="Boxes", types=types), gui_model=_gui(table)))["values"]
    assert column["type"] == "list" and column.get("defaultValue") is None

    field = InputField(name="values", description="", field_type=InputFieldType.Text,
                       data_binding=DataBinding(name="values_binding", domain_concept=box, data_field=values))
    form = Form(name="BoxForm", description="", inputFields={field})
    form.data_binding = binding
    generator = ReactGenerator(model=DomainModel(name="Boxes", types=types), gui_model=_gui(form))
    assert "default_value" not in generator._build_generation_context()["components_json"]


def test_values_left_alone_are_sent_back_as_stored(build_app, run_ts):
    """A stored value that holds a comma was split when somebody changed only another field."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    end = table.index("} else if (col.type === 'int'", table.index("// Process form values based on column types"))
    branch = table[table.rindex("if (col.type === 'list') {", 0, end):end]
    sent = run_ts("""
const col = { type: 'list', field: 'tags' };
const sent = (modalMode: string, editRowData: any, value: any) => {
  const processedValues: any = {};
  (() => { """ + branch + """ } })();
  return processedValues.tags;
};
const row = { tags: ['a, b', 'c'] };
console.log(JSON.stringify([
  sent('edit', row, 'a, b, c'), sent('edit', row, 'a, b, c, d'), sent('edit', { tags: [] }, ''),
  sent('edit', { tags: null }, 'x'), sent('add', row, 'a, b, c'),
]));
""")
    assert sent == [["a, b", "c"], ["a", "b", "c", "d"], [], ["x"], ["a", "b", "c"]]


@pytest.mark.parametrize("field", ["age", None])
def test_a_column_whose_field_is_not_an_attribute_has_no_bound(field):
    person = Class(name="Person", attributes={Property(name="age", type=IntegerType, min_value=0)})
    table = Table(name="PersonTable", title="People", action_buttons=True,
                  columns=[FieldColumn(label="Age", field=field)],
                  data_binding=DataBinding(name="person_binding", domain_concept=person))
    generator = ReactGenerator(model=DomainModel(name="People", types={person}), gui_model=_gui(table))

    [column] = _table_charts(generator)[0]["columns"]
    assert column["field"] == str(field) and "minValue" not in column and "maxValue" not in column


def test_the_dialog_sets_min_and_max_and_rejects_an_out_of_range_value(build_app):
    table = _flat(build_app(RANGE_CLASSES, RANGE_PAGES).file("components", "table", "TableComponent.tsx"))

    assert "minValue: toBound((col as any).minValue ?? (col as any).min_value)," in table
    assert "maxValue: toBound((col as any).maxValue ?? (col as any).max_value)," in table
    assert "min={col.type === 'int' || col.type === 'float' ? col.minValue : undefined}" in table
    assert "max={col.type === 'int' || col.type === 'float' ? col.maxValue : undefined}" in table
    assert "valueRangeError(col.label, formValues[col.field], col.minValue, col.maxValue)" in table
    assert "setValidationError(rangeErrors.join('. '));" in table


def test_the_range_check_accepts_the_bounds_and_names_the_field(build_app, run_ts):
    table = build_app(RANGE_CLASSES, RANGE_PAGES).file("components", "table", "TableComponent.tsx")
    start = table.index("// A bound of a value range as a number")
    helpers = table[start:table.index("// Helper to get value from nested path", start)]
    shown = run_ts(helpers + """
console.log(JSON.stringify([
  valueRangeError("Age", "0", 0, 130), valueRangeError("Age", "130", 0, 130), valueRangeError("Age", "", 0, 130),
  valueRangeError("Age", "-1", 0, 130), valueRangeError("Age", "131", 0, 130),
  valueRangeError("Score", "-2", -1.5, undefined), valueRangeError("Level", "10", undefined, 9),
  valueRangeError("Shoe", "5000", undefined, undefined), toBound(0), toBound(""), toBound("x"),
]));
""")
    assert shown == ["", "", "", "Age must be between 0 and 130", "Age must be between 0 and 130",
                     "Score must be at least -1.5", "Level must be at most 9", "", 0, None, None]


def test_a_double_click_on_save_sends_one_request(build_app, run_ts, ts_function):
    """Two clicks on "Add Order" posted the order twice: nothing stopped a submit while one was running."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    log = run_ts(
        "const log: string[] = []; const savingRef = { current: false };\n"
        "const setSaving = (saving: boolean) => log.push(`saving ${saving}`);\n"
        "const event: any = { preventDefault: () => log.push('prevented') };\n"
        + ts_function(table, "  const submitOnce = ").replace("React.FormEvent", "any")
        + "\nconst post = async () => { log.push('post'); await new Promise((done) => setTimeout(done, 5)); };\n"
        "await Promise.all([submitOnce(post)(event), submitOnce(post)(event)]);\n"
        "await submitOnce(async () => { throw new Error('refused'); })(event).catch(() => log.push('failed'));\n"
        "await submitOnce(post)(event);\n"
        "console.log(JSON.stringify(log));\n", name="snippet.mts")

    assert log == [
        "prevented", "saving true", "post", "prevented", "saving false",
        "prevented", "saving true", "saving false", "failed",
        "prevented", "saving true", "post", "saving false",
    ]
    flat = _flat(table)
    form = flat[flat.index("<form onSubmit={submitOnce("):flat.index("</form>")]
    # Adding and editing share the guarded handler, and the button shows the save is running.
    assert "await axios.post(url, processedValues);" in form and "await axios.put(fullUrl, processedValues);" in form
    assert 'type="submit" disabled={saving}' in form and "{saving ? 'Saving...' :" in form


DIALOG_STUBS = """
const log: string[] = []; let answer = true;
const setShowModal = (shown: boolean) => log.push(shown ? "open" : "closed");
const linkAttrValues = {}; let formValues: any = { name: "" };
const openedValuesRef = { current: JSON.stringify([formValues, linkAttrValues]) };
const stops = ["first", "middle", "close"].map((name) => ({ name, focus: () => log.push(`focus ${name}`) }));
const dialog: any = { querySelectorAll: () => stops, contains: (node: any) => stops.includes(node) };
const window = { confirm: (text: string) => { log.push(text); return answer; } };
const document: any = { activeElement: null };
const key = (name: string, shiftKey = false): any => ({ key: name, shiftKey, preventDefault: () => {} });
"""


def _dialog_log(run_ts, ts_function, app, script):
    table, hook = app.file("components", "table", "TableComponent.tsx"), app.file("components", "runtime", "useDialog.ts")
    controls = next(line for line in hook.splitlines() if line.startswith("const CONTROLS = "))
    keep_tab = hook[hook.index("const keepTabInside = "):]
    functions = ts_function(table, "  const closeAfterAsking = ") + "\n" + keep_tab[:keep_tab.index("\n};\n") + 4]
    unsaved = next(line for line in table.splitlines() if "const hasUnsavedChanges = " in line)
    return run_ts(f"{DIALOG_STUBS}\n{controls}\n{unsaved}\n{functions}\n{script}\nconsole.log(JSON.stringify(log));\n")


def test_closing_the_dialog_does_not_lose_what_was_entered(build_app, run_ts, ts_function):
    """Escape, or one click beside the dialog, closed it and dropped everything typed."""
    app = build_app(CLASSES, PAGES)
    table = app.file("components", "table", "TableComponent.tsx")
    log = _dialog_log(run_ts, ts_function, app, """
closeAfterAsking();
formValues = { name: "typed" };
answer = false; closeAfterAsking();
answer = true; closeAfterAsking();
""")

    assert log == ["closed", "Discard what you entered?", "Discard what you entered?", "closed"]
    flat = _flat(table)
    assert "const dialogRef = useDialog(showModal, closeAfterAsking);" in flat
    assert 'if (event.key === "Escape") onEscape();' in app.file("components", "runtime", "useDialog.ts")
    assert "onClick={() => { if (!hasUnsavedChanges()) { setShowModal(false); } }} style={{ position: \"fixed\"" in flat
    # A reopened dialog is reset before it is painted: until then it held the last record's values as unsaved.
    assert "useLayoutEffect(() => { if (showModal) { setValidationError(" in flat


def test_the_tab_key_stays_in_the_dialog(build_app, run_ts, ts_function):
    """Tab walked through the page the dialog covers before it reached the first field."""
    log = _dialog_log(run_ts, ts_function, build_app(CLASSES, PAGES), """
for (const [active, shift] of [[stops[2], false], [stops[0], true], [stops[1], false], [{}, false]] as any[]) {
  document.activeElement = active;
  keepTabInside(key("Tab", shift), dialog);
}
""")

    assert log == ["focus first", "focus close", "focus first"]


def test_the_dialog_and_its_errors_are_announced(build_app, run_ts, ts_function):
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    flat = _flat(table)

    assert 'role="dialog" aria-modal="true" aria-labelledby={`${id}-dialog-title`}' in flat
    assert "<h4 id={`${id}-dialog-title`}" in flat and '{validationError && ( <div role="alert"' in flat
    # Every control of a field that can be required or refused, the association class's included.
    assert flat.count("{...controlState(`modal-input-${col.field}`, col.required)}") == 2
    assert flat.count("{...controlState(`modal-input-${col.field}`, isAsked(col))}") == 1  # a link
    assert flat.count("{...controlState(linkInputId, linkField.required)}") == 2
    states = run_ts('const invalidFields = ["a"];\n' + ts_function(table, "  const controlState = ")
                    + '\nconsole.log(JSON.stringify([controlState("a", true), controlState("b", false)]));\n')
    assert states == [{"aria-required": True, "aria-invalid": True}, {}]


def test_a_required_checkbox_is_not_marked_as_one_to_tick(build_app):
    """"Insured *" read as "you have to tick this", while the dialog takes an unticked one as "no"."""
    flat = _flat(build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx"))
    checkbox = flat[flat.index("// For boolean fields, use checkbox"):]
    checkbox = checkbox[:checkbox.index("</label>")]

    assert "{col.label}" in checkbox and "col.required" not in checkbox


def test_a_float_with_a_precision_is_bound_by_what_its_column_holds():
    price = Property(name="price", type=FloatType, precision=5, scale=2, max_value=50)
    # The steps of a browser start at the minimum: from 0.005 on it would refuse 19.99
    discount = Property(name="discount", type=FloatType, precision=4, scale=2, min_value=0.005, max_value=19.99)
    whole = Property(name="whole", type=FloatType, precision=3)
    ratio = Property(name="ratio", type=FloatType)
    item = Class(name="Item", attributes={price, discount, whole, ratio})
    table = Table(name="ItemTable", title="Items", action_buttons=True,
                  columns=[FieldColumn(label="Price", field=price), FieldColumn(label="Discount", field=discount),
                           FieldColumn(label="Whole", field=whole),
                           FieldColumn(label="Ratio", field=ratio)],
                  data_binding=DataBinding(name="item_binding", domain_concept=item))
    generator = ReactGenerator(model=DomainModel(name="Shop", types={item}), gui_model=_gui(table))
    chart = _table_charts(generator)[0]

    for columns in ({column["field"]: column for column in chart["columns"]}, _form_columns(generator)):
        assert (columns["price"]["minValue"], columns["price"]["maxValue"], columns["price"]["step"]) == (
            -999.99, 50, "0.01")
        assert (columns["discount"]["minValue"], columns["discount"]["maxValue"]) == (0.01, 19.99)
        assert (columns["whole"]["minValue"], columns["whole"]["maxValue"], columns["whole"]["step"]) == (
            -999, 999, "1")
        assert not {"minValue", "maxValue", "step"} & columns["ratio"].keys()


def test_the_dialog_steps_by_the_scale_of_an_attribute_and_of_a_link(build_app):
    """Only a model with a precision changes the dialog."""
    link = [("fee", "float", {"precision": 6, "scale": 2}), ("bonus", "float")]
    for fields, step in ((link, "(linkField.step ?? 'any')"), ([("fee", "float")], "'any'")):
        app = build_app({"Author": [("name", "str")], "Book": [("title", "str")], "Contract": fields},
                        {"Authors": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Author"}}]},
                        [("writes", ("Author", "authors", "0..*"), ("Book", "books", "0..*"))], {"writes": "Contract"})
        dialog, page = app.file("components", "table", "TableComponent.tsx"), app.page("Authors")
        assert f"step={{linkField.type === 'float' ? {step} : undefined}}" in dialog
        # A browser counts the steps from the minimum, and without one from the value typed: it took 5.555
        assert ("min={linkField.minValue}" in dialog) == ("step?: string" in dialog) == (fields is link)
        assert ('"step": "0.01"' in page) == ('"minValue": -9999.99' in page) == (fields is link)


def test_an_edit_leaves_an_empty_yes_no_and_an_empty_choice_empty(build_app, run_ts):
    """Saving another field of the row stored "no" where nobody had answered, and the default of a choice."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    start = table.index("const value = formValues[col.field];\n                      if (")
    branch = table[start:table.index("\n                    }\n                  });", start)]
    sent = run_ts("""
const toValue = (type: string, text: string): any => Number(text);
const sent = (modalMode: string, type: string, nullable: boolean, value: any) => {
  const processedValues: any = {}, col = { type, nullable, field: "f" }, formValues: any = { f: value }, editRowData: any = {};
  (() => { """ + branch + """ })();
  return processedValues;
};
console.log(JSON.stringify([
  sent("edit", "bool", true, ""), sent("edit", "enum", true, ""), sent("edit", "bool", true, false),
  sent("edit", "bool", true, true), sent("edit", "bool", false, ""), sent("edit", "enum", false, ""),
  sent("add", "bool", true, ""), sent("add", "enum", true, ""), sent("edit", "int", true, ""),
]));
""")
    assert sent == [{"f": None}, {"f": None}, {"f": False}, {"f": True}, {"f": False}, {}, {"f": False}, {}, {"f": None}]
