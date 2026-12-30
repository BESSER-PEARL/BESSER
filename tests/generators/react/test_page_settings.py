"""What somebody sets on a page, or in the model behind it, is what the generated page does."""
import datetime
import json
import os

import pytest

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import FieldColumn, Table
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import (
    Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, Property, StringType, TimeDeltaType,
)
from besser.generators.react.element_styles import over_inline_styles
from besser.generators.web_app import WebAppGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json, jsx_tag

BOOK = {"Library": [("name", "str")],
        "Book": [("title", "str"), ("active", "bool", {"defaultValue": "True"}), ("lent", "bool"),
                 ("topics", "str", {"isOptional": True})]}


def _input(kind, field, **attributes):
    return {"type": f"gui-input-{kind.lower()}", "attributes": {
        "id": f"f-{field}", "data-gui-type": kind, "data-field-name": field, "data-label": field,
        **{f"data-{name}": value for name, value in attributes.items()}}}


def _form(*inputs):
    return {"type": "gui-form", "tagName": "form", "components": list(inputs),
            "attributes": {"id": "form", "data-gui-type": "Form", "data-source": "cls-Book"}}


def test_the_details_of_a_record_show_a_related_record_without_a_role_name(build_app):
    """The editor names such an end by its class ("Library"); it was left out."""
    app = build_app(BOOK, {"Book": {"record_class": "cls-Book", "components": [
        {"type": "record-details", "attributes": {"id": "details", "data-source": "cls-Book",
                                                  "fields": json.dumps([{"field": "title"}, {"field": "Library"}])}}]}},
                    associations=[("keeps", ("Book", "", "0..*"), ("Library", "", "0..1"))])

    details = jsx_tag(app.page("Book"), "RecordDetails")
    assert '"title"' in details and '"library"' in details


@pytest.mark.parametrize("kind", ["Checkbox", "Toggle"])
def test_a_yes_no_field_starts_from_the_default_of_the_class(build_app, kind):
    """The editor stores "false" for a box nobody touched: a new record said No where the class says Yes."""
    page = build_app(BOOK, {"Forms": [_form(_input(kind, "active", **{"default-checked": "false"}),
                                            _input(kind, "lent", **{"default-checked": "false"}))]}).page("Forms")

    active, lent = (next(line for line in page.splitlines() if f' name="{name}"' in line) for name in ("active", "lent"))
    assert "defaultChecked={true}" in active and "defaultChecked={true}" not in lent


def test_a_required_checkbox_group_needs_a_tick(build_app):
    def page(required):
        return build_app(BOOK, {"Forms": [_form(_input("CheckboxGroup", "topics", options="Art,Music", required=required))]})

    app = page("true")
    assert '<RequiredGroup id="topics"' in app.page("Forms") and "</RequiredGroup>" in app.page("Forms")
    source = app.file("components", "InputComponents.tsx")
    assert '<SubmittedValue value={ticked} required />' in source[source.index("export function RequiredGroup"):]
    assert "RequiredGroup" not in page("false").page("Forms")


def test_a_typed_column_heading_stays_as_typed(build_app, run_ts):
    app = build_app(BOOK, {"Books": [{"type": "table", "attributes": {"id": "books", "data-source": "cls-Book"}}]})
    table, names = app.file("components", "table", "TableComponent.tsx"), app.file("components", "runtime", "humanize.ts")
    begin = table.index("          label: col.column_type")
    label = table[begin:table.index("humanize(col.label || col.field),", begin) + len("humanize(col.label || col.field),")]
    columns = [{"field": "mail", "label": "E-mail"}, {"field": "power", "label": "kWh"},
               {"field": "due_date", "label": "due_date"}, {"field": "due_date"},
               {"field": "library", "path": "library", "entity": "Library", "label": "Library", "column_type": "lookup"},
               {"field": "x", "label": "iPhone 2024-2025", "column_type": "expression"}]

    assert run_ts(f"{names}\nconst labels = ({json.dumps(columns)} as any[]).map((col) => ({{\n{label}\n}}).label);\n"
                  "console.log(JSON.stringify(labels));") \
        == ["E-mail", "kWh", "Due date", "Due date", "Library", "iPhone 2024-2025"]


def test_has_no_value_finds_the_records_without_one(build_app, run_ts, ts_modules):
    """The editor writes the condition as ``due = ''``; the API answers null."""
    source = ts_modules(build_app(BOOK, {"Home": []}), "components/runtime/bindingData.ts")
    rows = [{"id": 1, "due": None}, {"id": 2, "due": "2026-01-02"}, {"id": 3, "due": ""}, {"id": 4, "due": 0}]
    script = "const API_BASE_URL = \"\"; const apiUrl = (path: string, query?: any) => path;\n" + source + f"""
const found = (text: string) => applyFilter({json.dumps(rows)}, parseFilterExpression(text)).map((row: any) => row.id);
console.log(JSON.stringify([found("due = ''"), found("due != ''")]));"""
    assert run_ts(script) == [[1, 3], [2, 4]]


def test_phone_settings_win_over_an_inline_style(tmp_path):
    """Charts, cards, tables, maps and chats get their base style inline, which no plain rule beats."""
    phone = {"mediaText": "(max-width: 480px)", "atRuleType": "media"}
    classes, blocks = class_diagram(BOOK), {
        "chart": "line-chart", "card": "metric-card", "table": "table", "map": "map", "chat": "agent-component", "box": "text"}
    gui = gui_json({"Home": [{"type": kind, "attributes": {"id": f"my-{name}", "data-source": "cls-Book"}}
                             for name, kind in blocks.items()]})
    gui["styles"] = [style for name in blocks for style in (
        {"selectors": [f"#my-{name}"], "style": {"width": "90%"}},
        {"selectors": [f"#my-{name}"], "style": {"width": "200px", "min-height": "90px"}, **phone})]
    domain = process_class_diagram({"title": "Domain", "model": classes})
    WebAppGenerator(domain, process_gui_diagram(gui, classes, domain), output_dir=str(tmp_path)).generate()
    css = (tmp_path / "frontend" / "src" / "design.css").read_text(encoding="utf-8")

    for name in ("chart", "card", "table", "chat"):
        assert f"#my-{name}{{width:200px !important;min-height:90px !important}}" in css
    assert "#my-map > .map-box{width:200px !important;min-height:90px !important}" in css
    assert "#my-box{width:200px;min-height:90px}" in css
    assert 'className="map-box"' in (tmp_path / "frontend/src/components/runtime/MapBlock.tsx").read_text(encoding="utf-8")


def test_the_legend_of_a_map_has_the_typed_layer_name(build_app):
    page = build_app({"Zone": [("shape", "str"), ("score", "float")]}, {"Map": [{"type": "map", "attributes": {
        "id": "map", "map-layers": json.dumps([{"name": "Población (2024)", "type": "choropleth", "dataSource": "cls-Zone",
                                                "geojsonField": "shape", "valueField": "score"}])}}]}).page("Map")

    assert '"name": "Población (2024)"' in page


@pytest.mark.parametrize("css, expected", [
    ("#c, .a:is(.b, .c){color:red}", ".a:is(.b, .c){color:red}#c{color:red !important}"),
    ("@media (max-width:9px){\n#c:hover{background:url(data:a;b,c);top:0 !important}}",
     "@media (max-width:9px){\n#c:hover{background:url(data:a;b,c) !important;top:0 !important}}"),
    ("@import url(\"a;b\");\n/* #m{x} */ #m{display:none;height:1px}",
     "@import url(\"a;b\");\n/* #m{x} */ #m{display:none}#m > .map-box{height:1px !important}"),
    ("#\\31 a{color:red}", "#\\31 a{color:red}"),
    ("#c .x{color:red}\n#c::before{color:red}#cc{color:red}\n.y{}", "#c .x{color:red}\n#c::before{color:red}#cc{color:red}\n.y{}"),
])
def test_only_the_rules_of_a_component_itself_are_strengthened(css, expected):
    assert over_inline_styles(css, {"c": "", "m": " > .map-box"}) == expected


def _dates_and_choices():
    red, blue = EnumerationLiteral("red"), EnumerationLiteral("blue")
    title = Property("title", StringType)
    event = Class("Event", {
        title, Property("day", DateType, default_value=datetime.date(2026, 1, 2)),
        Property("at", DateTimeType, default_value=datetime.datetime(2026, 1, 2, 3, 4)),
        Property("takes", TimeDeltaType, default_value=datetime.timedelta(hours=1)),
        Property("color", Enumeration("Color", {red, blue}), default_value=blue)})
    return event, title


def _app(folder, event, elements=(), agents=None):
    screen = Screen(name="Home", description="Home", view_elements=set(elements), is_main_page=True)
    gui = GUIModel(name="G", package="", versionCode="1", versionName="1", description="",
                   modules={Module(name="M", screens={screen})})
    types = {event} | {attribute.type for attribute in event.attributes if isinstance(attribute.type, Enumeration)}
    WebAppGenerator(DomainModel("Events", types), gui, output_dir=str(folder), agent_models=agents).generate()
    return folder


def test_a_table_takes_defaults_that_are_python_values(tmp_path):
    """A model written in Python holds a date, not its text: generating its table was a TypeError."""
    event, title = _dates_and_choices()
    table = Table(name="events", action_buttons=True, data_binding=DataBinding(name="b", domain_concept=event),
                  columns=[FieldColumn(label="Title", field=title)])
    app = _app(tmp_path, event, [table])

    page = (app / "frontend" / "src" / "pages" / "Home.tsx").read_text(encoding="utf-8")
    for default in ("2026-01-02", "2026-01-02 03:04:00", "1:00:00", "blue"):
        assert f'"defaultValue": "{default}"' in page
    assert "default=Color.blue" in (app / "backend" / "sql_alchemy.py").read_text(encoding="utf-8")


def test_each_agent_folder_keeps_local_files_out_of_its_image(tmp_path):
    """Two agents whose names differ in capitals only have two folders; the second had no .dockerignore."""
    agents = [Agent("Helper"), Agent("helper")]
    for agent in agents:
        agent.new_state("initial", initial=True)
    folder = _app(tmp_path, Class("Event", {Property("title", StringType)}), agents=agents) / "agents"

    assert sorted(os.listdir(folder)) == ["helper", "helper_2"]
    assert all((folder / name / ".dockerignore").is_file() for name in os.listdir(folder))


def test_a_yes_no_parameter_is_what_its_box_shows(build_app, run_ts):
    """The text "False" was shown as ticked, and a box nobody touched sent nothing."""
    button = build_app(BOOK, {"Books": []}).file("components", "MethodButton.tsx")
    begin = button.index("    const defaults: Record<string, any> = {};")
    defaults = button[begin:button.index("\n    });\n", begin) + 8]
    parameters = [{"name": "a", "type": "bool", "default": "False"}, {"name": "b", "type": "bool"},
                  {"name": "c", "type": "bool", "default": "True"}, {"name": "d", "type": "bool", "default": True},
                  {"name": "e", "type": "int", "default": 2}, {"name": "f", "type": "str"}]

    assert run_ts(f"const parameters: any[] = {json.dumps(parameters)};\n{defaults}\nconsole.log(JSON.stringify(defaults));") \
        == {"a": False, "b": False, "c": True, "d": True, "e": 2}


def test_a_duration_parameter_is_typed(build_app, run_ts):
    """It was taken for a class of the model, whose records could not be loaded."""
    button = build_app(BOOK, {"Books": []}).file("components", "MethodButton.tsx")
    known = button[button.index("  const primitiveTypes = new Set(["):]
    assert '"timedelta"' in known[:known.index("]);")]
    steps = button[button.index("const NUMBER_STEPS"):button.index("export const MethodButton")]
    field = button[button.index("    const inputType = "):button.index("    return (\n      <input\n        id={fieldId}\n        type={inputType}")]

    assert run_ts(f'{steps}const field = (text: string) => {{\nconst type = "timedelta";\n{field}\nreturn typed(text) ?? null;\n}};\n'
                  'console.log(JSON.stringify([field("1:30:00"), field("90"), field(""), field("1 day, 0:00:00")]));') \
        == ["1:30:00", 90, None, "1 day, 0:00:00"]


def test_every_kind_of_chat_reply_is_shown(build_app, run_ts):
    """A reply that is no text (an answer from documents, a place, speech) emptied the whole page."""
    source = build_app(BOOK, {"Help": [{"type": "agent-component", "attributes": {"id": "agent"}}]}) \
        .file("components", "AgentComponent.tsx")
    reader = source[source.index("interface Reply {"):source.index("// Why a chat has no agent")]
    samples = {"sample_rate": 16000, "dtype": "int16", "shape": [2, 2]}
    replies = {
        "text": ["agent_reply_str", "Hello\nthere"], "number": ["agent_reply_str", 42],
        "rag": ["agent_reply_rag", {"question": "q", "answer": "Paris", "docs": []}],
        "place": ["agent_reply_location", {"latitude": 49.6, "longitude": 6.1}],
        "options": ["agent_reply_options", json.dumps({"0": "Yes", "1": "No", "label": "Sure?"})],
        "no options": ["agent_reply_options", "not json"],
        "image": ["agent_reply_image", "aGk="],
        "file": ["agent_reply_file", {"name": "a.txt", "type": "text/plain", "base64": "aGk="}],
        "speech": ["agent_reply_audio", {"audio_data_base64": "AQACAAMABAA=", "metadata": samples}],
        "bad speech": ["agent_reply_audio", {"audio_data_base64": "%", "metadata": None}],
        "progress": ["agent_reply_reasoning_step", {"summary": "thinking"}],
        "unknown": ["agent_reply_new", {"some": ["thing"]}],
    }
    shown = run_ts(f"""{reader}
console.warn = () => {{}};
const files: Blob[] = [];
URL.createObjectURL = (file: any) => {{ files.push(file); return "blob:1"; }};
const shown = Object.fromEntries(Object.entries({json.dumps(replies)} as any).map(([kind, [action, message]]: any) => [kind, readReply(action, message)]));
files[0].arrayBuffer().then((sound) => {{
  const view = new DataView(sound);
  const wav = [view.byteLength, view.getUint32(4, true), view.getUint32(24, true), view.getUint32(40, true), view.getInt16(44, true), view.getInt16(46, true)];
  console.log(JSON.stringify({{ ...shown, wav }}));
}});""")

    # Header of 44 bytes, then the two samples of the first channel
    assert shown.pop("wav") == [48, 40, 16000, 4, 1, 2]
    place = shown.pop("place")
    assert place["text"] == "49.6, 6.1" and place["href"].startswith("https://www.openstreetmap.org/?mlat=49.6&mlon=6.1")
    assert shown == {
        "text": {"text": "Hello\nthere"}, "number": {"text": "42"}, "rag": {"text": "Paris"},
        "options": {"text": "Sure?", "options": ["Yes", "No"]}, "no options": {"text": "not json"},
        "image": {"image": "data:image/jpeg;base64,aGk="},
        "file": {"text": "a.txt", "file": "a.txt", "href": "data:text/plain;base64,aGk="},
        "speech": {"audio": "blob:1"}, "bad speech": {"text": "This spoken reply cannot be played here."},
        "progress": None, "unknown": {"text": '{"some":["thing"]}'},
    }
