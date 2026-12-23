"""The GUI model's stylesheet must reach the generated React app.

Measured on three AI designs: the app had 0 of the design's CSS rules, no
class used in a page had a rule, and data widgets dropped their class names.
"""
import os
import re

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import FieldColumn, Table
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
import besser.generators.react as react_package
from besser.generators.react import ReactGenerator

STYLESHEET = (
    ".app-btn{background:var(--ds-primary)}\n"
    ":root{--ds-primary:#15293d}\n"
    "@media (max-width:850px){.app-kpis{grid-template-columns:1fr}}\n"
)


def _generate(tmp_path, stylesheet):
    title = Property(name="title", type=StringType)
    book = Class(name="Book", attributes={title})
    domain = DomainModel(name="Library", types={book})
    table = Table(
        name="books",
        label="Books",
        columns=[FieldColumn(label="Title", field=title)],
        data_binding=DataBinding(domain_concept=book),
        css_classes=["app-table", "has-data-binding"],
    )
    screen = Screen(name="Books", description="Books", view_elements={table}, is_main_page=True)
    gui = GUIModel(name="LibraryGUI", package="", versionCode="1", versionName="1.0",
                   modules={Module(name="M", screens={screen})}, description="",
                   stylesheet=stylesheet)
    ReactGenerator(model=domain, gui_model=gui, output_dir=str(tmp_path)).generate()
    return os.path.join(str(tmp_path), "src")


def _read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


def test_the_stylesheet_is_written_and_imported(tmp_path):
    src = _generate(tmp_path, STYLESHEET)

    design_css = _read(src, "design.css")
    assert ".app-btn{" in design_css
    assert "--ds-primary" in design_css
    assert "@media (max-width:850px)" in design_css

    index = _read(src, "index.tsx")
    assert "import './design.css';" in index
    # After App so the design wins ties with component CSS pulled in by App.
    assert index.index("import App from './App';") < index.index("import './design.css';")


def test_no_stylesheet_means_no_design_css(tmp_path):
    src = _generate(tmp_path, "")

    assert not os.path.exists(os.path.join(src, "design.css"))
    assert "design.css" not in _read(src, "index.tsx")


def test_a_bound_table_keeps_its_class_names(tmp_path):
    src = _generate(tmp_path, STYLESHEET)

    page = _read(src, "pages", "Books.tsx")
    table_tag = page[page.index("<TableBlock"):]
    table_tag = table_tag[:table_tag.index("/>")]
    assert 'className="app-table has-data-binding"' in table_tag

    # ... and the runtime components forward it to the rendered root element.
    assert "className={className}" in _read(src, "components", "runtime", "TableBlock.tsx")
    table_component = _read(src, "components", "table", "TableComponent.tsx")
    assert "`table-wrapper bsr-runtime ${className}`" in table_component


def test_browser_defaults_the_reset_removes_are_restored_below_the_design(tmp_path):
    """Tailwind's reset takes the spacing of headings, paragraphs and lists and the look of links and
    controls away; the editor's canvas has them, so the design does not set them."""
    src = _generate(tmp_path, STYLESHEET)
    index_css = re.sub(r"\s+", " ", _read(src, "index.css"))

    # ``revert-layer`` rolls back to the browser's sheet but keeps width/height attributes.
    assert ("@layer base { .app-main :not(.bsr-runtime, .bsr-runtime *) "
            "{ all: revert-layer; box-sizing: border-box; }") in index_css
    # Pages render inside .app-main; the reset the block answers is imported first.
    assert '<main className="app-main">' in _read(src, "App.tsx")
    assert index_css.index('@import "tailwindcss";') < index_css.index("revert-layer")
    index = _read(src, "index.tsx")
    assert index.index("import './index.css';") < index.index("import './design.css';")


def test_the_restored_defaults_leave_runtime_components_alone(tmp_path):
    """Tables, charts, maps, the agent widget and method dialogs style their own
    headings and buttons and are written for Tailwind's reset."""
    src = _generate(tmp_path, STYLESHEET)

    for parts in (("table", "TableComponent.tsx"), ("charts", "BarChartComponent.tsx"),
                  ("charts", "LineChartComponent.tsx"), ("charts", "PieChartComponent.tsx"),
                  ("charts", "RadarChartComponent.tsx"), ("charts", "RadialBarChartComponent.tsx"),
                  ("MethodButton.tsx",)):
        assert "bsr-runtime" in _read(src, "components", *parts), parts
    # Emitted only when a page uses them
    components = os.path.join(os.path.dirname(react_package.__file__), "templates", "src", "components")
    for parts in (("runtime", "MapBlock.tsx"), ("AgentComponent.tsx.j2",)):
        assert "bsr-runtime" in _read(components, *parts), parts


def test_a_typeface_of_the_editor_ships_with_the_app_that_names_it(tmp_path):
    """The canvas serves Inter and Fraunces itself; an app without the files fell back to another font."""
    src = _generate(tmp_path, ":root{--ds-font-heading:'Fraunces',serif}\n")

    assert sorted(os.listdir(os.path.join(src, "fonts"))) == ["Fraunces-Variable.woff2", "OFL.txt"]
    index_css = _read(src, "index.css")
    assert "url('./fonts/Fraunces-Variable.woff2')" in index_css and "Inter-Variable" not in index_css


def test_no_font_files_without_a_design_that_names_them(tmp_path):
    src = _generate(tmp_path, ".Inter{color:red}\nh1{font-family:'Inter Tight',sans-serif}\n")

    assert not os.path.exists(os.path.join(src, "fonts"))
    assert "@font-face" not in _read(src, "index.css")


def test_dialog_buttons_and_inputs_follow_the_theme():
    """Save, Apply and Execute stayed blue in a green app, and text on the main colour stayed white on a light one."""
    source = os.path.join(os.path.dirname(react_package.__file__), "templates", "src")
    main_buttons = re.compile(r"background(?:-color)?: [^\n]*--ds-primary[^\n]*\n(?:(?!\n\s*[})]).)*?\bcolor: ([^\n]+)", re.S)
    for path, count in {
        "index.css.j2": 2,
        "components/MethodButton.tsx.j2": 1,
        "components/table/ColumnFilter.tsx.j2": 1,
        "components/table/TableComponent.tsx.j2": 2,
    }.items():
        with open(os.path.join(source, path), encoding="utf-8") as handle:
            text = handle.read()
        colors = main_buttons.findall(text)
        assert len(colors) >= count, path
        assert all("--ds-on-primary" in color for color in colors), path
        assert 'background: "#2563eb"' not in text, path
        # A dialog was a white sheet in a dark app. Only messages keep colours of their own: errors red, success green.
        fixed = set(re.findall(r'\b(?:background(?:Color)?|color): "(#\w+)"', text))
        assert fixed <= {"#fee2e2", "#991b1b", "#ef4444", "#10b981"}, path
    with open(os.path.join(source, "index.css.j2"), encoding="utf-8") as handle:
        text = handle.read()
        assert "accent-color: var(--ds-primary, auto);" in text
        assert "::-webkit-calendar-picker-indicator" in text
    with open(os.path.join(source, "components", "InputComponents.tsx"), encoding="utf-8") as handle:
        assert 'checked ? "var(--ds-primary' in handle.read()


def test_form_parts_and_the_chat_with_an_agent_follow_the_theme():
    """On a dark theme the chat was a white box, and labels and tags kept colours that cannot be read there."""
    source = os.path.join(os.path.dirname(react_package.__file__), "templates", "src", "components")
    fixed = r'\b(background(?:Color)?|color|border\w*): (?:[^",\n]*\? )?"(?:1px solid )?(#\w+)"'
    agent = _read(source, "AgentComponent.tsx.j2")
    assert re.findall(fixed, agent) == [("color", "#27ae60")]  # The light that says "connected"
    inputs = _read(source, "InputComponents.tsx")
    for part in ("TagsInput", "OTPInput", "DateRangeInput"):
        body = inputs.split(f"export function {part}(")[1].split("\nexport ")[0]
        assert re.findall(fixed, body) == [], part
    with open(os.path.join(os.path.dirname(react_package.__file__), "page_builder.py"), encoding="utf-8") as handle:
        assert '"#374151"' not in handle.read()


def test_a_dark_theme_sets_the_look_of_table_heads():
    """The head took the text colour as its background: nearly white on a dark theme."""
    source = os.path.join(os.path.dirname(react_package.__file__), "templates", "src", "components")
    styles = _read(source, "table", "TableComponent.css.j2")
    head = styles.split("\n.table-header {")[1].split("}")[0]
    assert "background-color: var(--ds-table-head, var(--ds-text, #1e293b));" in head
    assert "color: var(--ds-on-table-head, var(--ds-surface, #ffffff));" in head
