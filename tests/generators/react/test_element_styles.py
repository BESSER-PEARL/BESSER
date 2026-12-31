"""What the Style panel sets on one element looks the same in the app as in the canvas.

The canvas puts an element's style in an ``#id`` rule. The app wrote it as an inline style, which beats
every phone and hover rule of the same element, and lost or changed several values on the way.
"""
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.generators.react import ReactGenerator
from besser.generators.react.element_styles import element_rule, id_selector
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import process_gui_diagram
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    gui_buml_to_json,
)

CLASSES = {"Order": [("reference", "str")]}


def _box(**style):
    return {"tagName": "div", "attributes": {"id": "box"}, "style": style,
            "components": [{"tagName": "p", "attributes": {"id": "inside"}, "content": "Text"}]}


def _declarations(design_css, element_id="box"):
    rule = design_css[design_css.index(f"#{element_id}{{") + len(element_id) + 2:]
    return dict(part.split(":", 1) for part in rule[:rule.index("}")].split(";"))


def _generate(gui_model, tmp_path):
    ReactGenerator(model=DomainModel(name="Domain", types={Class(name="Order")}), gui_model=gui_model,
                   output_dir=str(tmp_path)).generate()


def _generate_after_round_trip(gui_model, tmp_path):
    """Generate from the model exported as Python code, imported into the editor and read back."""
    code_path = tmp_path / "gui.py"
    gui_model_to_code(gui_model, str(code_path))
    editor_json = gui_buml_to_json(code_path.read_text(encoding="utf-8"))
    (tmp_path / "src" / "design.css").unlink()
    _generate(process_gui_diagram(editor_json, {}, None), tmp_path)


def test_a_phone_rule_of_an_element_wins_over_its_base_style(build_app, tmp_path):
    app = build_app(CLASSES, {"Home": [_box(**{"font-size": "48px"})]})
    app.gui_model.stylesheet = "@media (max-width: 480px){#box{font-size:24px}}\n"
    _generate(app.gui_model, tmp_path)

    css = app.file("design.css")
    assert css.index("#box{font-size:48px}") < css.index("@media (max-width: 480px)")
    assert "style={{" not in app.page("Home").split("<footer")[0]


# One value for properties of each group of the Style panel, among them all that were lost.
STYLES = {
    "float": "left", "text-align": "justify", "align-content": "space-between", "justify-items": "center",
    "background-attachment": "fixed", "perspective": "200px", "object-fit": "cover", "margin": "0",
    "position": "relative", "--ds-primary": "#0f766e",
    "color": "red !important", "column-count": "2",
}


@pytest.mark.parametrize("name, value", STYLES.items())
def test_a_style_reaches_the_app_and_survives_the_round_trip(build_app, tmp_path, name, value):
    app = build_app(CLASSES, {"Home": [_box(**{name: value})]})
    assert _declarations(app.file("design.css"))[name] == value

    _generate_after_round_trip(app.gui_model, tmp_path)
    assert _declarations(app.file("design.css"))[name] == value


@pytest.mark.parametrize("display", ["inline-flex", "inline-grid", "none", "block", "flex", "grid", "flex !important"])
def test_a_gap_does_not_change_the_display(build_app, tmp_path, display):
    """``display: none`` with a gap was shown, ``inline-flex`` took the full width."""
    app = build_app(CLASSES, {"Home": [_box(display=display, gap="8px")]})
    assert _declarations(app.file("design.css"))["display"] == display

    _generate_after_round_trip(app.gui_model, tmp_path)
    assert _declarations(app.file("design.css"))["display"] == display


def test_the_border_and_its_colour_both_reach_the_app(build_app):
    app = build_app(CLASSES, {"Home": [_box(**{"border-color": "red", "border": "1px solid", "border-radius": "9px"})]})
    css = app.file("design.css")
    assert _declarations(css) == {"border": "1px solid", "border-color": "red", "border-radius": "9px"}
    # The shorthand would reset the parts written before it
    assert css.index("border:1px solid") < css.index("border-color:red")


def test_a_rule_is_valid_for_any_id_and_value():
    assert id_selector("i1-2_a") == "#i1-2_a"
    assert id_selector("4a:b c") == "#\\34 a\\:b\\ c"
    assert element_rule("a", {"fontSize": 12, "lineHeight": 1.4, "--n": 2, "margin": 0}) == (
        "#a{font-size:12px;line-height:1.4;--n:2;margin:0}")
    # A value that is not closed would swallow the rules after it
    assert element_rule("a", {"color": "red", "width": "calc(1px", "background": "url('a;b.png')",
                              "border": "0} body{display:none"}) == "#a{color:red;background:url('a;b.png')}"


def test_a_method_button_with_a_class_of_the_design_has_no_look_of_its_own(build_app):
    """The button's blue inline style beat every class of the design."""
    app = build_app(CLASSES, {"Home": []})
    source = app.file("components", "MethodButton.tsx")
    assert "className={hasOwnClass ? className : `method-button ${className}`.trim()}" in source
    assert ".method-button {" in app.with_library().file("index.css")


def test_a_column_keeps_the_width_it_was_given(build_app):
    """A minimum width of 100% on a phone beat the width set for a phone, and pushed the columns of a flex row
    off the screen."""
    css = build_app(CLASSES, {"Home": []}).file("index.css")
    rule = css.split(".gjs-row > .gjs-cell {")[1].split("}")[0]
    assert "width" not in rule and "min-height" in rule
