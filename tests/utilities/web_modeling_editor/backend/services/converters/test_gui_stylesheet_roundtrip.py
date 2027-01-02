"""The GUI design's stylesheet must survive GUI JSON -> B-UML -> JSON/code.

The editor saves an AI-authored design's own rules (``.app-*``), compound
``.ds-*`` rules and the ``:root`` design tokens with an EMPTY ``selectors``
list -- the selector lives in ``selectorsAdd`` -- and ``@media``/state rules
next to them. The processor used to keep only rules with a non-empty
``selectors`` list, flattened into per-element styles, so measured AI designs
with 139/207/150 rules reached the generated app with 0 CSS rules and none of
the 123 class names used in pages had a rule. Every rule not tied to one
element id now lives verbatim in ``GUIModel.stylesheet``.
"""

import os

from besser.BUML.metamodel.gui import GUIModel
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    _serialize_gui_model,
    gui_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors import (
    process_gui_diagram,
)

# Rule shapes copied from an editor-saved AI design.
DESIGN_STYLES = [
    {"selectors": [], "selectorsAdd": ".app-btn", "style": {"background": "var(--ds-primary)", "border-radius": "8px"}},
    {"selectors": [], "selectorsAdd": ":root", "style": {"--ds-primary": "#15293d", "--ds-radius": "14px"}},
    {"selectors": [], "selectorsAdd": ".app-kpis", "style": {"grid-template-columns": "repeat(2,1fr)"},
     "mediaText": "(max-width:850px)", "atRuleType": "media"},
    {"selectors": [], "selectorsAdd": ".app-card h2,.app-card h3", "style": {"margin": "0"}},
    {"selectors": ["ds-btn"], "style": {"padding": "8px 16px"}},
    {"selectors": [], "selectorsAdd": ".ds-btn:hover", "style": {"transform": "translateY(-1px)"}},
    {"selectors": ["ds-grid-2"], "style": {"grid-template-columns": "1fr"},
     "mediaText": "(max-width: 768px)", "atRuleType": "media"},
    {"selectors": ["#hero"], "style": {"color": "#ffffff"}},
]


def _gui_json(styles=None):
    return {
        "title": "Shop",
        "styles": DESIGN_STYLES if styles is None else styles,
        "pages": [{
            "id": "home",
            "name": "Home",
            "frames": [{"component": {"type": "wrapper", "components": [
                {"tagName": "div", "attributes": {"id": "hero"}, "classes": ["ds-btn", "app-btn"],
                 "components": [{"type": "textnode", "content": "Start"}]},
                {"tagName": "div", "attributes": {"id": "plain"}, "classes": [{"name": "ds-btn"}]},
            ]}}],
        }],
    }


def _elements(gui_model):
    screen = next(iter(next(iter(gui_model.modules)).screens))
    return {element.name: element for element in screen.view_elements}


def test_gui_model_stylesheet_defaults_to_empty():
    gui = GUIModel(name="G", package="", versionCode="1", versionName="1", modules=set(), description="")
    assert gui.stylesheet == ""
    gui.stylesheet = None
    assert gui.stylesheet == ""


def test_rules_with_empty_selectors_reach_the_stylesheet():
    stylesheet = process_gui_diagram(_gui_json(), {}, None).stylesheet

    assert ".app-btn{background:var(--ds-primary);border-radius:8px}" in stylesheet
    assert ":root{--ds-primary:#15293d;--ds-radius:14px}" in stylesheet
    assert "@media (max-width:850px){.app-kpis{grid-template-columns:repeat(2,1fr)}}" in stylesheet
    assert ".app-card h2,.app-card h3{margin:0}" in stylesheet
    assert ".ds-btn:hover{transform:translateY(-1px)}" in stylesheet


def test_media_rules_follow_the_rules_they_change():
    """GrapesJS stores a media rule where it was made, even before its base rule, but draws it last."""
    stylesheet = process_gui_diagram(_gui_json(), {}, None).stylesheet

    # A media rule used to overwrite the base rule of the same class.
    assert ".ds-btn{padding:8px 16px}" in stylesheet
    assert "@media (max-width: 768px){.ds-grid-2{grid-template-columns:1fr}}" in stylesheet
    order = [".app-btn{", ":root{", ".ds-btn{", ".ds-btn:hover{", "@media (max-width:850px)", "@media (max-width: 768px)"]
    positions = [stylesheet.index(marker) for marker in order]
    assert positions == sorted(positions)


def test_media_rules_are_sorted_by_width_as_in_the_canvas():
    def rule(media, color):
        return {"selectors": ["card"], "style": {"color": color}, "mediaText": media, "atRuleType": "media"}

    stylesheet = process_gui_diagram(_gui_json([
        rule("(max-width: 480px)", "red"), rule("(min-width: 1200px)", "gold"), rule("print", "black"),
        rule("(max-width: 992px)", "blue"), rule("(min-width: 600px)", "pink"),
        {"selectors": ["card"], "style": {"color": "green"}},
        {"selectors": ["card"], "style": {"opacity": "1"}, "atRuleType": "supports", "mediaText": "(display: grid)"},
    ]), {}, None).stylesheet

    order = ["green", "@supports", "black", "blue", "red", "pink", "gold"]
    assert [stylesheet.index(marker) for marker in order] == sorted(stylesheet.index(marker) for marker in order)


def test_rules_on_the_page_body_are_written_for_the_page_id():
    """The app's page element carries the page's id, not the id the body has in the editor."""
    gui_json = _gui_json([
        {"selectors": ["#ibody"], "style": {"background-color": "#0f172a"}},
        {"selectors": ["#ibody"], "style": {"padding": "0"}, "mediaText": "(max-width: 480px)", "atRuleType": "media"},
        {"selectors": [], "selectorsAdd": "#ibody > .card, #ibody2", "style": {"margin": "0"}},
    ])
    gui_json["pages"][0]["frames"][0]["component"]["attributes"] = {"id": "ibody"}
    gui_model = process_gui_diagram(gui_json, {}, None)

    assert "@media (max-width: 480px){#home{padding:0}}" in gui_model.stylesheet
    assert "#home > .card, #ibody2{margin:0}" in gui_model.stylesheet
    screen = next(iter(next(iter(gui_model.modules)).screens))
    assert screen.styling.color.background_color == "#0f172a"


def test_element_id_rules_stay_per_element():
    gui_model = process_gui_diagram(_gui_json(), {}, None)
    elements = _elements(gui_model)

    assert "#hero" not in gui_model.stylesheet
    assert elements["hero"].styling.color.text_color == "#ffffff"
    assert elements["hero"].css_classes == ["ds-btn", "app-btn"]
    # A class rule is not copied inline: an inline style would beat the
    # stylesheet's :hover / @media rules (and a second class on the element).
    assert elements["plain"].styling is None
    assert elements["plain"].css_classes == ["ds-btn"]


def _hero_gui(styles):
    return process_gui_diagram(_gui_json(styles), {}, None)


def test_compound_id_rule_does_not_restyle_the_element_permanently():
    styles = [
        {"selectors": ["#hero"], "style": {"color": "#123456"}},
        {"selectors": ["#hero", "active"], "style": {"color": "#ff0000"}},
    ]
    gui_model = _hero_gui(styles)
    assert _elements(gui_model)["hero"].styling.color.text_color == "#123456"
    assert "#hero.active{color:#ff0000}" in gui_model.stylesheet


def test_selectors_add_overlay_stays_in_the_stylesheet_only():
    styles = [
        {"selectors": ["#hero"], "style": {"color": "#123456"}},
        {"selectors": [], "selectorsAdd": "#hero", "style": {"color": "#00ff00 !important"}},
    ]
    gui_model = _hero_gui(styles)
    assert _elements(gui_model)["hero"].styling.color.text_color == "#123456"
    assert "#hero{color:#00ff00 !important}" in gui_model.stylesheet


def test_two_plain_id_rules_merge_per_property():
    styles = [
        {"selectors": ["#hero"], "style": {"color": "#111111", "background-color": "#abcdef"}},
        {"selectors": ["#hero"], "style": {"color": "#222222"}},
    ]
    hero = _elements(_hero_gui(styles))["hero"]
    assert hero.styling.color.text_color == "#222222"
    assert hero.styling.color.background_color == "#abcdef"


def test_selectors_add_overlay_round_trips_unchanged():
    styles = [{"selectors": [], "selectorsAdd": "#hero", "style": {"color": "#00ff00 !important"}}]
    gui_model = _hero_gui(styles)
    again = process_gui_diagram(_serialize_gui_model(gui_model), {}, None)
    assert again.stylesheet == gui_model.stylesheet
    assert "#00ff00 !important" in again.stylesheet


def test_personalization_overlays_preserve_element_styles_and_media_rules():
    styles = [
        {"selectors": ["#hero"], "style": {"color": "#123456", "font-size": "18px"}},
        {"selectors": [], "selectorsAdd": "#hero", "style": {"font-size": "22px"}},
        {"selectors": ["#hero"], "style": {"color": "#ffffff"},
         "mediaText": "(max-width: 600px)", "atRuleType": "media"},
    ]
    gui_model = process_gui_diagram(_gui_json(styles), {}, None)
    hero = _elements(gui_model)["hero"]
    assert hero.styling.color.text_color == "#123456"
    assert "@media (max-width: 600px){#hero{color:#ffffff}}" in gui_model.stylesheet


def test_id_only_gui_has_no_stylesheet():
    """A Basic CRUD GUI (id rules only) is unchanged: no stylesheet."""
    assert process_gui_diagram(_gui_json([DESIGN_STYLES[-1]]), {}, None).stylesheet == ""


def test_stylesheet_survives_buml_to_json():
    gui_model = process_gui_diagram(_gui_json(), {}, None)

    editor_json = _serialize_gui_model(gui_model)
    styles = editor_json["styles"]

    # Plain class selectors go back as GrapesJS selectors, the rest as selectorsAdd.
    assert {"selectors": ["ds-btn"], "style": {"padding": "8px 16px"}} in styles
    assert any(rule.get("selectorsAdd") == ":root" for rule in styles)
    assert any(rule.get("mediaText") == "(max-width:850px)" and rule.get("atRuleType") == "media"
               for rule in styles)
    assert process_gui_diagram(editor_json, {}, None).stylesheet == gui_model.stylesheet


def test_stylesheet_survives_the_buml_code_builder(tmp_path):
    gui_model = process_gui_diagram(_gui_json(), {}, None)
    # Characters that need escaping in the exported Python source.
    gui_model.stylesheet = '.md\\:flex::after{content:"*"}\n' + gui_model.stylesheet

    code_path = os.path.join(str(tmp_path), "gui.py")
    gui_model_to_code(gui_model, code_path)
    with open(code_path, encoding="utf-8") as f:
        code = f.read()
    assert "stylesheet=(" in code

    editor_json = gui_buml_to_json(code)
    assert process_gui_diagram(editor_json, {}, None).stylesheet == gui_model.stylesheet


def test_builder_omits_an_empty_stylesheet(tmp_path):
    gui_model = process_gui_diagram(_gui_json([DESIGN_STYLES[-1]]), {}, None)
    code_path = os.path.join(str(tmp_path), "gui.py")
    gui_model_to_code(gui_model, code_path)
    with open(code_path, encoding="utf-8") as f:
        assert "stylesheet" not in f.read()
