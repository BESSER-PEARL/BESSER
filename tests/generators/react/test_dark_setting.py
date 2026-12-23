"""A generated app follows the device's dark setting; the colours of the design win and in the light nothing changes."""
import json
import os
import re

import pytest

from besser.generators.react import ReactGenerator

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}
PAGES = {"Books": [
    {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book", "action-buttons": "true"}},
    {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Helper"}},
    {"type": "bar-chart", "attributes": {"id": "bar"}},
    {"type": "metric-card", "attributes": {"id": "card", "data-source": "cls-Book"}},
]}
READABLE = 4.5  # WCAG AA for text


@pytest.fixture
def app(build_app):
    return build_app(CLASSES, PAGES)


def _roles(css, start):
    rule = css[css.index(start):]
    return dict(re.findall(r"(--bsr-[\w-]+): ([^;]+);", rule[:rule.index("}")]))


def _dark(app):
    css = app.file("index.css")
    return css[css.index("@media (prefers-color-scheme: dark)"):]


def _sources(app):
    for folder, _, files in os.walk(app.src):
        for name in files:
            if name.endswith((".tsx", ".ts", ".css")):
                yield os.path.join(folder, name)[len(app.src) + 1:]


def test_the_dark_colours_are_readable(app, contrast):
    dark = _roles(_dark(app), ":root")

    for text in ("text", "muted", "accent", "danger", "ok", "warn"):
        for background in ("page", "surface", "raised"):
            assert contrast(dark[f"--bsr-{text}"], dark[f"--bsr-{background}"]) >= READABLE, (text, background)
    assert contrast(dark["--bsr-text"], dark["--bsr-selected"]) >= READABLE
    assert contrast(dark["--bsr-muted"], dark["--bsr-selected"]) >= READABLE
    assert contrast("#ffffff", dark["--bsr-primary"]) >= READABLE
    for note in ("danger", "ok", "warn"):
        assert contrast(dark[f"--bsr-{note}"], dark[f"--bsr-{note}-surface"]) >= READABLE, note
    assert contrast(dark["--bsr-accent"], dark["--bsr-info-surface"]) >= READABLE


def test_only_the_dark_sets_a_colour(app):
    """In the light a component shows the colour it names itself, so nothing changes there."""
    css = app.file("index.css")
    colours = _roles(_dark(app), ":root")
    sizes = {"--bsr-tap", "--bsr-control-text", "--bsr-form-columns", "--bsr-option-padding",
             "--bsr-dialog-padding", "--bsr-table-padding"}
    assert not set(colours) & set(re.findall(r"(--bsr-[\w-]+):", css[:css.index("@media (prefers-color-scheme: dark)")]))

    used = {}
    for path in _sources(app):
        for role, after in re.findall(r"var\((--bsr-[\w-]+)(.)", app.file(*path.split(os.sep))):
            used.setdefault(role, set()).add(path)
            assert after == ",", f"{path}: var({role}) names no light colour"
    assert set(used) - sizes == set(colours)


def test_a_part_that_stays_light_loses_every_dark_colour(app, contrast):
    dark = _dark(app)

    kept = _roles(dark, "[data-surface] {")
    assert set(kept) == set(_roles(dark, ":root"))
    # A colour that is faint in the light ("Connecting..." of the chat was 2.01:1) is a darker one there.
    readable = {role for role, colour in kept.items() if colour != "initial"}
    assert readable == {f"--bsr-{role}" for role in ("muted", "accent", "primary", "danger", "ok", "warn")}
    for role in readable:
        backgrounds = ("#ffffff",) if role == "--bsr-primary" else ("#ffffff", "#f5f5f5", "#e9ecef")
        for background in backgrounds:
            assert contrast(kept[role], background) >= READABLE, (role, background)


def test_only_what_no_design_can_colour_is_forced(app):
    """A forced colour beats the design: only a colour field's frame, the chart library's own colours, a lightened text
    and the white under a picture are."""
    css = re.sub(r"/\*.*?\*/", "", app.file("index.css"), flags=re.S)
    forced = re.findall(r"([^{}]+)\{[^{}]*!important", css)

    assert [selector.strip() for selector in forced] == [
        'input[type="color"][style*="rgb(203, 213, 225)"]', ".recharts-default-tooltip",
        ".recharts-tooltip-item, .recharts-legend-item-text", "[data-lightened]", "[data-paper]"]


def test_the_components_write_no_light_background_of_their_own(app, contrast):
    """A white panel left in a component is a bright box on a dark page."""
    for path in _sources(app):
        if not path.startswith("components"):
            continue
        source = re.sub(r"\{/\*.*?\*/\}", "", app.file(*path.split(os.sep)), flags=re.S)
        for colour in re.findall(r"background(?:Color)?: [\"'](#[0-9a-fA-F]{6})\b", source):
            assert contrast(colour, "#000000") < READABLE, (path, colour)


DEFAULT_SCREEN = (
    "*{box-sizing:border-box}\n"
    ".screen-content{padding-top:40px;background-color:rgb(245, 245, 245)}\n"
    ".screen-title{color:%s;font-size:32px}\n"
    ".screen-intro{color:rgb(102, 102, 102)}\n"
    ".mine{color:rgb(51, 51, 51);background-color:rgb(245, 245, 245)}\n"
)


def _design_css(build_app, tmp_path, stylesheet):
    gui_model = build_app(CLASSES, PAGES).gui_model
    gui_model.stylesheet = stylesheet
    from besser.BUML.metamodel.structural import DomainModel
    ReactGenerator(model=DomainModel(name="Shop"), gui_model=gui_model, output_dir=str(tmp_path / "styled")).generate()
    css = (tmp_path / "styled" / "src" / "design.css").read_text(encoding="utf-8")
    return css[css.index("*{box-sizing"):]


def test_the_editors_default_screens_go_dark(build_app, tmp_path):
    css = _design_css(build_app, tmp_path, DEFAULT_SCREEN % "rgb(51, 51, 51)")

    assert ".screen-content{padding-top:40px;background-color:var(--bsr-page, rgb(245, 245, 245))}" in css
    assert ".screen-title{color:var(--bsr-text, rgb(51, 51, 51));font-size:32px}" in css
    assert ".screen-intro{color:var(--bsr-muted, rgb(102, 102, 102))}" in css


def test_a_colour_the_user_chose_stays(build_app, tmp_path):
    css = _design_css(build_app, tmp_path, DEFAULT_SCREEN % "rgb(194, 65, 12)")

    assert ".screen-title{color:rgb(194, 65, 12);font-size:32px}" in css
    assert ".mine{color:rgb(51, 51, 51);background-color:rgb(245, 245, 245)}" in css


# The design system the editor adds to a project that has none, as its CSS parser writes it (designSystem.ts) ...
EDITOR_BLOCKS = (
    "*{box-sizing:border-box}\n"
    ":root{--ds-primary:#2563eb;--ds-surface:#ffffff;--ds-background:#f8fafc;--ds-text:#0f172a;--ds-muted:#64748b;"
    "--ds-border:#e2e8f0;--ds-radius:8px;--ds-secondary:#475569;--ds-accent:#0ea5e9}\n"
    ".ds-page{background-color:rgb(248, 250, 252);color:rgb(15, 23, 42)}\n"
    ".ds-heading{font-size:1.875rem;color:rgb(15, 23, 42)}\n"
    ".ds-hero{background:linear-gradient(135deg, rgb(37, 99, 235) 0%, rgb(14, 165, 233) 100%);color:rgb(255, 255, 255)}\n"
    ".ds-hero .ds-heading{color:rgb(255, 255, 255)}\n"
    ".ds-card{background-color:rgb(255, 255, 255);border-top-color:rgb(226, 232, 240)}\n"
    "@media (max-width: 768px){.ds-grid-2{grid-template-columns:1fr}.ds-table th{background-color:rgb(248, 250, 252)}}\n"
    ".ds-kpi-label{color:rgb(100, 116, 139)}\n"
    ".ds-btn-primary{background-color:rgb(37, 99, 235);color:rgb(255, 255, 255)}\n"
)


def test_the_editors_blocks_go_dark(build_app, tmp_path):
    """One heading block turned the whole page white, and the form block was a white card on a dark page."""
    css = _design_css(build_app, tmp_path, EDITOR_BLOCKS)

    assert (".ds-page{background-color:var(--bsr-page, rgb(248, 250, 252));color:var(--bsr-text, rgb(15, 23, 42))}") in css
    assert ".ds-heading{font-size:1.875rem;color:var(--bsr-text, rgb(15, 23, 42))}" in css
    assert (".ds-card{background-color:var(--bsr-surface, rgb(255, 255, 255));"
            "border-top-color:var(--bsr-border, rgb(226, 232, 240))}") in css
    assert ".ds-table th{background-color:var(--bsr-raised, rgb(248, 250, 252))}}" in css
    assert ".ds-kpi-label{color:var(--bsr-muted, rgb(100, 116, 139))}" in css
    # Its own colours stay where the text on them reads.
    assert ".ds-hero .ds-heading{color:rgb(255, 255, 255)}" in css
    assert ".ds-btn-primary{background-color:rgb(37, 99, 235);color:rgb(255, 255, 255)}" in css
    assert ".ds-btn-primary" not in " ".join(re.findall(r"prefers-color-scheme: dark\)\{([^{]*)", css))
    # An inline var(--ds-border) follows too, also on a part that keeps the light look.
    assert ":root, [data-surface]{--ds-primary:#2563eb;--ds-surface:var(--bsr-surface, #ffffff);" in css
    assert "--ds-radius:8px;" in css


DARK_RULE = r"@media \(prefers-color-scheme: dark\)\{%s\{([^}]*)\}\}"


def test_the_text_of_the_hero_and_call_to_action_blocks_reads_in_the_dark(build_app, tmp_path, contrast):
    """Both are a .ds-hero: white text on a gradient from the main colour to the accent, where it read at 2.77:1."""
    css = _design_css(build_app, tmp_path, EDITOR_BLOCKS)

    # In the light, and as the rule a user's own one wins over, it is as the editor wrote it.
    assert (".ds-hero{background:linear-gradient(135deg, rgb(37, 99, 235) 0%, rgb(14, 165, 233) 100%);"
            "color:rgb(255, 255, 255)}@media (prefers-color-scheme: dark){.ds-hero{") in css
    background = re.search(DARK_RULE % r"\.ds-hero", css).group(1)
    stops = re.findall(r"rgb\([^)]*\)", background)
    assert background == f"background:linear-gradient(135deg, {stops[0]} 0%, {stops[1]} 100%)"
    assert stops[0] == "rgb(37, 99, 235)"  # dark enough already
    assert READABLE <= contrast("#ffffff", _numbers(stops[1])) < 5  # and no darker than it needs


@pytest.mark.parametrize("primary, accent, text", [
    ("#6d28d9", "#ec4899", "#fff"),  # a theme of the modeling agent, in hex and in one shorthand for hero and button
    ("#facc15", "#92400e", "#0f172a"),  # dark text on a light main colour: the accent gets lighter
])
def test_the_hero_of_a_generated_theme_reads_in_the_dark(build_app, tmp_path, contrast, primary, accent, text):
    css = _design_css(build_app, tmp_path, (
        f"*{{box-sizing:border-box}}\n:root{{--ds-primary:{primary};--ds-accent:{accent}}}\n"
        f".ds-hero{{background:linear-gradient(135deg, {primary} 0%, {accent} 100%);color:{text}}}\n"
        f".ds-btn-primary{{background:{accent};color:{text}}}\n"))

    for selector in (r"\.ds-hero", r"\.ds-btn-primary"):
        for stop in re.findall(r"rgb\([^)]*\)", re.search(DARK_RULE % selector, css).group(1)):
            assert contrast("#ffffff" if text == "#fff" else text, _numbers(stop)) >= READABLE, (selector, stop)


def test_a_hero_the_user_coloured_stays(build_app, tmp_path):
    recoloured = EDITOR_BLOCKS.replace("rgb(37, 99, 235) 0%, rgb(14, 165, 233) 100%", "rgb(250, 204, 21) 0%, rgb(251, 146, 60) 100%")
    css = _design_css(build_app, tmp_path, recoloured)

    assert "rgb(250, 204, 21) 0%, rgb(251, 146, 60) 100%" in css
    assert "prefers-color-scheme" not in css


def test_a_generated_theme_goes_dark_by_its_own_colours(build_app, tmp_path):
    """... and as the modeling agent writes a theme: other colours, in hex and in shorthands."""
    css = _design_css(build_app, tmp_path, (
        "*{box-sizing:border-box}\n:root{--ds-surface:#fff;--ds-background:#fdf6ee;--ds-text:#3b2314;--ds-border:#eadbc8}\n"
        ".ds-card{background:#ffffff;border:1px solid #eadbc8;color:#3b2314}\n"))

    assert (".ds-card{background:var(--bsr-surface, rgb(255, 255, 255));"
            "border:1px solid var(--bsr-border, rgb(234, 219, 200));color:var(--bsr-text, rgb(59, 35, 20))}") in css


def test_a_block_the_user_recoloured_and_a_dark_theme_stay(build_app, tmp_path):
    recoloured = EDITOR_BLOCKS.replace(".ds-card{background-color:rgb(255, 255, 255)", ".ds-card{background-color:rgb(253, 230, 138)")
    assert ".ds-card{background-color:rgb(253, 230, 138);" in _design_css(build_app, tmp_path, recoloured)

    dark_theme = ("*{box-sizing:border-box}\n:root{--ds-surface:#1e293b;--ds-background:#0f172a;--ds-text:#f8fafc}\n"
                  ".ds-card{background-color:#1e293b;color:#f8fafc}\n")
    assert _design_css(build_app, tmp_path, dark_theme).strip() == dark_theme.strip()


def _text(tag, element_id, style, content):
    return {"tagName": tag, "type": "text", "attributes": {"id": element_id}, "style": style,
            "components": [{"type": "textnode", "content": content}]}


def test_the_older_default_screens_go_dark(build_app, jsx):
    """The bundled Library project and every app generated before the class rules carry the colours inline."""
    page = build_app(CLASSES, {"Books": [
        {"tagName": "main", "attributes": {"id": "content"}, "style": {"background": "#f5f5f5", "flex": "1"}, "components": [
            _text("h1", "title", {"color": "#333"}, "Book"),
            _text("p", "intro", {"color": "#666"}, "Manage Book data"),
            _text("p", "warning", {"color": "#c2410c"}, "Mine"),
        ]},
        {"tagName": "div", "attributes": {"id": "card"}, "style": {"background": "#ffffff"},
         "components": [_text("p", "grey", {"color": "#666"}, "Mine")]},
    ]}).page("Books")

    assert '"background": "var(--bsr-page, rgb(245, 245, 245))"' in jsx(page, "main")
    assert '"color": "var(--bsr-text, rgb(51, 51, 51))"' in jsx(page, "h1")
    assert '"color": "var(--bsr-muted, rgb(102, 102, 102))"' in jsx(page, "p", 'id="intro"')
    # What the user coloured stays, also where it is a colour the editor uses elsewhere.
    assert '"color": "#c2410c"' in jsx(page, "p", 'id="warning"')
    assert '"background": "#ffffff"' in jsx(page, "div", 'id="card"')
    assert '"color": "#666"' in jsx(page, "p", 'id="grey"')


def test_the_border_of_a_field_is_the_designs_when_it_sets_one(build_app, jsx):
    def field(name, **attributes):
        return {"type": "gui-input-text", "tagName": "div", "attributes": {
            "id": name, "class": "gui-input-field", "data-gui-type": "Text", "data-label": name, "data-field-name": name,
            **attributes}}

    page = build_app(CLASSES, {"Form": [
        field("plain"), field("styled", style="border: 1px solid #cbd5e1")]}).page("Form")

    assert "var(--bsr-border, #cbd5e1)" in jsx(page, "input", 'id="plain"')
    assert "--bsr-border" not in jsx(page, "input", 'id="styled"')
    assert "#cbd5e1" in jsx(page, "input", 'id="styled"')


# Just enough of a browser for surfaces.ts: elements with the colours a browser would compute for them.
BROWSER = """
type Styles = { color?: string; backgroundColor?: string; backgroundImage?: string };
const PAGE = "rgb(23, 23, 23)", CARD = "rgb(33, 33, 33)", RAISED = "rgb(43, 43, 43)", SELECTED_ROW = "rgb(58, 58, 58)";
const TEXT = "rgb(236, 236, 236)";
const Node = { TEXT_NODE: 3 };
class Box {
  dataset: Record<string, string> = {}; childNodes: any[] = []; parentElement: Box | null = null; runtime = false;
  styles: Styles; tag = "div"; text = ""; paper = ""; offsetWidth = 390; clientWidth = 390;
  style = { setProperty: (name: string, value: string) => { if (name === "--design-paper") this.paper = value; else this.text = value; },
            removeProperty: (name: string) => this.style.setProperty(name, "") };
  constructor(styles: Styles = {}, text = "", children: Box[] = []) {
    this.styles = styles;
    if (text) this.childNodes.push({ nodeType: 3, textContent: text });
    children.forEach((child) => { child.parentElement = this; this.childNodes.push(child); });
  }
  matches(selector: string) { return selector.split(", ").includes(this.tag); }
  contains(other: Box) { return other === this || this.all().includes(other); }
  closest(selector: string): Box | null { return this.matches(selector) ? this : this.parentElement?.closest(selector) ?? null; }
  querySelector(selector: string) { return this.all().find((e) => e.matches(selector)) ?? null; }
  removeAttribute(name: string) { delete this.dataset[name.slice("data-".length)]; }
  get children(): Box[] { return this.childNodes.filter((n) => n instanceof Box); }
  get childElementCount() { return this.children.length; }
  all(): Box[] { return this.children.flatMap((n) => [n, ...n.all()]); }
}
let body = new Box();
let isDark = true, onChange = () => {}, finished = 0;
class CSSTransition { transitionProperty: string; constructor(property: string) { this.transitionProperty = property; }
                      finish() { finished += 1; } }
let main: Box | null = null;
const document: any = {
  get body() { return body; },
  querySelector: () => main,
  createElement: () => ({ getContext: () => {
    let style = "";
    return { clearRect() {}, fillRect() {}, set fillStyle(value: string) { style = value; },
             getImageData: () => { const [r, g, b, a = 1] = (style.match(/[\\d.]+/g) ?? [0, 0, 0, 0]).map(Number);
                                   return { data: [r, g, b, a * 255] }; } };
  } }),
  querySelectorAll: (selector: string) => selector.startsWith("[data-")
    ? [body, ...body.all()].filter((e) => Object.keys(e.dataset).some((mark) => selector.includes(`[data-${mark}]`)))
    : body.all().filter((e) => !e.runtime),
  getAnimations: () => [new CSSTransition("color"), new CSSTransition("transform"), {}],
};
const colourOf = (element: Box) =>
  "lightened" in element.dataset ? element.text : element.styles.color ?? ("surface" in element.dataset ? element.text : undefined);
const getComputedStyle = (element: any) => {
  let node: Box | null = element;
  while (node && !colourOf(node)) node = node.parentElement;
  return { color: (node && colourOf(node)) ?? TEXT,
           backgroundColor: ("paper" in element.dataset && element.paper) || (element.styles.backgroundColor ?? "rgba(0, 0, 0, 0)"),
           backgroundImage: element.styles.backgroundImage ?? "none",
           getPropertyValue: (role: string) => ({ "--bsr-page": PAGE, "--bsr-surface": CARD, "--bsr-raised": RAISED,
                                                "--bsr-selected": SELECTED_ROW })[role] ?? "" };
};
const window = { matchMedia: () => ({ get matches() { return isDark; },
                                      addEventListener: (_: string, run: () => void) => { onChange = run; } }) };
let changed = (_: any[]) => {}, taken = 0;
class MutationObserver { constructor(run: any) { changed = run; } observe() {} takeRecords() { taken += 1; return []; } }
const open = (...children: Box[]) => { body = new Box({ backgroundColor: PAGE }, "", children); followDeviceTheme(); };
// ... in the elements a generated app puts around the design of a page.
const openPage = (...design: Box[]) => {
  main = new Box({}, "", [new Box({}, "", design)]); open(new Box({}, "", [main, new Box({}, "Built with BESSER")]));
};
"""


@pytest.fixture
def surfaces(app, run_ts, ts_modules):
    # The stubs come first: the module asks the browser for its setting when it loads.
    code = ts_modules(app, "components/runtime/surfaces.ts")
    return lambda script: run_ts(BROWSER + code + script)


def test_a_light_part_of_the_design_keeps_the_light_look(surfaces):
    marks = surfaces("""
const inside = new Box({ backgroundColor: CARD, color: "rgb(51, 51, 51)" }, "In it");
const note = new Box({ backgroundColor: "rgb(253, 230, 138)" }, "A note", [inside]);
const styled = new Box({ backgroundColor: "rgb(255, 255, 255)", color: "rgb(0, 0, 128)" }, "Navy on white");
const faded = new Box({ backgroundImage: "linear-gradient(135deg, rgb(255, 255, 255), rgb(200, 200, 200))" }, "Hero");
const navigation = new Box({ backgroundColor: "rgb(75, 60, 130)" }, "Menu");
const plain = new Box({}, "Text");
open(note, styled, faded, navigation, plain);
console.log(JSON.stringify([body, note, inside, styled, faded, navigation, plain].map((e) =>
  "surface" in e.dataset ? getComputedStyle(e).color : Object.keys(e.dataset))));
""")
    # What lies in a light part is light with it, and has no mark of its own.
    assert marks == [[], "#000", [], "rgb(0, 0, 128)", "#000", [], []]


def test_a_part_with_a_picture_of_its_own_keeps_the_light_look(surfaces, app):
    """Only a colour or a gradient counted as a background: a heading on a light picture turned light, 1.00:1."""
    marks = surfaces("""
const PICTURE = 'url("harbour.jpg")', VEILED = `linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), ${PICTURE}`;
const grey = new Box({ color: "rgb(55, 65, 81)" }, "Open every day");
const hero = new Box({ backgroundImage: PICTURE }, "", [new Box({}, "Fresh from the harbour"), grey]);
const night = new Box({ backgroundImage: VEILED, color: "rgb(255, 255, 255)" }, "White on a veiled picture");
const coloured = new Box({ backgroundImage: PICTURE, backgroundColor: "rgb(15, 23, 42)" }, "On my navy");
const icon = new Box({ backgroundImage: PICTURE }, "An icon beside a text");
const navy = new Box({ backgroundColor: "rgb(15, 23, 42)", color: "rgb(255, 255, 255)" }, "", [icon]);
open(hero, night, coloured, navy, new Box({}, "Text"));
console.log(JSON.stringify([hero, grey, night, coloured, icon, navy].map((e) => [Object.keys(e.dataset), getComputedStyle(e).color])));
""")
    black, white = "#000", "rgb(255, 255, 255)"
    # White lies under a picture on the dark page, as it did in the light: it can be missing, or an icon beside the
    # text. Over a colour of the design, that colour stays.
    assert marks == [[["surface", "paper"], black], [[], "rgb(55, 65, 81)"], [["surface", "paper"], white],
                     [["surface"], black], [["surface"], white], [[], white]]
    assert re.search(r"\[data-paper\] \{\s*background-color: var\(--design-paper\) !important;", _dark(app))


# What a reader sees: the contrast of the text of an element with all that is painted under it, a gradient over the
# background colour of the same element.
SEEN = """
const seen = (element: Box | null): Rgba => {
  if (!element) return [255, 255, 255, 1];
  const { backgroundColor, backgroundImage } = getComputedStyle(element);
  const filled = over(toRgba(backgroundColor), seen(element.parentElement));
  return over(backgroundOf({ backgroundColor: "rgba(0, 0, 0, 0)", backgroundImage } as any), filled);
};
const reads = (element: Box) => {
  const color = getComputedStyle(element).color.replace("#000", "rgb(0, 0, 0)");
  return contrast(luminance(over(toRgba(color), seen(element))), luminance(seen(element)));
};
"""


@pytest.mark.parametrize("panel", [
    '{ backgroundColor: "rgba(180, 180, 180, 0.5)" }',
    '{ backgroundColor: "rgba(255, 255, 255, 0.6)" }',
    '{ backgroundColor: "rgba(255, 255, 255, 0.45)" }',  # light only as it is seen
    '{ backgroundImage: "linear-gradient(rgba(255, 255, 255, 0.7), rgba(240, 240, 240, 0.5))" }',
])
def test_the_text_on_a_half_transparent_light_panel_reads_in_the_dark(surfaces, panel):
    """The dark page showed through the panel, under the text colours of the light: 3.63:1 on a grey one."""
    marks, contrasts = surfaces(SEEN + f"const panel = new Box({panel}, 'Text', [" + """
  new Box({}, "Heading"), new Box({ color: "rgb(90, 90, 90)" }, "Grey"), new Box({}, "", [new Box({}, "Label")])]);
open(panel);
console.log(JSON.stringify([Object.keys(panel.dataset), [panel, ...panel.all()].filter(showsText as any).map(reads)]));
""")
    assert len(contrasts) == 4 and min(contrasts) >= READABLE
    assert marks == ["surface", "paper"]


def test_a_veil_on_a_veil_reads_in_the_dark(surfaces):
    """Each is thin enough for the dark page, both together are not."""
    outer, inner = surfaces(SEEN + """
const VEIL = { backgroundColor: "rgba(255, 255, 255, 0.3)" };
const inner = new Box(VEIL, "Inner"), outer = new Box(VEIL, "Outer", [inner]);
open(outer);
console.log(JSON.stringify([outer, inner].map((e) => [Object.keys(e.dataset), reads(e)])));
""")
    assert outer[1] >= READABLE and "surface" not in outer[0]
    assert inner[1] >= READABLE and inner[0] == ["surface", "paper"]


def test_only_a_half_transparent_panel_on_the_dark_page_is_laid_on_white(surfaces):
    shown = surfaces("""
const GLASS = { backgroundColor: "rgba(180, 180, 180, 0.5)" };
const solid = new Box({ backgroundColor: "rgb(180, 180, 180)" }, "Solid"), clear = new Box({}, "Clear");
const onNavy = new Box(GLASS, "On my navy"), navy = new Box({ backgroundColor: "rgb(15, 23, 42)" }, "", [onNavy]);
const glass = new Box(GLASS, "Glass");
const look = () => [solid, clear, onNavy, glass].map((e) => [Object.keys(e.dataset), getComputedStyle(e).backgroundColor]);
open(solid, clear, navy, glass); const looks = [look()];
isDark = false; onChange(); looks.push(look());
console.log(JSON.stringify(looks));
""")
    half, none = "rgba(180, 180, 180, 0.5)", "rgba(0, 0, 0, 0)"
    assert shown[0] == [[["surface"], "rgb(180, 180, 180)"], [[], none], [["surface"], half],
                        [["surface", "paper"], "rgb(217.5, 217.5, 217.5)"]]
    assert shown[1] == [[[], "rgb(180, 180, 180)"], [[], none], [[], half], [[], half]]


NAVY, BLUE = "rgba(15, 23, 42, 0.9)", "rgba(59, 130, 246, 0.6)"


@pytest.mark.parametrize("section", [
    "{}",  # directly on the page
    f'{{ backgroundColor: "{NAVY}" }}',
    '{ backgroundImage: "linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95))" }',
])
@pytest.mark.parametrize("panel", [
    f'{{ backgroundColor: "{BLUE}" }}',
    '{ backgroundColor: "rgba(59, 130, 246, 0.8)" }',
    '{ backgroundColor: "rgba(148, 163, 184, 0.5)" }',
    '{ backgroundImage: "linear-gradient(rgba(59, 130, 246, 0.6), rgba(99, 102, 241, 0.6))" }',
])
def test_light_text_on_a_see_through_panel_reads_in_the_dark(surfaces, section, panel):
    """The panel got the colour it has on white, under the white text of the design: 1.54 to 2.78:1."""
    contrasts = surfaces(SEEN + f"const SECTION = {section}, PANEL = {panel};" + """
const WHITE_TEXT = { color: "rgb(255, 255, 255)" };
const itself = new Box({ ...PANEL, ...WHITE_TEXT }, "Shop now");
const mixed = new Box(PANEL, "", [new Box({}, "", [new Box(WHITE_TEXT, "Title")]), new Box({}, "Text"), new Box({ color: "rgb(30, 58, 138)" }, "Navy")]);
const inherits = new Box({ ...SECTION, ...WHITE_TEXT }, "", [new Box(PANEL, "Card")]);
open(new Box(SECTION, "", [itself, mixed]), inherits);
console.log(JSON.stringify(body.all().filter(showsText as any).map(reads)));
""")
    assert len(contrasts) == 5 and min(contrasts) >= READABLE


def test_light_text_on_a_see_through_panel_that_is_light_in_the_dark_too_gets_no_paler(surfaces):
    """White on half white reads badly in the light already; white on white is gone."""
    marks, before, after = surfaces(SEEN + """
const panel = new Box({ backgroundColor: "rgba(255, 255, 255, 0.5)" }, "Card");
const section = new Box({ backgroundColor: "rgba(15, 23, 42, 0.8)", color: "rgb(255, 255, 255)" }, "", [panel]);
isDark = false; open(section); body.styles.backgroundColor = PAGE; const before = reads(panel);
isDark = true; onChange();
console.log(JSON.stringify([Object.keys(panel.dataset), before, reads(panel)]));
""")
    assert marks == ["surface"] and after == before > 3


def test_a_see_through_card_with_dark_text_has_its_colour_of_the_light(surfaces):
    """What lies between the card and the page counts: over plain white it is another colour."""
    card, picture = surfaces("""
const card = new Box({ backgroundColor: "rgba(255, 255, 255, 0.5)", color: "rgb(17, 24, 39)" }, "Card");
const picture = new Box({ backgroundImage: 'url("harbour.jpg")', color: "rgb(17, 24, 39)" }, "Over a picture");
open(new Box({ backgroundColor: "rgba(0, 0, 0, 0.8)" }, "", [card, picture]));
console.log(JSON.stringify([card, picture].map((e) => [Object.keys(e.dataset), getComputedStyle(e).backgroundColor])));
""")
    assert [card[0], picture[0]] == [["surface", "paper"]] * 2
    assert [round(float(n)) for n in re.findall(r"[\d.]+", card[1])] == [153] * 3
    assert [round(float(n)) for n in re.findall(r"[\d.]+", picture[1])] == [51] * 3


def test_white_text_reads_where_a_picture_in_a_see_through_dark_section_is_missing(surfaces):
    assert surfaces(SEEN + f"""
const picture = new Box({{ backgroundImage: 'url("harbour.jpg")' }}, "White on it");
open(new Box({{ backgroundColor: "{NAVY}", color: "rgb(255, 255, 255)" }}, "", [picture]));
console.log(JSON.stringify(contrast(1, luminance(over(toRgba(getComputedStyle(picture).backgroundColor), seen(picture.parentElement))))));
""") >= READABLE


def test_a_see_through_button_with_light_text_reads_on_a_light_panel(surfaces):
    """The panel gets the colour of the light, and the button in it would get paler with it."""
    shown = surfaces(SEEN + f"""
const white = {{ color: "rgb(255, 255, 255)" }}, button = new Box({{ backgroundColor: "{BLUE}", ...white }}, "Shop now");
""" + """
const tag = new Box({ backgroundColor: "rgba(0, 0, 0, 0.1)" }, "Tag"), solid = new Box({ backgroundColor: "rgb(37, 99, 235)", ...white }, "Solid");
const panel = new Box({ backgroundColor: "rgba(180, 180, 180, 0.5)" }, "Text", [button, tag, solid]);
const look = () => [panel, button, tag, solid].map((e) => [Object.keys(e.dataset), reads(e)]);
open(panel); const looks: any[] = [look()];
isDark = false; onChange(); looks.push(look().map(([marks]) => marks));
console.log(JSON.stringify(looks));
""")
    assert [marks for marks, _ in shown[0]] == [["surface", "paper"], ["paper"], [], []]
    assert min(contrast for _, contrast in shown[0]) >= READABLE
    assert shown[1] == [[], [], [], []]


def test_the_grey_text_of_a_component_is_no_light_text_of_the_design(surfaces):
    """A table on a see-through blue of its own writes its row count in the grey of the dark, and changes it itself."""
    assert surfaces("""
const count = new Box({ color: "rgb(180, 180, 180)" }, "2 rows"); count.runtime = true;
const table = new Box({ backgroundColor: "rgba(59, 130, 246, 0.6)" }, "", [count]); table.tag = ".bsr-runtime";
open(table);
console.log(JSON.stringify(Object.keys(table.dataset)));
""") == ["surface", "paper"]


def test_a_page_on_a_picture_is_light_as_a_whole(surfaces):
    assert surfaces("""
const root = new Box({ backgroundImage: 'url("harbour.jpg")' }, "Harbour");
openPage(root);
console.log(JSON.stringify([body, root].map((e) => [Object.keys(e.dataset), getComputedStyle(e).color])));
""") == [[["surface"], "#000"], [[], "#000"]]


# A table of a generated app: its rows are the component's own, what a hand-written column shows in them is not.
HAND_WRITTEN = """
const tableWith = (...shown: Box[]) => {
  const inside = (tag: string, styles: Styles, ...children: Box[]) => {
    const box = new Box(styles, "", children); box.tag = tag; box.runtime = true; return box;
  };
  const row = inside(".bsr-runtime tr", { backgroundColor: CARD }, inside("td", {}, inside(".bsr-extension", {}, ...shown)));
  const table = inside(".bsr-runtime", { backgroundColor: CARD }, row); table.runtime = false;
  return { table, row };
};
"""


def test_what_a_hand_written_column_shows_reads_in_the_dark(surfaces, app, contrast):
    """Nothing in a table was looked at: light text on the column's own light background (1.10:1), and its dark text
    on the dark row (1.56:1)."""
    shown = surfaces(HAND_WRITTEN + """
const slate = new Box({ color: "rgb(51, 65, 85)" }, "Note"), green = new Box({ color: "rgb(134, 239, 172)" }, "Paid");
const inTag = new Box({}, "large"), tag = new Box({ backgroundColor: "rgb(254, 249, 195)" }, "", [inTag]);
const { table } = tableWith(slate, green, tag); open(table);
console.log(JSON.stringify([slate, green, tag, inTag].map((e) => [Object.keys(e.dataset), getComputedStyle(e).color])));
""")
    assert shown[0][0] == ["lightened"]
    selected = _roles(_dark(app), ":root")["--bsr-selected"]
    assert contrast(_numbers(shown[0][1]), selected) >= READABLE  # the lightest colour its row takes
    assert shown[1:] == [[[], "rgb(134, 239, 172)"], [["surface"], "#000"], [[], "#000"]]
    assert '<div className="bsr-extension">{column.render(row)}</div>' in app.file("components", "table", "TableComponent.tsx")


def test_a_hand_written_column_on_a_light_part_stays_as_it_is(surfaces):
    assert surfaces(HAND_WRITTEN + """
const slate = new Box({ color: "rgb(51, 65, 85)" }, "Note"), { table } = tableWith(slate);
open(new Box({ backgroundColor: "rgb(255, 255, 255)" }, "", [table]));
console.log(JSON.stringify(Object.keys(slate.dataset)));
""") == []


def test_rows_that_arrive_later_are_looked_at_and_a_touched_row_is_not(surfaces):
    """The rows come after the page, and a row under the mouse changes its colour all the time."""
    assert surfaces(HAND_WRITTEN + """
const slate = new Box({ color: "rgb(51, 65, 85)" }, "Note"), { table, row } = tableWith(slate); open(table);
const looks = (change: any) => { const before = finished; changed([change]); return finished > before; };
const plain = tableWith(); plain.row.childNodes = [];
console.log(JSON.stringify([
  looks({ type: "childList", target: table }), looks({ type: "attributes", target: slate }),
  looks({ type: "attributes", target: row }), looks({ type: "childList", target: plain.row })]));
""") == [True, True, False, False]


def test_what_is_around_a_light_page_is_light_with_it(surfaces):
    """The bundled Museum was a light page with a black footer, and a black strip where a card is wider than it."""
    marked = surfaces("""
const IVORY = { backgroundColor: "rgb(254, 253, 248)", color: "rgb(77, 95, 87)" };
const look = () => [body, ...body.all()].filter((e) => Object.keys(e.dataset).length).map((e) =>
  [e === body ? "app" : e === root ? "root" : "other", getComputedStyle(e).color]);
let root = new Box(IVORY, "Museum", [new Box({ color: "rgb(28, 61, 50)" }, "Welcome")]);
openPage(root); const looks = [look()];
root = new Box(IVORY, "A narrow card"); root.offsetWidth = 320; openPage(root); looks.push(look());
root = new Box(IVORY, "A band"); openPage(root, new Box({}, "Text beside it")); looks.push(look());
isDark = false; root = new Box(IVORY, "Museum"); openPage(root); looks.push(look());
console.log(JSON.stringify(looks));
""")
    assert marked == [[["app", "#000"]], [["root", "rgb(77, 95, 87)"]], [["root", "rgb(77, 95, 87)"]], []]


def test_a_light_part_in_a_lightened_text_keeps_the_text_colour_of_the_design(surfaces):
    """It inherited the lightened colour: near white on white."""
    shown = surfaces("""
const card = new Box({ backgroundColor: "rgb(255, 255, 255)" }, "On white");
const around = new Box({ color: "rgb(28, 61, 50)" }, "On the page", [card]);
open(around);
console.log(JSON.stringify([getComputedStyle(around).color !== "rgb(28, 61, 50)", getComputedStyle(card).color]));
""")
    assert shown == [True, "rgb(28, 61, 50)"]


def _numbers(colour):
    return "#{:02x}{:02x}{:02x}".format(*map(int, re.findall(r"\d+", colour)[:3]))


def test_dark_text_of_the_design_is_lightened_and_its_page_stays_dark(surfaces, contrast):
    """Grey text stayed at 3.12:1 on the dark page, and a darker one turned the whole page white."""
    texts = {"grey": "rgb(102, 102, 102)", "slate": "rgb(100, 116, 139)", "navy": "rgb(26, 35, 126)",
             "orange": "rgb(194, 65, 12)", "faint": "rgba(255, 255, 255, 0.3)"}
    shown = surfaces(f"""
const texts: Record<string, string> = {json.dumps(texts)};
""" + """
const on = (card: string | undefined, color: string) => {
  const text = new Box({ color }, "Text"), panel = new Box(card ? { backgroundColor: card } : {}, "", [text]);
  open(panel); return [text.text, [body, panel, text].some((e) => "surface" in e.dataset)];
};
console.log(JSON.stringify(Object.fromEntries(Object.entries(texts).map(([name, color]) =>
  [name, [PAGE, CARD, RAISED].map((ground) => [ground, ...on(ground === PAGE ? undefined : ground, color)])]))));
""")
    for name, results in shown.items():
        for ground, lightened, any_surface in results:
            assert contrast(_numbers(lightened), _numbers(ground)) >= READABLE, (name, ground)
            assert not any_surface, name
    red, green, blue = map(int, re.findall(r"\d+", shown["orange"][0][1]))
    assert red > green > blue  # still the user's orange


def test_text_that_reads_or_lies_on_the_designs_own_background_stays(surfaces):
    shown = surfaces("""
const green = new Box({ color: "rgb(34, 197, 94)" }, "Reads as it is");
const onNavy = new Box({ color: "rgb(100, 116, 139)" }, "On my navy");
const onWhite = new Box({ color: "rgb(102, 102, 102)" }, "On my white");
open(green, new Box({ backgroundColor: "rgb(15, 23, 42)" }, "", [onNavy]), new Box({ backgroundColor: "rgb(255, 255, 255)" }, "", [onWhite]));
console.log(JSON.stringify([green, onNavy, onWhite].map((e) => e.text)));
""")
    assert shown == ["", "", ""]


def test_what_lies_between_a_text_and_the_page_counts(surfaces, contrast):
    """A tint over the dark page is lighter than the page, and a field or a component takes the colour around it."""
    shown = surfaces("""
const tinted = new Box({ color: "rgb(100, 116, 139)" }, "Text");
const field = new Box({ color: "rgb(51, 51, 51)" }); field.tag = "input";
const chart = new Box(); chart.tag = ".bsr-runtime"; const around = new Box({ color: "rgb(28, 61, 50)" }, "", [chart]);
open(new Box({ backgroundColor: "rgba(255, 255, 255, 0.2)" }, "", [tinted]), field, around);
console.log(JSON.stringify([tinted, field, chart].map((e) => e.text)));
""")
    page, tint = 23, round(23 * 0.8 + 255 * 0.2)
    assert contrast(_numbers(shown[0]), "#{0:02x}{0:02x}{0:02x}".format(tint)) >= READABLE
    for colour in shown[1:]:
        assert contrast(_numbers(colour), "#{0:02x}{0:02x}{0:02x}".format(page)) >= READABLE


def test_the_app_follows_the_setting_while_it_is_open(surfaces):
    steps = surfaces("""
const note = new Box({ backgroundColor: "rgb(255, 255, 255)" }, "A note"), text = new Box({ color: "rgb(51, 51, 51)" }, "Text");
const look = () => ["surface" in note.dataset, "lightened" in text.dataset];
isDark = false; open(note, text); const steps: any[] = [look()];
isDark = true; onChange(); steps.push(look(), finished);
const lightened = text.text; changed([{ target: note }]); steps.push(look(), text.text === lightened, taken);
isDark = false; onChange(); steps.push(look());
console.log(JSON.stringify(steps));
""")
    # A colour still fading is finished before it is read (half way, it is another one), and again after the marks,
    # or a table row on a light part flashes dark; a movement goes on. The marks are dropped from what surfaces.ts
    # watches, or it would start again for ever.
    assert steps == [[False, False], [True, True], 2, [True, True], True, 3, [False, False]]


def test_an_empty_rating_star_is_not_taken_for_text_of_a_light_design(app, contrast):
    """The stars lie outside the runtime components, so they are read as text of the design: one below 4.5:1 is
    lightened, and an empty star would look like a chosen one."""
    dark = _roles(_dark(app), ":root")
    star = re.search(r'"#f59e0b" : "var\((--bsr-[\w-]+),', app.file("components", "InputComponents.tsx")).group(1)

    assert contrast(dark[star], dark["--bsr-page"]) >= READABLE


def test_the_app_starts_following_before_it_renders(app):
    index = app.file("index.tsx")

    assert index.index("followDeviceTheme();") < index.index("createRoot(")
