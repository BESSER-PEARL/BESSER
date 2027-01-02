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
    app = app.with_library()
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
    app = app.with_library()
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
    ".screen-charts > *{background-color:var(--ds-surface, #ffffff)}\n"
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
    assert ".screen-charts > *{background-color:var(--ds-surface, var(--bsr-surface, rgb(255, 255, 255)))}" in css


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


def test_the_older_default_screens_go_dark(build_app):
    """The bundled Library project and every app generated before the class rules carry the colours on each element."""
    design = build_app(CLASSES, {"Books": [
        {"tagName": "main", "attributes": {"id": "content"}, "style": {"background": "#f5f5f5", "flex": "1"}, "components": [
            _text("h1", "title", {"color": "#333"}, "Book"),
            _text("p", "intro", {"color": "#666"}, "Manage Book data"),
            _text("p", "warning", {"color": "#c2410c"}, "Mine"),
        ]},
        {"tagName": "div", "attributes": {"id": "card"}, "style": {"background": "#ffffff"},
         "components": [_text("p", "grey", {"color": "#666"}, "Mine")]},
    ]}).file("design.css")

    assert "#content{background:var(--bsr-page, rgb(245, 245, 245));flex:1}" in design
    assert "#title{color:var(--bsr-text, rgb(51, 51, 51))}" in design
    assert "#intro{color:var(--bsr-muted, rgb(102, 102, 102))}" in design
    # What the user coloured stays, also where it is a colour the editor uses elsewhere.
    assert "#warning{color:#c2410c}" in design
    assert "#card{background:#ffffff}" in design
    assert "#grey{color:#666}" in design


def test_the_border_of_a_field_is_the_designs_when_it_sets_one(build_app):
    def field(name, **attributes):
        return {"type": "gui-input-text", "tagName": "div", "attributes": {
            "id": name, "class": "gui-input-field", "data-gui-type": "Text", "data-label": name, "data-field-name": name,
            **attributes}}

    app = build_app(CLASSES, {"Form": [
        field("plain"), field("styled", style="border: 1px solid #cbd5e1")]})

    default_look = app.file("index.css").split("  .bsr-control {")[1].split("}")[0]
    assert "border: 1px solid var(--ds-border, var(--bsr-border, #cbd5e1));" in default_look
    design = app.file("design.css")  # in no layer, so it wins over the default look
    assert "#styled{border:1px solid #cbd5e1}" in design and "#plain" not in design


def test_the_marks_of_a_page_reach_its_elements(build_app, lay_out):
    """The colours surfaces.ts gives a light part were in layer base, whose reset is taken back inside the pages."""
    css = build_app(CLASSES, PAGES).file("index.css").replace("(prefers-color-scheme: dark)", "(min-width: 1px)")
    colours = lay_out(css, """<div class="app-container"><div class="app-main"><div>
<section data-surface style="--design-text: rgb(1, 2, 3)">Light</section>
<p data-lightened style="--design-text: rgb(4, 5, 6); color: #000">Lighter</p>
</div></div></div>""", """[...document.querySelectorAll("[data-surface], p")].map((e) => getComputedStyle(e).color)""")

    assert colours == ["rgb(1, 2, 3)", "rgb(4, 5, 6)"]


@pytest.mark.parametrize("field", [
    "",
    "background: transparent",
    "background: #fff; color: #000",
    "background: #0f172a; color: #fff",
], ids=["default", "see-through", "white", "dark"])
@pytest.mark.parametrize("part", ["", "data-surface", 'style="background: #0f172a"'], ids=["page", "light part", "dark part"])
@pytest.mark.parametrize("device", ["light", "dark"])
def test_the_icon_of_a_date_field_is_seen(app, picture, device, part, field):
    """The browser draws it white where the page is dark. Inverted for a black one, it had the colour of the field."""
    css = app.file("index.css").replace('@import "tailwindcss";', "").replace("color-scheme: light dark", f"color-scheme: {device}")
    if device == "dark":
        css = css.replace("@media (prefers-color-scheme: dark)", "@media all")
    css += "[data-surface] { background: #fff }"
    body = f"""<div class="app-container"><main class="app-main"><div {part}>
<input class="bsr-control" type="date" style="{field}"><input class="bsr-control" type="time" style="{field}">
</div></main></div>"""
    icon = "::-webkit-calendar-picker-indicator { visibility: %s !important }"

    assert picture(css + icon % "visible", body) != picture(css + icon % "hidden", body)


BACKGROUNDS = pytest.mark.parametrize("design", [
    "html { background: #fde68a }",
    ":root { background-color: #fde68a }",
    "html { background: linear-gradient(#fde68a, #1e3a8a) }",
    "body { background: #fde68a; margin: 20px }",
    ".app-main > div { background: #fde68a }",
], ids=["html", "root", "gradient", "body", "page"])
PAGE = '<div class="app-container"><main class="app-main"><div style="height: 50px"></div></main></div>'
PAGE_LAYOUT = "body { margin: 0 } .app-main > div { min-height: 100vh } "


def _light(app):
    return app.file("index.css").replace('@import "tailwindcss";', "").replace("color-scheme: light dark", "color-scheme: light")


@BACKGROUNDS
def test_a_background_of_the_design_is_seen_in_the_light(app, picture, design):
    """One on html alone was under the white of the body; with that white on html, one on body ended with the body."""
    assert picture(_light(app) + design, PAGE) == picture(PAGE_LAYOUT + design, PAGE)


@BACKGROUNDS
def test_a_background_of_the_design_is_printed_over_a_white_body(app, printed, design):
    """The white that is under the design on a screen hid its backgrounds in print and PDF."""
    paper = printed(_light(app) + design, PAGE)

    assert paper == printed(PAGE_LAYOUT + "body { background-color: #fff } " + design, PAGE)
    assert paper != printed(PAGE_LAYOUT, PAGE)  # it is in the PDF


# Just enough of a browser for surfaces.ts: elements with the colours a browser would compute for them.
BROWSER = """
type Styles = { color?: string; backgroundColor?: string; backgroundImage?: string; opacity?: string };
const PAGE = "rgb(23, 23, 23)", CARD = "rgb(33, 33, 33)", RAISED = "rgb(43, 43, 43)", SELECTED_ROW = "rgb(58, 58, 58)";
const TEXT = "rgb(236, 236, 236)";
const Node = { TEXT_NODE: 3 };
let rows = 0;
class Box {
  row = rows++; // each stands below the one before it, unless a test puts two in one row
  dataset: Record<string, string> = {}; childNodes: any[] = []; parentElement: Box | null = null; runtime = false;
  styles: Styles; tag = "div"; text = ""; moved = ""; offsetWidth = 390; clientWidth = 390;
  style = { removeProperty: () => { this.text = this.moved = ""; }, setProperty: (name: string, value: string) => {
    if (name === "--design-text") this.text = value;
    if (name === "--moved-text") this.moved = value;
  } };
  constructor(styles: Styles = {}, text = "", children: Box[] = []) {
    this.styles = styles;
    if (text) this.childNodes.push({ nodeType: 3, textContent: text, getClientRects: () => this.getClientRects() });
    children.forEach((child) => { child.parentElement = this; this.childNodes.push(child); });
  }
  matches(selector: string) { return selector.split(", ").includes(this.tag); }
  contains(other: Box) { return other === this || this.all().includes(other); }
  closest(selector: string): Box | null { return this.matches(selector) ? this : this.parentElement?.closest(selector) ?? null; }
  querySelector(selector: string) { return this.all().find((e) => e.matches(selector)) ?? null; }
  getClientRects() { return [{ top: this.row * 100, bottom: this.row * 100 + 20, left: 0, right: 390 }]; }
  removeAttribute(name: string) { delete this.dataset[name.slice("data-".length)]; }
  get childElementCount() { return this.childNodes.filter((n) => n instanceof Box).length; }
  all(): Box[] { return this.childNodes.filter((n) => n instanceof Box).flatMap((n: Box) => [n, ...n.all()]); }
}
let body = new Box();
let isDark = true, onChange = () => {}, onPictureLoaded = (_: any) => {}, finished = 0;
class CSSTransition { transitionProperty: string; constructor(property: string) { this.transitionProperty = property; }
                      finish() { finished += 1; } }
let main: Box | null = null;
const document: any = {
  get body() { return body; }, head: { appendChild: (element: any) => element }, styleSheets: [],
  querySelector: () => main,
  addEventListener: (type: string, run: (event: any) => void) => { if (type === "load") onPictureLoaded = run; },
  createRange: () => {
    let node: any;
    return { selectNodeContents: (chosen: any) => { node = chosen; }, getClientRects: () => node.getClientRects() };
  },
  createElement: () => ({ getContext: () => {
    let style = "";
    return { clearRect() {}, fillRect() {}, set fillStyle(value: string) { style = value.replace("#000", "0 0 0"); },
             getImageData: () => { const [r, g, b, a = 1] = (style.match(/[\\d.]+/g) ?? [0, 0, 0, 0]).map(Number);
                                   return { data: [r, g, b, a * 255] }; } };
  } }),
  querySelectorAll: (selector: string) => selector.startsWith("[data-surface]")
    ? [body, ...body.all()].filter((e) => ["surface", "lightened", "moved"].some((mark) => mark in e.dataset)) : body.all().filter((e) => !e.runtime),
  getAnimations: () => [new CSSTransition("color"), new CSSTransition("transform"), {}],
};
const colourOf = (element: Box) => "moved" in element.dataset ? element.moved :
  "lightened" in element.dataset ? element.text : element.styles.color ?? ("surface" in element.dataset ? element.text : undefined);
// In a light part, what has a dark colour of index.css has the light one instead.
const backgroundIn = (element: Box): string => {
  const own = element.styles.backgroundColor ?? "rgba(0, 0, 0, 0)";
  let node: Box | null = element;
  while (node && !("surface" in node.dataset)) node = node.parentElement;
  return node && [PAGE, CARD, RAISED, SELECTED_ROW].includes(own) ? "rgb(255, 255, 255)" : own;
};
const getComputedStyle = (element: any) => {
  let node: Box | null = element;
  while (node && !colourOf(node)) node = node.parentElement;
  return { color: (node && colourOf(node)) ?? TEXT, backgroundColor: backgroundIn(element),
           backgroundImage: element.styles.backgroundImage ?? "none", opacity: element.styles.opacity ?? "1",
           getPropertyValue: (role: string) => ({ "--bsr-page": PAGE, "--bsr-surface": CARD, "--bsr-raised": RAISED,
                                                "--bsr-selected": SELECTED_ROW })[role] ?? "" };
};
const window = { location: { origin: "http://localhost:3000" }, matchMedia: () => ({ get matches() { return isDark; },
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
    assert re.search(r"\[data-paper\] \{\s*background-color: #fff !important;", _dark(app))


# What a reader sees: the contrast of the text of an element with the colours that lie under it.
SEEN = """
const seen = (element: Box | null): Rgba =>
  element ? over(toRgba(getComputedStyle(element).backgroundColor), seen(element.parentElement)) : [255, 255, 255, 1];
const reads = (element: Box) =>
  contrast(luminance(over(toRgba(getComputedStyle(element).color), seen(element))), luminance(seen(element)));
const marks = (element: Box) => Object.keys(element.dataset);
"""


@pytest.mark.parametrize("background", ["rgba(180, 180, 180, 0.5)", "rgba(226, 232, 240, 0.6)", "rgba(255, 255, 255, 0.45)"])
def test_the_text_on_a_see_through_light_panel_reads_in_the_dark(surfaces, background):
    """The dark page shows through the panel, under text colours made for the light: 1.30 to 3.63:1 on a grey one."""
    contrasts, paper = surfaces(SEEN + f"""
const texts = [new Box({{}}, "Heading"), new Box({{ color: "rgb(71, 85, 105)" }}, "Grey"), new Box({{}}, "Label"),
               new Box({{ color: "rgb(37, 99, 235)" }}, "Link"), new Box({{}}, "Button")];
const field = new Box({{}}); field.tag = "input";
const panel = new Box({{ backgroundColor: "{background}" }}, "Text", [...texts, field]);
open(panel, new Box({{}}, "Below it"));
console.log(JSON.stringify([[panel, ...texts, field].map(reads), body.all().filter((e) => "paper" in e.dataset).length]));
""")
    assert min(contrasts) >= READABLE
    assert paper == 0


def test_a_text_is_moved_the_shorter_way_and_no_further_than_it_needs(surfaces):
    grey, slate, reading, back = surfaces(SEEN + """
const text = () => new Box({ color: "rgb(71, 85, 105)" }, "Grey"), onGrey = text(), onSlate = text(), black = new Box({}, "Black");
open(new Box({ backgroundColor: "rgba(180, 180, 180, 0.5)" }, "", [onGrey]),
     new Box({ backgroundColor: "rgba(226, 232, 240, 0.6)" }, "", [onSlate, black]));
const looks: any[] = [...[onGrey, onSlate].map((e) => [toRgba(getComputedStyle(e).color)[0], reads(e)]), marks(black)];
isDark = false; onChange();
console.log(JSON.stringify([...looks, [...marks(onGrey), getComputedStyle(onGrey).color]]));
""")
    # Black does not read on what is seen of the grey panel, white does not on the slate one.
    assert grey[0] > 71 > slate[0]
    assert READABLE <= grey[1] < 5 and READABLE <= slate[1] < 5
    assert reading == [], "a text that reads stays as the design has it"
    assert back == ["rgb(71, 85, 105)"]


def test_where_white_and_black_both_read_the_nearer_one_is_taken(surfaces):
    dark, light = surfaces(SEEN + """
const deep = new Box({ color: "rgb(60, 60, 60)" }, "Dark"), pale = new Box({ color: "rgb(200, 200, 200)" }, "Light");
open(new Box({ backgroundColor: "rgba(211, 211, 211, 0.5)" }, "", [deep, pale]), new Box({}, "Below it"));
console.log(JSON.stringify([deep, pale].map((e) => [toRgba(getComputedStyle(e).color)[0], reads(e)])));
""")
    assert dark[0] < 60 and light[0] > 200
    assert min(dark[1], light[1]) >= READABLE


def test_what_reads_on_a_background_of_its_own_in_the_panel_keeps_its_colour(surfaces):
    """It inherits the colour of the panel, which is a light one once the text of the panel is moved."""
    colours = surfaces(SEEN + """
const WHITE = { backgroundColor: "rgb(255, 255, 255)" }, table = new Box(WHITE, "Table"); table.tag = ".bsr-runtime";
const inside = [new Box(WHITE, "Card"), new Box(WHITE, "", [new Box({})]), table, new Box({ backgroundImage: 'url("harbour.jpg")' }, "Photo")];
const icon = new Box({});
open(new Box({ backgroundColor: "rgba(180, 180, 180, 0.5)" }, "Text", [...inside, icon]));
console.log(JSON.stringify([...inside, inside[1].all()[0], icon].map((e) => getComputedStyle(e).color)));
""")
    assert colours[:-1] == ["#000"] * 5
    assert colours[-1] != "#000", "an icon beside the text goes with it"


@pytest.mark.parametrize("layer", ["rgba(0, 0, 0, 0.45)", "rgba(30, 64, 175, 0.5)", "rgba(255, 255, 255, 0.55)", "rgba(180, 180, 180, 0.5)"])
def test_a_see_through_layer_on_a_photo_stays_as_the_design_has_it(surfaces, layer):
    """It was painted over for its white text once, and hid the photo."""
    shown = surfaces(SEEN + f"""
const texts = [new Box({{ color: "rgb(255, 255, 255)" }}, "White"), new Box({{ color: "rgb(71, 85, 105)" }}, "Grey")];
const layer = new Box({{ backgroundColor: "{layer}" }}, "", texts);
open(new Box({{ backgroundImage: 'url("harbour.jpg")' }}, "", [layer]), new Box({{}}, "Below it"));
console.log(JSON.stringify([layer, ...texts].map((e) => [marks(e), getComputedStyle(e).backgroundColor])));
""")
    none = "rgba(0, 0, 0, 0)"
    assert shown == [[[], layer], [[], none], [[], none]]


@pytest.mark.parametrize("tag", ["img", "svg", "div"])
@pytest.mark.parametrize("panel", ["rgba(226, 232, 240, 0.6)", "rgba(0, 0, 0, 0)"])
def test_a_picture_under_a_layer_beside_it_stays_visible(surfaces, tag, panel):
    """An <img> is no parent of the layer that lies on it, and has no size before it is loaded."""
    before, after, layer = surfaces(SEEN + f"""
const photo = new Box("{tag}" === "div" ? {{ backgroundImage: 'url("harbour.jpg")' }} : {{}}); photo.tag = "{tag}";
const text = new Box({{ color: "rgb(148, 163, 184)" }}, "Caption");
const layer = new Box({{ backgroundColor: "rgba(255, 255, 255, 0.55)" }}, "", [text]);
open(new Box({{ backgroundColor: "{panel}" }}, "", [photo, layer]), new Box({{}}, "Below it"));
const before = marks(text);
photo.row = text.row; onPictureLoaded({{ target: photo, type: "load" }});
console.log(JSON.stringify([before, marks(text), [marks(layer).includes("paper"), getComputedStyle(layer).backgroundColor]]));
""")
    assert before == ["moved"] and after == []
    assert layer == [False, "rgba(255, 255, 255, 0.55)"]


def test_a_picture_a_component_loads_is_no_change_of_the_design(surfaces):
    """A map loads its tiles one by one while it is moved."""
    assert surfaces("""
const tile = new Box({}), map = new Box({}, "", [tile]); map.tag = ".bsr-runtime";
open(map); const before = taken;
onPictureLoaded({ target: tile, type: "load" });
console.log(JSON.stringify(taken - before));
""") == 0


@pytest.mark.parametrize("panel", ["rgba(59, 130, 246, 0.6)", "rgba(148, 163, 184, 0.5)", "rgba(99, 102, 241, 0.7)"])
@pytest.mark.parametrize("section", ["rgba(15, 23, 42, 0.9)", "rgba(0, 0, 0, 0.8)", "rgba(0, 0, 0, 0)"])
def test_white_text_on_see_through_buttons_and_cards_in_a_dark_section_stays(surfaces, section, panel):
    white, contrasts = surfaces(SEEN + f"""
const PANEL = {{ backgroundColor: "{panel}" }}, WHITE = {{ color: "rgb(255, 255, 255)" }};
const button = new Box({{ ...PANEL, ...WHITE }}, "Shop now"), title = new Box(WHITE, "Title");
const card = new Box(PANEL, "", [title, new Box({{}}, "Text"), new Box({{ color: "rgb(30, 58, 138)" }}, "Navy")]);
open(new Box({{ backgroundColor: "{section}" }}, "", [button, card]), new Box({{}}, "Below it"));
console.log(JSON.stringify([[button, title].map((e) => getComputedStyle(e).color), [button, ...card.all()].map(reads)]));
""")
    assert white == ["rgb(255, 255, 255)"] * 2
    assert len(contrasts) == 4 and min(contrasts) >= READABLE


def test_a_see_through_button_still_changes_its_background_on_hover(app):
    """Only a picture gets a background from the app, and `!important` there wins over a hover colour of the design."""
    rules = re.findall(r"(\[data-[\w-]+\]) \{([^}]*)\}", _dark(app))
    assert {mark for mark, rule in rules if "background" in rule} == {"[data-paper]"}
    assert {mark for mark, _ in rules} == {"[data-surface]", "[data-lightened]", "[data-paper]"}


# Colours a design changes while a part is pointed at. The first four are what a phone showed after a tap: a pale blue
# button without its label (1.67:1), and 1.25 to 2.22:1 on the others.
PALE = "background-color: rgba(219, 234, 254, 0.7); color: #1d4ed8"
INVERTED = "background-color: #1d4ed8; color: #fff"
PANEL = ".p { background: rgba(180, 180, 180, 0.5) }"
BUTTON = '<a class="b">Book</a>'
POINTED_AT = {
    "inverted": (".b { %s } .b:hover { %s }" % (PALE, INVERTED), BUTTON),
    "inverted glass": (".b { background: rgba(255, 255, 255, 0.6); color: #1e40af } .b:hover { background: #1e40af; color: #fff }", BUTTON),
    "white": (".b { background: rgba(180, 180, 180, 0.5) } .b:hover { background: #fff }", BUTTON),
    "denser": (".b { background: rgba(148, 163, 184, 0.5); color: #0f172a } .b:hover { background: rgba(148, 163, 184, 0.9) }", BUTTON),
    "variables": (".b { --b: rgba(219, 234, 254, 0.7); --c: #1d4ed8; background: var(--b); color: var(--c) }"
                  " .b:hover { --b: #1d4ed8; --c: #fff }", BUTTON),
    "nested, as Tailwind writes it": (".b { %s; &:hover { @media (min-width: 1px) { %s } } }" % (PALE, INVERTED), BUTTON),
    "a layer of its own": (".b { %s; position: relative } .b:hover { color: #fff }"
                           " .b:hover::before { content: ''; background: #1d4ed8; position: absolute; inset: 0; z-index: -1 }" % PALE, BUTTON),
    "a card and the texts in it": (".b { %s } .b:hover { %s } .grey { color: #475569 }" % (PALE, INVERTED),
                                   '<div class="b">Card <p>Text</p> <p class="grey">Grey</p></div>'),
    "the text of a card": (".b { background-color: rgba(219, 234, 254, 0.7) } .t { color: #1d4ed8 }"
                           " .b:hover { background-color: #1d4ed8 } .b:hover .t { color: #fff }", '<div class="b"><p class="t">Text</p></div>'),
    # What inherits the colour of a panel must not take the moved one of its text.
    "a row in a panel": (PANEL + " .b:hover { background: #fff }", '<div class="p">Panel <div class="b"><span>Row</span></div></div>'),
    "a white button in a panel": (PANEL + " .b { background: #fff } .b:hover { %s }" % INVERTED,
                                  '<div class="p">Panel <button class="b">Open</button></div>'),
    "an inherited colour": (PANEL + " .b { background: rgba(180, 180, 180, 0.3); color: inherit } .b:hover { background: #fff }",
                            '<div class="p">Panel <a class="b">Open</a></div>'),
}


@pytest.fixture
def dark_page(app, run_ts, ts_modules, lay_out):
    """Open a design in a browser on a dark device and return the value of ``measure``. No script can move the pointer:
    ``pointAt(element)`` gives an element what the style sheets have for :hover (or for another ``state``)."""
    module = ts_modules(app, "components/runtime/surfaces.ts").replace("export const", "const")
    # A function shows its source without the types, which Node.js takes out.
    start = run_ts(f"const start = () => {{ {module} {SEEN} followDeviceTheme(); return reads; }};\n"
                   "console.log(JSON.stringify(start.toString()));")
    css = app.file("index.css").replace('@import "tailwindcss";', "").replace("@media (prefers-color-scheme: dark)", "@media all")

    def run(design, body, measure):
        return lay_out(css + design, f"""<div class="app-container"><main class="app-main">{body}<hr></main></div><script>
const asked = window.matchMedia.bind(window);
window.matchMedia = (query) => query.includes("prefers-color-scheme") ? {{ matches: true, addEventListener() {{}} }} : asked(query);
const reads = ({start})();
const texts = [...document.querySelectorAll(".app-main *")].filter((e) => [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()));
const colours = () => texts.map((e) => getComputedStyle(e).color);
const pointAt = (element, state = ":hover") => {{
  document.querySelectorAll("style").forEach((style) => {{ style.textContent = style.textContent.replaceAll(state, ".pointed-at"); }});
  element.classList.add("pointed-at");
}};
</script>""", measure)

    return run


@pytest.mark.parametrize("design, body", POINTED_AT.values(), ids=POINTED_AT)
def test_a_moved_text_has_the_colours_of_the_design_while_the_design_changes_them(dark_page, design, body):
    at_rest, moved, pointed_at, of_the_design = dark_page(design, body, """(() => {
  const b = document.querySelector(".b"), inIt = (list) => list.filter((_, i) => b.contains(texts[i]));
  const atRest = texts.map(reads), moved = document.querySelectorAll("[data-moved]");
  pointAt(b); const pointedAt = inIt(colours());
  moved.forEach((e) => e.removeAttribute("data-moved"));
  return [atRest, moved.length, pointedAt, inIt(colours())];
})()""")
    assert min(at_rest) >= READABLE and moved > 0
    assert pointed_at == of_the_design


@pytest.mark.parametrize("design", [
    ".b:hover { box-shadow: 0 0 4px #000; --tw-shadow: 0 0 4px #000 }",
    "::-webkit-scrollbar-thumb:hover { background: #888; color: #111 }",
    "@media (min-width: 5000px) { .b:hover { background: #fff; color: #000 } }",
])
def test_a_moved_text_stays_moved_where_the_design_does_not_change_its_colours(dark_page, design):
    at_rest, pointed_at = dark_page(".b { %s } %s" % (PALE, design), BUTTON, """(() => {
  const atRest = colours(); pointAt(document.querySelector(".b")); return [atRest, colours()];
})()""")
    assert pointed_at == at_rest != ["rgb(29, 78, 216)"]


@pytest.mark.parametrize("state, body, enter", [
    (".b:active", BUTTON, "pointAt(b, ':active')"),
    (".b:focus", BUTTON, "pointAt(b, ':focus')"),
    (".b:focus-visible", BUTTON, "pointAt(b, ':focus-visible')"),
    (".b:disabled", '<button class="b">Book</button>', "b.disabled = true"),
    (":checked + .b", '<input type="checkbox"><span class="b">Book</span>', "b.previousSibling.checked = true"),
    ("[open] > .b", '<details><summary class="b">Book</summary></details>', "b.parentElement.open = true"),
])
def test_the_same_holds_for_what_is_pressed_in_focus_chosen_or_open(dark_page, state, body, enter):
    at_rest, colour = dark_page(".b { %s } %s { %s }" % (PALE, state, INVERTED), body, f"""(() => {{
  const b = document.querySelector(".b"), atRest = reads(b); {enter}; return [atRest, getComputedStyle(b).color];
}})()""")
    assert at_rest >= READABLE
    assert colour == "rgb(255, 255, 255)"


@pytest.mark.parametrize("over", ["mouseout", "focusout"])
def test_what_was_in_such_a_state_while_the_page_changed_is_looked_at_again_after_it(dark_page, over):
    """Its colours at rest are not seen then: a white button took the white of the text around it, 1.25:1."""
    white, pale = dark_page(
        PANEL + " .white { background: #fff } .pale { %s } :checked + button { %s }" % (PALE, INVERTED),
        '<div class="p">Panel <input type="checkbox" checked><button class="white">Open</button></div>'
        '<input type="checkbox" checked><button class="pale">Book</button>', f"""
[...document.querySelectorAll("button")].map((button) => {{
  const inState = reads(button); button.previousSibling.checked = false;
  button.dispatchEvent(new Event("{over}", {{ bubbles: true }})); return [inState, reads(button)];
}})""")
    assert min(white + pale) >= READABLE


def test_a_text_gets_no_colour_for_what_is_seen_only_in_such_a_state(dark_page):
    """Light on the darker grey of a chosen part, it would stay light on the pale blue after it."""
    assert dark_page(".b { %s } :checked + .b { background: rgba(148, 163, 184, 0.5) }" % PALE,
                     '<input type="checkbox" checked><span class="b">Book</span>', """(() => {
  document.querySelector("input").checked = false; return colours();
})()""") == ["rgb(29, 78, 216)"]


def test_the_style_sheet_of_a_web_font_does_not_stop_the_app(surfaces):
    """A browser refuses to show the rules of another site, and this runs before the app renders."""
    assert surfaces("""
document.styleSheets.push({ href: "https://fonts.example/css2?family=Inter", get cssRules() { throw new Error("SecurityError"); } });
const text = new Box({ color: "rgb(71, 85, 105)" }, "Grey");
open(new Box({ backgroundColor: "rgba(180, 180, 180, 0.5)" }, "", [text]), new Box({}, "Below it"));
console.log(JSON.stringify(Object.keys(text.dataset)));
""") == ["moved"]


@pytest.mark.parametrize("panel", [
    '{ backgroundColor: "rgba(180, 180, 180, 0.5)", opacity: "0.7" }',
    '{ backgroundImage: "linear-gradient(rgba(180, 180, 180, 0.5), rgba(20, 20, 20, 0.5))" }',
])
def test_a_text_stays_where_the_colour_under_it_is_not_known(surfaces, panel):
    assert surfaces(SEEN + f"""
const text = new Box({{ color: "rgb(71, 85, 105)" }}, "Grey");
open(new Box({panel}, "", [text]), new Box({{}}, "Below it"));
console.log(JSON.stringify(marks(text)));
""") == []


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
