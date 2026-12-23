"""A generated app follows the device's dark setting; the colours of the design win and in the light nothing changes."""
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


def _luminance(colour):
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(one, other):
    low, high = sorted((_luminance(one), _luminance(other)))
    return (high + 0.05) / (low + 0.05)


def test_the_dark_colours_are_readable(app):
    dark = _roles(_dark(app), ":root")

    for text in ("text", "muted", "accent", "danger", "ok", "warn"):
        for background in ("page", "surface", "raised"):
            assert _contrast(dark[f"--bsr-{text}"], dark[f"--bsr-{background}"]) >= READABLE, (text, background)
    assert _contrast(dark["--bsr-text"], dark["--bsr-selected"]) >= READABLE
    assert _contrast(dark["--bsr-muted"], dark["--bsr-selected"]) >= READABLE
    assert _contrast("#ffffff", dark["--bsr-primary"]) >= READABLE
    for note in ("danger", "ok", "warn"):
        assert _contrast(dark[f"--bsr-{note}"], dark[f"--bsr-{note}-surface"]) >= READABLE, note
    assert _contrast(dark["--bsr-accent"], dark["--bsr-info-surface"]) >= READABLE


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


def test_a_part_that_stays_light_loses_every_dark_colour(app):
    dark = _dark(app)

    kept = _roles(dark, "[data-surface] {")
    assert set(kept) == set(_roles(dark, ":root")) and set(kept.values()) == {"initial"}


def test_the_components_write_no_light_background_of_their_own(app):
    """A white panel left in a component is a bright box on a dark page."""
    for path in _sources(app):
        if not path.startswith("components"):
            continue
        source = re.sub(r"\{/\*.*?\*/\}", "", app.file(*path.split(os.sep)), flags=re.S)
        for colour in re.findall(r"background(?:Color)?: [\"'](#[0-9a-fA-F]{6})\b", source):
            assert _luminance(colour) < 0.18, (path, colour)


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


# Just enough of a browser for surfaces.ts: elements with the colours a browser would compute for them.
BROWSER = """
type Styles = { color?: string; backgroundColor?: string; backgroundImage?: string };
const PAGE = "rgb(23, 23, 23)", CARD = "rgb(33, 33, 33)", TEXT = "rgb(236, 236, 236)";
const Node = { TEXT_NODE: 3 };
class Box {
  dataset: Record<string, string> = {}; childNodes: any[] = []; parentElement: Box | null = null; runtime = false;
  styles: Styles;
  constructor(styles: Styles = {}, text = "", children: Box[] = []) {
    this.styles = styles;
    if (text) this.childNodes.push({ nodeType: 3, textContent: text });
    children.forEach((child) => { child.parentElement = this; this.childNodes.push(child); });
  }
  removeAttribute() { delete this.dataset.surface; }
  all(): Box[] { return this.childNodes.filter((n) => n instanceof Box).flatMap((n: Box) => [n, ...n.all()]); }
}
let body = new Box();
let isDark = true, onChange = () => {}, finished = 0;
class CSSTransition { finish() { finished += 1; } }
const document: any = {
  get body() { return body; },
  createElement: () => ({ getContext: () => {
    let style = "";
    return { clearRect() {}, fillRect() {}, set fillStyle(value: string) { style = value; },
             getImageData: () => { const [r, g, b, a = 1] = (style.match(/[\\d.]+/g) ?? [0, 0, 0, 0]).map(Number);
                                   return { data: [r, g, b, a * 255] }; } };
  } }),
  querySelectorAll: (selector: string) => selector === "[data-surface]"
    ? [body, ...body.all()].filter((e) => e.dataset.surface) : body.all().filter((e) => !e.runtime),
  getAnimations: () => [new CSSTransition(), {}],
};
const getComputedStyle = (element: any) => {
  let node: Box | null = element;
  while (node && !node.styles.color) node = node.parentElement;
  return { color: node?.styles.color ?? TEXT, backgroundColor: element.styles.backgroundColor ?? "rgba(0, 0, 0, 0)",
           backgroundImage: element.styles.backgroundImage ?? "none",
           getPropertyValue: (role: string) => ({ "--bsr-page": PAGE, "--bsr-surface": CARD })[role] ?? "" };
};
const window = { matchMedia: () => ({ get matches() { return isDark; },
                                      addEventListener: (_: string, run: () => void) => { onChange = run; } }) };
class MutationObserver { constructor(_: any) {} observe() {} }
const open = (...children: Box[]) => { body = new Box({ backgroundColor: PAGE }, "", children); followDeviceTheme(); };
"""


@pytest.fixture
def surfaces(app, run_ts, ts_modules):
    # The stubs come first: the module asks the browser for its setting when it loads.
    code = ts_modules(app, "components/runtime/surfaces.ts")
    return lambda script: run_ts(BROWSER + code + script)


def test_a_light_part_of_the_design_keeps_the_light_look(surfaces):
    marks = surfaces("""
const note = new Box({ backgroundColor: "rgb(253, 230, 138)" }, "A note");
const styled = new Box({ backgroundColor: "rgb(255, 255, 255)", color: "rgb(0, 0, 128)" }, "Navy on white");
const faded = new Box({ backgroundImage: "linear-gradient(135deg, rgb(255, 255, 255), rgb(200, 200, 200))" }, "Hero");
const navigation = new Box({ backgroundColor: "rgb(75, 60, 130)" }, "Menu");
const plain = new Box({}, "Text");
open(note, styled, faded, navigation, plain);
console.log(JSON.stringify([body, note, styled, faded, navigation, plain].map((e) => e.dataset.surface ?? null)));
""")
    assert marks == [None, "light", "own-text", "light", None, None]


def test_dark_text_of_the_design_keeps_the_light_page_it_was_written_for(surfaces):
    marks = surfaces("""
const on = (card: boolean, color: string) => {
  const text = new Box({ color }, "Text"), panel = new Box(card ? { backgroundColor: CARD } : {}, "", [text]);
  open(panel); return [body.dataset.surface ?? null, panel.dataset.surface ?? null];
};
console.log(JSON.stringify([on(true, "rgb(26, 35, 126)"), on(false, "rgb(26, 35, 126)"), on(false, "rgb(194, 65, 12)")]));
""")
    # Navy on a card, navy on the page, and an orange that reads on both.
    assert marks == [[None, "light"], ["light", None], [None, None]]


def test_the_app_follows_the_setting_while_it_is_open(surfaces):
    steps = surfaces("""
const note = new Box({ backgroundColor: "rgb(255, 255, 255)" }, "A note");
isDark = false; open(note); const steps: any[] = [note.dataset.surface ?? null];
isDark = true; onChange(); steps.push(note.dataset.surface ?? null, finished);
isDark = false; onChange(); steps.push(note.dataset.surface ?? null);
console.log(JSON.stringify(steps));
""")
    # A colour still fading when the setting changes is finished first: half way, it is the light one.
    assert steps == [None, "light", 1, None]


def test_an_empty_rating_star_is_not_taken_for_text_of_a_light_design(app):
    """The stars lie outside the runtime components, so they are read as text: one fainter than 3:1 on the dark
    page turned the whole page light."""
    dark = _roles(_dark(app), ":root")
    star = re.search(r'"#f59e0b" : "var\((--bsr-[\w-]+),', app.file("components", "InputComponents.tsx")).group(1)

    assert _contrast(dark[star], dark["--bsr-page"]) >= 3


def test_the_app_starts_following_before_it_renders(app):
    index = app.file("index.tsx")

    assert index.index("followDeviceTheme();") < index.index("createRoot(")
