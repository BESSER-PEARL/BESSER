"""In the light, the default colours of a generated app are readable (4.5:1) on what they are shown on."""
import re

import pytest

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}
PAGES = {"Books": [
    {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book", "action-buttons": "true"}},
    {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Helper"}},
    {"type": "radar-chart", "attributes": {"id": "radar"}},
]}
READABLE = 4.5  # WCAG AA for text
WHITE = "#ffffff"
PAGE = "#f5f5f5"  # of the default screens
FOLLOWS_THE_TEXT = r"color-mix\(in srgb, currentColor (\d+)%, transparent\)"


@pytest.fixture
def app(build_app):
    return build_app(CLASSES, PAGES)


def _mix(one, other, percent):
    """``percent`` of the colour ``one`` in ``other``, as the browser mixes them (or lays one over the other)."""
    parts = [(int(one[i:i + 2], 16) * percent + int(other[i:i + 2], 16) * (100 - percent)) / 100 for i in (1, 3, 5)]
    return "#" + "".join(f"{round(part):02x}" for part in parts)


def _light(source, role):
    """The colours ``source`` shows for a role in the light."""
    return re.findall(rf"var\(--bsr-{role}, (#\w{{6}})\)", source)


def test_the_chat_is_readable(app, contrast):
    chat = app.file("components", "AgentComponent.tsx")
    status = re.search(r"const statusStyle.*?\};", chat, re.S).group()
    header = _light(re.search(r"const headerStyle.*?\};", chat, re.S).group(), "raised")[0]
    message = re.search(r"const messageStyle.*?\}\);", chat, re.S).group()
    send = re.search(r"const buttonStyle.*?\};", chat, re.S).group()

    states = [_light(status, role) for role in ("ok", "warn", "danger")]
    assert [len(colours) for colours in states] == [1, 1, 1]
    for (colour,) in states:
        assert contrast(colour, header) >= READABLE, colour
    for style in (message, send):
        assert contrast("#ffffff", _light(style, "primary")[0]) >= READABLE
    # Send while there is no connection: faded, white on blue was 2.32:1, and 2.85:1 in the dark.
    assert "opacity" not in send
    assert contrast(_light(send, "muted")[0], _light(send, "raised")[0]) >= READABLE
    dark = app.file("index.css")
    raised, muted = [re.search(rf"--bsr-{role}: (#\w{{6}});", dark).group(1) for role in ("raised", "muted")]
    assert contrast(muted, raised) >= READABLE


def test_a_text_without_a_colour_follows_the_text_around_it(app, contrast):
    """A fixed grey is faint on a dark part of the design: these read on a light and on a dark one."""
    css = app.file("index.css")
    before_dark = css[:css.index("@media (prefers-color-scheme: dark)")]
    sources = {
        "placeholder": re.search(r"::placeholder \{([^}]*)\}", before_dark).group(1),
        "axes of a radar chart": re.search(r"polar-radius-axis\) \.recharts-text \{([^}]*)\}", before_dark).group(1),
        "to between two dates": re.search(r"<span style=\{\{([^}]*)\}\}>to</span>",
                                          app.file("components", "InputComponents.tsx")).group(1),
        "a chat without messages": re.search(r"messages\.length === 0 && \(\s*<div style=\{\{([^}]*)\}\}",
                                             app.file("components", "AgentComponent.tsx")).group(1),
    }
    for name, source in sources.items():
        share = int(re.search(FOLLOWS_THE_TEXT, source).group(1))
        # The text of a page, that of a dialog, and white on a dark design.
        for text, background in (("#000000", PAGE), ("#1f2937", WHITE), (WHITE, "#0b1026")):
            assert contrast(_mix(text, background, share), background) >= READABLE, (name, text)
        if name in ("axes of a radar chart", "to between two dates", "a chat without messages"):
            assert "var(--bsr-muted, " in source  # the dark keeps its own
    # No more specific than a rule of the design for .recharts-text, which comes later and wins.
    assert "\n:where(.recharts-polar-angle-axis, .recharts-polar-radius-axis) .recharts-text {" in before_dark


def test_the_star_of_a_required_field_is_readable(app, contrast):
    """In the dialogs, which are white in the light."""
    for path in (("components", "table", "TableComponent.tsx"), ("components", "MethodButton.tsx")):
        stars = re.findall(r"<span style=\{\{([^}]*)\}\}>\*</span>", app.file(*path))
        assert stars
        for star in stars:
            assert contrast(_light(star, "danger")[0], WHITE) >= READABLE, path


@pytest.mark.parametrize("section, field", [
    ("", ""), ("background-color:#0b1026", "background-color:#ffffff"), ("background-color:#94a3b8;color:#ffffff", ""),
    ("background-image:linear-gradient(#0b1026,#0b1026)", ""),
])
def test_the_star_of_an_input_block_has_one_colour_on_every_background(build_app, contrast, section, field):
    """The generator cannot tell what is behind it. Mixed with the text around it, it was fainter on dark sections."""
    inputs = [{"type": f"gui-input-{kind.lower()}", "tagName": "div", "attributes": {
        "id": kind, "data-gui-type": kind, "data-label": kind, "data-field-name": kind, "data-required": "true",
        "style": field}} for kind in ("Text", "Checkbox")]
    form = {"type": "gui-form", "tagName": "form", "attributes": {"id": "form", "data-gui-type": "Form"}, "components": [
        {"tagName": "input", "type": "input", "attributes": {"type": "text", "name": "title", "id": "title", "required": True}}]}
    part = {"tagName": "div", "attributes": {"id": "part", "style": section}, "components": [*inputs, form]}
    app = build_app(CLASSES, {"Inputs": [part]})

    star, = set(stars := re.findall(r'<span style=\{\{"color": "([^"]*)"[^}]*\}\}>\*</span>', app.page("Inputs")))
    assert len(stars) == 3
    light, = _light(star, "danger")
    assert min(contrast(light, WHITE), contrast(light, PAGE)) >= READABLE
    # No red reads as well as text on white and on a dark section too: there it is seen as well as a sign has to be
    assert contrast(light, "#0b1026") >= 3
    # In the dark: on the page and its parts, and on a part of the design that stays light
    css = app.file("index.css")
    dark, on_light = re.findall(r"--bsr-danger: (#\w{6});", css)
    for role in ("page", "surface", "raised"):
        assert contrast(dark, re.search(rf"--bsr-{role}: (#\w{{6}});", css).group(1)) >= READABLE
    assert contrast(on_light, WHITE) >= READABLE


def test_the_success_message_of_a_method_is_readable(app, contrast):
    toast = app.file("components", "MethodButton.tsx").split("{/* Success toast */}")[1].split("</div>")[0]

    assert 'color: "var(--bsr-ok, white)"' in toast
    assert contrast(WHITE, _light(toast, "ok-surface")[0]) >= READABLE


def test_the_bar_pointed_at_has_no_light_block_behind_it_in_the_dark(app, contrast):
    css = app.file("index.css")
    dark = css[css.index("@media (prefers-color-scheme: dark)"):]
    role = re.search(r'\.recharts-tooltip-cursor\[fill="#ccc"\] \{\s*fill: var\((--bsr-[\w-]+), #ccc\);', dark).group(1)

    block = re.search(rf"{role}: (#\w{{6}});", dark).group(1)
    assert contrast(block, "#000000") < 2
