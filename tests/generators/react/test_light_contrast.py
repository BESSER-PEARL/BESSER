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


def test_the_star_of_a_required_field_is_readable(build_app, contrast):
    def fields(place):
        return [{"type": f"gui-input-{kind.lower()}", "tagName": "div", "attributes": {
            "id": f"{place}{kind}", "data-gui-type": kind, "data-label": kind, "data-field-name": f"{place}{kind}",
            "data-required": "true",
        }} for kind in ("Text", "Checkbox")]
    dark = {"tagName": "div", "attributes": {"style": "background-color:#0b1026"}, "components": fields("dark")}
    page = build_app(CLASSES, {**PAGES, "Inputs": [dark, *fields("page")]}).page("Inputs")

    # The text of the label is always #374151. The star is not in that colour but in the one of the text around the
    # field, so it takes 25% of a light text in a dark part of the design.
    labels = re.findall(r"<label [^>]*style=\{\{([^}]*)\}\}>(.*?)</label>", page, re.S)
    assert len(labels) == 4
    stars = []
    for style, content in labels:
        assert '"color"' not in style
        text, star = re.findall(r'<span style=\{\{"color": "([^"]*)"[^}]*\}\}>', content)
        assert text == "#374151"
        stars.append(star)
    for star in stars[2:]:
        colour, share = re.search(r"color-mix\(in srgb, (#\w{6}) (\d+)%, currentColor\)", star).groups()
        for text, background in (("#000000", PAGE), ("#1f2937", WHITE), (WHITE, "#0b1026")):
            readable = contrast(_mix(colour, text, int(share)), background)
            assert readable >= max(READABLE, contrast("#ef4444", background)), (text, background)
    # A dark background may have no light text around the field: a mix with black was 3.08:1 there.
    assert stars[:2] == ["#ef4444"] * 2 and contrast("#ef4444", "#0b1026") >= READABLE

    app = build_app(CLASSES, PAGES)
    for path in (("components", "table", "TableComponent.tsx"), ("components", "MethodButton.tsx")):
        stars = re.findall(r"<span style=\{\{([^}]*)\}\}>\*</span>", app.file(*path))
        assert stars
        for star in stars:
            assert contrast(_light(star, "danger")[0], WHITE) >= READABLE, path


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
