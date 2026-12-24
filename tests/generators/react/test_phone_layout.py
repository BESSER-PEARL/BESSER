"""On a phone (390 px) every record can be edited and deleted without scrolling sideways, whatever is tapped is
at least 44 x 44 px, and a page opens at its top."""
import json
import re

import pytest

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}
PAGES = {"Books": [
    {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book", "action-buttons": "true"}},
    {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Helper"}},
]}


def _block(css, start):
    """The text between the braces that open after ``start``."""
    begin = css.index("{", css.index(start)) + 1
    depth, i = 1, begin
    while depth:
        depth += {"{": 1, "}": -1}.get(css[i], 0)
        i += 1
    return re.sub(r"\s+", " ", css[begin:i - 1])


def test_whatever_is_tapped_is_big_enough(build_app):
    css = build_app(CLASSES, PAGES).file("index.css")
    touch = _block(css, "@media (max-width: 640px), (pointer: coarse)")

    assert "button, input, select, textarea, summary { min-width: 44px; min-height: 44px; }" in touch
    links = re.search(r":is\(([^{]*)\) a \{([^}]*)\}", touch)
    # A menu of the design system had links of 37 x 18 px.
    assert links.group(1).split(", ") == ["nav", "form", ".app-container > footer", ".table-links", ".table-scroll td"]
    assert "min-width: 44px; min-height: 44px;" in links.group(2)
    assert 'label:has(input:is([type="checkbox"], [type="radio"])) { min-height: 44px; }' in touch
    # The components that size their own controls take the size from here.
    sizes = _block(css, "elsewhere each uses the fallback it names. */\n@media (max-width: 640px), (pointer: coarse)")
    assert sizes == " :root { --bsr-tap: 44px; } "


def test_a_link_that_is_big_enough_keeps_the_spaces_between_its_words(build_app):
    """"Read <b>more</b> here" was shown as "Readmorehere": the parts of a flex box have no spaces between them."""
    css = build_app(CLASSES, PAGES).file("index.css")
    link = re.search(r"\) a \{([^}]*)\}", _block(css, "@media (max-width: 640px), (pointer: coarse)")).group(1)

    assert "display: inline-block; align-content: center;" in link
    assert "white-space-collapse: preserve;" in link  # the space at its end: "<a>the list </a>of"


def test_a_row_is_a_card_with_its_buttons_in_view(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")
    table = app.file("components", "table", "TableComponent.tsx")

    assert ".table-scroll table, .table-scroll tbody, .table-scroll tr, .table-scroll td { display: block; }" in phone
    assert re.search(r"td\[data-label\]::before \{ content: attr\(data-label\);", phone)
    assert "position:" not in phone  # everything in the flow of the card
    assert "data-label={" in table
    assert 'className="table-row-buttons"' in table
    # The header, which holds the sorting and the filters, opens from a button.
    assert ".table-scroll.table-columns-open thead { display: block; }" in phone
    assert "aria-expanded={columnsOpen}" in table and "Sort and filter" in table


def _inline(tag):
    """The ``style={{...}}`` of a JSX tag as an HTML style attribute."""
    return "; ".join(f"{re.sub('[A-Z]', lambda upper: '-' + upper.group().lower(), name)}: {value}"
                     for name, value in re.findall(r'(\w+): "([^"]*)"', tag))


@pytest.mark.parametrize("width", [36, 60, 80, 300])
def test_edit_and_delete_are_in_reach_in_a_card_of_any_width(build_app, jsx, lay_out, width):
    """Placed from the right edge of the card, Edit lay left of a card narrower than both buttons, where nothing
    scrolls to: the side menu of the bundled Library project left its tables 36 px, and no book could be edited."""
    app = build_app(CLASSES, PAGES)
    table = app.file("components", "table", "TableComponent.tsx")
    cell = jsx(table, "td", 'className="table-row-buttons"')
    row = table[table.index(cell) + len(cell):]
    button = f'<button style="{_inline(jsx(row, "button"))}"><svg width="16" height="16"></svg></button>'
    css = app.file("index.css") + app.file("components", "table", "TableComponent.css")

    card, buttons = lay_out(css, f"""<div style="width: {width}px"><div class="table-scroll"><table><tbody><tr>
<td class="table-value" data-label="Title" style="padding: 10px 12px"><span>Sketch of the Analytical Engine</span></td>
<td class="table-row-buttons" style="{_inline(cell)}"><div style="{_inline(jsx(row, "div"))}">{button}{button}</div></td>
</tr></tbody></table></div></div>""", """(() => {
const box = (e) => { const { left, right, top, width, height } = e.getBoundingClientRect(); return { left, right, top, width, height }; };
const card = document.querySelector(".table-scroll");
return [{ ...box(card), scrolls: card.scrollWidth > card.clientWidth }, [...document.querySelectorAll("button")].map(box)]; })()""")

    assert card["width"] == width and len(buttons) == 2
    for box in buttons:
        assert box["width"] >= 44 and box["height"] >= 44
        assert box["left"] >= card["left"]
        assert box["right"] <= card["right"] or width < 44  # narrower than one button: its first 36 px are in view
    assert card["scrolls"] == (width < 44)
    # Side by side where both fit, or else one below the other.
    assert (buttons[0]["top"] == buttons[1]["top"]) == (width >= 2 * 44 + 2)


def test_a_narrow_card_keeps_its_width_for_the_values(build_app):
    """With 12 px on both sides of the card and of each value, a value of the Library had 12 px: one letter a line."""
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")

    assert "padding: 4px min(12px, 4%) !important;" in _block(phone, ".table-scroll .table-value {")
    assert "flex: 0 1 116px;" in _block(phone, "td[data-label]::before")  # and a long label breaks, too
    assert "--bsr-table-padding: min(12px, 4%);" in app.file("index.css")


def test_a_table_without_its_header_shows_its_values_in_full(build_app):
    """Only a cell with a label could wrap and take the width of its card, and a table without a header has no
    labels: its first value was cut."""
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")
    table = app.file("components", "table", "TableComponent.tsx")

    assert re.search(r"\.table-scroll td \{ white-space: normal !important; \}", phone)
    assert "max-width: none !important;" in _block(phone, ".table-scroll .table-value {")
    assert re.findall(r"\[data-label\][^{]*", phone) == ["[data-label]::before "]  # a label is all that needs one
    cells = re.findall(r"<td\b[^>]*?data-label=", table)
    assert len(cells) == 2 and all('className="table-value"' in cell for cell in cells)


def test_a_value_goes_below_its_label_where_it_has_no_room_beside_it(build_app):
    """At 320 px the label left the first value 24 px: it broke every two or three letters."""
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")

    assert "flex-wrap: wrap;" in _block(phone, ".table-scroll .table-value {")
    assert re.search(r"\.table-value > \* \{ flex: 1 1 80px; min-width: 0; \}", phone)
    # A bare text is no element: no rule could give it that width.
    assert "<span>{formatValue(cellValue, column.type)}</span>" in app.file("components", "table", "TableComponent.tsx")


def test_a_refused_delete_is_shown_also_from_the_last_row(build_app, run_ts, ts_function):
    """The reason is above the rows. Five cards down it was 546 px above the screen: as if nothing had happened."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    assert re.search(r'ref=\{rowActionErrorRef\}\s*role="alert"', table)
    assert "remove: deleteRow," in table  # a delete button elsewhere on the page takes the same way
    begin = table.index("  useEffect(() => {\n    if (rowActionError)")
    shows_message = table[begin:table.index("}, [rowActionError]);\n", begin) + len("}, [rowActionError]);\n")]

    steps = run_ts("""
const API_BASE_URL = "", getEndpoint = () => "/book/", getRowId = (row: any) => row.id, recordNames = () => ({});
const nameRecords = (text: string) => text, notifyDataChanged = () => {};
const axios = { isAxiosError: () => true, delete: async (url: string) => {
  if (url !== "/book/9/") throw { response: { data: { detail: "Cannot delete it" } } }; } };
console.error = () => {};
let rowActionError = "", before = "", scrolled: any[] = [];
const rowActionErrorRef = { current: { scrollIntoView: (options: any) => scrolled.push(options) } };
const useEffect = (run: () => void, [now]: string[]) => { if (now !== before) { before = now; run(); } };
const render = () => {
""" + shows_message + """
};
const setRowActionError = (message: string) => { rowActionError = message; render(); };
""" + ts_function(table, "  const deleteRow = async (") + """
const steps: any[] = [];
for (const id of [5, 5, 9]) { await deleteRow({ id }); steps.push([rowActionError, scrolled.length]); }
console.log(JSON.stringify([steps, scrolled[0]]));
""", name="snippet.mts")

    # The same refusal a second time is shown again; a delete that works moves nothing and takes the message away.
    assert steps == [[["Cannot delete it", 1], ["Cannot delete it", 2], ["", 2]], {"block": "nearest"}]


def test_the_buttons_of_a_wide_table_cover_it_only_on_a_touch_screen(build_app):
    """Pinned with a mouse too, they lay over the filter of the last column in view, which took no click."""
    css = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.css")
    touch = _block(css, "@media (pointer: coarse) and (width > 640px)")  # on a phone the rows are cards

    assert re.search(r"\.table-scroll td\.table-row-buttons \{ position: sticky; right: 0;", touch)
    assert css.count("position: sticky") == 1  # nowhere else, and not the header, which holds the filters
    # What they cover ends at a line. A browser draws no shadow on a cell of a table with collapsed borders.
    assert "background: linear-gradient(var(--bsr-border, #cbd5e1) 0 0) left / 1px 100% no-repeat;" in touch
    assert "box-shadow" not in touch


def test_the_labels_of_a_card_read_on_a_selected_and_a_touched_row(build_app, contrast):
    app = build_app(CLASSES, PAGES)
    label = _block(app.file("components", "table", "TableComponent.css"), "td[data-label]::before")
    colour = re.search(r"color: var\(--bsr-muted, (#\w{6})\)", label).group(1)
    table = app.file("components", "table", "TableComponent.tsx")
    rows = [re.search(pattern, table).group(1) for pattern in (
        r'isSelected \? "var\(--bsr-selected, (#\w{6})\)"', r'style\.backgroundColor = "var\(--bsr-raised, (#\w{6})\)"')]

    for row in rows:
        assert contrast(colour, row) >= 4.5, row


def test_a_label_is_level_with_its_value_and_a_checkbox_in_line_with_the_fields(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")
    # The link or button of an extension column is 44 px high: its label lay above it.
    assert re.search(r"\.table-value \{ display: flex; flex-wrap: wrap; align-items: baseline;", phone)

    assert _block(phone, ".table-scroll .table-value a {").strip() == "baseline-source: first;"  # of several lines, too

    touch = _block(app.file("index.css"), "@media (max-width: 640px), (pointer: coarse)")
    control, box = re.findall(r'input:is\(\[type="checkbox"\], \[type="radio"\]\)(?:::before)? \{([^}]*)\}', touch)[:2]
    # In the middle of its 44 px, the 20 px box lay 12 px to the right of the fields.
    assert "width: 20px;" in box and "margin-right: 24px;" in box
    assert "margin-right: -24px;" in control  # its label keeps its place beside the box


def test_the_legend_of_a_chart_can_be_tapped(build_app):
    app = build_app(CLASSES, {"Charts": [{"type": f"{kind}-chart", "attributes": {"id": kind}} for kind in ("bar", "line", "radar")]})

    for kind in ("Bar", "Line", "Radar"):
        chart = app.file("components", "charts", f"{kind}ChartComponent.tsx")
        assert re.search(r"""minHeight: ["']var\(--bsr-tap, auto\)["'],\s*minWidth: ["']var\(--bsr-tap, auto\)["']""", chart), kind


def test_a_form_has_one_column_and_its_dialog_fits(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("index.css"), "}\n}\n@media (max-width: 640px)")
    assert "--bsr-form-columns: 1;" in phone and "--bsr-control-text: 16px;" in phone

    assert "var(--bsr-form-columns, " in app.file("components", "table", "TableComponent.tsx")
    for path in (("table", "TableComponent.tsx"), ("table", "ColumnFilter.tsx"), ("MethodButton.tsx",)):
        widths = re.findall(r"\bminWidth: [\"'](\d+)px[\"']", app.file("components", *path))
        assert all(int(width) <= 320 for width in widths), (path, widths)


def test_a_chat_scrolls_its_messages_not_the_page(build_app):
    """A new message called scrollIntoView, also when the page opened: a page with a table above a chat
    opened at the chat."""
    chat = build_app(CLASSES, PAGES).file("components", "AgentComponent.tsx")

    assert "scrollIntoView(" not in chat
    assert "messagesRef.current?.scrollTo({ top: messagesRef.current.scrollHeight" in chat
    assert "<div ref={messagesRef} style={messagesStyle}>" in chat


# Minimum widths that fit a screen of 390 px: (the styles from the outermost part to the one with it, its width there)
FITTING = {
    "in_a_centred_card": (["display:flex;justify-content:center", "padding:16px", "min-width:300px"], 300),
    "in_an_inline_block": (["display:inline-block;padding:16px", "min-width:300px"], 300),
    "a_menu_below_a_small_button": (["position:relative;width:74px;margin-left:120px",
                                     "position:absolute;min-width:220px"], 220),
    "beyond_the_padding": (["padding:0 66px", "min-width:300px"], 300),
    "centred_beyond_the_padding": (["padding:0 66px", "display:flex;flex-direction:column;align-items:center",
                                    "min-width:340px"], 340),
    "in_a_box_that_scrolls": (["margin:0 66px;overflow-x:auto", "min-width:340px"], 340),
}


def _nested(name, styles):
    """Parts in each other, one per style. The innermost has the id ``name``."""
    part = {"type": "textnode", "content": "Find your way"}
    for depth, style in enumerate(reversed(styles)):
        part = {"tagName": "div", "attributes": {"id": f"{name}-{depth}" if depth else name, "style": style},
                "components": [part]}
    return part


def _as_html(page):
    """The parts of a generated page as HTML."""
    def style(match):
        return 'style="' + "; ".join(f"{re.sub('[A-Z]', lambda upper: '-' + upper.group().lower(), name)}: {value}"
                                     for name, value in json.loads(match.group(1)).items()) + '"'
    body = page[page.index("<div"):page.index("<PageExtras")]
    return re.sub(r'\{"([^"]*)"\}', r"\1", re.sub(r"style=\{(\{.*?\})\}", style, body, flags=re.S))


def test_a_part_with_a_minimum_width_is_no_wider_than_a_phone(build_app, lay_out):
    """A block of the bundled Museum project is at least 340 px wide, inside a padding of 66 px: the page was 406 px
    wide on a screen of 390. Limited to a percentage of its parent, a chart in a centred card had 62 of its 300 px."""
    app = build_app(CLASSES, {name: [_nested(name, styles)] for name, styles in {
        **{name: styles for name, (styles, _) in FITTING.items()},
        "over": ["padding:0 66px", "min-width:340px"], "narrow": ["width:200px", "min-width:340px"]}.items()})

    def widths(name, screen=390):
        """The width of the part ``name``, and that of its page."""
        page = app.page("".join(word.capitalize() for word in name.split("_")))
        measure = f'[document.getElementById("{name}").offsetWidth, document.documentElement.scrollWidth]'
        return lay_out(app.file("index.css"), _as_html(page), measure, width=screen)

    assert widths("over") == [390 - 66, 390]
    assert {name: widths(name) for name in FITTING} == {name: [width, 390] for name, (_, width) in FITTING.items()}
    # On a wider screen it keeps its width, also in a box that is narrower.
    assert widths("narrow", screen=1000)[0] == 340


@pytest.mark.parametrize("around, style, expected", [
    ("padding:0 66px", "min-width:340px", "min(340px, 100vw - 66px)"),
    ("padding:4px 66px 4px 20px", "min-width:340px;margin-left:10px", "min(340px, 100vw - 30px)"),
    ("margin:0 40px;border:2px solid red;padding-left:8px", "min-width:300px", "min(300px, 100vw - 50px)"),
    ("padding:0 16px", "min-width:300px", "300px"),  # fits every phone
    ("padding:0 66px", "min-width:800px", "800px"),  # made to scroll in its own box
    ("padding:0 66px", "min-width:20rem", "20rem"),
])
def test_a_minimum_width_is_limited_by_the_screen_not_by_the_parent(build_app, jsx, around, style, expected):
    page = build_app(CLASSES, {"Visit": [_nested("part", [around, style]), _nested("after", ["min-width:340px"])]}).page("Visit")

    assert re.search(r'"minWidth": "([^"]*)"', jsx(page, "div", 'id="part"')).group(1) == expected
    # What is left of a part is not left of the one after it.
    assert '"min(340px, 100vw - 0px)"' in jsx(page, "div", 'id="after"')


@pytest.mark.parametrize("width", [390, 1366])
def test_the_buttons_an_extension_adds_to_a_row_do_not_touch(build_app, jsx, lay_out, width):
    app = build_app(CLASSES, PAGES)
    table = app.file("components", "table", "TableComponent.tsx")
    cell = jsx(table, "td", 'className="table-row-actions"')
    inside = table[table.index(cell) + len(cell):]
    assert re.match(r"\s*<div>\s*\{resolvedOptions\.rowActions\.map\(", inside)
    buttons = "".join(f"<button>{label}</button>" for label in ("Archive", "Send reminder to the customer", "Copy", "Print"))
    css = app.file("index.css") + app.file("components", "table", "TableComponent.css")

    boxes = lay_out(css, f'<div class="table-scroll"><table><tbody><tr><td class="table-row-actions" '
                         f'style="{_inline(cell)}"><div>{buttons}</div></td></tr></tbody></table></div>', """
[...document.querySelectorAll("button")].map((e) => { const { left, right, top, bottom } = e.getBoundingClientRect(); return [left, right, top, bottom]; })
""", width=width)

    assert all(0 <= left and right <= width for left, right, _, _ in boxes)
    for before, after in zip(boxes, boxes[1:]):
        assert after[0] - before[1] >= 8 or after[2] - before[3] >= 8, (before, after)
