"""On a phone (390 px) every record can be edited and deleted without scrolling sideways, whatever is tapped is
at least 44 x 44 px, and a page opens at its top."""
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


def test_what_is_tapped_in_a_page_is_big_enough(build_app, lay_out):
    """Inside the pages the reset of layer base is taken back, and with it went a size that was set in that layer."""
    css = build_app(CLASSES, PAGES).file("index.css")
    sizes = lay_out(css, """<div class="app-container"><div class="app-main"><div>
<nav><a href="#">Go</a></nav><button>Ok</button><input type="checkbox"><button style="min-height: 20px">Own</button>
</div></div></div>""", """[...document.querySelectorAll("nav a, button, input")].map((e) => {
const { width, height } = e.getBoundingClientRect(); return [width, height]; })""")

    link, button, box, own = sizes
    assert all(side >= 44 for side in [*link, *button, *box])
    assert own[1] < 44  # a size of the design stays


def test_a_link_that_is_big_enough_keeps_the_spaces_between_its_words(build_app):
    """"Read <b>more</b> here" was shown as "Readmorehere": the parts of a flex box have no spaces between them."""
    css = build_app(CLASSES, PAGES).file("index.css")
    link = re.search(r"\) a \{([^}]*)\}", _block(css, "@media (max-width: 640px), (pointer: coarse)")).group(1)

    assert "display: inline-block; align-content: center;" in link
    assert "white-space-collapse: preserve;" in link  # the space at its end: "<a>the list </a>of"


def test_a_row_is_a_card_with_its_buttons_in_view(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px) {")
    table = app.file("components", "table", "TableComponent.tsx")

    assert ".table-scroll :is(table, tbody, tr, td, th) { display: block; width: auto; }" in phone
    assert re.search(r"td\[data-label\]::before \{ content: attr\(data-label\);", phone)
    assert re.findall("position: [a-z]+", phone) == ["position: static"]  # everything in the flow of the card
    assert "data-label={" in table
    assert '<td className="table-actions">' in table
    # The header, which holds the sorting and the filters, opens from a button.
    assert ".table-scroll.table-columns-open thead { display: block;" in phone
    assert "aria-expanded={columnsOpen}" in table and "Sort and filter" in table


@pytest.mark.parametrize("width", [36, 60, 80, 300])
def test_edit_and_delete_are_in_reach_in_a_card_of_any_width(build_app, lay_out, width):
    """Placed from the right edge of the card, Edit lay left of a card narrower than both buttons, where nothing
    scrolls to: the side menu of the bundled Library project left its tables 36 px, and no book could be edited."""
    app = build_app(CLASSES, PAGES)
    button = '<button><svg width="16" height="16"></svg></button>'
    css = app.file("index.css") + app.file("components", "table", "TableComponent.css")

    card, buttons = lay_out(css, f"""<div style="width: {width}px"><div class="table-scroll"><table><tbody><tr>
<td class="table-cell" data-label="Title"><div>Sketch of the Analytical Engine</div></td>
<td class="table-actions"><div>{button}{button}</div></td>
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
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px) {")

    assert "padding: 4px min(14px, 4%);" in _block(phone, ".table-scroll .table-cell {")
    assert "flex: 0 1 116px;" in _block(phone, "td[data-label]::before")  # and a long label breaks, too
    assert "--bsr-table-padding: min(12px, 4%);" in app.file("index.css")


def test_a_table_without_its_header_shows_its_values_in_full(build_app):
    """Only a cell with a label could wrap and take the width of its card, and a table without a header has no
    labels: its first value was cut."""
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px) {")
    table = app.file("components", "table", "TableComponent.tsx")

    cell = _block(phone, ".table-scroll .table-cell {")
    assert "white-space: normal;" in cell and "max-width: none;" in cell
    assert re.findall(r"\[data-label\][^{]*", phone) == ["[data-label]::before "]  # a label is all that needs one
    cells = re.findall(r"<td\b[^>]*?data-label=", table)
    assert len(cells) == 2 and all('table-cell' in cell for cell in cells)


def test_a_value_goes_below_its_label_where_it_has_no_room_beside_it(build_app):
    """At 320 px the label left the first value 24 px: it broke every two or three letters."""
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px) {")

    assert "flex-wrap: wrap;" in _block(phone, ".table-scroll .table-cell {")
    assert re.search(r"\.table-cell > \* \{ flex: 1 1 80px; min-width: 0; \}", phone)
    # A bare text is no element: no rule could give it that width.
    assert re.search(r"<div>\{getCellText\(row, column\)[^\n]* : values\}</div>", app.file("components", "table", "TableComponent.tsx"))


def test_a_refused_delete_is_shown_also_from_the_last_row(build_app, run_ts, ts_function):
    """The reason is above the rows. Five cards down it was 546 px above the screen: as if nothing had happened."""
    table = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.tsx")
    assert re.search(r'ref=\{rowActionErrorRef\}\s*role="alert"', table)
    assert "remove: deleteRow," in table  # a delete button elsewhere on the page takes the same way
    begin = table.index("  useEffect(() => {\n    if (rowActionError)")
    shows_message = table[begin:table.index("}, [rowActionError]);\n", begin) + len("}, [rowActionError]);\n")]

    steps = run_ts("""
const API_BASE_URL = "", getEndpoint = () => "/book/", getRowId = (row: any) => row.id, recordNames = () => ({});
const nameRecords = (text: string) => text, notifyDataChanged = () => {}, closeSaved = () => {}, errorText = (err: any) => err.response.data.detail;
const relation: any = undefined, rowTypeField = undefined, recordQuery = () => "";
const axios = { delete: async (url: string) => {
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


def test_the_buttons_of_a_wide_table_do_not_cover_its_filters(build_app, lay_out):
    """Pinned in the header too, they lay over the filter of the last column in view, which took no click."""
    app = build_app(CLASSES, PAGES)
    css = app.file("index.css") + app.file("components", "table", "TableComponent.css")
    header = '<th style="min-width: 300px"><button style="float: right">Filter</button></th>'

    hit, buttons_in_view = lay_out(css, f"""<div class="table-scroll" style="width: 700px"><table><thead>
<tr class="table-header">{header}{header}<th style="min-width: 80px"><button>Filter</button></th><th class="table-actions"></th></tr></thead>
<tbody><tr class="table-row"><td>One</td><td>Two</td><td>Three</td>
<td class="table-actions"><div><button>Edit</button><button>Delete</button></div></td></tr></tbody></table></div>""", """(() => {
const box = document.querySelector(".table-scroll").getBoundingClientRect();
const last = document.querySelectorAll("th button")[2].getBoundingClientRect();
const remove = document.querySelector(".table-row").lastElementChild.getBoundingClientRect();
return [document.elementFromPoint(last.left + 5, last.top + 5).tagName, remove.right <= box.right + 1 && remove.left < last.right];
})()""", width=800)

    assert hit == "BUTTON"
    assert buttons_in_view  # over the end of the row


def test_the_labels_of_a_card_read_on_a_selected_and_a_touched_row(build_app, contrast):
    app = build_app(CLASSES, PAGES)
    label = _block(app.file("components", "table", "TableComponent.css"), "td[data-label]::before")
    colour = re.search(r"color: var\(--ds-muted, var\(--bsr-muted, (#\w{6})\)\)", label).group(1)
    css = app.file("components", "table", "TableComponent.css")
    for state in (".table-row:hover", '.table-row[aria-selected="true"]'):
        mixed, share = re.search(r", (#\w{6})\) (\d+)%, var\(--ds-surface, #ffffff\)", _block(css, state)).groups()
        row = "#" + "".join(f"{round(255 - (255 - int(mixed[i:i + 2], 16)) * int(share) / 100):02x}" for i in (1, 3, 5))
        assert contrast(colour, row) >= 4.5, state


def test_a_label_is_level_with_its_value_and_a_checkbox_in_line_with_the_fields(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px) {")
    # The link or button of an extension column is 44 px high: its label lay above it.
    assert re.search(r"\.table-cell \{ display: flex; flex-wrap: wrap; align-items: baseline;", phone)

    assert _block(phone, ".table-scroll .table-cell a {").strip() == "baseline-source: first;"  # of several lines, too

    touch = _block(app.file("index.css"), "@media (max-width: 640px), (pointer: coarse)")
    control, box = re.findall(r'input:is\(\[type="checkbox"\], \[type="radio"\]\)(?:::before)? \{([^}]*)\}', touch)[:2]
    # In the middle of its 44 px, the 20 px box lay 12 px to the right of the fields.
    assert "width: 20px;" in box and "margin-right: 24px;" in box
    assert "margin-right: -24px;" in control  # its label keeps its place beside the box


def test_a_ticked_box_has_the_main_colour_of_the_theme(build_app, lay_out):
    css = build_app(CLASSES, PAGES).file("index.css")
    measure = 'getComputedStyle(document.querySelector("input"), "::before").backgroundColor'

    for theme, colour in (("", "rgb(37, 99, 235)"), (":root { --ds-primary: #1f6b47; }", "rgb(31, 107, 71)")):
        assert lay_out(css + theme, '<label><input type="checkbox" checked>Returned</label>', measure, width=390) == colour


def test_the_tick_of_a_box_has_the_colour_that_reads_on_the_main_colour(build_app, lay_out):
    """A white tick did not show on the light main colour of a theme."""
    css = build_app(CLASSES, PAGES).file("index.css")
    measure = """[...document.querySelectorAll("input")].map((input) => {
      const tick = getComputedStyle(input, "::after");
      return tick.content === "none" ? null : [tick.borderRightColor, tick.borderBottomColor]; })"""
    boxes = '<label><input type="checkbox" checked>Returned</label><label><input type="checkbox">Lost</label>'

    for theme, colour in (("", "rgb(255, 255, 255)"),
                          (":root { --ds-primary: #fde047; --ds-on-primary: #1c1917; }", "rgb(28, 25, 23)")):
        assert lay_out(css + theme, boxes, measure, width=390) == [[colour, colour], None]


def test_the_legend_of_a_chart_can_be_tapped(build_app):
    app = build_app(CLASSES, {"Charts": [{"type": f"{kind}-chart", "attributes": {"id": kind}} for kind in ("bar", "line", "radar")]})

    frame = app.file("components", "charts", "ChartFrame.tsx")
    assert '...(onToggle && { minWidth: "var(--bsr-tap, auto)", minHeight: "var(--bsr-tap, auto)" })' in frame
    for kind in ("Bar", "Line", "Radar"):
        assert "onToggle=" in app.file("components", "charts", f"{kind}ChartComponent.tsx"), kind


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
    assert "list?.scrollTo({ top: list.scrollHeight" in chat
    assert "<div ref={messageListRef} style={messagesStyle}>" in chat


def _inline(tag):
    """The ``style={{...}}`` of a JSX tag as an HTML style attribute."""
    return "; ".join(f"{re.sub('[A-Z]', lambda upper: '-' + upper.group().lower(), name)}: {value}"
                     for name, value in re.findall(r'(\w+): "([^"]*)"', tag))


def test_a_chart_beside_a_side_menu_keeps_its_minimum_width(build_app):
    """Limited to what the menu left of the screen, a chart had 126 of its 300 px, with nothing to swipe to."""
    chart = {"type": "bar-chart", "attributes": {"id": "sales", "style": "min-width:300px"}}
    page = build_app(CLASSES, {"Sales": [
        {"tagName": "div", "attributes": {"id": "menu", "style": "position:absolute;width:240px"}},
        {"tagName": "div", "attributes": {"id": "content", "style": "margin-left:240px;padding:24px"},
         "components": [chart]}]}).page("Sales")

    assert re.findall(r'"minWidth": "([^"]*)"', page) == ["300px"]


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
