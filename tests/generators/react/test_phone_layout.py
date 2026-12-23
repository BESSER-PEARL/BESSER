"""On a phone (390 px) every record can be edited and deleted without scrolling sideways, whatever is tapped is
at least 44 x 44 px, and a page opens at its top."""
import re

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
    assert re.search(r"\.table-links a, \.table-scroll td a \{[^}]*min-width: 44px; min-height: 44px;", touch)
    assert 'label:has(input:is([type="checkbox"], [type="radio"])) { min-height: 44px; }' in touch
    # The components that size their own controls take the size from here.
    sizes = _block(css, "elsewhere each uses the fallback it names. */\n@media (max-width: 640px), (pointer: coarse)")
    assert sizes == " :root { --bsr-tap: 44px; } "


def test_a_row_is_a_card_with_its_buttons_in_view(build_app):
    app = build_app(CLASSES, PAGES)
    phone = _block(app.file("components", "table", "TableComponent.css"), "@media (max-width: 640px)")
    table = app.file("components", "table", "TableComponent.tsx")

    assert ".table-scroll table, .table-scroll tbody, .table-scroll tr, .table-scroll td { display: block; }" in phone
    assert re.search(r"td\[data-label\]::before \{ content: attr\(data-label\);", phone)
    assert re.search(r"td\.table-row-buttons \{ position: absolute; top: 6px; right: 4px;", phone)
    assert "data-label={" in table
    assert 'className="table-row-buttons"' in table
    # The header, which holds the sorting and the filters, opens from a button.
    assert ".table-scroll.table-columns-open thead { display: block; }" in phone
    assert "aria-expanded={columnsOpen}" in table and "Sort and filter" in table


def test_the_buttons_of_a_wide_table_cover_it_only_on_a_touch_screen(build_app):
    """Pinned with a mouse too, they lay over the filter of the last column in view, which took no click."""
    css = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.css")
    touch = _block(css, "@media (pointer: coarse)")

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
    assert re.search(r"td\[data-label\] \{ display: flex; align-items: baseline;", phone)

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
