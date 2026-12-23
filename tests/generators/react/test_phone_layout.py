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


def test_no_component_sizes_a_control_below_a_finger(build_app):
    """An inline minimum wins over the rule above: a component that gives a control one reads --bsr-tap."""
    app = build_app(CLASSES, PAGES)
    for path in (("table", "TableComponent.tsx"), ("table", "ColumnFilter.tsx"), ("table", "ColumnSort.tsx"),
                 ("MethodButton.tsx",), ("runtime", "ReadAloud.tsx"), ("AgentComponent.tsx",)):
        source = app.file("components", *path)
        for control in re.findall(r"<(?:button|input|select|textarea)\b.*?(?:/>|>\s*\n)", source, flags=re.S):
            fixed = [int(size) for size in re.findall(r"\bmin(?:Width|Height): [\"'](\d+)px[\"']", control)]
            assert all(size >= 44 for size in fixed), (path, control)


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


def test_a_row_keeps_its_buttons_in_view_in_a_table_wider_than_its_card(build_app):
    css = build_app(CLASSES, PAGES).file("components", "table", "TableComponent.css")

    assert "position: sticky; right: 0;" in _block(css, ".table-scroll .table-row-buttons")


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
