"""A string attribute of a generated page holds what the model says, whatever its characters.

It was written as a JSON string. JSX has no backslash escapes: a quote in an agent's name ended the attribute and
``npm run build`` failed, and the page of a class called Café was a route called ``/caf\\u00e9``, which no address
matches: the page stayed blank.
"""
import html
import json
import re

import pytest

from besser.generators.react.page_builder import jsx_attribute

CLASS_NAMES = ["Café", "Straße", "本"]
AWKWARD = ['support"desk', "R&amp;D", "C:\\temp", "two\nlines", "it's {here} <b>", 'Größe "本"']


def _attribute(tag, name):
    """What JSX reads for the attribute ``name`` of ``tag``: a string literal of JavaScript between braces, or the
    text between two quotes as it stands with its HTML entities decoded."""
    expression, text = re.search(rf'\s{name}=(?:\{{("(?:\\.|[^"\\])*")\}}|"([^"]*)")(?=[\s/>])', tag).groups()
    return json.loads(expression) if expression else html.unescape(text)


@pytest.mark.parametrize("value", [*AWKWARD, *CLASS_NAMES, "Orders & Returns"])
def test_an_attribute_holds_its_value(value):
    assert _attribute(f"<X {jsx_attribute('title', value)} />", "title") == value


def test_an_attribute_that_needs_no_escape_is_plain_text():
    assert jsx_attribute("title", "Orders & Returns: Café") == 'title="Orders & Returns: Café"'


@pytest.mark.parametrize("name", AWKWARD)
def test_a_chat_keeps_the_name_and_the_title_of_its_agent(build_app, name):
    app = build_app({"Book": [("title", "str")]}, {"Home": [
        {"type": "agent-component", "attributes": {"id": "chat", "agent-name": name, "agent-title": f"Ask {name}"}}]})
    chat = re.search(r"<AgentComponent [^\n]*", app.page("Home")).group()

    assert (_attribute(chat, "agent-name"), _attribute(chat, "agent-title")) == (name, f"Ask {name}")


def test_the_page_of_a_class_named_outside_ascii_has_a_route_that_its_address_matches(build_app):
    table = {name: [{"type": "table", "attributes": {"id": f"list-{name}", "data-source": f"cls-{name}"}}]
             for name in CLASS_NAMES}
    app = build_app({name: [("title", "str")] for name in CLASS_NAMES}, table)
    source = app.file("App.tsx")

    routes = {_attribute(route, "path"): component
              for route, component in re.findall(r"(<Route [^\n]*element=\{<(\w+)[^\n]*)", source)}
    assert {f"/{name.lower()}" for name in CLASS_NAMES} < set(routes)
    # "/" opens the first page: a redirect to an address without a route renders nothing.
    assert {_attribute(tag, "to") for tag in re.findall(r"<Navigate [^>]*/>", source)} <= set(routes)
    for name in CLASS_NAMES:
        page = app.page(routes[f"/{name.lower()}"])
        assert _attribute(re.search(r"<TableBlock [^\n]*", page).group(), "id") == f"list-{name}"


def test_the_options_of_a_form_keep_their_values(build_app):
    values = ["Größe L", 'the "big" one', "R&amp;D"]
    form = {"tagName": "form", "attributes": {"id": "größen"}, "components": [
        {"tagName": "select", "attributes": {"id": "size", "name": "size"}, "components": [
            {"tagName": "option", "attributes": {"value": value},
             "components": [{"type": "textnode", "content": value}]} for value in values]},
        *({"tagName": "label", "components": [
            {"tagName": "input", "attributes": {"type": "radio", "name": "colour", "value": value}},
            {"type": "textnode", "content": value}]} for value in values)]}
    page = build_app({"Shirt": [("size", "str"), ("colour", "str")]}, {"Home": [form]}).page("Home")

    for tag in ("option", 'input type="radio"'):
        written = [_attribute(line, "value") for line in re.findall(rf"<{tag} [^\n]*", page)]
        assert [value for value in written if value] == values
