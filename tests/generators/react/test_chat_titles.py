"""The chats of an app say which agent they talk to.

Both chats of an app with two agents were headed "BESSER Agent", the title the web editor gives every chat.
"""
import json
import re

import pytest

from besser.BUML.metamodel.gui import DEFAULT_AGENT_TITLE

CLASSES = {"Book": [("title", "str")]}


def _chat(agent, **title):
    return {"type": "agent-component",
            "attributes": {"id": f"chat-{agent}", "agent-name": agent, **{f"agent-{key}": title[key] for key in title}}}


def _titles(app, *pages):
    """The title of each chat of ``pages``, by the name of its agent."""
    source = "".join(app.page(page) for page in pages)
    return dict(re.findall(r'<AgentComponent [^\n]*agent-name="([^"]*)" agent-title="([^"]*)"', source))


# The editor saves its title with the chat, so a chat its user has not titled comes with that one.
@pytest.mark.parametrize("untitled", [{}, {"title": ""}, {"title": DEFAULT_AGENT_TITLE}], ids=["none", "empty", "editor"])
def test_two_chats_without_a_title_show_the_names_of_their_agents(build_app, untitled):
    app = build_app(CLASSES, {"Home": [_chat("Welcome", **untitled), _chat("Library Agent", **untitled)]})

    assert _titles(app, "Home") == {"Welcome": "Welcome", "Library Agent": "Library Agent"}


def test_chats_on_two_pages_or_inside_a_container_are_told_apart_too(build_app):
    app = build_app(CLASSES, {"Home": [{"tagName": "div", "components": [_chat("Welcome")]}],
                              "Help": [_chat("Research")]})

    assert _titles(app, "Home", "Help") == {"Welcome": "Welcome", "Research": "Research"}


def test_a_chat_with_a_title_keeps_it(build_app):
    app = build_app(CLASSES, {"Home": [_chat("Welcome", title="Ask us anything"), _chat("Research")]})

    assert _titles(app, "Home") == {"Welcome": "Ask us anything", "Research": "Research"}


def test_the_only_chat_of_an_app_keeps_what_it_shows(build_app):
    app = build_app(CLASSES, {"Home": [_chat("Welcome", title=DEFAULT_AGENT_TITLE)]})

    assert _titles(app, "Home") == {"Welcome": "BESSER Agent"}


@pytest.mark.parametrize("name", ["Welcome", "customer_support_assistant_for_the_library"])
def test_the_name_of_an_agent_fits_a_phone(build_app, lay_out, name):
    """A name is one long word, and the heading of the chat reached out of a screen 390 px wide."""
    chat = build_app(CLASSES, {"Home": [_chat(name), _chat("Research")]}).file("components", "AgentComponent.tsx")
    header, status = (re.search(rf"const {part}Style: CSSProperties = (\{{.*?\n  \}});", chat, re.DOTALL).group(1)
                      for part in ("header", "status"))
    inner, icon, title = re.search(r"<div style=\{headerStyle\}>\s*<div style=\{(\{.*?\})\}>\s*<img.*?style=\{(\{.*?\})\}"
                                   r"\s*/>\s*<h3 style=\{(\{.*?\})\}>", chat, re.DOTALL).groups()
    body = f"""<main></main><script>
      const isConnected = false, isConnecting = true, whyNoAgent = undefined;
      const element = (tag, style, ...children) => {{
        const made = Object.assign(document.createElement(tag), {{ textContent: "" }});
        Object.assign(made.style, style);
        made.append(...children);
        return made;
      }};
      document.querySelector("main").append(element("div", {header},
        element("div", {inner}, element("img", {icon}), element("h3", {title}, {json.dumps(name)})),
        element("div", {status}, "Connecting...")));
    </script>"""

    width, icon_width = lay_out("body { margin: 0; font-family: sans-serif }", body,
                                "[document.documentElement.scrollWidth, document.querySelector('img').offsetWidth]")
    assert (width, icon_width) == (390, 32)
