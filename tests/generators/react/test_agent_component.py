"""Opening a page with an agent block shows the top of the page.

The block brought the end of its empty message list into view, which scrolled the page down to it.
"""

import json


def test_a_new_message_scrolls_the_message_list_alone(build_app, run_ts):
    app = build_app({"Book": [("title", "str")]}, {"Help": [{"type": "agent-component", "attributes": {"id": "agent"}}]})
    source = app.file("components", "AgentComponent.tsx")

    assert "scrollIntoView" not in source
    begin = source.index("  // Show the newest message")
    effect = source[begin:source.index("}, [messages]);", begin) + len("}, [messages]);")]
    assert run_ts(f"""
const messages = [], calls = [];
const messageListRef = {{ current: {{ scrollHeight: 900, scrollTo: (to) => calls.push(to.top) }} }};
const useEffect = (run) => run();
{effect}
console.log(JSON.stringify(calls));
""") == [900]


def test_a_file_reply_is_text_and_a_link_that_works_or_no_link(build_app, run_ts):
    """React shows no object: a name that was one emptied the whole page."""
    source = build_app({"Book": [("title", "str")]}, {"Help": [{"type": "agent-component", "attributes": {"id": "agent"}}]}) \
        .file("components", "AgentComponent.tsx")
    reader = source[source.index("interface Reply {"):source.index("// Why a chat has no agent")]
    link = "data:application/octet-stream;base64,aGk="
    cases = [
        ({"name": "a.txt", "type": "text/plain", "base64": "aGk="}, {"text": "a.txt", "file": "a.txt", "href": "data:text/plain;base64,aGk="}),
        ({"name": "a.txt", "base64": ""}, {"text": "a.txt", "file": "a.txt", "href": "data:application/octet-stream;base64,"}),
        ({"name": {"en": "a"}, "base64": "aGk="}, {"text": '{"en":"a"}', "file": '{"en":"a"}', "href": link}),
        ({"name": 42, "base64": "aGk="}, {"text": "42", "file": "42", "href": link}),
        ({"base64": "aGk="}, {"text": "file", "file": "file", "href": link}),
        ({"name": "a.txt", "type": {"a": 1}, "base64": "aGk="}, {"text": "a.txt", "file": "a.txt", "href": link}),
        ({"name": "a.txt", "base64": {"b": 1}}, {"text": "The file a.txt cannot be opened here."}),
        ({"name": "a.txt", "base64": 7}, {"text": "The file a.txt cannot be opened here."}),
        ({"name": "a.txt"}, {"text": "The file a.txt cannot be opened here."}),
        ({"id": 1}, {"text": '{"id":1}'}),
        ("a.txt", {"text": "a.txt"}),
    ]

    assert run_ts(f"""{reader}
const messages: any[] = {json.dumps([message for message, _ in cases])};
console.log(JSON.stringify(messages.map((message) => readReply("agent_reply_file", message))));
""") == [shown for _, shown in cases]
