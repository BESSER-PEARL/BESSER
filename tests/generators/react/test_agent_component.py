"""Opening a page with an agent block shows the top of the page.

The block brought the end of its empty message list into view, which scrolled the page down to it.
"""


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
