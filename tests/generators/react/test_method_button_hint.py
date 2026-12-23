"""The hint of the method buttons that wait for a record stands at the buttons."""
from pathlib import Path

import besser.generators.react as react

CSS = Path(react.__file__).parent / "templates" / "src" / "components" / "MethodButton.css"
HINT = '<span class="method-button-hint">Select a row (book) in the table first</span>'


def test_the_hint_follows_the_buttons_and_not_the_chat_below_them(lay_out):
    """In the library template the chat with an agent shares the row of the buttons: the hint stood under it."""
    row = (f'<button>Lend</button>{HINT}<button>Return</button>{HINT}'
           '<div id="chat" style="width: 100%; height: 400px">Chat</div><button>Later</button>')
    order = lay_out(CSS.read_text(encoding="utf-8"),
                    f'<div style="display: flex; flex-wrap: wrap; gap: 10px">{row}</div>',
                    '[...document.querySelector("div").children].filter(e => e.offsetHeight)'
                    '.map(e => [e.offsetTop, e.offsetLeft, e.id || e.textContent])'
                    '.sort((a, b) => a[0] + a[1] / 1000 - b[0] - b[1] / 1000).map(e => e[2])', width=1000)

    assert order == ["Lend", "Return", "Select a row (book) in the table first", "chat", "Later"]
