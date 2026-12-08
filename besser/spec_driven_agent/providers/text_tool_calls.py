"""Tool calls a model wrote into its reply text instead of the tool-call channel.

Seen on the free tier from 2026-11-26 to 2026-12-08 (5 runs, editor and experimental):
an assistant text turn ended with ``<invoke name="test_api">`` and the arguments
as XML-like tags. Text is never executed, so the call was lost and the markup
streamed into the run card. The markup is not parsed back into a call: the
recorded samples have mismatched tags and every value is a string, so the
orchestrator asks the model to send the call again instead.

Keyed on the markup, not on a model or provider name.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# An opening ``<invoke name=...`` or a closing ``</invoke>``: either one means
# tool-call markup reached the reply text. One run showed only the closing tail.
_MARKUP = re.compile(r"<invoke\s+name\s*=|</invoke\s*>")
_INVOKED = re.compile(r"""<invoke\s+name\s*=\s*["']?([^"'\s>]+)""")
# The markup's leading delimiter token sticks to the last word (``scenario.]<]...[>[``):
# keep the word up to the first bracket character, drop the rest.
_BRACKETS = re.compile(r"[\[\]<>{}|]")
# Everything a marker could still grow into, whitespace removed.
_MARKERS = ("<invokename=", "</invoke>")


def _block_text(block) -> str:
    if isinstance(block, dict):
        return block.get("text") or "" if block.get("type") == "text" else ""
    return getattr(block, "text", "") or "" if getattr(block, "type", None) == "text" else ""


def written_tool_call(content: list) -> str | None:
    """The tool name a reply's text invokes with ``<invoke name=...>``, or None."""
    for block in content or []:
        match = _INVOKED.search(_block_text(block))
        if match:
            return match.group(1)
    return None


def _word_start(text: str, end: int) -> int:
    """Where the whitespace-free run ending at ``end`` starts."""
    return re.search(r"\S*\Z", text[:end]).start()


def _markup_cut(text: str) -> int | None:
    """Where the shown text must stop, or None when ``text`` holds no markup."""
    match = _MARKUP.search(text)
    if match is None:
        return None
    start = _word_start(text, match.start())
    bracket = _BRACKETS.search(text, start, match.start())
    return bracket.start() if bracket else match.start()


def without_tool_call_markup(text: str) -> str:
    """``text`` cut before any tool-call markup it holds."""
    cut = _markup_cut(text)
    return text if cut is None else text[:cut].rstrip()


class MarkupStreamFilter:
    """Forwards streamed reply text, keeping tool-call markup out of it.

    The last word is held back from its first bracket character until the next
    whitespace (the delimiter before the markup sticks to it), and from a ``<``
    that could still become a marker until it cannot. From the first marker on,
    the message's text is dropped.
    """

    def __init__(self, emit: Callable[[str], None]):
        self._emit = emit
        self._pending = ""
        self.cut = False

    def _send(self, text: str) -> None:
        if text:
            self._emit(text)

    def _held_from(self) -> int:
        text = self._pending
        word = _word_start(text, len(text))
        last_open = text.rfind("<")
        if 0 <= last_open < word:
            tail = re.sub(r"\s+", "", text[last_open:])
            if any(marker.startswith(tail) for marker in _MARKERS):
                word = _word_start(text, last_open)
        bracket = _BRACKETS.search(text, word)
        return bracket.start() if bracket else len(text)

    def feed(self, delta: str) -> None:
        if self.cut or not delta:
            return
        self._pending += delta
        cut = _markup_cut(self._pending)
        if cut is not None:
            self.cut = True
            self._send(self._pending[:cut].rstrip())
            self._pending = ""
            return
        held = self._held_from()
        self._send(self._pending[:held])
        self._pending = self._pending[held:]

    def close(self) -> None:
        """End of the message: release what was held back."""
        if not self.cut:
            self._send(self._pending)
        self._pending = ""
