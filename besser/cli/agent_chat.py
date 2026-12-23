"""The conversation of ``besser run`` with a generated agent: the messages of ``--say``, or those a person types
(``--chat``)."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from html.parser import HTMLParser
from typing import Any, Callable, Iterator, Mapping

from besser.cli.output import printable
from besser.cli.processes import OWN_GROUP, STOPPED_OUTPUT_SECONDS, stop_process_tree

QUIT = "/quit"
_PROMPT = "> "
_POLL_SECONDS = 0.05
# Seconds a reply may take when the next message is already there: a language model can need more than 30.
_PIPE_REPLY_SECONDS = 60
# An agent can go round for ever: this many replies to one message are read before the next is said.
_MAX_REPLIES = 20
# Run by the Python of an agent, whose BAF installs websockets: says each message (a line of JSON) of standard
# input, and prints each payload it gets on a line. The first line says that it is connected.
_CLIENT = """
import json, sys, threading
from websockets.sync.client import connect

def say():
    for line in sys.stdin:
        chat.send(json.dumps({"action": "user_message", "message": json.loads(line)}))
    chat.close()

with connect(f"ws://localhost:{sys.argv[1]}", max_size=None) as chat:
    print(flush=True)
    threading.Thread(target=say, daemon=True).start()
    for payload in chat:
        print(json.dumps(json.loads(payload)), flush=True)
"""
_NOT_REPLIES = ("agent_reply_reasoning_step", "agent_reply_task_list_update")
# Replies that are data to show or play: what stands for them in a text.
_NOT_TEXT = {"image": "(an image)", "audio": "(speech)", "plotly": "(a chart)", "gui": "(a page)",
             "gui_update": "(a page)"}


class BrokenOff(Exception):
    """The conversation ended by itself; the message says why."""


class Conversation:
    """One conversation with the agent that listens on ``port``."""

    def __init__(self, python: str, port: int, env: Mapping[str, str], stopped: Callable[[], bool]):
        self._stopped = stopped  # whether to stop waiting for the agent
        # Bounded: an agent that never stops replying waits until its replies are read.
        self._received: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=1000)
        self._connected = threading.Event()
        self._client = subprocess.Popen(
            [python, "-c", _CLIENT, str(port)], env={**os.environ, **env}, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **OWN_GROUP)
        threading.Thread(target=self._read, daemon=True).start()

    def __enter__(self) -> Conversation:
        return self

    def __exit__(self, *_: object) -> None:
        stop_process_tree(self._client)
        self._client.wait(STOPPED_OUTPUT_SECONDS)

    def _read(self) -> None:
        for line in self._client.stdout:
            if not self._connected.is_set():
                self._connected.set()
                continue
            payload = json.loads(line)
            action = payload["action"]
            if action.startswith("agent_reply_") and action not in _NOT_REPLIES and not payload.get("history"):
                self._received.put((action.removeprefix("agent_reply_"), payload["message"]))
        self._received.put(None)
        self._connected.set()

    def say(self, message: str) -> None:
        with contextlib.suppress(OSError):  # it is over, which the next reply tells
            self._client.stdin.write(json.dumps(message) + "\n")
            self._client.stdin.flush()

    def reply(self, seconds: float) -> tuple[str, Any] | None:
        """The next reply (its kind and its content); None when none comes in ``seconds``.

        Raises:
            BrokenOff: There will be none.
        """
        try:
            reply = self._received.get(timeout=seconds)
        except queue.Empty:
            return None
        if reply is None:
            said = self._client.stderr.read().strip().splitlines()
            raise BrokenOff(said[-1] if said else "the agent closed it")
        return reply

    def replies(self, first: float, more: float = 1) -> Iterator[tuple[str, Any]]:
        """The replies to the last message as they come. An agent does not say that it is done: there are no more
        when none comes within ``first`` seconds, or within ``more`` after another."""
        while not self._connected.wait(_POLL_SECONDS):
            if self._stopped():
                return
        deadline, count = time.monotonic() + first, 0
        while count < _MAX_REPLIES and time.monotonic() < deadline and not self._stopped():
            reply = self.reply(_POLL_SECONDS)
            if reply:
                yield reply
                deadline, count = time.monotonic() + more, count + 1


def text_of(kind: str, content: Any) -> str:
    """A reply as its agent sent it; for one that is no text (an image, speech), what it is."""
    if kind == "file" and isinstance(content, dict):
        return f"(the file {content.get('name')})"
    return _NOT_TEXT.get(kind) or (content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))


def readable(kind: str, content: Any) -> str:
    """A reply as a person reads it in a terminal: options one per line, the text of HTML."""
    text = text_of(kind, content)
    if kind == "html":
        text = _HtmlText(text).text
    elif kind == "rag" and isinstance(content, dict):
        text = str(content.get("answer"))
    elif kind == "options":
        with contextlib.suppress(ValueError):
            options = json.loads(text)
            label = options.pop("label", None) if isinstance(options, dict) else None
            choices = options.values() if isinstance(options, dict) else options
            text = "\n".join([label or "Choose one, and type it:", *(f"  - {choice}" for choice in choices)])
    return printable("\n".join(text.splitlines()))


class _HtmlText(HTMLParser):
    """The text of HTML: a line per block and list item, links with their address."""

    _BLOCKS = frozenset("address article blockquote br dd div dl dt footer form h1 h2 h3 h4 h5 h6 header hr li ol p "
                        "pre section table tr ul".split())

    def __init__(self, source: str):
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._hidden = 0  # inside this many elements that are not shown
        self._links: list[str] = []
        self.feed(source)
        self.close()
        lines = (" ".join(line.split()) for line in "".join(self._parts).split("\n"))
        self.text = "\n".join(line for line in lines if line)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._hidden += 1
        elif tag == "a":
            self._links.append(dict(attrs).get("href") or "")
        self._parts.append("\n- " if tag == "li" else "\n" if tag in self._BLOCKS else " " if tag in ("td", "th") else "")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._hidden = max(0, self._hidden - 1)
        elif tag == "a" and self._links and (link := self._links.pop()):
            self._parts.append(f" ({link})")
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self._parts.append(re.sub(r"\s+", " ", data))


class _Lines:
    """The lines of standard input, read in a thread: the conversation goes on, and a signal is answered, while
    nothing is typed. In a terminal each is asked for with a prompt, and edited with ``readline`` where Python has
    it."""

    def __init__(self) -> None:
        self.typed = sys.stdin.isatty()
        self.prompts = self.typed and sys.stdout.isatty()
        self.asking = False
        self._asked = threading.Semaphore(0)
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._readline = self._terminal = None
        with contextlib.suppress(ImportError):
            if self.prompts:
                import readline

                self._readline = readline
        with contextlib.suppress(ImportError, OSError):
            if self.typed:
                import termios

                self._terminal = termios.tcgetattr(0)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            # Not sys.stdin itself: Python ends with a fatal error when a thread is still reading it.
            with open(0, encoding=sys.stdin.encoding, errors="replace", closefd=False) as source:
                while self._asked.acquire():
                    line = input(_PROMPT) if self.prompts else source.readline()
                    if not line and not self.prompts:
                        return
                    self._lines.put(line.rstrip("\n"))
        except (EOFError, OSError, ValueError):  # Ctrl-D, or the terminal is gone
            pass
        finally:
            self._lines.put(None)

    def ask(self) -> None:
        self.asking = True
        self._asked.release()
        if self.prompts:
            time.sleep(_POLL_SECONDS)  # the prompt is printed before what follows

    def next(self) -> str | None:
        """The line that was asked for; None at the end of the input.

        Raises:
            queue.Empty: It is not typed yet.
        """
        line = self._lines.get_nowait()
        self.asking = line is None  # Ctrl-D leaves the cursor after the prompt
        return line

    def show(self, text: str) -> None:
        """Print ``text`` above the prompt, and the prompt again with what is typed so far."""
        if self.prompts and self.asking:
            typed = self._readline.get_line_buffer() if self._readline else ""
            # libedit, the readline of macOS, keeps the line before, with its end, until a key is pressed.
            line = _PROMPT + ("" if "\n" in typed else typed)
            print(f"\r{' ' * len(line)}\r{text}\n{line}", end="", flush=True)
        else:
            print(text, flush=True)

    def close(self) -> None:
        """Leave the terminal as it was: the thread can still be reading, with the settings of ``readline``."""
        with contextlib.suppress(OSError, ValueError):
            if self._terminal:
                import termios

                with contextlib.suppress(termios.error):
                    termios.tcsetattr(0, termios.TCSANOW, self._terminal)
            if self.prompts and self.asking:
                print(flush=True)


def chat(conversation: Conversation, stopped: Callable[[], bool]) -> None:
    """Hold ``conversation`` on standard input and output, until the input ends, ``/quit`` or ``stopped``.

    Raises:
        BrokenOff: The agent ended it.
    """
    lines = _Lines()
    try:
        # A person can type on while the agent thinks; the next line of a file waits for its reply.
        first, more = (1, 0.3) if lines.typed else (_PIPE_REPLY_SECONDS, 1)
        for reply in conversation.replies(1, more):
            lines.show(readable(*reply))
        lines.ask()
        while not stopped():
            reply = conversation.reply(_POLL_SECONDS)
            if reply:
                lines.show(readable(*reply))
            try:
                line = lines.next()
            except queue.Empty:
                continue
            if line is None or line.strip() == QUIT:
                return
            if line.strip():
                if not lines.typed:
                    print(f"{_PROMPT}{line}", flush=True)
                conversation.say(line)
                count = 0
                for reply in conversation.replies(first, more):
                    lines.show(readable(*reply))
                    count += 1
                if not count and not lines.typed and not stopped():
                    print("(no reply)", flush=True)
            lines.ask()
    except OSError:  # the terminal, or the reader of the output, is gone
        pass
    finally:
        lines.close()
