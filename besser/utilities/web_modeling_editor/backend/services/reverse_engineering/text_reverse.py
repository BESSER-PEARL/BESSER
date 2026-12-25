"""Reverse engineer a text people already have, a SQL script or a UML drawing, into a class diagram.

Every format takes the same way: its reader gives a B-UML model and says what it could not take over, and the model
becomes editor JSON. ``_READERS`` is the one list of formats.

The texts come from anyone, so reading runs in a child process with a limit on its time and memory, without the
server's secrets: the parsers are regular expressions and recursion, which nothing can interrupt in a thread. Nothing of
a text is executed.
"""

__all__ = ["MAX_TEXT_SIZE", "TEXT_EXTENSIONS", "text_import_slots", "text_to_class_diagram"]

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.subprocess_env import safe_subprocess_env
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError, UpstreamError

logger = logging.getLogger(__name__)

MAX_TEXT_SIZE = 2 * 1024 * 1024
#: Reading the largest text takes a few seconds.
_TIME_LIMIT_SECONDS = 30
#: Texts read at once, each in a process of its own, and how long one more waits for its turn.
_AT_ONCE = 4
_WAIT_SECONDS = 10
_LOGGED_STDERR_CHARS = 2000
#: The address space of a process that reads a text.
_MEMORY_LIMIT_BYTES = 1024 ** 3


def text_import_slots() -> threading.BoundedSemaphore:
    """A fresh cap on the texts read at once, for one app (built in the lifespan)."""
    return threading.BoundedSemaphore(_AT_ONCE)


def _read_sql(text: str, name: str) -> tuple[DomainModel, list[str]]:
    from besser.BUML.notations.sql import read_sql

    return read_sql(text, name)


def _read_plantuml(text: str, _name: str) -> tuple[DomainModel, list[str]]:
    from besser.BUML.notations.structuralPlantUML import read_plantuml_leniently

    return read_plantuml_leniently(text, unknown_types_as_text=True)


def _read_drawio(text: str, _name: str) -> tuple[DomainModel, list[str]]:
    from besser.BUML.notations.structuralDrawIO import read_drawio

    return read_drawio(text)


@dataclass(frozen=True)
class _Format:
    extensions: tuple[str, ...]
    read: Callable[[str, str], tuple[DomainModel, list[str]]]
    #: What a text of this format, and of no other, begins with.
    begins_with: tuple[str, ...] = ()


_READERS = (
    _Format((".puml", ".plantuml", ".pu"), _read_plantuml, begins_with=("@startuml",)),
    _Format((".drawio", ".xml"), _read_drawio, begins_with=("<mxfile", "<mxgraphmodel", "<?xml")),
    _Format((".sql", ".ddl"), _read_sql),  # last: the format of a text that begins with no mark
)
TEXT_EXTENSIONS = frozenset(extension for reader in _READERS for extension in reader.extensions) | {".txt"}


def text_to_class_diagram(content: bytes, filename: str, slots: threading.BoundedSemaphore) -> tuple[dict, list[str]]:
    """The class diagram a file states, as editor JSON, and what of the file is not in it.

    Args:
        content: The file, or a text someone pasted.
        filename: Its name; the extension says the format, unless it is ``.txt``.
        slots: The app's cap on the texts read at once (``TextImportSlotsDep``).

    Raises:
        ConversionError: The text is not in the format, holds no class, or takes too long to read.
        UpstreamError: Too many texts are being read (503).
    """
    for encoding in ("utf-16", "utf-8-sig") if content[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ConversionError("The file is not UTF-8 text: save it with that encoding.")
    if not slots.acquire(timeout=_WAIT_SECONDS):
        raise UpstreamError("This server is reading other files. Try again in a minute.", 503)
    env = {**safe_subprocess_env(), "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    try:
        completed = subprocess.run(
            [sys.executable, "-P", os.path.abspath(__file__), str(os.getpid())],
            input=json.dumps([text, filename]).encode(), capture_output=True, timeout=_TIME_LIMIT_SECONDS, check=False,
            env=env)
    except subprocess.TimeoutExpired:
        raise ConversionError(f"The file could not be read within {_TIME_LIMIT_SECONDS} seconds: "
                              "import a part of it.") from None
    finally:
        slots.release()
    if completed.returncode != 0:
        logger.error("Reading %s ended with %s: %s", os.path.splitext(filename)[1], completed.returncode,
                     completed.stderr.decode("utf-8", "replace")[-_LOGGED_STDERR_CHARS:])
        raise ConversionError("The file could not be read.")
    answer = json.loads(completed.stdout)
    if "error" in answer:
        raise ConversionError(answer["error"])
    return answer["model"], answer["left_out"]


def _reader_of(text: str, filename: str) -> _Format:
    extension = os.path.splitext(filename)[1].lower()
    by_name = next((reader for reader in _READERS if extension in reader.extensions), None)
    beginning = text.lstrip()[:200].lower()
    return by_name or next((reader for reader in _READERS if beginning.startswith(reader.begins_with)), _READERS[-1])


def _read(text: str, filename: str) -> dict:
    """What the child process answers: the model and the messages, or the error a user can act on."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    try:
        model, left_out = _reader_of(text, filename).read(text, os.path.splitext(os.path.basename(filename))[0])
    except MemoryError:
        return {"error": "The file takes too much memory to read: import a part of it."}
    except ValueError as exc:  # the readers' own errors are ValueErrors, and so are those of the metamodel
        return {"error": str(exc)}
    if not (model.get_classes() or model.get_enumerations()):
        return {"error": "The file holds no class."}
    return {"model": {**class_buml_to_json(model), "type": "ClassDiagram"},
            "left_out": [message[:1].upper() + message[1:] for message in left_out]}


def _limit_this_process(server: int) -> None:
    """Bound what the child takes, and end it when ``server``, the process that waits for its answer, is gone."""
    if os.name != "posix":  # Windows: only the server's own time limit holds
        return
    import resource

    def end_with_the_server() -> None:
        while os.getppid() == server:
            time.sleep(1)
        os._exit(1)

    threading.Thread(target=end_with_the_server, daemon=True).start()
    # Also without the server: one long regular expression keeps the thread above from running.
    resource.setrlimit(resource.RLIMIT_CPU, (_TIME_LIMIT_SECONDS, _TIME_LIMIT_SECONDS))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT_BYTES, _MEMORY_LIMIT_BYTES))
    except ValueError:
        if sys.platform != "darwin":  # macOS refuses it: a process there starts with more address space
            raise


if __name__ == "__main__":
    _limit_this_process(int(sys.argv[1]))
    # What a library prints must not get into the answer.
    answer_to, sys.stdout = sys.stdout, sys.stderr
    json.dump(_read(*json.load(sys.stdin)), answer_to)
    answer_to.flush()  # Python does not at the end: sys.stdout is another stream now
