"""The files that set BESSER's defaults for a coding agent: ``AGENTS.md``, ``CLAUDE.md`` and ``.ignore``.

Every token an agent reads is re-read on each later turn of its session, so the guide is short, names the topics
that hold the rest (``guide_topics``), and tells it what not to read: generated code, BESSER's docs and sources, the
model file.

``besser new`` and ``besser init`` write these files; ``besser build`` keeps the guide and the ``.ignore``
block in step with the outputs of ``besser.toml``; ``besser guide`` prints the guide, or a topic.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from besser.cli.files import write_file
from besser.cli.guide_topics import TOPICS, topic_text
from besser.cli.kind_guide import kind_guide
from besser.utilities.provenance import get_besser_version
from besser.utilities.three_way_merge import lf, same_text, with_endings_of

AGENTS_FILENAME = "AGENTS.md"
CLAUDE_FILENAME = "CLAUDE.md"
# The user's code for the records of an earlier model, beside the extension_file of a backend (database_update.py runs it).
OLD_RECORDS_FILENAME = "old_records.py"
# ripgrep (and so Claude Code's Grep tool), fd and ag skip what it lists; git does not read it.
IGNORE_FILENAME = ".ignore"
# Claude Code reads CLAUDE.md, not AGENTS.md; this line imports the other file.
CLAUDE_IMPORT = "@AGENTS.md"

# Not the "besser:begin" markers of a Spec-Driven push, which owns that block of AGENTS.md.
_GUIDE_BEGIN, _GUIDE_END = "<!-- besser-guide:begin -->", "<!-- besser-guide:end -->"
# The line after the first: the digest of the guide BESSER wrote, by which a later build sees that a user edited it.
_GUIDE_DIGEST = re.compile(r"<!-- besser-guide:([0-9a-f]{12}) -->\n")
_IGNORE_BEGIN, _IGNORE_END = "# besser:begin", "# besser:end"

# ``<backend>`` and ``<frontend>``: see ``_with_folders``. What it leaves out is in ``guide_topics``.
GUIDE = """\
## BESSER: model-driven code

`besser` generates each output `dir` of `besser.toml` from the B-UML model in `model.py`.

Never open, grep or edit `model.py`, generated code or `.besser_generated.json` (`.ignore` hides them), nor BESSER's
docs, sources or `--help`.

- See the model: `besser info`; one class with its routes and answers: `besser info --class X`.
- Change it only with `besser model`, which writes only a valid model and says what changed. Make all changes in one
  call, in a new project after the lines that remove its example (`besser info` names them):
```
besser model batch - <<'EOF'
set-enum Status OPEN SENT PAID
add-class Customer name:str "email:str?"
add-class Invoice number:str total:float=0 "due:date?" status:Status=OPEN
add-association customer_invoices "customer:Customer[1]" "invoices:Invoice[*]"
EOF
```
  Types: `str int float bool date datetime time` or an enum; `?`: optional. `[1]`: an invoice requires a
  customer, `[0..1]`: it can have none.
- One change: `besser model add-attribute Customer "phone:str?"`,
  `set-attribute Invoice.due ":date"`, `rename Customer.phone mobile`, `remove Customer.mobile`.
- A rule: `besser model add-constraint Invoice "self.status = Status::PAID implies self.due <> null"`.
  `"self.tax = self.total * 0.2"` computes `tax`, added `--derived`.
- CSV address: `add-export Invoice`; counts and sums: `add-summary Invoice --by status`.
- Then `besser apply`, after any change (your own code too): it builds, keeps your edits and runs the tests. Its line
  `OK` is the check, else it prints what failed. Never `--force` or `overwrite = true`.
- To see that it starts: `besser run --check`. Start no server by hand.
- Your own code: `<backend>/extensions.py` (routes, `def check_Invoice(invoice, db)`), tests in `tests/`.

Before the first work of its kind, read its topic: `besser guide TOPIC`, or several (`guide code tests`):
"""

# What a project with an output that reads a GUI model (``web_app``) reads too, after the classes of the example ...
_PAGES_EXAMPLE = """\
add-screen Customer --route /customers
add-screen Invoice --route /invoices --rows 10
add-page Overview --route /overview --main
add-card /overview "Total" sum:Invoice.total
add-chart /overview "By status" count:Invoice --by status
"""
_PAGES_NOTE = """\
  A table shows the class's attributes and the record a to-one end leads to (`add-column Invoice customer.email`: more
  of it); the second page brings a menu. Pass the `--route` and `--title` you were asked for. Also:
  `order-columns Invoice number total`, `add-screen Invoice --title Late --where "due < today"` (cards, charts too),
  `add-action Invoice pay status=PAID` (a button), `add-record-page Customer`.
"""
# ... and where an output's frontend loads such a file (not flutter).
_OWN_UI = "\n  `<frontend>/src/extensions.tsx` (other UI), "


def guide_text(gui: bool = False, pages: bool = True, own_ui: bool = False) -> str:
    """The guide: with pages in its example when ``gui`` (an output of the project reads a GUI model), without a word
    on them when neither that nor ``pages`` (the project may have some), and with the file for hand-written UI when
    ``own_ui``."""
    text = GUIDE
    if gui:
        text = text.replace("EOF\n```\n", f"{_PAGES_EXAMPLE}EOF\n```\n{_PAGES_NOTE}")
    if own_ui:
        text = text.replace(" tests in `tests/`", f"{_OWN_UI}tests in `tests/`")
    left_out = {"agent"} | (set() if gui or pages else {"pages"}) | (set() if own_ui else {"ui"})
    return text + "".join(f"- `{topic}`: {about}\n" for topic, about in TOPICS.items() if topic not in left_out)


def guide_for(generated: "Sequence[GeneratedDir]", kinds: Sequence[str] = ()) -> str:
    """The guide of a project with the outputs ``generated``. An output whose generator brings its own guide is
    described by that text, with ``{dir}`` as the output's folder; one that is no web application by the guide of its
    kind of model. Without outputs, the guide of ``kinds``. The guide to BESSER's backend and web app stays for the
    others."""
    own = [output.guide.replace("{dir}", output.path).rstrip("\n") + "\n" for output in generated if output.guide]
    web = _web(generated)
    # The guide to the backend covers the other outputs of its class diagram.
    plain = [output for output in generated if output.kinds and not (web and output.kinds == ("domain",))]
    of_kinds = kind_guide(list(dict.fromkeys(kind for output in plain for kind in output.kinds)) or
                          ([] if generated else kinds), [output.path for output in plain])
    texts = [of_kinds] if of_kinds else []
    if web or not (own or texts):
        # Without an output, or with one not read here, the project may still be one with pages.
        unknown = not web or any(output.unknown for output in web)
        texts.insert(0, _with_folders(guide_text(
            gui=any(output.reads_gui for output in web), pages=unknown,
            own_ui=any(output.frontend_extension_file for output in web)), web))
    return "\n".join(dict.fromkeys([*texts, *own]))


def guide_topic(topic: str, generated: "Sequence[GeneratedDir]") -> str:
    """What ``besser guide TOPIC`` prints in a project with the outputs ``generated``: an option counts as on unless
    an output that has it leaves it off."""
    web = _web(generated)
    text = topic_text(topic, tests=all(output.generates_tests is not False for output in web),
                      uniform_responses=all(output.uniform_responses is not False for output in web))
    agent = next((output.path for output in generated if output.guide and topic == "agent"), "agent")
    return _with_folders(text.replace("{dir}", agent) if topic == "agent" else text, web)


def _web(generated: "Sequence[GeneratedDir]") -> "list[GeneratedDir]":
    """The outputs that the guide to BESSER's backend and web app describes."""
    return [output for output in generated if not output.guide and not output.kinds]


def _with_folders(text: str, generated: "Sequence[GeneratedDir]") -> str:
    """``text`` with the project's own folders for ``<backend>`` and ``<frontend>``: "beside main_api.py" left a small
    model writing extensions.py in the project folder, where nothing loads it. A project with none or several gets
    a line that says which folders these are."""
    told = []
    for name, own_file, attribute, holds in (
            ("<backend>", "<backend>/extensions.py", "extension_file", "main_api.py"),
            ("<frontend>", "<frontend>/src/extensions.tsx", "frontend_extension_file", "package.json")):
        files = {f"{output.path}/{file}" for output in generated if (file := getattr(output, attribute))}
        if len(files) == 1:
            file = files.pop()
            text = text.replace(own_file, file).replace(name, file.rsplit("/", 1)[0])
        elif name in text:
            told.append(f"`{name}`: the generated folder with `{holds}`.\n")
    return text + ("\n" + "".join(told) if told else "")


@dataclass(frozen=True)
class GeneratedDir:
    """An output folder of ``besser.toml``, relative to the project folder, and the file in it that is the user's."""

    path: str
    extension_file: str | None = None
    reads_gui: bool = False
    # The options of the output's generator that change what a topic says; None: it has no such option.
    generates_tests: bool | None = None
    uniform_responses: bool | None = None
    # What the output's generator says of its own output (``GeneratorInterface.agent_guide``), in place of
    # the guide to BESSER's backend and web app; None: it has nothing of its own to say.
    guide: str | None = None
    # The output's generator was not read (unknown, not importable, or the project's own before a build): what
    # the guide should say of it is not known.
    unknown: bool = False
    # ... as it is the project's own and this command does not run it.
    left_out: bool = False
    # The file of the output's frontend that is the user's (``GeneratorInterface.frontend_extension_file``).
    frontend_extension_file: str | None = None
    # The kinds of model of an output that is no web application (a script, a file, a deployment).
    kinds: tuple[str, ...] = ()


def _block_pattern(begin: str, end: str) -> re.Pattern[str]:
    # A block holds no second begin marker: from an unclosed one to a later block's end is the user's text.
    return re.compile(f"{re.escape(begin)}(?:(?!{re.escape(begin)}).)*?{re.escape(end)}", re.DOTALL)


def _with_block(text: str, begin: str, end: str, block: str) -> str | None:
    """``text`` with ``block`` (markers included) in place of the one between ``begin`` and ``end``, or appended;
    None when ``begin`` has no ``end``: where the old block stops, and the user's text starts, is not known."""
    pattern = _block_pattern(begin, end)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text, count=1)
    if begin in text:
        return None
    body = text.rstrip()
    return f"{body}\n\n{block}\n" if body else f"{block}\n"


def _has_block(path: Path, begin: str) -> bool:
    try:
        return begin in path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False


def update_file(path: Path, new_text: str, changed: list[str]) -> None:
    """Write ``new_text`` (LF) to ``path``, with the line endings the file has, when it differs from what
    ``read_lf`` reads there, and add the path to ``changed``."""
    old = path.read_bytes() if path.exists() else b""
    new = with_endings_of(old, new_text.encode("utf-8"))
    if not same_text(old, new):
        write_file(path, new)
        changed.append(path.as_posix())


def read_lf(path: Path) -> str:
    """The text of ``path`` with LF line endings; empty when there is no such file."""
    return lf(path.read_bytes()).decode("utf-8") if path.exists() else ""


def _update_block(path: Path, begin: str, end: str, block: str, changed: list[str], warnings: list[str]) -> None:
    """Bring the block of ``path`` between ``begin`` and ``end`` up to ``block``; a block without its end marker
    is left as it is, with a warning."""
    new_text = _with_block(read_lf(path), begin, end, block)
    if new_text is None:
        warnings.append(f"{path.as_posix()} was not updated: its '{begin}' has no '{end}' after it; put that line back "
                        "where BESSER's block ends")
    else:
        update_file(path, new_text, changed)


def ignore_block(generated: Sequence[GeneratedDir], before: str = "") -> str:
    """The ``.ignore`` lines that keep the generated folders out of searches, between their markers. A folder whose
    generator is ``unknown`` keeps the lines it has in ``before``, the block there is: they name the user's file."""
    lines = [_IGNORE_BEGIN, "# Generated by BESSER (besser.toml): a black box, see AGENTS.md."]
    for folder in generated:
        root = "/" + folder.path.strip("/")
        lines.append(f"{root}/*")
        if folder.unknown:
            lines += [line for line in before.splitlines() if line.startswith((f"{root}/", f"!{root}/"))]
        if folder.extension_file:
            # A file in an excluded folder cannot be re-included: each folder on its way is, then emptied.
            prefix = root
            for part in folder.extension_file.split("/")[:-1]:
                prefix = f"{prefix}/{part}"
                lines += [f"!{prefix}/", f"{prefix}/*"]
            lines += [f"!{prefix}/{name}" for name in (folder.extension_file.split("/")[-1], OLD_RECORDS_FILENAME)]
        # Not the frontend's file (frontend_extension_file): Tailwind reads this .ignore when it looks for
        # the classes the pages use, and a rule that reaches below the frontend's folder (as re-including
        # src/extensions.tsx needs) leaves the built app without its styles. The guide names the file.
    lines += ["**/.besser_generated.json", _IGNORE_END]
    return "\n".join(dict.fromkeys(lines))


def ignored_dirs(folder: Path) -> list[str]:
    """The folders the ``.ignore`` block of ``folder`` hides: the outputs of ``besser.toml`` at the last build."""
    try:
        block = _block_pattern(_IGNORE_BEGIN, _IGNORE_END).search(read_lf(folder / IGNORE_FILENAME))
    except (OSError, UnicodeDecodeError):
        return []
    return [line[1:-2] for line in block[0].splitlines() if line.startswith("/") and line.endswith("/*")] if block else []


def _guide_in(text: str) -> tuple[str | None, str | None]:
    """The guide in ``text``, that of an ``AGENTS.md``, and the digest it was written with; None where there is none."""
    block = _block_pattern(_GUIDE_BEGIN, _GUIDE_END).search(text)
    if block is None:
        return None, None
    guide = block[0][len(_GUIDE_BEGIN):-len(_GUIDE_END)].lstrip("\n")
    digest = _GUIDE_DIGEST.match(guide)
    return (guide[digest.end():], digest[1]) if digest else (guide, None)


def written_guide(folder: Path) -> str | None:
    """The guide in the ``AGENTS.md`` of ``folder``; None when it has none."""
    try:
        return _guide_in(read_lf(folder / AGENTS_FILENAME))[0]
    except (OSError, UnicodeDecodeError):
        return None


def _digest(guide: str) -> str:
    return hashlib.sha256(guide.encode("utf-8")).hexdigest()[:12]


def _update_guide(agents: Path, generated: Sequence[GeneratedDir], changed: list[str], warnings: list[str]) -> None:
    """Bring the guide in ``agents`` up to the outputs ``generated``. One that a user edited stays, with a warning
    when BESSER's has changed since; so does one without a digest (written before there was one), as nobody knows."""
    guide = guide_for(generated)
    digest = _digest(guide)
    there, written = _guide_in(read_lf(agents))
    if there is not None and there != guide and _digest(there) != written:
        if digest != written:
            warnings.append(
                f"the guide in {agents.as_posix()} was kept, as it {'was edited' if written else 'may hold your edits'}; "
                f"BESSER's is now another one ('besser guide' prints it): to get it, delete the lines from '{_GUIDE_BEGIN}' "
                f"to '{_GUIDE_END}' and run 'besser init'")
        return
    block = f"{_GUIDE_BEGIN}\n<!-- besser-guide:{digest} -->\n{guide}{_GUIDE_END}"
    _update_block(agents, _GUIDE_BEGIN, _GUIDE_END, block, changed, warnings)


# The warning of ``_update_guide``, with the file it is about.
_KEPT_GUIDE = re.compile(r"the guide in (.+) was kept, as it ")


def not_said_before(warnings: Sequence[str]) -> list[str]:
    """``warnings`` without the one on a guide that was kept when a build or ``apply`` printed it before: it was in
    every output of a session. Said again once the file or BESSER changes. What was said is an empty file in the
    temporary folder, as a lock is, so nothing is written in the project."""
    return [warning for warning in warnings if not (kept := _KEPT_GUIDE.match(warning)) or _first_time(Path(kept[1]))]


def _first_time(agents: Path) -> bool:
    key = "\0".join((os.path.expanduser("~"), os.path.realpath(agents), get_besser_version(), _digest(read_lf(agents))))
    try:
        with open(Path(tempfile.gettempdir(), f"besser_guide_{_digest(key)}"), "x", encoding="utf-8"):
            return True
    except FileExistsError:
        return False
    except OSError:  # no place to remember it
        return True


def write_agent_files(folder: Path, generated: Sequence[GeneratedDir], warnings: list[str]) -> list[str]:
    """Write or update the guide in ``AGENTS.md``, the import of it in ``CLAUDE.md``, and ``.ignore``.

    What people wrote in those files is kept: the guide and the ignore rules are blocks between
    markers, replaced in place, but not a guide that was edited; one that exists stays when an output is ``unknown``,
    as a build wrote what is not known here. A block that cannot be replaced is a warning in ``warnings``. Returns the files that changed.

    Raises:
        OSError, UnicodeDecodeError: A file cannot be read or written.
    """
    changed: list[str] = []
    unknown = any(output.unknown for output in generated)
    if not (unknown and _has_block(folder / AGENTS_FILENAME, _GUIDE_BEGIN)):
        _update_guide(folder / AGENTS_FILENAME, generated, changed, warnings)
    claude = folder / CLAUDE_FILENAME
    claude_text = read_lf(claude)
    # One of them can be a link to the other, for tools that read either: a file does not import itself.
    linked = claude.exists() and claude.samefile(folder / AGENTS_FILENAME)
    if not linked and CLAUDE_IMPORT not in claude_text.split():
        update_file(claude, f"{claude_text.rstrip()}\n\n{CLAUDE_IMPORT}\n" if claude_text.strip()
                    else f"{CLAUDE_IMPORT}\n", changed)
    if not (unknown and _has_block(folder / IGNORE_FILENAME, _IGNORE_BEGIN)):
        _update_block(folder / IGNORE_FILENAME, _IGNORE_BEGIN, _IGNORE_END, ignore_block(generated), changed, warnings)
    return changed


def sync_guide(folder: Path, generated: Sequence[GeneratedDir], warnings: list[str]) -> list[str]:
    """Bring the guide in ``AGENTS.md`` up to the outputs of ``besser.toml`` and their options, when it has
    the guide's block; ``AGENTS.md`` without one is left alone. One with an output whose generator is ``unknown``
    stays as it is, with a warning, as that generator may bring its own guide. Returns the files that changed."""
    agents = folder / AGENTS_FILENAME
    if not _has_block(agents, _GUIDE_BEGIN):
        return []
    unknown = [output for output in generated if output.unknown]
    if unknown:
        # One that this build tried to run and could not load is among the errors: the same build does not help.
        helps = all(output.left_out for output in unknown)
        warnings.append(f"the guide in {agents.as_posix()} was left as it is and can be out of date: the generator of "
                        f"{', '.join(output.path for output in unknown)} was not run"
                        + (". 'besser build' without a name brings it up to date" if helps else ""))
        return []
    changed: list[str] = []
    _update_guide(agents, generated, changed, warnings)
    return changed


def sync_ignore(folder: Path, generated: Sequence[GeneratedDir], warnings: list[str]) -> list[str]:
    """Bring the ``.ignore`` block up to the outputs of ``besser.toml``, when the project has one.

    A project whose ``.ignore`` has no BESSER block did not ask for one: it is left alone.
    Returns the files that changed.
    """
    ignore = folder / IGNORE_FILENAME
    if not _has_block(ignore, _IGNORE_BEGIN):
        return []
    changed: list[str] = []
    before = _block_pattern(_IGNORE_BEGIN, _IGNORE_END).search(read_lf(ignore))
    block = ignore_block(generated, before[0] if before else "")
    _update_block(ignore, _IGNORE_BEGIN, _IGNORE_END, block, changed, warnings)
    return changed
