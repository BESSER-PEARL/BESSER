"""The files that set BESSER's defaults for a coding agent: ``AGENTS.md``, ``CLAUDE.md`` and ``.ignore``.

Every token an agent reads is re-read on each later turn of its session, so the guide is short
and tells it what not to read: generated code, BESSER's docs and sources, the model file.

``besser new`` and ``besser init`` write these files; ``besser build`` keeps the guide and the ``.ignore``
block in step with the outputs of ``besser.toml``; ``besser guide`` prints the guide.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from besser.cli.files import write_file
from besser.cli.kind_guide import kind_guide
from besser.utilities.three_way_merge import lf, same_text, with_endings_of

AGENTS_FILENAME = "AGENTS.md"
CLAUDE_FILENAME = "CLAUDE.md"
# ripgrep (and so Claude Code's Grep tool), fd and ag skip what it lists; git does not read it.
IGNORE_FILENAME = ".ignore"
# Claude Code reads CLAUDE.md, not AGENTS.md; this line imports the other file.
CLAUDE_IMPORT = "@AGENTS.md"

# Not the "besser:begin" markers of a Spec-Driven push, which owns that block of AGENTS.md.
_GUIDE_BEGIN, _GUIDE_END = "<!-- besser-guide:begin -->", "<!-- besser-guide:end -->"
_IGNORE_BEGIN, _IGNORE_END = "# besser:begin", "# besser:end"
# Stands before the text of a generator of the project (GeneratedDir.mark).
_OWN_MARK = re.compile(r"^<!-- besser-guide:own (\{.*\}) -->\n", re.MULTILINE)

GUIDE = """\
## BESSER: model-driven code

Each output `dir` of `besser.toml` is generated from the B-UML model by `besser`.

Read:
- `besser info model.py`: the whole model (`name:type`, `?` optional, `=default`,
  associations as `role:Class[multiplicity]`, constraints); `--class X`: one class and its page (a large
  model prints names only: use it). Not `model.py`.
- Never open, grep or edit generated code or `.besser_generated.json` (`.ignore` hides them), BESSER's docs,
  sources or `--help`.

Change the model with `besser model`: one line back says what changed (no need to read the model again);
it writes only a valid model.
Types: `str int float bool date datetime time`, or an enumeration's name.
- `besser model add-class Invoice number:str total:float paid:bool=false [--parent Document]`,
  `add-parent Invoice Document`
- `besser model add-attribute Contact "source:str?" score:int=0 stage:Stage=LEAD`; `--unique`: no
  duplicates (409); `--read-only`: sent values ignored; `--derived`: server-computed (set it in `extensions.py`:
  `@event.listens_for(Contact, "before_insert")` and `"before_update"`, `def f(mapper, connection, target)`)
- `besser model add-association invoice_contact "invoices:Invoice[*]" "contact:Contact[1]"`, `add-association-class`
- `besser model set-enum Stage LEAD WON LOST` (sets all its literals)
- `besser model rename Customer Account`, `rename Contact.mail email`, `rename Stage.WON CLOSED`, an
  association end as `Book.authors`, the model itself (`rename Library Shop`).
  Run a rename once: again, it fails (the old name is gone).
- `besser model remove Contact.phone` (a class goes with its associations). `rename` and `remove` print
  each line of your own code that still uses the name: change those.
- `besser model add-method Deal "discount(rate:float) -> float" --code "def discount(self, rate): ..."`
  (run on the object and saved; without `--code` its route answers 501), `add-constraint Deal "self.amount >= 0"`
- In place: `set-attribute Book.pages ":int?=0"` (`=` drops the default; a date's is `=2024-01-31`, never `now`),
  `set-attribute Deal.total --derived` (or `--read-only`; `--no-derived` undoes it),
  `set-multiplicity Book.authors "[*]"`, `set-abstract Party true`, `remove-parent Customer Party`
- Several changes in one call: `besser model batch - <<'EOF'` with one change per line; a line can use
  what an earlier line adds.
Never patch `model.py` with a script; edit it by hand only where a command says so.

Web pages (React) come from the model too: `besser model add-screen Invoice` (a table to add, edit and delete),
`add-page Overview --main`, `add-card Overview "Paid" sum:Invoice.total`, `add-chart Overview "By status"
count:Invoice --by status`, `add-menu`. The first one says what to change in `besser.toml`.

Then one command, `besser apply`, after any change (your own code too): it validates, builds every output
keeping your edits, runs `test` of `besser.toml`; one line on success, else only the errors or failing
tests. Never `--force` or `overwrite = true`: they discard edits.

Hand-written code never goes in a generated file; a build never overwrites it:
- Backend routes, middleware and startup hooks: `extensions.py` beside `main_api.py`, with
  `setup(app)` (after the generated routes) or `before_routers(app)` (routes that win over them):
  ```
  from fastapi import Depends, HTTPException
  from database import get_db
  from sql_alchemy import X
  def setup(app):
      @app.post("/x/{x_id}/archive/")
      def archive(x_id: int, db=Depends(get_db)):
          x = db.get(X, x_id)
          if x is None:
              raise HTTPException(404)
          x.archived = True
          db.commit()
          return {"id": x.id}
  ```
  An association end is a relationship of its name, a to-one end also a column `<end>_id`; an enumeration attribute
  holds a Python `Enum` of its name: `x.stage.name == "WON"`; the request schema is `from pydantic_classes import
  XCreate`. A rule: `add-constraint` if it answers "enforces it" (422; sample values respect it), else a
  `before_insert` and `before_update` listener (`propagate=True`: subclasses too) raising `HTTPException(422, ...)`; a
  many-to-many link runs none.
- Other code lives outside the generated folders. A model `.py` file only builds the model; a GUI model
  goes in the same file as its domain model.
- Check behaviour with tests, not by reading the output: `besser apply` runs the generated tests of every
  class's routes and yours; write tests only for your own code, in `tests/`, with the `client` fixture (a
  TestClient, empty database, no import): `def test_x(client): assert
  client.post("/x/", json={...}).status_code == 200`.

The `backend` API per class `X` (`x`: its name in lower case): `POST /x/`, `GET /x/`, `GET|PUT|DELETE /x/{x_id}/`,
a `Method` as `POST /x/{x_id}/methods/<name>/` (body `{"params": {"rate": 0.1}}`), and more (`besser info`).
Bodies take the attributes (a date `"2024-01-31"`, an enumeration a literal's name) and each end by name
(`"author": 3`, `"books": [1, 2]`); an end with lower bound 1 is required (422 when missing, 400 when empty) unless
the other class holds the link (one-to-many, 1:1); an unknown id is 400 (404 in a list). An object is `{attributes,
"id", "<end>_id" per to-one end}`; `GET /x/` answers a list of them. `GET /x/{x_id}/`, `POST` and `PUT` answer `{"x": object}` plus the ids
per to-many end: `"<end>_ids"` for one-to-many, `"<other class>_ids"` (lower case) for many-to-many. `besser run`
starts it (`--check`: a try on an empty database); it never alters a table: after a model change
`besser migrate` or delete its SQLite file (`data/*.db` there), or it answers 500.
"""

# What GUIDE says about pages, in place of which a project with an output that reads a GUI model (``web_app``)
# reads GUI_GUIDE: every other project would pay for those lines in each session's context. Without this pointer
# sessions asked for a web app read the help of every operation.
_NO_GUI_GUIDE = GUIDE[GUIDE.index("Web pages (React)"):GUIDE.index("Then one command, `besser apply`")]
# The line on hand-written UI: only where an output's frontend loads such a file (not flutter).
_OWN_UI_GUIDE = '''\
- Anything else in the UI: `<dir>/frontend/src/extensions.tsx`, yours (never edit a generated page). Type each
  export `Extensions["routes"]`... (`import type { Extensions } from "./extensions.runtime"`): `routes`
  `[{path, element}]`, `menuLinks` `[{label, to}]`, `pageSections` `{Books: <X />}` by page; by class, `columns`
  `{Book: [{label, render}]}`, `tableLinks` `{Book: [{label, href}]}`, `rowActions` `{Book: [{label, onClick}]}`.
  Call the API with `./api/generated/client`: per class `await bookApi.list()`, `.get(id)`, `.create(body)`,
  `.update(id, body)`, `.delete(id)`; a route of yours `await apiRequest<R>("POST", "/book/3/archive/",
  { body })`; a failure throws `ApiError`. The backend's address: `API_BASE_URL`.
'''

GUI_GUIDE = """\
Pages come from the GUI model in `model.py` (`web_app`: React in `<dir>/frontend/`):
- `besser model add-screen Invoice [--title Bills] [--route /bills] [--rows 10]`: a page with a table of the
  class (add, edit, delete; 5 rows a page, `--rows` alone changes a page that exists), at `/invoices` by
  default; `add-class ... --screen` adds a class with its page (same options).
- `add-menu`: a menu linking every page, on every page; new pages join it (without one they get a button on
  the main page). `add-column Invoice customer.name [--label Customer]`: a column of the object a to-one end
  leads to (the class's own attributes are columns already). `order-columns Invoice number customer.name`:
  these columns first. `add-link Invoices "Export" http://localhost:8000/invoice/export/`: a link on a
  page, written as given.
- `add-page "Sales overview" [--route /home] [--main]`: a page headed "Sales overview", for `add-card /home "Paid" sum:Invoice.total
  [--where "paid == true and total > 0"]` (also `avg min max median`, `count:Invoice`) and `add-chart /home
  "By status" count:Invoice --by status [--kind line|pie]`. `remove-card /home "Paid"` (also `remove-chart`,
  `remove-link`; `remove-page /home`) removes one: to change it, remove it and add it again. A removed
  attribute or class takes its cards and charts along. `set-title /home "Sales"` changes a page's title, `set-main /home` the main page.
- Tables follow their class and its parents: attributes added, renamed or removed are columns too; a renamed
  class renames the page titled after it and its route (not with `rename A B --keep-pages`), a removed one
  takes it along. `besser info` lists each page's route, table, cards and charts.
""" + _OWN_UI_GUIDE + "\n"


# GUIDE describes a project as 'besser init' sets it up: the API's tests are generated (option ``tests``)
# and POST and PUT answer what GET does (option ``uniform_responses``). A project whose backend output has
# one of them off reads these lines in place of GUIDE's.
_TESTS_GUIDE = '''- Check behaviour with tests, not by reading the output: `besser apply` runs the generated tests of every
  class's routes and yours; write tests only for your own code, in `tests/`, with the `client` fixture (a
  TestClient, empty database, no import): `def test_x(client): assert
  client.post("/x/", json={...}).status_code == 200`.
'''
_NO_TESTS_GUIDE = '''- Check behaviour with tests, not by reading the output: set `test = "python -m pytest -q"` in `besser.toml`
  and give the tests a `client` fixture in `tests/conftest.py` (`backend`: the output's `dir`; of a
  `web_app`, `<dir>/backend`):
  ```python
  import os, sys, tempfile, pytest
  os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
  sys.path.insert(0, f"{os.path.dirname(__file__)}/../backend")
  from fastapi.testclient import TestClient
  from main_api import app
  client = pytest.fixture(lambda: TestClient(app))
  ```
'''
_UNIFORM_GUIDE = '''`GET /x/` answers a list of them. `GET /x/{x_id}/`, `POST` and `PUT` answer `{"x": object}` plus the ids
per to-many end: `"<end>_ids"` for one-to-many, `"<other class>_ids"` (lower case) for many-to-many. `besser run`
starts it (`--check`: a try on an empty database); it never alters a table: after a model change
`besser migrate` or delete its SQLite file (`data/*.db` there), or it answers 500.
'''
_NOT_UNIFORM_GUIDE = '''`GET /x/` answers a list of them. `GET /x/{x_id}/` answers `{"x": object}` plus the ids per to-many end:
`"<end>_ids"` for one-to-many, `"<other class>_ids"` (lower case) for many-to-many. `POST` and `PUT` answer
the same if `X` has a to-many end, else the bare object: read it as `body.get("x", body)`. `besser run`
starts it (`--check`: a try on an empty database); it never alters a table: after a model change
`besser migrate` or delete its SQLite file (`data/*.db` there), or it answers 500.
'''


# How GUI_GUIDE names the file for hand-written UI of a project it does not know.
_FRONTEND_EXTENSION_FILE = "`<dir>/frontend/src/extensions.tsx`"
# How GUIDE names the file for hand-written backend code of a project it does not know.
_EXTENSION_FILE = "`extensions.py` beside `main_api.py`"


def guide_text(gui: bool = False, tests: bool = True, uniform_responses: bool = True) -> str:
    """The guide: with the lines on the GUI model when ``gui`` (an output of the project reads one), and the
    lines on tests and answer shapes of a project whose backend does not generate its ``tests`` or does not
    answer with ``uniform_responses``."""
    text = GUIDE
    if not tests:
        text = text.replace(_TESTS_GUIDE, _NO_TESTS_GUIDE)
    if not uniform_responses:
        text = text.replace(_UNIFORM_GUIDE, _NOT_UNIFORM_GUIDE)
    if gui:
        text = text.replace(_NO_GUI_GUIDE, GUI_GUIDE)
    return text


def guide_for(generated: "Sequence[GeneratedDir]", kinds: Sequence[str] = ()) -> str:
    """The guide of a project with the outputs ``generated``: an option counts as on unless an output that
    has it leaves it off. An output whose generator brings its own guide is described by that text, with
    ``{dir}`` as the output's folder; one that is no web application by the guide of its kind of model.
    Without outputs, the guide of ``kinds``. The guide to BESSER's backend and web app stays for the others."""
    own: dict[str, str] = {}  # what a generator says of its output -> the marks of the outputs it says it of
    for output in generated:
        if output.guide:
            said = output.guide.replace("{dir}", output.path).rstrip("\n") + "\n"
            own[said] = own.get(said, "") + output.mark
    web = [output for output in generated if not output.guide and not output.kinds]
    # The guide to the backend covers the other outputs of its class diagram.
    plain = [output for output in generated if output.kinds and not (web and output.kinds == ("domain",))]
    of_kinds = kind_guide(list(dict.fromkeys(kind for output in plain for kind in output.kinds)) or
                          ([] if generated else kinds), [output.path for output in plain])
    texts = [of_kinds] if of_kinds else []
    if web or not (own or texts):
        texts.insert(0, _builtin_guide(web))
    # The marked ones last: all that follows a mark, up to the next one, is the text of that generator.
    texts += [marks + said for said, marks in sorted(own.items(), key=lambda item: bool(item[1]))]
    return "\n".join(texts) + "".join(output.mark for output in generated if not output.guide)


def _builtin_guide(generated: "Sequence[GeneratedDir]") -> str:
    """The guide to BESSER's own generators, for the outputs ``generated``."""
    text = guide_text(
        gui=any(output.reads_gui for output in generated),
        tests=all(output.generates_tests is not False for output in generated),
        uniform_responses=all(output.uniform_responses is not False for output in generated),
    )
    # The file for hand-written backend code by its path, when the project has one: "beside main_api.py"
    # left a small model writing it in the project folder, where nothing loads it.
    files = sorted({f"{output.path}/{output.extension_file}" for output in generated if output.extension_file})
    if len(files) == 1:
        text = text.replace(_EXTENSION_FILE, f"`{files[0]}`", 1)
        # ... and wherever else the guide names it or the database beside it: 'in its folder' sent sessions
        # looking for both.
        folder = files[0].rsplit("/", 1)[0]
        text = text.replace("`extensions.py`", f"`{files[0]}`")
        text = text.replace("(`data/*.db` there)", f"(`{folder}/data/*.db`)")
    # The file for hand-written UI by its path too, when the project has one frontend.
    own_ui = sorted({f"{output.path}/{output.frontend_extension_file}" for output in generated
                     if output.frontend_extension_file})
    if len(own_ui) == 1:
        text = text.replace(_FRONTEND_EXTENSION_FILE, f"`{own_ui[0]}`")
    elif not own_ui:
        text = text.replace(_OWN_UI_GUIDE, "")  # no frontend of the project loads such a file
    return text


@dataclass(frozen=True)
class GeneratedDir:
    """An output folder of ``besser.toml``, relative to the project folder, and the file in it that is the user's."""

    path: str
    extension_file: str | None = None
    reads_gui: bool = False
    # The options of the output's generator that change what the guide says; None: it has no such option.
    generates_tests: bool | None = None
    uniform_responses: bool | None = None
    # What the output's generator says of its own output (``GeneratorInterface.agent_guide``), in place of
    # the guide to BESSER's backend and web app; None: it has nothing of its own to say.
    guide: str | None = None
    # The output's generator was not read (unknown, not importable, or the project's own before a build): what
    # the guide should say of it is not known.
    unknown: bool = False
    # The file of the output's frontend that is the user's (``GeneratorInterface.frontend_extension_file``).
    frontend_extension_file: str | None = None
    # The kinds of model of an output that is no web application (a script, a file, a deployment).
    kinds: tuple[str, ...] = ()
    # Its generator is the project's own, which only a build of this output runs.
    own: bool = False

    @property
    def mark(self) -> str:
        """The line of the guide that keeps, for a build that does not run the project's own generator of this
        folder, what its class told the last time; its ``guide`` follows the line. Empty for the other outputs."""
        if not self.own or self.unknown:
            return ""
        told = {name: value for name, value in vars(self).items()
                if name not in ("own", "guide") and value != getattr(GeneratedDir, name, None)}
        return f"<!-- besser-guide:own {json.dumps(told)} -->\n"


def _marked(guide: str) -> dict[str, GeneratedDir]:
    """The outputs that ``guide`` has a mark of, by folder, as their generators told when they ran."""
    kept: dict[str, GeneratedDir] = {}
    said, pieces = None, _OWN_MARK.split(guide)
    for mark, text in zip(pieces[-2::-2], pieces[:0:-2]):  # from the last to the first
        said = text.rstrip("\n") or said  # marks in a row are of outputs with the same text
        try:
            told = {"kinds": (), **json.loads(mark)}
            output = GeneratedDir(**{**told, "kinds": tuple(told["kinds"])}, guide=said, own=True)
        except (TypeError, ValueError):  # edited by hand: the text of an output that is not known
            output = GeneratedDir(mark)
        kept[output.path] = output
    return kept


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
            lines.append(f"!{root}/{folder.extension_file}")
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


def written_guide(folder: Path, marks: bool = False) -> str | None:
    """The guide in the ``AGENTS.md`` of ``folder``, with its ``marks`` or without; None when it has none."""
    try:
        block = _block_pattern(_GUIDE_BEGIN, _GUIDE_END).search(read_lf(folder / AGENTS_FILENAME))
    except (OSError, UnicodeDecodeError):
        return None
    guide = block[0][len(_GUIDE_BEGIN):-len(_GUIDE_END)].lstrip("\n") if block else None
    return guide if marks or guide is None else _OWN_MARK.sub("", guide)


def _guide_block(generated: Sequence[GeneratedDir]) -> str:
    return f"{_GUIDE_BEGIN}\n{guide_for(generated)}{_GUIDE_END}"


def write_agent_files(folder: Path, generated: Sequence[GeneratedDir], warnings: list[str]) -> list[str]:
    """Write or update the guide in ``AGENTS.md``, the import of it in ``CLAUDE.md``, and ``.ignore``.

    What people wrote in those files is kept: the guide and the ignore rules are blocks between
    markers, replaced in place; one that exists stays when an output is ``unknown``, as a build wrote what is
    not known here. A block that cannot be replaced is a warning in ``warnings``. Returns the files that changed.

    Raises:
        OSError, UnicodeDecodeError: A file cannot be read or written.
    """
    changed: list[str] = []
    unknown = any(output.unknown for output in generated)
    if not (unknown and _has_block(folder / AGENTS_FILENAME, _GUIDE_BEGIN)):
        _update_block(folder / AGENTS_FILENAME, _GUIDE_BEGIN, _GUIDE_END, _guide_block(generated), changed, warnings)
    claude = folder / CLAUDE_FILENAME
    claude_text = read_lf(claude)
    if CLAUDE_IMPORT not in claude_text.split():
        update_file(claude, f"{claude_text.rstrip()}\n\n{CLAUDE_IMPORT}\n" if claude_text.strip()
                    else f"{CLAUDE_IMPORT}\n", changed)
    if not (unknown and _has_block(folder / IGNORE_FILENAME, _IGNORE_BEGIN)):
        _update_block(folder / IGNORE_FILENAME, _IGNORE_BEGIN, _IGNORE_END, ignore_block(generated), changed, warnings)
    return changed


def sync_guide(folder: Path, generated: Sequence[GeneratedDir], warnings: list[str]) -> list[str]:
    """Bring the guide in ``AGENTS.md`` up to the outputs of ``besser.toml`` and their options, when it has
    the guide's block; ``AGENTS.md`` without one is left alone. An output whose generator, the project's own, was
    not run keeps its text; one that never ran has none. Returns the files that changed."""
    agents = folder / AGENTS_FILENAME
    # A generator that could not be read may bring its own guide: the one there is stays until it loads.
    if not _has_block(agents, _GUIDE_BEGIN) or any(output.unknown and not output.own for output in generated):
        return []
    written = written_guide(folder, marks=True) or ""
    kept = _marked(written)
    outputs = [kept.get(output.path, output) if output.unknown else output for output in generated]
    known = [output for output in outputs if not output.unknown]
    not_run = [output.path for output in outputs if output.unknown]
    unmarked, new = (_OWN_MARK.split(guide)[0].rstrip() for guide in (written, guide_for(known)))
    # A mark of a folder that is no output any more, or text without a mark after BESSER's, which ends in these words.
    if not_run and (kept.keys() - {output.path for output in generated} or not (
            unmarked in ("", new) or unmarked.endswith(GUIDE.rstrip().rsplit(",", 1)[1]))):
        warnings.append(f"the guide in {agents.as_posix()} was left as it is and can be out of date: which of its text "
                        f"is of the generator of {', '.join(not_run)}, which was not run, is not known. 'besser build' "
                        "without a name brings it up to date")
        return []
    changed: list[str] = []
    _update_block(agents, _GUIDE_BEGIN, _GUIDE_END, _guide_block(known), changed, warnings)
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
