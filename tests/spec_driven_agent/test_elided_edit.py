"""An abbreviated quote must be named as such, refused, and bounded.

A recorded run (Qwen3-30B-A3B-Instruct): 38 modify_file calls, 37 failed.
The model sent `contact_id:...` and `contact = rel...` instead of the real
lines; "..." was in 37/38 old_text and 38/38 new_text, so the single edit that
applied wrote an ellipsis into sql_alchemy.py. The error said "make sure
old_text matches exactly including whitespace/indentation", so the model
re-read the file and re-elided - 37 times, 1043s, $0.63. The loop guard only
appended "Move on." to the result and was ignored 61 times.
"""
import pytest

from besser.spec_driven_agent.agent.edit_apply import added_elision, find_elision
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor


# -- detector: the live shapes it must catch ----------------------------
@pytest.mark.parametrize("line", [
    "    contact_id:...",
    "    contact = rel...",
    "    # ... rest of the methods unchanged",
    "        totalPrice = compute...",
    "    // remaining fields unchanged ...",
])
def test_abbreviations_are_detected(line):
    assert find_elision(line) is not None


# -- and the legitimate Python it must NOT catch ------------------------
@pytest.mark.parametrize("line", [
    "    name: str = Field(...)",
    "    q: int = Query(...)",
    "    def method(self) -> int: ...",
    "    arr = a[..., 0]",
    "    x = foo(a, ...)",
    "    # ...and the row still points at the old id",
    "    contact_id: Mapped_[int] = mapped_column(ForeignKey_('person.id'))",
    "",
    "    plain code with no dots at all",
])
def test_legitimate_code_is_not_flagged(line):
    assert find_elision(line) is None


def test_reports_the_line_number_and_text():
    block = "class Booking(Base):\n    id: int\n    contact_id:...\n"
    got = find_elision(block)
    assert got is not None
    line_no, line = got
    assert line_no == 3
    assert "contact_id" in line


def test_first_elision_wins():
    block = "a = rel...\nb = other...\n"
    assert find_elision(block)[0] == 1


# Files the detector is known to fire on, and why each is acceptable. A bare
# count was the wrong shape: it scanned 2,000+ files with no headroom, so any
# new file anywhere in the product broke this test for reasons unrelated to
# edit_apply - it tripped twice in one day on unrelated work. Naming them
# makes a new offender an explicit decision rather than a mystery failure.
_ACCEPTED_ELISION_HITS = {
    # Legal Python stub bodies: a dots-only line IS the statement.
    "error_handler.py",
    "quantum_diagram_processor.py",
    # The detector's own module, describing the form it catches.
    "edit_apply.py",
}


def test_false_positives_stay_bounded():
    """The detector is useless if it fires all over our own source.

    Accepting the dots-only line costs a handful of legal stub bodies. That
    is the measured price of catching the form that corrupted
    booking_methods.py. This fails if a change makes the detector noisier,
    and names what it newly fired on.
    """
    import pathlib
    flagged = set()
    # Derived from the package, not a parent hop count: the hop count was
    # 3 while these tests lived at tests/generators/llm/ and silently became
    # wrong when they moved one level up. On Windows it did not even fail
    # loudly -- parents[3]/"besser" case-insensitively matched the repo root
    # BESSER/, so this scanned tests/ too and flagged the test files.
    import besser
    root = pathlib.Path(besser.__file__).resolve().parent
    for path in root.rglob("*.py"):
        try:
            if find_elision(path.read_text(encoding="utf-8")):
                flagged.add(path.name)
        except OSError:
            continue

    unexpected = flagged - _ACCEPTED_ELISION_HITS
    assert not unexpected, (
        f"the elision detector newly fires on {sorted(unexpected)}. Either that "
        f"source has an ellipsis reading as an elided edit - reword it - or it "
        f"is a genuine new stub body, in which case add it to "
        f"_ACCEPTED_ELISION_HITS with the reason."
    )


# -- executor behaviour -------------------------------------------------
REAL_FILE = (
    'class Booking(Base):\n'
    '    __tablename__ = "booking"\n'
    '    totalPrice: Mapped_[float] = mapped_column(Float_)\n'
    '    contact_id: Mapped_[int] = mapped_column(ForeignKey_("person.id"))\n'
)

# Verbatim from the failing run.
ELIDED_OLD = (
    'class Booking(Base):\n'
    '    __tablename__ = "booking"\n'
    '    totalPrice: Mapped_[float] = mapped_column(Float_)\n'
    '    contact_id:...\n'
)


@pytest.fixture
def executor(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    (tmp_path / "sql_alchemy.py").write_text(REAL_FILE, encoding="utf-8")
    return ToolExecutor(str(tmp_path))


def _modify(ex, old, new):
    return ex._modify_file({"path": "sql_alchemy.py", "old_text": old, "new_text": new})


def test_elided_old_text_blames_the_abbreviation_not_whitespace(executor):
    err = _modify(executor, ELIDED_OLD, REAL_FILE)["error"]
    assert "abbreviates" in err
    assert "contact_id:..." in err
    assert "whitespace" not in err.lower(), "the misleading hint must not lead"


def test_elided_new_text_is_refused_before_touching_the_file(executor, tmp_path):
    before = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
    res = _modify(executor, '    totalPrice: Mapped_[float] = mapped_column(Float_)',
                  '    totalPrice = compute...')
    assert "error" in res and "abbreviates" in res["error"]
    assert (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8") == before


def test_a_placeholder_preserved_verbatim_is_allowed(executor, tmp_path):
    """Gemini's carve-out, narrowed: preserving a placeholder is a real edit."""
    (tmp_path / "doc.py").write_text("x = rel...\nkeep = 1\n", encoding="utf-8")
    res = executor._modify_file({"path": "doc.py", "old_text": "x = rel...\nkeep = 1",
                                 "new_text": "x = rel...\nkeep = 2"})
    assert "error" not in res, res


def test_a_placeholder_that_changed_text_is_refused(executor, tmp_path):
    """A recorded run leaked 6 elisions and refused 0: an ellipsis anywhere in
    old_text excused every ellipsis in new_text. A CHANGED elided line is a
    new abbreviation, not a preserved one."""
    (tmp_path / "doc.py").write_text("x = rel...\n", encoding="utf-8")
    res = executor._modify_file({"path": "doc.py", "old_text": "x = rel...",
                                 "new_text": "y = rel..."})
    assert "abbreviates" in res.get("error", "")


def test_modify_is_refused_after_three_consecutive_misses(executor):
    for _ in range(3):
        assert "error" in _modify(executor, "nothing like this exists", "z")
    res = _modify(executor, "still nothing", "z")
    assert "refused" in res["error"]
    assert "read_file" in res["error"]


def test_a_good_edit_still_applies(executor, tmp_path):
    res = _modify(executor, '    totalPrice: Mapped_[float] = mapped_column(Float_)',
                  '    totalPrice: Mapped_[float] = mapped_column(Float_, default=0)')
    assert "error" not in res, res
    assert "default=0" in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")


# -- the bare "..." line (recorded run) ----------------------------------
# The model used a dots-only line on 10 of 10 edits to booking_methods.py.
# Four were rejected; the SIX THAT APPLIED spliced a second `try:` inside an
# unclosed one, so the module failed to import: "line 37: expected 'except'
# or 'finally' block". An accepted elision is worse than a rejected one.
RUN13_OLD_TEXT = (
    "        booking = database.query(Booking).first()\n"
    "...\n"
    "        return bill\n"
)


def test_a_dots_only_line_is_an_elision():
    got = find_elision(RUN13_OLD_TEXT)
    assert got is not None
    assert got[0] == 2


@pytest.mark.parametrize("line", ["...", "    ...", "\t...", "   ...   "])
def test_bare_ellipsis_at_any_indent(line):
    assert find_elision(line) is not None


@pytest.mark.parametrize("line", [
    "    def f(self) -> int: ...",     # one-line stub keeps the code on the line
    "    x: str = Field(...)",
    "    arr = a[..., 0]",
    "    result = call(...)",
])
def test_inline_ellipsis_is_still_legitimate(line):
    assert find_elision(line) is None


def test_run13_old_text_is_refused_by_the_executor(tmp_path):
    """End to end: the shape that corrupted booking_methods.py is rejected."""
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    (tmp_path / "m.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    ex = ToolExecutor(str(tmp_path))
    res = ex._modify_file({"path": "m.py", "old_text": RUN13_OLD_TEXT,
                           "new_text": "a = 1\n...\nb = 2\n"})
    assert "error" in res
    assert "abbreviates" in res["error"]
    assert (tmp_path / "m.py").read_text(encoding="utf-8") == "a = 1\nb = 2\n"


# -- prose that ends in dots ----------------------------------------------
_PAGE = 'export function Books() {\n  return (\n    <main>\n      <h1>Books</h1>\n    </main>\n  );\n}\n'
_HEADING = "      <h1>Books</h1>\n"
_STATUS = _HEADING + '      <p role="status">\n        Loading books...\n      </p>\n'


@pytest.mark.parametrize("name, before, old, new", [
    ("Books.tsx", _PAGE, _HEADING, _STATUS),
    ("report.py", "def report():\n    return 1\n", "    return 1\n",
     "    # This takes a moment...\n    return 1\n"),
    ("api.ts", "export const a = 1;\n", "export const a = 1;\n", "// Kept for older clients...\nexport const a = 1;\n"),
    ("README.md", "# Books\n\nRun it.\n", "Run it.\n", "Run it.\nThe first start takes a minute...\n"),
])
def test_prose_ending_in_dots_is_not_an_abbreviation(tmp_path, name, before, old, new):
    """An edit adding the text "Loading books..." on its own line was refused as abbreviated code, again on
    each resend, and the agent was then told to rewrite the whole file. write_file took the same text."""
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    (tmp_path / name).write_text(before, encoding="utf-8")
    executor = ToolExecutor(str(tmp_path))
    read = executor._read_file({"path": name})
    assert "error" not in executor._modify_file({"path": name, "old_text": old, "new_text": new})
    assert (tmp_path / name).read_text(encoding="utf-8") == before.replace(old, new)

    (tmp_path / name).write_text(before, encoding="utf-8")
    line = before[:before.index(old)].count("\n") + 1
    result = executor.execute_typed("replace_file_lines", {
        "path": name, "read_id": read["read_id"], "start_line": line, "end_line": line, "new_text": new})
    assert "abbreviates" not in str(result), result


@pytest.mark.parametrize("text", [
    "      <ul>\n        {books.map...\n      </ul>",
    "      <p>\n        ...\n      </p>",
    "      <p>\n        rest of the page...\n      </p>",
    "    const rows...\n    return <p>a</p>",
    "    return bill...\n",
    "      <Button\n        label...\n      />",
])
def test_abbreviated_tsx_is_still_detected(text):
    assert added_elision(text, "", "src/Books.tsx") is not None


# -- prose-shaped lines that stand for the code an edit drops ---------------
_ROUTES = ('''@router.get("/order/")
def list_orders():
    return []


@router.post("/order/")
def create_order():
    return {}


@router.delete("/order/{id}")
def delete_order(id: int):
    return {}
''')
_LIST = "    <ul>\n      <li>One</li>\n      <li>Two</li>\n      <li>Three</li>\n    </ul>\n"
_EXPORTS = "export const a = () => 1;\nexport const b = () => 2;\nexport const c = () => 3;\n"


@pytest.mark.parametrize("phrase", ["other routes", "keep the other functions", "same for the others",
                                    "existing functions", "more items"])
@pytest.mark.parametrize("name, before, start, end, new", [
    ("orders.py", "router = APIRouter()\n" + _ROUTES, 2, 14,
     '@router.get("/order/")\ndef list_orders():\n    return [1]\n\n\n# %s...\n'),
    ("List.tsx", "export function List() {\n  return (\n" + _LIST + "  );\n}\n", 4, 7,
     "      <li>One</li>\n      %s...\n    </ul>\n"),
    ("api.ts", _EXPORTS, 1, 3, "export const a = () => 9;\n// %s...\n"),
    ("README.md", "# Shop\n\nInstall.\n\nRun.\n\nDeploy.\n", 3, 7, "Install it first.\n\n%s...\n"),
])
def test_a_comment_or_text_in_place_of_dropped_code_is_refused(tmp_path, name, before, start, end, new, phrase):
    """Any comment or JSX text ending in dots passed as prose. An edit of three routes to one plus
    "# other routes..." answered "modified" and the POST and DELETE routes were gone."""
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    (tmp_path / name).write_text(before, encoding="utf-8")
    executor = ToolExecutor(str(tmp_path))
    read = executor._read_file({"path": name})
    old = "".join(before.splitlines(keepends=True)[start - 1:end])
    whole = executor._modify_file({"path": name, "old_text": old, "new_text": new % phrase})
    hunks = executor._modify_file({"path": name, "edits": [{"old_text": old, "new_text": new % phrase}]})
    lines = executor.execute_typed("replace_file_lines", {
        "path": name, "read_id": read["read_id"], "start_line": start, "end_line": end, "new_text": new % phrase})
    for result in (whole, hunks, lines):
        assert "abbreviates" in str(result), result
    assert (tmp_path / name).read_text(encoding="utf-8") == before


def test_a_kept_placeholder_does_not_hide_a_new_one():
    """Only the first dotted line was compared with the replaced text."""
    assert added_elision("x = rel...\ny = other...\n", "x = rel...\ny = 1\n") == (2, "y = other...")


def test_a_refused_edit_says_how_to_write_the_dots(executor):
    """A line only its author can tell from an abbreviation, like the value of ``msg: Loading...``."""
    error = _modify(executor, '    __tablename__ = "booking"', "    note: Loading...")["error"]
    assert "abbreviates" in error and "'\u2026'" in error


# -- three dots are also syntax, and "remaining" is also a name ----------
CODE_WITH_DOTS_AND_A_PHRASE = [
    "return { ...event, remainingSeats: left };",
    "return { ...rest, elements: remaining, components };",
    "const remaining = { ...indeg };",
    "const all = [...remaining, item];",
    "const all = [...(remaining ?? []), item];",
    "const all = [...new Set(remaining)];",
    "const all = [...(remaining as Item[]), item];",
    "const [first, ...remaining] = items;",
    "function sum(...remaining: number[]) {",
    "...remaining.map((message) => ({ message }))",
    "    ...unchanged,",
    "{ ...defaults, status: 'unchanged' }",
    "const a = { ...b }; // remaining seats",
    '<Row {...props} label="Remaining" />',
    "toast(`Saving... ${remaining} left`);",
    "remaining: int = Field(..., ge=0)",
    "left: int = Query(..., description='remaining seats')",
    "x = a[..., remaining]",
]
PLACEHOLDERS = [
    "// ... rest of the code",
    "// ...rest of the component",
    "// remaining fields unchanged ...",
    "// (rest of the code unchanged) ...",
    "// fields: a, b, etc. ...",
    "/* previous code ... */",
    "{/* ... rest of the form ... */}",
    "<!-- ... remaining rows ... -->",
    "# ... remaining routes unchanged",
    "x = 1  # same as before ...",
    "x = rel...  # unchanged",
    "...  # unchanged",
    "...existing code...",
    "...rest of the handlers,",
    "{ ...rest of the fields }",
    "return { ...s, ...existing code };",
    "return { ...the rest of the state };",
    "{ ...unchanged... }",
    "[ ...existing code..., item ]",
    "foo(...remaining arguments)",
]


@pytest.mark.parametrize("line", CODE_WITH_DOTS_AND_A_PHRASE)
def test_code_that_uses_three_dots_is_not_an_abbreviation(line):
    assert find_elision(line) is None


@pytest.mark.parametrize("line", PLACEHOLDERS)
def test_a_placeholder_is_still_found(line):
    assert find_elision(line) is not None


@pytest.mark.parametrize("name, old, new", [
    ("store.ts", "  return { ...s, count: 1 };", "  return { ...s, remaining: s.total - 1 };"),
    ("schemas.py", "    seats: int = Field(..., ge=0)", "    remaining: int = Field(..., ge=0)"),
])
@pytest.mark.parametrize("tool", ["modify_file", "edits", "replace_file_lines"])
def test_such_code_is_written(tmp_path, tool, name, old, new):
    before = {"store.ts": f"const next = (s: State) => {{\n{old}\n}};\n",
              "schemas.py": f"from pydantic import BaseModel, Field\n\nclass Event(BaseModel):\n{old}\n"}[name]
    line = before.split("\n").index(old) + 1
    (tmp_path / name).write_text(before, encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))
    read = executor.execute_typed("read_file", {"path": name}).payload
    arguments = {"modify_file": {"old_text": old, "new_text": new},
                 "edits": {"edits": [{"old_text": old, "new_text": new}]},
                 "replace_file_lines": {"read_id": read["read_id"], "start_line": line, "end_line": line, "new_text": new}}
    result = executor.execute_typed("modify_file" if tool == "edits" else tool, {"path": name, **arguments[tool]})
    assert result.payload.get("status") == "modified", result.payload
    assert (tmp_path / name).read_text(encoding="utf-8") == before.replace(old, new)
