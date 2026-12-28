"""The missing import that killed three runs, fixed without a model.

Live Qwen runs kept shipping the same shape: an edit uses a framework name
the file never imported, the module stops importing, every router that
star-imports it dies, and Phase 3 rolls the whole repair back.

    trilraak  booking_guest = Table(...)   sqlalchemy.Table never imported
    trilraak  datetime                     datetime never imported
    pcovsppe  datetime                     same

trilraak shipped a backend that could not start. pcovsppe and se7k3zbx lost
otherwise-good repairs to the rollback this caused.

The repair is deliberately narrow: exactly one allowlisted module must
export the name, checked by importing it. A wrong import is worse than a
missing one.
"""

import pytest

from besser.spec_driven_agent.repair.import_repair import repair_missing_imports


TRILRAAK = (
    "from sqlalchemy import Column, Integer, String, ForeignKey\n"
    "from sqlalchemy.ext.declarative import declarative_base\n"
    "\n"
    "Base = declarative_base()\n"
    "\n"
    "booking_guest = Table('booking_guest', Base.metadata,\n"
    "    Column('booking_id', Integer, ForeignKey('booking.id')),\n"
    ")\n"
)


def test_the_trilraak_break_is_repaired(monkeypatch):
    repaired, notes = repair_missing_imports("sql_alchemy.py", TRILRAAK)

    assert "Table" in repaired.splitlines()[0], repaired.splitlines()[0]
    assert notes and "Table" in notes[0]
    # The rest of the file is untouched.
    assert "booking_guest = Table('booking_guest', Base.metadata," in repaired
    assert len(repaired.splitlines()) == len(TRILRAAK.splitlines())


def test_a_name_with_no_existing_import_gets_a_new_line():
    source = "def when() -> None:\n    return datetime.now()\n"

    repaired, notes = repair_missing_imports("x.py", source)

    assert "from datetime import datetime" in repaired
    assert "return datetime.now()" in repaired
    assert notes


def test_nothing_is_invented_for_an_unknown_name():
    source = "def go():\n    return ReservedRoom()\n"

    repaired, notes = repair_missing_imports("x.py", source)

    assert repaired == source
    assert notes == []


@pytest.mark.parametrize("name", ["Enum", "Query", "UUID"])
def test_an_ambiguous_name_is_left_alone(name):
    """Enum is enum.Enum OR sqlalchemy.Enum; picking one would be a real bug."""
    source = f"def go():\n    return {name}\n"

    repaired, notes = repair_missing_imports("x.py", source)

    assert repaired == source and notes == []


@pytest.mark.parametrize("use", [
    "UPLOADS = Path('uploads')",
    "HERE = Path(__file__).parent",
    "def read(item_id: int = Path(gt=0)):\n    return item_id",
])
def test_a_missing_path_is_not_taken_for_fastapis(use):
    """Path was added to ``from fastapi import ...`` for file handling code: fastapi's
    Path('uploads') raises an AssertionError, so the app no longer started."""
    source = f"from fastapi import APIRouter\n\n{use}\n"

    assert repair_missing_imports("x.py", source) == (source, [])


def test_a_name_only_pathlib_exports_is_imported():
    repaired, notes = repair_missing_imports("x.py", "ROOT = PurePath('uploads')\n")

    assert "from pathlib import PurePath" in repaired and notes


def test_an_unambiguous_typing_name_is_imported():
    source = "def go(x: Optional) -> None:\n    return None\n"

    repaired, notes = repair_missing_imports("x.py", source)

    assert "from typing import Optional" in repaired and notes


def test_a_file_that_does_not_parse_is_untouched():
    source = "def broken(:\n    pass\n"

    assert repair_missing_imports("x.py", source) == (source, [])


def test_a_clean_file_is_untouched():
    source = "from datetime import datetime\n\nx = datetime.now()\n"

    assert repair_missing_imports("x.py", source) == (source, [])


def test_a_non_python_file_is_untouched():
    source = "const Table = 1;\n"

    assert repair_missing_imports("app.tsx", source) == (source, [])


def test_a_star_import_line_is_not_extended():
    """Appending to 'from x import *' would be a syntax error."""
    source = "from sqlalchemy import *\n\nt = Table('x')\n"

    repaired, _ = repair_missing_imports("x.py", source)

    assert "from sqlalchemy import *" in repaired
    assert "import *, Table" not in repaired


@pytest.mark.parametrize("name", ["id", "type", "list", "date"])
def test_generic_names_are_never_auto_imported(name):
    source = f"def go():\n    return {name}\n"

    repaired, notes = repair_missing_imports("x.py", source)

    assert repaired == source and notes == []


def test_the_repair_reaches_the_file_through_a_real_edit(tmp_path):
    """End to end: the executor writes the fix back to disk."""
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    target = tmp_path / "sql_alchemy.py"
    # A real declarative base. With `Base = None` this edit is genuinely
    # unimportable, and the structural-import guard is right to refuse it.
    target.write_text(
        "from sqlalchemy import Column, Integer\n"
        "from sqlalchemy.orm import declarative_base\n"
        "\nBase = declarative_base()\n", encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))

    payload = executor.execute_typed("modify_file", {
        "path": "sql_alchemy.py",
        "old_text": "Base = declarative_base()",
        "new_text": "Base = declarative_base()\n"
                    "t = Table('x', Base.metadata, Column('id', Integer, primary_key=True))",
    }).payload

    assert payload.get("status") == "modified", payload
    on_disk = target.read_text(encoding="utf-8")
    assert "Table" in on_disk.splitlines()[0], on_disk
    assert payload.get("auto_imports"), "the model was not told about the repair"
    # And the file still parses.
    import ast
    ast.parse(on_disk)


MODELS = "from pydantic import BaseModel\n\n\nclass A(BaseModel):\n" + "".join(
    f"    f{n}: int = {n}\n" for n in range(80)) + "    name: str\n"


def _numbered(snippet):
    """``{line number: text}`` of a success snippet."""
    rows = (row.split("| ", 1) for row in snippet.split("\n") if "| " in row)
    return {int(number): text for number, text in rows if number.strip().isdigit()}


def _assert_snippet_matches_disk(snippet, on_disk):
    lines = on_disk.split("\n")
    shown = _numbered(snippet)
    assert shown, snippet
    for number, text in shown.items():
        assert lines[number - 1] == text, (number, text, snippet)


@pytest.fixture
def models(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    (tmp_path / "models.py").write_text(MODELS, encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.execute_typed("read_file", {"path": "models.py"})
    return executor, tmp_path / "models.py"


def test_a_resent_edit_is_recognized_after_an_import_repair(models):
    """The receipt and snippet were taken BEFORE the repair added its line:
    the resend was told "old_text not found", and the snippet's numbers were
    off by the inserted import."""
    executor, target = models
    edit = {"path": "models.py", "old_text": "    name: str",
            "new_text": "    name: Optional[str] = None"}

    first = executor.execute_typed("modify_file", edit).payload

    assert first["status"] == "modified" and first.get("auto_imports"), first
    on_disk = target.read_text(encoding="utf-8")
    assert "from typing import Optional" in on_disk
    _assert_snippet_matches_disk(first["snippet"], on_disk)
    assert "Optional[str] = None" in first["snippet"], "the edit itself must be shown"
    resent = executor.execute_typed("modify_file", edit).payload
    assert resent.get("status") == "already_applied", resent


def test_a_range_edit_snippet_counts_the_repaired_import(models):
    executor, target = models
    read = executor.execute_typed("read_file", {"path": "models.py"}).payload
    last = MODELS.count("\n")

    result = executor.execute_typed("replace_file_lines", {
        "path": "models.py", "read_id": read["read_id"], "start_line": last,
        "end_line": last, "new_text": "    name: Optional[str] = None"}).payload

    assert result["status"] == "modified" and result.get("auto_imports"), result
    _assert_snippet_matches_disk(result["snippet"], target.read_text(encoding="utf-8"))


def test_a_written_file_reports_its_repaired_size(models):
    executor, target = models

    result = executor.execute_typed("write_file", {
        "path": "models.py", "content": MODELS.replace("name: str", "name: Optional[str] = None")}).payload

    assert result.get("auto_imports"), result
    assert result["size"] == len(target.read_text(encoding="utf-8"))


class TestTheDocumentedBoundary:
    """What this repair deliberately will NOT do.

    Each of these is a case where the answer is a guess, and the module's
    premise is that a wrong import is worse than a missing one: it turns a
    legible NameError into a working import of the wrong thing.

    trilraak's other failure was ``dt_date`` -- an ALIAS. No allowlisted module
    exports that attribute, so it is not repaired. Recovering it means inferring
    that ``dt_date`` stands for ``date``, which is the inference this module
    refuses. Both the module and this file used to cite it as a case they
    handled; they did not.
    """

    @pytest.mark.parametrize("src", [
        "d: dt_date = dt_date.today()\n",
        "x = dt_datetime.now()\n",
        "x: Mapped_[int] = 1\n",
        "t = sa_Table('x')\n",
    ])
    def test_an_aliased_name_is_left_alone(self, src):
        content, notes = repair_missing_imports("m.py", src)

        assert notes == []
        assert content == src, "an aliased name was repaired by guessing"

    @pytest.mark.parametrize("src", [
        "d = date.today()\n",     # datetime.date, but too generic to attribute
        "x = id\n",
        "x = type\n",
        "x: Any = 1\n",
    ])
    def test_a_name_on_the_never_list_is_left_alone(self, src):
        """Too generic to attribute to one module, or shadowing one is the bug."""
        content, notes = repair_missing_imports("m.py", src)

        assert notes == []
        assert content == src

    def test_a_name_two_allowlisted_modules_export_is_left_alone(self):
        """The ambiguity rule, on names that really are exported by both."""
        from besser.spec_driven_agent.repair.import_repair import _exporting_modules

        ambiguous = [n for n in ("Field", "BaseModel", "Enum", "UUID", "Decimal")
                     if len(_exporting_modules(n)) > 1]
        if not ambiguous:
            pytest.skip("no allowlisted name is currently exported by two modules")

        for name in ambiguous:
            src = "x = " + name + "\n"
            assert repair_missing_imports("m.py", src) == (src, []), name

    def test_a_non_python_file_is_left_alone(self):
        src = "const Table = 1;\n"
        assert repair_missing_imports("app.tsx", src) == (src, [])

    def test_the_plain_names_it_does_cover_still_work(self):
        """The boundary tests above must not be satisfied by repairing nothing."""
        content, notes = repair_missing_imports("m.py", "t = Table('x')\n")

        assert notes, "the repair stopped working entirely"
        assert "from sqlalchemy import Table" in content


@pytest.mark.parametrize("source, undefined", [
    # A JavaScript literal: sqlalchemy's ``false`` is a function, and a function is true.
    ("from sqlalchemy import Column\n\ndef secret(user):\n    is_admin = false\n"
     "    return 'data' if is_admin else None\n", "false"),
    ("from sqlalchemy import Column\n\nactive = Column(default=true)\n", "true"),
    ("def clear(item):\n    item.note = null\n", "null"),
    # One use of a renamed parameter left behind: sqlalchemy's ``text`` is a function too.
    ("def save(body: str):\n    return {'saved': str(text)}\n", "text"),
    # A module is used through its attributes, never as a value.
    ("def state(order):\n    return {'status': status}\n", "status"),
])
def test_a_name_used_as_a_value_is_not_given_a_library_function(source, undefined):
    """The import made the undefined name disappear from the checks and the code ran with the
    library's function in place of the value: left alone, it is reported."""
    repaired, notes = repair_missing_imports("backend/main_api.py", source)

    assert (repaired, notes) == (source, [])


@pytest.mark.parametrize("source, added", [
    ("def by_name(db, name):\n    return db.execute(text('select 1'))\n", "from sqlalchemy import text"),
    ("def flag():\n    return false()\n", "from sqlalchemy import false"),
    ("def created():\n    return status.HTTP_201_CREATED\n", "from fastapi import status"),
    ("def new_id():\n    return uuid4()\n", "from uuid import uuid4"),
    ("def route(db=Depends(get_db)):\n    return db\n\ndef get_db():\n    return None\n", "from fastapi import Depends"),
    ("class Item(BaseModel):\n    @computed_field\n    def total(self) -> int:\n        return 1\n",
     "from pydantic import BaseModel, computed_field"),
    ("def size(value: Optional[int]):\n    return value\n", "from typing import Optional"),
    ("def count(db, model):\n    return db.query(func.count(model.id))\n", "from sqlalchemy import func"),
])
def test_a_name_used_as_the_library_exports_it_is_still_imported(source, added):
    repaired, notes = repair_missing_imports("backend/main_api.py", source)

    assert added in repaired and notes


def test_the_datetime_module_used_as_a_module_is_imported_as_one(tmp_path):
    """``from datetime import datetime`` made ``datetime.datetime.now()`` an AttributeError at the request."""
    source = "def now():\n    return datetime.datetime.now()\n"

    repaired, notes = repair_missing_imports("main_api.py", source, root=str(tmp_path))

    assert repaired.startswith("import datetime\n") and notes == ["added 'import datetime'"]
