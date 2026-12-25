"""The inventory opens with what the generated code already does, read from the generated files.

The planner is told to skip what the generator provided, and is given file names. So it guesses,
and plans to add or to check what is there. Four real runs of 25 December 2026 (bench case 2: a
web app with a GUI model, Sonnet 5.5, planner Haiku 5.5; the request adds two booking rules, all
in the backend): every one planned "show the 409 message in the booking form", three planned
"enforce the model constraint endAfterStart, add it only if missing". The coding agent then read
``FormBlock.tsx``, ``errorText.ts``, the generated client, the pages and ``TableComponent.tsx`` to
find that both are there: 3 turns in each of the two first runs, 131,745 of 1,074,511 and 149,500
of 463,811 loop prompt tokens.

Both facts are in the generated files: a validator per invariant in ``pydantic_classes.py``
(the request schemas of the create, bulk create and update routes), and ``errorText.ts`` behind
every generated form, table and method button. The inventory, which the planner and the agent both
get, now states them first. A scaffold without them says nothing.
"""

from pathlib import Path

import besser.generators.react as react_generator
from besser.spec_driven_agent.agent.prompt_builder import build_inventory

HEADER = "Already provided by the generated code"
SCHEMAS = '''from pydantic import BaseModel, field_validator, model_validator


class BookingCreate(BaseModel):
    startsAt: str
    endsAt: str

    @model_validator(mode='after')
    def validate_endAfterStart(self):
        """OCL Constraint: endAfterStart"""
        if not (self.endsAt > self.startsAt):
            raise ValueError("Constraint 'endAfterStart' violated: self.endsAt > self.startsAt")
        return self


class MachineCreate(BaseModel):
    hourlyRate: float

    @field_validator('hourlyRate')
    def validate_positiveRate(cls, value):
        """OCL Constraint: positiveRate"""
        return value
'''
TEMPLATES = Path(react_generator.__file__).parent / "templates" / "src" / "components"


def _write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_the_invariants_the_generated_schemas_enforce_are_named_first(tmp_path):
    _write(tmp_path, "web_app/backend/pydantic_classes.py", SCHEMAS)
    _write(tmp_path, "web_app/backend/main_api.py", "app = None\n")

    inventory = build_inventory(str(tmp_path), None, "generate_web_app")

    assert inventory.startswith(HEADER)
    assert ("enforced by the generated request schemas (web_app/backend/pydantic_classes.py), on every route "
            "that reads them: endAfterStart, positiveRate.") in inventory
    assert inventory.index(HEADER) < inventory.index("Generator `generate_web_app` produced")


def test_an_invariant_the_generator_could_not_enforce_is_not_named(tmp_path):
    """The schema template leaves such an invariant as a comment: saying it is enforced would
    make the planner drop a real requirement."""
    skipped = ('    # OCL constraint \'noOverlap\' is not enforced here: it needs other records.\n'
               '    # """OCL Constraint: noOverlap"""\n')
    _write(tmp_path, "backend/pydantic_classes.py", SCHEMAS + "\n\nclass RoomCreate(BaseModel):\n    seats: int\n" + skipped)

    inventory = build_inventory(str(tmp_path), None, "generate_fastapi_backend")

    assert "endAfterStart, positiveRate." in inventory
    assert "noOverlap" not in inventory.split("Generator `")[0]


def test_the_generated_screens_are_said_to_show_what_the_backend_refuses(tmp_path):
    _write(tmp_path, "web_app/frontend/src/components/runtime/errorText.ts", "export const errorText = 1;\n")

    inventory = build_inventory(str(tmp_path), None, "generate_web_app")

    assert inventory.startswith(HEADER)
    assert "is shown to the user as that message" in inventory
    # Real runs with the block wrote shorter refusals than runs without it ("already booked for an
    # overlapping time" against "Machine 'Lathe' is already booked from ... to ..."): the planner no
    # longer asked for a message "so the user sees why". The block now says what the message is for.
    assert "it names what was refused and why (which record, which values)" in inventory
    assert "(web_app/frontend/src/components/runtime/errorText.ts)" in inventory


def test_it_follows_the_files_not_the_generator(tmp_path):
    """The backend generator writes the same schemas: its inventory names the invariants too."""
    _write(tmp_path, "backend/pydantic_classes.py", SCHEMAS)

    inventory = build_inventory(str(tmp_path), None, "generate_fastapi_backend")

    assert "(backend/pydantic_classes.py), on every route that reads them: endAfterStart, positiveRate." in inventory
    assert "is shown to the user" not in inventory


def test_a_scaffold_with_neither_says_nothing(tmp_path):
    _write(tmp_path, "backend/pydantic_classes.py", "from pydantic import BaseModel\n\n\nclass BookCreate(BaseModel):\n    title: str\n")
    _write(tmp_path, "backend/main_api.py", "app = None\n")

    inventory = build_inventory(str(tmp_path), None, "generate_fastapi_backend")

    assert HEADER not in inventory
    assert inventory.startswith("Generator `generate_fastapi_backend` produced 2 files:")


def test_the_same_inputs_give_the_same_text(tmp_path):
    """A prompt cache hits only on an identical prefix."""
    _write(tmp_path, "web_app/backend/pydantic_classes.py", SCHEMAS)
    _write(tmp_path, "web_app/frontend/src/components/runtime/errorText.ts", "export const errorText = 1;\n")

    assert build_inventory(str(tmp_path), None, "generate_web_app") == build_inventory(
        str(tmp_path), None, "generate_web_app")


def test_what_it_says_is_true_of_the_generators():
    """The sentences describe the generators' templates: the three components that show a failed
    request go through ``errorText``, which passes the server's ``detail`` on, and the schema
    template writes the docstring the invariants are read from."""
    for component in ("runtime/FormBlock.tsx", "table/TableComponent.tsx.j2", "MethodButton.tsx.j2"):
        assert "errorText(" in (TEMPLATES / component).read_text(encoding="utf-8"), component
    assert "sentence(detail)" in (TEMPLATES / "runtime" / "errorText.ts.j2").read_text(encoding="utf-8")
    pydantic_templates = Path(react_generator.__file__).parent.parent / "pydantic_classes" / "templates"
    template = (pydantic_templates / "pydantic_classes_template.py.j2").read_text(encoding="utf-8")
    # Both validators it writes carry the docstring and raise; a skipped or rejected one is comment lines.
    assert template.count('"""OCL Constraint: {{ constraint.constraint_name }}"""') == 2
    assert "constraint.skipped or constraint.rejected" in template and "comment_line" in template
