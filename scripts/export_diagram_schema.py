"""Write, or check, the JSON Schema of the v4 diagram format: ``schemas/diagram-v4.schema.json``.

The schema is exported from the Pydantic models in
``besser/utilities/web_modeling_editor/backend/models/diagram_v4.py``, the one source of the format.
The web editor generates its TypeScript types from a copy of the file and the modeling agent checks
its output against one, so a change to the models is committed together with the regenerated file:

    python scripts/export_diagram_schema.py           # rewrite the file
    python scripts/export_diagram_schema.py --check   # exit 1 when the committed file is stale (CI)

The output is deterministic: sorted keys, two-space indent, a final newline.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "diagram-v4.schema.json"

sys.path.insert(0, str(REPO_ROOT))

from besser.utilities.web_modeling_editor.backend.models.diagram_v4 import (
    diagram_json_schema,  # noqa: E402
)


def render() -> str:
    """The schema file's exact text."""
    return json.dumps(diagram_json_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when the committed schema is stale")
    args = parser.parse_args(argv)
    current = render()
    if not args.check:
        SCHEMA_PATH.parent.mkdir(exist_ok=True)
        SCHEMA_PATH.write_text(current, encoding="utf-8", newline="\n")
        print(f"Wrote {SCHEMA_PATH.relative_to(REPO_ROOT).as_posix()}")
        return 0
    committed = SCHEMA_PATH.read_text(encoding="utf-8") if SCHEMA_PATH.is_file() else ""
    if committed == current:
        print("schemas/diagram-v4.schema.json is up to date.")
        return 0
    sys.stdout.writelines(difflib.unified_diff(
        committed.splitlines(keepends=True), current.splitlines(keepends=True),
        "committed: schemas/diagram-v4.schema.json", "models/diagram_v4.py"))
    print("::error::schemas/diagram-v4.schema.json is stale. Run `python scripts/export_diagram_schema.py` "
          "and commit the result.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
