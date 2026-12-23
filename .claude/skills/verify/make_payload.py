"""Print a /besser_api/generate-output request body for the library test model.

Usage (from the repo root): python .claude/skills/verify/make_payload.py [generator] > payload.json
The model is `library_book_author` from tests/conftest.py, converted to the editor's v4 JSON the same way
the backend's own buml_to_json does, so the request is what the editor would send.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

from conftest import library_book_author  # noqa: E402
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json import (  # noqa: E402
    class_buml_to_json,
)

generator = sys.argv[1] if len(sys.argv) > 1 else "sqlalchemy"
model = {"version": "4.0.0", "type": "ClassDiagram", **class_buml_to_json(library_book_author())}
print(json.dumps({"title": "Library", "model": model, "generator": generator}))
