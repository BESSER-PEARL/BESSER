---
name: metamodel-change
description: Change the B-UML metamodel (add, rename or constrain a class, attribute or relationship under besser/BUML/metamodel/) and carry the change through converters, code builder, generators, agent serializer, docs and tests. Use for any metamodel addition or behavior change.
---

# Change the B-UML metamodel

A metamodel field is read in many places that do not import it by name, so a change that only touches
`besser/BUML/metamodel/` silently drops data somewhere else (the editor loses it on save, a project export
loses it, a generator ignores it). Use the list below as the checklist; #904 ("optional value ranges", `git show
--stat` on its merge) is a complete worked example touching each of these.

## Where the change has to go

1. **Metamodel** `besser/BUML/metamodel/<kind>/`: a private attribute with a property and a validating setter
   that fails fast (as `NamedElement.name` does). Rules the setter cannot check (cross-element) go in
   `validate()`, which collects errors and returns them; it does not raise, because `/validate-diagram` reports
   every error in one response. "Many" is `UNLIMITED_MAX_MULTIPLICITY`.
   Renaming or removing a public attribute breaks user model scripts: keep a deprecated alias or document the
   migration in the release notes.
2. **Editor JSON, both directions**: `json_to_buml/<kind>_processor.py` **and** `buml_to_json/<kind>_converter.py`
   under `besser/utilities/web_modeling_editor/backend/services/converters/`. One direction only means the editor
   drops the field on the next round trip. Update the wire contract in `docs/source/migrations/uml-v4-shape.md`.
3. **Python code builder** `besser/utilities/buml_code_builder/<kind>_model_builder.py`: the B-UML -> `.py`
   export must emit the new field, escaped with `_escape_python_string` for user strings.
4. **Generators** that should honor the field (grep `besser/generators/` for the neighbouring attribute).
5. **Spec-Driven Agent**: `besser/spec_driven_agent/model_serializer.py` (what the LLM sees of the model) and,
   if the agent may edit it, `planning/model_change.py`.
6. **Notations** (PlantUML/OCL grammars under `besser/BUML/notations/`) only if the textual syntax should carry
   it; grammar and listener change together.
7. **Docs**: `docs/source/buml_language/model_types/<kind>.rst`, plus each generator page whose output changes.
8. **Frontend**: a new field the user edits needs an editor change in BESSER-Web-Modeling-Editor (the submodule).
   Implement it there, then bump the submodule pointer here; link both PRs and say which merges first.

## Tests

- Setter and `validate()` behavior: `tests/BUML/metamodel/<kind>/` (pattern:
  `tests/BUML/metamodel/structural/test_property_value_range.py`). Include one value that must be rejected.
- Round trip JSON -> B-UML -> JSON is identity:
  `tests/utilities/web_modeling_editor/backend/services/converters/test_converter_roundtrip.py`.
- Code builder: `tests/utilities/buml_code_builder/test_builders.py` (the built `.py` executes back to an equal
  model).
- Every generator you changed, and `tests/spec_driven_agent/test_model_serializer.py` if step 5 applied.

## Done when

```bash
python -m pytest tests/BUML tests/utilities tests/generators -n auto -q
ruff check besser/ && lint-imports
python docs/check_docs.py --offline
```
pass. If the request/response shape of an endpoint changed, also follow the `backend-api-change` skill.
