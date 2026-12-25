---
name: add-generator
description: Add a new deterministic BESSER code generator (B-UML model -> code), register it for the web editor and optionally the Spec-Driven Agent, with tests and docs. Use when asked to add, port or register a generator.
---

# Add a deterministic generator

Goal: a generator that the web editor offers, the registry snapshot tests pin, and the docs list.
The long-form walkthrough is `docs/source/generators/build_generator.rst`; read it if a step below is unclear.
Copy the shape of a small existing generator (for example `besser/generators/pydantic_classes/` or
`besser/generators/sql/`) rather than inventing a new one: review flags a second way of doing something.

## Steps

1. **Package** `besser/generators/<name>/` with a class implementing `GeneratorInterface`
   (`besser/generators/generator_interface.py`): `__init__(self, model, output_dir=None)` and `generate()`.
   `output_dir=None` means `<cwd>/output`. Jinja2 templates go in `besser/generators/<name>/templates/`.
   - Output must be deterministic (same model, same bytes): no timestamps or random names. Reviewers and the
     registry snapshots both rely on it.
   - Temp folders use a `besser_*` prefix from `besser/utilities/web_modeling_editor/backend/constants/constants.py`
     so the hourly cleanup finds them.
   - A heavy optional dependency (torch, tensorflow, ...) is not imported at module level: the registry imports
     generators lazily and the base install must still load.
   - Any user-controlled string written into generated Python goes through `_escape_python_string` /
     `safe_var_name` (`besser/utilities/buml_code_builder/common.py`); otherwise a class name can inject code.
2. **Register** one `GeneratorSpec` in `GENERATORS` in `besser/generators/registry.py`. The editor's
   `SUPPORTED_GENERATORS`, the agent's generator tools and the `besser` command's list are derived from it; there is
   no second list to edit.
   Fields: `class_path` (`"module:Class"`), `output_type` (`"file"` or `"zip"`), `requires_class_diagram`,
   `required_diagram_type`, `download_filename`, `keep_generated_filename`, `needs_beyond_one_diagram`,
   `agent_tool`, and for `besser generate`: `models` (the constructor's model arguments, in order), `declared`
   (constructor keyword arguments that are options, one `GeneratorOption` each: the editor's dialog, the check of a
   request and `docs/source/generators/options.rst` follow from it; run `python docs/write_generator_options.py`) and `label` (what it generates, when
   it has no agent tool); `tests/generators/test_runner.py` checks them against the constructor. Never rename an existing `download_filename`: users script against it.
3. **Snapshots**: `tests/generators/test_generator_registry.py` pins the derived lists, with snapshots in
   `tests/generators/snapshots/`. Update the pinned lists for the new entry; do not loosen the test.
4. **Tests** in `tests/generators/<name>/`, reusing the fixtures of `tests/conftest.py` and
   `tests/generators/conftest.py` (`library_book_author_model`, `simple_library_book_model`, ...). Assert both
   structure (file names, endpoints) and content (the logic is in the output).
5. **Docs**: `docs/source/generators/<name>.rst`, added to a toctree **and** to the "Choosing a Generator" table
   in `docs/source/generators.rst`. The docs gate fails on a page that is in no toctree.
6. **Agent tool** (only if the Spec-Driven Agent should call it): an `agent_tool` on the registry entry (with
   its preview `label`, `output_dir` and run `inputs`), its id in `AGENT_TOOL_ORDER` (`agent_tools()` raises on a
   tool missing from it), a row in `docs/source/spec_driven_agent/tools.rst`, the tool in the pinned lists of
   `test_generator_registry.py`, and in `_HANDLER_CALLS` of
   `tests/spec_driven_agent/test_generic_generator_runner.py`. No handler is needed: every generator tool runs
   through `ToolExecutor._run_generator`.
7. If the generator should report which lines come from which model element, follow the
   `traceable-generator` skill.

## Done when

```bash
python -m pytest tests/generators/<name> tests/generators/test_generator_registry.py tests/generators/test_runner.py -q
python -m pytest tests/spec_driven_agent/test_added_generator_tools.py tests/spec_driven_agent/test_generic_generator_runner.py -q   # step 6 only
ruff check besser/ && lint-imports
python docs/check_docs.py --offline
```
all pass, and you have generated output from a real model and read it.
