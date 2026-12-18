---
name: traceable-generator
description: Instrument a BESSER generator so its traced_files record which output lines come from which model element (line-level traceability). Use when asked to make a generator traceable or to add trace links.
---

# Make a generator traceable

Every generator already gets file-level trace links from the traced endpoints with no code. This adds
line-level links. Full guide: `docs/source/generators/traceable_generator.rst`. Helpers live in
`besser/utilities/generation_trace.py` and `GeneratorInterface`.

1. Build the Jinja environment with `traced_environment(templates_dir_or_loader, **env_options)`; it adds
   `TraceExtension`.
2. In templates wrap an element's block in `{% trace element, "label" %}…{% endtrace %}` (rule
   `<template>#<label>`; the label defaults to the metaclass). Elements without an `id` render untraced.
3. Write each render with `self._write_traced(relative_path, rendered, *sources, output_dir=None)`. It strips
   the markers, writes UTF-8 with `\n` endings and records `self.traced_files[relative_path]`. A file generated
   as a whole from one element passes `trace_source(element, rule)` as a source. Text that is not a render (a
   user's own config) goes through `self._write_file`. Never assign `traced_files`: it is a property.
4. A composite generator calls `self._merge_traced_files(child, prefix)` after `child.generate()` (`prefix` is
   the child's folder relative to the composite's output dir, `""` if the same). Files an LLM step wrote go in
   `ai_files` (with `ai_llm`).
5. Editor elements get their ids from the `json_to_buml` processors (`converters/element_ids.py`, `EditorIds`).
   A new element kind that a generator traces needs its processor to set the id, and
   `test_traced_generation_all.py` to check it.

## Done when

- A test asserts `traced_files` points at the right lines.
- A test shows a model with ids generates the same bytes as the same model without ids (pattern:
  `tests/generators/backend/test_backend_trace.py`); the trace markers must never leak into output.
- `python -m pytest tests/generators/<name> -q` and `ruff check besser/` pass. The backend needs no change: it
  reads `traced_files` from the generator instance after any run.
