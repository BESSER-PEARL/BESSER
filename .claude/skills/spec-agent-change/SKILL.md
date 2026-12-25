---
name: spec-agent-change
description: Change the Spec-Driven Agent (besser/spec_driven_agent/ and backend/services/spec_driven/) - add an agent tool, a validator finding, a config knob or a client-visible SSE field - without breaking its invariants. Use for any change to the agent's tools, validation, pipeline caps, settings or run stream.
---

# Change the Spec-Driven Agent

Reference docs: `docs/source/spec_driven_agent/` (`how_it_works.rst`, `tools.rst`, `validation.rst`,
`configuration.rst`, `runs.rst`, `api.rst`). The engineering log of past changes and why they were made is
`besser/spec_driven_agent/ENGINEERING.md`; search it before redesigning a guard, most exist because of a run
that failed.

## Pick the recipe

**New non-generator tool** — three edits, or the tool is offered on projects that cannot satisfy it:
1. declare it in `agent/tools.py`;
2. add its entry to `_TOOL_MODEL_REQUIREMENTS` in the same file;
3. add a handler to `ToolExecutor._handlers` in `agent/tool_executor.py`.
Then a row in `tools.rst`. `tests/spec_driven_agent/test_added_generator_tools.py` checks the wiring.

**New generator tool** — not here: it is the `agent_tool` of a registry entry; follow the `add-generator` skill
(step 6).

**New validator finding** — the finding needs a stable message prefix, classified in
`validation/issues.py::_classify_issue`. The classifier keys on the prefix, not on which validator produced it,
so an unclassified prefix gets the default severity silently. Severities: `blocker` (drives the auto-fix loop),
`warning` (recorded), `style` (recorded). Add the row to the table in `validation.rst`.

**New setting** — declare the `BESSER_LLM_*` variable once: backend caps and flags on `BackendSettings`
(`backend/settings.py`), engine knobs on `AgentSettings` (`spec_driven_agent/settings.py`). Document it in
`configuration.rst` and, for backend settings, in `docs/source/web_editor_backend.rst`.

**Client-visible field** — the request is `backend/models/spec_driven.py`, the stream is
`services/spec_driven/sse_events.py`; the editor's spec-driven trigger consumes both, so a change here is also a
frontend change (see the `backend-api-change` skill).

## Invariants a change must keep

- Every Phase 3 exit, budget exhaustion included, runs the runtime gate: a run never reports complete while the
  delivered app cannot boot or create a record.
- `planning/gap_analyzer.py` returns `None` (analysis failed), `[]` (scaffold sufficient, Phase 2 may be
  skipped) or a task list. Callers branch on the difference; do not collapse `None` and `[]`.
- Secret redaction goes through `besser/utilities/secret_redaction.py`, imported eagerly. Do not add a fallback
  that disables it: a missing redaction leaks user API keys into SSE frames, ZIPs and GitHub pushes.
- `BESSER_LLM_ENABLE_SHELL_TOOLS` and `BESSER_LLM_ALLOW_CUSTOM_BASE_URL` stay off by default (shell on a shared
  host is RCE; a user-supplied base URL is SSRF). Changing a default is a maintainer decision, not a code change.
- Run events get their sequence number in `run_manager.py` before any subscriber sees the frame; replay
  (`?after=`, `Last-Event-ID`) depends on it.

## Debugging a run

Each run workspace holds `.besser_trace.jsonl` (phases, turns, tool calls, costs, checkpoints, snapshots,
rollbacks, regeneration, findings), `.besser_tool_inputs.jsonl` (untruncated write-tool inputs),
`.besser_checkpoint.json` and `.besser_recipe.json` (final summary, validation issues, authorship split). The
checkpoint is kept unless Phase 2 exited cleanly and Phase 3 finished with no blocker or `validation unverified:`
finding (`issues.keeps_checkpoint`); that is what makes a run resumable. The download sits beside the workspace
in `<run dir>.download/`. The durable event store is SQLite at `BESSER_LLM_RUN_STORE_PATH` or the system temp
directory. Three different records, often confused: the run log (`.besser_trace.jsonl`), the Agent Trace record
(`.agent-trace/<run id>.json`, `state/agent_trace.py`) and the run trace (`state/trace_model.py`, a B-UML
`TraceModel`, only when the request sets `traceabilityEnabled`).

## Done when

```bash
python -m pytest tests/spec_driven_agent/test_prompt_budget.py tests/spec_driven_agent/test_<changed module>.py -q
ruff check besser/ && lint-imports
python docs/check_docs.py --offline
```
pass, and CI is green on the pull request: it runs all of `tests/spec_driven_agent` (almost half an hour on 4 cores
locally, on three runners there). For a behavior change, read the run log `.besser_trace.jsonl` of a real or
replayed run rather than trusting the unit tests alone.
