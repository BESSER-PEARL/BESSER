# CLAUDE.md

BESSER is a low-code, model-driven platform: the B-UML metamodel (Python), code generators from B-UML models,
the Spec-Driven Agent (deterministic scaffold, then an LLM customization loop, then validation with a bounded
auto-fix loop), the FastAPI backend of the web modeling editor at https://editor.besser-pearl.org, and the `besser`
command (`besser/cli/`). The editor
frontend is the git submodule `besser/utilities/web_modeling_editor/frontend` (its own repo and `CLAUDE.md`).
Long-form contributor docs: `docs/source/` (start at `contributor_guide.rst`).

This file holds what the code does not show. Step-by-step procedures are project skills in `.claude/skills/`:
`add-generator`, `traceable-generator`, `metamodel-change`, `spec-agent-change`, `backend-api-change`, `verify`.

## Commands

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"                                                      # makes `besser` importable; pytest, xdist
pip install -r besser/utilities/web_modeling_editor/backend/requirements.txt # FastAPI, openpyxl, governancedsl, ...
pip install ruff import-linter==2.15                                         # the lint job's tools
pip install -r docs/requirements.txt                                         # only for the docs gate
```
The backend requirements are not in the root `requirements.txt`, and most tests need them: without `openpyxl`
pytest fails at collection. `governancedsl` depends on `besser`, so install it after `pip install -e .`, or pip
pulls `besser` from PyPI over your checkout.

```bash
python -m pytest tests/generators/sqlalchemy -q          # targeted: the tests mirror the source tree
python .github/scripts/test_groups.py quick              # CI's quick group, seconds
python -m pytest tests -n auto --dist loadfile -q --tb=short   # the whole suite: about an hour on 4 cores
ruff check besser/                                        # CI lint, rules in pyproject.toml
lint-imports                                              # CI import layers, contracts in pyproject.toml
python docs/check_docs.py --offline                       # CI docs gate: fails on any Sphinx warning
python -m besser.utilities.web_modeling_editor.backend.backend   # backend alone on :9000
python -m besser --help                                   # the `besser` command, from a checkout
docker compose up --build                                 # backend :9000 + frontend :8080
```
Before a push, run the tests of what you changed and the quick group, not the whole suite: CI runs that for every
pull request on 6 runners at once, in 15 to 20 minutes. Read its result with `gh pr checks <number>`.

CI (`.github/workflows/ci.yml`) splits the suite with `.github/scripts/test_groups.py` and runs it on Python 3.12,
and on 3.11 too for pushes and pull requests into `master`. Tests that need `torch`, `bubblewrap`, Node 22 or `tsc`
skip when those are missing; the `agent-*` and `other` groups of CI have them all, so a local skip is not a pass for
those paths.

## Linting
`lint-imports` enforces the layers: CLI -> editor backend -> Spec-Driven Agent -> generators -> notations ->
metamodel, each importing only the layers below it; `besser.utilities` (outside the backend) never imports the
generators, the agent or the backend; `besser.llm` imports none of its callers, so every layer can use it; in
the backend, `services/` never imports `routers/`. The known exceptions in `ignore_imports` each name the change
that removes them; do not add one to make a new import pass, because each exception is a cycle someone has to
untangle later. `F821` is on because `from __future__ import annotations` hides undefined names from every other
rule. CI's ruff ignores `E501`; still keep lines near 120 characters (pylint's `max-line-length`).

## Engineering standard
What is merged ships to https://editor.besser-pearl.org as is, so every change is production code.
- Reuse before writing: an existing BESSER helper (`constants/constants.py`, `buml_code_builder/common.py`, the
  converters, the `tests/conftest.py` fixtures) or a maintained library, not a new parser, diff, retry or
  validator. Review treats a second way of doing something as a finding. A new dependency is pinned,
  MIT-compatible, and in the requirements file the code runs from.
- Simplest design that solves the problem: no options or flags without a caller or a rollout reason. When a new
  path replaces an old one, remove the old one.
- Logic lives in the layer that owns it (metamodel rules in the metamodel, conversion in
  `services/converters/`, request/response models in `models/`). Define a shared data shape once and name the
  other side of the contract (for example the frontend type in `shared/api/`).
- One name per concept across backend, frontend, modeling-agent, docs and UI copy.
- No silent behavior: a fallback or skip that changes the outcome logs at warning level and is reported to the
  user or the agent, because a silent skip is how a "successful" generation ships a broken app.
- A fix comes with a test that fails before it. Verify a defect before reporting or fixing it.

## Rules the code does not make obvious
- Generator output is deterministic (identical input, identical bytes; no timestamps or random names): the
  registry snapshots, the traceability tests and users' diffs all depend on it.
- `besser/generators/registry.py` is the one list of generators. The editor's `SUPPORTED_GENERATORS` and the
  agent's generator tools are derived from it, and so are the CLI's; never rename an existing `download_filename`,
  users script against it. The backend and the CLI build a generator only through `generators/runner.py`.
- The `besser` command executes the `.py` model it is given and the files `besser.toml` names. Of those it finds by
  itself it executes only the `model.py` of the folder (`besser init` without a `besser.toml`, `besser model` unless
  that has a top-level `model`) and, with `--exec-py`, what `besser validate` finds in a directory. Nothing but `besser spec-driven run` and
  `besser convert --from image` calls a language model.
- The CLI's output is an interface: every `--json` answer matches `besser schema result`, and the guide that
  `besser init` writes to a project's `AGENTS.md` is read in every agent session, so both stay short and stable.
- An `AGENTS.md` can hold two BESSER blocks, each between its own markers: `besser:begin` (the pointer to the run
  records in `.besser/`, `run_recap.py`) and `besser-guide:begin` (the CLI's guide, `cli/agent_files.py`).
- Converters stay symmetric: a feature `json_to_buml` reads, `buml_to_json` writes, or the editor loses it on
  the next save. Round-trip tests prove it. The per-type wire contract is `docs/source/migrations/uml-v4-shape.md`.
- UML diagrams travel in the v4 shape (`{version: "4.x", nodes, edges}`). A v3 payload with content is refused with 400
  (`services/validators/legacy_format.py`), never converted to an empty model. GUI and quantum models keep their own formats.
- Temp folders use a `besser_*` prefix from `constants.py` (a new one goes in `TEMP_DIR_PREFIXES`), not a bare
  `TemporaryDirectory()`, so the hourly cleanup on the shared server finds them.
- User-controlled strings written into generated Python go through `_escape_python_string` / `safe_var_name`
  (`buml_code_builder/common.py`); the generated code is executed, so anything else is code injection.
- A change to a screen (generated or editor) or to a default follows `docs/source/contributing/design_rules.rst`.
- Metamodel setters validate and fail fast; `validate()` collects errors instead of raising, so
  `/validate-diagram` returns every metamodel and OCL error in one response.
- Backend routes mount under `/besser_api` (only `GET /health` and `GET /besser_api/` sit on the app). Unhandled
  exceptions are flattened to a generic 500 on purpose; the traceback is in the server log.
- Any change to a backend route, model or route docstring changes `app.openapi()`, and CI's `openapi` job fails
  until the editor's committed schema is regenerated (`backend-api-change` skill).
- Secret redaction is `besser/utilities/secret_redaction.py`, imported eagerly; a fallback that disables it
  leaks users' API keys into SSE frames, ZIPs and GitHub pushes.
- Two security defaults stay off in code: `BESSER_LLM_ENABLE_SHELL_TOOLS` (shell on a shared BYOK host is RCE;
  `docker-compose.prod.yml` enables it only on the isolated, bubblewrapped `besser-wme-smartgen` worker) and
  `BESSER_LLM_ALLOW_CUSTOM_BASE_URL` (a user-supplied URL is SSRF; only the local `docker-compose.yml` sets it,
  which the Local/Ollama provider needs). Changing either default is a maintainer decision.
- The server's `OPENAI_API_KEY` serves a request only with a GitHub session, an allowed model, a bounded input and
  a per-account rate limit (`services/server_ai_key.py`); `BESSER_SERVER_AI_ALLOW_ANONYMOUS` drops only the session.
  New code that calls OpenAI with the environment's key calls `besser.llm.environment_key.check_environment_key`
  first, or anyone could spend the server's key.
- Configuration is `BESSER_LLM_*` env vars declared once: backend caps and flags on `BackendSettings`
  (`backend/settings.py`), engine knobs on `AgentSettings` (`spec_driven_agent/settings.py`); documented in
  `docs/source/spec_driven_agent/configuration.rst`.
- Behind a TLS-inspecting proxy, Docker builds need its certs in `ca-certs-extra/` (gitignored) and
  `--build-arg TRUST_EXTRA_CAS=1`.
- `deploy-wme.yml` (manual) deploys to production and `python-publish.yml` releases to PyPI; both are for
  maintainers to trigger.

## Tests
Tests mirror the source tree under `tests/`. Reuse the fixtures of `tests/conftest.py`
(`library_book_author_model`, `simple_library_book_model`, `player_team_domain_model`, ...) and
`tests/generators/conftest.py` instead of rebuilding models. Generator tests assert both structure (file names,
endpoints) and content. `--import-mode=importlib` (pyproject) is why test files may share source file names.
`tests/cli/` runs the command as a process (`sys.executable -m besser`), never a `besser` found on `PATH`, or in the
test's own process where a file overrides the `besser` fixture (`tests/cli/conftest.py`).
`tests/live/` runs only against a live backend when explicitly enabled; `TEST.md` maps the suite.

## Documentation Sync
Public-surface changes update `docs/source/`: `buml_language/` (metamodel), `generators.rst` and
`generators/<name>.rst` (toctree and the "Choosing a Generator" table), `cli.rst` and `cli/` (the `besser` command), `spec_driven_agent/` (pipeline, tools,
severities, config; `api.rst` for its API), `web_editor.rst` (editor workflows), `web_editor_backend.rst`
(endpoint and environment-variable tables), `utilities.rst` and `utilities/`, `contributor_guide.rst` and
`ai_assistant_guide.rst` (workflow changes).

## Frontend submodule
`besser/utilities/web_modeling_editor/frontend` tracks `main` of BESSER-PEARL/BESSER-Web-Modeling-Editor.
```bash
git submodule update --init --recursive                                       # first time
git submodule update --remote besser/utilities/web_modeling_editor/frontend   # fast-forward to the tracked branch
git add besser/utilities/web_modeling_editor/frontend                         # record the new pointer
```
A cross-repo change is implemented in each repo, then the pointer is bumped here; link both PRs and state the
merge order.

## Commits and PRs
- Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`), short imperative subjects, topic branches.
- Pull requests target `development`; `master` only takes merges from `development`.
- `.github/copilot-instructions.md` and `.cursorrules` only point here; edit this file, not them. Automated
  review rules are in `REVIEW.md`. See also `CONTRIBUTING.md`, `DEVELOPMENT_SETUP.md`, `GOVERNANCE.md`.

## Agent skills

### Issue tracker

GitHub Issues via `gh` (this repo, plus the web editor and modeling-agent with `--repo`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. See `docs/agents/domain.md`.
