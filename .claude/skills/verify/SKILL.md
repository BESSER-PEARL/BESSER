---
name: verify
description: Verify a BESSER change end to end before calling it done - targeted tests, the CI lint gates, and a real request against a running backend that exercises the changed path, with one case that should fail. Use after any code change and before opening a PR.
---

# Verify a change

Unit tests alone can all pass while a generator emits broken code or an endpoint returns the wrong shape.
For each change: run the checks below, exercise the changed path for real, try one input that should be
refused, and show the output.

## 1. Environment (fresh clone, headless)

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
pip install -r besser/utilities/web_modeling_editor/backend/requirements.txt   # FastAPI, openpyxl: needed by most tests
pip install ruff import-linter==2.15
```
Without the backend requirements pytest errors at collection (`openpyxl`), which is not a test failure.

## 2. Static gates (what CI runs, seconds)

```bash
ruff check besser/
lint-imports
```

## 3. Tests, narrowest first

```bash
python -m pytest tests/<mirror of the changed path> -q          # e.g. tests/generators/sqlalchemy
python -m pytest tests -n auto -q --tb=short                      # whole suite, a few minutes
```
`tests/spec_driven_agent/` is about 70% of the suite's time; add `--dist loadfile` there (module fixtures).

## 4. Exercise it on a running backend

```bash
python -m besser.utilities.web_modeling_editor.backend.backend > /tmp/besser-backend.log 2>&1 &
until curl -sf localhost:9000/health; do sleep 1; done
python .claude/skills/verify/make_payload.py sqlalchemy > /tmp/payload.json     # any registry generator key
curl -s -X POST localhost:9000/besser_api/generate-output \
     -H 'Content-Type: application/json' --data @/tmp/payload.json -o /tmp/out -w '%{http_code}\n'
head -40 /tmp/out                     # single-file generators return text; ZIP generators return a zip
kill %1
```
- Generator change: generate with the changed generator and read the output (for Python output,
  `python -m py_compile` it). If the generator has tests that run its output, run those.
- Endpoint change: call the changed route the way the editor does; check the status code and body.
- Failing case: send something that must be refused and confirm the error is the intended one, not a 500.
  For example a legacy v3 model gets 400 (an *empty* v3 stub is accepted on purpose, so give it an element):
  ```bash
  curl -s -X POST localhost:9000/besser_api/generate-output -H 'Content-Type: application/json' -w '\n%{http_code}\n' \
       -d '{"title":"x","generator":"pydantic","model":{"version":"3.0.0","type":"ClassDiagram","elements":{"a":{"id":"a","name":"Book","type":"Class"}},"relationships":{}}}'
  ```
- Unhandled errors are flattened to a generic 500 on purpose; the traceback is in the backend log.

## 5. Docs and contract

```bash
python docs/check_docs.py --offline       # needs pip install -r docs/requirements.txt; fails on any warning
python .github/scripts/check_openapi.py   # only meaningful with the frontend submodule checked out
```

## Report

State which commands ran and their result lines, what you exercised by hand, and anything you skipped (and
why). Name any step that was slow or flaky so it can be fixed here.
