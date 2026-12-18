---
name: backend-api-change
description: Add or change a web editor backend endpoint, request/response model or route docstring (besser/utilities/web_modeling_editor/backend/), including the OpenAPI schema the editor's typed client is generated from. Use for any FastAPI route or Pydantic model change.
---

# Add or change a backend endpoint

Endpoint and environment-variable tables: `docs/source/web_editor_backend.rst`.

## Where things go

- **Router** `backend/routers/<concern>_router.py`: thin. Parse the request, call a service, map the result.
  Decorate with `@handle_endpoint_errors` (`routers/error_handler.py`) and raise the BESSER exceptions in
  `services/exceptions.py` (`ConversionError`, `ValidationError`, `GenerationError`, ...); do not re-raise them as
  a plain `HTTPException`, the handler maps them to the right status. `services/` never imports `routers/`
  (`lint-imports` enforces it).
- **Models** in `backend/models/`, not inline in a router.
- **Logic** in `backend/services/<concern>/`.
- Every router mounts under `/besser_api`; the path is `/besser_api` + the decorator path. Only `GET /health`
  and `GET /besser_api/` are declared on the app itself.
- Temp folders use a `besser_*` prefix from `constants/constants.py`; a new prefix goes in `TEMP_DIR_PREFIXES`,
  or the hourly cleanup never deletes them.
- UML diagrams arrive in the v4 shape (`{version: "4.x", nodes, edges}`); a v3 payload with content is refused with 400 (`services/validators/legacy_format.py`).

## The frontend contract

The editor (submodule `besser/utilities/web_modeling_editor/frontend`, repo BESSER-Web-Modeling-Editor)
generates its typed client from a committed copy of `app.openapi()`. Any change to a route, model **or route
docstring** changes that schema, and CI's `openapi` job fails until the editor is regenerated:

```bash
git submodule update --init besser/utilities/web_modeling_editor/frontend   # if the folder is empty
python .github/scripts/check_openapi.py                                      # skips when the submodule is absent
```
If it reports a diff: in the editor, `npm run api:generate` in `packages/webapp`, commit there, open that PR,
bump the submodule pointer here, link both PRs and state the merge order. Shape changes also need the matching
change in the editor's `shared/api/` layer.

## Done when

```bash
python -m pytest tests/utilities/web_modeling_editor/backend -n auto -q
ruff check besser/ && lint-imports
python .github/scripts/check_openapi.py
python docs/check_docs.py --offline
```
pass, the endpoint table in `web_editor_backend.rst` is current, and you have called the endpoint once on a
running backend (see the `verify` skill).
