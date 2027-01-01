"""What a run of a generator would make, with the reason for each file, route and package (``runner.plan_generator``)."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from besser.generators import regeneration
from besser.generators.generator_interface import GeneratorInterface

# The first pattern that a path matches says why the file is there.
_FILE_REASONS = tuple((re.compile(pattern), reason) for pattern, reason in (
    (r"(.*/)?tests/", "tests: the API's own tests"),
    (r"(.*/)?(Dockerfile|\.dockerignore|create_docker_image\.py)$|docker-compose\.yml$", "docker: runs it in Docker"),
    (r"(.*/)?(README|API)\.md$", "docs: how to run it, or what its routes are"),
    (r"start\.py$", "launcher: starts the backend and the frontend"),
    (r"(.*/)?api_contract\.json$", "always: the routes as data, for the client, tools and the next generation"),
    (r"(.*/)?(accounts|sign_in_providers)\.py$|frontend/src/accounts/", "accounts: people sign in"),
    (r"(.*/)?(requirements\.txt|package(-lock)?\.json)$", "always: the packages it needs"),
    (r"(.*/)?main_api\.py$", "always: the app that serves the routes"),
    (r"(.*/)?routers/", "always: the routes of each class"),
    (r"(.*/)?(sql_alchemy|database|database_update)\.py$", "always: the tables of the model and the database"),
    (r"(.*/)?pydantic_classes\.py$", "always: checks what the API is sent"),
    (r"(.*/)?bal_stdlib\.py$", "always: the helpers that the routers share"),
    (r"(.*/)?nn_", "the model: a method runs a neural network"),
    (r"agents/", "the model: an agent of the app"),
    (r"frontend/src/pages/", "the GUI model: a page"),
    (r"frontend/src/api/", "always: the typed client of the API"),
    (r"frontend/", "always: the React app around the pages"),
    (r"(.*/)?\.gitignore$", "always: keeps the data and installed packages out of git"),
))
_PACKAGE_REASONS = {
    **dict.fromkeys(("fastapi", "uvicorn", "python-multipart"), "serves the API"),
    **dict.fromkeys(("pydantic", "typing-extensions"), "checks what the API is sent"),
    "sqlalchemy": "reads and writes the database", "alembic": "brings the database to a changed model",
    **dict.fromkeys(("argon2-cffi", "limits"), "accounts: passwords and the limit of sign-in attempts"),
    "pyjwt": "accounts: sign-in with a provider", "torch": "the model: a method runs a neural network",
    **dict.fromkeys(("httpx", "requests"), "docker: the image's own calls"),
    **dict.fromkeys(("react", "react-dom", "react-router-dom"), "shows the pages"),
    "axios": "calls the API", "recharts": "draws charts",
    **dict.fromkeys(("leaflet", "leaflet.heat"), "the GUI model: a page has a map"),
}
_ROUTE_REASONS = {"crud": "every class: create, read, update, delete and search", "method": "the model: a method",
                  "query": "the model: a method declares an address of the list",
                  "system": "always: the state of the API", "auth": "accounts: people sign in"}


def _reason(path: str) -> str:
    return next((reason for pattern, reason in _FILE_REASONS if pattern.match(path)), "always: made from the model")


def _package_reason(name: str, path: str) -> str:
    return _PACKAGE_REASONS.get(name, "builds the React app" if path.endswith("package.json") else "the code uses it")


def _packages(path: str, content: str) -> list[dict[str, str]]:
    if path.endswith("requirements.txt"):
        names = [re.match(r"[\w.-]+", line)[0] for line in content.splitlines() if re.match(r"\w", line)]
    else:
        manifest = json.loads(content)
        names = [*manifest.get("dependencies", {}), *manifest.get("devDependencies", {})]
    return [{"name": name, "file": path, "reason": _package_reason(name, path)} for name in names]


def _route_reason(route: Mapping[str, Any], extra_routes: list[str] | None, kept: list[str]) -> str:
    # Here, as only the backend and the web app have a contract
    from besser.generators.backend.route_choice import extra_group

    if f"{route['method']} {route['path']}" in kept:
        return "kept: the app has it, and the settings leave it out"
    group = extra_group(route)
    if group is None:
        return _ROUTE_REASONS[route["group"]]
    if extra_routes and group in extra_routes:
        return f"extra_routes: {group}"
    return "extra_routes: a page uses it" if extra_routes == ["auto"] and group == "links" else (
        f"extra_routes is left out or auto: {group}")


def plan(generator: GeneratorInterface) -> dict[str, Any]:
    """See :func:`besser.generators.runner.plan_generator`."""
    states = regeneration.preview_output(generator)
    texts = {path: content.decode("utf-8") for path, content in regeneration.generate_in_scratch(generator)[0].items()
             if path.rpartition("/")[2] in ("api_contract.json", "requirements.txt", "package.json")}
    before = getattr(generator, "_before", None)
    kept, removed = (before.kept, before.removed) if before else ([], [])
    routes = [route for path, text in texts.items() if path.endswith("api_contract.json")
              for route in json.loads(text)["routes"]]
    return {
        "files": [{"path": path, "state": state, "reason": _reason(path)} for path, state in states.items()],
        "routes": [{"method": route["method"], "path": route["path"],
                    "reason": _route_reason(route, getattr(generator, "extra_routes", None), kept)} for route in routes],
        "packages": [package for path, text in sorted(texts.items()) if not path.endswith("api_contract.json")
                     for package in _packages(path, text)],
        "kept": kept,
        "removed": removed,
    }
