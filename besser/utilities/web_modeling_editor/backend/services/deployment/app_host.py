"""Test links: a project's web app, deployed to the BESSER app host.

The app is either generated from the project by the web-app generator or the one a
Spec-Driven Agent run wrote. The app host is a separate server, deployed from its own
repository. It runs each app in a sandbox with no outbound network and serves it at
``https://<name>.<apps domain>``. Its deploy service takes ``PUT /apps/<name>?lifetime_hours=N``
with a ``.tar.gz`` of ``backend/`` and ``frontend/`` (answered at once, the build runs after),
and ``GET`` / ``DELETE /apps/<name>``. Every call carries the server's bearer token.
"""

import asyncio
import hashlib
import hmac
import io
import logging
import os
import posixpath
import secrets
import shutil
import string
import tarfile
import tempfile
import zipfile
from typing import Callable, NamedTuple, Optional

import httpx

from besser.spec_driven_agent.repair.scaffold_repair import rewrite_api_base, unconverted_api_addresses
from besser.utilities.secret_redaction import scrub_secret_files
from besser.utilities.workspace_fs import copytree_plain, walk_plain
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    APP_HOST_DEPLOYS_PER_HOUR,
    APP_HOST_MAX_FILES,
    APP_HOST_MAX_UNPACKED_BYTES,
    APP_HOST_MAX_UPLOAD_BYTES,
    APP_HOST_RATE_LIMIT_MAX_KEYS,
    APP_HOST_TIMEOUT_SECONDS,
    APP_HOST_UPLOAD_TIMEOUT_SECONDS,
    TEMP_DIR_PREFIX,
)
from besser.utilities.web_modeling_editor.backend.models import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.services.deployment.render_blueprint import (
    LayoutRefused,
    detect_layout,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import UpstreamError, ValidationError
from besser.utilities.web_modeling_editor.backend.services.generation import generate_from_project
# What a push of a run to GitHub leaves out: build output, dependencies and BESSER's own run files.
from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import _RUN_INTERNAL_FILES
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import _EXCLUDED_OUTPUT_DIRS
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

logger = logging.getLogger(__name__)

# Test seam: an httpx transport for the app host calls (None = real network).
_http_transport: Optional[httpx.AsyncBaseTransport] = None

# The app host accepts 6 to 20 lowercase letters or digits.
APP_NAME_LENGTH = 12
_APP_NAME_ALPHABET = string.ascii_lowercase + string.digits
# The generator's folders the app host runs; everything else in its output is left out.
_APP_FOLDERS = ("backend", "frontend")
# The app host starts every backend as ``uvicorn main_api:app``.
_APP_INSTANCE = "app"

# Test apps have no outbound network, so an app's agent is left out of the upload and the user told so.
_AGENT_LEFT_OUT = (
    "The app is online without its agent: test apps have no internet access, and an agent needs to "
    "reach its LLM provider. The agent's chat will not answer."
)
# Where the web-app generator puts agents: beside backend/ and frontend/, at the root or under web_app/.
_AGENTS_DIR = "agents"
_AGENTS_PARENTS = ("", "web_app")
# ``render_blueprint.detect_layout``'s refusals (worded for Go live), worded for a test link.
_RUN_LAYOUT_REFUSALS = {
    "no_requirements": "{} has no requirements.txt beside it, which BESSER needs to recognize the app's "
                       "backend. Ask the agent to add one, then deploy again.",
    "not_fastapi": "Test links run apps with a FastAPI backend; this run holds a {} app.",
    "no_backend": "This run has no FastAPI backend (a main_api.py next to a requirements.txt), "
                  "so there is nothing to run behind a test link.",
    "several_backends": "This run holds more than one backend ({}), so it is unclear which one to run "
                        "behind a test link. Ask the agent to remove the ones the app does not use.",
    "several_frontends": "This run holds more than one frontend ({}), so it is unclear which one to run "
                         "behind a test link. Ask the agent to remove the ones the app does not use.",
    # An agents folder anywhere else than beside the backend and frontend (see _leave_out_agents).
    "agents": "This run's app includes agents that BESSER cannot leave out: an agents folder belongs beside "
              "the backend and frontend folders. Test apps run without agents, because they have no internet "
              "access and an agent needs to reach its LLM provider.",
    "no_fastapi_app": "{} does not create a FastAPI app, so there is nothing for the app host to start.",
}
# ``detect_layout``'s warning for a frontend that never reads VITE_API_URL, worded for a test link
# (its other warning, no frontend, cannot reach one: a run without a frontend is refused).
_API_URL_WARNING = (
    "The app's pages may not reach its backend on the test link, because the frontend never reads "
    "VITE_API_URL. Ask the agent to read the API address from VITE_API_URL."
)
# The upload's copy of the frontend read a fixed local address that the rewrite converted.
_API_URL_REWRITTEN = "The app's pages called {}; on the test link they use the app's own backend instead."
# Addresses the rewrite cannot convert (inside a request URL) in a frontend that reads VITE_API_URL elsewhere.
_API_URL_LEFT = (
    "Some of the app's pages call {} directly, so they may not reach its backend on the test link. "
    "Ask the agent to read the API address from VITE_API_URL."
)
# What a run's upload leaves out: what a push leaves out, and the agent's trace.
_RUN_UPLOAD_EXCLUDED = (*_EXCLUDED_OUTPUT_DIRS, _RUN_INTERNAL_FILES, ".agent-trace")
# The folders the app host publishes a frontend's build from (host/build/build.sh in its repository).
_FRONTEND_OUT_DIRS = ("build", "dist")
_MIB = 1024 * 1024
_RUN_TOO_LARGE = (
    "This run's app is too large for a test link: it holds more than {}. Ask the agent to remove "
    "files the app does not need (dependencies and build output do not count)."
)
_UPLOAD_TOO_LARGE = (
    f"The app is larger than the app host accepts (at most {APP_HOST_MAX_UPLOAD_BYTES // _MIB} MB packed)."
)


class RunFilesGone(Exception):
    """The run's workspace was removed (by the cleanup of old runs) while it was being copied."""


class AppArchive(NamedTuple):
    content: bytes
    warnings: list[str]  # what may not work behind the test link; the app is deployed anyway


def is_configured(settings: BackendSettings) -> bool:
    return bool(settings.app_host_url.strip() and settings.app_host_token.get_secret_value().strip())


def new_app_name() -> str:
    return "".join(secrets.choice(_APP_NAME_ALPHABET) for _ in range(APP_NAME_LENGTH))


# An app's key is HMAC-SHA256 of its name under BESSER_APP_HOST_TOKEN, so the
# server stores nothing: the editor keeps name and key with the project, and the
# key proves the project deployed that app. Rotating the token invalidates the
# keys of every existing test app (they can no longer be redeployed or removed
# from the editor, and expire on their own).
def app_key(name: str, settings: BackendSettings) -> str:
    token = settings.app_host_token.get_secret_value().strip()
    return hmac.new(token.encode("utf-8"), name.encode("utf-8"), hashlib.sha256).hexdigest()


def key_matches(name: str, key: Optional[str], settings: BackendSettings) -> bool:
    return bool(key) and hmac.compare_digest(key.encode("utf-8"), app_key(name, settings).encode("utf-8"))


def deploy_rate_limiter() -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(
        window_seconds=3600,
        max_requests=APP_HOST_DEPLOYS_PER_HOUR,
        max_keys=APP_HOST_RATE_LIMIT_MAX_KEYS,
        message=f"At most {APP_HOST_DEPLOYS_PER_HOUR} test-link deploys per hour are allowed. "
                "Please try again later.",
    )


def web_app_archive(generated_zip: io.BytesIO) -> AppArchive:
    """The upload for the app host: the generated web app's ``backend/`` and ``frontend/`` as a ``.tar.gz``.

    Everything else is left out, including the ``agents/`` of a web app with agents
    (test apps have no outbound network, and an agent must reach its LLM provider),
    which a warning then reports. Refuses output without both folders at its root
    (several personalized versions).
    """
    with zipfile.ZipFile(generated_zip) as source:
        top_folders = {name.split("/", 1)[0] for name in source.namelist() if "/" in name}
        if not set(_APP_FOLDERS) <= top_folders:
            raise ValidationError(
                "A test link runs one web app; this project generates several personalized versions."
            )
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for entry in source.infolist():
                if entry.is_dir() or entry.filename.split("/", 1)[0] not in _APP_FOLDERS:
                    continue
                info = tarfile.TarInfo(entry.filename)
                info.size = entry.file_size
                with source.open(entry) as content:
                    archive.addfile(info, content)
    warnings = []
    if _AGENTS_DIR in top_folders:
        logger.warning("Test link: the web app's agents are left out of the upload")
        warnings.append(_AGENT_LEFT_OUT)
    return AppArchive(buffer.getvalue(), warnings)


def run_archive(run_dir: str) -> AppArchive:
    """The upload for the app host: the app a Spec-Driven Agent run wrote, as a ``.tar.gz``.

    The run's files are copied as a push to GitHub copies them (no build output,
    dependencies, links or ``.besser_*`` files), without the agent's trace, and
    scrubbed of secrets. The backend and frontend are found where the agent put
    them (at the root or under ``web_app/``) and packed as ``backend/`` and
    ``frontend/``; an ``agents`` folder beside them is left out, with a warning.
    Refuses what the app host cannot run or would refuse, with the
    reason for the user; raises :class:`RunFilesGone` when the run's folder is removed meanwhile.
    """
    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as workdir:
        app_dir = os.path.join(workdir, "app")
        try:
            _refuse_if_too_large(run_dir)
            copytree_plain(run_dir, app_dir, _RUN_UPLOAD_EXCLUDED)
        except (FileNotFoundError, shutil.Error) as error:
            logger.warning("Test link: the run folder %s went away while it was copied: %s", run_dir, error)
            raise RunFilesGone(run_dir) from error
        scrubbed = scrub_secret_files(app_dir).removed_files
        if scrubbed:
            logger.info("Test link: left out %d secret env file(s) of the run: %s", len(scrubbed), scrubbed)
        agents_left_out = _leave_out_agents(app_dir)
        try:
            layout = detect_layout(app_dir)
        except LayoutRefused as refused:
            raise ValidationError(_RUN_LAYOUT_REFUSALS[refused.reason].format(refused.detail)) from refused
        if layout.frontend_dir is None:
            raise ValidationError(
                "This run's app has no frontend (a package.json next to a vite.config file). A test link "
                "serves the app's pages, so it needs one: ask the agent to add a Vite frontend."
            )
        if layout.backend_app != _APP_INSTANCE:
            raise ValidationError(
                f"{layout.backend_dir}/main_api.py names its FastAPI app {layout.backend_app!r}, but a test "
                f"link starts the backend as main_api:{_APP_INSTANCE}. Ask the agent to rename it to "
                f"{_APP_INSTANCE!r}."
            )
        if layout.frontend_out not in _FRONTEND_OUT_DIRS:
            raise ValidationError(
                f"{layout.frontend_dir}/vite.config sets a custom outDir, but a test link publishes only a "
                "frontend that Vite builds to dist (its default) or build. Ask the agent to remove the outDir "
                "setting."
            )
        api_warnings = _read_api_address_from_env(os.path.join(app_dir, layout.frontend_dir),
                                                  reads_api_url=not any("VITE_API_URL" in w for w in layout.warnings))
        # A backend at the run's root holds the frontend too. It is left out of backend/: the app
        # host keeps an app's data only while backend/ is unchanged, so a page edit must not change it.
        frontend_in_backend = posixpath.relpath(layout.frontend_dir, layout.backend_dir)
        nested = frontend_in_backend != "." and frontend_in_backend.split("/")[0] != ".."
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            archive.add(os.path.join(app_dir, layout.backend_dir), arcname="backend",
                        filter=_leave_out(f"backend/{frontend_in_backend}") if nested else None)
            archive.add(os.path.join(app_dir, layout.frontend_dir), arcname="frontend")
    content = buffer.getvalue()
    if len(content) > APP_HOST_MAX_UPLOAD_BYTES:
        raise UpstreamError(_UPLOAD_TOO_LARGE, 413)
    warnings = [warning for warning in layout.warnings if "VITE_API_URL" not in warning]
    warnings.extend(api_warnings)
    if agents_left_out:
        logger.warning("Test link: the run's agents are left out of the upload: %s", agents_left_out)
        warnings.insert(0, _AGENT_LEFT_OUT)
    return AppArchive(content, warnings)


def _read_api_address_from_env(frontend_dir: str, reads_api_url: bool) -> list[str]:
    """Make the upload's copy of the frontend read its backend address from ``VITE_API_URL``.

    The app host builds the frontend with ``VITE_API_URL=/api``, its own backend on the
    same address, so a page that calls ``http://localhost:8000`` calls the visitor's machine.
    The Spec-Driven Agent's own rewrite converts what it can, in the copy only: the run's
    files are left as they are. Returns the warnings for the user: what was converted, and
    what still calls a local address (``reads_api_url``: the frontend read the variable before).
    """
    converted = rewrite_api_base(frontend_dir)
    addresses = sorted({address for found in converted.values() for address in found})
    warnings = []
    if addresses:
        logger.warning("Test link: the frontend's API address now reads VITE_API_URL in %s", sorted(converted))
        warnings.append(_API_URL_REWRITTEN.format(" and ".join(addresses)))
    left = sorted({_origin(address) for calls in unconverted_api_addresses(frontend_dir).values()
                   for _, address in calls})
    if not addresses and not reads_api_url:
        warnings.append(_API_URL_WARNING)
    elif left:
        warnings.append(_API_URL_LEFT.format(" and ".join(left)))
    return warnings


def _origin(address: str) -> str:
    """``http://localhost:8000`` of ``http://localhost:8000/order/${id}``."""
    return "/".join(address.split("/", 3)[:3])


def _leave_out_agents(app_dir: str) -> list[str]:
    """Remove the ``agents`` folders beside the backend and frontend from the run's copy in ``app_dir``.

    Only where the web-app generator puts them (``_AGENTS_PARENTS``), and only in a folder that
    is neither the backend nor the frontend: an ``agents`` folder inside either may be code the
    app imports, so it stays, and ``detect_layout`` refuses it. Returns the folders removed.
    """
    removed = []
    for parent in _AGENTS_PARENTS:
        parent_dir = os.path.join(app_dir, parent)
        if os.path.isfile(os.path.join(parent_dir, "main_api.py")) or \
                os.path.isfile(os.path.join(parent_dir, "package.json")):
            continue
        agents_dir = os.path.join(parent_dir, _AGENTS_DIR)
        if os.path.isdir(agents_dir):
            shutil.rmtree(agents_dir)
            removed.append(posixpath.join(parent, _AGENTS_DIR) if parent else _AGENTS_DIR)
    return removed


def _refuse_if_too_large(run_dir: str) -> None:
    """Refuse a run whose copy for the upload would be over the app host's limits, before copying it.

    The upload is part of that copy, so it is within the limits too.
    """
    ignored = shutil.ignore_patterns(*_RUN_UPLOAD_EXCLUDED)
    size, entries = 0, 1  # the run's folder itself
    for current, dirs, files in walk_plain(run_dir):
        left_out = ignored(current, dirs + files)
        dirs[:] = [name for name in dirs if name not in left_out]
        files = [name for name in files if name not in left_out]
        entries += len(dirs) + len(files)
        size += sum(os.lstat(os.path.join(current, name)).st_size for name in files)
        if size > APP_HOST_MAX_UNPACKED_BYTES:
            raise ValidationError(_RUN_TOO_LARGE.format(f"{APP_HOST_MAX_UNPACKED_BYTES // _MIB} MB of files"))
        if entries > APP_HOST_MAX_FILES:
            raise ValidationError(_RUN_TOO_LARGE.format(f"{APP_HOST_MAX_FILES} files and folders"))


def _leave_out(member: str):
    """A ``tarfile.add`` filter that leaves out ``member`` and everything under it."""
    return lambda info: None if info.name == member or info.name.startswith(member + "/") else info


async def deploy_web_app(project: ProjectInput, name: str, settings: BackendSettings,
                         before_upload: Callable[[], None] = lambda: None) -> dict:
    """Generate the project's web app as ``/generate-output-from-project`` does and upload it as ``name``.

    ``before_upload`` runs once the app is packed and accepted, just before it is sent.
    Returns the app host's answer, ``{"slug", "status": "deploying", "url"}``, plus ``warnings``:
    what may not work behind the test link (an agent left out).
    """
    web_app = project.model_copy(update={"settings": {**(project.settings or {}), "generator": "web_app"}})
    packed = await asyncio.to_thread(web_app_archive, (await generate_from_project(web_app)).output.content)
    before_upload()
    return {**await _upload(packed.content, name, settings), "warnings": packed.warnings}


async def deploy_run(run_dir: str, name: str, settings: BackendSettings,
                     before_upload: Callable[[], None] = lambda: None) -> dict:
    """Upload the app of the Spec-Driven Agent run in ``run_dir`` as ``name``.

    Answers as ``deploy_web_app``.
    """
    packed = await asyncio.to_thread(run_archive, run_dir)
    before_upload()
    return {**await _upload(packed.content, name, settings), "warnings": packed.warnings}


async def _upload(archive: bytes, name: str, settings: BackendSettings) -> dict:
    """``PUT`` ``archive`` to the app host as ``name``; returns its answer, or raises its refusal."""
    response = await _call(
        settings, "PUT", f"/apps/{name}", APP_HOST_UPLOAD_TIMEOUT_SECONDS,
        params={"lifetime_hours": settings.app_host_lifetime_hours},
        content=archive, headers={"Content-Type": "application/gzip"},
    )
    if response.status_code == 202:
        logger.info("Test app %s uploaded (%d bytes)", name, len(archive))
        return response.json()
    if response.status_code == 409:
        raise UpstreamError("This app is still being deployed. Wait for that deploy to finish.", 409)
    if response.status_code == 413:
        raise UpstreamError(_UPLOAD_TOO_LARGE, 413)
    if response.status_code == 503:
        raise UpstreamError("The app host is full. Please try again later.", 503)
    raise _unexpected(response, "deploy the app")


async def app_status(name: str, settings: BackendSettings) -> dict:
    """The app host's status of ``name``; ``{"status": "not_found"}`` when it has no such app."""
    response = await _call(settings, "GET", f"/apps/{name}", APP_HOST_TIMEOUT_SECONDS)
    if response.status_code == 200:
        return response.json()
    if response.status_code == 404:
        return {"status": "not_found"}
    raise _unexpected(response, "report the app's status")


async def remove_app(name: str, settings: BackendSettings) -> None:
    response = await _call(settings, "DELETE", f"/apps/{name}", APP_HOST_TIMEOUT_SECONDS)
    if response.status_code == 204:
        return
    if response.status_code == 404:
        raise UpstreamError("This app no longer exists; it may have expired.", 404)
    if response.status_code == 409:
        raise UpstreamError("This app is being deployed. Remove it once the deploy has finished.", 409)
    raise _unexpected(response, "remove the app")


async def _call(settings: BackendSettings, method: str, path: str, timeout: float, **kwargs) -> httpx.Response:
    """One request to the app host, with transport failures as ``UpstreamError``."""
    token = settings.app_host_token.get_secret_value().strip()
    headers = {"Authorization": f"Bearer {token}", **kwargs.pop("headers", {})}
    try:
        async with httpx.AsyncClient(base_url=settings.app_host_url.strip(), timeout=timeout,
                                     transport=_http_transport) as client:
            return await client.request(method, path, headers=headers, **kwargs)
    except httpx.TimeoutException as exc:
        logger.warning("App host %s %s timed out", method, path)
        raise UpstreamError("The app host did not answer in time. Please try again later.", 504) from exc
    except httpx.HTTPError as exc:
        logger.warning("App host %s %s failed: %s", method, path, type(exc).__name__)
        raise UpstreamError("The app host cannot be reached. Please try again later.", 502) from exc


def _unexpected(response: httpx.Response, action: str) -> UpstreamError:
    # The app host's answers are short JSON errors; they never echo the token.
    logger.error("App host answered %s when asked to %s: %s", response.status_code, action, response.text[:500])
    return UpstreamError(f"The app host could not {action}.", 502)
