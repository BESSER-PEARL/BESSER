"""Test links: a project's generated web app, deployed to the BESSER app host.

The app host is a separate server, deployed from its own repository. It runs each app in a
sandbox with no outbound network and serves it at ``https://<name>.<apps domain>``. Its
deploy service takes ``PUT /apps/<name>?lifetime_hours=N`` with a ``.tar.gz`` of
``backend/`` and ``frontend/`` (answered at once, the build runs after), and
``GET`` / ``DELETE /apps/<name>``. Every call carries the server's bearer token.
"""

import asyncio
import hashlib
import hmac
import io
import logging
import secrets
import string
import tarfile
import zipfile
from typing import Optional

import httpx

from besser.utilities.web_modeling_editor.backend.constants.constants import (
    APP_HOST_DEPLOYS_PER_HOUR,
    APP_HOST_RATE_LIMIT_MAX_KEYS,
    APP_HOST_TIMEOUT_SECONDS,
    APP_HOST_UPLOAD_TIMEOUT_SECONDS,
)
from besser.utilities.web_modeling_editor.backend.models import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.services.exceptions import UpstreamError, ValidationError
from besser.utilities.web_modeling_editor.backend.services.generation import generate_from_project
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

logger = logging.getLogger(__name__)

# Test seam: an httpx transport for the app host calls (None = real network).
_http_transport: Optional[httpx.AsyncBaseTransport] = None

# The app host accepts 6 to 20 lowercase letters or digits.
APP_NAME_LENGTH = 12
_APP_NAME_ALPHABET = string.ascii_lowercase + string.digits
# The generator's folders the app host runs; everything else in its output is left out.
_APP_FOLDERS = ("backend", "frontend")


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


def web_app_archive(generated_zip: io.BytesIO) -> bytes:
    """The upload for the app host: the generated web app's ``backend/`` and ``frontend/`` as a ``.tar.gz``.

    Refuses output the app host cannot run: a web app with agents (its apps have
    no outbound network, and an agent must reach its LLM provider), and output
    without both folders at its root (several personalized versions).
    """
    with zipfile.ZipFile(generated_zip) as source:
        top_folders = {name.split("/", 1)[0] for name in source.namelist() if "/" in name}
        if "agents" in top_folders:
            raise ValidationError(
                "This web app includes agents, which cannot run behind a test link: test apps have no "
                "internet access, and an agent needs to reach its LLM provider."
            )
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
    return buffer.getvalue()


async def deploy_web_app(project: ProjectInput, name: str, settings: BackendSettings) -> dict:
    """Generate the project's web app as ``/generate-output-from-project`` does and upload it as ``name``.

    Returns the app host's answer: ``{"slug", "status": "deploying", "url"}``.
    """
    web_app = project.model_copy(update={"settings": {**(project.settings or {}), "generator": "web_app"}})
    archive = await asyncio.to_thread(web_app_archive, (await generate_from_project(web_app)).content)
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
        raise UpstreamError("The generated app is larger than the app host accepts.", 413)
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
