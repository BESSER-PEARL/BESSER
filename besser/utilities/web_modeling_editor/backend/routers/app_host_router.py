"""Test links: deploy a project's generated web app to the BESSER app host.

One project has one test app, named by the backend and proven by its key
(``services/deployment/app_host.py``). Deploying again replaces it, and the app
host removes it after ``BESSER_APP_HOST_LIFETIME_HOURS``. Off, with 503, until
``BESSER_APP_HOST_URL`` and ``BESSER_APP_HOST_TOKEN`` are set; the editor reads
that from ``GET /github/app/capabilities`` (``app_host``).
"""

from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request, Response

from besser.utilities.web_modeling_editor.backend.constants.constants import APP_HOST_KEY_HEADER
from besser.utilities.web_modeling_editor.backend.dependencies import AppHostDeploysDep, SettingsDep
from besser.utilities.web_modeling_editor.backend.models import (
    AppHostDeployResponse,
    AppHostStatusResponse,
    ProjectInput,
)
from besser.utilities.web_modeling_editor.backend.routers.error_handler import handle_endpoint_errors
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.services.deployment import app_host
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

router = APIRouter(prefix="/besser_api/app-host", tags=["app-host"])


def _require_configured(settings: BackendSettings) -> None:
    if not app_host.is_configured(settings):
        raise HTTPException(status_code=503, detail="Test links are not configured on this server.")


def _require_key(name: str, key: Optional[str], settings: BackendSettings) -> None:
    _require_configured(settings)
    if not app_host.key_matches(name, key, settings):
        raise HTTPException(status_code=403, detail="Missing or wrong key for this app.")


async def _deploy(project: ProjectInput, name: str, request: Request, limiter: SlidingWindowRateLimiter,
                  settings: BackendSettings) -> AppHostDeployResponse:
    limiter.check(request.client.host if request.client and request.client.host else "anonymous")
    accepted = await app_host.deploy_web_app(project, name, settings)
    return AppHostDeployResponse(
        name=name, key=app_host.app_key(name, settings), url=accepted["url"],
        status=accepted["status"], lifetime_hours=settings.app_host_lifetime_hours,
    )


@router.post("/apps", response_model=AppHostDeployResponse)
@handle_endpoint_errors("deploy_test_app")
async def deploy_test_app(project: ProjectInput, request: Request, limiter: AppHostDeploysDep,
                          settings: SettingsDep):
    """Deploy the project's web app under a new name; the answer carries its ``key``."""
    _require_configured(settings)
    return await _deploy(project, app_host.new_app_name(), request, limiter, settings)


@router.put("/apps/{name}", response_model=AppHostDeployResponse)
@handle_endpoint_errors("redeploy_test_app")
async def redeploy_test_app(name: str, project: ProjectInput, request: Request, limiter: AppHostDeploysDep,
                            settings: SettingsDep, key: Optional[str] = Header(None, alias=APP_HOST_KEY_HEADER)):
    """Replace the app ``name`` with the project's current web app; its data starts empty again."""
    _require_key(name, key, settings)
    return await _deploy(project, name, request, limiter, settings)


@router.get("/apps/{name}", response_model=AppHostStatusResponse)
@handle_endpoint_errors("get_test_app_status")
async def get_test_app_status(name: str, settings: SettingsDep,
                              key: Optional[str] = Header(None, alias=APP_HOST_KEY_HEADER)):
    _require_key(name, key, settings)
    status = await app_host.app_status(name, settings)
    return AppHostStatusResponse(
        name=name, status=status["status"], url=status.get("url"), expires=status.get("expires"),
        deployed_at=status.get("deployed_at"), error=status.get("error"),
    )


@router.delete("/apps/{name}", status_code=204)
@handle_endpoint_errors("remove_test_app")
async def remove_test_app(name: str, settings: SettingsDep,
                          key: Optional[str] = Header(None, alias=APP_HOST_KEY_HEADER)):
    _require_key(name, key, settings)
    await app_host.remove_app(name, settings)
    return Response(status_code=204)
