"""Test links: deploy a project's web app to the BESSER app host.

The app is the one the web-app generator makes from the project, or the one a
Spec-Driven Agent run wrote (``/from-run/{run_id}``). These live here, not under
``/spec-driven/``: in production that path goes to the worker, which has no
app-host token. One project has one test app, named by the backend and proven by
its key (``services/deployment/app_host.py``). Deploying again replaces it, and the
app host removes it after ``BESSER_APP_HOST_LIFETIME_HOURS``. Off, with 503, until
``BESSER_APP_HOST_URL`` and ``BESSER_APP_HOST_TOKEN`` are set; the editor reads
that from ``GET /github/app/capabilities`` (``app_host``).
"""

import os
from typing import Annotated, Awaitable, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Path, Request, Response

from besser.utilities.web_modeling_editor.backend.constants.constants import APP_HOST_KEY_HEADER
from besser.utilities.web_modeling_editor.backend.dependencies import (
    AppHostDeploysDep,
    SettingsDep,
    SpecDrivenRuntimeDep,
)
from besser.utilities.web_modeling_editor.backend.models import (
    AppHostDeployResponse,
    AppHostStatusResponse,
    ProjectInput,
)
from besser.utilities.web_modeling_editor.backend.routers.error_handler import handle_endpoint_errors
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.services.deployment import app_host
from besser.utilities.web_modeling_editor.backend.services.spec_driven import SpecDrivenRuntime
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

router = APIRouter(prefix="/besser_api/app-host", tags=["app-host"])

# A run id as the other run endpoints accept it (download, push to GitHub).
RunId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$", description="Hex run ID of a finished Spec-Driven Agent run")]
RUN_FILES_GONE = (
    "This run's files are no longer on the server: a run is kept for a limited time after it ends. "
    "Run the Spec-Driven Agent again, then deploy its app."
)


def _require_configured(settings: BackendSettings) -> None:
    if not app_host.is_configured(settings):
        raise HTTPException(status_code=503, detail="Test links are not configured on this server.")


def _require_key(name: str, key: Optional[str], settings: BackendSettings) -> None:
    _require_configured(settings)
    if not app_host.key_matches(name, key, settings):
        raise HTTPException(status_code=403, detail="Missing or wrong key for this app.")


async def _run_dir(run_id: str, runtime: SpecDrivenRuntime) -> str:
    """The workspace of run ``run_id``, found as the GitHub push finds it; 404 once it is gone."""
    entry = await runtime.registry.get(run_id)
    if entry is None or not entry.temp_dir or not os.path.isdir(entry.temp_dir):
        raise HTTPException(status_code=404, detail=RUN_FILES_GONE)
    return entry.temp_dir


async def _deploy(upload: Callable[[Callable[[], None]], Awaitable[dict]], name: str, request: Request,
                  limiter: SlidingWindowRateLimiter, settings: BackendSettings) -> AppHostDeployResponse:
    """Run ``upload`` (which uploads the app as ``name``) when the client's deploy limit allows it.

    A client over the limit is refused before its app is packed; a deploy counts against the
    limit only once ``upload`` calls the hook it is given, just before sending the app.
    """
    client = request.client.host if request.client and request.client.host else "anonymous"
    limiter.check(client, record=False)
    try:
        accepted = await upload(lambda: limiter.check(client))
    except app_host.RunFilesGone as gone:
        raise HTTPException(status_code=404, detail=RUN_FILES_GONE) from gone
    return AppHostDeployResponse(
        name=name, key=app_host.app_key(name, settings), url=accepted["url"],
        status=accepted["status"], lifetime_hours=settings.app_host_lifetime_hours,
        warnings=accepted.get("warnings", []),
    )


@router.post("/apps", response_model=AppHostDeployResponse)
@handle_endpoint_errors("deploy_test_app")
async def deploy_test_app(project: ProjectInput, request: Request, limiter: AppHostDeploysDep,
                          settings: SettingsDep):
    """Deploy the project's web app under a new name; the answer carries its ``key``.

    ``warnings`` says what may not work behind the test link: an agent the web app uses is left
    out, since test apps have no internet access.
    """
    _require_configured(settings)
    name = app_host.new_app_name()
    return await _deploy(lambda count: app_host.deploy_web_app(project, name, settings, count),
                         name, request, limiter, settings)


@router.put("/apps/{name}", response_model=AppHostDeployResponse)
@handle_endpoint_errors("redeploy_test_app")
async def redeploy_test_app(name: str, project: ProjectInput, request: Request, limiter: AppHostDeploysDep,
                            settings: SettingsDep, key: Optional[str] = Header(None, alias=APP_HOST_KEY_HEADER)):
    """Replace the app ``name`` with the project's current web app.

    The app host keeps its data only when ``backend/`` is unchanged.
    """
    _require_key(name, key, settings)
    return await _deploy(lambda count: app_host.deploy_web_app(project, name, settings, count),
                         name, request, limiter, settings)


@router.post("/apps/from-run/{run_id}", response_model=AppHostDeployResponse)
@handle_endpoint_errors("deploy_test_app_from_run")
async def deploy_test_app_from_run(run_id: RunId, request: Request, limiter: AppHostDeploysDep,
                                   settings: SettingsDep, runtime: SpecDrivenRuntimeDep):
    """Deploy the app a Spec-Driven Agent run wrote under a new name; answers as ``POST /apps``.

    ``warnings`` says what may not work behind the test link; the app is deployed anyway.
    Whoever holds the run id may deploy the run, as they may download it or push it to GitHub.
    """
    _require_configured(settings)
    run_dir = await _run_dir(run_id, runtime)
    name = app_host.new_app_name()
    return await _deploy(lambda count: app_host.deploy_run(run_dir, name, settings, count),
                         name, request, limiter, settings)


@router.put("/apps/{name}/from-run/{run_id}", response_model=AppHostDeployResponse)
@handle_endpoint_errors("redeploy_test_app_from_run")
async def redeploy_test_app_from_run(name: str, run_id: RunId, request: Request, limiter: AppHostDeploysDep,
                                     settings: SettingsDep, runtime: SpecDrivenRuntimeDep,
                                     key: Optional[str] = Header(None, alias=APP_HOST_KEY_HEADER)):
    """Replace the app ``name`` with the app a Spec-Driven Agent run wrote.

    The app host keeps its data only when ``backend/`` is unchanged.
    """
    _require_key(name, key, settings)
    run_dir = await _run_dir(run_id, runtime)
    return await _deploy(lambda count: app_host.deploy_run(run_dir, name, settings, count),
                         name, request, limiter, settings)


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
