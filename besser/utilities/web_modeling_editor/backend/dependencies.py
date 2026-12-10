"""FastAPI dependencies that hand routes the state built in the app's lifespan."""

import threading
from typing import Annotated, Optional

from fastapi import Depends, Header, HTTPException, Request
from starlette.requests import HTTPConnection

from besser.utilities.web_modeling_editor.backend.services.agent_simulation import (
    AgentSimulatorState,
    SlidingWindowRateLimiter,
)
from besser.utilities.web_modeling_editor.backend.services.deployment.session_store import (
    GitHubSessions,
)
from besser.utilities.web_modeling_editor.backend.services.lab.service import LabService
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_access import (
    PRINCIPAL_HEADER,
    is_principal,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import (
    SpecDrivenRuntime,
)
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings


def get_spec_driven_runtime(request: Request) -> SpecDrivenRuntime:
    """The spec-driven runtime the lifespan stored on ``app.state.spec_driven``."""
    return request.app.state.spec_driven


# ``HTTPConnection`` rather than ``Request``: WebSocket routes take these too.

def get_run_principal(
    principal: Optional[str] = Header(
        None, alias=PRINCIPAL_HEADER,
        description="The principal POST /besser_api/run-principal minted for this client"),
) -> Optional[str]:
    """The request's run principal, or None when it sends none or not one the backend mints."""
    return principal if is_principal(principal) else None


def get_github_sessions(connection: HTTPConnection) -> GitHubSessions:
    """The GitHub sign-in stores the lifespan stored on ``app.state.github_sessions``."""
    return connection.app.state.github_sessions


def get_agent_simulator(connection: HTTPConnection) -> AgentSimulatorState:
    """The agent simulator's limiter and sessions, on ``app.state.agent_simulator``."""
    return connection.app.state.agent_simulator


def get_kg_consistency_slots(connection: HTTPConnection) -> threading.BoundedSemaphore:
    """The cap on concurrent KG consistency checks, on ``app.state.kg_consistency_slots``."""
    return connection.app.state.kg_consistency_slots


def get_sdmx_import_slots(connection: HTTPConnection) -> threading.BoundedSemaphore:
    """The cap on concurrent SDMX imports, on ``app.state.sdmx_import_slots``."""
    return connection.app.state.sdmx_import_slots


def get_app_host_deploys(request: Request) -> SlidingWindowRateLimiter:
    """The per-address limit on test-link deploys, on ``app.state.app_host_deploys``."""
    return request.app.state.app_host_deploys
def get_semantic_check_slots(connection: HTTPConnection) -> threading.BoundedSemaphore:
    """The cap on concurrent semantic checks, on ``app.state.semantic_check_slots``."""
    return connection.app.state.semantic_check_slots


def get_lab_service(request: Request) -> LabService:
    """BESSER Lab's service on ``app.state.lab``; 503 on a lab that could not start, with the reason.

    Lab routes take it after ``LabUserDep``, which already answers 404 when the lab is off. The reason is what
    the lifespan stored in ``app.state.lab_unavailable`` (``create_lab_service``'s ``LabUnavailableError``).
    """
    lab = getattr(request.app.state, "lab", None)
    if lab is None:
        reason = getattr(request.app.state, "lab_unavailable", "")
        raise HTTPException(status_code=503, detail=f"BESSER Bootstrapped cannot start: {reason}" if reason else
                            "BESSER Bootstrapped has no working copy configured (BESSER_LAB_WORKSPACE_ROOT).")
    return lab


def get_optional_lab_service(request: Request) -> Optional[LabService]:
    """BESSER Lab's service, or None (the lab off or not started): for routes that also serve without it."""
    return getattr(request.app.state, "lab", None)


SpecDrivenRuntimeDep = Annotated[SpecDrivenRuntime, Depends(get_spec_driven_runtime)]
LabServiceDep = Annotated[LabService, Depends(get_lab_service)]
OptionalLabServiceDep = Annotated[Optional[LabService], Depends(get_optional_lab_service)]
RunPrincipalDep = Annotated[Optional[str], Depends(get_run_principal)]
GitHubSessionsDep = Annotated[GitHubSessions, Depends(get_github_sessions)]
AgentSimulatorDep = Annotated[AgentSimulatorState, Depends(get_agent_simulator)]
KgConsistencySlotsDep = Annotated[threading.BoundedSemaphore, Depends(get_kg_consistency_slots)]
SdmxImportSlotsDep = Annotated[threading.BoundedSemaphore, Depends(get_sdmx_import_slots)]
AppHostDeploysDep = Annotated[SlidingWindowRateLimiter, Depends(get_app_host_deploys)]
SemanticCheckSlotsDep = Annotated[threading.BoundedSemaphore, Depends(get_semantic_check_slots)]

# The process settings read once (``get_settings``); tests swap them through
# ``app.dependency_overrides[get_settings]``. Fields read per call stay
# ``BackendSettings()`` reads.
SettingsDep = Annotated[BackendSettings, Depends(get_settings)]
