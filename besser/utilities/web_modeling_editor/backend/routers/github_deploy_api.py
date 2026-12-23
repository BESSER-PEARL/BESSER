"""
GitHub Deployment API - Deploy generated apps to user's GitHub account.

This endpoint generates a web app and pushes it to a GitHub repository
in the user's account, enabling one-click deployment to platforms like Render.
"""

import asyncio
import json
import logging
import os
import re
import tempfile
import uuid
from typing import Dict, Literal, Optional, List
from urllib.parse import unquote, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request, Body, Header, Query
from pydantic import BaseModel, Field, field_validator

from besser.utilities.path_utils import is_repo_json_path, safe_join
from besser.utilities.secret_redaction import redact_credentials, sanitize_config
from besser.utilities.provenance import readme_about
from besser.utilities.web_modeling_editor.backend.services.deployment import render_blueprint, repo_model
from besser.utilities.web_modeling_editor.backend.services.deployment.model_attribution import attribution_records
from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import (
    create_github_service,
)
from besser.utilities.web_modeling_editor.backend.routers.github_oauth import (
    get_user_token
)
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
    process_agent_diagram,
)
from besser.utilities.web_modeling_editor.backend.config import get_generator_info
from besser.utilities.web_modeling_editor.backend.dependencies import GitHubSessionsDep, SettingsDep
from besser.utilities.web_modeling_editor.backend.services.deployment.session_store import GitHubSessions
from besser.utilities.buml_code_builder import (
    domain_model_to_code,
    gui_model_to_code,
    agent_model_to_code,
)
from besser.generators.agents.baf_version import BAF_VERSION
from besser.generators.docker_compose.agent_dependencies import baf_dependency_extras
from besser.generators.web_app.web_app_generator import agent_slug
from besser.utilities.buml_code_builder.common import safe_var_name
from besser.utilities.provenance import write_generation_provenance
from besser.utilities.web_modeling_editor.backend.services.generation.agents import has_agent_components
from besser.utilities.web_modeling_editor.backend.services.utils.agent_generation_utils import (
    agent_diagram_without_states,
    agent_without_states_message,
    collect_agents_from_diagrams,
    extract_openai_api_key,
    normalize_personalization_mapping,
    require_agent_when_gui_needs_one,
)
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    generate_user_profile_document,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
    GenerationError,
    ValidationError,
)
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
    ensure_project_not_legacy,
)
from besser.utilities.web_modeling_editor.backend.models.responses import (
    CommitStatus,
    DeployToGitHubResponse,
    GitHubFileContentResponse,
    ResponseModel,
)

logger = logging.getLogger(__name__)

# Module-level constants for repeated literals used in render.yaml emission.
PYTHON_VERSION = render_blueprint.PYTHON_VERSION
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
STREAMLIT_DB_HOST_ENV = "STREAMLIT_DB_HOST"
CHATBOT_DEPLOY_TARGETS = frozenset({
    "agent",
    "chatbot",
    "standalone-agent",
    "standalone_agent",
    "standalone-chatbot",
    "standalone_chatbot",
})


# Create router
router = APIRouter(prefix="/github", tags=["GitHub Deployment"])


class DeployToGitHubRequest(BaseModel):
    """Request model for GitHub deployment."""
    repo_name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Repository name (alphanumeric, hyphens, underscores)"
    )
    description: Optional[str] = Field(
        None,
        max_length=350,
        description="Repository description"
    )
    is_private: bool = Field(
        default=True,
        description="Make repository private"
    )


@router.post("/deploy-webapp", response_model=DeployToGitHubResponse)
async def deploy_webapp_to_github(
    github_sessions: GitHubSessionsDep,
    request: Request,
    backend_settings: SettingsDep,
    body: dict = Body(...),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Deploy generated web application to user's GitHub repository.

    Flow:
    1. Verify user has authenticated with GitHub
    2. Generate deployment project from diagrams (web app or standalone chatbot)
    3. Create repository in user's GitHub account
    4. Push generated code to repository
    5. Return repository URL and deployment links

    The user can then deploy to Render with one click.
    """
    try:
        # Verify GitHub authentication
        if not github_session:
            raise HTTPException(
                status_code=401,
                detail="GitHub authentication required. Please sign in with GitHub first."
            )

        access_token = get_user_token(github_sessions, github_session)
        if not access_token:
            raise HTTPException(
                status_code=401,
                detail="GitHub session expired. Please sign in again."
            )

        # Refuse legacy v3 diagrams before touching GitHub: the converters read
        # only the v4 shape, so a v3 project would deploy an empty app.
        ensure_project_not_legacy(body.get("diagrams") if isinstance(body, dict) else None)

        # Create GitHub service
        github = create_github_service(access_token)

        # Get authenticated user info
        user_info = await github.get_authenticated_user()
        username = user_info.get("login")

        # Extract deploy config
        deploy_config = body.get("deploy_config", {})
        deploy_target = _normalize_deploy_target(deploy_config.get("target"))
        repo_name = deploy_config.get("repo_name", "besser-webapp")
        default_description = (
            "Standalone chatbot generated by BESSER"
            if deploy_target == "agent"
            else "Web application generated"
        )
        description = deploy_config.get("description") or default_description
        is_private = deploy_config.get("is_private", True)
        use_existing = deploy_config.get("use_existing", False)
        custom_commit_message = deploy_config.get("commit_message", "")

        repo_name = _target_repo_name(repo_name, use_existing)
        # Render's service names become hostnames, which take no dot or capital.
        app_name = _sanitize_repo_name(repo_name)

        # Extract diagrams — supports both multi-diagram (list) and legacy (dict) format
        diagrams = body.get("diagrams", {})
        current_indices = body.get("currentDiagramIndices", {})

        def _get_active(diagram_type: str):
            """Return the active diagram dict for the given type, handling list or dict."""
            value = diagrams.get(diagram_type)
            if isinstance(value, list):
                idx = current_indices.get(diagram_type, 0)
                return value[idx] if 0 <= idx < len(value) else (value[0] if value else {})
            return value or {}

        def _get_all(diagram_type: str) -> list:
            """Return every diagram dict of the given type (normalized to a list)."""
            value = diagrams.get(diagram_type)
            if isinstance(value, list):
                return [v for v in value if v]
            if value:
                return [value]
            return []

        if deploy_target == "agent":
            agent_diagram_data = _get_active("AgentDiagram")
            if not agent_diagram_data or not agent_diagram_data.get("model"):
                raise HTTPException(
                    status_code=400,
                    detail="AgentDiagram is required for standalone chatbot deployment",
                )

            agent_model_payload = agent_diagram_data.get("model")
            if agent_diagram_without_states(agent_model_payload):
                raise HTTPException(
                    status_code=400,
                    detail=agent_without_states_message(agent_diagram_data.get("title")),
                )
            if isinstance(agent_model_payload, dict) and not agent_model_payload.get("nodes"):
                raise HTTPException(
                    status_code=400,
                    detail="AgentDiagram must contain at least one element for standalone chatbot deployment",
                )

            agent_model = process_agent_diagram(agent_diagram_data)
            settings = body.get("settings", {}) or {}
            settings_config = settings.get("config") or {}
            agent_config = agent_diagram_data.get("config") or settings_config

            logger.info(
                "[chatbot deploy] agent_config: %s; has personalizationMapping: %s (len=%s)",
                sanitize_config(agent_config) if isinstance(agent_config, dict) else type(agent_config).__name__,
                isinstance(agent_config, dict) and isinstance(agent_config.get("personalizationMapping"), list),
                len(agent_config.get("personalizationMapping", [])) if isinstance(agent_config, dict) and isinstance(agent_config.get("personalizationMapping"), list) else 0,
            )

            # If the agent config ships a personalization mapping, normalize it
            # the same way the generation router does. Without this step the
            # BAF generator receives raw UML JSON for ``user_profile`` /
            # ``agent_model`` entries and falls back to the default chatbot.
            if isinstance(agent_config, dict) and isinstance(agent_config.get("personalizationMapping"), list):
                normalize_personalization_mapping(
                    agent_config, agent_diagram_data, generate_user_profile_document,
                )
                logger.info(
                    "[chatbot deploy] normalized %d personalization mapping entries",
                    len(agent_config.get("personalizationMapping", [])),
                )

            existing_suffix = await _read_existing_chatbot_service_suffix(github, username, repo_name)
            service_suffix = existing_suffix or uuid.uuid4().hex[:6]

            with tempfile.TemporaryDirectory(prefix=f"besser_github_{uuid.uuid4().hex}_") as temp_dir:
                generator_info = get_generator_info("agent")
                if not generator_info:
                    raise GenerationError("Agent generator is not configured.")
                generator_class = generator_info.generator_class
                raw_yaml = agent_diagram_data.get("configYaml")
                generator = generator_class(
                    agent_model,
                    output_dir=temp_dir,
                    config=agent_config,
                    openai_api_key=extract_openai_api_key(agent_config),
                    config_yaml=raw_yaml if isinstance(raw_yaml, str) else None,
                )
                await asyncio.to_thread(generator.generate)

                _write_personalization_user_profiles(temp_dir, agent_config)
                _add_chatbot_deployment_configs(
                    temp_dir,
                    app_name,
                    agent_model=agent_model,
                    agent_config=agent_config,
                    service_suffix=service_suffix,
                )

                reused_repo = False
                default_branch = "main"

                if use_existing:
                    try:
                        default_branch = await github.get_default_branch(username, repo_name)
                        reused_repo = True
                    except httpx.HTTPStatusError as e:
                        if e.response is not None and e.response.status_code == 404:
                            use_existing = False
                            repo_name = app_name
                        else:
                            raise

                if not use_existing:
                    repo_info = await github.create_repository(
                        repo_name=repo_name,
                        description=description,
                        is_private=is_private,
                        auto_init=True,
                    )
                    default_branch = repo_info.get("default_branch", "main")

                    try:
                        await github.update_repository(
                            owner=username,
                            repo_name=repo_name,
                            description=f"{description} — Generated by BESSER",
                            homepage="https://editor.besser-pearl.org",
                            topics=[
                                "besser",
                                "low-code",
                                "model-driven",
                                "generated-agent",
                                "chatbot",
                                "streamlit",
                                "python",
                            ],
                        )
                    except Exception:
                        logger.debug("Non-critical: failed to update repository metadata", exc_info=True)

                repo_url = f"https://github.com/{username}/{repo_name}"

                buml_dir = os.path.join(temp_dir, "buml")
                os.makedirs(buml_dir, exist_ok=True)
                try:
                    agent_slug_name = agent_slug(agent_model.name)
                    agent_model_to_code(agent_model, safe_join(buml_dir, f"agent_model_{agent_slug_name}.py"))
                except Exception:
                    logger.warning("Failed to export agent B-UML model — continuing without it", exc_info=True)

                await _write_deploy_model(temp_dir, body, diagrams, github, username, repo_name, default_branch)

                write_generation_provenance(temp_dir, "agent", {"target": deploy_target})
                readme_path = os.path.join(temp_dir, "README.md")
                with open(readme_path, "w", encoding="utf-8") as f:
                    f.write(github.generate_readme_content(
                        body.get("name", repo_name),
                        deploy_instructions=True,
                        owner=username,
                        repo_name=repo_name,
                        deployment_type="chatbot",
                        description=body.get("description", ""),
                    ))
                records_read = not reused_repo or await repo_model.fetch_attribution_records(
                    github, username, repo_name, default_branch, temp_dir)
                # Records built from this deploy's files alone would replace the repo's on push.
                generation_id = repo_model.write_generation_record(
                    temp_dir, "agent", {"target": deploy_target}, push_written=("README.md",)) if records_read else None

                if custom_commit_message:
                    commit_message = custom_commit_message
                elif reused_repo:
                    commit_message = "Update chatbot - Generated by BESSER Web Editor"
                else:
                    commit_message = "Initial commit - Generated by BESSER Web Editor"
                commit_message = repo_model.with_origin(
                    commit_message, repo_model.ORIGIN_EDITOR, [("BESSER-Run", generation_id)])

                push_results = await github.push_directory_to_repo(
                    owner=username,
                    repo_name=repo_name,
                    directory_path=temp_dir,
                    commit_message=commit_message,
                    branch=default_branch,
                    preserve_existing_files=reused_repo,
                )
                if not push_results.get("commit_sha"):
                    raise GenerationError("Failed to create GitHub commit for generated files.")

                deployment_urls = github.get_deployment_urls(username, repo_name)
                is_first_deploy = existing_suffix is None
                chatbot_service_name = _fit_chatbot_service_name(app_name, service_suffix)
                deployment_urls["live_chatbot"] = f"https://{chatbot_service_name}.onrender.com"
                if existing_suffix:
                    deployment_urls["render_dashboard"] = "https://dashboard.render.com/blueprints"

                action = "updated" if reused_repo else "created"
                return DeployToGitHubResponse(
                    success=True,
                    repo_url=repo_url,
                    repo_name=repo_name,
                    owner=username,
                    deployment_urls=deployment_urls,
                    files_uploaded=push_results["total_files"],
                    message=f"Successfully {action} repository and pushed {push_results['total_files']} files",
                    is_first_deploy=is_first_deploy,
                    deployment_type="chatbot",
                )

        class_diagram_data = _get_active("ClassDiagram")
        gui_diagram_data = _get_active("GUINoCodeDiagram")

        if not class_diagram_data or not class_diagram_data.get("model"):
            raise HTTPException(
                status_code=400,
                detail="ClassDiagram is required for web app deployment"
            )

        if not gui_diagram_data or not gui_diagram_data.get("model"):
            raise HTTPException(
                status_code=400,
                detail="GUINoCodeDiagram is required for web app deployment"
            )

        # Process diagrams to BUML
        buml_model = process_class_diagram(class_diagram_data)
        gui_model = process_gui_diagram(
            gui_diagram_data.get("model"),
            class_diagram_data.get("model"),
            buml_model
        )

        # Collect every AgentDiagram in the project (multi-agent support).
        # Uniqueness enforcement and BUML conversion live in the shared helper.
        agent_models: list = []
        agent_configs: dict = {}
        agent_config_yamls: dict = {}
        if has_agent_components(gui_model):
            settings = body.get("settings", {}) or {}
            settings_config = settings.get("config") or {}
            agent_models, agent_configs, agent_config_yamls = collect_agents_from_diagrams(
                _get_all("AgentDiagram"),
                default_config=settings_config,
            )
            require_agent_when_gui_needs_one(agent_models, _get_all("AgentDiagram"))
            for name, cfg in agent_configs.items():
                logger.debug(
                    "Resolved agent_config for %s: %s",
                    name,
                    json.dumps(sanitize_config(cfg), indent=2, default=str) if isinstance(cfg, dict) else 'None',
                )

        # Try to reuse the service suffix from a previous deployment so
        # redeploys don't create a fresh set of zombie Render services.
        # On a brand-new repo (or if the existing render.yaml can't be read)
        # a random suffix is minted — that's the right behavior for a first
        # deploy since the hostname is not yet taken on Render.
        existing_suffix = await _read_existing_service_suffix(github, username, repo_name)
        service_suffix = existing_suffix or uuid.uuid4().hex[:6]

        # Generate web app
        with tempfile.TemporaryDirectory(prefix=f"besser_github_{uuid.uuid4().hex}_") as temp_dir:
            generator_info = get_generator_info("web_app")
            generator_class = generator_info.generator_class
            generator = generator_class(
                buml_model,
                gui_model,
                output_dir=temp_dir,
                agent_models=agent_models,
                agent_configs=agent_configs,
                agent_config_yamls=agent_config_yamls,
                # Render runs the backend and each agent as separate services with no
                # shared disk, so the agent cannot open the backend's SQLite file.
                link_agent_database=False,
            )
            await asyncio.to_thread(generator.generate)

            # Add deployment configuration files
            _add_deployment_configs(
                temp_dir,
                app_name,
                agent_models=agent_models,
                agent_configs=agent_configs,
                service_suffix=service_suffix,
            )

            # Determine whether to reuse an existing repo or create a new one
            reused_repo = False
            default_branch = "main"

            if use_existing:
                try:
                    default_branch = await github.get_default_branch(username, repo_name)
                    # Repo exists and is accessible — reuse it
                    reused_repo = True
                except httpx.HTTPStatusError as e:
                    if e.response is not None and e.response.status_code == 404:
                        # Repo was deleted — fall back to creating a new one
                        use_existing = False
                        repo_name = app_name
                    else:
                        raise

            if not use_existing:
                repo_info = await github.create_repository(
                    repo_name=repo_name,
                    description=description,
                    is_private=is_private,
                    auto_init=True
                )
                default_branch = repo_info.get("default_branch", "main")

                # Set repo metadata: homepage, topics, description
                try:
                    await github.update_repository(
                        owner=username,
                        repo_name=repo_name,
                        description=f"{description} — Generated by BESSER",
                        homepage="https://editor.besser-pearl.org",
                        topics=["besser", "low-code", "model-driven", "generated-app", "react", "fastapi", "web-app"]
                    )
                except Exception:
                    logger.debug("Non-critical: failed to update repository metadata", exc_info=True)

            if reused_repo:
                await _keep_ignore_files_of_repo(github, username, repo_name, default_branch, temp_dir)

            repo_url = f"https://github.com/{username}/{repo_name}"

            # Export raw B-UML models so the project can be maintained without the web editor
            buml_dir = os.path.join(temp_dir, "buml")
            os.makedirs(buml_dir, exist_ok=True)
            try:
                domain_model_to_code(
                    model=buml_model, file_path=os.path.join(buml_dir, "domain_model.py"), emit_ids=backend_settings.buml_emit_ids,
                )
                gui_model_to_code(model=gui_model, file_path=os.path.join(buml_dir, "gui_model.py"), domain_model=buml_model)
                for ag in agent_models:
                    slug = agent_slug(ag.name)
                    agent_model_to_code(ag, safe_join(buml_dir, f"agent_model_{slug}.py"))
            except Exception:
                logger.warning("Failed to export B-UML models — continuing without them", exc_info=True)

            await _write_deploy_model(temp_dir, body, diagrams, github, username, repo_name, default_branch)

            # Add README before push so everything lands in one commit
            write_generation_provenance(temp_dir, "web_app", {"target": deploy_target})
            readme_path = os.path.join(temp_dir, "README.md")
            run_instructions = _run_instructions(_read_text(readme_path))
            with open(readme_path, "w", encoding="utf-8") as f:
                f.write(github.generate_readme_content(
                    body.get("name", repo_name),
                    deploy_instructions=True,
                    owner=username,
                    repo_name=repo_name,
                    deployment_type="webapp",
                    description=body.get("description", ""),
                    run_instructions=run_instructions,
                ))
            records_read = not reused_repo or await repo_model.fetch_attribution_records(
                github, username, repo_name, default_branch, temp_dir)
            # Records built from this deploy's files alone would replace the repo's on push.
            generation_id = repo_model.write_generation_record(
                temp_dir, "web_app", {"target": deploy_target}, push_written=("README.md",)) if records_read else None

            # Push code to repository
            if custom_commit_message:
                commit_message = custom_commit_message
            elif reused_repo:
                commit_message = "Update app - Generated by BESSER Web Editor"
            else:
                commit_message = "Initial commit - Generated by BESSER Web Editor"
            commit_message = repo_model.with_origin(
                commit_message, repo_model.ORIGIN_EDITOR, [("BESSER-Run", generation_id)])

            push_results = await github.push_directory_to_repo(
                owner=username,
                repo_name=repo_name,
                directory_path=temp_dir,
                commit_message=commit_message,
                branch=default_branch,
                preserve_existing_files=reused_repo
            )
            if not push_results.get("commit_sha"):
                raise HTTPException(
                    status_code=500,
                    detail="Failed to create GitHub commit for generated files."
                )

            # Build deployment URLs. On a redeploy (existing_suffix was reused)
            # Render's blueprint webhook picks up the push automatically — the
            # user doesn't need to click "Create Blueprint" again, so the dialog
            # can jump straight to the live frontend instead of sending them back
            # through the blueprint-creation flow.
            deployment_urls = github.get_deployment_urls(username, repo_name)
            is_first_deploy = existing_suffix is None
            # The names render.yaml gives the services, so also right on a first deploy.
            names = render_blueprint.ServiceNames.for_app(app_name, service_suffix)
            deployment_urls["live_frontend"] = f"https://{names.frontend}.onrender.com"
            deployment_urls["live_backend"] = f"https://{names.backend}.onrender.com"
            if existing_suffix:
                # Point the user at the blueprint list so they can click into
                # their project's blueprint and hit "Manual Sync" — the single
                # reliable button that redeploys every service at once.
                deployment_urls["render_dashboard"] = "https://dashboard.render.com/blueprints"

            action = "updated" if reused_repo else "created"
            return DeployToGitHubResponse(
                success=True,
                repo_url=repo_url,
                repo_name=repo_name,
                owner=username,
                deployment_urls=deployment_urls,
                files_uploaded=push_results["total_files"],
                message=f"Successfully {action} repository and pushed {push_results['total_files']} files",
                is_first_deploy=is_first_deploy,
                deployment_type="webapp",
            )

    except HTTPException:
        raise
    except (ValidationError, ConversionError) as e:
        # Service-layer validation/conversion failures (including a legacy v3
        # diagram) map to HTTP 400 with the original message.
        raise HTTPException(status_code=400, detail=str(e)) from e
    except GenerationError as e:
        # Service-layer generation/deployment failures map to HTTP 500 with the
        # original message so the frontend can surface the cause to the user.
        logger.exception("Generation error in deploy_webapp_to_github")
        raise HTTPException(status_code=500, detail=str(e)) from e
    except httpx.HTTPStatusError as e:
        # GitHub API rejected the request (e.g. 422 "name already exists on
        # this account", 403 rate limit, 401 expired token).
        raise _github_status_error(e, "deploy_webapp_to_github") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error in deploy_webapp_to_github")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during GitHub deployment."
        )


async def _write_deploy_model(
    temp_dir: str, body: dict, diagrams: dict, github, owner: str, repo: str, branch: str,
) -> None:
    """Write the deployed project's model files, credentials redacted, as every repo write does.

    The frontend sends the V2 ``projectExport`` envelope, which the editor can
    import again; a client without it gets the raw diagrams as ``diagrams.json``.
    """
    project_export = body.get("projectExport")
    if not isinstance(project_export, dict):
        logger.warning(
            "Deploy body did not include 'projectExport'; writing the raw diagrams, "
            "which the editor cannot import again."
        )
        project_export = diagrams
    project_export = await repo_model.attribute_new_elements(github, owner, repo, project_export, login=owner, branch=branch)
    repo_model.write_model_files(temp_dir, project_export)


def _extract_github_error_message(error: httpx.HTTPStatusError) -> str:
    """Pull the most user-actionable message out of a GitHub API error response.

    GitHub returns a JSON body shaped like:
        {"message": "Validation Failed",
         "errors": [{"resource": "Repository", "field": "name",
                     "message": "name already exists on this account"}]}

    The nested ``errors[*].message`` is what the user actually needs to see;
    fall back to the top-level ``message`` and finally to the HTTP reason.
    """
    response = error.response
    if response is None:
        return str(error)
    try:
        payload = response.json()
    except ValueError:
        return response.text or f"GitHub returned HTTP {response.status_code}"

    if isinstance(payload, dict):
        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            messages = [
                item.get("message")
                for item in errors
                if isinstance(item, dict) and item.get("message")
            ]
            if messages:
                return "; ".join(messages)
        top_level = payload.get("message")
        if isinstance(top_level, str) and top_level:
            return top_level

    return f"GitHub returned HTTP {response.status_code}"


def _github_status_error(
    exc: httpx.HTTPStatusError, endpoint: str, repo_missing_on_404: bool = False,
) -> HTTPException:
    """The HTTP error for a failed GitHub API call: 401/403 kept, 422 as 409, other 4xx kept, 5xx as 502."""
    logger.warning("GitHub API error in %s", endpoint, exc_info=True)
    upstream_status = exc.response.status_code if exc.response is not None else 502
    detail = _extract_github_error_message(exc)
    if upstream_status in (401, 403):
        return HTTPException(status_code=upstream_status, detail=detail)
    if repo_missing_on_404 and upstream_status == 404:
        # Repo missing / no access — machine-usable code.
        return HTTPException(status_code=404, detail="repo_missing")
    if upstream_status == 422:
        # 422 covers both "repository name already exists on this
        # account" AND a non-fast-forward ref update (a concurrent
        # change to the branch). Both map cleanly to 409 Conflict.
        return HTTPException(status_code=409, detail=detail)
    if 400 <= upstream_status < 500:
        return HTTPException(status_code=upstream_status, detail=detail)
    return HTTPException(status_code=502, detail=f"GitHub upstream error: {detail}")


def _target_repo_name(name: str, use_existing: bool) -> str:
    """The repository a deploy or push writes to: an existing one keeps its exact name
    (``shop.app``), or the sanitized name would address another repository."""
    if use_existing and _GITHUB_NAME.fullmatch(name) and name not in (".", ".."):
        return name
    return _sanitize_repo_name(name)


def _sanitize_repo_name(name: str) -> str:
    """
    Sanitize repository name to meet GitHub requirements.

    - Lowercase
    - Replace spaces with hyphens
    - Remove special characters
    - Max 100 characters
    """
    # Convert to lowercase
    name = name.lower()

    # Replace spaces with hyphens
    name = name.replace(" ", "-")

    # Remove special characters (keep only alphanumeric, hyphens, underscores)
    name = "".join(c for c in name if c.isalnum() or c in "-_")

    # Remove leading/trailing hyphens
    name = name.strip("-_")

    # Limit length
    name = name[:100]

    # Ensure not empty
    if not name:
        name = f"besser-app-{uuid.uuid4().hex[:8]}"

    return name


def _normalize_deploy_target(raw_target: object) -> str:
    """Normalize deploy target values to ``webapp`` or ``agent``."""
    if not isinstance(raw_target, str):
        return "webapp"

    normalized = raw_target.strip().lower()
    if normalized in CHATBOT_DEPLOY_TARGETS:
        return "agent"
    return "webapp"


def _resolve_intent_recognition_technology(agent_config: object) -> str:
    """Read the intent-recognition technology from flat or structured config."""
    if not isinstance(agent_config, dict):
        return ""

    value = agent_config.get("intentRecognitionTechnology")
    if isinstance(value, str) and value.strip():
        return value.strip().lower()

    system_section = agent_config.get("system")
    if isinstance(system_section, dict):
        nested_value = system_section.get("intentRecognitionTechnology")
        if isinstance(nested_value, str) and nested_value.strip():
            return nested_value.strip().lower()

    return ""


def _agent_needs_torch(base_dir: str, agent_file: str, ic_tech: str) -> bool:
    """Whether the generated agent at ``agent_file`` (relative to ``base_dir``) builds a PyTorch component.

    The BAF generator also emits the classical (PyTorch) intent classifier for an
    agent with no intent classifier set and no LLM, so the config alone is not enough.
    ``agent_file`` is derived from the user's agent name, so a path that resolves
    outside ``base_dir`` is never opened.
    """
    root = os.path.realpath(base_dir)
    agent_path = os.path.realpath(os.path.join(root, agent_file))
    if not agent_path.startswith(root + os.sep):
        logger.warning("Agent file %r is outside the generation directory; installing PyTorch only for classical IC",
                       agent_file)
        return ic_tech == "classical"
    try:
        with open(agent_path, encoding="utf-8") as agent_source:
            return "torch" in baf_dependency_extras(agent_source.read())
    except OSError:
        logger.warning("Generated agent %s not found; installing PyTorch only for classical IC", agent_file)
        return ic_tech == "classical"


def _write_personalization_user_profiles(directory: str, agent_config: object) -> None:
    """Emit user_profiles.json when personalization mappings are present."""
    if not isinstance(agent_config, dict):
        return

    personalization_mapping = agent_config.get("personalizationMapping")
    if not isinstance(personalization_mapping, list):
        return

    user_profiles = []
    for idx, entry in enumerate(personalization_mapping):
        if not isinstance(entry, dict):
            continue
        profile_data = entry.get("user_profile")
        profile_name = entry.get("name") or f"variant_{idx + 1}"
        if profile_data is not None:
            user_profiles.append(
                {
                    "name": profile_name,
                    "user_profile": profile_data,
                }
            )

    if not user_profiles:
        return

    profiles_path = os.path.join(directory, "user_profiles.json")
    with open(profiles_path, "w", encoding="utf-8") as profiles_file:
        json.dump(user_profiles, profiles_file, indent=2)


def _has_personalization(agent_config: object) -> bool:
    """Return True if the agent config carries a non-empty personalization mapping.

    Mirrors the condition the BAF generator uses to emit ``authenticate_users=True``
    on ``use_websocket_platform``, so the generated chatbot will try to connect to
    a Streamlit user DB whenever personalization is configured.
    """
    if not isinstance(agent_config, dict):
        return False
    mapping = agent_config.get("personalizationMapping")
    if not isinstance(mapping, list):
        return False
    return any(isinstance(entry, dict) for entry in mapping)


def _fit_chatbot_service_name(app_name: str, service_suffix: str) -> str:
    """Build a Render-safe service name for standalone chatbot deployments."""
    app_host = app_name.replace("_", "-")
    return _fit_service_name(
        f"{app_host}-chatbot-{service_suffix}",
        stable_key=f"{app_name}:chatbot",
    )


def _fit_chatbot_db_name(app_name: str, service_suffix: str) -> str:
    """Build a Render-safe database name for the chatbot's user/profile DB."""
    app_host = app_name.replace("_", "-")
    return _fit_service_name(
        f"{app_host}-userdb-{service_suffix}",
        stable_key=f"{app_name}:userdb",
    )


def _add_chatbot_deployment_configs(
    directory: str,
    app_name: str,
    agent_model,
    agent_config: object = None,
    service_suffix: str | None = None,
) -> None:
    """Add a Render blueprint for deploying one standalone chatbot service.

    When the agent is configured with a ``personalizationMapping``, the BAF
    generator emits ``authenticate_users=True`` on the websocket platform, which
    requires a PostgreSQL instance at runtime for login + profile persistence.
    In that case we also provision a Render-managed Postgres in the blueprint
    and wire its credentials into ``STREAMLIT_DB_*`` env vars on the web service
    so the deployed agent can connect without any manual setup.
    """
    if not service_suffix:
        service_suffix = uuid.uuid4().hex[:6]

    chatbot_service_name = _fit_chatbot_service_name(app_name, service_suffix)
    ic_tech = _resolve_intent_recognition_technology(agent_config)
    needs_user_db = _has_personalization(agent_config)
    db_name = _fit_chatbot_db_name(app_name, service_suffix) if needs_user_db else None

    # The BAFGenerator writes the agent file as f"{model.name}.py" with the
    # name normalized through safe_var_name(name, lowercase=False) (case
    # preserved, spaces and special chars → underscores). agent_slug() lowercases,
    # which mismatches the actual file on disk: e.g. "Greeting Agent" → file
    # "Greeting_Agent.py" but agent_slug → "greeting_agent" — Render then fails
    # to find the script. Mirror the BAFGenerator's transformation here.
    raw_agent_name = getattr(agent_model, "name", "agent")
    agent_script = f"{safe_var_name(raw_agent_name, lowercase=False)}.py"

    if _agent_needs_torch(directory, agent_script, ic_tech):
        build_cmd = (
            f"pip install torch==2.6.0+cpu scikit-learn==1.6.1 besser-agentic-framework[llms]=={BAF_VERSION} "
            "--extra-index-url https://download.pytorch.org/whl/cpu "
            '&& python -c "import nltk; nltk.download(\'punkt\', quiet=True); nltk.download(\'punkt_tab\', quiet=True)"'
        )
    else:
        build_cmd = (
            f"pip install besser-agentic-framework[llms]=={BAF_VERSION} "
            '&& python -c "import nltk; nltk.download(\'punkt\', quiet=True); nltk.download(\'punkt_tab\', quiet=True)"'
        )

    # Bind Streamlit to Render's $PORT and populate db.streamlit.* from the
    # STREAMLIT_DB_* env vars Render injects from the managed Postgres. When no
    # DB env vars are present (e.g. no personalization), keep the DB disabled.
    yaml_patch = (
        "import yaml, os; "
        "c = yaml.safe_load(open('config.yaml')); "
        "c['platforms']['websocket']['host'] = '0.0.0.0'; "
        "c['platforms']['websocket']['port'] = 8765; "
        "ws = c['platforms']['websocket']; "
        "streamlit_cfg = ws.setdefault('streamlit', {}); "
        "streamlit_cfg['host'] = '0.0.0.0'; "
        "streamlit_cfg['port'] = int(os.environ['PORT']); "
        "c['db']['monitoring']['enabled'] = False; "
        "sdb = c['db'].setdefault('streamlit', {}); "
        f"db_host = os.environ.get('{STREAMLIT_DB_HOST_ENV}'); "
        "sdb['enabled'] = bool(db_host); "
        "sdb['dialect'] = os.environ.get('STREAMLIT_DB_DIALECT', 'postgresql'); "
        "sdb['host'] = db_host or 'localhost'; "
        "sdb['port'] = int(os.environ.get('STREAMLIT_DB_PORT') or 5432); "
        "sdb['database'] = os.environ.get('STREAMLIT_DB_NAME', ''); "
        "sdb['username'] = os.environ.get('STREAMLIT_DB_USER', ''); "
        "sdb['password'] = os.environ.get('STREAMLIT_DB_PASSWORD', ''); "
        "nlp_cfg = c.setdefault('nlp', {}); "
        "openai_cfg = nlp_cfg.setdefault('openai', {}); "
        f"api_key = os.environ.get('{OPENAI_API_KEY_ENV}'); "
        "openai_cfg['api_key'] = api_key if api_key else openai_cfg.get('api_key', ''); "
        "yaml.safe_dump(c, open('config.yaml','w'))"
    )
    start_cmd = f'python -c "{yaml_patch}" && python -u "{agent_script}"'

    env_var_lines: list[str] = [
        "      - key: PYTHON_VERSION",
        f"        value: {PYTHON_VERSION}",
    ]
    if ic_tech != "classical":
        env_var_lines += [
            f"      - key: {OPENAI_API_KEY_ENV}",
            "        sync: false",
        ]
    if needs_user_db:
        for env_key, prop in (
            ("STREAMLIT_DB_HOST", "host"),
            ("STREAMLIT_DB_PORT", "port"),
            ("STREAMLIT_DB_NAME", "database"),
            ("STREAMLIT_DB_USER", "user"),
            ("STREAMLIT_DB_PASSWORD", "password"),
        ):
            env_var_lines += [
                f"      - key: {env_key}",
                "        fromDatabase:",
                f"          name: {db_name}",
                f"          property: {prop}",
            ]

    env_vars_block = "\n".join(env_var_lines)

    databases_block = ""
    if needs_user_db:
        databases_block = (
            "databases:\n"
            "  # Managed Postgres for Streamlit user auth + personalization profiles.\n"
            f"  - name: {db_name}\n"
            "    plan: free\n"
            "    postgresMajorVersion: \"16\"\n"
        )

    render_config = (
        f"{databases_block}"
        "services:\n"
        "  # Standalone chatbot service (WebSocket + Streamlit UI)\n"
        "  - type: web\n"
        f"    name: {chatbot_service_name}\n"
        "    runtime: python\n"
        "    plan: free\n"
        f"    buildCommand: {build_cmd}\n"
        f"    startCommand: {start_cmd}\n"
        "    envVars:\n"
        f"{env_vars_block}\n"
    )

    render_path = os.path.join(directory, "render.yaml")
    with open(render_path, "w", encoding="utf-8") as f:
        f.write(render_config)


# Matches the ``name: <app>-backend-<suffix>`` line emitted by
# ``_add_deployment_configs`` so redeploys can recover the prior suffix and
# avoid minting a fresh set of Render services on every push. Also matches the
# ``besser-<hash>`` fallback form so overflow repos still reuse stable names.
_RENDER_BACKEND_NAME_RE = re.compile(
    r"^\s*name:\s*\S+-backend-([a-f0-9]{4,16})\s*$",
    re.MULTILINE,
)

_RENDER_CHATBOT_NAME_RE = re.compile(
    r"^\s*name:\s*\S+-chatbot-([a-f0-9]{4,16})\s*$",
    re.MULTILINE,
)


_fit_service_name = render_blueprint.fit_service_name


async def _keep_ignore_files_of_repo(github, owner: str, repo_name: str, branch: str, workdir: str) -> None:
    """Leave a ``.gitignore`` or ``.dockerignore`` the repo already has out of the push: people add their own rules."""
    head_sha = await github.get_branch_head(owner, repo_name, branch)
    tracked = await github.get_tree_entries(owner, repo_name, head_sha) if head_sha else {}
    for folder, _dirs, names in os.walk(workdir):
        for name in {".gitignore", ".dockerignore"}.intersection(names):
            path = os.path.join(folder, name)
            if os.path.relpath(path, workdir).replace(os.sep, "/") in tracked:
                os.remove(path)


async def _read_existing_service_suffix(github, owner: str, repo_name: str) -> Optional[str]:
    """Return the suffix used by the repo's current render.yaml, if any.

    Tries ``main`` then ``master`` as the default branch. Any failure
    (repo not found, render.yaml absent, parse miss, network error) returns
    ``None`` so the caller falls back to minting a fresh suffix.
    """
    for branch in ("main", "master"):
        try:
            result = await github.get_file_content(owner, repo_name, "render.yaml", branch=branch)
        except Exception:
            logger.debug(
                "[GitHub deploy] error reading render.yaml from %s/%s@%s",
                owner, repo_name, branch, exc_info=True,
            )
            continue
        if not result or not result.get("content"):
            continue
        match = _RENDER_BACKEND_NAME_RE.search(result["content"])
        if match:
            suffix = match.group(1)
            logger.info(
                "[GitHub deploy] reusing existing service suffix %s from %s/%s@%s",
                suffix, owner, repo_name, branch,
            )
            return suffix
    return None


async def _read_existing_chatbot_service_suffix(github, owner: str, repo_name: str) -> Optional[str]:
    """Return the suffix used by the repo's current chatbot service in render.yaml, if any."""
    for branch in ("main", "master"):
        try:
            result = await github.get_file_content(owner, repo_name, "render.yaml", branch=branch)
        except Exception:
            logger.debug(
                "[GitHub deploy] error reading render.yaml from %s/%s@%s",
                owner,
                repo_name,
                branch,
                exc_info=True,
            )
            continue
        if not result or not result.get("content"):
            continue
        match = _RENDER_CHATBOT_NAME_RE.search(result["content"])
        if match:
            suffix = match.group(1)
            logger.info(
                "[GitHub deploy] reusing existing chatbot suffix %s from %s/%s@%s",
                suffix,
                owner,
                repo_name,
                branch,
            )
            return suffix
    return None


# ``frontend/.env``, read by ``npm run dev``. It sets no address: the app finds its backend and agents on the host
# it was opened on, and a ``localhost`` here would send a phone to itself. Still written, because a push to a repo
# keeps the files it does not replace, and an earlier deploy put localhost addresses in this one.
_LOCAL_ENV = """# Local development needs no address here. The app calls port 8000 of the host it was opened on, and each
# chat its agent's port there, from docker-compose.yml. To use another backend:
# VITE_API_URL=https://api.example.com
"""


def _run_instructions(app_readme: Optional[str]) -> str:
    """The sections of a generated web app's README (how to run it, its data), without its title and introduction."""
    _, heading, sections = (app_readme or "").partition("\n## ")
    return heading.strip("\n") + sections


def _add_deployment_configs(
    directory: str,
    app_name: str,
    agent_models: list | None = None,
    agent_configs: dict | None = None,
    service_suffix: str | None = None,
):
    """
    Add Render deployment configuration (only free platform for full-stack auto-deploy).

    Args:
        directory: Path to generated app directory
        app_name: Application name
        agent_models: List of BUML Agent models; one Render service block is emitted
            per entry, matching the ``agents/<slug>/`` directory layout produced by
            :class:`WebAppGenerator`.
        agent_configs: Mapping of ``agent.name`` -> config dict. Used to pick the
            intent-recognition technology per agent.
        service_suffix: Optional override for the 6-char unique suffix in service names.
    """
    agent_models = list(agent_models or [])
    agent_configs = dict(agent_configs or {})
    has_agent = bool(agent_models)

    # Render configuration - Full stack (backend + frontend + optional agents).
    # ``service_suffix`` should be a stable token per repo so redeploys update
    # the existing services instead of creating a fresh set every time.
    # Callers are expected to pass a reused suffix extracted from the repo's
    # previous render.yaml; if they don't, we fall back to a random UUID here
    # (first-deploy path — no preexisting Render hostname to collide with).
    if not service_suffix:
        service_suffix = uuid.uuid4().hex[:6]
    # Render rewrites underscores to dashes in service hostnames, so we do the
    # same conversion here — otherwise the ``VITE_API_URL`` / ``VITE_AGENT_URLS``
    # values baked into ``.env.production`` point at hostnames that don't resolve.
    app_host = app_name.replace("_", "-")
    names = render_blueprint.ServiceNames.for_app(app_name, service_suffix)
    backend_service_name = names.backend
    render_config = render_blueprint.web_services(names)

    # Build one Render service block per agent. Each agent lives under ``agents/<slug>/``
    # in the generated repo, so the startCommand cd's into that directory.
    #
    # Slug vs hostname: Render silently rewrites underscores to dashes in service
    # hostnames (e.g. ``my_agent`` → ``my-agent.onrender.com``). If we put an
    # underscore-slug straight into ``name:`` the DNS record ends up on a dashed
    # URL while our generated ``VITE_AGENT_URLS`` map still points at the
    # underscored one — every WebSocket connection then fails even though the
    # service is happily running. So we keep the underscore slug for the
    # filesystem layout (Python-friendly directory / script names) and build a
    # separate dash-slug for the Render service name and the URLs we hand to the
    # React frontend.
    agent_service_names: list[str] = []
    for agent in agent_models:
        slug = agent_slug(agent.name)           # underscores, filesystem-safe
        host_slug = slug.replace("_", "-")               # dashes, Render-hostname-safe
        agent_service_name = _fit_service_name(
            f"{app_host}-{host_slug}-agent-{service_suffix}",
            stable_key=f"{app_name}:agent:{slug}",
        )
        agent_service_names.append(agent_service_name)
        # The BAFGenerator writes f"{model.name}.py" with case preserved
        # (spaces → underscores, special chars → underscores). agent_slug
        # lowercases, which would mismatch the on-disk filename. Use
        # safe_var_name(..., lowercase=False) to match the BAFGenerator output.
        agent_script = f"{safe_var_name(agent.name, lowercase=False)}.py"

        cfg = agent_configs.get(agent.name) or {}
        ic_tech = cfg.get("intentRecognitionTechnology") if isinstance(cfg, dict) else None

        if _agent_needs_torch(directory, os.path.join("agents", slug, agent_script), ic_tech):
            # Classical IC needs PyTorch CPU + scikit-learn, plus [llms] for unconditional imports in generated code
            # Single pip call with --extra-index-url so PyTorch CPU resolves from the wheel index while the rest comes from PyPI.
            # BAFGenerator does NOT emit a requirements.txt, so everything has to be pinned inline here.
            build_cmd = (
                f"pip install torch==2.6.0+cpu scikit-learn==1.6.1 besser-agentic-framework[llms]=={BAF_VERSION} "
                "--extra-index-url https://download.pytorch.org/whl/cpu "
                '&& python -c "import nltk; nltk.download(\'punkt\', quiet=True); nltk.download(\'punkt_tab\', quiet=True)"'
            )
        else:
            # LLM-based IC (default)
            build_cmd = (
                f"pip install besser-agentic-framework[llms]=={BAF_VERSION} "
                '&& python -c "import nltk; nltk.download(\'punkt\', quiet=True); nltk.download(\'punkt_tab\', quiet=True)"'
            )

        # Patch config.yaml + agent script at container start.
        # - Bind websocket to 0.0.0.0:$PORT so Render's port scanner sees it
        # - Disable monitoring + streamlit DB (no external DB on free tier, template ships with YOUR-DB-HOST placeholder)
        # - Inject OPENAI_API_KEY into config.yaml only when present (classical IC path has no env var)
        # - Flip use_ui=True → use_ui=False in the agent script so the embedded Streamlit thread doesn't spin up
        #   (unreachable on free tier since only $PORT is exposed, and it wastes RAM on the 512 MB instance).
        yaml_patch = (
            "import yaml, os, re, pathlib; "
            "c = yaml.safe_load(open('config.yaml')); "
            "c['platforms']['websocket']['host'] = '0.0.0.0'; "
            "c['platforms']['websocket']['port'] = int(os.environ['PORT']); "
            "c['db']['monitoring']['enabled'] = False; "
            "c['db']['streamlit']['enabled'] = False; "
            f"c['nlp']['openai']['api_key'] = os.environ.get('{OPENAI_API_KEY_ENV}') or c['nlp']['openai'].get('api_key', ''); "
            "yaml.safe_dump(c, open('config.yaml','w')); "
            f"p = pathlib.Path('{agent_script}'); "
            "p.write_text(re.sub(r'use_ui=True', 'use_ui=False', p.read_text()))"
        )
        start_cmd = f'cd agents/{slug} && python -c "{yaml_patch}" && python -u "{agent_script}"'
        extra_env_vars = (
            ""
            if ic_tech == "classical"
            else f"\n      - key: {OPENAI_API_KEY_ENV}\n        sync: false"
        )

        render_config += f"""
  # Agent Service: {agent.name} (Free tier - WebSocket-based AI agent)
  - type: web
    name: {agent_service_name}
    runtime: python
    plan: free
    buildCommand: {build_cmd}
    startCommand: {start_cmd}
    envVars:
      - key: PYTHON_VERSION
        value: {PYTHON_VERSION}{extra_env_vars}
"""

    render_path = os.path.join(directory, "render.yaml")
    with open(render_path, "w") as f:
        f.write(render_config)

    # Build a per-agent URL map keyed by the BUML ``agent.name`` (Python-safe
    # identifier, e.g. "Library_Agent"). The generated React AgentComponent
    # normalizes its ``agent-name`` prop with a single space→underscore pass
    # before lookup, so one canonical key per agent is enough.
    # ``VITE_AGENT_URL`` stays as a back-compat pointer at the first agent.
    prod_agent_urls: dict[str, str] = {}
    for agent, svc_name in zip(agent_models, agent_service_names):
        prod_agent_urls[agent.name] = f"wss://{svc_name}.onrender.com"

    env_production = f"""# Production environment variables
# Backend API URL - Update this with your deployed backend URL
VITE_API_URL=https://{backend_service_name}.onrender.com
"""

    if has_agent:
        first_agent = agent_models[0].name
        # Wrap the JSON map in single quotes so dotenv treats the whole thing as
        # a literal string regardless of the inner double quotes in the JSON.
        env_production += f"""# Agent WebSocket URLs
VITE_AGENT_URL={prod_agent_urls[first_agent]}
VITE_AGENT_URLS='{json.dumps(prod_agent_urls)}'
"""

    env_prod_path = os.path.join(directory, "frontend", ".env.production")
    with open(env_prod_path, "w") as f:
        f.write(env_production)

    env_local_path = os.path.join(directory, "frontend", ".env")
    with open(env_local_path, "w") as f:
        f.write(_LOCAL_ENV)


# ============================================================================
# GitHub Project Storage API
# ============================================================================

class GitHubRepoResponse(ResponseModel):
    """Repository information response."""
    id: int
    name: str
    full_name: str
    description: Optional[str]
    html_url: str
    private: bool
    updated_at: str
    default_branch: str
    topics: List[str] = []
    # False for a repo the user may only read (e.g. an organization repo they are not a writer on).
    can_push: bool = True


class GitHubReposListResponse(ResponseModel):
    """Response for list of repositories."""
    repositories: List[GitHubRepoResponse]
    # True when the account has more repositories than the listing covers.
    truncated: bool = False


class GitHubCommitResponse(ResponseModel):
    """Commit information response."""
    sha: str
    message: str
    author: str
    author_login: Optional[str] = None
    is_merge: bool = False
    date: str
    html_url: str
    # The BESSER-Origin trailer ("spec-driven-agent", "editor"); None for a person's commit.
    origin: Optional[str] = None


class GitHubCommitsListResponse(ResponseModel):
    """Response for list of commits."""
    commits: List[GitHubCommitResponse]


class SaveProjectRequest(BaseModel):
    """Request to save project to GitHub."""
    owner: str
    repo: str
    branch: str = "main"
    # Where the old editor sidebar saved this project (``<dir>/<project>.json``).
    # When that file holds a BESSER project it is removed in the same commit,
    # since ``buml/diagrams.json`` is now the model file.
    legacy_file_path: Optional[str] = repo_model.LEGACY_PROJECT_FILE
    commit_message: str
    project_data: dict
    # The V2 export envelope written as ``buml/diagrams.json``. Falls back to
    # ``project_data`` for a client that does not send it.
    project_export: Optional[dict] = None
    # The commit the editor last synced; newer commits are merged, not reverted.
    base_commit_sha: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{40}$")

    @field_validator("legacy_file_path")
    @classmethod
    def _legacy_file_path_in_repo(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not is_repo_json_path(value):
            raise ValueError("legacy_file_path must be a relative repo path to a .json file, without '..'")
        return value


class SaveProjectResponse(ResponseModel):
    """Response for project save."""
    success: bool
    commit_sha: str
    message: str
    status: CommitStatus = "pushed"
    conflict_branch: Optional[str] = None
    # What the user should know about a merged save (see GitHubService.commit_tree).
    warnings: List[str] = []
    # Who added each class and attribute of the saved model, by element id:
    # ``{"addedBy": <login>, "addedAt": <UTC time>}``. Not what a merge brought in.
    attribution: Dict[str, Dict[str, str]] = {}


class LoadProjectResponse(ResponseModel):
    """Response for project load."""
    success: bool
    project: dict
    sha: str


class LoadProjectFromCommitResponse(ResponseModel):
    """Response for loading project from specific commit."""
    success: bool
    project: dict
    commit_sha: str
    commit_message: str
    commit_date: str


class CreateRepoForProjectRequest(BaseModel):
    """Request to create a new repo and save project."""
    repo_name: str
    description: str = ""
    is_private: bool = True
    project_data: dict
    project_export: Optional[dict] = None


class CreateRepoForProjectResponse(ResponseModel):
    """Response for creating repo with project."""
    success: bool
    repo_url: str
    owner: str
    commit_sha: str
    message: str
    branch: str = "main"


@router.get("/repos", response_model=GitHubReposListResponse)
async def get_user_repositories(
    github_sessions: GitHubSessionsDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    The repositories the signed-in user can open: their own, those they
    collaborate on and their organizations', most recently updated first.
    """
    github = _github_for(github_sessions, github_session)
    try:
        listing = await github.get_user_repositories()
        return GitHubReposListResponse(
            repositories=[GitHubRepoResponse(**r) for r in listing["repositories"]],
            truncated=listing["truncated"],
        )
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_user_repositories") from exc
    except Exception:
        logger.exception("Unexpected error fetching GitHub repositories")
        raise HTTPException(status_code=500, detail="An internal error occurred while fetching repositories.")


class GitHubBranchesListResponse(ResponseModel):
    """Response for list of branches."""
    branches: List[str]


@router.get("/branches", response_model=GitHubBranchesListResponse)
async def get_repository_branches(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Get list of branches for a repository.
    """
    github = _github_for(github_sessions, github_session)
    try:
        branches = await github.get_branches(owner, repo)
        return GitHubBranchesListResponse(branches=branches)
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_repository_branches") from exc
    except Exception:
        logger.exception("Unexpected error fetching GitHub branches")
        raise HTTPException(status_code=500, detail="An internal error occurred while fetching branches.")


class FileExistsResponse(ResponseModel):
    """Response for file existence check."""
    exists: bool
    path: str


@router.get("/file/exists", response_model=FileExistsResponse)
async def check_file_exists(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    branch: str = Query("main", description="Branch name"),
    file_path: str = Query(..., description="File path to check"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Check if a file exists in a GitHub repository.
    """
    if not github_session:
        raise HTTPException(status_code=401, detail="GitHub authentication required")

    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub session expired")

    try:
        github = create_github_service(access_token)
        exists = await github.file_exists(owner, repo, file_path, branch)

        return FileExistsResponse(exists=exists, path=file_path)
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "check_file_exists") from exc
    except Exception:
        logger.exception("Unexpected error checking file existence on GitHub")
        raise HTTPException(status_code=500, detail="An internal error occurred while checking file existence.")


# Hosts of the file links ``GET /github/file`` reads: a page ``/blob/`` URL and a raw file URL.
GITHUB_WEB_HOSTS = frozenset({"github.com", "www.github.com"})
GITHUB_RAW_HOST = "raw.githubusercontent.com"
# Most ref/path splits of a link ``GET /github/file`` tries (one GitHub request each).
MAX_FILE_REF_SPLITS = 8
_GITHUB_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _github_file_link(url: str) -> tuple[str, str, list[str]]:
    """``(owner, repo, segments)`` of a GitHub file link, ``segments`` being ``<ref...>/<path...>``.

    Only github.com ``/blob/`` and raw.githubusercontent.com links are read, so
    the backend only ever asks the GitHub API, never the user's URL.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or parts.port not in (None, 443) or parts.username or parts.password:
        raise HTTPException(status_code=400, detail="Only https GitHub file links can be opened.")
    segments = [unquote(s) for s in parts.path.split("/") if s]
    if host in GITHUB_WEB_HOSTS:
        if len(segments) < 5 or segments[2] != "blob":
            raise HTTPException(status_code=400, detail="A github.com link must point to a file (/<owner>/<repo>/blob/<ref>/<path>).")
        owner, repo, rest = segments[0], segments[1], segments[3:]
    elif host == GITHUB_RAW_HOST:
        if len(segments) < 4:
            raise HTTPException(status_code=400, detail="A raw.githubusercontent.com link must point to a file.")
        owner, repo, rest = segments[0], segments[1], segments[2:]
    else:
        raise HTTPException(status_code=400, detail="Only github.com and raw.githubusercontent.com file links can be opened.")
    if not (_GITHUB_NAME.match(owner) and _GITHUB_NAME.match(repo)) or any(s in (".", "..") for s in rest):
        raise HTTPException(status_code=400, detail="The link does not name a GitHub repository file.")
    return owner, repo, rest


@router.get("/file", response_model=GitHubFileContentResponse)
async def read_github_file(
    github_sessions: GitHubSessionsDep,
    url: str = Query(..., max_length=2048, description="A github.com /blob/ or raw.githubusercontent.com file link"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session"),
):
    """A repository file read with the user's GitHub sign-in, so a ``?buml=`` link opens a private repo's model.

    A branch name may hold slashes, so the link's ``<ref>/<path>`` is split
    from the shortest ref on, up to ``MAX_FILE_REF_SPLITS`` tries. 404 when no
    split names a file the user can read.
    """
    owner, repo, rest = _github_file_link(url)
    github = _github_for(github_sessions, github_session)
    try:
        for split in range(1, min(len(rest), MAX_FILE_REF_SPLITS + 1)):
            ref, path = "/".join(rest[:split]), "/".join(rest[split:])
            file_data = await github.get_file_content(owner, repo, path, ref=ref)
            if file_data is not None:
                return GitHubFileContentResponse(path=path, ref=ref, content=file_data.get("content") or "")
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "read_github_file") from exc
    except (UnicodeDecodeError, AttributeError):
        # Not UTF-8 text, or a directory (the contents API answers a list).
        raise HTTPException(status_code=422, detail="The link does not point to a text file.")
    except Exception:
        logger.exception("Unexpected error reading a file from GitHub")
        raise HTTPException(status_code=500, detail="An internal error occurred while reading the file.")
    raise HTTPException(status_code=404, detail="File not found, or your GitHub account has no access to it.")



class GitHubContentItem(ResponseModel):
    """Item in a repository directory."""
    name: str
    path: str
    type: str  # "file" or "dir"
    size: Optional[int] = 0
    sha: str


class GitHubContentsResponse(ResponseModel):
    """Response for repository contents."""
    contents: List[GitHubContentItem]


@router.get("/contents", response_model=GitHubContentsResponse)
async def get_repository_contents(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    path: str = Query("", description="Path to directory"),
    branch: str = Query("main", description="Branch name"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Get contents of a repository path.
    """
    if not github_session:
        raise HTTPException(status_code=401, detail="GitHub authentication required")

    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub session expired")

    try:
        github = create_github_service(access_token)
        contents = await github.get_repository_contents(owner, repo, path, branch)

        return GitHubContentsResponse(
            contents=[
                GitHubContentItem(
                    name=item.get("name"),
                    path=item.get("path"),
                    type=item.get("type"),
                    size=item.get("size", 0),
                    sha=item.get("sha")
                )
                for item in contents
            ]
        )
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_repository_contents") from exc
    except Exception:
        logger.exception("Unexpected error fetching GitHub repository contents")
        raise HTTPException(status_code=500, detail="An internal error occurred while fetching repository contents.")


@router.get("/commits", response_model=GitHubCommitsListResponse)
async def get_repository_commits(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    path: Optional[str] = Query(None, description="File path to filter commits"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Get commit history for a repository or specific file.
    """
    if not github_session:
        raise HTTPException(status_code=401, detail="GitHub authentication required")

    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub session expired")

    try:
        github = create_github_service(access_token)
        commits = await github.get_commits(owner, repo, path)

        return GitHubCommitsListResponse(
            commits=[_commit_response(c) for c in commits]
        )
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_repository_commits") from exc
    except Exception:
        logger.exception("Unexpected error fetching GitHub commits")
        raise HTTPException(status_code=500, detail="An internal error occurred while fetching commits.")


def _github_for(github_sessions: GitHubSessions, github_session: Optional[str]):
    """The GitHubService for a request's session header; 401 when there is none."""
    if not github_session:
        raise HTTPException(status_code=401, detail="GitHub authentication required")
    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub session expired")
    return create_github_service(access_token)


def _commit_response(commit: dict) -> "GitHubCommitResponse":
    return GitHubCommitResponse(
        sha=commit.get("sha", ""),
        message=commit.get("message", ""),
        author=commit.get("author", ""),
        author_login=commit.get("author_login"),
        is_merge=len(commit.get("parents") or []) > 1,
        date=commit.get("date", ""),
        html_url=commit.get("html_url", ""),
        origin=repo_model.commit_origin(commit.get("message", "")),
    )


def _checked_model_path(model_path: Optional[str]) -> Optional[str]:
    if model_path is not None and not is_repo_json_path(model_path):
        raise HTTPException(status_code=400, detail="model_path must be a relative repo path to a .json file")
    return model_path


async def _find_models(github, owner: str, repo: str, ref: str, *, first_only: bool) -> list[tuple[str, dict]]:
    """The models in the repo at commit ``ref`` with their paths, the one to use first.

    ``buml/diagrams.json``, then a project an older editor saved:
    ``besser-project.json`` or the old sidebar's ``<dir>/<project>.json``.
    """
    found: list[tuple[str, dict]] = []
    for path in (repo_model.MODEL_FILE, repo_model.LEGACY_PROJECT_FILE):
        file_data = await github.get_file_content(owner, repo, path, ref=ref)
        if file_data and file_data.get("content"):
            found.append((path, json.loads(file_data["content"])))
            if first_only:
                return found
    try:
        paths = await github.get_tree_entries(owner, repo, ref)
    except (RuntimeError, httpx.HTTPStatusError):
        logger.warning("Could not list %s/%s@%s to look for a saved project", owner, repo, ref[:7], exc_info=True)
        return found
    for path in repo_model.saved_project_candidates(paths):
        document = await repo_model.read_project_file(github, owner, repo, path, ref)
        if document is not None:
            found.append((path, document))
            if first_only:
                return found
    return found


async def _find_model(
    github, owner: str, repo: str, ref: str, model_path: Optional[str] = None,
) -> Optional[tuple[str, dict]]:
    """The repo's model at commit ``ref`` and its path: ``model_path`` when it holds one, else the first found."""
    if model_path:
        document = await repo_model.read_project_file(github, owner, repo, model_path, ref)
        if document is not None:
            return model_path, document
    found = await _find_models(github, owner, repo, ref, first_only=True)
    if found and found[0][0] != repo_model.MODEL_FILE:
        logger.info("Read the model of %s/%s from %s, saved by an older editor", owner, repo, found[0][0])
    return found[0] if found else None


async def _read_model(github, owner: str, repo: str, ref: str, model_path: Optional[str] = None) -> Optional[dict]:
    """The repo's model at ``ref`` (see ``_find_model``)."""
    found = await _find_model(github, owner, repo, ref, model_path)
    return found[1] if found else None


async def _holds_besser_project(github, owner: str, repo: str, path: str, branch: str) -> bool:
    """True when ``path`` on ``branch`` is a BESSER project file (the old sidebar's save)."""
    try:
        file_data = await github.get_file_content(owner, repo, path, branch=branch)
        return bool(file_data) and repo_model.is_besser_project(json.loads(file_data.get("content") or ""))
    except (UnicodeDecodeError, ValueError):
        return False


async def _model_tree_entries(github, owner: str, repo: str, files: dict[str, bytes]) -> list[dict]:
    """Git tree entries for ``files`` (repo path -> content), one blob each."""
    entries = []
    for path, content in files.items():
        blob_sha = await github.create_blob(owner, repo, content)
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": blob_sha})
    return entries


@router.post("/project/save", response_model=SaveProjectResponse)
async def save_project_to_github(
    github_sessions: GitHubSessionsDep,
    request: SaveProjectRequest,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Save a BESSER project to a GitHub repository.

    Writes the model files (``buml/diagrams.json``, the B-UML sources and
    ``.besser/project.json``) in one commit, keeping every other file. The
    project file the old sidebar saved (``legacy_file_path``) is removed in the
    same commit. When the branch moved past ``base_commit_sha`` the commit is
    merged with the newer commits. An empty repository gets its first commit
    through the contents API first.
    """
    github = _github_for(github_sessions, github_session)
    try:
        export = await repo_model.attribute_new_elements(
            github, request.owner, request.repo, request.project_export or request.project_data,
            ref=request.base_commit_sha, branch=request.branch, model_path=request.legacy_file_path,
        )
        files = repo_model.model_files(export)
        message = repo_model.with_origin(request.commit_message, repo_model.ORIGIN_EDITOR)
        if files:
            await github.ensure_first_commit(
                request.owner, request.repo, request.branch,
                repo_model.MODEL_FILE, files[repo_model.MODEL_FILE], message,
            )
        entries = await _model_tree_entries(github, request.owner, request.repo, files)
        legacy = request.legacy_file_path
        if legacy and legacy not in files and await _holds_besser_project(
            github, request.owner, request.repo, legacy, request.branch
        ):
            entries.append({"path": legacy, "mode": "100644", "type": "blob", "sha": None})

        outcome = await github.commit_tree(
            request.owner, request.repo, request.branch, entries, message,
            layer_on_parent=True,
            base_commit_sha=request.base_commit_sha,
            model_merge=repo_model.ModelMerge(export),
        )
        await github.add_topic(request.owner, request.repo, repo_model.BESSER_TOPIC)
        conflict = outcome["status"] == "conflict"
        return SaveProjectResponse(
            success=not conflict,
            commit_sha=outcome["commit_sha"],
            message=(
                f"The repository changed since your last sync; your save is on {outcome['conflict_branch']}"
                if conflict else "Project saved successfully"
            ),
            status=outcome["status"],
            conflict_branch=outcome["conflict_branch"],
            warnings=outcome.get("warnings", []),
            attribution=attribution_records(repo_model.project_of(export)),
        )
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "save_project_to_github") from exc
    except Exception:
        logger.exception("Unexpected error saving project to GitHub")
        raise HTTPException(status_code=500, detail="An internal error occurred while saving the project.")


@router.get("/project/load", response_model=LoadProjectResponse)
async def load_project_from_github(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    branch: str = Query("main", description="Branch name"),
    model_path: Optional[str] = Query(None, description="The model file to read; the first found when omitted"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Load a BESSER project from a GitHub repository.

    ``project`` is the model file as stored: a V2 export envelope
    (``buml/diagrams.json``) or, for an older repo, a bare project. ``sha`` is
    the branch head it was read at.
    """
    github = _github_for(github_sessions, github_session)
    try:
        head = await github.get_branch_head(owner, repo, branch)
        project = await _read_model(github, owner, repo, head, _checked_model_path(model_path)) if head else None
        if project is None:
            raise HTTPException(status_code=404, detail=f"No BESSER model in {owner}/{repo}@{branch}")
        return LoadProjectResponse(success=True, project=project, sha=head)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid project file format")
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "load_project_from_github") from exc
    except Exception:
        logger.exception("Unexpected error loading project from GitHub")
        raise HTTPException(status_code=500, detail="An internal error occurred while loading the project.")


@router.get("/project/load-commit", response_model=LoadProjectFromCommitResponse)
async def load_project_from_commit(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    commit_sha: str = Query(..., description="Commit SHA to load from"),
    model_path: Optional[str] = Query(None, description="The model file to read; the first found when omitted"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Load a BESSER project from a specific commit in a GitHub repository.

    This allows restoring previous versions of the project.
    """
    github = _github_for(github_sessions, github_session)
    try:
        project = await _read_model(github, owner, repo, commit_sha, _checked_model_path(model_path))
        if project is None:
            raise HTTPException(status_code=404, detail=f"No BESSER model at commit {commit_sha[:7]}")

        commits = await github.get_commits(owner, repo, per_page=1, ref=commit_sha)
        commit_info = commits[0] if commits else {}
        return LoadProjectFromCommitResponse(
            success=True,
            project=project,
            commit_sha=commit_sha,
            commit_message=commit_info.get("message", ""),
            commit_date=commit_info.get("date", "")
        )
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid project file format")
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "load_project_from_commit") from exc
    except Exception:
        logger.exception("Unexpected error loading project from GitHub commit")
        raise HTTPException(status_code=500, detail="An internal error occurred while loading the project from commit.")


_README_TEMPLATE = """# {project_name}

{about}
## Files

- `{model_file}`: the model. Open the repository from the GitHub panel of the
  [BESSER Web Editor](https://editor.besser-pearl.org/) to edit it.
- `{model_dir}/*.py`: the same model as B-UML Python source.

## Learn more

- [BESSER on GitHub](https://github.com/BESSER-PEARL/BESSER)
- [Documentation](https://besser.readthedocs.io/)
"""


@router.post("/project/create-repo", response_model=CreateRepoForProjectResponse)
async def create_repository_for_project(
    github_sessions: GitHubSessionsDep,
    request: CreateRepoForProjectRequest,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Create a new GitHub repository and save the project to it.

    The first commit holds the model files and a README.
    """
    github = _github_for(github_sessions, github_session)
    try:
        user_info = await github.get_authenticated_user()
        username = user_info.get("login")
        repo_name = _sanitize_repo_name(request.repo_name)

        repo_info = await github.create_repository(
            repo_name=repo_name,
            description=request.description or "BESSER project repository",
            is_private=request.is_private,
            auto_init=True,
        )
        branch = repo_info.get("default_branch", "main")
        project_name = request.project_data.get("name", "BESSER Project")
        export = await repo_model.attribute_new_elements(
            github, username, repo_name, request.project_export or request.project_data, login=username, branch=branch,
        )
        files = repo_model.model_files(export)
        files["README.md"] = _README_TEMPLATE.format(
            project_name=project_name, model_file=repo_model.MODEL_FILE, model_dir=repo_model.MODEL_DIR,
            about=readme_about(request.project_data.get("description"), "Created"),
        ).encode("utf-8")
        entries = await _model_tree_entries(github, username, repo_name, files)
        outcome = await github.commit_tree(
            username, repo_name, branch, entries,
            repo_model.with_origin(f"Add the {project_name} model", repo_model.ORIGIN_EDITOR),
            layer_on_parent=False,
        )
        await github.add_topic(username, repo_name, repo_model.BESSER_TOPIC)

        return CreateRepoForProjectResponse(
            success=True,
            repo_url=repo_info.get("html_url", ""),
            owner=username,
            commit_sha=outcome["commit_sha"],
            message=f"Repository '{repo_name}' created with project",
            branch=branch,
        )
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "create_repository_for_project") from exc
    except Exception:
        logger.exception("Unexpected error creating GitHub repository for project")
        raise HTTPException(status_code=500, detail="An internal error occurred while creating the repository.")


# ============================================================================
# Linked repository: summary, sync status, model history, pull requests
# ============================================================================

class RepoSummaryResponse(ResponseModel):
    """What the repo browser shows on a repo card."""
    has_model: bool
    branch: str
    head_sha: str
    project_name: str = ""
    project_id: Optional[str] = None
    diagram_counts: dict[str, int] = {}
    class_count: int = 0
    class_names: List[str] = []
    last_commit: Optional[GitHubCommitResponse] = None
    # Where the model was read: ``buml/diagrams.json``, or a file an older
    # editor saved, which the next save replaces with ``buml/diagrams.json``.
    model_path: Optional[str] = None
    # Every file in the repo holding a BESSER project, ``model_path`` first
    # when it was found first; more than one lets the user pick.
    model_paths: List[str] = []
    # True when the model was pushed by an editor that predates the v4 format: the counts
    # above are empty, and opening the repo in the editor upgrades it (push again to keep it).
    legacy_format: bool = False
    message: Optional[str] = None


_LEGACY_REPO_MESSAGE = (
    "This repository's model was saved by an older BESSER editor (legacy v3 format). "
    "Open it in the BESSER web editor, which upgrades it to the current format, then push again."
)


@router.get("/repo-summary", response_model=RepoSummaryResponse)
async def get_repo_summary(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(...),
    repo: str = Query(...),
    branch: Optional[str] = Query(None, description="Branch; the repo default when omitted"),
    model_path: Optional[str] = Query(None, description="The model file to summarize; the first found when omitted"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """The model a repo holds (name, diagrams, classes), every model file in it, and its last commit."""
    github = _github_for(github_sessions, github_session)
    model_path = _checked_model_path(model_path)
    try:
        if not branch:
            branch = await github.get_default_branch(owner, repo)
        head = await github.get_branch_head(owner, repo, branch)
        if not head:
            return RepoSummaryResponse(has_model=False, branch=branch, head_sha="")
        commits = await github.get_commits(owner, repo, per_page=1, ref=head)
        last_commit = _commit_response(commits[0]) if commits else None
        try:
            models = await _find_models(github, owner, repo, head, first_only=False)
        except json.JSONDecodeError:
            logger.warning("Unreadable model file in %s/%s@%s", owner, repo, head[:7])
            models = []
        found = next((m for m in models if m[0] == model_path), None) if model_path else (models[0] if models else None)
        if found is None:
            return RepoSummaryResponse(has_model=False, branch=branch, head_sha=head, last_commit=last_commit)
        summary = RepoSummaryResponse(
            has_model=True, branch=branch, head_sha=head, last_commit=last_commit,
            model_path=found[0], model_paths=[path for path, _ in models],
            **repo_model.summarize(found[1]),
        )
        if summary.legacy_format:
            summary.message = _LEGACY_REPO_MESSAGE
        return summary
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_repo_summary") from exc
    except Exception:
        logger.exception("Unexpected error summarizing a GitHub repository")
        raise HTTPException(status_code=500, detail="An internal error occurred while reading the repository.")


class PendingChangeStatus(ResponseModel):
    """Where a save or push that did not land on the branch stands."""
    branch: str
    # False once the branch was deleted (e.g. after its pull request was merged).
    branch_exists: bool
    pull_request_number: Optional[int] = None
    pull_request_url: Optional[str] = None
    # None while no pull request was opened.
    pull_request_state: Optional[Literal["open", "closed", "merged"]] = None


class SyncStatusResponse(ResponseModel):
    """How a linked repo's branch relates to the commit the editor last synced."""
    head_sha: str
    # Commits on the branch since ``base_sha``, newest first.
    commits_since: List[GitHubCommitResponse]
    in_sync: bool
    # Set when the request named a ``pending_branch``.
    pending: Optional[PendingChangeStatus] = None


# A branch BESSER left for a pull request: a conflict (besser/sync-*) or a pull-request push (besser/update-*).
_PENDING_BRANCH_PATTERN = r"^besser/[A-Za-z0-9._-]{1,64}$"


async def _pending_status(github, owner: str, repo: str, branch: str) -> PendingChangeStatus:
    exists = await github.get_branch_head(owner, repo, branch) is not None
    pull = await github.get_pull_request_for_branch(owner, repo, branch)
    state = None
    if pull:
        state = "merged" if pull["merged"] else pull["state"] or None
    return PendingChangeStatus(
        branch=branch, branch_exists=exists,
        pull_request_number=pull and pull["number"], pull_request_url=pull and pull["html_url"],
        pull_request_state=state,
    )


@router.get("/sync-status", response_model=SyncStatusResponse)
async def get_sync_status(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(...),
    repo: str = Query(...),
    branch: str = Query("main"),
    base_sha: Optional[str] = Query(None, pattern=r"^[0-9a-f]{40}$"),
    pending_branch: Optional[str] = Query(None, pattern=_PENDING_BRANCH_PATTERN),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """Commits made on ``branch`` since ``base_sha`` (the editor's last sync).

    ``pending_branch`` is a save or push that did not land on ``branch``
    (a conflict, or a pull request): the answer says whether its pull
    request was opened, merged or closed.
    """
    github = _github_for(github_sessions, github_session)
    try:
        head = await github.get_branch_head(owner, repo, branch)
        if not head:
            raise HTTPException(status_code=404, detail="branch_missing")
        pending = await _pending_status(github, owner, repo, pending_branch) if pending_branch else None
        if not base_sha or base_sha == head:
            return SyncStatusResponse(head_sha=head, commits_since=[], in_sync=bool(base_sha), pending=pending)
        comparison = await github.compare_commits(owner, repo, base_sha, head)
        commits = [_commit_response(c) for c in reversed(comparison["commits"])]
        return SyncStatusResponse(head_sha=head, commits_since=commits, in_sync=not commits, pending=pending)
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_sync_status") from exc
    except Exception:
        logger.exception("Unexpected error reading GitHub sync status")
        raise HTTPException(status_code=500, detail="An internal error occurred while reading the sync status.")


class ModelHistoryEntry(GitHubCommitResponse):
    """A commit that changed the model, with what it changed."""
    changes: List[str]


class ModelHistoryResponse(ResponseModel):
    commits: List[ModelHistoryEntry]


# Each entry costs one file read; the history panel shows recent changes only.
_MODEL_HISTORY_LIMIT = 15
# A file that is not JSON, unlike ``None`` (no file): describe_change reports it as not compared.
_UNPARSEABLE_MODEL: dict = {}


@router.get("/model-history", response_model=ModelHistoryResponse)
async def get_model_history(
    github_sessions: GitHubSessionsDep,
    owner: str = Query(...),
    repo: str = Query(...),
    branch: str = Query("main"),
    model_path: Optional[str] = Query(None, description="The model file to follow; the first found when omitted"),
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """Recent commits that changed the model file, each with its class-diagram changes.

    The model file is ``buml/diagrams.json``, or the file an older editor saved
    while the repo has no ``buml/diagrams.json`` yet. When a save moved the
    model into ``buml/diagrams.json``, the history goes on with the older file.
    Each commit is compared with its first parent, not with the commit listed
    after it: after a merge, the next commit by date is on the other branch.
    """
    github = _github_for(github_sessions, github_session)
    model_path = _checked_model_path(model_path)
    try:
        head = await github.get_branch_head(owner, repo, branch)
        try:
            found = await _find_model(github, owner, repo, head, model_path) if head else None
        except json.JSONDecodeError:
            found = None
        model_path = found[0] if found else repo_model.MODEL_FILE
        commits = await github.get_commits(
            owner, repo, model_path, per_page=_MODEL_HISTORY_LIMIT, ref=branch
        )
        # The file the model was read from at each commit listed (and at the move's parent).
        paths = {commit["sha"]: model_path for commit in commits}
        moved_from = (commits[-1].get("parents") or [None])[0] if commits else None
        if moved_from and len(commits) < _MODEL_HISTORY_LIMIT:
            try:
                before = await _find_model(github, owner, repo, moved_from)
            except json.JSONDecodeError:
                before = None
            if before is not None and before[0] != model_path:
                paths[moved_from] = before[0]
                older = await github.get_commits(
                    owner, repo, before[0], per_page=_MODEL_HISTORY_LIMIT - len(commits), ref=moved_from
                )
                paths.update({commit["sha"]: before[0] for commit in older})
                commits += older
        models: dict[str, Optional[dict]] = {}

        async def model_at(sha: str) -> Optional[dict]:
            if sha not in models:
                file_data = await github.get_file_content(owner, repo, paths.get(sha, model_path), ref=sha)
                try:
                    content = file_data.get("content") if file_data else None
                    models[sha] = json.loads(content) if content else None
                except json.JSONDecodeError:
                    models[sha] = _UNPARSEABLE_MODEL
            return models[sha]

        entries = []
        for commit in commits:
            current = await model_at(commit["sha"])
            parents = commit.get("parents") or []
            older = await model_at(parents[0]) if parents else None
            changes = repo_model.describe_change(older, current) if current is not None else []
            entries.append(ModelHistoryEntry(**_commit_response(commit).model_dump(), changes=changes))
        return ModelHistoryResponse(commits=entries)
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "get_model_history") from exc
    except Exception:
        logger.exception("Unexpected error reading the model history")
        raise HTTPException(status_code=500, detail="An internal error occurred while reading the model history.")


class CreatePullRequestRequest(BaseModel):
    owner: str
    repo: str
    head: str
    base: str = "main"
    title: str = Field(..., min_length=1, max_length=256)
    # Empty: BESSER writes one listing the model changes.
    body: str = ""


class CreatePullRequestResponse(ResponseModel):
    number: int
    html_url: str


@router.post("/pull-request", response_model=CreatePullRequestResponse)
async def create_pull_request(
    github_sessions: GitHubSessionsDep,
    request: CreatePullRequestRequest,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """Open a pull request, e.g. for a save GitHub could not merge on its own.

    Asking again for a branch that already has an open pull request returns it.
    """
    github = _github_for(github_sessions, github_session)
    try:
        body = request.body or await _pull_request_body(
            github, request.owner, request.repo, request.base, request.head
        )
        result = await github.create_pull_request(
            request.owner, request.repo, request.head, request.base, request.title, body
        )
        return CreatePullRequestResponse(**result)
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "create_pull_request") from exc


async def _pull_request_body(github, owner: str, repo: str, base: str, head: str) -> str:
    """A pull request description: what the model changes between ``base`` and ``head``."""
    try:
        theirs = await _read_model(github, owner, repo, base)
        ours = await _read_model(github, owner, repo, head)
    except json.JSONDecodeError:
        theirs = ours = None
    changes = repo_model.describe_change(theirs, ours) if ours is not None else []
    return repo_model.pull_request_body(changes)


# ============================================================================
# Go live: deploy the project's own repository
# ============================================================================

class AppCapabilitiesResponse(ResponseModel):
    """Server features the editor switches on; read once per page load."""
    go_live: bool


@router.get("/app/capabilities", response_model=AppCapabilitiesResponse)
async def get_app_capabilities(settings: SettingsDep):
    return AppCapabilitiesResponse(go_live=settings.deploy_from_repo)


class GoLiveRequest(BaseModel):
    owner: str
    repo: str
    branch: str = "main"


class GoLiveResponse(ResponseModel):
    """The repo is ready for Render: ``render_deploy_url`` connects it once."""
    commit_sha: str
    # False when the repo already held these exact deploy files.
    changed: bool
    render_deploy_url: str
    backend_url: str
    frontend_url: Optional[str] = None
    backend_dir: str
    frontend_dir: Optional[str] = None
    warnings: List[str] = []


@router.post("/app/go-live", response_model=GoLiveResponse)
async def go_live(
    github_sessions: GitHubSessionsDep,
    request: GoLiveRequest,
    settings: SettingsDep,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """Commit Render deploy files for the app in ``owner/repo`` into that repo.

    The files are written for the repo's real layout (see
    ``render_blueprint.detect_layout``), so what goes live is exactly the code
    in the repo. Once the repo is connected to Render, every code save
    redeploys; saves that only change the model do not. Answers 422 with the
    reason when the repo holds no app BESSER can deploy.
    """
    if not settings.deploy_from_repo:
        raise HTTPException(status_code=404, detail="go_live_disabled")
    github = _github_for(github_sessions, github_session)
    try:
        head = await github.get_branch_head(request.owner, request.repo, request.branch)
        if not head:
            raise HTTPException(status_code=404, detail="branch_missing")
        with tempfile.TemporaryDirectory(prefix="besser_go_live_") as checkout:
            await github.download_repo_tarball(request.owner, request.repo, head, dest_dir=checkout)
            current = _read_text(os.path.join(checkout, "render.yaml"))
            if current is not None and not render_blueprint.is_managed(current):
                raise HTTPException(
                    status_code=409,
                    detail="This repository already has its own render.yaml, and BESSER does not overwrite it.",
                )
            try:
                layout = render_blueprint.detect_layout(checkout)
            except render_blueprint.LayoutRefused as refused:
                raise HTTPException(status_code=422, detail=str(refused)) from refused
            files, names = render_blueprint.deploy_files(
                layout, request.repo, render_blueprint.existing_suffix(current)
            )
            unchanged = all(
                _read_text(os.path.join(checkout, *path.split("/"))) == content
                for path, content in files.items()
            )

        commit_sha = head
        if not unchanged:
            entries = await _model_tree_entries(
                github, request.owner, request.repo,
                {path: content.encode("utf-8") for path, content in files.items()},
            )
            outcome = await github.commit_tree(
                request.owner, request.repo, request.branch, entries,
                repo_model.with_origin("Prepare the app to go live on Render", repo_model.ORIGIN_EDITOR),
                layer_on_parent=True,
                base_commit_sha=head,
            )
            commit_sha = outcome["commit_sha"]

        return GoLiveResponse(
            commit_sha=commit_sha,
            changed=not unchanged,
            render_deploy_url=f"{render_blueprint.RENDER_DEPLOY_URL}?repo=https://github.com/{request.owner}/{request.repo}",
            backend_url=f"https://{names.backend}.onrender.com",
            frontend_url=f"https://{names.frontend}.onrender.com" if layout.frontend_dir else None,
            backend_dir=layout.backend_dir,
            frontend_dir=layout.frontend_dir,
            warnings=list(layout.warnings),
        )
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise _github_status_error(exc, "go_live") from exc
    except ValueError as exc:
        # download_repo_tarball's size / member-count refusals.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected error preparing a repository to go live")
        raise HTTPException(status_code=500, detail="An internal error occurred while preparing the app to go live.")


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


# ============================================================================
# GitHub Gist API
# ============================================================================

class CreateGistRequest(BaseModel):
    """Request to create a GitHub Gist."""
    project_data: dict
    description: str = ""
    is_public: bool = False


class CreateGistResponse(ResponseModel):
    """Response for Gist creation."""
    success: bool
    gist_url: str
    gist_id: str
    message: str


@router.post("/gist/create", response_model=CreateGistResponse)
async def create_gist_from_project(
    github_sessions: GitHubSessionsDep,
    request: CreateGistRequest,
    github_session: Optional[str] = Header(None, alias="X-GitHub-Session")
):
    """
    Create a GitHub Gist from project data.

    This creates a shareable Gist containing the project JSON.
    Useful for quick sharing without creating a full repository.
    """
    if not github_session:
        raise HTTPException(status_code=401, detail="GitHub authentication required")

    access_token = get_user_token(github_sessions, github_session)
    if not access_token:
        raise HTTPException(status_code=401, detail="GitHub session expired")

    try:
        github = create_github_service(access_token)

        # A gist can be public: the agent's credentials are redacted as in a repo save.
        project_data, findings = redact_credentials(
            request.project_data, yaml_fields=repo_model.AGENT_CONFIG_YAML_FIELDS
        )
        if findings:
            logger.warning("Redacted %d credential(s) from the project before sharing it as a gist", findings)
        project_json = json.dumps(project_data, indent=2)

        # Get project name for filename
        project_name = request.project_data.get("name", "besser-project")
        filename = f"{project_name.lower().replace(' ', '-')}.json"

        # Create gist
        result = await github.create_gist(
            content=project_json,
            filename=filename,
            description=request.description or f"BESSER Project: {project_name}",
            is_public=request.is_public
        )

        return CreateGistResponse(
            success=True,
            gist_url=result.get("gist_url", ""),
            gist_id=result.get("gist_id", ""),
            message="Gist created successfully"
        )
    except httpx.HTTPStatusError as e:
        # GitHub returns 404/403 when the token lacks the "gist" scope or gists are disabled
        if e.response is not None and e.response.status_code in (403, 404):
            raise HTTPException(
                status_code=e.response.status_code,
                detail="GitHub token is missing access to gists. Please reconnect GitHub and grant the 'gist' scope.",
            ) from e
        raise _github_status_error(e, "create_gist_from_project") from e
    except Exception:
        logger.exception("Unexpected error creating GitHub Gist")
        raise HTTPException(status_code=500, detail="An internal error occurred while creating the Gist.")

