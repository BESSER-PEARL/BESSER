"""Run the generator a request names on the diagram(s) it needs.

``generate_from_diagram`` serves ``/generate-output`` and
``generate_from_project`` serves ``/generate-output-from-project``; the traced
endpoints (``services/traceability``) call the same two functions, so a traced
delivery is the plain one. Both dispatch on the generator's registry entry
(``category``, ``required_diagram_type``, ``output_type``) and build the
generator through ``besser.generators.runner.build_generator``, the calling
contract shared with the ``besser`` command line. The generators that take
options from the request config have a builder in ``_CLASS_DIAGRAM_BUILDERS``,
which maps the config to the generator's options. Every path returns a
:class:`Generation`: the download, whose packaging (``downloads.py``) carries the
traces the generators recorded, and the diagrams it was generated from. Bad input
raises ``ValidationError`` / ``ConversionError`` / ``GeneratorInputError`` (HTTP
400, see ``routers/error_handler.py``).

Class and GUI diagrams are converted and generators run on worker threads, off the
event loop, for at most ``MAX_CONCURRENT_GENERATIONS`` requests at once; the others wait.
Requests that may wait for an AI service are not counted: they would hold up the others.
"""

import asyncio
import functools
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
import weakref
from typing import Any, Mapping, Optional, Tuple

from fastapi import HTTPException

from besser.BUML.metamodel.state_machine.agent import Agent
from besser.generators.agents.agent_personalization import (
    _resolve_openai_api_key,
    personalization_uses_llm,
)
from besser.generators.gui.gui_audio import ReadAloudAudioError, ReadAloudBudget
from besser.generators.generator_interface import GeneratorInterface
from besser.generators.runner import build_generator
from besser.utilities.secret_redaction import sanitize_config
from besser.utilities.web_modeling_editor.backend.config import (
    SUPPORTED_GENERATORS,
    get_generator_info,
    get_nn_filename,
    is_generator_supported,
)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    DEFAULT_DBMS,
    DEFAULT_DJANGO_APP_NAME,
    DEFAULT_DJANGO_PROJECT_NAME,
    DEFAULT_JAVA_VERSION,
    DEFAULT_JSONSCHEMA_MODE,
    DEFAULT_QISKIT_BACKEND,
    DEFAULT_QISKIT_PROVIDER,
    DEFAULT_QISKIT_SHOTS,
    DEFAULT_SPRING_APP_NAME,
    DEFAULT_SPRING_BOOT_VERSION,
    DEFAULT_SPRING_PACKAGE_NAME,
    DEFAULT_SPRING_PROJECT_NAME,
    DEFAULT_SQL_DIALECT,
    DEFAULT_SUPABASE_USER_ROOT,
    DEPLOYMENT_DIAGRAM_TYPE,
    TEMP_DIR_PREFIX,
)
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.models import DiagramInput, ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    annotate_agent_with_a2a,
    link_method_neural_networks,
    process_agent_diagram,
    process_bpmn_diagram,
    process_class_diagram,
    process_deployment_diagram,
    process_gui_diagram,
    process_nn_diagram,
    process_object_diagram,
    process_quantum_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
    GenerationError,
    ValidationError,
)
from besser.utilities.web_modeling_editor.backend.services.generation.agents import (
    generate_agent_output,
    has_agent_components,
)
from besser.utilities.web_modeling_editor.backend.services.generation.downloads import (
    DiagramRead,
    GeneratedOutput,
    Generation,
    file_output,
    single_file_output,
    zip_output,
    zip_directory,
)
from besser.utilities.web_modeling_editor.backend.services.governance.swarm_bindings import (
    attach_entry_role_to_agents,
    attach_governance_to_agents,
)
from besser.utilities.web_modeling_editor.backend.services.server_ai_key import GitHubSessionExpired
from besser.utilities.web_modeling_editor.backend.services.utils.agent_generation_utils import (
    agent_diagram_without_states,
    agent_without_states_message,
    require_agent_when_gui_needs_one,
    collect_agents_from_diagrams,
    normalize_personalization_mapping,
)
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    generate_user_profile_document as _generate_user_profile_document,
    normalize_user_model_output as _normalize_user_model_output,
    extract_user_profile_names as _extract_user_profile_names,
    extract_profile_personalization_rules as _extract_profile_personalization_rules,
    reinject_hidden_containers as _reinject_hidden_containers,
    safe_path as _safe_path,
    user_criteria_comparators as _user_criteria_comparators,
)

logger = logging.getLogger(__name__)

# HTTP status of "read-aloud audio could not be generated" (see ``_run_web_app_generator``).
READ_ALOUD_AUDIO_STATUS = 409

# Generations running at once in this process; a request beyond them waits, it is not refused.
MAX_CONCURRENT_GENERATIONS = 4

# One semaphore per event loop (the server has one): an asyncio.Semaphore cannot be shared by two.
_generation_slots: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _in_generation_slot(unless=None):
    """Run the decorated coroutine function in one of the ``MAX_CONCURRENT_GENERATIONS`` slots,
    or without one when ``unless(input_data)``.

    A function that has a slot must not call another one that takes a slot: with every slot taken
    both would wait forever.
    """
    def decorate(generate):
        @functools.wraps(generate)
        async def with_slot(input_data, *args, **kwargs) -> Generation:
            if unless and unless(input_data):
                return await generate(input_data, *args, **kwargs)
            loop = asyncio.get_running_loop()
            slots = _generation_slots.get(loop)
            if slots is None:
                slots = _generation_slots[loop] = asyncio.Semaphore(MAX_CONCURRENT_GENERATIONS)
            await slots.acquire()
            work = asyncio.ensure_future(generate(input_data, *args, **kwargs))
            work.add_done_callback(lambda _: slots.release())
            # Read here too, or asyncio logs the error of a request that was cancelled as never retrieved.
            work.add_done_callback(lambda done: done.cancelled() or done.exception())
            # A cancelled request cannot stop the thread that generates for it: the slot stays taken until that ends.
            return await asyncio.shield(work)
        return with_slot
    return decorate


def _agents_may_ask_ai(input_data: ProjectInput, *default_configs) -> bool:
    """Whether an LLM may personalize an agent of the project while it is generated."""
    agents = input_data.diagrams.get("AgentDiagram", [])
    return bool(agents) and any(map(_personalizes_with_ai, [*default_configs, *(agent.config for agent in agents)]))


def _personalizes_with_ai(config) -> bool:
    """Whether ``config`` or one of the variants in it (``languages``, ``configurations``, ``variations``, ...)
    asks an LLM to rewrite the agent."""
    if isinstance(config, list):
        return any(map(_personalizes_with_ai, config))
    if not isinstance(config, dict):
        return False
    languages = config.get("languages")
    return (bool(isinstance(languages, dict) and languages.get("target")) or personalization_uses_llm(config)
            or any(map(_personalizes_with_ai, config.values())))


def _web_app_may_ask_ai(input_data: ProjectInput) -> bool:
    """Whether generating the web app may wait for an LLM (its agents) or a voice (read-aloud texts)."""
    config = input_data.settings.get("config")
    config = config if isinstance(config, dict) else {}
    # Without the versions of the screens: they are large and hold no setting of an agent.
    settings = {key: value for key, value in config.items() if key != "webAppVersions"}
    if _agents_may_ask_ai(input_data, settings):
        return True
    if config.get("readAloudAudio") is False:
        return False
    gui_diagram = input_data.get_active_diagram("GUINoCodeDiagram")
    screens = json.dumps([gui_diagram and gui_diagram.model, config.get("webAppVersions")])
    return any(f'"data-besser-read-aloud": {on}' in screens for on in ("true", '"true"'))


async def generate_from_project(input_data: ProjectInput) -> Generation:
    """Generate from a project: generators that need several diagrams (Web App,
    Docker Compose, the backend) or a non-class diagram, else the active diagram."""
    generator_type = input_data.settings.get("generator") if input_data.settings else None

    if not generator_type:
        raise ValidationError("Generator type is required in project settings")

    # Validate generator
    if not is_generator_supported(generator_type):
        raise ValidationError(
            f"Unsupported generator type: {generator_type}. Supported types: {list(SUPPORTED_GENERATORS.keys())}"
        )

    generator_info = get_generator_info(generator_type)

    # Get configuration from project settings
    config = input_data.settings.get("config", {}) if input_data.settings else {}

    # Handle Web App generator (requires both ClassDiagram and GUINoCodeDiagram)
    if generator_type == "web_app":
        return await _handle_web_app_project_generation(input_data, generator_info, config)

    # Deployment-diagram generators run at project scope so the AgentDiagrams
    # (and the BPMN diagram that wires them) are available for baking agents.
    if generator_info.required_diagram_type == DEPLOYMENT_DIAGRAM_TYPE:
        return await _handle_deployment_project_generation(
            input_data, generator_info, generator_type,
        )

    # The backend runs methods implemented by a neural network, so it needs the
    # project's NNDiagrams next to its ClassDiagram.
    if generator_type == "backend":
        return await _handle_backend_project_generation(input_data, config)

    # Handle generators that consume a non-class diagram (Qiskit → quantum,
    # PyTorch/TensorFlow → neural network). The required diagram type comes
    # from the registry, so this branch covers every such generator without
    # name-literal switches.
    required_diagram_type = generator_info.required_diagram_type
    if required_diagram_type:
        diagram = input_data.get_active_diagram(required_diagram_type)
        if not diagram:
            raise ValidationError(
                f"{required_diagram_type} is required for "
                f"'{generator_type}' generator"
            )
        diagram_input = DiagramInput(
            id=diagram.id,
            title=diagram.title,
            model=diagram.model,
            lastUpdate=diagram.lastUpdate,
            generator=generator_type,
            config=config,
            configYaml=diagram.configYaml,
            referenceDiagramData=getattr(diagram, "referenceDiagramData", None),
        )
        return await generate_from_diagram(diagram_input)

    # For other generators, use the current diagram
    current_diagram = input_data.get_active_diagram(input_data.currentDiagramType)
    if not current_diagram:
        raise ValidationError(f"No diagram found for type: {input_data.currentDiagramType}")

    # Convert to DiagramInput and use existing logic
    diagram_input = DiagramInput(
        id=current_diagram.id,
        title=current_diagram.title,
        model=current_diagram.model,
        lastUpdate=current_diagram.lastUpdate,
        generator=generator_type,
        config=config,
        configYaml=current_diagram.configYaml,
        referenceDiagramData=current_diagram.referenceDiagramData
    )

    return await generate_from_diagram(diagram_input)


async def generate_from_diagram(input_data: DiagramInput) -> Generation:
    """Generate from one diagram with the generator ``input_data.generator`` names."""
    json_data = input_data.model_dump()
    generator_type = input_data.generator

    # Validate generator type
    if not is_generator_supported(generator_type):
        raise ValidationError(
            f"Invalid generator type: {generator_type}. Supported types: {list(SUPPORTED_GENERATORS.keys())}"
        )

    generator_info = get_generator_info(generator_type)

    missing = generator_info.needs_beyond_one_diagram
    if missing:
        raise ValidationError(
            f"The '{generator_type}' generator cannot run on a single "
            f"{_get_diagram_type(json_data) or 'diagram'}: it needs {missing}."
        )

    # Handle agent generators (different diagram type). The agent helpers convert the
    # diagram themselves, once per variant, so the read records the diagram alone.
    if generator_info.category == "ai_agent":
        return await _handle_agent_generation(input_data, json_data)

    return await _handle_single_diagram_generation(input_data, json_data, generator_info)


@_in_generation_slot(unless=lambda input_data: _personalizes_with_ai(input_data.config))
async def _handle_agent_generation(input_data: DiagramInput, json_data: dict) -> Generation:
    output = await generate_agent_output(json_data)
    return Generation(output, (DiagramRead(input_data.id, input_data.title, Agent.__name__),))


@_in_generation_slot()
async def _handle_single_diagram_generation(input_data: DiagramInput, json_data: dict, generator_info) -> Generation:
    """Generate from one diagram, converted by the category of its generator (agents excepted)."""
    generator_type = input_data.generator
    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        # Handle quantum generators
        if generator_info.category == "quantum":
            return await _generate_qiskit(json_data, input_data.config, temp_dir)

        # Handle neural network generators
        if generator_info.category == "neural_network":
            return await _generate_nn(json_data, generator_type, input_data.config, temp_dir)

        # Handle BPMN generators (reads BPMNDiagram via process_bpmn_diagram)
        if generator_info.category == "business_process":
            return await _generate_bpmn(json_data, generator_type, temp_dir)

        if generator_info.category == "object_model":
            diagram_type = _get_diagram_type(json_data)
            if diagram_type == "UserDiagram":
                return await _handle_user_diagram_generation(
                    json_data,
                    generator_type,
                    generator_info,
                    input_data.config,
                    temp_dir,
                )

            return await _handle_object_diagram_generation(
                json_data,
                generator_type,
                generator_info,
                input_data.config,
                temp_dir,
            )

        if generator_info.required_diagram_type == DEPLOYMENT_DIAGRAM_TYPE:
            return await _handle_deployment_diagram_generation(
                json_data, generator_type, generator_info, temp_dir,
            )

        # Handle class diagram based generators
        return await _handle_class_diagram_generation(
            json_data, generator_type, generator_info, input_data.config, temp_dir
        )


@_in_generation_slot()
async def _handle_backend_project_generation(input_data: ProjectInput, config: dict) -> Generation:
    """Generate the FastAPI backend from the project's active ClassDiagram, with
    NN-implemented methods linked to the project's NNDiagrams."""
    class_diagram = input_data.get_active_diagram("ClassDiagram")
    if not class_diagram:
        raise ValidationError("ClassDiagram is required for Backend generator")

    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        buml_model = await asyncio.to_thread(lambda: process_class_diagram(class_diagram.model_dump()))
        networks = _link_networks(buml_model, input_data)
        output = await _generate_backend(buml_model, config, temp_dir)
        return Generation(output, (DiagramRead.of(class_diagram.id, class_diagram.title, buml_model), *networks))


def _link_networks(domain_model, input_data: ProjectInput) -> Tuple[DiagramRead, ...]:
    """Link the methods of ``domain_model`` implemented by a network to the project's NNDiagrams
    (``link_method_neural_networks``), and return the reads of the diagrams linked."""
    nn_diagrams = input_data.diagrams.get("NNDiagram", [])
    networks: dict = {}
    link_method_neural_networks(domain_model, nn_diagrams, networks)
    by_id = {d.id: d for d in nn_diagrams if d.id}
    return tuple(DiagramRead.of(key, by_id[key].title, network)
                 for key, network in networks.items() if key in by_id)


@_in_generation_slot(unless=_web_app_may_ask_ai)
async def _handle_web_app_project_generation(input_data: ProjectInput, generator_info, config: dict) -> Generation:
    """Handle Web App generation from a complete project with both ClassDiagram and GUINoCodeDiagram.
    Optionally includes AgentDiagram if agent components are present in the GUI."""
    # Extract active GUINoCodeDiagram first — it drives which other diagrams are used
    gui_diagram = input_data.get_active_diagram("GUINoCodeDiagram")
    if not gui_diagram:
        raise ValidationError("GUINoCodeDiagram is required for Web App generator")

    # Use the GUI diagram's per-diagram references to find the correct ClassDiagram
    class_diagram = input_data.get_referenced_diagram(gui_diagram, "ClassDiagram")
    if not class_diagram:
        raise ValidationError("ClassDiagram is required for Web App generator")

    # Personalization versions (optional). When present, the frontend has
    # pre-assembled one COMPLETE GUI model per version (base + each user
    # profile), each already resolved page-by-page. When absent, we generate a
    # single app from the GUI diagram's own model (unchanged behavior).
    web_app_versions = config.get("webAppVersions") if isinstance(config, dict) else None
    # Read-aloud audio is synthesized while generating, on the key sent with the
    # request (else the server's). ``readAloudAudio: false`` is the user's answer
    # to "generate without audio?" after the first attempt could not produce it.
    read_aloud_audio = not (isinstance(config, dict) and config.get("readAloudAudio") is False)
    audio_api_key = _resolve_openai_api_key(config=config) if isinstance(config, dict) else None
    tests = _tests_option(config)
    accounts = _accounts_option(config)
    # One audio cap for the whole request: every page of every version.
    read_aloud_budget = ReadAloudBudget()
    if web_app_versions:
        version_specs = [
            (str(v.get("slug") or f"version-{i + 1}"), v.get("guiModel"))
            for i, v in enumerate(web_app_versions)
        ]
    else:
        version_specs = [(None, gui_diagram.model)]

    multi = len(version_specs) > 1
    generator_class = generator_info.generator_class
    generators = []
    reads: dict = {}  # diagram id (or a placeholder) -> its read, the last version's

    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as temp_dir:
        for slug, gui_json in version_specs:
            # Re-derive the class BUML per version so the generator can't leak
            # mutations from one version into the next.
            buml_model = await asyncio.to_thread(lambda: process_class_diagram(class_diagram.model_dump()))
            networks = _link_networks(buml_model, input_data)
            # Off the event loop too: a GUI with many pages takes seconds.
            gui_model = await asyncio.to_thread(process_gui_diagram, gui_json, class_diagram.model, buml_model)
            for read in (DiagramRead.of(class_diagram.id, class_diagram.title, buml_model),
                         DiagramRead.of(gui_diagram.id, gui_diagram.title, gui_model), *networks):
                reads[read.diagram_id or f"#{len(reads)}"] = read

            # Collect every AgentDiagram in the project if this version's GUI uses
            # agent components. The frontend dropdown enumerates all agents, so the
            # generator must satisfy any binding — we don't filter to the active
            # reference here.
            agent_models = []
            agent_configs = {}
            agent_config_yamls: dict = {}
            if has_agent_components(gui_model):
                project_agent_config = config.get('agentConfig') if isinstance(config, dict) else None
                default_cfg = project_agent_config or config
                agent_diagram_ids: dict = {}
                agent_models, agent_configs, agent_config_yamls = collect_agents_from_diagrams(
                    input_data.diagrams.get("AgentDiagram", []),
                    default_config=default_cfg,
                    diagram_ids=agent_diagram_ids,
                )
                # Each agent's read holds its model, so its traced elements are placed under its diagram.
                titles = {diagram.id: diagram.title for diagram in input_data.diagrams.get("AgentDiagram", [])}
                for agent_model in agent_models:
                    agent_diagram_id = agent_diagram_ids.get(agent_model.name)
                    reads[agent_diagram_id or f"#{len(reads)}"] = DiagramRead.of(
                        agent_diagram_id, titles.get(agent_diagram_id), agent_model)
                for agent_diagram in input_data.diagrams.get("AgentDiagram", []):
                    reads.setdefault(agent_diagram.id or f"#{len(reads)}",
                                     DiagramRead(agent_diagram.id, agent_diagram.title, Agent.__name__))
                for name, cfg in agent_configs.items():
                    logger.debug("[WebApp agent] resolved config for %s: %s",
                                 name,
                                 json.dumps(sanitize_config(cfg), indent=2, default=str) if cfg else 'None')
                require_agent_when_gui_needs_one(agent_models, input_data.diagrams.get("AgentDiagram", []))
                if not agent_models:
                    logger.warning(
                        "GUI contains agent components but no AgentDiagram was found. "
                        "Agent components will not be functional."
                    )

            # Single version → generate at the zip root (current layout).
            # Multiple versions → one profile-named subfolder each.
            out_dir = temp_dir
            if multi:
                out_dir = _safe_path(temp_dir, os.path.basename(slug))
                os.makedirs(out_dir, exist_ok=True)

            generators.append(await _run_web_app_generator(
                buml_model, gui_model, generator_class, out_dir,
                agent_models=agent_models, agent_configs=agent_configs,
                agent_config_yamls=agent_config_yamls, app_name=input_data.name,
                read_aloud_audio=read_aloud_audio, openai_api_key=audio_api_key,
                read_aloud_budget=read_aloud_budget, tests=tests, accounts=accounts,
            ))

        options = {"versions": ", ".join(slug for slug, _ in version_specs)} if multi else {}
        if tests:
            options["tests"] = True
        if accounts:
            options["accounts"] = True
        output = await zip_output(temp_dir, "web_app", options or None, generators=generators)
        return Generation(output, tuple(reads.values()))


@_in_generation_slot(unless=_agents_may_ask_ai)
async def _handle_deployment_project_generation(
    input_data: ProjectInput, generator_info, generator_type: str
) -> Generation:
    """Generate Docker Compose output with the project's AgentDiagrams in scope.

    Resolves ``Artifact.agent_model_ref`` values against AgentDiagram ids, so each
    linked local artifact receives a baked BAF build context, and binds the
    project's BPMN diagrams onto those agents (governed merges, entry role; see
    ``services.governance.swarm_bindings``). Returns a ZIP with
    ``docker-compose.yml`` and the agent build contexts.
    """
    deployment_diagram = input_data.get_active_diagram(DEPLOYMENT_DIAGRAM_TYPE)
    if not deployment_diagram:
        raise ValidationError("DeploymentDiagram is required for the Docker Compose generator")

    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        deployment_model = _process_deployment_payload(deployment_diagram.model_dump())
        reads = [DiagramRead.of(deployment_diagram.id, deployment_diagram.title, deployment_model)]

        # AgentDiagram id -> BUML Agent. Keyed by diagram id (the value of
        # Artifact.agent_model_ref), not by agent name: agent names may repeat.
        agent_models_by_id: dict = {}
        agent_configs_by_id: dict = {}
        agent_config_yamls_by_id: dict = {}
        stateless_titles: dict = {}  # agent diagram id -> title, for the agents skipped below
        for entry in input_data.diagrams.get("AgentDiagram", []):
            entry_dict = entry.model_dump()
            model = entry_dict.get("model")
            if agent_diagram_without_states(model):
                # One agent still being drawn must not block Docker Compose for the project.
                logger.warning("Skipping agent diagram '%s': it has no states.", entry_dict.get("title") or "Agent")
                if entry_dict.get("id"):
                    stateless_titles[entry_dict["id"]] = entry_dict.get("title")
                continue
            if not entry_dict.get("id") or not (isinstance(model, dict) and model.get("nodes")):
                continue
            agent_config = entry_dict.get("config")
            if isinstance(agent_config, dict) and isinstance(agent_config.get("personalizationMapping"), list):
                normalize_personalization_mapping(agent_config, entry_dict, _generate_user_profile_document)
            # Every agent diagram of the project is read: one this deployment does not run
            # must not block it over a transition BAF would refuse (logged instead).
            agent_model = process_agent_diagram(entry_dict, warnings=[])
            # The diagram's a2a:in / a2a:out tags become agent._a2a, which the
            # generator prefers over the to_/from_ state-name convention.
            annotate_agent_with_a2a(agent_model, entry_dict)
            agent_models_by_id[entry_dict["id"]] = agent_model
            reads.append(DiagramRead.of(entry_dict["id"], entry_dict.get("title"), agent_model))
            agent_configs_by_id[entry_dict["id"]] = agent_config
            agent_config_yamls_by_id[entry_dict["id"]] = entry_dict.get("configYaml")

        for bpmn_diagram in input_data.diagrams.get("BPMN", []):
            bpmn_model = process_bpmn_diagram(bpmn_diagram.model_dump())
            reads.append(DiagramRead.of(bpmn_diagram.id, bpmn_diagram.title, bpmn_model))
            attach_governance_to_agents(bpmn_model, agent_models_by_id)
            attach_entry_role_to_agents(bpmn_model, agent_models_by_id)

        # An agent skipped above is only harmless while no artifact runs it: its build
        # folder would never be written, so say why instead of "no Agent diagram found".
        for artifact in deployment_model.all_artifacts():
            if artifact.agent_model_ref in stateless_titles:
                raise ValidationError(agent_without_states_message(stateless_titles[artifact.agent_model_ref]))

        generator_instance = generator_info.generator_class(
            deployment_model, output_dir=temp_dir,
            agent_models_by_id=agent_models_by_id,
            agent_configs_by_id=agent_configs_by_id,
            agent_config_yamls_by_id=agent_config_yamls_by_id,
        )
        await asyncio.to_thread(generator_instance.generate)
        output = await zip_output(temp_dir, generator_type, generators=[generator_instance])
        return Generation(output, tuple(reads))


def _process_deployment_payload(json_data: dict):
    """``process_deployment_diagram``, with a malformed payload reported as ``ConversionError``."""
    try:
        return process_deployment_diagram(json_data)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ConversionError(f"Malformed Deployment diagram payload: {exc}") from exc


async def _handle_class_diagram_generation(
    json_data: dict,
    generator_type: str,
    generator_info,
    config: dict,
    temp_dir: str
) -> Generation:
    """Handle class diagram based generation."""
    # Process the class diagram JSON data
    buml_model = await asyncio.to_thread(process_class_diagram, json_data)
    logger.info("Generator type %s", generator_type)
    read = _read_of(json_data, buml_model)

    builder = _CLASS_DIAGRAM_BUILDERS.get(generator_type)
    if builder:
        return Generation(await builder(buml_model, config, temp_dir), (read,))

    return await _generate_standard(buml_model, generator_type, generator_info, temp_dir, read)


def _read_of(json_data: dict, model) -> DiagramRead:
    """The read of the one diagram of a ``/generate-output`` request, converted to ``model``."""
    return DiagramRead.of(json_data.get("id"), json_data.get("title"), model)


async def _handle_object_diagram_generation(
    json_data: dict,
    generator_type: str,
    generator_info,
    config: dict,
    temp_dir: str,
) -> Generation:
    """Handle generators that operate on object diagrams."""
    reference_payload = _extract_reference_class_diagram(json_data)
    if not reference_payload:
        raise ValidationError("Object diagram generation requires reference class diagram data.")

    domain_model = await asyncio.to_thread(process_class_diagram, reference_payload)
    object_model = process_object_diagram(json_data, domain_model)

    generator_instance = await _run_generator(generator_type, {"object": object_model}, temp_dir)

    return Generation(file_output(temp_dir, generator_type, [generator_instance]), (_read_of(json_data, object_model),))


async def _handle_user_diagram_generation(
    json_data: dict,
    generator_type: str,
    generator_info,
    config: dict,
    temp_dir: str,
) -> Generation:
    """Handle user diagram generation using the preset user reference domain."""
    try:
        object_model = process_object_diagram(_reinject_hidden_containers(json_data), user_reference_domain_model)
    except Exception as conversion_error:
        logger.exception("Failed to convert user diagram to BUML")
        raise ValidationError(
            "Failed to convert user diagram to BUML. Please check the diagram data."
        ) from conversion_error

    await _run_generator(generator_type, {"object": object_model}, temp_dir)

    # The output is rewritten after the generator ran, so what the generator recorded no longer
    # holds: the download keeps file-level links only.
    written = _normalize_user_model_output(
        object_model, temp_dir, _user_criteria_comparators(json_data), _extract_user_profile_names(json_data),
        _extract_profile_personalization_rules(json_data),
    )
    if len(written) > 1:
        output = GeneratedOutput(zip_directory(temp_dir), "user_object_models.zip", is_zip=True)
    else:
        output = file_output(temp_dir, generator_type)
    return Generation(output, (_read_of(json_data, object_model),))


def _extract_reference_class_diagram(json_data: dict):
    reference_data = json_data.get("referenceDiagramData")
    if not reference_data:
        reference_data = json_data.get("model", {}).get("referenceDiagramData")

    if not reference_data:
        return None

    if isinstance(reference_data, dict) and isinstance(reference_data.get("model"), dict):
        model_payload = reference_data["model"]
        title = reference_data.get("title") or reference_data["model"].get("title")
    else:
        model_payload = reference_data
        title = reference_data.get("title")

    # The reference diagram arrives in the v4 wire shape (``{nodes, edges}``)
    # — the same gate validation_router applies before calling
    # ``process_class_diagram``.
    if not isinstance(model_payload, dict) or "nodes" not in model_payload:
        return None

    return {
        "title": title or "ReferenceClassDiagram",
        "model": model_payload,
    }


def _get_diagram_type(json_data: dict) -> Optional[str]:
    """Safely extract the diagram type label from the payload."""
    explicit_type = json_data.get("diagramType")
    if isinstance(explicit_type, str):
        return explicit_type

    model_section = json_data.get("model")
    if isinstance(model_section, dict):
        model_type = model_section.get("type")
        if isinstance(model_type, str):
            return model_type

    return None


async def _run_generator(
    generator_type: str, models: Mapping[str, Any], output_dir: str, options: Optional[dict] = None,
) -> GeneratorInterface:
    """Build the generator with ``build_generator`` and run it on a worker thread, off the event loop.

    Returns the generator, whose ``traced_files`` the download packages. A
    generator anchors its filesystem effects on ``output_dir`` (its
    subprocesses run with an explicit cwd), so it never touches the
    process-wide working directory.
    """
    def build_and_generate() -> GeneratorInterface:
        generator = build_generator(generator_type, models, output_dir, options)
        generator.generate()
        return generator

    return await asyncio.to_thread(build_and_generate)


def _switch(config: Optional[dict], name: str) -> bool:
    """A true-or-false option of the request config; off when the request does not name it."""
    value = config.get(name, False) if isinstance(config, dict) else False
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be true or false")
    return value


def _tests_option(config: Optional[dict]) -> bool:
    """The request config's ``tests``: also write the backend's API tests."""
    return _switch(config, "tests")


def _accounts_option(config: Optional[dict]) -> bool:
    """The request config's ``accounts``: people sign in (the editor's project setting of that name)."""
    return _switch(config, "accounts")


async def _generate_backend(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate the FastAPI backend."""
    options = {name: True for name in ("tests", "accounts") if _switch(config, name)} or None
    generator_instance = await _run_generator("backend", {"domain": buml_model}, temp_dir, options)
    return await zip_output(temp_dir, "backend", options, generators=[generator_instance])


async def _generate_django(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate Django project."""
    project_name = config.get("project_name", DEFAULT_DJANGO_PROJECT_NAME) if config else DEFAULT_DJANGO_PROJECT_NAME
    app_name = config.get("app_name", DEFAULT_DJANGO_APP_NAME) if config else DEFAULT_DJANGO_APP_NAME
    containerization = config.get("containerization", False) if config else False

    # Sanitize project_name to prevent path traversal
    project_name = os.path.basename(project_name)
    if not project_name:
        project_name = DEFAULT_DJANGO_PROJECT_NAME

    project_dir = _safe_path(temp_dir, project_name)

    # Clean up any existing project directory
    if os.path.exists(project_dir):
        shutil.rmtree(project_dir)

    os.makedirs(temp_dir, exist_ok=True)

    generator_instance = await _run_generator("django", {"domain": buml_model}, temp_dir, {
        "project_name": project_name, "app_name": app_name, "containerization": containerization,
    })

    # Validate generation
    if not os.path.exists(project_dir) or not os.listdir(project_dir):
        raise ValueError("Django project generation failed: Output directory is empty")

    return await zip_output(project_dir, "django", {
        "project_name": project_name, "app_name": app_name, "containerization": containerization,
    }, generators=[generator_instance])


async def _generate_spring(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate a Spring Boot project and return it as a ZIP."""
    config = config or {}
    project_name = config.get("project_name") or DEFAULT_SPRING_PROJECT_NAME
    app_name = config.get("app_name") or DEFAULT_SPRING_APP_NAME
    spring_boot_version = config.get("spring_boot_version") or DEFAULT_SPRING_BOOT_VERSION
    java_version = config.get("java_version") or DEFAULT_JAVA_VERSION
    package_name = config.get("package_name") or DEFAULT_SPRING_PACKAGE_NAME

    # Sanitize project_name to prevent path traversal
    project_name = os.path.basename(project_name)
    if not project_name:
        project_name = DEFAULT_SPRING_PROJECT_NAME

    project_dir = _safe_path(temp_dir, project_name)
    os.makedirs(project_dir, exist_ok=True)

    # An invalid package name is a user input error (GeneratorInputError), not a server fault.
    generator_instance = await _run_generator("spring", {"domain": buml_model}, project_dir, {
        "app_name": app_name, "spring_boot_version": spring_boot_version,
        "java_version": java_version, "package_name": package_name,
    })

    if not os.listdir(project_dir):
        raise ValueError("Spring Boot project generation failed: Output directory is empty")

    return await zip_output(project_dir, "spring", {
        "project_name": project_name, "app_name": app_name, "spring_boot_version": spring_boot_version,
        "java_version": java_version, "package_name": package_name,
    }, generators=[generator_instance])


async def _generate_sql(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate SQL files."""
    dialect = DEFAULT_SQL_DIALECT
    if config and "dialect" in config:
        dialect = config["dialect"]

    generator_instance = await _run_generator("sql", {"domain": buml_model}, temp_dir, {"sql_dialect": dialect})

    return file_output(temp_dir, "sql", [generator_instance])


_SUPABASE_USER_ROOT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


async def _generate_supabase(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate Supabase Postgres DDL."""
    user_root = DEFAULT_SUPABASE_USER_ROOT
    if config and "user_root" in config:
        raw = config["user_root"]
        if raw == "" or raw is None:
            # Empty / None means "skip auth integration entirely"
            user_root = None
        else:
            if not isinstance(raw, str) or not _SUPABASE_USER_ROOT_RE.match(raw):
                raise ValidationError(
                    "Invalid user_root: must be a class name matching "
                    "[A-Za-z_][A-Za-z0-9_]{0,62} (or empty to skip auth integration)."
                )
            user_root = raw

    generator_instance = await _run_generator("supabase", {"domain": buml_model}, temp_dir, {"user_root": user_root})

    return file_output(temp_dir, "supabase", [generator_instance])


async def _generate_sqlalchemy(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate SQLAlchemy files."""
    dbms = DEFAULT_DBMS
    # A null dbms is the default too, as it was when it went to generate(dbms=None).
    if config and config.get("dbms") is not None:
        dbms = config["dbms"]

    generator_instance = await _run_generator("sqlalchemy", {"domain": buml_model}, temp_dir, {"dbms": dbms})

    return file_output(temp_dir, "sqlalchemy", [generator_instance])


async def _generate_jsonschema(buml_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate JSON Schema files."""
    mode = DEFAULT_JSONSCHEMA_MODE
    if config and "mode" in config:
        mode = config["mode"]

    generator_instance = await _run_generator("jsonschema", {"domain": buml_model}, temp_dir, {"mode": mode})

    if mode == "smart_data":
        # For smart_data mode, we create a zip file with a specific name
        return await zip_output(
            temp_dir, "jsonschema", {"mode": mode}, file_name="smart_data_schemas.zip",
            generators=[generator_instance],
        )
    else:
        return file_output(temp_dir, "jsonschema", [generator_instance])


# Class-diagram generators that take options from the request config; every
# other one runs with its defaults in ``_generate_standard``.
# A builder returns the download, packaged with its generator's traces.
_CLASS_DIAGRAM_BUILDERS = {
    "backend": _generate_backend,
    "django": _generate_django,
    "spring": _generate_spring,
    "sql": _generate_sql,
    "supabase": _generate_supabase,
    "sqlalchemy": _generate_sqlalchemy,
    "jsonschema": _generate_jsonschema,
}


async def _handle_deployment_diagram_generation(
    json_data: dict,
    generator_type: str,
    generator_info,
    temp_dir: str,
) -> Generation:
    """Generate Docker Compose from a single UML DeploymentDiagram.

    Single-diagram generation has no project-level AgentDiagram resolver, so the
    ZIP holds ``docker-compose.yml`` only. Project generation uses
    ``_handle_deployment_project_generation`` to also bake linked agent contexts.
    """
    deployment_model = _process_deployment_payload(json_data)
    generator_instance = await _run_generator(generator_type, {"uml_deployment": deployment_model}, temp_dir)
    return Generation(await _package(temp_dir, generator_type, generator_info, generator_instance),
                      (_read_of(json_data, deployment_model),))


async def _generate_nn(json_data: dict, generator_type: str, config: dict, temp_dir: str) -> Generation:
    """Generate neural network code (PyTorch, TensorFlow or a forecaster)."""
    try:
        nn_model = process_nn_diagram(json_data)
    except (KeyError, TypeError, AttributeError) as exc:
        # Malformed NN payload (dangling element id, non-dict element,
        # non-string attribute value). Surface as a structured 400 via the
        # decorator instead of letting it leak as a 500.
        raise ConversionError(f"Malformed NN diagram payload: {exc}") from exc
    # ValueError from process_nn_diagram (missing mandatory attributes,
    # cycles, unresolved NNReferences, ...) is caught and mapped to 400 by
    # @handle_endpoint_errors — no explicit re-raise needed here.

    read = _read_of(json_data, nn_model)
    if generator_type == "forecaster":
        return Generation(await _generate_forecaster(nn_model, config, temp_dir), (read,))

    generation_type = config.get("generation_type", "subclassing") if config else "subclassing"
    options = {"generation_type": generation_type}
    if generator_type != "tensorflow":
        options["channel_last"] = config.get("channel_last", False) if config else False
    generator_instance = await _run_generator(generator_type, {"nn": nn_model}, temp_dir, options)

    download_filename = get_nn_filename(generator_type, generation_type)

    # Read the known-named file emitted by the generator. Scanning the
    # directory and picking "the first file" is fragile — if the generator
    # drops helpers alongside the main artifact we'd ship the wrong one.
    output_file_path = _safe_path(temp_dir, download_filename)
    if not os.path.isfile(output_file_path):
        raise GenerationError(
            f"{generator_type} generation failed: expected output "
            f"{download_filename!r} was not produced."
        )
    return Generation(single_file_output(temp_dir, download_filename, download_filename, [generator_instance]),
                      (read,))


async def _generate_forecaster(nn_model, config: dict, temp_dir: str) -> GeneratedOutput:
    """Generate a time-series forecaster from an NN model.

    ``config`` holds the ForecastConfig fields (window, horizon, season, log,
    difference, calendar, standardize, seed or seeds) plus ``channel_last``.
    Invalid settings, and a network the forecaster cannot take (its first layer
    must read the window, its last return the horizon), raise
    GeneratorInputError, which @handle_endpoint_errors maps to a 400 with the
    generator's message.
    """
    settings = dict(config or {})
    settings.pop("generation_type", None)  # sent with every NN generation; not a forecaster setting
    generator_instance = await _run_generator("forecaster", {"nn": nn_model}, temp_dir, settings)
    # one file, forecaster_<model name>.py, shipped under that name (keep_generated_filename)
    return file_output(temp_dir, "forecaster", [generator_instance])


async def _generate_bpmn(json_data: dict, generator_type: str, temp_dir: str) -> Generation:
    """Generate vendor-neutral BPMN 2.0 XML.

    Processes the BPMN diagram JSON via ``process_bpmn_diagram`` (re-wrapping
    malformed-payload exceptions as ``ConversionError`` so they surface as 400),
    then runs the BPMNGenerator and returns the emitted ``.bpmn`` file.
    """
    try:
        bpmn_model = process_bpmn_diagram(json_data)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ConversionError(f"Malformed BPMN diagram payload: {exc}") from exc

    generator_instance = await _run_generator(generator_type, {"bpmn": bpmn_model}, temp_dir)

    return Generation(file_output(temp_dir, generator_type, [generator_instance]), (_read_of(json_data, bpmn_model),))


async def _generate_qiskit(json_data: dict, config: dict, temp_dir: str) -> Generation:
    """Generate Qiskit code."""
    # Validate that this is a quantum diagram (has 'cols' in model)
    model_data = json_data.get('model', {})
    if not isinstance(model_data, dict) or 'cols' not in model_data:
        # Check if this looks like a ClassDiagram or other diagram type
        diagram_type = model_data.get('type', 'unknown') if isinstance(model_data, dict) else 'unknown'
        raise ValidationError(
            f"Invalid diagram type for Qiskit generator. Expected QuantumCircuitDiagram "
            f"but received '{diagram_type}'. Please use the 'generate-output-from-project' "
            f"endpoint or select the Quantum Circuit diagram."
        )

    quantum_model = process_quantum_diagram(json_data)

    # Extract Qiskit config
    backend_type = config.get('backend', DEFAULT_QISKIT_BACKEND) if config else DEFAULT_QISKIT_BACKEND
    shots = config.get('shots', DEFAULT_QISKIT_SHOTS) if config else DEFAULT_QISKIT_SHOTS
    provider = config.get('provider', DEFAULT_QISKIT_PROVIDER) if config else DEFAULT_QISKIT_PROVIDER
    if provider == "quobly" and backend_type == "ibm_quantum":
        raise ValidationError("Quobly runs the circuit on its emulator only: choose a simulator backend.")

    generator_instance = await _run_generator("qiskit", {"quantum": quantum_model}, temp_dir, {
        "backend_type": backend_type, "shots": shots, "provider": provider,
    })

    return Generation(file_output(temp_dir, "qiskit", [generator_instance]), (_read_of(json_data, quantum_model),))


async def _run_web_app_generator(buml_model, gui_model, generator_class, out_dir: str,
                                 agent_models=None, agent_configs=None, agent_config_yamls=None,
                                 app_name=None, read_aloud_audio=True, openai_api_key=None,
                                 read_aloud_budget=None, tests=False, accounts=False):
    """Run the web app generator into ``out_dir`` WITHOUT zipping, and return it (its traces).

    Each personalization version is generated into its own subdirectory
    before a single zip is built. ``agent_models`` is a list; each is emitted
    under ``agents/<slug>/`` in the generated output.
    """
    generator_instance = generator_class(
        buml_model, gui_model, output_dir=out_dir,
        agent_models=agent_models, agent_configs=agent_configs,
        agent_config_yamls=agent_config_yamls, app_name=app_name,
        read_aloud_audio=read_aloud_audio, openai_api_key=openai_api_key,
        read_aloud_budget=read_aloud_budget, tests=tests, accounts=accounts,
    )
    try:
        await asyncio.to_thread(generator_instance.generate)
    except ReadAloudAudioError as error:
        if isinstance(error.__cause__, GitHubSessionExpired):
            raise error.__cause__  # 401: the editor marks the sign-in as expired
        # 409: the request is fine but audio cannot be made; the editor asks whether
        # to generate again without audio (``readAloudAudio: false``).
        raise HTTPException(status_code=READ_ALOUD_AUDIO_STATUS, detail=str(error)) from error
    return generator_instance


async def _generate_standard(buml_model, generator_type: str, generator_info,
                             temp_dir: str, read: DiagramRead) -> Generation:
    """Generate from a class diagram with the generator's default options."""
    generator_instance = await _run_generator(generator_type, {"domain": buml_model}, temp_dir)
    return Generation(await _package(temp_dir, generator_type, generator_info, generator_instance), (read,))


async def _package(temp_dir: str, generator_type: str, generator_info, generator_instance) -> GeneratedOutput:
    """The ZIP or single-file download of what ``generator_instance`` wrote to ``temp_dir``, per its registry entry."""
    if generator_info.output_type == "zip":
        return await zip_output(temp_dir, generator_type, generators=[generator_instance])
    return file_output(temp_dir, generator_type, [generator_instance])
