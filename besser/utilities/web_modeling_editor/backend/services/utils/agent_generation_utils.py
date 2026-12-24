"""Utility helpers for building agent configuration bundles."""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import tempfile
import zipfile

logger = logging.getLogger(__name__)
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fastapi import HTTPException

from besser.generators.agents.baf_generator import GenerationMode
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.web_modeling_editor.backend.config import get_generator_info
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    AGENT_TEMP_DIR_PREFIX,
    OUTPUT_DIR_NAME,
)
from besser.utilities.web_modeling_editor.backend.services.converters import (
    annotate_agent_with_a2a,
    process_agent_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
    ensure_not_legacy_payload,
)
AgentZipGenerator = Callable[[Any, Optional[Dict[str, Any]]], Tuple[io.BytesIO, str]]


def _agent_with_peers(agent_diagram: dict) -> Any:
    """The agent of a diagram with the other agents it talks to, which the converter alone leaves out."""
    return annotate_agent_with_a2a(process_agent_diagram(agent_diagram), agent_diagram)


def extract_openai_api_key(config: Any) -> Optional[str]:
    if not isinstance(config, dict):
        return None

    for candidate_key in ("openai_api_key", "openaiApiKey", "OPENAI_API_KEY", "apiKey"):
        candidate_value = config.get(candidate_key)
        if isinstance(candidate_value, str) and candidate_value.strip():
            return candidate_value.strip()

    system_section = config.get("system")
    if isinstance(system_section, dict):
        for candidate_key in ("openai_api_key", "openaiApiKey", "OPENAI_API_KEY", "apiKey"):
            candidate_value = system_section.get(candidate_key)
            if isinstance(candidate_value, str) and candidate_value.strip():
                return candidate_value.strip()

    return None


def slugify_name(value: Optional[str], fallback: str) -> str:
    """Sanitize folder names while keeping them human readable."""
    name = (value or fallback or "").strip()
    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    safe_name = re.sub(r"_+", "_", safe_name).strip("_ ")
    return safe_name or fallback


def append_zip_contents(
    target_zip: zipfile.ZipFile,
    source_buffer: io.BytesIO,
    prefix: Optional[str] = None,
) -> None:
    """Append contents of an in-memory zip archive into another archive."""
    source_buffer.seek(0)
    with zipfile.ZipFile(source_buffer, "r") as source_zip:
        for info in source_zip.infolist():
            arcname = info.filename
            if prefix:
                arcname = f"{prefix}/{arcname}" if arcname else prefix
            if info.is_dir():
                if not arcname.endswith('/'):
                    arcname += '/'
                target_zip.writestr(arcname, b"")
                continue
            target_zip.writestr(arcname, source_zip.read(info.filename))


def build_configurations_package(
    agent_model: Any,
    configurations: List[Dict[str, Any]],
    generate_agent_zip_fn: AgentZipGenerator,
    config_yaml: Optional[str] = None,
) -> io.BytesIO:
    """Create a zip containing the base agent plus variants for each configuration."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as combined_zip:
        base_buffer, _ = generate_agent_zip_fn(agent_model, None, config_yaml=config_yaml)
        append_zip_contents(combined_zip, base_buffer)

        used_prefixes: Set[str] = set()
        for index, entry in enumerate(configurations):
            configuration_payload = entry.get("configuration")
            if not isinstance(configuration_payload, dict):
                continue

            sanitized_payload = dict(configuration_payload)
            sanitized_payload.pop("configurations", None)

            fallback_name = f"configuration_{index + 1}"
            folder_name = slugify_name(entry.get("name"), fallback_name)
            unique_name = folder_name
            suffix = 1
            while unique_name in used_prefixes:
                unique_name = f"{folder_name}_{suffix}"
                suffix += 1
            used_prefixes.add(unique_name)

            config_buffer, _ = generate_agent_zip_fn(agent_model, sanitized_payload, config_yaml=config_yaml)
            append_zip_contents(combined_zip, config_buffer, prefix=unique_name)

    zip_buffer.seek(0)
    return zip_buffer


def normalize_personalization_mapping(
    config: dict,
    json_data: dict,
    profile_generator_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> None:
    """Validate and normalize personalizationMapping entries in-place.

    Args:
        config: The configuration dict containing ``personalizationMapping``.
        json_data: The full diagram payload (mutated with the updated config).
        profile_generator_fn: Callback that converts a raw user-profile payload
            into a simplified profile document.
    """
    normalized_mappings: List[Dict[str, Any]] = []
    for index, entry in enumerate(config.get('personalizationMapping') or []):
        if not isinstance(entry, dict):
            raise HTTPException(
                status_code=400,
                detail=f"personalizationMapping entry at index {index} must be an object",
            )

        user_profile_payload = entry.get('user_profile')
        if user_profile_payload is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "personalizationMapping entry "
                    f"at index {index} is missing 'user_profile'"
                ),
            )

        ensure_not_legacy_payload(
            user_profile_payload, "UserDiagram", f"personalizationMapping[{index}].user_profile",
        )
        agent_model_json = entry.get('agent_model')
        ensure_not_legacy_payload(
            agent_model_json, "AgentDiagram", f"personalizationMapping[{index}].agent_model",
        )

        simplified_profile = profile_generator_fn(user_profile_payload)

        agent_model_buml = None
        if isinstance(agent_model_json, dict):
            mapping_payload = dict(json_data)
            mapping_payload['model'] = deepcopy(agent_model_json)
            try:
                agent_model_buml = process_agent_diagram(mapping_payload)
            except Exception as conversion_error:
                logger.exception("Failed to convert personalizationMapping agent_model at index %d", index)
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Failed to convert personalizationMapping agent_model at index {index}. "
                        "Please check the agent model data."
                    ),
                ) from conversion_error

        normalized_entry = dict(entry)
        normalized_entry['user_profile'] = simplified_profile
        if agent_model_buml is not None:
            normalized_entry['agent_model'] = agent_model_buml
        normalized_mappings.append(normalized_entry)

    config['personalizationMapping'] = normalized_mappings
    json_data['config'] = config


# A target language becomes a file name (``agent_model_<lang>.py``) and a ZIP
# folder (``<lang>/...``), so it must be a plain language name or code: the
# editor sends names such as ``french`` or ``luxembourgish``; codes such as
# ``fr``, ``pt-BR`` or ``zh_Hant`` are accepted too. No separators, dots or
# ``..``, which would let a request write outside its temp directory or plant
# ``../`` entries in the archive (zip slip).
_LANGUAGE_CODE_RE = re.compile(r'^[A-Za-z]{2,32}(?:[-_][A-Za-z0-9]{1,8}){0,4}$')

# Folder of the language-less variant; a target with this name would overwrite it.
_DEFAULT_VARIANT = 'default'


def _validated_target_languages(target_langs: Any) -> List[str]:
    """Return *target_langs* if every entry is a safe, unique language name or code.

    Raises:
        HTTPException: 400 naming the offending value otherwise.
    """
    if target_langs is None:
        return []
    if not isinstance(target_langs, list):
        raise HTTPException(
            status_code=400,
            detail="languages.target must be a list of language names or codes",
        )
    seen: Set[str] = set()
    for lang in target_langs:
        if not isinstance(lang, str) or not _LANGUAGE_CODE_RE.fullmatch(lang):
            shown = repr(lang)[:60]
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid target language {shown}: use a language name or code "
                    "made of letters, optionally with '-' or '_' subtags (e.g. 'french', 'fr', 'pt-BR')"
                ),
            )
        folded = lang.lower()
        if folded == _DEFAULT_VARIANT:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid target language {lang!r}: the name is reserved for the default agent",
            )
        if folded in seen:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate target language {lang!r}",
            )
        seen.add(folded)
    return target_langs


async def handle_multi_language_generation(
    json_data: dict,
    config: dict,
    languages: dict,
    generate_agent_files_fn: Callable,
    output_dir: str = OUTPUT_DIR_NAME,
) -> Tuple[io.BytesIO, str]:
    """Generate a ZIP with one agent variant per target language.

    The archive holds a ``default`` variant (the original model, without the
    ``languages`` config entry) plus one folder per target language. Each
    variant is generated into its own sub-directory of a single per-request
    temp directory, so concurrent requests never share files and nothing is
    written to the process working directory.

    Args:
        json_data: The agent diagram payload.
        config: The request's agent configuration.
        languages: ``{"source": ..., "target": [...]}`` mapping.
        generate_agent_files_fn: Unused; kept for signature compatibility with
            the other ``handle_*`` helpers.
        output_dir: Name of the generator output folder created inside each
            variant's own temp sub-directory (never relative to the CWD).

    Returns:
        ``(zip_buffer, filename)`` tuple ready to be wrapped in a response.
    """
    source_lang = languages.get('source')
    target_langs = _validated_target_languages(languages.get('target'))
    config_yaml = json_data.get('configYaml')

    # Each variant keeps its own (agent_model, lang, config) so the generator
    # and the OpenAI-key lookup use that variant's configuration.
    variants: List[Tuple[Any, str, Dict[str, Any]]] = []

    # Default agent (no language)
    default_config: Dict[str, Any] = (
        {k: v for k, v in config.items() if k != 'languages'}
        if isinstance(config, dict) else {}
    )
    default_json_data = {**json_data}
    if 'config' in default_json_data and isinstance(default_json_data['config'], dict):
        default_json_data['config'] = {
            k: v for k, v in default_json_data['config'].items() if k != 'languages'
        }
    variants.append((_agent_with_peers(default_json_data), _DEFAULT_VARIANT, default_config))

    # Agents for each target language
    for lang in target_langs:
        lang_config = dict(config) if config else {}
        lang_config['language'] = lang
        if source_lang:
            lang_config['source_language'] = source_lang
        lang_json_data = dict(json_data)
        lang_json_data['config'] = lang_config
        variants.append((_agent_with_peers(lang_json_data), lang, lang_config))

    generator_class = get_generator_info("agent").generator_class

    zip_buffer = io.BytesIO()
    request_dir = tempfile.mkdtemp(prefix=AGENT_TEMP_DIR_PREFIX)
    try:
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for index, (agent_model, lang, variant_config) in enumerate(variants):
                variant_dir = os.path.join(request_dir, f"variant_{index}")
                os.makedirs(variant_dir)
                variant_output_dir = os.path.join(variant_dir, output_dir)

                agent_file = os.path.join(variant_dir, f"agent_model_{lang}.py")
                # Shipped in the ZIP, never imported: it holds the user's code verbatim.
                agent_model_to_code(agent_model, agent_file)

                generator = generator_class(
                    agent_model,
                    output_dir=variant_output_dir,
                    config=variant_config,
                    openai_api_key=extract_openai_api_key(variant_config),
                    config_yaml=config_yaml,
                )
                generator.generate()

                zip_file.write(agent_file, f"{lang}/agent_model_{lang}.py")
                if os.path.isdir(variant_output_dir):
                    for root, _, files in os.walk(variant_output_dir):
                        for file_name in sorted(files):
                            file_path = os.path.join(root, file_name)
                            arcname = os.path.relpath(file_path, variant_output_dir)
                            zip_file.write(file_path, f"{lang}/{arcname}".replace(os.sep, "/"))
    finally:
        shutil.rmtree(request_dir, ignore_errors=True)
    zip_buffer.seek(0)
    return zip_buffer, "agents_multi_lang.zip"


def handle_variation_generation(
    json_data: dict,
    config: dict,
    base_model_snapshot: Dict[str, Any],
    variation_entries: list,
    generate_agent_files_fn: Callable,
    config_yaml: Optional[str] = None,
) -> Tuple[io.BytesIO, str]:
    """Generate a ZIP containing the base model plus each variation.

    Returns:
        ``(zip_buffer, filename)`` tuple.
    """
    def to_agent_model(model_snapshot: Dict[str, Any]):
        variant_payload = dict(json_data)
        variant_payload['model'] = model_snapshot
        return _agent_with_peers(variant_payload)

    combined_zip = io.BytesIO()
    with zipfile.ZipFile(combined_zip, "w", zipfile.ZIP_DEFLATED) as zip_file:
        base_agent_model = to_agent_model(base_model_snapshot)
        base_buffer, _ = generate_agent_files_fn(
            base_agent_model,
            config,
            generation_mode=GenerationMode.CODE_ONLY,
            config_yaml=config_yaml,
        )
        append_zip_contents(zip_file, base_buffer)

        for index, entry in enumerate(variation_entries):
            if not isinstance(entry, dict):
                continue
            variant_snapshot = entry.get('model')
            if not variant_snapshot:
                continue
            try:
                variant_agent_model = to_agent_model(variant_snapshot)
            except Exception as conversion_error:
                logger.exception("Invalid agent model for variation '%s'", entry.get('name', index))
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Invalid agent model provided for variation "
                        f"'{entry.get('name', index)}'. Please check the agent model data."
                    ),
                ) from conversion_error

            folder_name = slugify_name(entry.get('name'), f"variation_{index + 1}")
            variant_buffer, _ = generate_agent_files_fn(
                variant_agent_model,
                entry.get('config'),
                generation_mode=GenerationMode.CODE_ONLY,
                config_yaml=config_yaml,
            )
            append_zip_contents(
                zip_file,
                variant_buffer,
                prefix=folder_name or f"variation_{index + 1}",
            )

    combined_zip.seek(0)
    return combined_zip, "agent_output.zip"


def handle_configuration_variants(
    json_data: dict,
    configuration_variants: list,
    generate_agent_files_fn: Callable,
    config_yaml: Optional[str] = None,
) -> Tuple[io.BytesIO, str]:
    """Generate a ZIP bundle for each configuration variant.

    Returns:
        ``(zip_buffer, filename)`` tuple.
    """
    agent_model = _agent_with_peers(json_data)
    bundle_buffer = build_configurations_package(
        agent_model,
        configuration_variants,
        generate_agent_files_fn,
        config_yaml=config_yaml,
    )
    return bundle_buffer, "agent_output.zip"


def handle_personalized_agent(
    json_data: dict,
    config: dict,
    generate_agent_files_fn: Callable,
    config_yaml: Optional[str] = None,
) -> Tuple[io.BytesIO, str]:
    """Generate agent files with personalization mapping applied.

    Returns:
        ``(zip_buffer, filename)`` tuple.
    """
    agent_model = _agent_with_peers(json_data)
    zip_buffer, file_name = generate_agent_files_fn(
        agent_model,
        config,
        generation_mode=GenerationMode.CODE_ONLY,
        config_yaml=config_yaml,
    )
    return zip_buffer, file_name


def agent_diagram_without_states(model: Any) -> bool:
    """True for an agent diagram that defines components (intents, LLMs, ...)
    but no states: unlike an empty placeholder, it cannot become an agent."""
    return isinstance(model, dict) and not model.get("nodes") and bool(model.get("components"))


def agent_without_states_message(title: Any) -> str:
    return f"Agent diagram '{title or 'Agent'}' has no states: add at least one state to generate the agent."


def require_agent_when_gui_needs_one(agent_models: List[Any], agent_diagrams: List[Any]) -> None:
    """Raise a 400 when a GUI that uses agent components ends up with no agent because
    every agent diagram it could have used has no states.

    ``collect_agents_from_diagrams`` skips such a diagram so that one agent still being
    drawn does not block the others. When nothing else is left the app would ship with
    non-functional agent components, so say which diagram to finish instead.
    """
    if agent_models:
        return
    for entry in agent_diagrams or []:
        entry_dict = entry.model_dump() if hasattr(entry, "model_dump") else entry
        if isinstance(entry_dict, dict) and agent_diagram_without_states(entry_dict.get("model")):
            raise HTTPException(status_code=400, detail=agent_without_states_message(entry_dict.get("title")))


def collect_agents_from_diagrams(
    agent_diagrams: List[Any],
    default_config: Any = None,
    diagram_ids: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[List[Any], Dict[str, Any], Dict[str, Optional[str]]]:
    """Process every AgentDiagram in a project into BUML Agent models.

    Used by both the ``/generate-output-from-project`` route and the
    ``/github/deploy-webapp`` deploy pipeline so they stay in lock-step.

    Args:
        agent_diagrams: List of diagram entries. Each may be a dict (raw request
            payload) or a Pydantic ``DiagramInput`` — anything exposing
            ``.model_dump()`` or already behaving like a dict works.
        default_config: Fallback config applied when a diagram has no per-diagram
            ``config`` entry.
        diagram_ids: When given, filled with the id of the diagram each agent was
            converted from, by ``agent.name`` (a trace refers to the model by it).

    Returns:
        ``(agent_models, agent_configs, agent_config_yamls)`` where both dicts are
        keyed by ``agent.name``. ``agent_config_yamls`` maps each name to the
        user-authored ``configYaml`` string for that agent, or ``None`` if absent.

    Raises:
        HTTPException(400): if two agents share the same ``.name`` — the
        downstream generator would silently overwrite one with the other.
    """
    agent_models: List[Any] = []
    agent_configs: Dict[str, Any] = {}
    agent_config_yamls: Dict[str, Optional[str]] = {}
    seen: Set[str] = set()
    duplicates: Set[str] = set()

    for entry in agent_diagrams or []:
        entry_dict = entry.model_dump() if hasattr(entry, "model_dump") else entry
        if not isinstance(entry_dict, dict):
            continue
        model = entry_dict.get("model")
        if not model:
            continue
        # The deploy endpoint additionally required a non-empty ``nodes`` list;
        # treat that as the unified contract so both paths skip blank diagrams.
        if agent_diagram_without_states(model):
            # One agent still being drawn must not block the other diagrams of the project.
            logger.warning("Skipping agent diagram '%s': it has no states.", entry_dict.get("title") or "Agent")
            continue
        if isinstance(model, dict) and not model.get("nodes"):
            continue
        # Every agent diagram of the project is read, used by the GUI or not: a transition
        # BAF would refuse is logged, not raised, so one stale diagram does not block the app.
        agent_model = process_agent_diagram(entry_dict, warnings=[])
        if agent_model is None:
            continue

        name = agent_model.name
        if name in seen:
            duplicates.add(name)
            continue
        seen.add(name)
        agent_models.append(agent_model)
        agent_configs[name] = entry_dict.get("config") or default_config
        raw_yaml = entry_dict.get("configYaml")
        agent_config_yamls[name] = raw_yaml if isinstance(raw_yaml, str) else None
        if diagram_ids is not None:
            diagram_ids[name] = entry_dict.get("id")

    if duplicates:
        raise HTTPException(
            status_code=400,
            detail=(
                "Agent names must be unique within a project. "
                f"Duplicates: {sorted(duplicates)}"
            ),
        )

    return agent_models, agent_configs, agent_config_yamls
