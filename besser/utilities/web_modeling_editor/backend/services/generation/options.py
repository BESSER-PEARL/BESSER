"""The generator options of a request.

A request's ``config`` carries them by the names the generator's registry entry declares
(``GeneratorSpec.declared``), next to settings that are no generator option (an agent's
configuration, the versions of a web app). Nothing here is specific to one generator.
"""

import logging
from typing import Any, Mapping, Optional

from besser.generators.registry import GENERATORS, get_generator
from besser.generators.runner import check_options

logger = logging.getLogger(__name__)


def offered_options() -> list[dict[str, Any]]:
    """Every generator with the options that the editor's generate dialog shows."""
    return [{
        "id": spec.id,
        "label": spec.summary,
        "options": [{
            "name": option.name, "label": option.label, "description": option.description, "type": option.type,
            "choices": [{"value": value, "label": label}
                        for value, label in zip(option.choices, option.choice_labels or option.choices)],
            "suggestions": list(option.suggestions), "default": option.effective_default, "names": option.names,
            "optional": option.optional, "needs": option.needs, "alone": list(option.alone), "more": option.more,
        } for option in spec.declared if option.editor],
    } for spec in GENERATORS]


def request_options(generator_type: str, config: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The options ``config`` gives the generator, checked, with the defaults filled in.

    An option left empty has its default, or is off when it is one that can be (``optional``).
    Keys that are no option of the generator are skipped: older clients and the other settings of
    the request use the same ``config``.

    Raises:
        GeneratorInputError: Naming every value the option does not take (HTTP 400).
    """
    config = config if isinstance(config, Mapping) else {}
    spec = get_generator(generator_type)
    options = {}
    for option in spec.declared:
        key = option.name if option.name in config else option.former_name
        if key not in config:
            continue
        value = config[key]
        if value is None or value == "":
            if not option.optional:
                continue
            value = None
        options[option.name] = value
    skipped = sorted(str(key) for key in config
                     if not any(key in (option.name, option.former_name) for option in spec.declared))
    if skipped:
        logger.info("Settings that are no option of the %s generator: %s", generator_type, ", ".join(skipped))
    options = check_options(spec, options)
    for option in spec.declared:
        options.setdefault(option.name, option.effective_default)
    return options


def kept_options(generator_type: str, settings: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The options a project keeps for the generator (``settings.generatorOptions``), checked as a request's are."""
    kept = (settings or {}).get("generatorOptions")
    return request_options(generator_type, kept.get(generator_type) if isinstance(kept, Mapping) else None)


def without_options(generator_type: str, config: Any) -> Any:
    """``config`` without the options of the generator: the settings it holds for something else."""
    if not isinstance(config, Mapping):
        return config
    names = {option.name for option in get_generator(generator_type).declared}
    return {key: value for key, value in config.items() if key not in names}


def changed_options(generator_type: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Those of ``options`` that differ from their default: what the download records of a request."""
    defaults = {option.name: option.effective_default for option in get_generator(generator_type).declared}
    return {name: value for name, value in options.items() if value != defaults[name]}
