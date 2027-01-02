"""The port of the Streamlit UI, its test page, that each agent of a web app opens (``config.yaml``)."""
import logging
from typing import List, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

DEFAULT_PORT = 5000
"""The port in the default ``config.yaml``, in the editor's config form and in the agent framework itself."""

_PORT_KEYS = ("platforms", "websocket", "streamlit", "port")


def _port_node(config_yaml: str):
    """The YAML node of the port and no keys, or the last node on the way to it and the keys that are missing."""
    node, missing = yaml.compose(config_yaml, Loader=yaml.SafeLoader), list(_PORT_KEYS)
    while missing and isinstance(node, yaml.MappingNode):
        # Of a key that is there twice, YAML loaders take the last one.
        child = next((value for key, value in reversed(node.value) if key.value == missing[0]), None)
        if child is None:
            break
        node = child
        missing.pop(0)
    return node, missing


def configured_port(config_yaml: Optional[str]) -> Optional[int]:
    """The port a ``config.yaml`` names; None when it names none."""
    try:
        node, missing = _port_node(config_yaml or "")
    except yaml.YAMLError:
        return None
    return int(node.value) if not missing and isinstance(node, yaml.ScalarNode) and node.value.isdecimal() else None


def assign_ports(config_yamls: Sequence[Optional[str]]) -> List[int]:
    """The port of each agent of an app, given the ``config.yaml`` its user wrote (None for the default one).

    A port that is set stays. Each other agent gets ``DEFAULT_PORT`` plus its place, as ``docker-compose.yml``
    publishes them, or the next free one. The editor's form fills in ``DEFAULT_PORT``: of several agents that name
    it, the first keeps it.
    """
    ports: List[Optional[int]] = []
    for config_yaml in config_yamls:
        port = configured_port(config_yaml)
        ports.append(None if port == DEFAULT_PORT and port in ports else port)
    for place, port in enumerate(ports):
        if port is None:
            port = DEFAULT_PORT + place
            while port in ports:
                port += 1
            ports[place] = port
    return ports


def with_port(config_yaml: str, port: int) -> str:
    """``config_yaml`` with the Streamlit UI on ``port``, the rest of the text, comments included, as it was."""
    try:
        node, missing = _port_node(config_yaml)
    except yaml.YAMLError:
        node, missing = None, []
    if isinstance(node, yaml.MappingNode) and missing:  # the entry becomes its first
        start, column = node.start_mark.index, node.start_mark.column
        entry = f"{missing[0]}: {_nested(missing[1:], port)}"
        if node.flow_style:
            return f"{config_yaml[:start + 1]}{entry}, {config_yaml[start + 1:]}"
        return f"{config_yaml[:start]}{entry}\n{' ' * column}{config_yaml[start:]}"
    if isinstance(node, yaml.ScalarNode) and (not missing or node.tag == "tag:yaml.org,2002:null"):
        start, end = node.start_mark.index, node.end_mark.index
        space = " " if start == end else ""  # "port:" with nothing after it
        return f"{config_yaml[:start]}{space}{_nested(missing, port)}{config_yaml[end:]}"
    if node is None and missing:  # an empty file
        return f"{config_yaml.rstrip()}\n{missing[0]}: {_nested(missing[1:], port)}\n".lstrip("\n")
    logger.warning("An agent's config.yaml cannot be read, so its Streamlit UI is not moved to port %s.", port)
    return config_yaml


def _nested(keys: Sequence[str], port: int) -> str:
    """``{streamlit: {port: 5001}}``"""
    return "".join(f"{{{key}: " for key in keys) + str(port) + "}" * len(keys)
