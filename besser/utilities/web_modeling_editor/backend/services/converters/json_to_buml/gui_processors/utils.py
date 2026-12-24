"""
Utility functions for GUI diagram processing.
"""

import logging
from html.parser import HTMLParser
import re
from typing import Any, Dict, List, Optional

from besser.BUML.metamodel.structural import AssociationClass
from besser.generators.gui.gui_audio import text_node_text

logger = logging.getLogger(__name__)


def sanitize_name(raw_name: Optional[str]) -> str:
    """
    Convert an arbitrary string into a valid BUML element name.
    Args:
        raw_name: The raw name to sanitize

    Returns:
        A valid BUML element name
    """
    if not raw_name:
        return ""
    name = str(raw_name).strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^0-9A-Za-z_]", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    if not name:
        return ""
    if name[0].isdigit():
        name = f"_{name}"
    return name

def parse_style_string(style_string: str) -> Dict[str, str]:
    """
    Parse an inline CSS string into a dictionary of property/value pairs.
    Args:
        style_string: CSS style string (e.g., "color: red; font-size: 14px")

    Returns:
        Dictionary of CSS properties
    """
    properties: Dict[str, str] = {}
    # Handle non-string inputs (dict, None, etc.)
    if not style_string:
        return properties
    # If it's already a dict, return it
    if isinstance(style_string, dict):
        return {k.strip().lower(): str(v).strip() for k, v in style_string.items()}
    # If it's not a string, try to convert it
    if not isinstance(style_string, str):
        try:
            style_string = str(style_string)
        except Exception:
            logger.debug("Failed to convert style value to string", exc_info=True)
            return properties
    for part in style_string.split(";"):
        if not part.strip():
            continue
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        properties[key.strip().lower()] = value.strip()
    return properties

def parse_bool(value: Any, default: bool = True) -> bool:
    """
    Parse a boolean value from various input types.
    Args:
        value: Value to parse (bool, str, None)
        default: Default value if parsing fails
    Returns:
        Boolean value
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() == 'true'
    return bool(value)

def clean_attribute_name(attr_text: str) -> str:
    """
    Cleans attribute names by removing visibility and type annotations.
    Args:
        attr_text: Raw attribute text

    Returns:
        Cleaned attribute name
    """
    text = re.sub(r'^[\+\-\#]\s*', '', attr_text)  # remove + - #
    # Cut at the type annotation with str.partition: the regex it replaces was
    # quadratic on a run of spaces with no ':' after it.
    return text.partition(':')[0].strip()

def clean_method_name(method_text: str) -> str:
    """
    Cleans method names by removing visibility, parameters, and return type annotations.
    Extracts just the method name from signatures like "+ decrease_stock(qty: int)" -> "decrease_stock"
    Args:
        method_text: Raw method text with possible visibility, parameters, and type annotations

    Returns:
        Cleaned method name
    """
    if not method_text:
        return method_text

    # Remove visibility prefix (+ - #)
    text = re.sub(r'^[\+\-\#]\s*', '', method_text)
    # Remove parameters (everything from opening parenthesis onwards), then a
    # type annotation. str.partition, not a regex: ``\s*\(.*$`` was quadratic
    # on a run of spaces with no '(' after it.
    text = text.partition('(')[0]
    return text.partition(':')[0].strip()

def get_element_by_id(class_model, element_id):
    """
    Resolve an element by its ID from the class_model.
    Args:
        class_model: The class model (dict or list)
        element_id: The element ID to find
    Returns:
        The element dict or None if not found
    """
    if not class_model or not element_id:
        return None
    if isinstance(class_model, dict):
        # v4 wire shape: full diagram dict with nodes list. Class nodes keep
        # their name on ``data.name`` and their attribute / method rows under
        # ``data.attributes`` / ``data.methods`` (rows are not nodes), so the
        # callers' v3-era ``element.get('name')`` lookups get a copy of the
        # node with ``name`` hoisted, and row ids resolve to the row itself.
        # An attribute's name ("title", "size") may be a key of the diagram itself: only nodes are searched.
        nodes = class_model.get('nodes')
        if not isinstance(nodes, list):
            return class_model.get(element_id)  # legacy: elements keyed by id
        for node in nodes:
            if isinstance(node, dict) and node.get('id') == element_id:
                data = node.get('data')
                if isinstance(data, dict) and 'name' not in node and 'name' in data:
                    return {**node, 'name': data.get('name')}
                return node
        for node in nodes:
            data = node.get('data') if isinstance(node, dict) else None
            if not isinstance(data, dict):
                continue
            for row_key in ('attributes', 'methods'):
                for row in data.get(row_key) or []:
                    if isinstance(row, dict) and row.get('id') == element_id:
                        return row

    # List format
    if isinstance(class_model, list):
        for el in class_model:
            if el.get('id') == element_id:
                return el

    return None

def find_attribute(domain_class, class_model, *references):
    """
    The attribute of a class, own or inherited, that the first matching reference names.
    Args:
        domain_class: The B-UML class (None finds nothing)
        class_model: The class diagram JSON, which knows the attribute ids
        references: Editor ids or names, tried in order; an id is resolved before a name
    Returns:
        The Property or None
    """
    if domain_class is None:
        return None
    attributes = {attribute.name: attribute
                  for attribute in (*domain_class.inherited_attributes(), *domain_class.attributes)}
    for reference in references:
        if not isinstance(reference, str) or not reference.strip():
            continue
        row = get_element_by_id(class_model, reference.strip())
        name = clean_attribute_name(str((row.get("name") if row else reference) or ""))
        if name in attributes:
            return attributes[name]
    return None

def record_ends(domain_class):
    """
    The association ends a record of a class can show, own or inherited; for an association class also
    the two records each of its links joins.
    """
    linked = domain_class.association.ends if isinstance(domain_class, AssociationClass) else ()
    return {*domain_class.all_association_ends(), *linked}

def parse_choice(attributes: Dict[str, Any], key: str, allowed, default: str) -> str:
    """
    The setting ``key`` when it is one of the ``allowed`` values, else the default (with a warning
    when another value was set).
    """
    value = attributes.get(key)
    if value is None or not str(value).strip():
        return default
    choice = str(value).strip().lower()
    if choice in allowed:
        return choice
    logger.warning("Setting %s of the component %r is not one of %s (%r); using %s",
                   key, attributes.get("id") or attributes.get("label"), ", ".join(allowed), value, default)
    return default

def without_nulls(value: Any) -> Any:
    """A JSON value without the keys and entries that are null: a setting that is null is one that is not set."""
    if isinstance(value, dict):
        return {key: without_nulls(child) for key, child in value.items() if child is not None}
    if isinstance(value, list):
        return [without_nulls(child) for child in value if child is not None]
    return value

def css_class_names(component: Dict[str, Any]) -> List[str]:
    """
    CSS class names of a GrapesJS component.
    GrapesJS saves them as ``classes``. A component it has not saved again,
    such as one the modeling agent wrote, has them in ``attributes["class"]``,
    which GrapesJS also reads on load.
    """
    classes = component.get("classes")
    if classes is not None:
        return [cls if isinstance(cls, str) else cls.get("name", "") for cls in classes]
    attributes = component.get("attributes")
    if isinstance(attributes, dict) and isinstance(attributes.get("class"), str):
        return attributes["class"].split()
    return []

def html_attributes(attributes: Any) -> Dict[str, Any]:
    """
    A component's attributes without ``class``, which belongs in ``classes``
    (GrapesJS moves it there on load), so a class is never kept twice.
    """
    if not isinstance(attributes, dict):
        return {}
    return {key: value for key, value in attributes.items() if key != "class"}

class _PlainTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "br":
            self.parts.append("\n")

    handle_startendtag = handle_starttag


def html_to_plain_text(content: str) -> str:
    """The text an editor's HTML ``content`` shows: tags dropped, ``<br>`` as a newline, entities decoded.

    GrapesJS keeps text as HTML (``Fish &amp; chips``, ``<strong>Hi</strong><br/>``); the generated app
    renders ``content`` as a plain string, so markup and entities would be shown literally.
    """
    if "<" not in content and "&" not in content:
        return content
    parser = _PlainTextParser()
    parser.feed(content)
    parser.close()
    return "".join(parser.parts)


_WHITE_SPACE = re.compile(r"[ \t\r\n\f]+")
_VOID_TAGS = {"br", "hr", "img", "input", "wbr"}


def _shown_content(component: Dict[str, Any], content: str) -> str:
    """The text that *content* shows. An element holds HTML; a text node holds text, in which ``<title>`` is no tag."""
    return text_node_text(content) if component.get("type") == "textnode" else html_to_plain_text(content)


def loose_text(component: Dict[str, Any]) -> str:
    """The text of a GrapesJS text node, its white space collapsed as the browser draws it."""
    return _shown_content(component, _WHITE_SPACE.sub(" ", str(component.get("content") or "")))


def visible_text(component: Dict[str, Any]) -> str:
    """The text an element shows, as one string: a newline is a ``<br>``, and in a ``<pre>`` a line of its text."""
    keep_lines = str(component.get("tagName", "")).lower() == "pre"

    def text_of(node: Any) -> str:
        if not isinstance(node, dict):
            return ""
        if str(node.get("tagName", "")).lower() == "br":
            return "\n"
        children = node.get("components") or []
        # GrapesJS renders a component's own content only when it has no children (#821)
        if children and node.get("type") != "textnode":
            return "".join(text_of(child) for child in children)
        return _shown_content(node, str(node.get("content") or "")) if keep_lines else loose_text(node)

    text = text_of(component)
    if not keep_lines:
        text = "\n".join(line.strip(" ") for line in re.sub(r" +", " ", text).split("\n"))
    return text.strip("\n")


class _MarkupParser(HTMLParser):
    """HTML as GrapesJS components."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.root: Dict[str, Any] = {"components": []}
        self.open = [self.root]

    def _text(self, text: str) -> None:
        siblings = self.open[-1]["components"]
        if siblings and siblings[-1].get("type") == "textnode":
            siblings[-1]["content"] += text
        else:
            siblings.append({"type": "textnode", "content": text})

    def handle_data(self, data: str) -> None:
        self._text(data)

    def handle_entityref(self, name: str) -> None:
        self._text(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._text(f"&#{name};")

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = {name: value or "" for name, value in attrs}
        node: Dict[str, Any] = {"tagName": tag, "attributes": attributes, "components": []}
        if "style" in attributes:
            node["style"] = parse_style_string(attributes.pop("style"))
        self.open[-1]["components"].append(node)
        if tag not in _VOID_TAGS:
            self.open.append(node)

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_TAGS:
            self.open.pop()

    def handle_endtag(self, tag: str) -> None:
        for depth in range(len(self.open) - 1, 0, -1):
            if self.open[depth]["tagName"] == tag:
                del self.open[depth:]
                break


def mixed_content(component: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The children of a text or link that holds more than text and line breaks (a bold word, a link,
    an image), else None. GrapesJS keeps them as components or as HTML in ``content``."""
    children = component.get("components") or []
    if not children and "<" in str(component.get("content") or ""):
        parser = _MarkupParser()
        parser.feed(str(component["content"]))
        parser.close()
        children = parser.root["components"]
    if any(isinstance(child, dict) and child.get("type") != "textnode"
           and str(child.get("tagName", "")).lower() != "br" for child in children):
        return children
    return None


def extract_text_content(component: Dict[str, Any]) -> str:
    """
    Collect text content from a GrapesJS component (including nested text nodes).
    Converts <br> tags to newlines. Recursively extracts all text content.
    Args:
        component: GrapesJS component dict

    Returns:
        Extracted text content
    """

    if not isinstance(component, dict):
        return ""
    comp_type = str(component.get("type", "")).lower()
    if comp_type == "textnode":
        text = component.get("content", "")
        return str(text).strip() if text else ""

    content = ""
    children = component.get("components", []) or []
    # GrapesJS renders a component's own content only when it has no children (#821)
    if component.get("content") and not children:
        content += str(component.get("content"))
    # Recursively extract from all nested children
    for child in children:
        if not isinstance(child, dict):
            continue
        child_type = str(child.get("type", "")).lower()
        child_tag = str(child.get("tagName", "")).lower()

        if child_type == "textnode":
            # Direct text node - extract content
            child_content = child.get("content", "")
            if child_content:
                content += str(child_content)
        elif child_tag == "br":
            # Convert <br> to newline
            content += "\n"
        else:
            # Recursively extract from nested components
            nested_content = extract_text_content(child)
            if nested_content:
                content += nested_content

    # Clean up and return
    result = content.strip()
    # Remove excessive whitespace but preserve intentional spacing
    if result:
        # Replace multiple spaces with single space, but preserve newlines
        result = re.sub(r'[ \t]+', ' ', result)
        result = re.sub(r'\n\s*\n', '\n', result)

    return result
