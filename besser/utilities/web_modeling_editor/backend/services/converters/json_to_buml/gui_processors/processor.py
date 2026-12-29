"""
Main GUI diagram processor - orchestrates the conversion of GrapesJS JSON to BUML GUI model.
"""

import html
import logging
import re
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

from besser.BUML.metamodel.gui import (
    Button,
    ButtonActionType,
    Form,
    GUIModel,
    Link,
    Menu,
    Module,
    Screen,
    Text,
    ViewComponent,
    ViewContainer,
    ViewElement,
)
from besser.BUML.metamodel.gui.graphical_ui import LOOSE_TEXT_TAG, RecordCollection
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import EditorIds
from besser.BUML.metamodel.gui.events_actions import (
    Create,
    Delete,
    Read,
    Transition,
    Update,
)

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    GUI_SHAPES, reject_wrong_shapes,
)
from .chart_parsers import (
    apply_chart_colors,
    parse_agent_component,
    parse_bar_chart,
    parse_line_chart,
    parse_login_component,
    parse_map,
    parse_metric_card,
    parse_pie_chart,
    parse_radar_chart,
    parse_radial_bar_chart,
    parse_table,
)
from .component_helpers import has_data_binding
from .component_parsers import (
    is_text_element,
    parse_alert,
    parse_button,
    parse_container,
    parse_data_list,
    parse_embedded_content,
    parse_form,
    parse_generic_component,
    parse_image,
    parse_input_field,
    parse_label_around_input,
    parse_link,
    parse_menu,
    parse_text,
    wraps_input,
)
from .constants import (
    CONTAINER_TAGS,
    CONTAINER_TYPES,
    INPUT_COMPONENT_TYPES,
    TEXT_TAGS,
    TRACED_COMPONENT_TYPES,
    TRACED_INPUT_TYPE_PREFIX,
)
from .gui_checks import warn_unconnected_components
from .record_parsers import find_context_end, parse_card_list, parse_record_details
from .styling import build_style_map, build_stylesheet, resolve_component_styling
from .utils import (
    clean_method_name,
    css_class_names,
    extract_text_content,
    get_element_by_id,
    html_attributes,
    loose_text,
    mixed_content,
    parse_bool,
    sanitize_name,
    without_nulls,
)
from besser.generators.react.routes import page_route
from besser.utilities.gui_forms import button_actions, submit_button

def _is_not_a_page_href(href: str) -> bool:
    """Whether an href cannot name a page of the app: a URL with a scheme
    (``https:``, ``mailto:``), a protocol-relative URL, or a fragment of the
    current page. Plain string checks: the href comes from the user's design."""
    target = href.lstrip()
    if target.startswith(("//", "#")):
        return True
    scheme, colon, _rest = target.partition(":")
    return bool(colon) and scheme[:1].isalpha() and scheme.isascii() and all(
        char.isalnum() or char in "+.-" for char in scheme)


def _has_template_placeholder(text: str) -> bool:
    """Whether a line of ``text`` holds a ``{{ name }}`` placeholder."""
    for line in text.splitlines():
        start = line.find("{{")
        if start != -1 and line.find("}}", start + 2) != -1:
            return True
    return False


def _page_key(reference: Any) -> str:
    """A page reference (id, name, route or slug) in one comparable form: its
    letters and digits (any script, as in ``page_route``), runs of others as ``-``."""
    return re.sub(r"[\W_]+", "-", str(reference or "").lower()).strip("-")


def _is_stored_route(route: str) -> bool:
    """Whether a route stored on a page can be used as is: ``/`` then one or more
    segments of the characters of a derived route (letters of any script,
    digits, ``_``, ``-``)."""
    return route.startswith("/") and all(
        segment and all(char.isalnum() or char in "_-" for char in segment)
        for segment in route[1:].split("/"))


def _screen_fallback(page: Dict[str, Any], page_index: int, frame_index: int) -> str:
    """The name of a page's frame when the page has none of its own (or several frames)."""
    fallback = page.get("name", f"Page_{page_index + 1}") or f"Screen_{page_index + 1}"
    if len(page.get("frames", [])) > 1:
        fallback = f"{fallback}_{frame_index + 1}"
    return fallback


def _page_routes(pages: List[Dict[str, Any]]) -> Dict[tuple, str]:
    """The route of each frame of each page, by ``(page index, frame index)``.

    A page keeps the ``route_path`` stored on it when it is URL-safe, else its
    route comes from its name (``page_route``). A route another page already has
    gets ``-2``, ``-3``...; pages are taken in id order, so reordering or
    exporting the pages does not swap the routes of two pages with one name.
    """
    routes: Dict[tuple, str] = {}
    used: Set[str] = set()
    for page_index in sorted(range(len(pages)), key=lambda i: (str(pages[i].get("id") or ""), i)):
        page = pages[page_index]
        stored = str(page.get("route_path") or "")
        for frame_index, _frame in enumerate(page.get("frames", [])):
            route = stored if _is_stored_route(stored) else ""
            if route in used:
                route = ""
            if stored and not route:
                logger.warning("Page %r: its route %r is not a URL-safe route of its own; deriving one from "
                               "its name.", page.get("name"), stored)
            route = route or page_route(page.get("name") or _screen_fallback(page, page_index, frame_index))
            if route == "/":
                route = f"/page-{page_index + 1}"
            base_route, suffix = route, 1
            while route in used:
                suffix += 1
                route = f"{base_route}-{suffix}"
            used.add(route)
            routes[(page_index, frame_index)] = route
    return routes


def _holds_only_text(component: Dict[str, Any]) -> bool:
    """Whether the element has text and no child element (``<div>128</div>``).
    Whitespace (``&nbsp;`` included) and template placeholders (``{{ name }}``) are not text."""
    children = component.get("components") or []
    if any(not isinstance(child, dict) or child.get("type") != "textnode" for child in children):
        return False
    text = html.unescape(extract_text_content(component)).strip()
    return bool(text) and not _has_template_placeholder(text)


# Elements whose own text the browser does not draw in place
_WITHOUT_TEXT = {"table", "thead", "tbody", "tfoot", "tr", "row", "ul", "ol", "select", "datalist"}
# Elements the browser draws in a line, by tag or by the editor's type
_INLINE = {"a", "abbr", "action-button", "b", "button", "code", "em", "i", "image", "img", "link", "small",
           "span", "strong", "sub", "sup", "u"}


def _loose_text_content(node: Dict[str, Any], parent: Dict[str, Any]) -> str:
    """What a text node beside other elements shows; empty for the white space between blocks, a template
    placeholder and text where HTML has none (directly in a table row)."""
    parent_kinds = {str(parent.get(key) or "").lower() for key in ("tagName", "type")}
    text = loose_text(node)
    if parent_kinds & _WITHOUT_TEXT or _has_template_placeholder(text):
        return ""
    in_text = "a" in parent_kinds or is_text_element(parent.get("type"), parent.get("tagName"))
    return text if in_text or text.strip() or _separates_words(node, parent) else ""


def _separates_words(node: Dict[str, Any], parent: Dict[str, Any]) -> bool:
    """Whether the text node stands between two elements of one line, where a space shows."""
    siblings = parent["components"]
    index = next(i for i, sibling in enumerate(siblings) if sibling is node)
    beside = siblings[max(index - 1, 0):index] + siblings[index + 1:index + 2]
    return len(beside) == 2 and all(
        isinstance(sibling, dict) and _INLINE & {str(sibling.get(key) or "").lower() for key in ("tagName", "type")}
        for sibling in beside)


def is_traced_component(component: Dict[str, Any]) -> bool:
    """Whether the editor's trace records this GrapesJS component (and gives it a persistent
    ``attributes.id``), the same test as the editor's ``isTracedComponent``."""
    comp_type = component.get("type") if isinstance(component.get("type"), str) else ""
    if comp_type in TRACED_COMPONENT_TYPES or comp_type.startswith(TRACED_INPUT_TYPE_PREFIX):
        return True
    return not comp_type and component.get("tagName") in INPUT_COMPONENT_TYPES


def _element_name(element):
    """Return the display name of a class-model element.

    v4 nodes keep the name on ``node.data.name``; legacy v3-style element
    dicts keep it at the top level. Returns ``None`` when unresolvable.
    """
    if not isinstance(element, dict):
        return None
    data = element.get("data")
    if isinstance(data, dict) and data.get("name") is not None:
        return data.get("name")
    return element.get("name")


def process_gui_diagram(gui_diagram, class_model, domain_model, title=None):
    """
    Main entry point: Converts GrapesJS JSON and domain_model into a GUIModel instance.
    Handles style mapping, screens, and recursive component parsing.

    Args:
        gui_diagram: The GUI diagram data from GrapesJS
        class_model: The class model for object resolution
        domain_model: The domain metamodel for object resolution
        title: The diagram's title, which names the model; else the ``title`` of
            ``gui_diagram``, else "GUI"

    Returns:
        GUIModel instance with screens and components
    """
    if domain_model is None:
        logger.warning(
            "GUI diagram processing called without a domain model. "
            "Class-based bindings and CRUD actions will not be resolved."
        )

    gui_diagram = gui_model_json = without_nulls(gui_diagram or {})
    reject_wrong_shapes(gui_model_json, GUI_SHAPES)

    # Build style map from GrapesJS styles
    style_map = build_style_map(gui_model_json.get("styles", []))

    # Track used names to ensure uniqueness
    used_names: Set[str] = set()
    # The editor ids of the screens and traced components, the ids a trace refers to them by.
    editor_ids = EditorIds()

    def register_name(raw_value: Optional[str], fallback: str) -> str:
        """Register and return a unique name."""
        sanitized = sanitize_name(raw_value)
        if not sanitized:
            sanitized = sanitize_name(fallback)
        if not sanitized:
            sanitized = fallback or "Element"
        candidate = sanitized
        counter = 1
        while candidate in used_names:
            counter += 1
            candidate = f"{sanitized}_{counter}"
        used_names.add(candidate)
        return candidate

    def get_unique_name(component: Optional[Dict[str, Any]], fallback: str) -> str:
        """Extract and register a unique name from component metadata, preserving original IDs.

        Priority order:
        1. ``data-field-name`` attribute — meaningful user-defined name set by the GUI editor
           on InputField components (also checked for any other component that may carry it).
        2. ``id``, ``name``, ``data-name``, ``label``, ``title``, ``chart-title`` attributes.
        3. Component-level ``name``, ``tagName``, ``type`` keys.
        4. Custom ``displayName``.
        5. The caller-supplied fallback (e.g. ``"InputField"``, ``"Button"``).
        """
        if not component:
            return register_name(fallback, fallback)

        attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}

        # Prefer data-field-name when present and non-empty (set by GUI editor on InputField blocks)
        data_field_name = attributes.get("data-field-name")
        if data_field_name and str(data_field_name).strip():
            return register_name(str(data_field_name).strip(), fallback)

        # Prefer explicit id or name from JSON
        for key in ("id", "name", "data-name", "label", "title", "chart-title"):
            if attributes.get(key):
                return register_name(attributes.get(key), fallback)

        # Fallback to component-level name or tag
        for key in ("name", "tagName", "type"):
            value = component.get(key)
            if isinstance(value, str) and value:
                return register_name(value, fallback)

        # Fallback to custom displayName
        custom = component.get("custom")
        if isinstance(custom, dict) and custom.get("displayName"):
            return register_name(custom.get("displayName"), fallback)

        return register_name(fallback, fallback)

    def attach_meta(element, meta: Dict[str, Any]) -> None:
        """
        Attach comprehensive metadata to component for code generation fidelity.
        This function is a SAFETY NET that fills in missing metadata after component parsing.

        IMPORTANT: This function should NOT overwrite metadata already set by specialized parsers
        (component_parsers.py). It only fills in gaps for metadata that wasn't set during
        component-specific parsing.

        Design Pattern:
        1. Specialized parsers (parse_button, parse_text, etc.) set metadata via _attach_component_metadata()
        2. This function (attach_meta) is called AFTER parsing as a fallback
        3. Only sets values if they are None or empty (never overwrites existing data)

        This ensures ALL JSON data is preserved for perfect React regeneration.
        """
        if not element:
            return

        # Store tag name ONLY if not already set
        if not hasattr(element, 'tag_name') or not element.tag_name:
            element.tag_name = meta.get("tagName")

        # Store CSS classes (normalize to list of strings) ONLY if not already set
        if not hasattr(element, 'css_classes') or not element.css_classes:
            element.css_classes = list(meta.get("classList") or [])

        # Store custom attributes ONLY if not already set
        if not hasattr(element, 'custom_attributes') or not element.custom_attributes:
            element.custom_attributes = html_attributes(meta.get("attributes"))

        # Store component_id ONLY if not already set
        # Check for None explicitly since hasattr returns True even if value is None
        if not hasattr(element, 'component_id') or element.component_id is None:
            if meta.get("attributes") and isinstance(meta["attributes"], dict):
                element.component_id = meta["attributes"].get("id")
            if not element.component_id and element.custom_attributes:
                element.component_id = element.custom_attributes.get("id")

        # Store component_type ONLY if not already set
        if not hasattr(element, 'component_type') or element.component_type is None:
            element.component_type = meta.get("type")

    def parse_component_list(components: Optional[List[Dict[str, Any]]],
                             parent: Optional[Dict[str, Any]] = None) -> List[ViewComponent]:
        """Parse a list of GrapesJS components into BUML ViewComponents. ``parent``: the component whose
        text beside its elements is kept as well."""
        parsed_children: List[ViewComponent] = []
        for index, child in enumerate(components or []):
            result = parse_component_node(child)
            if parent is not None and isinstance(child, dict):
                is_break = str(child.get("tagName", "")).lower() == "br"
                if is_break or child.get("type") == "textnode":
                    content = "\n" if is_break else _loose_text_content(child, parent)
                    result = content and Text(name=get_unique_name({}, "LooseText"), content=content,
                                              description="Text element", tag_name=LOOSE_TEXT_TAG)
            if not result:
                continue
            if isinstance(result, list):
                for sub_index, item in enumerate(result):
                    # Preserve JSON order with display_order
                    if not hasattr(item, 'display_order'):
                        setattr(item, 'display_order', index + (sub_index * 0.01))
                    else:
                        item.display_order = index + (sub_index * 0.01)
                parsed_children.extend(result)
            else:
                # Preserve JSON order with display_order
                if not hasattr(result, 'display_order'):
                    setattr(result, 'display_order', index)
                else:
                    result.display_order = index
                # A component the editor's trace records is the element a trace refers to by its editor id.
                if isinstance(result, ViewElement) and is_traced_component(child):
                    attributes = child.get("attributes") if isinstance(child.get("attributes"), dict) else {}
                    editor_ids.assign(result, attributes.get("id"))
                parsed_children.append(result)
        return parsed_children

    def parse_component_node(component: Dict[str, Any]):
        """
        Parse a single GrapesJS component into a BUML ViewComponent.
        Dispatches to specialized parsers based on component type.
        """
        if not isinstance(component, dict):
            return None

        comp_type = str(component.get("type", "")).lower()
        tag = str(component.get("tagName", "")).lower()
        comp_name = str(component.get("name", "")).lower()

        # Drop head-only tags from body content
        if tag in {"meta", "title", "link", "script", "style", "base"}:
            return None

        # Skip wrapper, textnode, and comment nodes
        if comp_type == "wrapper":
            return parse_component_list(component.get("components"), component)
        if comp_type in ("textnode", "comment"):
            return None

        # Resolve styling
        styling = resolve_component_styling(component, style_map)

        # Prepare metadata - preserve ALL JSON data for fidelity
        attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
        class_list = css_class_names(component)
        meta = {
            "type": component.get("type"),  # Store original component type
            "tagName": component.get("tagName"),
            "classList": class_list,
            "attributes": attributes,
            "inlineStyle": component.get("style"),
        }

        # Set default tagName for known types
        if not meta["tagName"]:
            default_tags = {
                "button": "button",
                "link": "a",
                "label": "label",
                "link-button": "a",
                "checkbox": "input",
                "map": "iframe",
                "tabs": "div",
                "tab-container": "div",
                "tab-contents": "div",
                "tab-content": "div",
                "tab": "button",
                "comment": "div",
                "svg": "svg",
                "text": "div",
                "row": "tr",
                "cell": "td",
            }
            meta["tagName"] = default_tags.get(comp_type)

        # Handle iframe/img src attribute
        if meta["tagName"] in {"iframe", "img"} and isinstance(attributes, dict):
            attributes.setdefault("src", component.get("src"))

        # === CHART PARSERS ===
        if comp_type == "line-chart":
            element = parse_line_chart(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "LineChart")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "bar-chart":
            element = parse_bar_chart(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "BarChart")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "pie-chart":
            element = parse_pie_chart(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "PieChart")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "radar-chart":
            element = parse_radar_chart(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "RadarChart")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "radial-bar-chart":
            element = parse_radial_bar_chart(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "RadialBarChart")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "table":
            element = parse_table(component, class_model, domain_model)
            if element:
                if styling:
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "Table")
                apply_chart_colors(element, attributes)
                attach_meta(element, meta)
            return element

        if comp_type == "metric-card":
            element = parse_metric_card(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "MetricCard")
                attach_meta(element, meta)
            return element

        if comp_type == "agent-component":
            element = parse_agent_component(component, class_model, domain_model)
            if element:
                if styling:  # Only assign if styling exists
                    element.styling = styling
                element.name = get_unique_name(component, element.name or "AgentComponent")
                attach_meta(element, meta)
            return element

        if comp_type == "login":
            element = parse_login_component(component)
            element.styling = styling
            element.name = get_unique_name(component, element.name)
            attach_meta(element, meta)
            return element

        # === RECORD PARSERS (the details of one record, a list of cards) ===
        if comp_type in {"record-details", "card-list"}:
            parse_record_component = parse_record_details if comp_type == "record-details" else parse_card_list
            element = parse_record_component(component, class_model, domain_model)
            element.styling = styling
            element.name = get_unique_name(component, element.name)
            attach_meta(element, meta)
            return element

        # === BUTTON PARSER ===
        if comp_type in {"button", "action-button"} or tag == "button":
            name = get_unique_name(component, "Button")
            button = parse_button(component, styling, name, meta, parse_component_list)
            attach_meta(button, meta)
            return button

        # === ALERT PARSER (BESSER GUI editor blocks) ===
        if comp_type == "gui-alert" or (
            isinstance(attributes, dict) and attributes.get("data-gui-type") == "Alert"
        ):
            name = get_unique_name(component, "Alert")
            alert = parse_alert(component, styling, name, meta)
            attach_meta(alert, meta)
            return alert

        # === BESSER GUI INPUT BLOCKS ===
        # These are wrapper <div> components with a data-gui-type attribute that
        # specifies the BESSER InputFieldType (e.g. "Slider", "Toggle", …).
        _gui_input_types = {
            "gui-input-text", "gui-input-number", "gui-input-password",
            "gui-input-email", "gui-input-search", "gui-input-url",
            "gui-input-tel", "gui-input-date", "gui-input-time",
            "gui-input-datetime", "gui-input-slider", "gui-input-spinner",
            "gui-input-dropdown", "gui-input-toggle", "gui-input-checkbox",
            "gui-input-radio", "gui-input-checkbox-group", "gui-input-multi-select",
            "gui-input-textarea", "gui-input-rating", "gui-input-color",
            "gui-input-file",
        }
        _has_gui_type_attr = (
            isinstance(attributes, dict)
            and attributes.get("data-gui-type") is not None
            and attributes.get("data-gui-type") != "Alert"
            and attributes.get("data-gui-type") != "Form"
        )
        if comp_type in _gui_input_types or _has_gui_type_attr:
            name = get_unique_name(component, "InputField")
            input_field = parse_input_field(component, styling, name, meta)
            attach_meta(input_field, meta)
            return input_field

        # === FORM PARSER (gui-form block OR plain <form> tag) ===
        if comp_type in {"form", "gui-form"} or tag == "form" or (
            isinstance(attributes, dict) and attributes.get("data-gui-type") == "Form"
        ):
            name = get_unique_name(component, "Form")
            form = parse_form(component, styling, name, meta, parse_component_list, class_model, domain_model)
            attach_meta(form, meta)
            return form

        # === INPUT FIELD PARSER (plain HTML inputs) ===
        if comp_type in INPUT_COMPONENT_TYPES or tag in INPUT_COMPONENT_TYPES:
            name = get_unique_name(component, "InputField")
            input_field = parse_input_field(component, styling, name, meta)
            attach_meta(input_field, meta)
            return input_field

        # === LABEL (OR OTHER TEXT) AROUND AN INPUT (its input is kept, labelled with its text) ===
        if is_text_element(comp_type, tag) and wraps_input(component):
            name = get_unique_name(component, "Container")
            container = parse_label_around_input(component, styling, name, meta, parse_component_list)
            attach_meta(container, meta)
            return container

        # === LINK PARSER (before text: a text-type <a> is still a link) ===
        if comp_type in {"link", "link-button"} or tag == "a":
            name = get_unique_name(component, "Link")
            children = mixed_content(component)
            if children:
                # An image, an icon or styled words in a link: a container drawn as <a>
                meta["tagName"] = "a"
                link = parse_container({**component, "components": children}, styling, name, meta, parse_component_list)
            else:
                link = parse_link(component, styling, name, meta)
            attach_meta(link, meta)
            return link

        # === TEXT PARSER ===
        if comp_type == "text" or tag in TEXT_TAGS:
            name = get_unique_name(component, "Text")
            children = mixed_content(component) if tag != "label" else None
            if children:
                # Bold words, links and icons in a text: a container of its parts, with the text's own tag
                text_element = parse_container({**component, "components": children}, styling, name, meta,
                                               parse_component_list)
            else:
                text_element = parse_text(component, styling, name, meta)
            attach_meta(text_element, meta)
            return text_element

        # === IMAGE PARSER ===
        if tag == "img" or comp_type == "image":
            name = get_unique_name(component, "Image")
            image = parse_image(component, styling, name, meta)
            attach_meta(image, meta)
            return image

        # === MAP PARSER ===
        if comp_type == "map":
            name = get_unique_name(component, "Map")
            map_component = parse_map(component, class_model, domain_model)
            map_component.name = name
            map_component.styling = styling
            attach_meta(map_component, meta)
            return map_component

        # === EMBEDDED CONTENT PARSER ===
        # The editor leaves out the tag of its own block
        if tag == "iframe" or comp_type == "embedded-content":
            name = get_unique_name(component, "EmbeddedContent")
            embedded = parse_embedded_content(component, styling, name, meta)
            attach_meta(embedded, meta)
            return embedded

        # === MENU PARSER ===
        # A <nav> or list of links is a container of links instead, so each link keeps its look
        if comp_type == "menu":
            name = get_unique_name(component, "Menu")
            menu = parse_menu(component, styling, name, meta)
            attach_meta(menu, meta)
            return menu

        # === DATALIST PARSER ===
        if comp_type in {"list", "data-list", "table"} or (tag in {"ul", "ol", "table"} and has_data_binding(component)):
            name = get_unique_name(component, "DataList")
            data_list = parse_data_list(component, styling, name, meta, class_model, domain_model)
            attach_meta(data_list, meta)
            return data_list

        # === TEXT-ONLY ELEMENT (a div holding just text, not a container) ===
        if _holds_only_text(component):
            meta["tagName"] = meta["tagName"] or "div"  # GrapesJS's default tag
            name = get_unique_name(component, "Text")
            text_element = parse_text(component, styling, name, meta)
            attach_meta(text_element, meta)
            return text_element

        # === CONTAINER PARSER ===
        if comp_type in CONTAINER_TYPES or tag in CONTAINER_TAGS or comp_name in CONTAINER_TYPES:
            name = get_unique_name(component, "Container")
            container = parse_container(component, styling, name, meta, parse_component_list)
            attach_meta(container, meta)

            # Ensure ViewContainers have stable IDs even if JSON doesn't provide one
            if not container.component_id:
                # Generate stable ID from component name or position
                container.component_id = f"container_{name.lower()}"

            return container

        # === GENERIC COMPONENT ===
        name = get_unique_name(component, (tag or comp_type) or "Component")
        generic = parse_generic_component(component, styling, name, meta, parse_component_list)
        attach_meta(generic, meta)

        # Preserve original metadata for React generator fidelity
        if isinstance(generic, ViewComponent):
            attributes = component.get("attributes", {})
            generic.component_id = attributes.get("id") or component.get("id")
            generic.component_type = component.get("type")
            generic.tag_name = component.get("tagName") or meta.get("tagName")
            generic.css_classes = css_class_names(component)
            generic.custom_attributes = html_attributes(attributes)
            # Preserve layout if available
            if hasattr(generic, "layout") and hasattr(styling, "layout") and styling.layout:
                generic.layout = styling.layout

        return generic

    def resolve_class(class_ref):
        """A domain class from the editor's class id, or from its name."""
        if not domain_model or not class_ref:
            return None
        class_el = get_element_by_id(class_model, class_ref)
        class_name = (_element_name(class_el) if class_el else None) or class_ref
        return domain_model.get_class_by_name(class_name)

    # Extract GUI model name
    raw_title = title or gui_diagram.get("title", "GUI")
    gui_name = sanitize_name(raw_title) or "GUI"

    # The app's page element has the page id, not the id of the page body in the editor.
    body_page_ids = {
        body_id: str(page["id"]) for page in gui_model_json.get("pages", []) if page.get("id")
        for frame in page.get("frames", [])
        if (body_id := ((frame.get("component") or {}).get("attributes") or {}).get("id"))
    }

    # Create GUI model
    gui_model = GUIModel(
        name=gui_name,
        package="",
        versionCode="1.0",
        versionName="1.0",
        modules=set(),
        description=str(raw_title or "Generated GUI"),
        stylesheet=build_stylesheet(gui_model_json.get("styles", []), body_page_ids),
    )
    if gui_model_json.get("currency"):
        try:
            gui_model.currency = gui_model_json["currency"]
        except ValueError as error:
            logger.warning("%s; using %s", error, gui_model.currency)

    # Parse pages/screens
    pages = gui_model_json.get("pages", [])
    screen_list: List[Screen] = []
    start_screens: List[Screen] = []  # The screens of the pages marked as start page
    lost_record_screens: List[Screen] = []  # Those of the pages that show a record of a class that is gone
    page_id_to_screen: Dict[str, Screen] = {}  # Map page IDs to Screen objects
    routes = _page_routes(pages)

    for page_index, page in enumerate(pages):
        page_id = page.get("id")  # Get the page ID for target-screen resolution
        frames = page.get("frames", [])
        for frame_index, frame in enumerate(frames):
            wrapper = frame.get("component", {}) or {}
            screen_fallback = _screen_fallback(page, page_index, frame_index)
            screen_name = get_unique_name(wrapper, screen_fallback)

            # Extract screen properties
            page_attrs = page.get("attributes", {}) or {}
            screen_size = "Medium"
            x_dpi = ""
            y_dpi = ""

            if isinstance(page_attrs, dict):
                screen_size = page_attrs.get("screen-size") or page_attrs.get("viewport-size") or "Medium"
                x_dpi = str(page_attrs.get("x-dpi") or page_attrs.get("dpi") or "")
                y_dpi = str(page_attrs.get("y-dpi") or page_attrs.get("dpi") or "")

            screen = Screen(
                name=screen_name,
                description=str(page.get("name") or screen_fallback),
                view_elements=set(),
                record_class=resolve_class(page.get("record_class")),
                x_dpi=x_dpi,
                y_dpi=y_dpi,
                screen_size=screen_size,
                route_path=routes[(page_index, frame_index)],
                display_order=len(screen_list),
            )
            styling = resolve_component_styling(wrapper, style_map)
            if styling:  # Only assign if styling exists
                screen.styling = styling

            # Store page metadata for code generation
            if hasattr(screen, 'component_id'):
                screen.component_id = page_id
            else:
                setattr(screen, 'page_id', page_id)
            # The page is the screen a trace refers to (by the page id, as the editor's trace does).
            if frame_index == 0:
                editor_ids.assign(screen, page_id)

            # Set layout if present in styling
            if hasattr(screen, 'styling') and screen.styling and hasattr(screen.styling, 'layout') and screen.styling.layout:
                screen.layout = screen.styling.layout

            children = parse_component_list(wrapper.get("components"))
            screen.view_elements = set(children)
            screen_list.append(screen)
            if page.get("record_class") and screen.record_class is None:
                logger.warning("The page %r shows a record of the unknown class %r; it shows none",
                               screen.description, page["record_class"])
                lost_record_screens.append(screen)
            if frame_index == 0 and parse_bool(page.get("is_main_page"), False):
                start_screens.append(screen)

            # Map page ID to screen for target-screen resolution
            if page_id:
                page_id_to_screen[page_id] = screen
                # Also map with "page:" prefix that GrapesJS uses
                page_id_to_screen[f"page:{page_id}"] = screen

    # The start page: the one marked in the editor, else the first. A record page needs a record to
    # show, so it is the start page only when there is no other page.
    main_screen = next(
        (screen for screen in (*start_screens, *screen_list) if screen.record_class is None),
        screen_list[0] if screen_list else None,
    )
    if main_screen is not None:
        main_screen.is_main_page = True

    # Helper function to find component by ID recursively
    def find_component_by_id(elements, component_id):
        """Recursively search for a component by its editor id, then by name.

        The editor stores the table's ``id`` attribute (e.g. ``table-book``),
        which the element's sanitized name (``table_book``) does not match.
        """
        def search(elements, matches):
            for element in elements:
                if matches(element):
                    return element
                if isinstance(element, ViewContainer) and hasattr(element, 'view_elements'):
                    found = search(element.view_elements, matches)
                    if found:
                        return found
            return None

        return (
            search(elements, lambda e: getattr(e, 'component_id', None) == component_id)
            or search(elements, lambda e: getattr(e, 'name', None) == component_id)
        )

    # Post-processing: Resolve Action and Button class references
    def resolve_action_references(elements, screen):
        """Recursively resolve Action references (target_screen, target_class) and Button class references
        of the elements of ``screen``."""
        for element in elements:
            # Resolve Button class references (method_btn, entity_class, instance_source)
            if isinstance(element, Button):
                # Resolve method_btn for Run Method action
                if hasattr(element, '_method_class_id') and hasattr(element, '_method_id'):
                    method_id = getattr(element, '_method_id')

                    method_class = resolve_class(getattr(element, '_method_class_id'))
                    # The editor names the method by its row id; a method without one, by its name.
                    row = get_element_by_id(class_model, method_id) or {}
                    method_name = clean_method_name(_element_name(row) or str(method_id))
                    if method_class:
                        # is_instance_method is already set by the parser
                        element.method_btn = next(
                            (m for m in method_class.methods if m.name == method_name), None)

                # Resolve entity_class for CRUD operations
                if hasattr(element, '_entity_class_id'):
                    entity_class = resolve_class(getattr(element, '_entity_class_id'))
                    if entity_class:
                        element.entity_class = entity_class

                # Resolve instance_source (Table component reference)
                if element.instance_source and isinstance(element.instance_source, str):
                    # A row is chosen on the page of the button; only "create" opens the table of another page
                    places = screen_list if element.actionType == ButtonActionType.Create else [screen]
                    component = next(filter(None, (
                        find_component_by_id(place.view_elements, element.instance_source) for place in places)), None)
                    if component is None:
                        # Its table was deleted or replaced: the button works as one that never named a table
                        logger.warning(
                            "The button %r of the page %r works on the table %r, which is not there: it now takes "
                            "the table of its class on its page, the open record, or asks for the record.",
                            element.name, screen.description or screen.name, element.instance_source)
                    element.instance_source = component

                # Resolve target_screen for Navigate action
                if element.targetScreen is None and element.actionType == ButtonActionType.Navigate:
                    # Try to find target screen from events
                    if hasattr(element, 'events'):
                        for event in element.events:
                            for action in event.actions:
                                if isinstance(action, Transition) and hasattr(action, '_target_screen_id'):
                                    target_id = getattr(action, '_target_screen_id')
                                    target_screen = page_id_to_screen.get(target_id)
                                    if not target_screen:
                                        target_screen = next((s for s in screen_list if s.name == target_id), None)
                                    if target_screen:
                                        element.targetScreen = target_screen
                                        action.target_screen = target_screen
                                        break

                # Check if element has events
                if hasattr(element, 'events'):
                    for event in element.events:
                        for action in event.actions:
                            # Resolve Transition target_screen
                            if isinstance(action, Transition) and hasattr(action, '_target_screen_id'):
                                target_id = getattr(action, '_target_screen_id')
                                # Try to resolve by page ID first (e.g., "page:nvPCYoWq2RVUadd9w")
                                target_screen = page_id_to_screen.get(target_id)
                                # Fall back to matching by screen name if ID lookup fails
                                if not target_screen:
                                    target_screen = next((s for s in screen_list if s.name == target_id), None)
                                if target_screen:
                                    action.target_screen = target_screen

                            # Resolve CRUD target_class (the editor stores the class id)
                            if isinstance(action, (Create, Read, Update, Delete)) and hasattr(action, '_target_class_name'):
                                target_class = resolve_class(getattr(action, '_target_class_name'))
                                if target_class:
                                    action.target_class = target_class

            # Recursively process children in containers
            if isinstance(element, ViewContainer) and hasattr(element, 'view_elements'):
                resolve_action_references(element.view_elements, screen)

    # Every way a link may name a page: its id, route, name or screen name.
    screens_by_key: Dict[str, Screen] = {}
    for page_id, screen in page_id_to_screen.items():
        screens_by_key.setdefault(_page_key(page_id), screen)
    for screen in screen_list:
        for reference in (screen.route_path, screen.description, screen.name):
            screens_by_key.setdefault(_page_key(reference), screen)
    # A page named with symbols only has an empty key, and so has a link that names no page
    screens_by_key.pop("", None)

    def linked_screen(href, navigate_to=None):
        """The page a link opens: the one ``data-navigate-to`` names, else the
        one a site-relative ``href`` names by route, name or id (``/`` is the start page)."""
        named = screens_by_key.get(_page_key(navigate_to))
        if named or not href or _is_not_a_page_href(str(href)):
            return named
        if str(href).strip() == "/":
            return next((screen for screen in screen_list if screen.is_main_page), None)
        return screens_by_key.get(_page_key(href))

    def resolve_page_links(elements):
        """Point links and menu items that open a page of this GUI at its route."""
        for element in elements:
            if isinstance(element, Link):
                target = linked_screen(element.url, (element.custom_attributes or {}).get("data-navigate-to"))
                if target is not None:
                    element.url = target.route_path
            elif isinstance(element, Menu):
                for item in element.menuItems:
                    target = linked_screen(item.url, getattr(item, "_navigate_to", None))
                    if target is not None:
                        item.url = target.route_path
            if isinstance(element, ViewContainer):
                if element.tag_name == "a":  # a link around an image or styled words
                    target = linked_screen(element.custom_attributes.get("href"),
                                           element.custom_attributes.get("data-navigate-to"))
                    if target is not None:
                        element.custom_attributes["href"] = target.route_path
                resolve_page_links(element.view_elements)

    def referenced_screen(element, key):
        """The page the setting ``key`` of a component names, or None (with a warning when it names none)."""
        reference = (element.custom_attributes or {}).get(key)
        if not reference:
            return None
        target = page_id_to_screen.get(reference) or linked_screen(None, navigate_to=reference)
        if target is None:
            logger.warning("Setting %s of the component %r names the unknown page %r; it is ignored",
                           key, element.name, reference)
        return target

    def transition_target(button):
        """The page a button opens, or None."""
        actions = button_actions(button) if button is not None else []
        return next((action.target_screen for action in actions if isinstance(action, Transition)), None)

    def resolve_record_references(elements, record_class, lost_class):
        """Resolve what a component of a page says about other pages and about the open record."""
        for element in elements:
            if isinstance(element, RecordCollection):
                element.row_screen = referenced_screen(element, "row-screen")
            elif isinstance(element, Form):
                element.success_screen = (referenced_screen(element, "data-success-screen")
                                          or transition_target(submit_button(element)))
                if element.mode == "edit" and element.data_binding is not None and record_class is None:
                    logger.warning("The form %r changes the open record, but its page shows no record", element.name)
            end_name = (element.custom_attributes or {}).get("context-end")
            # A chart draws the records of its series: the setting of the chart is theirs
            for bound in (element, *(getattr(element, "series", None) or ())) if end_name else ():
                if getattr(bound, "data_binding", None) is None:
                    continue
                end = None if lost_class else find_context_end(
                    end_name, record_class, bound.data_binding.domain_concept, class_model)
                if end is not None or (record_class is None and not lost_class):
                    bound.data_binding.context_end = end
                else:
                    # The end or the class was renamed or deleted: every record would look as if it belonged to the open one
                    if bound is not element:
                        logger.warning("The series %r of the chart %r shows nothing: the chart is kept to the %r of "
                                       "the open record, which do not lead to %s.",
                                       bound.label or bound.name, element.name, end_name,
                                       bound.data_binding.domain_concept.name)
                    bound.data_binding = None
            if isinstance(element, ViewContainer):
                resolve_record_references(element.view_elements, record_class, lost_class)

    # Apply resolution to all screens
    for screen in screen_list:
        if hasattr(screen, 'view_elements'):
            resolve_action_references(screen.view_elements, screen)
            resolve_page_links(screen.view_elements)
            resolve_record_references(screen.view_elements, screen.record_class, screen in lost_record_screens)
    warn_unconnected_components(screen_list)

    # Create module and finalize
    module_name = register_name(f"{gui_name}_Module", "Module")
    dashboard_module = Module(name=module_name, screens=set(screen_list))
    gui_model.modules = {dashboard_module}

    # style_entries is only used for the editor round-trip (buml_to_json),
    # not by any code generator. All styling is already captured in per-component
    # Styling objects (element-id rules) and in gui_model.stylesheet (all other rules).
    # TODO: rebuild styles from per-component Styling in buml_to_json, then remove this field entirely.
    # normalized_styles = []
    # for style_entry in gui_model_json.get("styles", []):
    #     normalized_entry = dict(style_entry)
    #     selectors = normalized_entry.get("selectors", [])
    #     normalized_selectors = []
    #     for selector in selectors:
    #         if isinstance(selector, dict):
    #             name = selector.get("name")
    #             if name:
    #                 if not name.startswith(('.', '#', '*', '[')):
    #                     name = f".{name}"
    #                 normalized_selectors.append(name)
    #         elif isinstance(selector, str):
    #             normalized_selectors.append(selector)
    #     normalized_entry["selectors"] = normalized_selectors
    #     if normalized_selectors:
    #         normalized_styles.append(normalized_entry)
    # gui_model.style_entries = normalized_styles

    return gui_model
