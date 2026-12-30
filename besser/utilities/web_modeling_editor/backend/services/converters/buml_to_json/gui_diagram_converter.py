"""
GUI Diagram converter module for BUML to JSON conversion.
Reconstructs GrapesJS-compatible JSON structures from BUML GUI models.
"""
from __future__ import annotations
import inspect
import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)
from besser.generators.react.serialization import _validation_rules
from besser.utilities.gui_forms import elements_in_order, field_labels, form_inputs, submit_button
from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.BUML.metamodel.gui import (
    Alert,
    Button,
    ButtonActionType,
    DataList,
    EmbeddedContent,
    Form,
    GUIModel,
    Image,
    InputField,
    InputFieldType,
    Link,
    Menu,
    RecordDetails,
    Screen,
    Text,
    ViewComponent,
    ViewContainer,
)
from besser.BUML.metamodel import gui as _gui_module
from besser.BUML.metamodel.gui import binding as _binding_module
from besser.BUML.metamodel.gui import dashboard as _dashboard_module
from besser.BUML.metamodel.gui import events_actions as _events_module
from besser.BUML.metamodel import structural as _structural_module
from besser.utilities.utils import display_order_key, sort_by_timestamp, sort_screens
from besser.utilities.buml_code_builder.common import (
    bind_association_end,
    bind_class_members,
    bind_data_source,
    bind_domain_class,
    bind_domain_element,
    bind_domain_field,
    attribute_var_name,
    build_data_binding,
)
from besser.BUML.metamodel.gui.dashboard import (
    DEFAULT_AGENT_TITLE,
    AgentComponent,
    BarChart,
    FieldColumn,
    LookupColumn,
    ExpressionColumn,
    LineChart,
    LoginComponent,
    Map,
    MetricCard,
    PieChart,
    RadarChart,
    RadialBarChart,
    Table,
)
from besser.BUML.metamodel.gui.events_actions import (
    Create,
    Delete,
    Read,
    Transition,
    Update,
)
from besser.BUML.metamodel.gui.graphical_ui import LOOSE_TEXT_TAG
from besser.BUML.metamodel.gui.style import LayoutType, Styling
from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    SAFE_DATETIME_MODULE,
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    fresh_primitive_types,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.constants import (
    FORMER_CHART_COLORS,
    INPUT_TYPE_MAP,
)

# Namespace root used to decide which objects a GUI BUML section may name.
_METAMODEL_PREFIX = "besser.BUML.metamodel"
# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def gui_buml_to_json(buml_content: str, context_code: Optional[str] = None,
                     class_diagrams: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """
    Convert BUML GUI model Python code to GrapesJS JSON format.
    Args:
        buml_content: GUI model Python code as string
        context_code: The B-UML code of the class diagrams the GUI refers to
        class_diagrams: Those class diagrams as the editor has them, in the same order, so that the GUI
            refers to their elements by id
    Returns:
        Dictionary representing GrapesJS project data with pages structure
    """
    if not buml_content or not buml_content.strip():
        return _empty_gui_project()
    gui_model = _parse_gui_model(buml_content, context_code, class_diagrams)
    if not gui_model:
        return _empty_gui_project()
    try:
        return _serialize_gui_model(gui_model)
    except Exception as exc:
        # An empty page here would look like an imported GUI.
        raise ValueError(f"Failed to read the GUI model: {exc}") from exc
def extract_gui_section(content: str) -> str:
    """
    Extract the GUI MODEL section from BUML project content.
    Args:
        content: Full project BUML content
    Returns:
        GUI model section content
    """
    pattern = r"# GUI MODEL #(.*?)(?:# (?:STRUCTURAL|OBJECT|AGENT|STATE MACHINE|PROJECT DEFINITION)|$)"
    match = re.search(pattern, content, re.DOTALL)
    return match.group(1).strip() if match else ""
def parse_gui_buml_content(content: str) -> Optional[Dict[str, Any]]:
    """
    Parse BUML GUI model content and convert to JSON.
    Args:
        content: GUI model BUML Python code
    Returns:
        Dictionary with GUI model data or None if parsing fails
    """
    if not content or not content.strip():
        return None
    try:
        return gui_buml_to_json(content)
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.error("Could not parse GUI BUML content: %s", exc)
        return None
# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _metamodel_namespace() -> Dict[str, Any]:
    """Return the B-UML names a GUI BUML section may reference, keyed by name.

    Derived from the metamodel modules rather than hand-listed. The previous
    hand-written mapping had drifted: the GUI code builder emitted
    ``FieldColumn``, ``LookupColumn``, ``ExpressionColumn`` and ``Series``,
    but this reader had never been told about them, so exporting a project
    containing a table and importing it back failed with ``NameError``.

    The structural metamodel is included because a GUI section legitimately
    refers to the domain elements it binds to -- ``FieldColumn(field=Guest_id)``
    names a ``Property`` defined in the structural section, which the project
    converter prepends as context. Both classes (``Class``, ``Property``) and
    module-level metamodel instances (``StringType`` and the other primitive
    types) are collected, since the emitted code uses both.
    """
    return _namespace_of(
        _gui_module, _dashboard_module, _events_module, _binding_module
    )


def _structural_namespace() -> Dict[str, Any]:
    """Return the structural metamodel names, for the domain context only.

    Kept separate from the GUI vocabulary because ``Parameter`` means two
    different classes: ``gui.events_actions.Parameter`` in a GUI section and
    ``structural.Parameter`` in a method signature. Executing the domain code
    against the GUI namespace bound the wrong one and raised
    ``Parameter.__init__() got an unexpected keyword argument 'type'``.
    """
    return _namespace_of(_structural_module)


def _namespace_of(*modules) -> Dict[str, Any]:
    """Collect the public metamodel classes and instances exported by modules."""
    namespace: Dict[str, Any] = {}
    for module in modules:
        for attr_name, attr in vars(module).items():
            if attr_name.startswith("_"):
                continue
            origin = attr.__module__ if inspect.isclass(attr) else type(attr).__module__
            if origin.startswith(_METAMODEL_PREFIX):
                namespace.setdefault(attr_name, attr)
    return namespace


def _bind_domain_aliases(domain_model: DomainModel, namespace: Dict[str, Any]) -> None:
    """Bind ``ClassName_attributeName`` for every attribute a class exposes.

    A GUI section refers to domain properties by this convention, but the
    domain model builder only emits a variable for the class that *declares*
    an attribute. For an inherited attribute the GUI side historically wrote
    the binding class instead, e.g. ``Guest_id`` for ``Person.id`` -- a name
    nothing defined. Binding the convention against ``all_attributes()``
    resolves both spellings exactly: ``Guest`` really does expose ``id``, so
    ``Guest_id`` and ``Person_id`` denote the same Property. Existing exports
    therefore load, and nothing is guessed.
    """
    for domain_class in domain_model.types:
        get_attrs = getattr(domain_class, "all_attributes", None)
        if not callable(get_attrs):
            continue
        try:
            attributes = get_attrs()
        except Exception:  # pragma: no cover - defensive
            continue
        for attribute in attributes:
            namespace.setdefault(attribute_var_name(domain_class.name, attribute.name), attribute)


def _assign_editor_ids(domain_model: DomainModel, class_diagram: Dict[str, Any]) -> None:
    """Give the classes, attributes and methods of ``domain_model`` their ids in the editor's class diagram."""
    nodes = {node["data"].get("name"): node for node in class_diagram.get("nodes") or [] if node.get("type") == "class"}
    for cls in domain_model.get_classes():
        node = nodes.get(cls.name)
        if node is None:
            continue
        cls.id = node["id"]
        for members, rows in ((cls.attributes, "attributes"), (cls.methods, "methods")):
            ids = {row["name"]: row["id"] for row in node["data"].get(rows) or []}
            for member in members:
                member.id = ids.get(member.name)


def _parse_gui_model(content: str, context_code: Optional[str] = None,
                     class_diagrams: Sequence[Dict[str, Any]] = ()) -> Optional[GUIModel]:
    """Execute BUML GUI python content and return the first GUIModel found."""
    # The GUI vocabulary is derived from the metamodel (see _metamodel_namespace),
    # but execution still goes through the AST-allowlist loader, not exec().
    allowed_names: Dict[str, Any] = {
        **_metamodel_namespace(),
        "set": set,
        # Emitted GUI code calls this to resolve a domain-bound DataBinding.
        # It replaces an inline globals()/if/generator-expression block that the
        # safe loader refused, which made such models un-importable.
        "bind_domain_element": bind_domain_element,
        "bind_domain_field": bind_domain_field,
        "bind_domain_class": bind_domain_class,
        "bind_class_members": bind_class_members,
        "build_data_binding": build_data_binding,
        "bind_data_source": bind_data_source,
        "bind_association_end": bind_association_end,
    }
    # The GUI code may use these names for its own variables: a page called "List",
    # or a component called like an association of the domain model.
    shadowable_names: Dict[str, Any] = {"domain_model": None, "list": list, "tuple": tuple, "dict": dict}
    # Execute the domain context first so the GUI code can name the domain
    # elements it binds to, then bind the ClassName_attributeName aliases
    # the GUI section uses before running it.
    if context_code:
        # Run the domain code against the structural vocabulary, not the GUI
        # one, so names that mean different things in the two metamodels
        # (Parameter) resolve correctly on each side. It goes through the same
        # safe loader as every other uploaded section.
        context_names: Dict[str, Any] = {
            **_structural_namespace(),
            # Not the process-wide StringType & co., which an upload could rename.
            **fresh_primitive_types(),
            "UNLIMITED_MAX_MULTIPLICITY": _structural_module.UNLIMITED_MAX_MULTIPLICITY,
            # Element timestamps: ``timestamp=datetime.datetime.fromisoformat(...)``.
            "datetime": SAFE_DATETIME_MODULE,
            "set": set,
            "list": list,
            "dict": dict,
            "tuple": tuple,
        }
        try:
            context_vars = safe_load_buml(context_code, context_names)
        except Exception as exc:
            raise ValueError(f"Failed to execute domain context: {exc}") from exc
        # Carry over what the domain code *built* -- the DomainModel and the
        # Class/Property/Enumeration objects the GUI section binds to -- and
        # not the structural vocabulary itself, which would shadow the GUI
        # classes of the same name.
        for context_name, context_value in context_vars.items():
            if context_name.startswith("__") or inspect.isclass(context_value):
                continue
            shadowable_names[context_name] = context_value
        domain_models = [value for value in context_vars.values() if isinstance(value, DomainModel)]
        for domain_model in domain_models:
            _bind_domain_aliases(domain_model, shadowable_names)
        for domain_model, class_diagram in zip(domain_models, class_diagrams):
            _assign_editor_ids(domain_model, class_diagram)
    try:
        local_vars = safe_load_buml(content, allowed_names, shadowable_names)
    except Exception as exc:
        raise ValueError(f"Failed to execute GUI BUML content: {exc}") from exc
    gui_candidates = [
        value for value in local_vars.values() if isinstance(value, GUIModel)
    ]
    if not gui_candidates:
        gui_candidates = [
            value for value in shadowable_names.values() if isinstance(value, GUIModel)
        ]
    return gui_candidates[0] if gui_candidates else None
# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------
def _serialize_gui_model(gui_model: GUIModel) -> Dict[str, Any]:
    """Serialize a GUIModel instance into GrapesJS JSON structure."""
    pages: List[Dict[str, Any]] = []
    seen_screen_ids: set[str] = set()
    menu_ids: set[str] = set()
    modules = sorted(gui_model.modules or [], key=lambda m: getattr(m, "name", ""))
    for module in modules:
        for screen in sort_screens(module.screens):
            page = _serialize_screen(screen)
            page_id = page.get("id")
            if page_id and page_id in seen_screen_ids:
                continue
            seen_screen_ids.add(page_id)
            for menu in page["frames"][0]["component"].get("components", []):
                # One menu shown on every screen: each page has a component of its own, with an id of its own.
                if menu.get("type") == "menu":
                    attributes = menu["attributes"]
                    if attributes["id"] in menu_ids:
                        attributes["id"] = f"{attributes['id']}-{page_id}"
                    menu_ids.add(attributes["id"])
            pages.append(page)
    if not pages:
        return _empty_gui_project()
    styles = _denormalize_styles(getattr(gui_model, "style_entries", None) or [])
    styles.extend(_stylesheet_to_styles(getattr(gui_model, "stylesheet", "")))
    project = {
        "pages": pages,
        "styles": styles,
        "assets": [],
        "symbols": [],
        "version": "0.21.13",
    }
    if gui_model.currency != "USD":
        project["currency"] = gui_model.currency
    return project
def _screen_id(screen: Screen) -> str:
    """The id of the page a screen is written as."""
    return (
        getattr(screen, "page_id", None)
        or screen.component_id
        or _slugify(screen.name)
        or _generate_id("page")
    )
def _serialize_screen(screen: Screen) -> Dict[str, Any]:
    """Convert a Screen into a GrapesJS page with a wrapper component."""
    screen_id = _screen_id(screen)
    wrapper_id = getattr(screen, "component_id", None) or screen_id
    wrapper_component = {
        "type": "wrapper",
        "attributes": {"id": wrapper_id},
    }
    wrapper_style = _styling_to_css(getattr(screen, "styling", None))
    if wrapper_style:
        wrapper_component["style"] = wrapper_style
    children = _serialize_children(getattr(screen, "view_elements", []))
    if children:
        wrapper_component["components"] = children
    page_attrs = {}
    if getattr(screen, "screen_size", None):
        page_attrs["screen-size"] = screen.screen_size
    if getattr(screen, "x_dpi", None):
        page_attrs["x-dpi"] = screen.x_dpi
    if getattr(screen, "y_dpi", None):
        page_attrs["y-dpi"] = screen.y_dpi
    frame = {
        "id": _generate_id("frame"),
        "component": wrapper_component,
    }
    page = {
        "id": screen_id,
        "name": screen.description or screen.name or screen_id,
        "frames": [frame],
    }
    if screen.route_path:
        page["route_path"] = screen.route_path
    if screen.is_main_page:
        page["is_main_page"] = True
    if screen.record_class is not None:
        page["record_class"] = _element_ref(screen.record_class)
    if page_attrs:
        page["attributes"] = page_attrs
    return page
def _text_nodes(content: str) -> List[Dict[str, Any]]:
    """The text nodes of ``content``, with a ``<br>`` for each newline."""
    nodes: List[Dict[str, Any]] = []
    for index, line in enumerate(content.split("\n")):
        if index:
            nodes.append({"tagName": "br"})
        if line:
            nodes.append({"type": "textnode", "content": line})
    return nodes
def _serialize_children(elements: Any) -> List[Dict[str, Any]]:
    """The components inside a page or container, in order."""
    children: List[Dict[str, Any]] = []
    for child in _sorted_elements(elements):
        if isinstance(child, Text) and child.tag_name == LOOSE_TEXT_TAG:
            children.extend(_text_nodes(child.content))
        else:
            serialized = _serialize_component(child)
            if serialized:
                children.append(serialized)
    return children
def _serialize_component(element: ViewComponent) -> Dict[str, Any]:
    """Serialize a BUML view element into a GrapesJS component object."""
    component_type = getattr(element, "component_type", None)
    holds_parts = isinstance(element, Button) and bool(element.content)
    if not component_type and not holds_parts:  # the editor draws only the label of an ``action-button``
        component_type = _infer_component_type(element)
    tag_name = getattr(element, "tag_name", None) or ("button" if isinstance(element, Button) else None)
    classes = _serialize_classes(getattr(element, "css_classes", None))
    attributes = _normalize_attributes(dict(getattr(element, "custom_attributes", {}) or {}))
    component_id = getattr(element, "component_id", None) or _generate_id(
        element.__class__.__name__.lower()
    )
    if component_id and "id" not in attributes:
        attributes["id"] = component_id
    _apply_component_specific_attributes(element, attributes)
    node: Dict[str, Any] = {
        "name": getattr(element, "name", None),
    }
    if component_type:
        node["type"] = component_type
    elif isinstance(element, ViewContainer) and not tag_name:
        tag_name = "div"
    if holds_parts:
        tag_name = "button"
    if isinstance(element, InputField) and not _is_html_input(element):
        tag_name = None  # the editor draws its form fields as a box around the <input>
    if tag_name and (component_type, tag_name) != ("text", "div"):  # the default, which the editor leaves out too
        node["tagName"] = tag_name
    if classes:
        node["classes"] = classes
    if attributes:
        node["attributes"] = attributes
    style = _styling_to_css(getattr(element, "styling", None))
    if style:
        node["style"] = style
    children: List[Dict[str, Any]] = []
    if isinstance(element, ViewContainer) and not isinstance(element, Form):
        children.extend(_serialize_children(getattr(element, "view_elements", [])))
    if isinstance(element, Form):
        children.extend(_serialize_form_children(element))
    if isinstance(element, Text):
        children = _text_nodes(element.content or "")
    if isinstance(element, Button):
        label = (
            getattr(element, "label", None)
            or attributes.get("button-label")
            or element.name
            or "Button"
        )
        children = _serialize_children(element.content)
        if not children:
            children = [{"type": "textnode", "content": label}]
    elif isinstance(element, Link) and element.label and not children:
        children = [{"type": "textnode", "content": element.label}]
    elif isinstance(element, Menu) and not children:
        children = _build_menu_components(element)
    if children:
        node["components"] = children
    node = _clean_dict(node)
    # Without the key the editor would draw the element like a new block of its type. A text has no such look; a
    # table's is its width, which it has anyway, so that one written by hand gets the key as well.
    kind = node.get("type")
    if "style" not in node and kind and kind != "text" and (element.component_type or classes or kind == "table"):
        node["style"] = {}
    return node
def _serialize_form_children(form: Form) -> List[Dict[str, Any]]:
    """The content of a form as the editor's canvas shows it: its own elements with the inputs, their
    labels and the submit button in their places, or, for a form without content, one input below the
    other. An input whose label no element shows gets a ``<label>`` of its own; the editor's
    ``gui-input-*`` blocks draw theirs themselves."""
    submit = submit_button(form)
    shown = {field for _, field in field_labels(form.view_elements)}

    def write(element, inside_label=False) -> List[Dict[str, Any]]:
        if element is submit:
            return [_submit_node(form, submit)]
        if isinstance(element, Text) and element.tag_name == LOOSE_TEXT_TAG:
            return _text_nodes(element.content)
        if isinstance(element, InputField):
            return _serialize_form_input(element, with_label=element not in shown and not inside_label)
        node = _serialize_component(element)
        if isinstance(element, ViewContainer) and not isinstance(element, Form):
            is_label = inside_label or (element.tag_name or "").lower() in ("label", "p", "span")
            children = [child for item in _sorted_elements(element.view_elements) for child in write(item, is_label)]
            fields = [item for item in element.view_elements if isinstance(item, InputField)]
            if is_label and len(fields) == 1 and fields[0].label and len(element.view_elements) == 1:
                # The text beside the input is kept as its label only
                children.append({"type": "textnode", "content": f" {fields[0].label}"})
            if children:
                node["components"] = children
        return [node] if node else []

    placed = set(elements_in_order(form.view_elements))
    children = [node for element in _sorted_elements(form.view_elements) for node in write(element)]
    for field in form_inputs(form):
        if field not in placed:
            children.extend(_serialize_form_input(field, with_label=True))
    if submit is None:
        children.append(_submit_node(form))
    return children


def _submit_node(form: Form, button: Optional[Button] = None) -> Dict[str, Any]:
    """The submit button of a form: as it was drawn, else a plain one with the form's text."""
    node = _serialize_component(button) if button is not None else {"tagName": "button"}
    editor_block = node.get("type") == "action-button" and getattr(button, "component_type", None)
    kept = node.get("attributes", {}) if editor_block else dict(getattr(button, "custom_attributes", None) or {})
    attributes = {**kept, "type": "submit"}
    submit_classes = (form.custom_attributes or {}).get("data-submit-class")
    if submit_classes:
        attributes.setdefault("class", submit_classes)
    if not editor_block:
        for key in ("type", "name", "classes"):
            node.pop(key, None)
    return {**node, "tagName": "button", "attributes": attributes,
            "components": [{"type": "textnode", "content": form.submit_label or "Submit"}]}


def _serialize_form_input(field: InputField, with_label: bool) -> List[Dict[str, Any]]:
    """One input of a form, after its ``<label>`` when it needs one; a radio group is written as its
    caption and one labelled radio button per option."""
    serialized = _serialize_component(field)
    label = field.label if with_label else None
    attrs = serialized.get("attributes") or {}
    self_labelled = any(
        str(kind or "").startswith("gui-input-")
        for kind in (serialized.get("type"), attrs.get("data-gui-component"))
    )
    # The editor's radio block keeps its shape (its data-gui-type is its own attribute)
    editor_block = self_labelled or "data-gui-type" in (field.custom_attributes or {})
    label_node: Dict[str, Any] = {"tagName": "label", "components": [{"type": "textnode", "content": label}]}
    if field.field_type == InputFieldType.RadioGroup and field.options and not editor_block:
        return ([label_node] if label else []) + _radio_buttons(field, attrs)
    if attrs.get("id"):
        label_node["attributes"] = {"for": attrs["id"]}
    return [label_node, serialized] if label and not self_labelled else [serialized]


def _radio_buttons(field: InputField, attrs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A RadioGroup as the editor canvas shows it: a ``<label>`` around a radio
    per option, all sharing the group's name (read back as one group)."""
    shared = {key: attrs[key] for key in ("name", "data-field-name") if attrs.get(key)}
    shared.setdefault("name", field.name)
    buttons = []
    for index, option in enumerate(field.options):
        radio = {"type": "radio", **shared, "value": option.value}
        if index == 0 and attrs.get("id"):
            radio["id"] = attrs["id"]
        if field.required:
            radio["required"] = ""
        buttons.append({"tagName": "label", "components": [
            {"tagName": "input", "attributes": radio},
            {"type": "textnode", "content": f" {option.label or option.value}"},
        ]})
    return buttons
# ---------------------------------------------------------------------------
# Attribute builders
# ---------------------------------------------------------------------------
def _apply_component_specific_attributes(element: ViewComponent, attrs: Dict[str, Any]) -> None:
    """Ensure key component traits are exposed in the attributes dictionary."""
    if isinstance(element, Button):
        _apply_button_attributes(element, attrs)
    elif isinstance(element, DataList):
        _apply_data_list_attributes(element, attrs)
    elif isinstance(element, RecordDetails):
        _apply_record_details_attributes(element, attrs)
    elif isinstance(element, LineChart):
        _apply_line_chart_attributes(element, attrs)
    elif isinstance(element, BarChart):
        _apply_bar_chart_attributes(element, attrs)
    elif isinstance(element, PieChart):
        _apply_pie_chart_attributes(element, attrs)
    elif isinstance(element, RadarChart):
        _apply_radar_chart_attributes(element, attrs)
    elif isinstance(element, RadialBarChart):
        _apply_radial_bar_chart_attributes(element, attrs)
    elif isinstance(element, Table):
        _apply_table_attributes(element, attrs)
    elif isinstance(element, MetricCard):
        _apply_metric_card_attributes(element, attrs)
    elif isinstance(element, Map):
        _apply_map_attributes(element, attrs)
    elif isinstance(element, AgentComponent):
        _apply_agent_component_attributes(element, attrs)
    elif isinstance(element, LoginComponent):
        _apply_login_component_attributes(element, attrs)
    elif isinstance(element, Alert):
        _apply_alert_attributes(element, attrs)
    elif isinstance(element, InputField):
        _apply_input_field_attributes(element, attrs)
    elif isinstance(element, Form):
        _apply_form_attributes(element, attrs)
    elif isinstance(element, Image):
        _apply_image_attributes(element, attrs)
    elif isinstance(element, Link):
        _apply_link_attributes(element, attrs)
    elif isinstance(element, EmbeddedContent):
        _apply_embedded_content_attributes(element, attrs)
def _set_attribute(attrs: Dict[str, Any], key: str, value: Any) -> None:
    """Write what the model says, over the value stored when the component was last saved in the editor;
    None (the default) is written by leaving the attribute out."""
    if value is None:
        attrs.pop(key, None)
    else:
        attrs[key] = value
def _set_text(attrs: Dict[str, Any], key: str, value: Optional[str]) -> None:
    """Write a label, title or address as the model says it; an empty one stays as it is stored."""
    if value or attrs.get(key):
        _set_attribute(attrs, key, value or None)
def _set_title(attrs: Dict[str, Any], key: str, component: Any) -> None:
    """Write the title of a chart, table or map: its name where the model gives none."""
    if component.title is None:
        attrs.setdefault(key, component.name)
    else:
        attrs[key] = component.title
def _page_ref(screen: Optional[Screen]) -> Optional[str]:
    """How the editor refers to a page."""
    return f"page:{_screen_id(screen)}" if screen is not None else None
def _field_ref(field: Any, name_key: str = "field") -> Dict[str, str]:
    """An entry of a column or field list: the name and, when it has one, the id of an attribute."""
    reference = {name_key: field.name if hasattr(field, "name") else str(field)}
    if getattr(field, "id", None):
        reference[f"{name_key}Id"] = field.id
    return reference
def _apply_record_collection_attributes(collection: Any, attrs: Dict[str, Any]) -> None:
    """The settings a table and a card list share."""
    _set_attribute(attrs, "row-screen", _page_ref(collection.row_screen))
    _set_attribute(attrs, "sort-direction",
                   collection.sort_direction if collection.sort_direction != "asc" else None)
    if collection.data_binding is not None:  # without its class no attribute can be named: keep what is stored
        _set_attribute(attrs, "sort-field", _element_ref(collection.sort_field))
def _apply_record_details_attributes(details: RecordDetails, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(details, attrs)
    if details.data_binding is not None:
        _set_attribute(attrs, "fields", [_field_ref(field) for field in details.fields] or None)
def _is_card_list(data_list: DataList) -> bool:
    """Whether a DataList is the editor's card list, not a list of named data sources."""
    return data_list.data_binding is not None or data_list.layout != "cards" or "layout" in data_list.custom_attributes
def _apply_card_list_attributes(card_list: DataList, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(card_list, attrs)
    _apply_record_collection_attributes(card_list, attrs)
    attrs["layout"] = card_list.layout
    _set_attribute(attrs, "searchable", True if card_list.searchable else None)
    if card_list.data_binding is not None:
        _set_attribute(attrs, "title-field", _element_ref(card_list.title_field))
        _set_attribute(attrs, "subtitle-field", _element_ref(card_list.subtitle_field))
        _set_attribute(attrs, "badge-field", _element_ref(card_list.badge_field))
        _set_attribute(attrs, "image-field", _element_ref(card_list.image_field))
def _apply_chart_data_binding_attributes(component: ViewComponent, attrs: Dict[str, Any]) -> None:
    binding = getattr(component, "data_binding", None)
    if not binding:
        # The model is the source of truth for the endpoint: an endpoint stored
        # in the editor's attributes must not outlive the binding.
        attrs.pop("data-endpoint", None)
        return
    # The model wins over what the component stored when it was last saved in the editor.
    label_name = _element_ref(binding.label_field) or getattr(binding, "label_field_name", None)
    data_name = _element_ref(binding.data_field) or getattr(binding, "data_field_name", None)
    if binding.domain_concept is not None:
        attrs["data-source"] = _element_ref(binding.domain_concept)
    _set_attribute(attrs, "label-field", label_name)
    _set_attribute(attrs, "data-field", data_name)
    _set_attribute(attrs, "aggregation", binding.aggregation.name.lower() if binding.aggregation else None)
    # Nested paths have no class-diagram element to point at, so they travel as
    # their own attributes (read back by chart_parsers).
    _set_attribute(attrs, "label-field-path", binding.label_field_path if not label_name else None)
    _set_attribute(attrs, "data-field-path", binding.data_field_path if not data_name else None)
    _set_attribute(attrs, "filter", str(binding.filter_expression) if binding.filter_expression else None)
    # Assigned, not defaulted: editing or clearing ``endpoint=`` in B-UML must win
    # over the value stored when the component was last saved in the editor.
    if binding.endpoint:
        attrs["data-endpoint"] = binding.endpoint
    else:
        attrs.pop("data-endpoint", None)
    # An association end is named, not referred to by id: it has none.
    _set_attribute(attrs, "context-end", binding.context_end.name if binding.context_end else None)
    _set_attribute(attrs, "group-by", binding.group_by)


# The series keys the model owns (written from its Series and their bindings);
# any other key of a stored series (``data``: the editor's sample values,
# ``_expanded``, ...) is editor-only and kept.
_SERIES_MODEL_KEYS = frozenset({
    "name", "data-source", "label-field", "data-field", "label-field-path", "data-field-path",
    "filter", "aggregation", "data-endpoint", "features", "values", "group-by",
})


def _series_color(series: Any) -> Optional[str]:
    color = getattr(getattr(series, "styling", None), "color", None)
    if not color:
        return None
    return (getattr(color, "primary_color", None) or getattr(color, "line_color", None)
            or getattr(color, "bar_color", None) or getattr(color, "background_color", None))


def _put_chart_color(attrs: Dict[str, Any], key: str, color: Optional[str]) -> None:
    """Write the colour of a chart or series. Every colour of the model is a chosen one, which the editor cannot tell
    of one that new charts used to get."""
    if color and attrs.setdefault(key, color) == color and color in FORMER_CHART_COLORS:
        attrs["color-chosen"] = True


def _series_entry(series: Any) -> Dict[str, Any]:
    """One series as the editor's series manager stores it (read back by chart_parsers)."""
    entry: Dict[str, Any] = {"name": series.label or series.name}
    color = _series_color(series)
    _put_chart_color(entry, "color", color)
    palette = getattr(getattr(getattr(series, "styling", None), "color", None), "color_palette", None)
    if palette and palette != "default":
        entry["palette"] = palette.split(",")
    _apply_chart_data_binding_attributes(series, entry)
    # "Which records" is a setting of the chart (_apply_chart_series_attributes)
    entry.pop("context-end", None)
    return _clean_dict(entry)


def _stored_series(raw: Any) -> List[Dict[str, Any]]:
    """The ``series`` stored in a chart's editor attributes (a JSON string or a list)."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            logger.warning("Ignoring a chart's stored series: not valid JSON")
            return []
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _merge_series_entry(series: Any, entry: Dict[str, Any], stored: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``entry`` (from the model) over ``stored`` (from the editor), in the stored key order.

    The model's keys win; a model key the entry lacks was removed in B-UML and is
    dropped, unless the series has no binding at all (its data source did not
    resolve), in which case the stored binding is kept as the editor had it.
    """
    if not stored:
        return entry
    merged = dict(stored)
    if series.data_binding is not None:
        for key in _SERIES_MODEL_KEYS - entry.keys():
            merged.pop(key, None)
    merged.update(entry)
    return merged


def _apply_chart_series_attributes(chart: Any, attrs: Dict[str, Any]) -> None:
    """Write the chart's series as the editor's ``series`` attribute.

    The model is the source of truth for the series list, as for a map's layers
    (``_apply_map_attributes``): a series added in B-UML is exported, one deleted
    there does not come back. Editor-only keys of a stored series (its sample
    ``data``) are kept on the series it matches: the one at the same position when
    the counts are equal, else the first unused one with the same name.
    """
    series_list = list(chart.series or [])
    raw = attrs.get("series")
    stored = _stored_series(raw)
    if not series_list and not stored:
        return
    if len(stored) == len(series_list):
        matches = stored
    else:
        unused = list(stored)
        matches = []
        for series in series_list:
            name = series.label or series.name
            match = next((item for item in unused if item.get("name") in (name, series.name)), None)
            if match is not None:
                unused.remove(match)
            matches.append(match)
    entries = [_merge_series_entry(series, _series_entry(series), match)
               for series, match in zip(series_list, matches)]
    attrs["series"] = entries if isinstance(raw, list) else json.dumps(entries)
    bound = [series.data_binding for series in series_list if series.data_binding is not None]
    # No series is bound: the relation the chart names is gone, and the stored choice says which one it was.
    # Without it the chart would show all records after the next import.
    if getattr(chart, "data_binding", None) is None and bound:
        ends = sorted({binding.context_end.name for binding in bound if binding.context_end is not None})
        if len(ends) > 1 or (ends and any(binding.context_end is None for binding in bound)):
            logger.warning("The series of the chart %r are kept to different records (%s, or all); the editor has "
                           "one choice for a chart and keeps %r for all of them.",
                           getattr(chart, "name", None), ", ".join(ends), ends[0])
        _set_attribute(attrs, "context-end", ends[0] if ends else None)


# Older or default-screen spellings of what _apply_button_attributes writes: the reader takes the first it finds.
_BUTTON_ALIASES = {
    "data-action-type": ("action-type",),
    "data-method-class": ("method-class", "method-entity", "data-method-entity"),
    "data-method-name": ("method", "data-method", "method-name"),
    "data-entity-class": ("entity-class", "crud-entity", "data-crud-entity"),
    "data-instance-source": ("instance-source", "method-entity-id", "data-method-entity-id"),
    "data-confirmation": ("confirmation-required", "data-confirmation-required"),
    "data-confirmation-message": ("confirmation-message",),
}


def _apply_button_attributes(button: Button, attrs: Dict[str, Any]) -> None:
    """Write the button's settings the way the editor stores them. What did not resolve when the
    model was read (a missing class, method or page) keeps its stored value."""
    def put(key: str, value: Any) -> None:
        if value:
            attrs[key] = value
            for alias in _BUTTON_ALIASES.get(key, ()):
                attrs.pop(alias, None)

    put("button-label", button.label or button.name or "Button")
    has_action = button.targetScreen or button.method_btn or button.entity_class
    put("data-action-type", "navigate" if button.target_url else _infer_button_action_type(button)
        or (_enum_value(button.actionType) if has_action or button.actionType == ButtonActionType.RunMethod else None))
    target_screen = _page_ref(button.targetScreen or _transition_target(button))
    if target_screen:
        attrs["target-screen"] = target_screen
        attrs["data-target-screen"] = target_screen.removeprefix("page:")
    if button.target_url:
        attrs["target-screen"], attrs["target-url"] = "custom", button.target_url
        attrs.pop("data-target-screen", None)
    if button.method_btn is not None:
        put("data-method-class", _element_ref(button.method_btn.owner))
        put("data-method-name", _element_ref(button.method_btn))
        attrs["instance-method"] = "true" if button.is_instance_method else "false"
    put("data-entity-class", _element_ref(button.entity_class or _crud_target(button)))
    source = button.instance_source
    put("data-instance-source", getattr(source, "component_id", None) or getattr(source, "name", None) or source)
    if button.confirmation_required or "data-confirmation" in attrs:
        put("data-confirmation", "true" if button.confirmation_required else "false")
    put("data-confirmation-message", button.confirmation_message)
def _apply_data_list_attributes(data_list: DataList, attrs: Dict[str, Any]) -> None:
    if _is_card_list(data_list):
        _apply_card_list_attributes(data_list, attrs)
        return
    sources = list(getattr(data_list, "list_sources", []) or [])
    if not sources:
        return
    primary_source = next(iter(sources))
    entity_name = getattr(primary_source.dataSourceClass, "name", None)
    attrs.setdefault("data-source", entity_name or primary_source.name)
    label_field = (
        getattr(getattr(primary_source, "label_field", None), "name", None)
        or getattr(primary_source, "label_field_name", None)
    )
    value_field = (
        getattr(getattr(primary_source, "value_field", None), "name", None)
        or getattr(primary_source, "value_field_name", None)
    )
    if label_field:
        attrs.setdefault("label-field", label_field)
    if value_field:
        attrs.setdefault("data-field", value_field)
def _apply_line_chart_attributes(chart: LineChart, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(chart, attrs)
    _apply_chart_series_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    _put_chart_color(attrs, "chart-color", chart.primary_color)
    attrs.setdefault("line-width", chart.line_width)
    attrs.setdefault("show-grid", chart.show_grid)
    attrs.setdefault("show-legend", chart.show_legend)
    attrs.setdefault("show-tooltip", chart.show_tooltip)
    attrs.setdefault("curve-type", chart.curve_type)
    attrs.setdefault("animate", chart.animate)
def _apply_bar_chart_attributes(chart: BarChart, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(chart, attrs)
    _apply_chart_series_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    _put_chart_color(attrs, "chart-color", chart.primary_color)
    attrs.setdefault("bar-width", chart.bar_width)
    attrs.setdefault("orientation", chart.orientation)
    attrs.setdefault("show-grid", chart.show_grid)
    attrs.setdefault("show-legend", chart.show_legend)
    attrs.setdefault("stacked", chart.stacked)
def _apply_pie_chart_attributes(chart: PieChart, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(chart, attrs)
    _apply_chart_series_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    attrs.setdefault("show-legend", chart.show_legend)
    attrs.setdefault("show-labels", chart.show_labels)
    attrs.setdefault("label-position", _enum_value(chart.label_position))
    attrs.setdefault("legend-position", _enum_value(chart.legend_position))
    attrs.setdefault("padding-angle", chart.padding_angle)
def _apply_radar_chart_attributes(chart: RadarChart, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(chart, attrs)
    _apply_chart_series_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    _put_chart_color(attrs, "chart-color", chart.primary_color)
    attrs.setdefault("show-grid", chart.show_grid)
    attrs.setdefault("show-tooltip", chart.show_tooltip)
    attrs.setdefault("show-radius-axis", chart.show_radius_axis)
def _apply_radial_bar_chart_attributes(chart: RadialBarChart, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(chart, attrs)
    _apply_chart_series_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    attrs.setdefault("start-angle", chart.start_angle)
    attrs.setdefault("end-angle", chart.end_angle)
def _apply_table_attributes(chart: Table, attrs: Dict[str, Any]) -> None:
    """Apply Table-specific attributes to the attributes dict."""
    _apply_chart_data_binding_attributes(chart, attrs)
    _set_title(attrs, "chart-title", chart)
    if chart.primary_color:
        attrs.setdefault("chart-color", chart.primary_color)
    attrs.setdefault("show-header", chart.show_header)
    attrs.setdefault("striped-rows", chart.striped_rows)
    attrs.setdefault("show-pagination", chart.show_pagination)
    attrs.setdefault("rows-per-page", chart.rows_per_page)
    attrs.setdefault("action-buttons", getattr(chart, "action_buttons", False))
    _set_attribute(attrs, "searchable", None if chart.searchable else False)
    _apply_record_collection_attributes(chart, attrs)

    # Serialize columns as a JSON array
    columns_list = []
    for col in getattr(chart, "columns", []) or []:
        column_dict = {"label": col.label}

        if isinstance(col, FieldColumn):
            column_dict["columnType"] = "field"
            column_dict.update(_field_ref(col.field))

        elif isinstance(col, LookupColumn):
            column_dict["columnType"] = "lookup"
            # The relationship end name. ``field`` is the key the editor and
            # parse_columns read; ``lookupPath`` stays for compatibility.
            path_name = col.path.name if hasattr(col.path, "name") else str(col.path)
            column_dict["field"] = path_name
            column_dict["lookupPath"] = path_name
            # The target class, by id when it has one (the editor keys it by id)
            if hasattr(col.path, "type") and hasattr(col.path.type, "name"):
                column_dict["lookupEntity"] = _element_ref(col.path.type)
            column_dict.update(_field_ref(col.field, "lookupField"))

        elif isinstance(col, ExpressionColumn):
            column_dict["columnType"] = "expression"
            column_dict["expression"] = col.expression

        if col.format != "auto":
            column_dict["format"] = col.format

        # Add _expanded as false by default (UI state)
        column_dict["_expanded"] = False

        columns_list.append(column_dict)

    if columns_list:
        attrs["columns"] = columns_list
def _apply_metric_card_attributes(card: MetricCard, attrs: Dict[str, Any]) -> None:
    _apply_chart_data_binding_attributes(card, attrs)
    # metric_title defaults to "Metric Title"; a card titled only via ``title`` keeps it.
    metric_title = card.metric_title if card.metric_title != "Metric Title" else None
    if metric_title or card.title:
        attrs["metric-title"] = metric_title or card.title
    elif metric_title is not None:
        attrs["metric-title"] = ""  # emptied: a card without a title
    attrs.setdefault("metric-title", card.metric_title or card.name)
    attrs.setdefault("format", getattr(card, "format", None) or "number")
    attrs.setdefault("value-color", getattr(card, "value_color", "#2c3e50"))
    attrs.setdefault("value-size", getattr(card, "value_size", 32))
    attrs.setdefault("show-trend", getattr(card, "show_trend", True))
    attrs.setdefault("positive-color", getattr(card, "positive_color", "#27ae60"))
    attrs.setdefault("negative-color", getattr(card, "negative_color", "#e74c3c"))
def _apply_map_attributes(map_comp: Map, attrs: Dict[str, Any]) -> None:
    """Expose Map traits for the GrapesJS round-trip.

    Emits ``map-title``, ``map-latitude``, ``map-longitude``, ``map-zoom``, and
    ``map-layers`` (a JSON string).  The ``map-layers`` array uses class and field
    **names** rather than UUIDs so that the value survives the backend's
    BUML→JSON→BUML round-trip even when GrapesJS element IDs are unavailable
    (e.g. when the map was created programmatically rather than via the editor).
    The JSON→BUML parser accepts both names and UUIDs; the editor's layer-manager
    trait likewise resolves either form when populating its selects.
    """
    _set_title(attrs, "map-title", map_comp)
    attrs.setdefault("map-latitude", getattr(map_comp, "center_latitude", 0.0))
    attrs.setdefault("map-longitude", getattr(map_comp, "center_longitude", 0.0))
    attrs.setdefault("map-zoom", getattr(map_comp, "zoom", 10))
    _set_attribute(attrs, "fit-to-data", map_comp.fit_to_data)

    layers = getattr(map_comp, "layers", None) or []
    layer_entries = []
    for layer in layers:
        binding = getattr(layer, "data_binding", None)
        domain = getattr(binding, "domain_concept", None)
        domain_name = getattr(domain, "name", None) or ""

        def _field_name(attr):
            return getattr(attr, "name", None) or ""

        layer_entries.append({
            "name": getattr(layer, "name", "layer"),
            "type": (
                layer.layer_type.value
                if getattr(layer, "layer_type", None) is not None
                else ""
            ),
            "dataSource": domain_name,
            "latitudeField": _field_name(getattr(layer, "latitude_field", None)),
            "longitudeField": _field_name(getattr(layer, "longitude_field", None)),
            "labelField": _field_name(getattr(layer, "label_field", None)),
            "weightField": _field_name(getattr(layer, "weight_field", None)),
            "geojsonField": _field_name(getattr(layer, "geojson_field", None)),
            "valueField": _field_name(getattr(layer, "value_field", None)),
        })

    # The BUML model is the source of truth for the layer list: assign
    # unconditionally (setdefault would let a stale editor payload in
    # custom_attributes resurrect deleted layers), and emit "[]" so a map
    # whose layers were all removed is representable.
    attrs["map-layers"] = json.dumps(layer_entries)


def _apply_agent_component_attributes(agent: AgentComponent, attrs: Dict[str, Any]) -> None:
    attrs.setdefault("agent-name", getattr(agent, "agent_name", None) or "")
    attrs.setdefault("agent-title", getattr(agent, "agent_title", None) or DEFAULT_AGENT_TITLE)
def _apply_login_component_attributes(login: LoginComponent, attrs: Dict[str, Any]) -> None:
    attrs["data-providers"] = ",".join(login.providers)
    attrs["data-password"] = "true" if login.password else "false"
    _set_attribute(attrs, "data-title", login.title)
def _apply_alert_attributes(alert: Alert, attrs: Dict[str, Any]) -> None:
    """Expose Alert traits so parse_alert can rebuild them on re-import.

    Mirrors the JSON keys read by
    ``json_to_buml/gui_processors/component_parsers.parse_alert`` (data-severity,
    data-title, data-content, data-dismissible) and tags the block with
    ``data-gui-type`` so the processor dispatches it back to the Alert parser.
    """
    attrs.setdefault("data-gui-type", "Alert")
    severity = _enum_value(getattr(alert, "severity", None))
    if severity:
        attrs.setdefault("data-severity", severity)
    _set_text(attrs, "data-title", alert.title)
    _set_text(attrs, "data-content", alert.content)
    attrs.setdefault("data-dismissible", "true" if getattr(alert, "dismissible", False) else "false")
def _as_number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
def _option_list_attribute(items: List[str]) -> str:
    """Option values or labels as ``data-options`` keeps them: comma-separated,
    or a JSON list when one of them holds a comma."""
    return json.dumps(items, ensure_ascii=False) if any("," in item for item in items) else ",".join(items)


def _apply_input_field_attributes(field: InputField, attrs: Dict[str, Any]) -> None:
    """Expose InputField traits so parse_input_field can rebuild them on re-import.

    Emits the ``data-*`` keys read by
    ``json_to_buml/gui_processors/component_parsers.parse_input_field`` (data-gui-type,
    data-label, data-placeholder, data-required, data-default-checked, data-options
    (the option values), data-option-labels (when they differ), data-min, data-max,
    data-step, data-multiple, data-rows, data-accept, data-default-value, data-max-length or
    maxlength, minlength, pattern). Only non-empty values are emitted.
    """
    if _is_html_input(field):
        html_type = _HTML_INPUT_TYPES.get(field.field_type)
        if html_type and field.tag_name == "input":
            attrs.setdefault("type", html_type)
        if field.placeholder:
            attrs["placeholder"] = field.placeholder
    else:
        # data-gui-type is the primary key parse_input_field reads to resolve the
        # InputFieldType, and it routes the component back to the input parser.
        attrs.setdefault("data-gui-type", _enum_value(field.field_type))
    _set_text(attrs, "data-label", field.label)
    _set_text(attrs, "data-placeholder", field.placeholder)
    if getattr(field, "required", False):
        attrs.setdefault("data-required", "true")
    default_value = getattr(field, "default_value", None)
    if default_value is not None:
        is_yes_or_no = field.field_type in (InputFieldType.Checkbox, InputFieldType.Toggle)
        if is_yes_or_no:
            attrs["data-default-checked"] = str(default_value).lower()
        else:
            _set_attribute(attrs, "data-default-value", str(default_value))
    options = [
        (str(getattr(opt, "value", None) or getattr(opt, "label", "")), str(getattr(opt, "label", None) or ""))
        for opt in (getattr(field, "options", None) or [])
    ]
    options = [(value, label or value) for value, label in options if value]
    if options:
        attrs.setdefault("data-options", _option_list_attribute([value for value, _ in options]))
        if any(value != label for value, label in options):
            attrs.setdefault("data-option-labels", _option_list_attribute([label for _, label in options]))
    maximum = "data-max-stars" if field.field_type == InputFieldType.Rating else "data-max"
    for key, value in (("data-min", field.min_value), (maximum, field.max_value), ("data-step", field.step)):
        if value is not None and _as_number(attrs.get(key)) != value:
            attrs[key] = str(int(value)) if float(value).is_integer() else repr(value)
    if getattr(field, "multiple", False):
        attrs.setdefault("data-multiple", "true")
    if field.rows is not None:
        attrs.setdefault("data-rows", field.rows)
    if field.accept:
        attrs.setdefault("data-accept", field.accept)
    rules = _validation_rules(field.validationRules)
    length = "maxlength" if _is_html_input(field) else "data-max-length"
    for key, rule in (("pattern", "pattern"), ("minlength", "minlength"), (length, "maxlength")):
        if rules.get(rule):
            attrs.setdefault(key, rules[rule])
    bound_attribute = getattr(getattr(field, "data_binding", None), "data_field", None)
    if bound_attribute is not None:
        attrs.setdefault("data-field-name", bound_attribute.name)
def _apply_form_attributes(form: Form, attrs: Dict[str, Any]) -> None:
    """Write the form's settings as the ``data-*`` attributes of the other blocks, without the defaults."""
    attrs.setdefault("method", getattr(form, "method", "post"))
    attrs.setdefault("data-gui-type", "Form")
    _set_text(attrs, "data-title", form.title)
    _set_text(attrs, "data-submit-label", form.submit_label if form.submit_label != "Submit" else None)
    if getattr(form, "show_cancel", False):
        attrs.setdefault("data-show-cancel", "true")
    _set_text(attrs, "data-cancel-label", form.cancel_label if form.cancel_label != "Cancel" else None)
    if form.columns not in (None, 1):
        attrs.setdefault("data-columns", form.columns)
    domain = getattr(getattr(form, "data_binding", None), "domain_concept", None)
    if domain is not None:
        attrs["data-source"] = _element_ref(domain)
    _set_attribute(attrs, "data-mode", form.mode if form.mode != "create" else None)
    _set_attribute(attrs, "data-success-screen", _page_ref(form.success_screen))
    _set_attribute(attrs, "data-success-message", form.success_message)
def _apply_image_attributes(image: Image, attrs: Dict[str, Any]) -> None:
    _set_text(attrs, "src", image.source)
    if image.description != "Image component":  # what parse_image writes without an alt text
        _set_text(attrs, "alt", image.description)
def _apply_link_attributes(link: Link, attrs: Dict[str, Any]) -> None:
    if (link.url or "").startswith("/"):  # the editor may name the page in another way: "/", its id, data-navigate-to
        attrs.setdefault("href", link.url)
    else:
        _set_text(attrs, "href", link.url)
    if getattr(link, "target", None):
        attrs.setdefault("target", link.target)
    if getattr(link, "rel", None):
        attrs.setdefault("rel", link.rel)
def _apply_embedded_content_attributes(content: EmbeddedContent, attrs: Dict[str, Any]) -> None:
    _set_text(attrs, "src", content.source)
# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
# The settings of a Size, Position, Color or Layout that are no CSS property (charts read some of them),
# and those whose CSS property has another name.
_NOT_CSS = frozenset({
    "unit_size", "icon_size", "primary_color", "line_color", "bar_color", "grid_color", "axis_color",
    "label_color", "fill_color", "color_palette", "layout_type", "orientation", "wrap",
})
_CSS_NAMES = {"p_type": "position", "text_color": "color", ("Position", "alignment"): "text-align",
              ("Layout", "alignment"): "justify-content"}
_LAYOUT_CSS = {
    LayoutType.FLEX: {"display": "flex"},
    LayoutType.GRID: {"display": "grid"},
    LayoutType.COLUMN: {"display": "flex", "flex-direction": "column"},
    LayoutType.ROW: {"display": "flex", "flex-direction": "row"},
}
def _styling_to_css(styling: Optional[Styling]) -> Dict[str, Any]:
    """The CSS of a Styling: every setting that has a value, a shorthand before its long forms."""
    if not styling:
        return {}
    # The layout first: the element's own display is stronger than the one its layout stands for
    css: Dict[str, Any] = dict(_LAYOUT_CSS.get(getattr(styling.layout, "layout_type", None), {}))
    for part in filter(None, (styling.size, styling.position, styling.color, styling.layout)):
        for name in inspect.signature(type(part)).parameters:
            value = _enum_value(getattr(part, name))
            if name in _NOT_CSS or value in (None, ""):
                continue
            css_name = _CSS_NAMES.get(name) or _CSS_NAMES.get((type(part).__name__, name)) or name.replace("_", "-")
            # An image or gradient is no background-color
            if css_name == "background-color" and re.search(r"gradient\(|url\(|^none$", value):
                css_name = "background"
            css[css_name] = value
    css.update(styling.other_css)
    return dict(sorted(css.items(), key=lambda item: item[0].count("-")))
def _denormalize_styles(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert normalized style entries back into GrapesJS selector objects."""
    denormalized: List[Dict[str, Any]] = []
    for entry in entries or []:
        selectors: List[Any] = []
        for selector in entry.get("selectors", []):
            if isinstance(selector, str) and selector.startswith("."):
                selectors.append({"name": selector[1:], "private": 1})
            else:
                selectors.append(selector)
        style = {
            _to_kebab_case(k): v for k, v in (entry.get("style") or {}).items()
        }
        normalized_entry: Dict[str, Any] = {"selectors": selectors, "style": style}
        if entry.get("selectorsAdd"):
            normalized_entry["selectorsAdd"] = entry["selectorsAdd"]
        denormalized.append(normalized_entry)
    return denormalized
_SIMPLE_SELECTOR = re.compile(r"^((?:\.[A-Za-z_][\w-]*)+|#[A-Za-z_][\w-]*)(?::([A-Za-z-]+))?$")


def _scan_outside_quotes(text: str, start: int):
    """Yield (index, char) of ``text`` from ``start``, skipping quoted strings."""
    quote = None
    i = start
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        else:
            yield i, ch
        i += 1


def _split_declarations(body: str) -> Dict[str, Any]:
    """Parse ``prop:value;...`` into a dict, ignoring ``;`` inside parentheses."""
    parts, depth, last = [], 0, 0
    for i, ch in _scan_outside_quotes(body, 0):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == ";" and depth == 0:
            parts.append(body[last:i])
            last = i + 1
    parts.append(body[last:])
    style: Dict[str, Any] = {}
    for part in parts:
        prop, sep, value = part.partition(":")
        if sep and prop.strip() and value.strip():
            style[prop.strip()] = value.strip()
    return style


def _stylesheet_to_styles(
    css: str, at_rule_type: Optional[str] = None, media_text: str = ""
) -> List[Dict[str, Any]]:
    """Convert a GUIModel stylesheet back into GrapesJS rule objects.

    Inverse of ``build_stylesheet`` in the json_to_buml GUI processor: a plain
    class/id selector (optionally with one state) becomes ``selectors``, any
    other selector ``selectorsAdd``; at-rule blocks set ``atRuleType`` and
    ``mediaText``.
    """
    css = re.sub(r"/\*.*?\*/", "", css or "", flags=re.S)
    rules: List[Dict[str, Any]] = []
    start, depth, open_idx = 0, 0, -1
    for i, ch in _scan_outside_quotes(css, 0):
        if ch == "{":
            if depth == 0:
                open_idx = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth:
                continue
            prelude, body = css[start:open_idx].strip(), css[open_idx + 1:i]
            start = i + 1
            if prelude.startswith("@"):
                name, _, condition = prelude[1:].partition(" ")
                if "{" in body:
                    rules.extend(_stylesheet_to_styles(body, name, condition.strip()))
                else:
                    rules.append({"selectors": [], "selectorsAdd": "", "atRuleType": name,
                                  "singleAtRule": True, "style": _split_declarations(body)})
                continue
            rule: Dict[str, Any] = {"selectors": [], "style": _split_declarations(body)}
            match = _SIMPLE_SELECTOR.match(prelude)
            # A bare ``#id`` rule left in the stylesheet was a ``selectorsAdd`` overlay (a plain
            # one is the element's own styling and never reaches the stylesheet). Emitting it as
            # ``selectors`` would turn it into element styling on the way back in.
            is_overlay_on_id = not at_rule_type and re.fullmatch(r"#[\w-]+", prelude) is not None
            if match and not is_overlay_on_id:
                rule["selectors"] = [
                    name if name.startswith("#") else name[1:]
                    for name in re.findall(r"[.#][\w-]+", match.group(1))
                ]
                if match.group(2):
                    rule["state"] = match.group(2)
            else:
                rule["selectorsAdd"] = prelude
            if at_rule_type:
                rule["atRuleType"] = at_rule_type
                rule["mediaText"] = media_text
            rules.append(rule)
    return rules


def _sorted_elements(elements: Iterable[ViewComponent]) -> List[ViewComponent]:
    return sorted(elements or [],
                  key=lambda element: (*display_order_key(element), getattr(element, "name", "") or ""))
def _serialize_classes(classes: Optional[Iterable[str]]) -> Optional[List[Dict[str, Any]]]:
    if not classes:
        return None
    normalized = []
    for cls in classes:
        if cls:
            normalized.append({"name": cls})
    return normalized or None
def _normalize_attributes(attrs: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for key, value in (attrs or {}).items():
        normalized[key] = _normalize_value(value)
    return normalized
def _normalize_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, set):
        return [_normalize_value(v) for v in value]
    if hasattr(value, "name"):
        return value.name
    if hasattr(value, "value"):
        return value.value
    return str(value)
def _clean_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in data.items() if v not in (None, "", [], {})}
def _slugify(name: Optional[str]) -> str:
    if not name:
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip())
    return cleaned.strip("-").lower()
def _element_ref(element: Any) -> Optional[str]:
    """How the editor refers to a domain element: its id when it has one, else its name."""
    element_id = getattr(element, "id", None)
    if isinstance(element_id, str) and element_id:
        return element_id
    return getattr(element, "name", None)
def _generate_id(prefix: str) -> str:
    return f"{prefix}-{new_id().replace('-', '')[:10]}"
def _enum_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "name"):
        return value.name
    return str(value)
def _to_kebab_case(value: str) -> str:
    if not value:
        return value
    return re.sub(r"(?<!^)(?=[A-Z])", "-", value).replace("_", "-").lower()
# The editor's form field for each kind of input; the others have none.
_EDITOR_INPUTS = {
    InputFieldType[name]: f"gui-input-{suffix}" for name, suffix in {
        "Text": "text", "Number": "number", "Password": "password", "Email": "email", "Search": "search",
        "URL": "url", "Tel": "tel", "Date": "date", "Time": "time", "DateTime": "datetime", "Slider": "slider",
        "Spinner": "spinner", "Dropdown": "dropdown", "Toggle": "toggle", "Checkbox": "checkbox",
        "RadioGroup": "radio", "CheckboxGroup": "checkbox-group", "MultiSelect": "multi-select",
        "TextArea": "textarea", "Rating": "rating", "Color": "color", "File": "file",
    }.items()
}
_HTML_INPUT_TYPES = {field_type: name for name, field_type in INPUT_TYPE_MAP.items()
                     if name.islower() and name not in ("select", "textarea")}
def _is_html_input(field: InputField) -> bool:
    """Whether the field is a plain ``<input>``, ``<select>`` or ``<textarea>``, not a form field of the editor."""
    return field.tag_name in ("input", "select", "textarea") and "data-gui-type" not in field.custom_attributes
def _infer_component_type(element: ViewComponent) -> Optional[str]:
    """The editor's type of a component whose B-UML does not say it (hand-written, or an older file)."""
    if isinstance(element, DataList) and _is_card_list(element):
        return "card-list"
    if isinstance(element, InputField) and not _is_html_input(element):
        return element.custom_attributes.get("data-gui-component") or _EDITOR_INPUTS.get(element.field_type, "input")
    if isinstance(element, Form) and element.custom_attributes.get("data-gui-type") == "Form":
        return "gui-form"
    mapping = {
        Text: "text",
        Image: "image",
        Link: "link",
        Button: "action-button",
        Alert: "gui-alert",
        InputField: "input",
        Form: "form",
        Menu: "menu",
        DataList: "data-list",
        RecordDetails: "record-details",
        EmbeddedContent: "embedded-content",
        LineChart: "line-chart",
        BarChart: "bar-chart",
        PieChart: "pie-chart",
        RadarChart: "radar-chart",
        RadialBarChart: "radial-bar-chart",
        Table: "table",
        MetricCard: "metric-card",
        Map: "map",
        AgentComponent: "agent-component",
        LoginComponent: "login",
    }
    for cls, comp_type in mapping.items():
        if isinstance(element, cls):
            return comp_type
    return None
def _infer_button_action_type(button: Button) -> Optional[str]:
    events = getattr(button, "events", None)
    if not events:
        return None
    for event in events:
        for action in getattr(event, "actions", []):
            if isinstance(action, Transition):
                return "navigate"
            if isinstance(action, Create):
                return "create"
            if isinstance(action, Read):
                return "read"
            if isinstance(action, Update):
                return "update"
            if isinstance(action, Delete):
                return "delete"
    return None
def _transition_target(button: Button) -> Optional[Screen]:
    """The page the button's event opens."""
    return next((action.target_screen for event in getattr(button, "events", None) or () for action in event.actions
                 if isinstance(action, Transition) and action.target_screen), None)
def _crud_target(button: Button) -> Optional[Any]:
    """The class whose records the button's event creates, reads, updates or deletes."""
    return next((action.target_class for event in getattr(button, "events", None) or () for action in event.actions
                 if isinstance(action, (Create, Read, Update, Delete)) and action.target_class), None)
def _empty_gui_project() -> Dict[str, Any]:
    """Return a minimal valid GrapesJS project payload."""
    return {
        "pages": [
            {
                "id": _generate_id("page"),
                "name": "Home",
                "frames": [
                    {
                        "id": _generate_id("frame"),
                        "component": {
                            "type": "wrapper",
                            "attributes": {"id": _generate_id("wrapper")},
                            "components": [],
                        },
                    }
                ],
            }
        ],
        "styles": [],
        "assets": [],
        "symbols": [],
        "version": "0.21.13",
    }
def _build_menu_components(menu: Menu) -> List[Dict[str, Any]]:
    items = sort_by_timestamp(menu.menuItems or [])
    components: List[Dict[str, Any]] = []
    for item in items:
        label = getattr(item, "label", None) or "Menu Item"
        link_attrs = {
            "href": getattr(item, "url", None) or "#",
            "id": _generate_id("menu-item"),
        }
        if getattr(item, "target", None):
            link_attrs["target"] = item.target
        if getattr(item, "rel", None):
            link_attrs["rel"] = item.rel
        components.append(
            {
                "type": "link",
                "attributes": link_attrs,
                "components": [{"type": "textnode", "content": label}],
            }
        )
    return components
