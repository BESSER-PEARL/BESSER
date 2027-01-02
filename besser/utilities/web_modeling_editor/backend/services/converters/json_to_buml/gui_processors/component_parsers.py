"""
Basic component parsers for GUI elements (Button, Text, Image, InputField, etc.).
"""

import json
import logging
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

from besser.BUML.metamodel.gui import (
    Alert,
    AlertSeverity,
    Button,
    ButtonActionType,
    ButtonType,
    DataList,
    DataSourceElement,
    EmbeddedContent,
    Form,
    Image,
    InputField,
    InputFieldType,
    Link,
    Menu,
    MenuItem,
    SelectOption,
    Text,
    ViewComponent,
    ViewContainer,
)
from besser.BUML.metamodel.gui.binding import DataBinding
from besser.BUML.metamodel.gui.graphical_ui import FORM_MODES, LOOSE_TEXT_TAG
from besser.BUML.metamodel.gui.events_actions import (
    Create,
    Delete,
    Event,
    EventType,
    Read,
    Transition,
    Update,
)
from besser.BUML.metamodel.structural import DomainModel, Enumeration
from besser.utilities import sort_by_timestamp
from besser.utilities.gui_forms import button_actions, control_for, elements_in_order, field_labels, is_radio_button

from .component_helpers import (
    collect_input_fields_recursive,
    extract_menu_items,
    extract_parameters_from_attributes,
)
from besser.generators.structural_utils import form_ends, form_parent_ends, needs_a_value

from .constants import ALERT_SEVERITY_MAP, INPUT_COMPONENT_TYPES, INPUT_TYPE_MAP, BUTTON_ACTION_BY_HTML_TYPE, TEXT_TAGS
from .utils import (
    css_class_names, extract_text_content, html_attributes, clean_attribute_name, find_attribute, get_element_by_id,
    mixed_content, parse_choice, visible_text,
)


def _attach_component_metadata(element, component: Dict[str, Any], meta: Dict[str, Any] = None) -> None:
    """
    PRIMARY metadata attachment function for component parsers.

    This function extracts and attaches metadata directly from the GrapesJS JSON component dict.
    It should be called by ALL specialized component parsers (parse_button, parse_text, etc.)
    to ensure metadata is set during component creation.

    Design Pattern:
    1. This function sets metadata from JSON FIRST (during parsing)
    2. attach_meta() in processor.py is called AFTER as a fallback
    3. attach_meta() will NOT overwrite values set by this function

    Metadata attached:
    - component_id: Unique identifier from JSON attributes or component level
    - component_type: GrapesJS component type (e.g., "text", "button", "image")
    - tag_name: HTML tag name (e.g., "p", "h1", "div", "button")
    - css_classes: List of CSS class names
    - custom_attributes: Dictionary of HTML attributes from JSON

    Args:
        element: BUML ViewElement/ViewComponent/ViewContainer to attach metadata to
        component: GrapesJS JSON component dictionary
        meta: Optional metadata dict with additional context
    """
    if not element:
        return

    attributes = component.get("attributes", {})
    if isinstance(attributes, dict):
        element.component_id = attributes.get("id") or component.get("id")
    else:
        element.component_id = component.get("id")

    element.component_type = component.get("type")
    element.tag_name = component.get("tagName") or (meta.get("tagName") if meta else None)
    element.css_classes = css_class_names(component)
    element.custom_attributes = html_attributes(attributes)


def _has_scheme(typed: str) -> bool:
    """Whether an address starts with a scheme; the colon of "example.org:8080" is that of a port."""
    name = re.match(r"[a-z][a-z0-9+.-]*", typed, re.IGNORECASE)
    rest = typed[name.end():] if name else ""
    return rest.startswith(":") and not rest[1:2].isdecimal()


def _is_email_address(typed: str) -> bool:
    parts = typed.split("@")
    return len(parts) == 2 and all(parts) and "/" not in typed and not any(char.isspace() for char in typed)


def _web_address(typed: str) -> str:
    """An address as it was typed, with the scheme people leave out (``webAddress`` in the editor)."""
    if typed.startswith(("/", "#")) or _has_scheme(typed):
        return typed
    return f"mailto:{typed}" if _is_email_address(typed) else f"https://{typed}"


def _picture_text(component: Dict[str, Any]) -> str:
    """The words that stand for an element without text: its own, or those of a picture in it."""
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    own = next((attributes[key] for key in ("aria-label", "title", "alt") if attributes.get(key)), "")
    parts = (_picture_text(child) for child in component.get("components") or [] if isinstance(child, dict))
    return str(own) or next(filter(None, parts), "")


def parse_button(component: Dict[str, Any], styling, name: str, meta: Dict, parse_component_list=None) -> Button:
    """
    Parse a button component with events and actions.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata
        parse_component_list: Function to parse the icons and styled words in the button

    Returns:
        Button instance with configured events and actions
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}

    # Extract label from multiple sources; the editor draws the component's ``button-label`` trait
    label = component.get("button-label")
    if not label and isinstance(attributes, dict):
        label = attributes.get("button-label") or attributes.get("label")
    if not label:
        label = extract_text_content(component)
    if not label:
        label = component.get("content", "")

    # The canvas draws only the label of an ``action-button``, and all of any other button
    parts = mixed_content(component) if component.get("type") != "action-button" else None
    if parts and not extract_text_content(component):
        label = _picture_text({**component, "components": parts}) or label

    # Extract action configuration
    target_screen_id = None
    action_button_type = None
    entity_class = None  # For CRUD operations (Create/Update/Delete)
    method_class = None  # For Run Method action
    method_name = None
    instance_source = None  # Table component ID providing instance data
    confirmation_required = False
    confirmation_message = None
    is_instance_method = False

    # Check both component level and attributes (GrapesJS stores target-screen at component level)
    target_screen_id = component.get("target-screen") or component.get("data-target-screen")
    action_button_type = component.get("action-type") or component.get("data-action-type")

    # New naming convention (method-class, entity-class, instance-source)
    entity_class = component.get("entity-class") or component.get("data-entity-class")
    method_class = component.get("method-class") or component.get("data-method-class")
    instance_source = component.get("instance-source") or component.get("data-instance-source")

    # Legacy naming support (crud-entity, method-entity, method-entity-id)
    entity_class = entity_class or component.get("crud-entity") or component.get("data-crud-entity")
    method_class = method_class or component.get("method-entity") or component.get("data-method-entity")
    instance_source = instance_source or component.get("method-entity-id") or component.get("data-method-entity-id")

    # Other button attributes (note: 'method' now stores method ID, not method name)
    method_name = component.get("method") or component.get("data-method") or component.get("method-name") or component.get("data-method-name")
    confirmation_required_str = component.get("confirmation-required") or component.get("data-confirmation-required")
    confirmation_message = component.get("confirmation-message") or component.get("data-confirmation-message")
    is_instance_str = component.get("instance-method") or component.get("data-instance-method")

    logger.debug("is_instance_str from component level = %s", is_instance_str)

    # Parse confirmation_required flag
    if confirmation_required_str:
        confirmation_required = str(confirmation_required_str).lower() in ('true', '1', 'yes')

    # Parse instance_method flag
    if is_instance_str:
        is_instance_method = str(is_instance_str).lower() in ('true', '1', 'yes')

    # Infer instance method from run-method + instance-source even when the explicit flag is missing.
    # This is common for BAL methods where instance semantics are represented with `this` instead of `self`.
    is_run_method = str(action_button_type or "").lower() == "run-method"
    if not is_instance_method and is_run_method and instance_source:
        is_instance_method = True

    logger.debug("is_instance_method parsed = %s", is_instance_method)

    # Also check attributes object as fallback
    if isinstance(attributes, dict):
        target_screen_id = target_screen_id or attributes.get("target-screen") or attributes.get("data-target-screen")
        action_button_type = action_button_type or attributes.get("action-type") or attributes.get("data-action-type")

        # New naming convention
        entity_class = entity_class or attributes.get("entity-class") or attributes.get("data-entity-class")
        method_class = method_class or attributes.get("method-class") or attributes.get("data-method-class")
        instance_source = instance_source or attributes.get("instance-source") or attributes.get("data-instance-source")
        is_instance_str = is_instance_str or attributes.get("instance-method") or attributes.get("data-instance-method")

        logger.debug("is_instance_str from attributes = %s", is_instance_str)

        # Re-parse instance_method flag if found in attributes
        if is_instance_str and not is_instance_method:
            is_instance_method = str(is_instance_str).lower() in ('true', '1', 'yes')
            logger.debug("is_instance_method re-parsed from attributes = %s", is_instance_method)

        # Legacy naming support
        entity_class = entity_class or attributes.get("crud-entity") or attributes.get("data-crud-entity")
        method_class = method_class or attributes.get("method-entity") or attributes.get("data-method-entity")
        instance_source = instance_source or attributes.get("method-entity-id") or attributes.get("data-method-entity-id")

        method_name = method_name or attributes.get("method") or attributes.get("data-method") or attributes.get("method-name") or attributes.get("data-method-name")
        confirmation_message = confirmation_message or attributes.get("confirmation-message") or attributes.get("data-confirmation-message")

        if not confirmation_required_str:
            confirmation_required_str = (attributes.get("confirmation-required") or attributes.get("data-confirmation-required")
                                         or attributes.get("data-confirmation"))
            if confirmation_required_str:
                confirmation_required = str(confirmation_required_str).lower() in ('true', '1', 'yes')

        if not is_instance_str:
            is_instance_str = attributes.get("instance-method") or attributes.get("data-instance-method")
            if is_instance_str:
                is_instance_method = str(is_instance_str).lower() in ('true', '1', 'yes')

        # Re-apply inference after attribute-level fallbacks.
        is_run_method = str(action_button_type or "").lower() == "run-method"
        if not is_instance_method and is_run_method and instance_source:
            is_instance_method = True

        # Generate default label based on action
        if not label:
            if target_screen_id:
                label = f"Go to {target_screen_id}"
            elif action_button_type:
                label = action_button_type.capitalize()
            else:
                label = "Button"

    if not label:
        label = "Button"

    # Create Event with appropriate Action
    events = set()

    if action_button_type or target_screen_id:
        # Extract parameters from data-param-* attributes
        parameters = extract_parameters_from_attributes(attributes)

        # Determine action type - default to navigate if target-screen is set
        if not action_button_type and target_screen_id:
            action_button_type = "navigate"

        action_obj = None

        # Map action-type to ButtonActionType enum
        action_type_map = {
            "navigate": ButtonActionType.Navigate,
            "run-method": ButtonActionType.RunMethod,
            "create": ButtonActionType.Create,
            "update": ButtonActionType.Update,
            "delete": ButtonActionType.Delete,
        }

        if action_button_type == "navigate" and target_screen_id:
            # Create Transition action for navigation
            action_obj = Transition(
                name=f"navigate_to_{target_screen_id}",
                description=f"Navigate to {target_screen_id}",
                target_screen=None,  # Will be resolved later
                parameters=parameters if parameters else None
            )
            setattr(action_obj, '_target_screen_id', target_screen_id)

        elif action_button_type == "read" and entity_class:
            # Create Read action for fetching/displaying data
            action_obj = Read(
                name=f"read_{entity_class}",
                description=f"Read/Load {entity_class}",
                target_class=None,  # Will be resolved later
                parameters=parameters if parameters else None
            )
            setattr(action_obj, '_target_class_name', entity_class)

        elif action_button_type == "create" and entity_class:
            # Create Create action for adding new entity
            action_obj = Create(
                name=f"create_{entity_class}",
                description=f"Create new {entity_class}",
                target_class=None,  # Will be resolved later
                parameters=parameters if parameters else None
            )
            setattr(action_obj, '_target_class_name', entity_class)

        elif action_button_type == "update" and entity_class:
            action_obj = Update(
                name=f"update_{entity_class}",
                description=f"Update {entity_class}",
                target_class=None,  # Will be resolved later
                parameters=parameters if parameters else None
            )
            setattr(action_obj, '_target_class_name', entity_class)

        elif action_button_type == "delete" and entity_class:
            action_obj = Delete(
                name=f"delete_{entity_class}",
                description=f"Delete {entity_class}",
                target_class=None,  # Will be resolved later
                parameters=parameters if parameters else None
            )
            setattr(action_obj, '_target_class_name', entity_class)

        # Create onClick Event if we have an action
        if action_obj:
            events.add(Event(
                name=f"onClick_{name}",
                event_type=EventType.OnClick,
                actions={action_obj}
            ))

    # Determine button action type from action-type attribute or HTML type
    action_type = ButtonActionType.Navigate  # Default

    if action_button_type:
        # Map action-type string to ButtonActionType enum
        action_type_map = {
            "navigate": ButtonActionType.Navigate,
            "run-method": ButtonActionType.RunMethod,
            "create": ButtonActionType.Create,
            "update": ButtonActionType.Update,
            "delete": ButtonActionType.Delete,
        }
        action_type = action_type_map.get(action_button_type, ButtonActionType.Navigate)
    else:
        # Fallback to HTML type mapping
        html_type = ""
        if isinstance(attributes, dict):
            html_type = str(attributes.get("type", "")).lower()
        action_type = BUTTON_ACTION_BY_HTML_TYPE.get(html_type, ButtonActionType.Navigate)

    # The address of the target "Custom URL"
    target_url = str(component.get("target-url") or attributes.get("target-url") or "").strip()
    if target_url and target_screen_id != "custom":
        target_url = ""

    # Create Button with method execution configuration
    button = Button(
        name=name,
        description="Button component",
        label=label,
        buttonType=ButtonType.CustomizableButton,
        actionType=action_type,
        styling=styling,
        method_btn=None,  # Will be resolved later in processor
        entity_class=None,  # Will be resolved later in processor
        instance_source=instance_source,
        is_instance_method=is_instance_method,
        confirmation_required=confirmation_required,
        confirmation_message=confirmation_message,
    )
    if target_url:
        try:
            button.target_url = _web_address(target_url)
        except ValueError as error:
            logger.warning("Button %r: %s", label, error)

    if parts and parse_component_list:
        button.content = parse_component_list(parts, component)

    # Store IDs for later resolution (class ID + method ID)
    if method_class:
        setattr(button, '_method_class_id', method_class)
    if method_name:
        setattr(button, '_method_id', method_name)
    if entity_class:
        setattr(button, '_entity_class_id', entity_class)

    # Set events on button and triggered_by on actions
    if events:
        button.events = events
        # Set triggered_by bidirectional link
        for event in events:
            for action in event.actions:
                action.triggered_by = button

    if meta["tagName"] is None:
        meta["tagName"] = "button"

    # Attach GrapesJS metadata for code generation
    _attach_component_metadata(button, component, meta)

    return button


def _drawn_label(component: Dict[str, Any]) -> Optional[str]:
    """The label text typed on the canvas inside an input block; None while it shows the block's own name."""
    if not str(component.get("type") or "").startswith("gui-input-"):
        return None
    stack = list(component.get("components") or [])
    while stack:
        child = stack.pop(0)
        if not isinstance(child, dict):
            continue
        if "label" in (child.get("tagName"), child.get("type")):  # GrapesJS leaves out the tag of its own types
            text = extract_text_content(child).strip()
            return text if text not in _INPUT_BLOCK_NAMES else None
        stack = list(child.get("components") or []) + stack
    return None


def parse_input_field(component: Dict[str, Any], styling, name: str, meta: Dict) -> InputField:
    """
    Parse an input field component with validation rules.

    Supports both plain HTML inputs (type="text", type="range", …) and the
    BESSER GUI editor's custom input blocks, which store the target
    InputFieldType in a ``data-gui-type`` attribute (e.g. "Slider", "Toggle").

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata

    Returns:
        InputField instance with validation rules and optional SelectOptions
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    tag = str(component.get("tagName", "")).lower()

    field_type = InputFieldType.Text
    validation_rules = []
    options: list[SelectOption] = []
    min_value = None
    max_value = None
    step_value = None
    label = None
    placeholder = None
    required = False
    default_value = None

    if isinstance(attributes, dict):
        # data-gui-type takes precedence – set by the BESSER GUI editor palette
        gui_type = attributes.get("data-gui-type") or component.get("data-gui-type")
        if gui_type and gui_type in INPUT_TYPE_MAP:
            field_type = INPUT_TYPE_MAP[gui_type]
        else:
            html_type = str(attributes.get("type", tag) or "").lower()
            field_type = INPUT_TYPE_MAP.get(html_type, InputFieldType.Text)

        # Label – data-label (from storeAttr) takes precedence, then top-level prop
        label = (
            attributes.get("data-label")
            or component.get("input-label")
            or _drawn_label(component)
        ) or None

        # Placeholder
        placeholder = (
            attributes.get("data-placeholder")
            or component.get("placeholder")
        ) or None

        # Required
        req_raw = (
            attributes.get("data-required")
            or component.get("required")
        )
        if req_raw:
            required = str(req_raw).lower() in ("true", "1", "yes")
        elif "required" in attributes:
            # HTML boolean attribute: present (saved as "" or true) or set to "required"
            value = attributes["required"]
            required = value is True or (isinstance(value, str) and value.lower() in ("", "true", "required"))

        # Default value: the "Default value" setting, a toggle's "Default On", or the HTML attribute
        # (a radio button's value is its choice, not a default)
        default_value = attributes.get("data-default-value") or component.get("default-value")
        if default_value is None:
            default_raw = attributes.get("data-default-checked") or component.get("default-checked")
            if default_raw is not None:
                default_value = str(default_raw).lower() in ("true", "1", "yes")
            elif field_type in (InputFieldType.RadioGroup, InputFieldType.Checkbox):
                default_value = True if attributes.get("checked") not in (None, False, "false") else None
            elif attributes.get("value"):
                default_value = attributes["value"]

        # Validation rules
        if required:
            validation_rules.append("required")
        if attributes.get("pattern"):
            validation_rules.append(f"pattern:{attributes.get('pattern')}")

        # Numeric / range constraints – prefer data-* attrs, fallback to top-level props
        def _try_float(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        def _first_defined(*keys_and_sources):
            """Return first non-None value from (attr_key, dict) pairs."""
            for key, source in keys_and_sources:
                val = source.get(key)
                if val is not None:
                    return val
            return None

        # min
        min_raw = _first_defined(
            ("data-min", attributes), ("min", attributes), ("input-min", component)
        )
        if min_raw and min_value is None:
            min_value = _try_float(min_raw)
            if min_value is not None:
                validation_rules.append(f"min:{min_raw}")

        # max
        max_raw = _first_defined(
            ("data-max", attributes), ("max", attributes), ("input-max", component)
        )
        if max_raw and max_value is None:
            max_value = _try_float(max_raw)
            if max_value is not None:
                validation_rules.append(f"max:{max_raw}")

        # step
        step_raw = _first_defined(
            ("data-step", attributes), ("step", attributes), ("input-step", component)
        )
        if step_raw and step_value is None:
            step_value = _try_float(step_raw)

        # maxlength – for TextArea and text-like inputs
        maxlen_raw = (
            attributes.get("data-max-length")
            or attributes.get("maxlength")
            or component.get("max-length")
        )
        if maxlen_raw is not None:
            maxlen_v = _try_float(maxlen_raw)
            if maxlen_v is not None:
                validation_rules.append(f"maxlength:{int(maxlen_v)}")

        # minlength
        minlen_raw = attributes.get("minlength")
        if minlen_raw is not None:
            minlen_v = _try_float(minlen_raw)
            if minlen_v is not None:
                validation_rules.append(f"minlength:{int(minlen_v)}")

        rows = _try_float(attributes.get("data-rows") or attributes.get("rows") or component.get("textarea-rows"))
        accept = attributes.get("data-accept") or attributes.get("accept") or component.get("accept-types") or None

        # max_value for Rating (data-max-stars / max-stars prop)
        if field_type == InputFieldType.Rating and max_value is None:
            stars_raw = attributes.get("data-max-stars") or component.get("max-stars")
            if stars_raw is not None:
                max_value = _try_float(stars_raw)

        # multiple – File / MultiSelect
        multiple_raw = (
            attributes.get("data-multiple")
            or component.get("multiple-files")
        )
        multiple = str(multiple_raw).lower() in ("true", "1", "yes") if multiple_raw is not None else False

        # Select options for Dropdown / RadioGroup / CheckboxGroup / MultiSelect
        raw_options = (
            attributes.get("data-options")
            or component.get("select-options")
            or component.get("data-options")
            or ""
        )
        if raw_options and isinstance(raw_options, str):
            values = [value for value in _option_list(raw_options) if value]
            # Labels that differ from the submitted values are kept in data-option-labels
            labels = _option_list(attributes.get("data-option-labels"))
            if len(labels) != len(values):
                labels = values
            options = [SelectOption(value=value, label=label or value) for value, label in zip(values, labels)]
        if not options and "select" in (tag, str(component.get("type") or "").lower()):
            options = _select_options(component)

    else:
        multiple = False
        rows = accept = None

    description = f"{field_type.value} input"
    input_field = InputField(
        name=name,
        description=description,
        field_type=field_type,
        styling=styling,
        label=label,
        placeholder=placeholder,
        required=required,
        default_value=str(default_value) if default_value is not None else None,
        validationRules=",".join(validation_rules) if validation_rules else None,
        options=options if options else None,
        min_value=min_value,
        max_value=max_value,
        step=step_value,
        multiple=multiple,
        rows=int(rows) if rows else None,
        accept=accept,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "input"

    _attach_component_metadata(input_field, component, meta)

    return input_field


def _option_list(raw: Any) -> List[str]:
    """The items of ``data-options`` / ``data-option-labels``: a JSON list when
    an item holds a comma, else comma-separated."""
    text = str(raw or "").strip()
    if text.startswith("["):
        try:
            items = json.loads(text)
        except ValueError:
            items = None
        if isinstance(items, list):
            return [str(item).strip() for item in items]
    return [item.strip() for item in text.split(",")] if text else []


def _select_options(component: Dict[str, Any]) -> List[SelectOption]:
    """The choices of a ``<select>``'s options (optgroups included) in document
    order: the value, else the text, shown with the text. A blank (placeholder)
    or disabled option is no choice."""
    options = []
    for child in component.get("components") or []:
        if not isinstance(child, dict):
            continue
        if "option" not in (str(child.get("tagName") or "").lower(), str(child.get("type") or "").lower()):
            options.extend(_select_options(child))
            continue
        attrs = child.get("attributes") if isinstance(child.get("attributes"), dict) else {}
        text = extract_text_content(child).strip()
        value = text if attrs.get("value") is None else str(attrs["value"]).strip()
        if value and attrs.get("disabled") in (None, False, "false"):
            options.append(SelectOption(value=value, label=text or value))
    return options


def parse_alert(component: Dict[str, Any], styling, name: str, meta: Dict) -> Alert:
    """
    Parse an Alert component (gui-alert block from the BESSER GUI editor).

    Reads severity, title, content and dismissible from the component's
    ``data-*`` attributes and creates an Alert BUML object.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata

    Returns:
        Alert instance
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}

    severity_raw = None
    title = None
    content = ""
    dismissible = False

    if isinstance(attributes, dict):
        severity_raw = (
            attributes.get("data-severity")
            or attributes.get("alert-severity")
            or component.get("alert-severity")
        )
        title = (
            attributes.get("data-title")
            or attributes.get("alert-title")
            or component.get("alert-title")
        ) or None
        content = (
            attributes.get("data-content")
            or attributes.get("alert-content")
            or component.get("alert-content")
            or extract_text_content(component).lstrip("ℹ✅⚠❌\ufe0f ")  # without the icon on the canvas
        )
        dismissible_raw = (
            attributes.get("data-dismissible")
            or attributes.get("alert-dismissible")
            or component.get("alert-dismissible")
        )
        if dismissible_raw:
            dismissible = str(dismissible_raw).lower() in ("true", "1", "yes")

    severity = ALERT_SEVERITY_MAP.get(severity_raw or "Info", AlertSeverity.Info)

    alert = Alert(
        name=name,
        description=f"Alert component ({severity.value})",
        content=content,
        severity=severity,
        title=title,
        dismissible=dismissible,
        styling=styling,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "div"

    _attach_component_metadata(alert, component, meta)
    return alert


def parse_form(component: Dict[str, Any], styling, name: str, meta: Dict,
               parse_component_list_func: Callable[[List[Dict[str, Any]]], List[ViewComponent]],
               class_model: Optional[Dict[str, Any]] = None,
               domain_model: Optional[DomainModel] = None) -> Form:
    """
    Parse a form component with input fields and submit event.

    Besides its inputs the form keeps what its markup says about them: a
    ``<label>`` (by ``for`` or position) becomes the input's label, the first
    submit button's text the form's ``submit_label``. A form bound to a class
    - by its ``data-source`` (class id or name), else by input names that are
    all attributes of exactly one class - gets a ``data_binding`` on that
    class, and each input a binding to the attribute it edits or, when it is
    named after a to-one association end, to the related record it selects.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata
        parse_component_list_func: Function to parse child components
        class_model: Class diagram JSON (resolves a ``data-source`` class id)
        domain_model: Domain model the form may be bound to

    Returns:
        Form instance with input fields and events
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    children = parse_component_list_func([
        child for child in component.get("components") or [] if not _is_canvas_hint(child)
    ], component)
    ordered = elements_in_order(children)
    inputs = [element for element in ordered if isinstance(element, InputField)]
    captions, option_labels = _apply_form_labels(children)

    if attributes.get("data-form-action") == "update" and not attributes.get("data-mode"):
        logger.warning("The form %r was set to \"Update\", which never worked: it adds a new record. Set what "
                       "it does to change the open record instead", name)

    form = Form(
        name=name,
        description="Form component",
        inputFields=set(inputs),
        title=attributes.get("data-title") or None,
        styling=styling,
        mode=parse_choice(attributes, "data-mode", FORM_MODES, "create"),
        success_message=str(attributes.get("data-success-message") or "").strip() or None,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "form"

    in_labels = {
        input_field
        for element in ordered
        if isinstance(element, ViewContainer) and is_text_element(element.component_type, element.tag_name)
        for input_field in collect_input_fields_recursive(element.view_elements)
    }
    _bind_form(form, inputs, attributes.get("data-source"), class_model, domain_model, in_labels)
    merged = _group_radios(inputs, captions)
    form.inputFields = form.inputFields - merged
    form.view_elements = _form_content(children, merged | option_labels)
    for input_field in form.inputFields:
        if input_field.field_type in (InputFieldType.Dropdown, InputFieldType.RadioGroup):
            _fit_to_enumeration(input_field, name)

    form_class = form.data_binding.domain_concept if form.data_binding else None
    submit = _choose_submit([element for element in ordered if isinstance(element, Button)], form_class, class_model)
    if submit is not None:
        submit.actionType = ButtonActionType.SubmitForm
    form.submit_label = (submit.label if submit else None) or attributes.get("data-submit-label") or "Submit"
    # The button's own classes, else those kept on the form when it was exported
    submit_classes = " ".join((submit.css_classes if submit else None) or []) or attributes.get("data-submit-class")

    _attach_component_metadata(form, component, meta)
    if submit_classes:
        form.custom_attributes["data-submit-class"] = submit_classes
    return form


# The label each input block shows until it gets one
_INPUT_BLOCK_NAMES = {
    "Text", "Number", "Password", "Email", "Search", "URL", "Phone", "Date", "Time", "Date & Time", "Slider",
    "Spinner", "Dropdown", "Toggle", "Checkbox", "Radio Group", "Checkbox Group", "Multi-Select", "Text Area",
    "Rating", "Color Picker", "File Upload",
    "Web address", "Date and time", "Yes or no", "Choice", "Choices", "Color", "File",
}
# What an empty form shows on the canvas
_CANVAS_HINT = "Drag input fields here"


def _is_canvas_hint(component: Any) -> bool:
    return isinstance(component, dict) and extract_text_content(component).strip() == _CANVAS_HINT


def _choose_submit(buttons: List[Button], form_class, class_model) -> Optional[Button]:
    """The button that submits a form: the one of type "submit", else the first that does nothing else
    (it has no action, or adds a record of the form's own class)."""
    def html_type(button) -> str:
        return str((button.custom_attributes or {}).get("type") or "").lower()

    def adds_the_record(button) -> bool:
        reference = getattr(button, "_entity_class_id", None)
        element = get_element_by_id(class_model, reference) if reference else None
        return not reference or getattr(form_class, "name", None) == ((element or {}).get("name") or reference)

    def is_free(button) -> bool:
        if button.actionType == ButtonActionType.Create:
            return adds_the_record(button)
        return not button_actions(button) and html_type(button) != "reset" and button.actionType not in (
            ButtonActionType.RunMethod, ButtonActionType.Update, ButtonActionType.Delete)

    return next((b for b in buttons if html_type(b) == "submit"), None) or next(filter(is_free, buttons), None)


def _form_content(elements, consumed) -> set:
    """The content of a form without the ``consumed`` elements and the containers they leave empty; a label
    around the first button of a radio group gives way to the group."""
    content = set()
    for element in elements:
        if element in consumed:
            continue
        if isinstance(element, ViewContainer) and element.view_elements:
            element.view_elements = _form_content(element.view_elements, consumed)
            if not element.view_elements:
                continue
            only = next(iter(element.view_elements))
            is_label = (element.tag_name or "").lower() == "label"
            if is_label and len(element.view_elements) == 1 and is_radio_button(only):
                only.display_order = element.display_order
                element = only
        content.add(element)
    return content


def _apply_form_labels(elements):
    """Give the inputs of a form the text of their ``<label>`` elements. A label right before a radio button
    captions its group instead. Returns the captions by radio button, and the labels of single radio buttons."""
    captions: Dict[InputField, str] = {}
    option_labels = set()
    for label, input_field in field_labels(elements):
        text = (label.content or "").strip()
        if not text:
            continue
        if not is_radio_button(input_field):
            input_field.label = text
        elif (label.custom_attributes or {}).get("for"):
            input_field.label = text
            option_labels.add(label)
        else:
            captions[input_field] = text
    return captions, option_labels


def _fit_to_enumeration(input_field, form_name: str) -> None:
    """Make the options of an input bound to an enumeration attribute its
    literals, the only values the backend accepts: each option's value matched
    exactly, else ignoring case, else by its label. Options matching no literal
    are dropped; an input left without options offers every literal. Both are
    logged."""
    attribute_type = getattr(getattr(input_field.data_binding, "data_field", None), "type", None)
    if not isinstance(attribute_type, Enumeration):
        return
    literals = [literal.name for literal in sort_by_timestamp(attribute_type.literals)]
    by_lower = {name.lower(): name for name in literals}
    fitted: Dict[str, SelectOption] = {}
    matched = set()
    for option in input_field.options or []:
        literal = (option.value if option.value in literals else None) or by_lower.get(
            str(option.value).lower()) or by_lower.get(str(option.label or "").lower())
        if literal:
            fitted.setdefault(literal, SelectOption(value=literal, label=option.label or literal))
            matched.add(option.value)
    unmatched = [o.value for o in input_field.options or [] if o.value not in matched]
    if unmatched:
        logger.warning(
            "Field %r of form %r is bound to the enumeration %s (%s): %s %s.",
            input_field.name, form_name, attribute_type.name, ", ".join(literals),
            "it ignores the options" if fitted else "it offers its literals instead of the options",
            ", ".join(unmatched),
        )
    input_field.options = list(fitted.values()) or [SelectOption(value=name, label=name) for name in literals]


def _group_radios(inputs, captions: Dict[InputField, str]) -> set:
    """Make the radio buttons of a form that share a ``name`` one RadioGroup,
    the first of them: its options are their values (shown with their labels),
    or their ``data-options``, in document order and each once. Returns the
    other buttons, merged away."""
    groups: Dict[Any, List[InputField]] = {}
    for input_field in inputs:
        if is_radio_button(input_field):
            groups.setdefault((input_field.custom_attributes or {}).get("name") or input_field, []).append(input_field)
    merged = set()
    for radios in groups.values():
        group = radios[0]
        options: Dict[str, SelectOption] = {}
        for radio in radios:
            value = str((radio.custom_attributes or {}).get("value") or "")
            # A button without a value submits what it shows
            choices = radio.options or (
                [SelectOption(value=value or radio.label, label=radio.label or value)] if value or radio.label else []
            )
            for choice in choices:
                options.setdefault(choice.value, choice)
        # A button with data-options carries the group's own label
        group.label = captions.get(group) or next((radio.label for radio in radios if radio.options), None)
        group.options = list(options.values())
        checked = next((radio for radio in radios if radio.default_value == "True" and not radio.options), None)
        if checked is not None:
            group.default_value = str((checked.custom_attributes or {}).get("value") or checked.label)
        if not group.required and any(radio.required for radio in radios):
            group.required = True
            group.validationRules = ",".join(filter(None, ["required", group.validationRules]))
        merged.update(radios[1:])
    return merged


def _normalized(value: Any) -> str:
    """A name as inputs and attributes are compared: its letters, marks and digits in any script, without case
    (``order-date`` is ``orderDate``). Marks are kept: they are the vowels of Hindi, Thai and other scripts."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(char for char in text if unicodedata.category(char)[0] in "LMN") or text


def _input_keys(input_field) -> List[str]:
    """The names an input may carry for the attribute it edits."""
    attrs = input_field.custom_attributes or {}
    keys = [attrs.get("data-field-name"), attrs.get("name"), input_field.name]
    return [_normalized(key) for key in keys if key]


def _attribute_for(input_field, domain_class):
    """The attribute an input names, by the first of its names that is one (the "Field" setting, the html
    name, the input's own): the attribute of exactly that name, else the one of that name as it is compared."""
    attrs = input_field.custom_attributes or {}
    exact: Dict[str, Any] = {}
    compared: Dict[str, Any] = {}
    for attribute in sort_by_timestamp(list(domain_class.all_attributes())):
        exact.setdefault(attribute.name, attribute)
        compared.setdefault(_normalized(attribute.name), attribute)
    for name in filter(None, (attrs.get("data-field-name"), attrs.get("name"), input_field.name)):
        attribute = exact.get(name) or compared.get(_normalized(name))
        if attribute is not None:
            return attribute
    return None


def _follow_renames(inputs, class_model) -> None:
    """Point each input at its attribute by the name it has now: ``data-field-id`` outlives a rename."""
    for input_field in inputs:
        attrs = input_field.custom_attributes or {}
        attribute = get_element_by_id(class_model, attrs.get("data-field-id"))
        if attribute and attribute.get("name"):
            attrs["data-field-name"] = clean_attribute_name(attribute["name"])


def _end_keys(ends) -> Dict[str, Any]:
    """Association ends by the names an input that selects their records may carry:
    ``order``, ``order_id``, ``orderId``."""
    keys: Dict[str, Any] = {}
    for end in ends:
        keys.setdefault(_normalized(end.name), end)
        keys.setdefault(_normalized(end.name) + "id", end)
    return keys


def _covers_required(domain_class, inputs) -> bool:
    """Whether the inputs supply every attribute a new record needs (a lookup
    form - booking id + email - names attributes but creates nothing)."""
    keys = {key for input_field in inputs for key in _input_keys(input_field)}
    return all(
        _normalized(attr.name) in keys
        for attr in domain_class.all_attributes() if needs_a_value(attr)
    )


def _infer_form_class(inputs, domain_model, form_name: str):
    """The one class whose attributes name every input (own attributes first,
    so a ``name``/``email`` form binds to Person, not to each subclass; only
    when no class matches that way, inputs may also name to-one association
    ends, as long as one names an attribute) and that the inputs can create a
    record of."""
    if not inputs or domain_model is None:
        return None
    classes = sorted(domain_model.get_classes(), key=lambda c: c.name)
    keys = [_input_keys(input_field) for input_field in inputs]

    def names_every_input(names) -> bool:
        return all(any(key in names for key in input_keys) for input_keys in keys)

    def attribute_names(attributes):
        return {_normalized(attr.name) for attr in attributes}

    def through_parents(domain_class) -> bool:
        names = attribute_names(domain_class.all_attributes())
        names_and_ends = names | set(_end_keys(form_parent_ends(domain_class, domain_model)))
        return names_every_input(names_and_ends) and any(key in names for k in keys for key in k)

    for matches_inputs in (lambda c: names_every_input(attribute_names(c.attributes)),
                           lambda c: names_every_input(attribute_names(c.all_attributes())),
                           through_parents):
        matches = [domain_class for domain_class in classes if matches_inputs(domain_class)]
        if len(matches) == 1:
            return matches[0] if _covers_required(matches[0], inputs) else None
        if matches:
            logger.warning(
                "The inputs of form %r match the classes %s: it is not bound to any. "
                "Set the form's data source to choose one.",
                form_name, ", ".join(c.name for c in matches),
            )
            return None
    return None


def _fit_to_attribute(input_field, attribute) -> None:
    """Give a plain ``<input>`` without a ``type`` the control of its attribute: a number field, a date, a tick
    box, the values of an enumeration. An input that names its control (``type="text"`` too) keeps it."""
    attrs = input_field.custom_attributes or {}
    if input_field.field_type == InputFieldType.Text and "type" not in attrs and "data-gui-type" not in attrs:
        input_field.field_type = control_for(attribute)
        if input_field.field_type == InputFieldType.Checkbox and input_field.required:
            # A box that is not ticked is a value, "no": a browser lets a required one be saved as "yes" only
            input_field.required = False
            input_field.validationRules = re.sub(r"^required(,|$)", "", input_field.validationRules or "") or None


def _bind_form(form: Form, inputs, class_ref: Optional[str], class_model, domain_model, in_labels=frozenset()) -> None:
    """Bind the form and its inputs to a domain class (see ``parse_form``). An
    inferred class is chosen from every input, else from the inputs not inside
    a label (a consent checkbox edits no attribute)."""
    if domain_model is None:
        return
    _follow_renames(inputs, class_model)
    if class_ref:
        class_el = get_element_by_id(class_model, class_ref)
        domain_class = domain_model.get_class_by_name(class_el.get("name") if class_el else class_ref)
    else:
        domain_class = _infer_form_class(inputs, domain_model, form.name)
        if domain_class is None and in_labels:
            domain_class = _infer_form_class([i for i in inputs if i not in in_labels], domain_model, form.name)
    if domain_class is None:
        if class_ref:
            logger.warning("The form %r names the unknown class %r: it saves nothing", form.name, class_ref)
        elif inputs and form.mode == "edit":
            logger.warning("The form %r changes a record but has no class: it saves nothing", form.name)
        return
    form.data_binding = DataBinding(domain_concept=domain_class, name=f"{form.name}_binding")
    ends = _end_keys(form_ends(domain_class, domain_model))
    for input_field in inputs:
        # An input edits the attribute it names, else selects the related records it names
        attribute = _attribute_for(input_field, domain_class) or next(
            (ends[key] for key in _input_keys(input_field) if key in ends), None
        )
        if attribute is None and class_ref:
            # The user chose the class: what the input is called on the screen names its attribute
            shown = _normalized(input_field.label)
            attribute = next(
                (a for a in domain_class.all_attributes() if _normalized(a.name) == shown), ends.get(shown))
        if attribute is not None:
            input_field.data_binding = DataBinding(
                domain_concept=domain_class, data_field=attribute, name=f"{input_field.name}_binding"
            )
            _fit_to_attribute(input_field, attribute)
            continue
        named = (input_field.custom_attributes or {}).get("data-field-name")
        if named or class_ref:
            logger.warning("The field %r of form %r saves nothing: %s", input_field.label or input_field.name, form.name,
                           f"{domain_class.name} has no attribute {named!r} any more" if named
                           else f"it is not connected to an attribute of {domain_class.name}")


def parse_link(component: Dict[str, Any], styling, name: str, meta: Dict) -> Link:
    """
    Parse a hyperlink component.
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    label = extract_text_content(component) or ""
    if isinstance(attributes, dict) and not label:
        label = attributes.get("title") or attributes.get("aria-label") or attributes.get("data-label") or ""

    url = attributes.get("href") if isinstance(attributes, dict) else None
    if isinstance(attributes, dict):
        url = url or attributes.get("data-href")
        target = attributes.get("target") or attributes.get("data-target")
        rel = attributes.get("rel")
        description = attributes.get("title") or "Link element"
    else:
        target = None
        rel = None
        description = "Link element"

    link = Link(
        name=name,
        description=description,
        label=label,
        url=url,
        target=target,
        rel=rel,
        styling=styling,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "a"

    _attach_component_metadata(link, component, meta)
    return link


def parse_embedded_content(component: Dict[str, Any], styling, name: str, meta: Dict) -> EmbeddedContent:
    """
    Parse generic embedded content (e.g., maps/iframes).
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    source = None
    if isinstance(attributes, dict):
        source = attributes.get("src") or attributes.get("data-src")
    source = source or component.get("src")

    description = "Embedded content"
    if isinstance(attributes, dict):
        description = attributes.get("title") or attributes.get("aria-label") or description
    content_type = component.get("type") or component.get("tagName") or (attributes.get("data-content-type") if isinstance(attributes, dict) else None)

    embedded = EmbeddedContent(
        name=name,
        description=description,
        source=source,
        content_type=content_type,
        styling=styling,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "iframe"

    _attach_component_metadata(embedded, component, meta)
    return embedded


def parse_text(component: Dict[str, Any], styling, name: str, meta: Dict) -> Text:
    """
    Parse a text component.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata

    Returns:
        Text instance
    """
    text_element = Text(
        name=name,
        content=visible_text(component),
        description="Text element",
        styling=styling,
    )
    _attach_component_metadata(text_element, component, meta)
    return text_element


def parse_image(component: Dict[str, Any], styling, name: str, meta: Dict) -> Image:
    """
    Parse an image component.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata

    Returns:
        Image instance
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    description = "Image component"
    if isinstance(attributes, dict) and attributes.get("alt"):
        description = str(attributes.get("alt"))

    source = None
    if isinstance(attributes, dict):
        source = attributes.get("src") or attributes.get("data-src")
    if not source:
        source = component.get("src")

    image = Image(name=name, description=description, styling=styling, source=source)
    if meta["tagName"] is None:
        meta["tagName"] = "img"
    _attach_component_metadata(image, component, meta)
    return image


def parse_menu(component: Dict[str, Any], styling, name: str, meta: Dict) -> Menu:
    """
    Parse a menu/navigation component.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata

    Returns:
        Menu instance with menu items
    """
    menu_items = set()

    # Extract menu items from links or list items
    for menu_item_data in extract_menu_items(component):
        menu_item = MenuItem(
            label=menu_item_data.get('label', "Menu"),
            url=menu_item_data.get('url'),
            target=menu_item_data.get('target'),
            rel=menu_item_data.get('rel'),
        )
        # The page it names, until resolve_page_links knows the routes
        menu_item._navigate_to = menu_item_data.get('navigate_to')
        menu_items.add(menu_item)

    menu = Menu(
        name=name,
        description="Menu component",
        menuItems=menu_items,
        styling=styling,
    )

    if meta["tagName"] is None:
        meta["tagName"] = "nav"

    _attach_component_metadata(menu, component, meta)
    return menu


def parse_data_list(component: Dict[str, Any], styling, name: str, meta: Dict, class_model, domain_model) -> DataList:
    """
    Parse a data list component with data binding.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata
        class_model: Class diagram JSON, which knows the ids of the classes and attributes
        domain_model: Domain model for class resolution

    Returns:
        DataList instance with data sources
    """
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    tag = str(component.get("tagName", "")).lower()

    # Extract data sources from attributes
    list_sources = set()
    raw_fields = []
    if isinstance(attributes, dict):
        data_source_name = attributes.get("data-source") or attributes.get("data-bind")
        label_field_name = attributes.get("label-field") or attributes.get("data-label-field")
        value_field_name = attributes.get("data-field") or attributes.get("value-field")
        raw_fields_value = attributes.get("fields") or attributes.get("data-fields")
        if isinstance(raw_fields_value, str):
            raw_fields = [clean_attribute_name(part.strip()) for part in raw_fields_value.split(",") if part.strip()]
        elif isinstance(raw_fields_value, list):
            raw_fields = [clean_attribute_name(str(part)) for part in raw_fields_value]
        else:
            raw_fields = []

        if data_source_name and domain_model:
            class_element = get_element_by_id(class_model, data_source_name)
            domain_class = domain_model.get_class_by_name((class_element or {}).get("name") or data_source_name)
            if domain_class:
                chosen = [find_attribute(domain_class, class_model, field) for field in raw_fields]
                chosen = [attribute for attribute in chosen if attribute is not None]
                source = DataSourceElement(
                    name=domain_class.name,
                    dataSourceClass=domain_class,
                    fields=set(chosen),
                    label_field=find_attribute(domain_class, class_model, label_field_name),
                    value_field=find_attribute(domain_class, class_model, value_field_name),
                    field_names=[attribute.name for attribute in chosen],
                    label_field_name=clean_attribute_name(label_field_name) if label_field_name else None,
                    value_field_name=clean_attribute_name(value_field_name) if value_field_name else None,
                )
                list_sources.add(source)
        elif data_source_name:
            source = DataSourceElement(
                name=data_source_name,
                dataSourceClass=None,
                fields=set(),
                field_names=raw_fields,
                label_field_name=clean_attribute_name(label_field_name) if label_field_name else None,
                value_field_name=clean_attribute_name(value_field_name) if value_field_name else None,
            )
            list_sources.add(source)

    data_list = DataList(
        name=name,
        description="Data list component",
        list_sources=list_sources,
        styling=styling,
    )

    if meta["tagName"] is None:
        meta["tagName"] = tag or "ul"

    _attach_component_metadata(data_list, component, meta)
    return data_list


def parse_container(component: Dict[str, Any], styling, name: str, meta: Dict, parse_component_list_func) -> ViewContainer:
    """
    Parse a container component with children.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata
        parse_component_list_func: Function to parse child components

    Returns:
        ViewContainer instance with children
    """
    comp_type = str(component.get("type", "")).lower()
    tag = str(component.get("tagName", "")).lower()

    container = ViewContainer(
        name=name,
        description=f"{tag or comp_type} container",
        view_elements=set(),
        styling=styling,
    )

    children = parse_component_list_func(component.get("components"), component)
    container.view_elements = set(children)

    # Set layout if present in styling
    if styling and hasattr(styling, 'layout') and styling.layout:
        container.layout = styling.layout

    _attach_component_metadata(container, component, meta)
    return container


def is_text_element(component_type: Optional[str], tag: Optional[str]) -> bool:
    """Whether a component is text (a ``<label>``, a ``<p>``, a GrapesJS text block)."""
    return str(component_type or "").lower() in {"text", "label"} or str(tag or "").lower() in TEXT_TAGS


def wraps_input(component: Dict[str, Any]) -> bool:
    """Whether the component holds an input, at any depth (``<label><input type="radio"> Yes</label>``)."""
    return any(
        isinstance(child, dict) and (
            bool(INPUT_COMPONENT_TYPES & {str(child.get("type") or "").lower(), str(child.get("tagName") or "").lower()})
            or wraps_input(child)
        )
        for child in component.get("components") or []
    )


def parse_label_around_input(component: Dict[str, Any], styling, name: str, meta: Dict,
                             parse_component_list_func) -> ViewContainer:
    """A ``<label>`` (or other text element) around an input: a container of its
    content, its inputs labelled with its text."""
    container = parse_container(component, styling, name, meta, parse_component_list_func)
    # The text is shown as the label of the input
    container.view_elements = {e for e in container.view_elements if e.tag_name != LOOSE_TEXT_TAG}
    text = extract_text_content(component).strip()
    for element in collect_input_fields_recursive(container.view_elements):
        if not element.label and text:
            element.label = text
    return container


def parse_generic_component(component: Dict[str, Any], styling, name: str, meta: Dict, parse_component_list_func=None) -> ViewComponent:
    """
    Parse a generic/unknown component.
    If the component has children, creates a ViewContainer instead of ViewComponent.

    Args:
        component: GrapesJS component dict
        styling: Resolved Styling object
        name: Component name
        meta: Frontend metadata
        parse_component_list_func: Optional function to parse child components

    Returns:
        ViewComponent or ViewContainer instance
    """
    comp_type = str(component.get("type", "")).lower()
    tag = str(component.get("tagName", "")).lower()

    # Check if component has children
    components = component.get("components", [])
    has_children = isinstance(components, list) and len(components) > 0

    # If it has children, create a ViewContainer instead
    if has_children and parse_component_list_func:
        container = ViewContainer(
            name=name,
            description=f"{tag or comp_type} component",
            view_elements=set(),
            styling=styling,
        )

        children = parse_component_list_func(components, component)
        container.view_elements = set(children)

        # Set layout if present in styling
        if styling and hasattr(styling, 'layout') and styling.layout:
            container.layout = styling.layout

        _attach_component_metadata(container, component, meta)
        return container

    # Otherwise create a simple ViewComponent
    generic = ViewComponent(
        name=name,
        description=f"{tag or comp_type} component",
        styling=styling,
    )
    _attach_component_metadata(generic, component, meta)
    return generic
