from __future__ import annotations

import json
import logging
import re
import sys
from decimal import ROUND_CEILING, Decimal
from enum import Enum
from functools import cached_property
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlencode

from besser.BUML.metamodel.gui import (
    Alert,
    Button,
    DataBinding,
    DataList,
    EmbeddedContent,
    Form,
    Image,
    InputField,
    InputFieldType,
    Link,
    Menu,
    MenuItem,
    RecordDetails,
    SelectOption,
    Text,
    ViewComponent,
    ViewContainer,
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
from besser.BUML.metamodel.structural import Association, AssociationClass, Class, Enumeration, Property
from besser.generators.backend.api_generator import sent_parameters
from besser.generators.backend.endpoints import searchable_attributes
from besser.generators.attribute_defaults import default_values, has_default
from besser.generators.structural_utils import (
    display_attribute,
    end_key,
    form_ends,
    get_deferred_ends,
    get_demanded_ends,
    heading_attribute,
    is_alternate_key,
    is_linked_end,
    is_many_valued,
    is_password_field,
    is_server_owned_attribute,
    is_shadowed_by_association_end,
    key_attribute,
    needs_a_value,
    settable_ends,
    shown_attributes,
)
from besser.utilities import sort_by_timestamp
from besser.utilities.app_name import resolve_app_name
from besser.utilities.gui_forms import control_for, elements_in_order, field_labels, form_inputs, submit_button
from besser.utilities.provenance import get_besser_version
from besser.utilities.utils import display_order_key

from .api_client import api_client_context
from .editor_colors import follow_dark_setting_inline
from .login import SIGN_IN_TITLE, login_context
from .routes import page_route

logger = logging.getLogger(__name__)

_CHARTS = (LineChart, BarChart, PieChart, RadarChart, RadialBarChart)
# Components that only read their records, so they may read them from a
# DataBinding.endpoint; tables, maps and forms also write back through the
# class's CRUD API and keep it.
_ENDPOINT_READERS = (*_CHARTS, MetricCard)
# Web fonts personalization can choose (the editor's READABILITY_FONT_STYLESHEETS), by the
# family names that need them. index.html links only those the GUI uses.
_PERSONALIZATION_FONT_STYLESHEETS = (
    (("Atkinson Hyperlegible", "Lexend", "Fredoka"),
     "https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700"
     "&family=Lexend:wght@400;700&family=Fredoka:wght@400;700&display=swap"),
    (("OpenDyslexic",), "https://cdn.jsdelivr.net/npm/@fontsource/opendyslexic@5.3.0/index.css"),
)


def _not_a_field(attribute: Property) -> bool:
    """Whether the API takes no value for ``attribute``: the server sets it, or a relation has its name."""
    return is_server_owned_attribute(attribute) or is_shadowed_by_association_end(attribute)


def _enum_options(enumeration: Enumeration) -> List[str]:
    """The literal names of an enumeration, in model order."""
    return [literal.name for literal in sort_by_timestamp(enumeration.literals)]


def _decimal_limit(attribute: Any) -> float | None:
    """The largest magnitude a float with a precision holds in its DECIMAL(precision, scale) column; None otherwise."""
    if not isinstance(attribute, Property) or attribute.precision is None:
        return None
    limit = Decimal(10) ** (attribute.precision - attribute.scale) - Decimal(1).scaleb(-attribute.scale)
    return min(float(limit), sys.float_info.max)


def _decimal_step(attribute: Any) -> str | None:
    """The step of the input of a float with a precision: one unit of its scale (0.01 for a scale of 2, 1 for 0)."""
    if not isinstance(attribute, Property) or attribute.precision is None:
        return None
    return f"{Decimal(1).scaleb(-attribute.scale):f}"


def _has_no_step(input_field: InputField) -> bool:
    """Whether the design sets no step: the editor gives every spinner a step of 1."""
    return input_field.step is None or (input_field.field_type == InputFieldType.Spinner and input_field.step == 1)


def _value_range_keys(attribute: Any, typed: bool = True) -> Dict[str, Any]:
    """``minValue`` / ``maxValue`` of an attribute's value range, only for the bounds that are set.

    Empty for an attribute without a range invariant (derived or multi-valued), as in the backend,
    and for a ``FieldColumn.field`` that is not a ``Property``. A float with a precision that is ``typed`` is also
    bound by what its DECIMAL column holds: a slider or a rating with that range would be of no use.
    """
    if not isinstance(attribute, Property) or attribute.is_derived or attribute.multiplicity.max > 1:
        return {}
    limit = _decimal_limit(attribute) if typed else None
    if limit is None and attribute.value_range_constraint() is None:
        return {}
    bounds = {"minValue": attribute.min_value, "maxValue": attribute.max_value}
    if attribute.precision is not None and attribute.min_value is not None:
        # A browser counts the steps from the minimum: from 0.005 on, hundredths would never reach 19.99
        unit = Decimal(1).scaleb(-attribute.scale)
        bounds["minValue"] = float((Decimal(repr(attribute.min_value)) / unit).to_integral_value(ROUND_CEILING) * unit)
    if limit is not None:
        bounds = {"minValue": max(-limit, bounds["minValue"]) if bounds["minValue"] is not None else -limit,
                  "maxValue": min(limit, bounds["maxValue"]) if bounds["maxValue"] is not None else limit}
    return {key: bound for key, bound in bounds.items() if bound is not None}


_FRACTIONAL_TYPES = frozenset({"float", "double", "decimal"})
_MULTIPLE_CHOICE = frozenset({InputFieldType.CheckboxGroup, InputFieldType.MultiSelect})
_CHOICE_TYPES = _MULTIPLE_CHOICE | {InputFieldType.Dropdown, InputFieldType.RadioGroup}
# What an input without a label is called where the name of its type is no plain word
_READABLE_TYPES = {
    InputFieldType.TextArea: "Text", InputFieldType.RichText: "Text", InputFieldType.Spinner: "Number",
    InputFieldType.Slider: "Number", InputFieldType.Range: "Number", InputFieldType.Dropdown: "Choice",
    InputFieldType.RadioGroup: "Choice", InputFieldType.CheckboxGroup: "Choices",
    InputFieldType.MultiSelect: "Choices", InputFieldType.Toggle: "Yes or no", InputFieldType.Checkbox: "Yes or no",
    InputFieldType.DateTime: "Date and time", InputFieldType.DateRange: "Dates", InputFieldType.Tel: "Phone",
    InputFieldType.URL: "Web address", InputFieldType.OTP: "Code", InputFieldType.ImageUpload: "Image",
}


# What the editor once wrote on a new page, for its author: no text of an app
_STARTER_TEXTS = frozenset({
    "Start building this page.", "Beginne mit dem Aufbau dieser Seite.", "Commencez à construire cette page.",
    "Empieza a construir esta página.", "Comença a construir aquesta pàgina.", "Fänkt un, dës Säit opzebauen.",
})


def _is_starter_text(element: ViewComponent) -> bool:
    return isinstance(element, Text) and (element.content or "").strip() in _STARTER_TEXTS


def _is_input_block(element: ViewComponent) -> bool:
    """Whether an input is a block of the editor, drawn as a box around a label and the control; any other is the control."""
    return isinstance(element, InputField) and any(
        str(kind or "").startswith("gui-input-")
        for kind in (element.component_type, (element.custom_attributes or {}).get("data-gui-component")))


def readable_name(name: str) -> str:
    """A name of the model as a label: ``unit_price`` and ``unitPrice`` read "Unit price"."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z][a-z])", " ", name.replace("_", " "))
    words = re.sub(r" ([A-Z])(?=[a-z])", lambda match: " " + match.group(1).lower(), words)
    return words[:1].upper() + words[1:]


def _default_text(value: Any) -> Any:
    """The default value of an attribute as an input holds it."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return getattr(value, "name", None) or str(value)


def _default_of(attribute: Property) -> Any:
    """The default of an attribute as an input holds it: several values are one text ("a, b"), none is ``None``."""
    if not has_default(attribute):
        return None
    if is_many_valued(attribute):
        return ", ".join(str(_default_text(value)) for value in default_values(attribute)) or None
    return _default_text(attribute.default_value)


def _validation_rules(rules: Optional[str]) -> Dict[str, str]:
    """``InputField.validationRules`` by rule name; the pattern may itself hold commas."""
    parts = re.split(r",(?=(?:required|pattern|min|max|minlength|maxlength)(?:[:,]|$))", rules or "")
    return dict(part.split(":", 1) for part in parts if ":" in part)


def _is_label_around(container: ViewContainer) -> bool:
    """Whether a container of a form is a text element around one input (``<label>Name <input></label>``)."""
    inputs = [e for e in elements_in_order(container.view_elements) if isinstance(e, InputField)]
    return (container.tag_name or "").lower() in ("label", "p", "span") and len(inputs) == 1


def _chosen_color(color: Optional[str], *defaults: str) -> Optional[str]:
    """None for a colour the editor stores on every widget: one nobody chose leaves room for the theme's."""
    return None if color and color.lower() in map(str.lower, defaults) else color


def _insert_before_submit(nodes: List[Dict[str, Any]], extra: List[Dict[str, Any]]) -> bool:
    """Put ``extra`` before the submit button and the buttons beside it, in the innermost container that also
    holds an input."""
    def holds(node, node_type) -> bool:
        return node["type"] == node_type or any(holds(child, node_type) for child in node.get("children") or [])

    for index, node in enumerate(nodes):
        if holds(node, "form-submit"):
            if not (holds(node, "form-field") and _insert_before_submit(node["children"], extra)):
                while index and nodes[index - 1]["type"] == "button":
                    index -= 1
                nodes[index:index] = extra
            return True
    return False


class GuiSerializationMixin:
    # The nodes of the inputs, labels and submit button of the form being serialized
    _form_parts: Dict[Any, Dict[str, Any]] = {}

    def _build_generation_context(self) -> Dict[str, Any]:
        components_payload, styles_payload, meta = self._serialize_gui_model()

        # Collect all unique field names from all FieldColumns across all Tables
        all_table_fields = self._collect_all_table_fields()

        # Get used component types for conditional rendering in templates
        used_component_types = self._get_used_component_types()

        styles_text = f"{components_payload} {styles_payload} {getattr(self.gui_model, 'stylesheet', '')}".lower()
        font_stylesheets = [
            href for families, href in _PERSONALIZATION_FONT_STYLESHEETS
            if any(family.lower() in styles_text for family in families)
        ]

        return {
            "model": self.gui_model,
            "components_json": self._to_pretty_json(components_payload),
            "styles_json": self._to_pretty_json(styles_payload),
            "many_valued": any(is_many_valued(attribute) for cls in self.model.get_classes()
                               for attribute in cls.attributes),
            "has_decimals": any(attribute.precision for cls in self.model.get_classes() for attribute in cls.attributes),
            "main_page_id": meta.get("main_page_id"),
            "main_page_name": meta.get("main_page_name"),
            "pages_meta": meta.get("pages", []),
            "module_name": meta.get("module_name"),
            "all_table_fields": all_table_fields,
            "used_components": used_component_types,
            "app_title": resolve_app_name(self.app_name, getattr(self.model, "name", None))[0],
            "besser_version": get_besser_version(),
            "font_stylesheets": font_stylesheets,
            "currency": self.gui_model.currency,
            "accounts": self.accounts,
            **login_context(self.gui_model, components_payload["pages"], meta.get("main_page_id"), self.accounts),
        }

    def _serialize_gui_model(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        pages: List[Dict[str, Any]] = []
        pages_meta: List[Dict[str, str]] = []
        self._style_map = {}
        self._node_elements = {}

        modules = self._sorted_by_name(self.gui_model.modules)
        module_name = modules[0].name if modules else "AppModule"
        main_page_id: Optional[str] = None
        main_page_name: Optional[str] = None

        for module in modules:
            for screen in self._sorted_by_name(module.screens):
                screen_node = self._serialize_screen(screen)
                pages.append(screen_node)
                pages_meta.append(
                    {
                        "id": screen_node["id"],
                        "name": screen_node.get("name") or screen_node["id"],
                        "route_path": screen_node.get("route_path"),
                    }
                )
                if screen_node.get("is_main") and main_page_id is None:
                    main_page_id = screen_node["id"]
                    main_page_name = screen_node.get("name")

        if main_page_id is None and pages:
            # A record page needs a record, so the app cannot start on one
            start = next((page for page in pages if "record_class" not in page), pages[0])
            main_page_id = start["id"]
            main_page_name = start.get("name")

        styles_payload = {"styles": list(self._style_map.values())}
        components_payload = {"pages": pages}
        meta = {
            "main_page_id": main_page_id,
            "main_page_name": main_page_name,
            "pages": pages_meta,
            "module_name": module_name,
        }
        return components_payload, styles_payload, meta

    # --------------------------------------------------------------------- #
    # Screen & component serialization
    # --------------------------------------------------------------------- #
    def _serialize_screen(self, screen: ViewContainer) -> Dict[str, Any]:
        # Screens may have page_id (preferred) or component_id, fallback to name
        # Note: page_id is set by processor.py for GrapesJS pages
        screen_id = getattr(screen, 'page_id', None) or screen.component_id or screen.name
        screen_name = screen.name

        self._current_screen = screen
        node: Dict[str, Any] = {
            "id": screen_id,
            "name": screen.description or self._humanize(screen_name),
            "description": screen.description or "",
            "is_main": bool(screen.is_main_page),
            "route_path": screen.route_path or page_route(screen_name),
            "components": [],
        }
        if screen.record_class is not None:
            node["record_class"] = screen.record_class.name
            node["record_key_fields"] = self._row_key_fields(screen.record_class)
            node["record_type_field"] = self._type_field(screen.record_class)

        self._register_component_style(screen_id, screen.styling, getattr(screen, "layout", None))

        # Sort elements by display_order to preserve JSON ordering
        elements = list(screen.view_elements)
        elements.sort(key=lambda e: (*display_order_key(e), e.name))

        for element in elements:
            node["components"].append(self._serialize_component(element))

        return self._remember_element(self._clean_dict(node), screen)

    def _serialize_component(self, element: ViewComponent) -> Dict[str, Any]:
        if element in self._form_parts:
            return self._form_parts[element]
        if _is_input_block(element):  # Outside a form, it looks as in one
            return {"type": "form-field", "field": self._form_input(None, element)}
        component_type = self._map_component_type(element)

        # Use metadata from BUML metamodel (no getattr needed - these are real attributes!)
        # Fallback to defaults only if None
        component_id = element.component_id or element.name or f"{element.__class__.__name__}"
        tag = element.tag_name
        class_list = element.css_classes
        attributes = element.custom_attributes
        display_order = element.display_order

        node: Dict[str, Any] = {
            "id": component_id,
            "type": component_type,
            "name": self._derive_display_name(element),
            "description": element.description or "",
            "tag": tag,
            "class_list": class_list,
            "attributes": attributes,
            "display_order": display_order,
        }

        # A list's layout is how it shows its records, not a CSS layout
        layout = None if isinstance(element, DataList) else getattr(element, "layout", None)
        self._register_component_style(component_id, element.styling, layout, element)

        if isinstance(element, ViewContainer) and not isinstance(element, Form):
            # Sort children by display_order to preserve JSON ordering
            children_list = [child for child in element.view_elements if not _is_starter_text(child)]
            children_list.sort(key=lambda e: (*display_order_key(e), e.name))

            children = [self._serialize_component(child) for child in children_list]
            if children:
                node["children"] = children

        if isinstance(element, Text):
            node["content"] = element.content or ""

        if isinstance(element, Image):
            node["alt"] = element.description or ""
            node["src"] = getattr(element, "source", None)

        if isinstance(element, Link):
            node["label"] = element.label
            node["url"] = element.url
            node["target"] = element.target
            node["rel"] = element.rel

        if isinstance(element, EmbeddedContent):
            node["src"] = element.source
            node["content_type"] = element.content_type or element.name
            node["extra_props"] = element.extra_props or None

        if isinstance(element, Button):
            node["label"] = element.label
            if element.content:
                node["children"] = [self._serialize_component(part) for part in element.content]
            node["button_type"] = self._enum_value(getattr(element, "buttonType", None))
            node["action_type"] = self._enum_value(getattr(element, "actionType", None))
            target_screen = getattr(element, "targetScreen", None)
            if target_screen:
                node["target_screen"] = getattr(target_screen, "name", None)
                node["target_screen_path"] = getattr(target_screen, "route_path", None)
            node["target_url"] = element.target_url
            if element.confirmation_required:
                node["confirm_message"] = element.confirmation_message or "Are you sure?"
            events = self._serialize_events(element)
            if events:
                node["events"] = events

            # Handle method execution using method_btn (Method object reference)
            method_btn = getattr(element, "method_btn", None)
            if method_btn:
                # Get method name and class from the Method object
                method_name = method_btn.name
                method_class = method_btn.owner
                class_name = method_class.name if method_class else None

                if method_name and class_name:
                    # Clean the method name (remove visibility and parameters if present)
                    clean_method_name = method_name.split('(')[0] if '(' in method_name else method_name

                    # Older projects label the button with the method's code name; a typed label stays
                    if (element.label or "").strip() in (clean_method_name, f"+ {clean_method_name}"):
                        node["label"] = attributes["button-label"] = readable_name(clean_method_name)

                    # Update attributes with clean names (not IDs)
                    if 'data-method-name' in attributes:
                        attributes['method-name'] = clean_method_name
                        del attributes['data-method-name']

                    if 'data-method-class' in attributes:
                        attributes['method-class'] = class_name
                        del attributes['data-method-class']

                    # /book/{book_id}/methods/decrease_stock/, or /book/methods/count_books/
                    # for a class-level method, which runs on no row
                    attributes['endpoint'], class_level = self._method_route(class_name, clean_method_name)
                    if self._declared_address(class_name, clean_method_name):
                        attributes['downloads'] = True
                    # Without a table to take the record from, a method of the page's class runs on the open record
                    on_open_record = not class_level and not getattr(element, "instance_source", None) \
                        and self._is_kind_of(self._current_screen.record_class, method_class)
                    if on_open_record:
                        attributes['on-open-record'] = True
                    is_instance = (on_open_record or getattr(element, "is_instance_method", False)) and not class_level
                    attributes['is-instance-method'] = str(is_instance).lower()

                    # An association class has two key fields but one id in its method routes
                    key_fields = self._row_key_fields(method_class)
                    if not class_level and len(key_fields) == 1 and key_fields != ["id"]:
                        attributes['instance-key-fields'] = key_fields
                    if not class_level:
                        attributes['instance-entity'] = class_name
                        display_field = self._select_display_field(sort_by_timestamp(list(method_class.all_attributes())))
                        attributes['instance-display-field'] = display_field
                        attributes['instance-display-type'] = self._path_type(method_class, display_field)
                        attributes['instance-type-field'] = self._type_field(method_class)
                        shown = self._current_screen.record_class if on_open_record \
                            else self._class_of_table(getattr(element, "instance_source", None))
                        if attributes['instance-type-field'] and shown not in (None, method_class):
                            attributes['instance-type'] = shown.name.lower()  # Its rows do not say their class

                    # Same default message as a CRUD button's confirmation
                    if getattr(element, "confirmation_required", False):
                        attributes['confirm-message'] = element.confirmation_message or "Are you sure?"

                    # Extract input parameters from the method
                    if hasattr(method_btn, 'parameters') and method_btn.parameters:
                        input_params = {}
                        for param in sent_parameters(method_btn):
                            # Skip 'self' and 'session' parameters
                            if param.name.lower() not in ('self', 'session'):
                                param_type = getattr(param, "type", None)
                                param_type_name = getattr(param_type, "name", "any")
                                default_value = getattr(param, "default_value", None)

                                param_data: Dict[str, Any] = {
                                    "type": param_type_name,
                                    "required": default_value is None,
                                }

                                if default_value is not None:
                                    if isinstance(default_value, (str, int, float, bool)):
                                        param_data["default"] = default_value
                                    else:
                                        param_data["default"] = str(default_value)

                                if isinstance(param_type, Class):
                                    target_attrs = sort_by_timestamp(list(param_type.all_attributes()))
                                    lookup_field = self._select_display_field(target_attrs)
                                    param_data["input_kind"] = "lookup"
                                    param_data["entity"] = param_type_name
                                    param_data["target_field"], param_data["target_type"] = (
                                        self._target_key(param_type, target_attrs))
                                    if lookup_field:
                                        param_data["lookup_field"] = lookup_field
                                        param_data["lookup_type"] = self._path_type(param_type, lookup_field)
                                    type_field = self._type_field(param_type)
                                    if type_field:
                                        param_data["type_field"] = type_field
                                elif isinstance(param_type, Enumeration):
                                    param_data["input_kind"] = "enum"
                                    param_data["options"] = _enum_options(param_type)

                                input_params[param.name] = param_data

                        if input_params:
                            attributes['input-parameters'] = input_params

            crud = self._crud_button_target(element)
            if crud:
                node["crud"] = crud

            # Output instance_source (table/component ID providing instance data)
            instance_source = getattr(element, "instance_source", None)
            if instance_source:
                # If it's a ViewComponent object, get its component_id; otherwise use the string ID
                if hasattr(instance_source, 'component_id'):
                    attributes['instance-source'] = instance_source.component_id
                elif isinstance(instance_source, str):
                    attributes['instance-source'] = instance_source

        if isinstance(element, InputField):
            node["input_type"] = self._enum_value(getattr(element, "field_type", None))
            node["validation"] = getattr(element, "validationRules", None)
            label = getattr(element, "label", None)
            if label:
                node["label"] = label
            placeholder = getattr(element, "placeholder", None)
            if placeholder:
                node["placeholder"] = placeholder
            if getattr(element, "required", False):
                node["required"] = True
            default_value = getattr(element, "default_value", None)
            if default_value is not None:
                node["default_value"] = default_value
            options = getattr(element, "options", None)
            if options:
                node["options"] = [{"value": o.value, "label": o.label} for o in options]
            min_value = getattr(element, "min_value", None)
            if min_value is not None:
                node["min_value"] = min_value
            max_value = getattr(element, "max_value", None)
            if max_value is not None:
                node["max_value"] = max_value
            step = getattr(element, "step", None)
            if step is not None:
                node["step"] = step
            if getattr(element, "multiple", False):
                node["multiple"] = True

        if isinstance(element, Alert):
            node["content"] = getattr(element, "content", "") or ""
            node["severity"] = self._enum_value(getattr(element, "severity", None)) or "Info"
            title = getattr(element, "title", None)
            if title:
                node["title"] = title
            if getattr(element, "dismissible", False):
                node["dismissible"] = True

        if isinstance(element, Form):
            self._serialize_form(element, node, attributes)

        if isinstance(element, Menu):
            items = []
            for item in self._sorted_menu_items(element.menuItems):
                items.append(
                    self._clean_dict(
                        {
                            "label": item.label,
                            "url": getattr(item, "url", None),
                            "target": getattr(item, "target", None),
                            "rel": getattr(item, "rel", None),
                        }
                    )
                )
            if items:
                node["items"] = items

        if isinstance(element, DataList):
            sources = []
            for source in self._sorted_by_name(element.list_sources):
                domain_name = getattr(getattr(source, "dataSourceClass", None), "name", None)
                # field_names keeps the order the fields were chosen in
                fields = list(getattr(source, "field_names", None) or []) or sorted(
                    field.name for field in getattr(source, "fields", []))
                label_field_name = getattr(getattr(source, "label_field", None), "name", None) or getattr(
                    source, "label_field_name", None
                )
                value_field_name = getattr(getattr(source, "value_field", None), "name", None) or getattr(
                    source, "value_field_name", None
                )
                attributes = sort_by_timestamp(source.dataSourceClass.all_attributes()) if domain_name else []
                fields = (fields or [name for name in (label_field_name, value_field_name) if name]
                          or [self._select_display_field(attributes)])
                sources.append(
                    self._clean_dict(
                        {
                            "name": source.name,
                            "domain": domain_name,
                            "fields": fields,
                            "label_field": label_field_name,
                            "value_field": value_field_name,
                            "field_types": {attribute.name: self._field_type(attribute)
                                            for attribute in attributes if attribute.name in fields},
                        }
                    )
                )
            if sources:
                node["data_sources"] = sources
            if component_type == "card-list":
                title_field = element.title_field
                if title_field is None and element.data_binding is not None:
                    title_field = display_attribute(
                        sort_by_timestamp(element.data_binding.domain_concept.all_attributes()))
                shown = (title_field, element.subtitle_field, element.badge_field, element.image_field, element.sort_field)
                node["list"] = self._clean_dict(
                    {
                        "layout": element.layout,
                        "titleField": getattr(title_field, "name", None),
                        "subtitleField": getattr(element.subtitle_field, "name", None),
                        "badgeField": getattr(element.badge_field, "name", None),
                        "imageField": getattr(element.image_field, "name", None),
                        "badgeOptions": _enum_options(element.badge_field.type)
                        if element.badge_field and isinstance(element.badge_field.type, Enumeration) else None,
                        "fieldTypes": {field.name: self._field_type(field) for field in shown if field is not None},
                        "searchable": element.searchable or None,
                        **self._record_collection_options(element),
                    }
                )

        if isinstance(element, RecordDetails):
            cls = element.data_binding.domain_concept if element.data_binding is not None else None
            # A link is known by the two records it joins: no attribute names it
            if cls is not None and not isinstance(cls, AssociationClass):
                heading = heading_attribute(sort_by_timestamp(cls.all_attributes()))
                if heading is not None:
                    node["title_field"], node["title_type"] = heading.name, self._field_type(heading)
            node["fields"] = self._record_detail_fields(element, node.get("title_field"))

        if isinstance(element, LineChart):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "lineWidth": element.line_width,
                    "curveType": element.curve_type,
                    "showGrid": element.show_grid,
                    "showLegend": element.show_legend,
                    "showTooltip": element.show_tooltip,
                    "animate": element.animate,
                    "legendPosition": element.legend_position,
                    "gridColor": _chosen_color(element.grid_color, "#e0e0e0"),
                    "dotSize": element.dot_size,
                }
            )
            chart_colors = self._extract_chart_colors(element)
            node["color"] = element.primary_color or chart_colors.get("line")
            # Serialize series with data bindings
            series_list = self._serialize_chart_series(element.series)
            if series_list:
                node["series"] = series_list

        if isinstance(element, BarChart):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "barWidth": element.bar_width,
                    "orientation": element.orientation,
                    "showGrid": element.show_grid,
                    "showLegend": element.show_legend,
                    "showTooltip": element.show_tooltip,
                    "stacked": element.stacked,
                    "animate": element.animate,
                    "legendPosition": element.legend_position,
                    "gridColor": _chosen_color(element.grid_color, "#e0e0e0"),
                    "barGap": element.bar_gap,
                }
            )
            chart_colors = self._extract_chart_colors(element)
            node["color"] = element.primary_color or chart_colors.get("bar")
            # Serialize series with data bindings
            series_list = self._serialize_chart_series(element.series)
            if series_list:
                node["series"] = series_list

        if isinstance(element, PieChart):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "showLegend": element.show_legend,
                    "legendPosition": self._enum_value(element.legend_position),
                    "showLabels": element.show_labels,
                    "labelPosition": self._enum_value(element.label_position),
                    "paddingAngle": element.padding_angle,
                    "innerRadius": element.inner_radius,
                    "outerRadius": element.outer_radius,
                    "startAngle": element.start_angle,
                    "endAngle": element.end_angle,
                }
            )
            node["color"] = element.primary_color
            # Serialize series with data bindings
            series_list = self._serialize_chart_series(element.series)
            if series_list:
                node["series"] = series_list

        if isinstance(element, RadarChart):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "showGrid": element.show_grid,
                    "showTooltip": element.show_tooltip,
                    "showLegend": element.show_legend,
                    "legendPosition": element.legend_position,
                    "dotSize": element.dot_size,
                    "gridType": element.grid_type,
                    "strokeWidth": element.stroke_width,
                    "showRadiusAxis": element.show_radius_axis,
                }
            )
            node["color"] = element.primary_color
            # Serialize series with data bindings
            series_list = self._serialize_chart_series(element.series)
            if series_list:
                node["series"] = series_list

        if isinstance(element, RadialBarChart):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "startAngle": element.start_angle,
                    "endAngle": element.end_angle,
                    "innerRadius": element.inner_radius,
                    "outerRadius": element.outer_radius,
                    "showLegend": element.show_legend,
                    "legendPosition": element.legend_position,
                    "showTooltip": element.show_tooltip,
                }
            )
            node["color"] = element.primary_color
            # Serialize series with data bindings
            series_list = self._serialize_chart_series(element.series)
            if series_list:
                node["series"] = series_list

        if isinstance(element, Table):
            node["title"] = self._shown_title(element.title, element)
            node["chart"] = self._clean_dict(
                {
                    "showHeader": element.show_header,
                    "stripedRows": element.striped_rows,
                    "showPagination": element.show_pagination,
                    "rowsPerPage": element.rows_per_page,
                    "actionButtons": getattr(element, "action_buttons", False),
                    **({} if element.searchable else {"searchable": False}),
                    "headerColor": _chosen_color(element.primary_color, "#2c3e50"),
                    **self._record_collection_options(element),
                    # A click on a row leaves the page: a button that needs a selected row needs another way to get it
                    "selectRows": bool(element.row_screen and element.row_screen.record_class
                                       and self._has_button_for_selected_row(element)) or None,
                }
            )

            # Serialize columns from Column objects
            columns = []
            for col in getattr(element, "columns", []) or []:
                column_dict = {"label": col.label}

                if isinstance(col, FieldColumn):
                    if isinstance(col.field, Property) and is_shadowed_by_association_end(col.field):
                        continue  # A record holds the relation under this name
                    column_dict["column_type"] = "field"
                    column_dict["field"] = col.field.name if hasattr(col.field, "name") else str(col.field)

                    # Check if the field type is an Enumeration
                    field_type = getattr(col.field, "type", None)
                    if isinstance(field_type, Enumeration):
                        column_dict["type"] = "enum"
                        # Extract enumeration literal names as options
                        column_dict["options"] = _enum_options(field_type)
                    else:
                        column_dict["type"] = field_type.name if hasattr(field_type, "name") else "str"

                    # Check if the field is required based on minimum multiplicity
                    if hasattr(col.field, "multiplicity") and hasattr(col.field.multiplicity, "min"):
                        column_dict["required"] = col.field.multiplicity.min > 0
                    else:
                        column_dict["required"] = False
                    column_dict.update(_value_range_keys(col.field))
                    if _decimal_step(col.field):
                        column_dict["step"] = _decimal_step(col.field)

                elif isinstance(col, LookupColumn):
                    column_dict["column_type"] = "lookup"
                    column_dict["path"] = col.path.name if hasattr(col.path, "name") else str(col.path)
                    column_dict["entity"] = col.path.type.name if hasattr(col.path, "type") and hasattr(col.path.type, "name") else ""
                    column_dict["field"] = col.field.name if hasattr(col.field, "name") else str(col.field)
                    field_type = getattr(col.field, "type", None)
                    column_dict["type"] = getattr(field_type, "name", "str")
                    if isinstance(field_type, Enumeration):
                        column_dict["type"] = "enum"
                        column_dict["options"] = _enum_options(field_type)
                    # Several related records: the values of one cell, each of the attribute's type
                    if getattr(getattr(col.path, "multiplicity", None), "max", 1) > 1 \
                            and not self._is_linked_end(element, col.path):
                        column_dict["itemType"] = column_dict["type"]
                        column_dict["type"] = "list"

                    # Check if the lookup path is required based on minimum multiplicity
                    if hasattr(col.path, "multiplicity") and hasattr(col.path.multiplicity, "min"):
                        column_dict["required"] = col.path.multiplicity.min > 0
                    else:
                        column_dict["required"] = False

                elif isinstance(col, ExpressionColumn):
                    column_dict["column_type"] = "expression"
                    column_dict["field"] = col.label
                    column_dict["expression"] = col.expression
                    column_dict["type"] = "computed"

                if getattr(col, "format", "auto") != "auto":
                    column_dict["format"] = col.format

                columns.append(column_dict)

            if columns:
                node["chart"]["columns"] = columns

            # Build complete form columns from domain metadata (all attributes + associations)
            form_columns = []
            binding = getattr(element, "data_binding", None)
            domain_concept = getattr(binding, "domain_concept", None) if binding else None
            if domain_concept:
                attributes = list(domain_concept.all_attributes())
                attributes = sort_by_timestamp(attributes) if attributes else []
                for attr in attributes:
                    if _not_a_field(attr):
                        continue
                    field_type = getattr(attr, "type", None)
                    column_dict = {
                        "column_type": "field",
                        "field": attr.name,
                        "label": attr.name,
                        "type": "str",
                        "required": False,
                        "defaultValue": _default_text(attr.default_value),
                    }

                    if isinstance(field_type, Enumeration):
                        column_dict["type"] = "enum"
                        column_dict["options"] = _enum_options(field_type)
                    elif field_type and getattr(field_type, "name", None):
                        column_dict["type"] = field_type.name

                    is_optional = getattr(attr, "is_optional", False)
                    # The backend schema accepts null exactly for these (as Optional[...])
                    column_dict["nullable"] = bool(is_optional) and not getattr(attr, "is_id", False)
                    if not is_optional:
                        multiplicity = getattr(attr, "multiplicity", None)
                        if multiplicity and getattr(multiplicity, "min", 0) > 0:
                            column_dict["required"] = True

                    if is_many_valued(attr):
                        # An empty box of several values is an empty list
                        column_dict.update(type="list", nullable=False, defaultValue=_default_of(attr))
                    column_dict.update(_value_range_keys(attr))
                    if _decimal_step(attr):
                        column_dict["step"] = _decimal_step(attr)
                    form_columns.append(column_dict)

                # Display fields the user configured on the table's lookup columns:
                # the dialog's selects should show the same values as the table.
                # Of two columns of one relation (a customer's name and tier) the first counts.
                configured_lookup_fields = {
                    c.get("path"): c.get("field")
                    for c in reversed(columns)
                    if c.get("column_type") == "lookup" and c.get("path") and c.get("field")
                }

                offered = self._settable_ends(domain_concept)
                for end in offered:
                    form_columns.append(self._lookup_form_column(
                        end, configured_lookup_fields.get(end.name), is_linked_end(domain_concept, end)))
                links_to_add = self._links_to_add(domain_concept, {end.name for end in offered})
                if links_to_add:
                    node["chart"]["linksToAdd"] = links_to_add

                kept_by_updates = self._kept_by_updates(domain_concept)
                for column in form_columns:
                    if column["field"] in kept_by_updates:
                        column["fixed"] = True  # The edit dialog shows it, the add dialog asks for it

            if form_columns:
                # An empty table names the page to go to first, when a new record needs a record of another class
                for column in form_columns:
                    listed, listed_class = self._screen_to_add_on(column.get("entity") if column.get("required") else None)
                    if listed is not None:
                        column["listPath"] = listed.route_path or page_route(listed.name)
                        column["listEntity"] = listed_class.name
                node["chart"]["formColumns"] = form_columns
            if domain_concept is not None and domain_concept.is_abstract:
                node["chart"]["canCreate"] = False  # its records are made as one of its subclasses

            # Remove raw GrapesJS columns from attributes - we use the processed columns in chart
            if "attributes" in node and isinstance(node["attributes"], dict) and "columns" in node["attributes"]:
                node["attributes"] = {k: v for k, v in node["attributes"].items() if k != "columns"}

        if isinstance(element, MetricCard):
            node["title"] = self._shown_title(element.metric_title, element)
            node["metric"] = self._clean_dict(
                {
                    "metricTitle": element.metric_title,
                    "format": element.format,
                    "valueColor": _chosen_color(element.value_color, "#2c3e50"),
                    "valueSize": element.value_size,
                    "showTrend": element.show_trend,
                    "positiveColor": element.positive_color,
                    "negativeColor": element.negative_color,
                    "value": 0,  # Default placeholder - will be populated from API
                }
            )
            node["color"] = element.primary_color or element.value_color or "#2c3e50"

        if isinstance(element, Map):
            node["title"] = self._shown_title(element.title, element)
            node["map_config"] = self._clean_dict(
                {
                    "centerLatitude": element.center_latitude,
                    "centerLongitude": element.center_longitude,
                    "zoom": element.zoom,
                    "fitToData": element.effective_fit_to_data(),
                }
            )
            # Serialize each MapLayer with its own data binding and field references
            serialized_layers = []
            for layer in getattr(element, "layers", None) or []:
                lt = layer.effective_layer_type()
                serialized_layers.append(
                    self._clean_dict(
                        {
                            "name": layer.label or layer.name,
                            "type": lt.value,
                            "dataBinding": self._serialize_data_binding(
                                getattr(layer, "data_binding", None), owner=layer
                            ),
                            "latitudeField": getattr(
                                getattr(layer, "latitude_field", None), "name", None
                            ),
                            "longitudeField": getattr(
                                getattr(layer, "longitude_field", None), "name", None
                            ),
                            "labelField": getattr(
                                getattr(layer, "label_field", None), "name", None
                            ),
                            "weightField": getattr(
                                getattr(layer, "weight_field", None), "name", None
                            ),
                            "geojsonField": getattr(
                                getattr(layer, "geojson_field", None), "name", None
                            ),
                            "valueField": getattr(
                                getattr(layer, "value_field", None), "name", None
                            ),
                        }
                    )
                )
            node["layers"] = serialized_layers

        if isinstance(element, AgentComponent):
            node["agent-name"] = element.agent_name or ""
            node["agent-title"] = self._agent_title(element)
            node["agent_name"] = element.agent_name or ""
            node["agent_title"] = node["agent-title"]

        if isinstance(element, LoginComponent):
            node["login"] = {"title": SIGN_IN_TITLE if element.title is None else element.title,
                             "providers": element.providers, "password": element.password}

        # Clean up raw GrapesJS series from attributes for chart components
        # We use the processed series array instead of the raw JSON string
        if isinstance(element, _CHARTS):
            if "attributes" in node and isinstance(node["attributes"], dict) and "series" in node["attributes"]:
                node["attributes"] = {k: v for k, v in node["attributes"].items() if k != "series"}

        binding_data = self._serialize_data_binding(
            getattr(element, "data_binding", None),
            use_endpoint=isinstance(element, _ENDPOINT_READERS),
            owner=element,
        )
        if binding_data:
            node["data_binding"] = binding_data
            if isinstance(element, Table) and "context" in binding_data and "chart" in node \
                    and not self._can_add_related(element.data_binding, binding_data["context"]):
                node["chart"]["canCreate"] = False
                logger.warning("The table %r adds no records of %s: a new one could not be linked to the open %s "
                               "of its page.", element.name, binding_data["entity"],
                               element.data_binding.context_end.opposite_end().type.name)

        return self._remember_element(self._clean_dict(node), element)

    @staticmethod
    def _record_collection_options(element: Any) -> Dict[str, Any]:
        """What a table and a card list share: the first sort and the page a click on a record opens."""
        options: Dict[str, Any] = {}
        if element.sort_field is not None:
            options["sortField"] = element.sort_field.name
            options["sortDirection"] = element.sort_direction
        if element.row_screen is not None and element.row_screen.record_class is not None:
            options["rowScreenPath"] = element.row_screen.route_path
        return options

    def _record_detail_fields(self, details: RecordDetails, title_field: Optional[str]) -> List[Dict[str, Any]]:
        """The fields of a record as table-like columns. When none is chosen: its ``shown_attributes`` without the
        heading, and each single related record (the customer of an order; for a link the two it joins, first)."""
        fields = details.fields
        cls = details.data_binding.domain_concept if details.data_binding is not None else None
        if not fields and cls is not None:
            linked = cls.association.ends if isinstance(cls, AssociationClass) else ()
            single = [end for end in cls.all_association_ends() if end.multiplicity.max == 1]
            attributes = shown_attributes(sort_by_timestamp(cls.all_attributes()))
            fields = [*sort_by_timestamp(linked), *(attr for attr in attributes if attr.name != title_field),
                      *sort_by_timestamp(single)]
        columns = []
        for field in fields:
            if isinstance(field.type, Class):
                column = self._lookup_form_column(field, is_association_row=self._is_linked_end(details, field))
                column = {key: column[key] for key in ("column_type", "field", "label", "type", "lookup_field",
                                                       "lookup_type") if key in column}
                column["key_fields"] = self._row_key_fields(field.type)
                record_screen = next((screen for module in self._sorted_by_name(self.gui_model.modules)
                                      for screen in self._sorted_by_name(module.screens)
                                      if screen.record_class is field.type), None)
                if record_screen is not None:
                    column["screen_path"] = record_screen.route_path
                columns.append(column)
            else:
                type_name = "enum" if isinstance(field.type, Enumeration) else getattr(field.type, "name", "str")
                columns.append({"column_type": "field", "field": field.name, "type": type_name})
        return columns

    def _agent_title(self, chat: AgentComponent) -> str:
        """The title a chat shows: its own, else its agent's name when the app has other chats to tell it from."""
        title = chat.agent_title or DEFAULT_AGENT_TITLE
        if title != DEFAULT_AGENT_TITLE or not chat.agent_name:
            return title

        def chats(element) -> int:
            children = getattr(element, "view_elements", None) or []
            return isinstance(element, AgentComponent) + sum(chats(child) for child in children)

        total = sum(chats(screen) for module in self.gui_model.modules for screen in module.screens)
        return chat.agent_name if total > 1 else title

    def _remember_element(self, node: Dict[str, Any], element: ViewComponent) -> Dict[str, Any]:
        """Note which GUI element a serialized node came from, so that the page built from it can be traced.

        The node is kept alongside the element so that its ``id()`` stays its own.
        """
        self._node_elements[id(node)] = (node, element)
        return node

    def _element_of(self, node: Dict[str, Any]) -> Optional[ViewComponent]:
        """The GUI element ``node`` was serialized from (None for any other dict)."""
        entry = self._node_elements.get(id(node))
        return entry[1] if entry and entry[0] is node else None

    @cached_property
    def _deferred_ends(self) -> FrozenSet[Tuple[str, str, str]]:
        return get_deferred_ends(self.model)

    @cached_property
    def _demanded_ends(self) -> FrozenSet[Tuple[str, str, str]]:
        return get_demanded_ends(self.model)

    def _settable_ends(self, domain_concept: Class) -> List[Property]:
        """The association ends the create/edit dialog of a table of the class can set, oldest first."""
        return [end for end in settable_ends(domain_concept, self.model) if self._offers(domain_concept, end)]

    def _offers(self, domain_concept: Class, end: Property) -> bool:
        """Whether a form of the class asks for ``end`` by itself. Not when every record there already belongs to
        another one (the lines of an order, each of exactly one order): choosing it here would take it away from
        there. It is added with its own form, which names this record; only an end the API demands is still asked."""
        near = end.opposite_end()
        taken = end.multiplicity.max > 1 and near is not None and near.multiplicity.min == near.multiplicity.max == 1
        return not taken or is_linked_end(domain_concept, end) or end_key(end) in self._demanded_ends

    def _links_to_add(self, cls: Class, offered: Set[str]) -> List[Dict[str, str]]:
        """The mandatory ends a form of the class says are still to add, because it does not offer them itself."""
        return [{"field": end.name, "entity": end.type.name} for end in settable_ends(cls, self.model)
                if end.multiplicity.min > 0 and end.name not in offered]

    def _kept_by_updates(self, cls: Class) -> Set[str]:
        """The fields of a saved record that the backend's update leaves as they are, whatever it is sent: the
        key, a password and, for a link of an association class, the two records it joins."""
        kept = {self._identifier_name(owner, sort_by_timestamp(list(owner.all_attributes())))
                for owner in (cls, *cls.all_parents())}
        kept |= {attr.name for attr in cls.all_attributes() if is_password_field(attr.name, attr.type.name)}
        if isinstance(cls, AssociationClass):
            kept |= {end.name for end in cls.association.ends}
        return kept

    @staticmethod
    def _is_kind_of(cls: Optional[Class], parent: Class) -> bool:
        """Whether the records of ``cls`` are records of ``parent`` too."""
        return cls is not None and (cls is parent or parent in cls.all_parents())

    @staticmethod
    def _is_linked_end(element: Any, end: Property) -> bool:
        """Whether ``element`` shows the links of an association class and ``end`` one of the two records of
        each link (see ``is_linked_end``)."""
        return is_linked_end(getattr(element.data_binding, "domain_concept", None), end)

    def _method_route(self, class_name: str, method_name: str) -> Tuple[str, bool]:
        """The path the backend serves a method on, and whether that route is class-level."""
        entity = self._class_routes(class_name)
        for route in entity["methods"]:
            if route["op"] == method_name:
                return route["path"], route["class_level"]
        address = self._declared_address(class_name, method_name)
        if address:
            return address, True
        # A class outside the domain model has no route: addressed as an instance method
        lower = class_name.lower()
        return f"/{lower}/{{{lower}_id}}/methods/{method_name}/", False

    def _declared_address(self, class_name: str, method_name: str) -> Optional[str]:
        """The address of the class's list that the method declares (see ``list_queries.py``): its button saves it."""
        return next((route["path"] for route in self._class_routes(class_name).get("queries", ())
                     if route["op"] == method_name), None)

    def _class_routes(self, class_name: str) -> Dict[str, Any]:
        """The backend routes of a class grouped by kind; none for a class outside the domain model."""
        if not self._api_context:
            self._api_context = api_client_context(self.model)
        return self._api_context["api_routes"].get(class_name, {"methods": []})

    @staticmethod
    def _target_key(cls, attributes: List[Any]) -> Tuple[str, str]:
        """The name (see ``_identifier_name``) and type of the attribute identifying a record of ``cls``,
        whose ``attributes`` include the inherited ones; the surrogate ``id`` is an integer."""
        name = GuiSerializationMixin._identifier_name(cls, attributes)
        attribute = next((attr for attr in attributes if attr.name == name), None)
        return name, getattr(getattr(attribute, "type", None), "name", "int")

    def _lookup_form_column(self, end, lookup_field: Optional[str] = None,
                            is_association_row: bool = False) -> Dict[str, Any]:
        """The form column of an association end: a select of the related class's
        records, labelled by ``lookup_field`` (default: its display attribute)."""
        target = getattr(end, "type", None)
        target_attrs = []
        if target and hasattr(target, "all_attributes"):
            target_attrs = sort_by_timestamp(list(target.all_attributes()))
        lookup_field = lookup_field or self._select_display_field(target_attrs)
        # Option values, payload ids and edit prefill use the key, while
        # lookup_field stays the human-readable label source.
        target_field, target_type = self._target_key(target, target_attrs)

        max_mult = getattr(getattr(end, "multiplicity", None), "max", None)
        # One association-class row always selects exactly one entity
        # at each end, irrespective of the relationship multiplicity.
        is_list = not is_association_row and (
            max_mult == "*" or (isinstance(max_mult, int) and max_mult > 1)
        )

        column_dict = {
            "column_type": "lookup",
            "path": end.name,
            "field": end.name,
            "lookup_field": lookup_field,
            "lookup_type": self._path_type(target, lookup_field) or "str",
            "target_field": target_field,
            "target_type": target_type,
            "entity": getattr(target, "name", "") if target else "",
            "type": "list" if is_list else "str",
            "required": False,
        }
        if is_association_row:
            # Its role names several records ("participants"), but a link joins one of them
            others = [other for other in end.owner.ends if other is not end and other.type is target]
            column_dict["label"] = end.name if others else target.name

        multiplicity = getattr(end, "multiplicity", None)
        if is_association_row or multiplicity and getattr(multiplicity, "min", 0) > 0:
            if not is_association_row and end_key(end) in self._deferred_ends:
                # A record can be saved without it: the link is set once both records exist
                column_dict["deferred"] = True
            else:
                column_dict["required"] = True

        # List ends whose association is materialized by an association class
        # carry the association class attributes so the create/edit form can
        # collect them per selected target.
        if is_list:
            association_class_meta = self._association_class_metadata(end)
            if association_class_meta:
                column_dict["association_class"] = association_class_meta

        return column_dict

    def _serialize_form(self, form: Form, node: Dict[str, Any], attributes: Optional[Dict[str, Any]]) -> None:
        """Add to ``node`` what a form asks for (``inputs``), how it shows it (``children``: its content with
        the inputs, their labels and the submit button as nodes of their own) and what it does."""
        fields = form_inputs(form)
        inputs = {field: self._form_input(form, field) for field in fields}
        automatic = self._required_attribute_inputs(form, list(inputs.values()))
        automatic += self._required_end_inputs(form, [*inputs.values(), *automatic])
        submit = submit_button(form)

        parts: Dict[Any, Dict[str, Any]] = {field: {"type": "form-field", "field": data} for field, data in inputs.items()}
        if submit is not None:
            submit_id = (submit.custom_attributes or {}).get("id")
            if submit_id:
                self._register_component_style(submit_id, submit.styling, None)
            node["submit_id"] = submit_id
            parts[submit] = {"type": "form-submit"}
        top_level = sorted(form.view_elements, key=lambda e: (*display_order_key(e), e.name))
        for label, field in field_labels(form.view_elements):
            if field not in inputs or (label.content or "").strip() != inputs[field]["label"]:
                continue
            look = {"label_id": (label.custom_attributes or {}).get("id"), "label_class": label.css_classes}
            if look["label_id"]:
                self._register_component_style(look["label_id"], label.styling, None)
            inputs[field].update(look)
            position = top_level.index(label) if label in top_level else None
            if position is not None and top_level[position + 1:position + 2] == [field]:
                parts[label] = {"type": "form-nothing"}  # Drawn with its input
            else:
                parts[label] = {"type": "form-label", "field": inputs[field]}
                parts[field]["own_label"] = False
        for element in elements_in_order(form.view_elements):
            # A label around its input is drawn as the label of the input
            if isinstance(element, ViewContainer) and _is_label_around(element):
                field = next((e for e in elements_in_order(element.view_elements) if e in inputs), None)
                if field is not None:
                    parts[element] = {**parts[field], "boxed": True}
        for element in top_level:
            if element in parts and parts[element]["type"] == "form-field":
                parts[element]["boxed"] = True

        outer_parts, self._form_parts = self._form_parts, parts
        placed = set(elements_in_order(form.view_elements))
        children = [self._serialize_component(element) for element in top_level]
        self._form_parts = outer_parts
        extra = [{"type": "form-field", "field": data, "boxed": True}
                 for data in [*(inputs[f] for f in fields if f not in placed), *automatic]]
        if not _insert_before_submit(children, extra):
            children.extend(extra)

        node["inputs"] = [*inputs.values(), *automatic]
        node["children"] = [child for child in children if child["type"] != "form-nothing"]
        node["has_buttons"] = any(isinstance(element, Button) for element in placed)
        node["submit_label"] = form.submit_label or "Submit"
        node["submit_class"] = (attributes or {}).get("data-submit-class")
        domain_class = getattr(form.data_binding, "domain_concept", None)
        offered = {field.get("field") for field in node["inputs"]}
        if domain_class is not None:
            node["links_to_add"] = self._links_to_add(domain_class, offered) or None
        if form.mode != "create":
            node["mode"] = form.mode
            if domain_class is not None:
                node["kept"] = self._kept_values(domain_class, offered)
                node["open_as"] = self._open_record_as(domain_class)
        node.update(self._success_page(form))
        node["success_message"] = form.success_message

    def _open_record_as(self, cls: Class) -> Optional[Dict[str, Any]]:
        """How the API addresses the record of the page as one of ``cls``, a parent of its class: a subclass can have a
        key of its own. None when the page shows a record of ``cls`` itself, or of a class that is no ``cls``."""
        shown = self._current_screen.record_class
        if shown is cls or not self._is_kind_of(shown, cls):
            return None
        type_field = self._type_field(cls)
        return self._clean_dict({"cls": shown.name, "keyFields": self._row_key_fields(cls),
                                 "query": f"?{urlencode({type_field: shown.name.lower()})}" if type_field else None})

    def _success_page(self, form: Form) -> Dict[str, Any]:
        """The page a form opens after saving and, for a record page, the record it opens there: the one just saved
        or the one that is open already. Nothing for a page of any other record: the message is shown."""
        screen, cls = form.success_screen, getattr(form.data_binding, "domain_concept", None)
        if screen is None:
            return {}
        if screen.record_class is None:
            return {"success_path": screen.route_path}
        if screen.record_class is cls and form.mode == "create":
            return {"success_path": screen.route_path, "success_record": "saved",
                    "success_key_fields": self._row_key_fields(cls)}
        if screen.record_class is self._current_screen.record_class:
            return {"success_path": screen.route_path, "success_record": "open"}
        logger.warning("The form %r opens the page %r after saving, which shows one %s, but the form saves none: "
                       "the app stays on the page and says that it was saved.",
                       form.name, screen.description or screen.name, screen.record_class.name)
        return {}

    def _form_input(self, form: Optional[Form], input_field: InputField) -> Dict[str, Any]:
        """One input: its control, what it is called and what it saves in its form, if it is in one."""
        binding = self._form_input_binding(form, input_field)
        custom = input_field.custom_attributes or {}
        # A plain <input placeholder="..."> keeps it as an attribute
        placeholder = input_field.placeholder or custom.get("placeholder")
        attribute_label = binding.pop("label", None)
        is_block = _is_input_block(input_field)
        dom_id = custom.get("id")
        if dom_id:
            self._register_component_style(dom_id, input_field.styling, None)
        rules = _validation_rules(input_field.validationRules)
        attribute_range = binding.pop("range", {})
        low, high = attribute_range.get("minValue"), attribute_range.get("maxValue")
        min_value, max_value = input_field.min_value, input_field.max_value
        if input_field.field_type == InputFieldType.Rating:
            max_value = max_value if max_value is not None else high
        else:
            # The class decides which values can be saved; the field may narrow them
            min_value = max((v for v in (min_value, low) if v is not None), default=None)
            max_value = min((v for v in (max_value, high) if v is not None), default=None)
        step = input_field.step
        decimal_step = binding.pop("decimal_step", None)
        if binding.get("field_type") in _FRACTIONAL_TYPES and _has_no_step(input_field):
            step = decimal_step or "any"  # Without it a browser refuses 2.5
            if decimal_step and input_field.field_type == InputFieldType.Slider:
                step = float(decimal_step)  # SliderInput takes a number
        default_value = input_field.default_value
        # The editor stores "not ticked" for a box that nobody set: the class says what that one starts from
        unset = default_value == "False" and input_field.field_type in (InputFieldType.Checkbox, InputFieldType.Toggle)
        if default_value is None or unset and "default" in binding:
            default_value = binding.pop("default", None)
        options = [{"value": o.value, "label": o.label} for o in input_field.options]
        if not options and is_block and "field" not in binding and input_field.field_type in _CHOICE_TYPES:
            options = [{"value": name, "label": name} for name in ("Option 1", "Option 2")]  # As on the canvas
        return self._clean_dict({
            "id": input_field.name,
            **{key: value for key, value in binding.items() if key != "default"},
            "dom_id": dom_id,
            "is_block": is_block or None,
            "class_list": input_field.css_classes,
            "label": input_field.label or (placeholder if not is_block else None) or attribute_label
            or _READABLE_TYPES.get(input_field.field_type, self._enum_value(input_field.field_type)),
            # A plain input without a <label> shows none in the design either
            "hidden_label": (not input_field.label and not is_block and bool(placeholder)) or None,
            "type": self._enum_value(input_field.field_type),
            "placeholder": placeholder,
            # A link that can wait is not demanded, whatever the design says
            "required": (input_field.required or binding.get("required"))
            if not (binding.get("fixed") or binding.get("later")) else None,
            "default_value": default_value,
            "options": options,
            "min_value": min_value,
            "max_value": max_value,
            "step": step,
            "multiple": input_field.multiple or None,
            "rows": input_field.rows,
            "accept": input_field.accept,
            "max_length": rules.get("maxlength"),
            "min_length": rules.get("minlength"),
            "pattern": rules.get("pattern"),
        })

    def _form_input_binding(self, form: Optional[Form], input_field: InputField) -> Dict[str, Any]:
        """The attribute a bound form's input posts (``field``) and what the class says about its value;
        for an association end, the related records it selects (``lookup``)."""
        if form is None or form.data_binding is None:
            return {}
        attribute = getattr(getattr(input_field, "data_binding", None), "data_field", None)
        if attribute is None or _not_a_field(attribute):
            return {}
        fixed = (form.mode == "edit"
                 and attribute.name in self._kept_by_updates(form.data_binding.domain_concept)) or None
        if fixed:
            logger.warning("Field %r of the form %r shows %s without letting it be changed: a saved record keeps it.",
                           input_field.name, form.name, attribute.name)
        if isinstance(attribute.owner, Association):
            column = self._lookup_form_column(
                attribute, is_association_row=self._is_linked_end(form, attribute))
            return {**self._form_lookup_binding(column, attribute), "required": column["required"] or None, "fixed": fixed}
        attr_type = getattr(attribute, "type", None)
        type_name = "enum" if isinstance(attr_type, Enumeration) else getattr(attr_type, "name", "str")
        is_bool = type_name in ("bool", "boolean")
        many = None
        several = input_field.field_type in _MULTIPLE_CHOICE or input_field.multiple  # Several files
        if is_many_valued(attribute):
            many = "list"
        elif several and type_name == "str":
            many = "text"
        elif several:
            logger.warning("Field %r of the form %r offers several choices, but %s.%s holds one value: "
                           "only one is saved", input_field.name, form.name, attribute.owner.name, attribute.name)
        return self._clean_dict({
            "field": attribute.name,
            "fixed": fixed,
            "field_type": type_name,
            "label": readable_name(attribute.name),
            # A box that is not ticked is a value: "no"
            "required": (needs_a_value(attribute) and not is_bool) or None,
            "nullable": attribute.is_optional or None,
            "many": many,
            # A step of the design counts from its own minimum
            "range": _value_range_keys(attribute, typed=_has_no_step(input_field) and input_field.field_type in (
                InputFieldType.Number, InputFieldType.Spinner)),
            "decimal_step": _decimal_step(attribute),
            "default": _default_of(attribute),
        })

    @staticmethod
    def _form_lookup_binding(column: Dict[str, Any], end: Property) -> Dict[str, Any]:
        """A lookup form column as a bound form posts it: the key of the chosen record, or the keys of all."""
        to_own_class = len({other.type for other in end.owner.ends}) == 1
        return {
            "field": column["path"],
            "field_type": column["target_type"],
            "label": readable_name(column.get("label") or column["path"]),
            "nullable": not column["required"] or None,
            # A mandatory link that can wait (get_deferred_ends), and what to call the record it leads to. Not by its
            # class where that is the class of the form: "Category saved. Still to add: parent."
            "later": readable_name(end.name if to_own_class else column["entity"]).lower() if column.get("deferred") else None,
            "many": "list" if column["type"] == "list" else None,
            "lookup": {
                "entity": column["entity"],
                "lookupField": column["lookup_field"],
                "lookupType": column["lookup_type"],
                "targetField": column["target_field"],
                "targetType": column["target_type"],
            },
        }

    def _required_attribute_inputs(self, form: Form, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """An input for each attribute a new record is refused without and that no input of the bound form
        supplies: without it every submit fails on a field the form does not show."""
        domain_class = getattr(form.data_binding, "domain_concept", None)
        if domain_class is None or form.mode == "edit":
            return []  # An update sends the stored values back
        supplied = {field.get("field") for field in inputs}
        taken = {field.get("id") for field in inputs}
        added = []
        for attribute in sort_by_timestamp(list(domain_class.all_attributes())):
            if attribute.name in supplied or not needs_a_value(attribute):
                continue
            name = attribute.name if attribute.name not in taken else f"{attribute.name}_value"
            control = InputField(name=name, description="", field_type=control_for(attribute))
            if isinstance(attribute.type, Enumeration):
                control.options = [SelectOption(value=value, label=value) for value in _enum_options(attribute.type)]
            control.data_binding = DataBinding(domain_concept=domain_class, data_field=attribute, name=f"{name}_binding")
            logger.warning("The form %r has no field for %s.%s, which a new record needs: the app adds one.",
                           form.name, domain_class.name, attribute.name)
            added.append(self._form_input(form, control))
        return added

    def _required_end_inputs(self, form: Form, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """A choice of records for each end a new record needs (an order's customer, a book's authors)
        that no input of the bound form supplies: without it every submit is refused."""
        domain_class = getattr(form.data_binding, "domain_concept", None)
        if domain_class is None or form.mode == "edit":
            return []  # The open record has its related records already
        supplied = {field.get("field") for field in inputs}
        taken = {field.get("id") for field in inputs}
        selects = []
        for end in form_ends(domain_class, self.model):
            column = self._lookup_form_column(end, is_association_row=is_linked_end(domain_class, end))
            if not (column["required"] or column.get("deferred")) or end.name in supplied \
                    or not self._offers(domain_class, end):
                continue
            selects.append({
                "id": end.name if end.name not in taken else f"{end.name}_ref",
                **self._form_lookup_binding(column, end),
                "type": "Dropdown",
                "required": column["required"] or None,
            })
        return selects

    def _kept_values(self, domain_class: Class, changed: Set[str]) -> List[Dict[str, Any]]:
        """What the backend needs of a record besides the ``changed`` fields: an update replaces the
        attributes and the to-one relations, so the others are sent back."""
        kept = [
            {"field": attribute.name}
            for attribute in sort_by_timestamp(list(domain_class.all_attributes()))
            if attribute.name not in changed and not _not_a_field(attribute)
        ]
        for end in self._settable_ends(domain_class):
            column = self._lookup_form_column(end, is_association_row=is_linked_end(domain_class, end))
            many = column["type"] == "list"
            if end.name in changed or (many and not column["required"]):
                continue  # A list left out stays as it is
            kept.append(self._clean_dict({
                "field": end.name,
                "target": column["target_field"],
                "many": many or None,
                "links": [f["name"] for f in column["association_class"]["fields"]]
                if "association_class" in column else None,
            }))
        return kept

    def _crud_button_target(self, button: Button) -> Optional[Dict[str, Any]]:
        """The table a create/update/delete button acts through.

        The button's ``instance_source`` names it; otherwise it is the table
        bound to the button's entity on the same screen, else on another
        screen (create only: the app navigates there and opens its dialog).
        A delete button without a table, on the page of one record of its
        entity, acts on that record (``onOpenRecord``); ``targetPath`` is then
        the page with a table of the entity, if there is one.
        """
        action = self._enum_value(getattr(button, "actionType", None))
        if action not in ("create", "update", "delete"):
            return None
        entity = getattr(button, "entity_class", None) or next(
            (
                act.target_class
                for event in (getattr(button, "events", None) or [])
                for act in event.actions
                if isinstance(act, (Create, Update, Delete)) and getattr(act, "target_class", None)
            ),
            None,
        )
        tables = self._tables_by_screen()
        current = getattr(self, "_current_screen", None)
        source = getattr(button, "instance_source", None)
        table_id = source if isinstance(source, str) and source else None
        table_screen = current
        elsewhere = []
        if isinstance(source, Table):
            table_id = source.component_id or source.name
            table_screen = next((scr for scr, table in tables if table is source), current)
            if entity is None:
                entity = getattr(getattr(source, "data_binding", None), "domain_concept", None)
        if table_id is None and entity is not None:
            bound = [
                (scr, table) for scr, table in tables
                if getattr(getattr(table, "data_binding", None), "domain_concept", None) is entity
            ]
            here = [(scr, table) for scr, table in bound if scr is current]
            # A record page opens only for a record, so its related tables are not a place to go to
            elsewhere = [(scr, table) for scr, table in bound if getattr(scr, "record_class", None) is None]
            candidates = here or (elsewhere if action == "create" else [])
            if candidates:
                table_screen, table = candidates[0]
                table_id = table.component_id or table.name
        confirm_message = (button.confirmation_message or "Are you sure?") \
            if getattr(button, "confirmation_required", False) else None
        if not table_id:
            # Without a table of the class, a delete on the page of one record works on that record
            if action == "delete" and entity is not None \
                    and self._is_kind_of(getattr(current, "record_class", None), entity):
                list_path = next((scr.route_path or page_route(scr.name) for scr, _ in elsewhere), None)
                return self._clean_dict({"action": action, "onOpenRecord": True, "entity": entity.name,
                                         "targetPath": list_path, "confirmMessage": confirm_message})
            return None
        target_path = None
        if table_screen is not None and table_screen is not current:
            if table_screen.record_class is not None:
                return None  # Its table is shown for a record only
            target_path = table_screen.route_path or page_route(table_screen.name)
        return self._clean_dict(
            {
                "action": action,
                "tableId": table_id,
                "entity": getattr(entity, "name", None),
                "targetPath": target_path,
                "confirmMessage": confirm_message,
            }
        )

    def _tables_by_screen(self) -> List[Tuple[Any, Table]]:
        """(screen, table) for every table of the GUI model, in page order."""
        return [(screen, table) for module in self._sorted_by_name(self.gui_model.modules)
                for screen in self._sorted_by_name(module.screens) for table in self._elements_of(screen, Table)]

    def _screen_to_add_on(self, class_name: Optional[str]) -> Tuple[Optional[Any], Optional[Class]]:
        """The first other screen with a table that adds records of the class called ``class_name``, and that class;
        else one that adds those of a subclass: an abstract class has no records of its own, and a record of a
        subclass is one of its records. A record page is open for one record only."""
        lists = [(screen, table.data_binding.domain_concept) for screen, table in self._tables_by_screen()
                 if class_name and screen is not self._current_screen and screen.record_class is None
                 and table.action_buttons and table.data_binding is not None
                 and isinstance(table.data_binding.domain_concept, Class)
                 and not table.data_binding.domain_concept.is_abstract]
        return next((found for found in lists if found[1].name == class_name),
                    next((found for found in lists if class_name in {parent.name for parent in found[1].all_parents()}),
                         (None, None)))

    def _class_of_table(self, source: Any) -> Optional[Class]:
        """The class a table shows, found by the table itself or its id."""
        table = next((table for _, table in self._tables_by_screen()
                      if source and source in (table, table.component_id, table.name)), None)
        return table.data_binding.domain_concept if table is not None and table.data_binding is not None else None

    def _elements_of(self, container: Any, kind: type) -> List[Any]:
        """The elements of a kind in a screen or container, in page order."""
        found: List[Any] = []
        for element in sorted(container.view_elements or [],
                              key=lambda e: (*display_order_key(e), e.name)):
            if isinstance(element, kind):
                found.append(element)
            if isinstance(element, ViewContainer):
                found.extend(self._elements_of(element, kind))
        return found

    def _has_button_for_selected_row(self, table: Table) -> bool:
        """Whether a button of the current screen acts on the row that is selected in the table."""
        for button in self._elements_of(self._current_screen, Button):
            crud = self._crud_button_target(button)
            if crud:
                if crud["action"] != "create" and crud.get("tableId") in (table.component_id, table.name):
                    return True
            elif button.method_btn and button.instance_source and button.instance_source in (table, table.component_id):
                _, class_level = self._method_route(button.method_btn.owner.name, button.method_btn.name.split("(")[0])
                if not class_level:
                    return True
        return False

    def _serialize_events(self, element: Button) -> Optional[List[Dict[str, Any]]]:
        events = getattr(element, "events", None)
        if not events:
            return None

        serialized: List[Dict[str, Any]] = []
        for event in self._sorted_by_name(events):
            actions = [
                action_data
                for action in self._sorted_by_name(event.actions)
                if (action_data := self._serialize_action(action))
            ]
            event_dict = self._clean_dict(
                {
                    "name": event.name,
                    "type": self._enum_value(getattr(event, "event_type", None)),
                    "actions": actions,
                }
            )
            if event_dict.get("actions"):
                serialized.append(event_dict)
        return serialized or None

    def _serialize_action(self, action) -> Optional[Dict[str, Any]]:
        if action is None:
            return None

        data: Dict[str, Any] = {
            "name": getattr(action, "name", None),
            "kind": action.__class__.__name__,
            "description": getattr(action, "description", None),
        }

        if isinstance(action, Transition):
            target_screen = getattr(action, "target_screen", None)
            data["target_screen"] = getattr(target_screen, "name", None)
            data["target_screen_id"] = getattr(action, "_target_screen_id", None)
            data["target_screen_path"] = getattr(target_screen, "route_path", None)

        if isinstance(action, (Create, Read, Update, Delete)):
            data["target_class"] = getattr(getattr(action, "target_class", None), "name", None)

        parameters = getattr(action, "parameters", None)
        if parameters:
            params_serialized = []
            for param in sorted(parameters, key=lambda p: getattr(p, "name", "")):
                params_serialized.append(
                    self._clean_dict(
                        {
                            "name": getattr(param, "name", None),
                            "type": getattr(param, "param_type", None),
                            "required": getattr(param, "required", None),
                            "value": getattr(param, "value", None),
                        }
                    )
                )
            if params_serialized:
                data["parameters"] = params_serialized

        return self._clean_dict(data)

    def _serialize_data_binding(self, binding: Optional[DataBinding], use_endpoint: bool = False,
                                owner: Any = None) -> Optional[Dict[str, Any]]:
        """The binding as the runtime blocks read it.

        ``endpoint`` is the binding's own ``endpoint`` when ``use_endpoint`` (a chart
        or metric card), flagged ``custom_endpoint`` so the runtime fetches it as
        written; else the domain concept's CRUD list (``/<class>/``). ``owner`` (the
        component) names it in the warning when an endpoint is ignored.
        """
        if not binding:
            return None

        domain = getattr(binding, "domain_concept", None)
        label_field = getattr(binding, "label_field", None)
        data_field = getattr(binding, "data_field", None)
        data_filter = getattr(binding, "data_filter", None)
        label_field_path = getattr(binding, "label_field_path", None)
        data_field_path = getattr(binding, "data_field_path", None)

        endpoint = None
        custom_endpoint = binding.endpoint
        if custom_endpoint and use_endpoint:
            endpoint = custom_endpoint
        else:
            if custom_endpoint:
                logger.warning(
                    "DataBinding.endpoint %r ignored on %s %r: only charts and metric cards read from an "
                    "endpoint; it keeps the CRUD list of its class.",
                    custom_endpoint, type(owner).__name__, getattr(owner, "name", None),
                )
            if domain and getattr(domain, "name", None):
                endpoint = f"/{domain.name.lower()}/"

        # Use path for nested fields, otherwise use field attribute name
        label_field_value = label_field_path if label_field_path else (getattr(label_field, "name", None) if label_field else None)
        data_field_value = data_field_path if data_field_path else (getattr(data_field, "name", None) if data_field else None)

        return self._clean_dict(
            {
                "entity": getattr(domain, "name", None),
                "endpoint": endpoint,
                "custom_endpoint": bool(custom_endpoint and use_endpoint) or None,
                "row_key_fields": self._row_key_fields(domain),
                "row_type_field": self._type_field(domain),
                "label_field": label_field_value,
                "data_field": data_field_value,
                "filter": str(data_filter) if data_filter else None,
                "filter_expression": binding.filter_expression or None,
                "context_end": binding.context_end.name if binding.context_end is not None else None,
                "context": self._record_context(binding),
                "aggregation": self._enum_value(getattr(binding, "aggregation", None)),
                "label_type": self._path_type(domain, label_field_value),
                "group_by": self._date_period(binding, label_field_value),
                "search_fields": self._search_fields(binding) if use_endpoint else None,
            }
        )

    @staticmethod
    def _search_fields(binding: DataBinding) -> Optional[Dict[str, str]]:
        """The attributes, with their types, by which the backend's search route can filter a chart or metric card."""
        if binding.domain_concept is None or binding.endpoint or not (binding.filter_expression or binding.data_filter):
            return None
        return {attribute.name: attribute.type.name
                for attribute in sort_by_timestamp(searchable_attributes(binding.domain_concept))
                if not is_many_valued(attribute)} or None

    @staticmethod
    def _field_type(attribute: Property) -> str:
        """The type of an attribute as the runtime formats its values."""
        return "enum" if isinstance(attribute.type, Enumeration) else getattr(attribute.type, "name", "str")

    def _record_context(self, binding: DataBinding) -> Optional[Dict[str, Any]]:
        """How the runtime finds the records at the ``context_end`` of the record a page shows.

        ``list`` and ``remove`` are the backend's routes for the end (a to-many end; ``remove`` only for a
        many-to-many one); ``end`` is the end that leads from such a record back to the open one, whose key
        attribute is ``key``. The links of an association class have no such route, and lead to both records.
        """
        end, shown = binding.context_end, binding.domain_concept
        if end is None:
            return None
        back = end.opposite_end()
        # One field also for a link of an association class, which its own page addresses by two
        key = self._target_key(back.type, sort_by_timestamp(list(back.type.all_attributes())))[0]
        if isinstance(shown, AssociationClass) and end in shown.association.ends:
            return {"end": back.name, "key": key}
        routes = self._class_routes(back.type.name).get("relations", {}).get(end.name, {})
        if not routes and not back.is_navigable:
            logger.warning("The records of %s cannot be listed by their %s: the association %r is navigable in no "
                           "way the backend serves; the component stays empty.",
                           end.type.name, back.type.name, getattr(end.owner, "name", None))
        return self._clean_dict(
            {
                **({} if back in self._settable_ends(shown) else self._link_after_adding(end, shown, routes)),
                "list": routes.get("list", {}).get("path"),
                # The path up to the related record's own key
                "remove": routes["list"]["path"] if "remove" in routes else None,
                "end": back.name if back.is_navigable or end_key(back) in self._demanded_ends else None,
                # The open record has at most one of them: a table offers no second one
                "single": end.multiplicity.max == 1 or None,
                "key": key,
            }
        )

    def _link_after_adding(self, end: Property, shown: Class, routes: Dict[str, Any]) -> Dict[str, Any]:
        """How a new record of ``shown`` gets to the ``end`` of the open record when it cannot name that record
        itself (a one-way association): by the route that adds a link (``add``), else by an update of the open
        record (``owner``). Empty when neither can, and when the table could not show the new record."""
        added_key = self._target_key(shown, sort_by_timestamp(list(shown.all_attributes())))[0]
        if "add" in routes:
            link = self._association_class_metadata(end)
            if link and any(field["required"] for field in link["fields"]):
                return {}  # The dialog does not ask for them
            return {"add": routes["list"]["path"], "added_key": added_key}
        owner = end.opposite_end().type
        shows_it = routes or end.opposite_end().is_navigable
        if not shows_it or end not in self._settable_ends(owner) \
                or "update" not in self._class_routes(owner.name).get("crud", {}):
            return {}
        return {"added_key": added_key, "owner": {
            "endpoint": f"/{owner.name.lower()}/", "field": end.name, "many": end.multiplicity.max > 1,
            "kept": self._kept_values(owner, {end.name})}}

    def _can_add_related(self, binding: DataBinding, context: Dict[str, Any]) -> bool:
        """Whether a new record in a table of a record page can be linked to the open record."""
        return "add" in context or "owner" in context \
            or binding.context_end.opposite_end() in self._settable_ends(binding.domain_concept)

    def _type_field(self, domain) -> Optional[str]:
        """The field that names the subclass of each record of an abstract class whose subclasses number their
        records themselves; the routes by id take it as a query parameter. None for any other class."""
        routes = self._class_routes(domain.name).get("crud", {}) if domain is not None else {}
        return next((parameter["name"] for route in routes.values() for parameter in route["query"]
                     if parameter.get("match") == "class"), None)

    @staticmethod
    def _row_key_fields(domain) -> Optional[List[str]]:
        """The row fields that address one entity in the generated REST API.

        An association class is keyed by the foreign keys of its two ends
        (``/<class>/{<end>_id}/{<end>_id}/``, ends in name order — the same
        order the backend generator uses); any other class by its declared
        ``is_id`` attribute, falling back to the surrogate ``id``.
        """
        if domain is None:
            return None
        if isinstance(domain, AssociationClass):
            ends = sorted(domain.association.ends, key=lambda end: end.name)
            return [f"{end.name}_id" for end in ends]
        attributes = list(domain.all_attributes()) if hasattr(domain, "all_attributes") else list(
            getattr(domain, "attributes", None) or []
        )
        return [GuiSerializationMixin._identifier_name(domain, sort_by_timestamp(attributes))]

    @staticmethod
    def _identifier_name(cls, attributes: list) -> str:
        """The name of the first ``is_id`` attribute of ``attributes`` (those of ``cls``, inherited ones
        included), else the surrogate ``id``. An alternate key counts only when the API addresses ``cls`` by it."""
        return next((attr.name for attr in attributes if getattr(attr, "is_id", False)
                     and (not is_alternate_key(attr) or key_attribute(cls) is attr)), "id")

    def _date_period(self, binding: DataBinding, label: Optional[str]) -> Optional[str]:
        """The period the labels of a chart are put together by; None, with a warning, when they are no dates."""
        label_type = self._path_type(binding.domain_concept, label)
        if binding.group_by is None or label_type in (None, "date", "datetime"):
            return binding.group_by
        logger.warning("The labels of a chart of %s are not put together per %s: %s is no date (%s).",
                       getattr(binding.domain_concept, "name", None), binding.group_by, label, label_type)
        return None

    @classmethod
    def _path_type(cls, domain, path: Optional[str]) -> Optional[str]:
        """The type of the attribute ``path`` leads to from a class (``customer.birth_date``), as
        :meth:`_field_type` names it; None when it names no attribute."""
        *roles, name = (path or "").split(".")
        for role in roles:
            end = next((end for end in domain.all_association_ends() if end.name == role), None) if domain else None
            domain = end.type if end is not None else None
        attribute = next((attr for attr in domain.all_attributes() if attr.name == name), None) if domain else None
        return cls._field_type(attribute) if attribute is not None else None

    def _serialize_chart_series(self, series_list) -> Optional[List[Dict[str, Any]]]:
        """Serialize chart series with their data bindings."""
        if not series_list:
            return None

        serialized = []
        # The runtime keeps the values of a series under its name, beside the label under "name".
        used_names = {"name"}

        for series in series_list:
            binding = getattr(series, "data_binding", None)
            styling = getattr(series, "styling", None)

            # Extract color from styling; without one the theme decides
            # Check multiple color properties in order of preference
            color = None
            if styling:
                color_obj = getattr(styling, "color", None)
                if color_obj:
                    # Try primary_color first (set by chart parser), then line_color, bar_color, background_color
                    color = (getattr(color_obj, "primary_color", None) or
                             getattr(color_obj, "line_color", None) or
                             getattr(color_obj, "bar_color", None) or
                             getattr(color_obj, "background_color", None))

            name, repeat = series.name, 2
            while name in used_names:
                name, repeat = f"{series.name}_{repeat}", repeat + 1
            used_names.add(name)
            palette = getattr(getattr(styling, "color", None), "color_palette", None)
            palette = palette.split(",") if palette and palette != "default" else None
            series_data: Dict[str, Any] = {
                "name": name,
                "label": series.label or series.name,
                "color": color,
                "palette": palette,
            }

            # Add data binding info if available
            if binding:
                domain = getattr(binding, "domain_concept", None)
                label_field = getattr(binding, "label_field", None)
                data_field = getattr(binding, "data_field", None)
                filter_expression = getattr(binding, "filter_expression", None)

                if domain:
                    series_data["dataSource"] = domain.name.lower()
                    series_data["endpoint"] = f"/{domain.name.lower()}/"
                if binding.endpoint:
                    series_data["endpoint"] = binding.endpoint
                    series_data["customEndpoint"] = True

                # Use label_field_path for nested fields, otherwise use label_field attribute
                label_field_path = getattr(binding, "label_field_path", None)
                if label_field_path:
                    series_data["labelField"] = label_field_path
                elif label_field:
                    series_data["labelField"] = getattr(label_field, "name", None)

                # Use data_field_path for nested fields, otherwise use data_field attribute
                data_field_path = getattr(binding, "data_field_path", None)
                if data_field_path:
                    series_data["dataField"] = data_field_path
                elif data_field:
                    series_data["dataField"] = getattr(data_field, "name", None)

                series_data["labelType"] = self._path_type(domain, series_data.get("labelField"))
                series_data["groupBy"] = self._date_period(binding, series_data.get("labelField"))

                if filter_expression:
                    series_data["filter"] = str(filter_expression)
                    series_data["searchFields"] = self._search_fields(binding)

                aggregation = self._enum_value(getattr(binding, "aggregation", None))
                if aggregation:
                    series_data["aggregation"] = aggregation

                if binding.context_end is not None:
                    series_data["context"] = self._record_context(binding)
                    series_data["rowKeyFields"] = self._row_key_fields(domain)

            serialized.append(self._clean_dict(series_data))

        return serialized if serialized else None

    # --------------------------------------------------------------------- #
    # Styling helpers
    # --------------------------------------------------------------------- #
    def _register_component_style(self, selector_id: str, styling, layout=None,
                                  element: Optional[ViewComponent] = None):
        style = self._style_from_styling(styling, layout)
        if element is not None:
            style = follow_dark_setting_inline(element, style)
        if style:
            self._add_style_entry((f"#{selector_id}",), style)

    def _style_from_styling(self, styling, layout=None) -> Dict[str, Any]:
        if not styling:
            return {}

        style: Dict[str, Any] = {}
        size = getattr(styling, "size", None)
        position = getattr(styling, "position", None)
        color = getattr(styling, "color", None)

        if size:
            style.update(self._extract_size_style(size))
        if position:
            style.update(self._extract_position_style(position))
        if color:
            style.update(self._extract_color_style(color))

        if layout is None and hasattr(styling, "layout"):
            layout = styling.layout
        if layout:
            layout_style = self._extract_layout_style(layout)
            if "display" in style:
                # The element's own display is stronger than the one its layout stands for
                layout_style.pop("display", None)
            style.update(layout_style)
        for name, value in styling.other_css.items():
            style[name if name.startswith("--") else self._to_camel_case(name)] = value

        return self._filter_style(style)

    def _extract_size_style(self, size) -> Dict[str, Any]:
        style: Dict[str, Any] = {}
        if getattr(size, "width", None):
            style["width"] = size.width
        if getattr(size, "height", None):
            style["height"] = size.height
        if getattr(size, "padding", None):
            style["padding"] = size.padding
        if getattr(size, "margin", None):
            style["margin"] = size.margin
        if getattr(size, "font_size", None):
            style["fontSize"] = size.font_size
        if getattr(size, "line_height", None):
            style["lineHeight"] = size.line_height
        if getattr(size, "icon_size", None) and "fontSize" not in style:
            style["fontSize"] = size.icon_size
        # Typography
        if getattr(size, "font_weight", None):
            style["fontWeight"] = size.font_weight
        if getattr(size, "font_family", None):
            style["fontFamily"] = size.font_family
        if getattr(size, "font_style", None):
            style["fontStyle"] = size.font_style
        if getattr(size, "text_decoration", None):
            style["textDecoration"] = size.text_decoration
        if getattr(size, "text_transform", None):
            style["textTransform"] = size.text_transform
        if getattr(size, "letter_spacing", None):
            style["letterSpacing"] = size.letter_spacing
        if getattr(size, "word_spacing", None):
            style["wordSpacing"] = size.word_spacing
        if getattr(size, "white_space", None):
            style["whiteSpace"] = size.white_space
        if getattr(size, "word_break", None):
            style["wordBreak"] = size.word_break
        # Min/max dimensions
        if getattr(size, "min_width", None):
            style["minWidth"] = size.min_width
        if getattr(size, "max_width", None):
            style["maxWidth"] = size.max_width
        if getattr(size, "min_height", None):
            style["minHeight"] = size.min_height
        if getattr(size, "max_height", None):
            style["maxHeight"] = size.max_height
        # Per-side padding/margin
        if getattr(size, "padding_top", None):
            style["paddingTop"] = size.padding_top
        if getattr(size, "padding_right", None):
            style["paddingRight"] = size.padding_right
        if getattr(size, "padding_bottom", None):
            style["paddingBottom"] = size.padding_bottom
        if getattr(size, "padding_left", None):
            style["paddingLeft"] = size.padding_left
        if getattr(size, "margin_top", None):
            style["marginTop"] = size.margin_top
        if getattr(size, "margin_right", None):
            style["marginRight"] = size.margin_right
        if getattr(size, "margin_bottom", None):
            style["marginBottom"] = size.margin_bottom
        if getattr(size, "margin_left", None):
            style["marginLeft"] = size.margin_left
        return style

    def _extract_position_style(self, position) -> Dict[str, Any]:
        style: Dict[str, Any] = {}
        position_type = getattr(position, "p_type", None)
        if position_type:
            style["position"] = self._enum_value(position_type)

        for attr in ("top", "left", "right", "bottom"):
            value = getattr(position, attr, None)
            if value not in (None, "auto"):
                style[attr] = value

        alignment = getattr(position, "alignment", None)
        if alignment:
            style["textAlign"] = self._enum_value(alignment) or alignment

        if getattr(position, "z_index", None) is not None:
            style["zIndex"] = position.z_index

        # Display and box model
        if getattr(position, "display", None):
            style["display"] = position.display
        if getattr(position, "overflow", None):
            style["overflow"] = position.overflow
        if getattr(position, "overflow_x", None):
            style["overflowX"] = position.overflow_x
        if getattr(position, "overflow_y", None):
            style["overflowY"] = position.overflow_y
        if getattr(position, "visibility", None):
            style["visibility"] = position.visibility
        if getattr(position, "cursor", None):
            style["cursor"] = position.cursor
        if getattr(position, "box_sizing", None):
            style["boxSizing"] = position.box_sizing
        # Effects
        if getattr(position, "transform", None):
            style["transform"] = position.transform
        if getattr(position, "transition", None):
            style["transition"] = position.transition
        if getattr(position, "animation", None):
            style["animation"] = position.animation
        if getattr(position, "filter", None):
            style["filter"] = position.filter

        return style

    def _extract_color_style(self, color) -> Dict[str, Any]:
        style: Dict[str, Any] = {}
        if getattr(color, "background_color", None):
            style["background"] = color.background_color
        if getattr(color, "text_color", None):
            style["color"] = color.text_color
        if getattr(color, "opacity", None) not in (None, ""):
            style["opacity"] = color.opacity
        # Border properties, the shorthand before the parts it would reset
        if getattr(color, "border", None):
            style["border"] = color.border
        if getattr(color, "border_color", None):
            style["borderColor"] = color.border_color
        if getattr(color, "border_radius", None):
            style["borderRadius"] = color.border_radius
        if getattr(color, "border_width", None):
            style["borderWidth"] = color.border_width
        if getattr(color, "border_style", None):
            style["borderStyle"] = color.border_style
        if getattr(color, "border_top", None):
            style["borderTop"] = color.border_top
        if getattr(color, "border_right", None):
            style["borderRight"] = color.border_right
        if getattr(color, "border_bottom", None):
            style["borderBottom"] = color.border_bottom
        if getattr(color, "border_left", None):
            style["borderLeft"] = color.border_left
        # Shadow
        if getattr(color, "box_shadow", None):
            style["boxShadow"] = color.box_shadow
        if getattr(color, "text_shadow", None):
            style["textShadow"] = color.text_shadow
        # Background extras
        if getattr(color, "background_image", None):
            style["backgroundImage"] = color.background_image
        if getattr(color, "background_size", None):
            style["backgroundSize"] = color.background_size
        if getattr(color, "background_position", None):
            style["backgroundPosition"] = color.background_position
        if getattr(color, "background_repeat", None):
            style["backgroundRepeat"] = color.background_repeat
        # Preserve chart colors as CSS custom properties for styling fallbacks
        if getattr(color, "line_color", None):
            style["--chart-line-color"] = color.line_color
        if getattr(color, "bar_color", None):
            style["--chart-bar-color"] = color.bar_color
        # "default" is what a pie chart falls back to anyway, unless a bar colour would take its place.
        palette = getattr(color, "color_palette", None)
        if palette and (palette != "default" or style.get("--chart-bar-color") not in (None, "#CCCCCC")):
            style["--chart-color-palette"] = palette
        return style

    def _extract_layout_style(self, layout) -> Dict[str, Any]:
        style: Dict[str, Any] = {}

        layout_type = self._enum_value(getattr(layout, "layout_type", None))
        orientation = getattr(layout, "orientation", None)

        if layout_type in {"flex", "row", "column"}:
            style["display"] = "flex"
        elif layout_type == "grid":
            style["display"] = "grid"
        elif layout_type == "absolute":
            style["position"] = "absolute"

        flex_direction = getattr(layout, "flex_direction", None)
        if flex_direction:
            # Only add flexDirection if explicitly set in GrapesJS
            style["flexDirection"] = flex_direction
        elif orientation == "horizontal":
            style["flexDirection"] = "row"
        elif orientation == "vertical":
            style["flexDirection"] = "column"
        elif layout_type == "row":
            style["flexDirection"] = "row"
        elif layout_type == "column":
            style["flexDirection"] = "column"
        # DON'T add default flexDirection - let CSS handle it (default is row anyway)

        if getattr(layout, "justify_content", None):
            style["justifyContent"] = layout.justify_content
        elif getattr(layout, "alignment", None):
            alignment = self._enum_value(layout.alignment)
            if alignment:
                style.setdefault("justifyContent", alignment)

        if getattr(layout, "align_items", None):
            style["alignItems"] = layout.align_items

        if getattr(layout, "flex_wrap", None):
            style["flexWrap"] = layout.flex_wrap
        elif getattr(layout, "wrap", None) is not None:
            style["flexWrap"] = "wrap" if layout.wrap else "nowrap"

        if getattr(layout, "gap", None):
            style["gap"] = layout.gap
        if getattr(layout, "grid_template_columns", None):
            style["gridTemplateColumns"] = layout.grid_template_columns
        if getattr(layout, "grid_template_rows", None):
            style["gridTemplateRows"] = layout.grid_template_rows
        if getattr(layout, "grid_gap", None):
            style["gridGap"] = layout.grid_gap
        if getattr(layout, "justify_items", None):
            style["justifyItems"] = layout.justify_items

        if getattr(layout, "padding", None):
            style.setdefault("padding", layout.padding)
        if getattr(layout, "margin", None):
            style.setdefault("margin", layout.margin)
        # Flex item properties
        if getattr(layout, "flex", None):
            style["flex"] = layout.flex
        if getattr(layout, "flex_grow", None):
            style["flexGrow"] = layout.flex_grow
        if getattr(layout, "flex_shrink", None):
            style["flexShrink"] = layout.flex_shrink
        if getattr(layout, "flex_basis", None):
            style["flexBasis"] = layout.flex_basis
        if getattr(layout, "order", None):
            style["order"] = layout.order
        if getattr(layout, "align_self", None):
            style["alignSelf"] = layout.align_self

        return style

    def _extract_chart_colors(self, element: ViewComponent) -> Dict[str, Any]:
        color = getattr(getattr(element, "styling", None), "color", None)
        if not color:
            return {}
        return {
            "line": getattr(color, "line_color", None),
            "bar": getattr(color, "bar_color", None),
        }

    def _add_style_entry(self, selectors: Sequence[str], style: Dict[str, Any]):
        normalized_selectors = tuple(sorted({selector for selector in selectors if selector}))
        if not normalized_selectors or not style:
            return
        entry = self._style_map.get(normalized_selectors)
        if entry:
            entry["style"].update(style)
        else:
            self._style_map[normalized_selectors] = {
                "selectors": list(normalized_selectors),
                "style": dict(style),
            }

    # --------------------------------------------------------------------- #
    # Utility helpers
    # --------------------------------------------------------------------- #
    @staticmethod
    def _to_pretty_json(payload: Dict[str, Any]) -> str:
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _select_display_field(attributes: List[Any]) -> str:
        """The name of the attribute shown for a related record in lookup selects
        (see ``display_attribute``), or ``""`` when there is none."""
        attribute = display_attribute(attributes)
        return attribute.name if attribute is not None else ""

    def _association_class_index(self) -> Dict[str, AssociationClass]:
        """Map the name of each association to the AssociationClass materializing it."""
        index: Dict[str, AssociationClass] = {}
        domain_model = getattr(self, "model", None)
        for type_ in getattr(domain_model, "types", None) or []:
            if not isinstance(type_, AssociationClass):
                continue
            association_name = getattr(getattr(type_, "association", None), "name", None)
            if association_name:
                index[association_name] = type_
        return index

    def _association_class_metadata(self, end: Any) -> Optional[Dict[str, Any]]:
        """Association class metadata for an association end, or None when there is none.

        The generated create/edit form uses it to collect the association class
        attributes for every selected target of the relationship.
        """
        association_name = getattr(getattr(end, "owner", None), "name", None)
        if not association_name:
            return None
        association_class = self._association_class_index().get(association_name)
        if association_class is None:
            return None
        return {
            "entity": association_class.name,
            "fields": self._association_class_fields(association_class),
        }

    @staticmethod
    def _association_class_fields(association_class: AssociationClass) -> List[Dict[str, Any]]:
        """Serialize the attributes of an association class in model (timestamp) order."""
        if hasattr(association_class, "all_attributes"):
            attributes = list(association_class.all_attributes())
        else:
            attributes = list(getattr(association_class, "attributes", None) or [])
        attributes = sort_by_timestamp(attributes) if attributes else []

        fields: List[Dict[str, Any]] = []
        for attr in attributes:
            if _not_a_field(attr):
                continue
            attr_type = getattr(attr, "type", None)
            field_dict: Dict[str, Any] = {"name": attr.name, "type": "str"}

            if isinstance(attr_type, Enumeration):
                field_dict["type"] = "enum"
                field_dict["options"] = _enum_options(attr_type)
            elif attr_type is not None and getattr(attr_type, "name", None):
                field_dict["type"] = attr_type.name

            required = False
            if not getattr(attr, "is_optional", False):
                multiplicity = getattr(attr, "multiplicity", None)
                if multiplicity and getattr(multiplicity, "min", 0) > 0:
                    required = True
            field_dict["required"] = required
            if is_many_valued(attr):
                field_dict["type"] = "list"
            if _decimal_step(attr):
                # With its range: without a minimum a browser counts the steps from the value typed, and takes any
                field_dict.update(_value_range_keys(attr), step=_decimal_step(attr))
            if attr.is_optional and not attr.is_id:
                field_dict["nullable"] = True

            fields.append(field_dict)
        return fields

    @staticmethod
    def _sorted_by_name(items: Iterable[Any]) -> List[Any]:
        if not items:
            return []
        # Sort by display_order if available (preserves JSON order), otherwise by name
        return sorted(items, key=lambda item: (*display_order_key(item)[:2], getattr(item, "name", "").lower()))

    @staticmethod
    def _sorted_menu_items(items: Iterable[MenuItem]) -> List[MenuItem]:
        if not items:
            return []
        # A set of items: their creation order is the editor's order
        return sort_by_timestamp(items)

    @staticmethod
    def _sanitize_class_list(class_list) -> Optional[List[str]]:
        if not class_list:
            return None
        names: List[str] = []
        for item in class_list:
            if isinstance(item, dict):
                name = item.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(item, str):
                names.append(item)
        return names or None

    @staticmethod
    def _sanitize_attributes(attributes) -> Dict[str, Any]:
        if not isinstance(attributes, dict):
            return {}
        safe: Dict[str, Any] = {}
        for key, value in attributes.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                safe[key] = value
            else:
                safe[key] = str(value)
        return safe

    @staticmethod
    def _map_component_type(element: ViewComponent) -> str:
        if isinstance(element, Form):
            return "form"
        if isinstance(element, ViewContainer):
            return "container"
        if isinstance(element, Text):
            return "text"
        if isinstance(element, Image):
            return "image"
        if isinstance(element, Link):
            return "link"
        if isinstance(element, Button):
            return "button"
        if isinstance(element, InputField):
            return "input"
        if isinstance(element, EmbeddedContent):
            return "embedded-content"
        if isinstance(element, Menu):
            return "menu"
        if isinstance(element, DataList):
            return "card-list" if element.data_binding is not None else "data-list"
        if isinstance(element, RecordDetails):
            return "record-details"
        if isinstance(element, LineChart):
            return "line-chart"
        if isinstance(element, BarChart):
            return "bar-chart"
        if isinstance(element, PieChart):
            return "pie-chart"
        if isinstance(element, RadarChart):
            return "radar-chart"
        if isinstance(element, RadialBarChart):
            return "radial-bar-chart"
        if isinstance(element, Table):
            return "table"
        if isinstance(element, MetricCard):
            return "metric-card"
        if isinstance(element, Map):
            return "map"
        if isinstance(element, AgentComponent):
            return "agent-component"
        if isinstance(element, LoginComponent):
            return "login"
        if isinstance(element, Alert):
            return "alert"
        return "component"

    @staticmethod
    def _derive_display_name(element: ViewComponent) -> str:
        title = getattr(element, "title", None)
        if isinstance(title, str) and title.strip():
            return title.strip()
        if isinstance(element, Text):
            content = getattr(element, "content", "")
            if isinstance(content, str):
                trimmed = content.strip()
                if trimmed:
                    return trimmed
        return GuiSerializationMixin._humanize(element.name)

    def _shown_title(self, title: Optional[str], element: Any) -> str:
        """``title``, or the name of ``element`` when the model gives none. An empty title is an element without one."""
        return title if title is not None else self._humanize(element.name)

    @staticmethod
    def _humanize(value: Optional[str]) -> str:
        if not value:
            return ""
        return value.replace("_", " ").strip()

    def _collect_all_table_fields(self) -> List[str]:
        """
        Collect all unique field names from FieldColumns across all Tables in the GUI model.
        Recursively searches through all ViewContainers to find nested Tables.
        These will be used to generate dynamic option display logic in the template.

        Returns:
            List of unique field names sorted alphabetically
        """
        field_names = set()

        def scan_element_for_tables(element):
            """Recursively scan an element and its children for Tables."""
            if isinstance(element, Table):
                # Extract field names from FieldColumns
                for col in getattr(element, "columns", []) or []:
                    if isinstance(col, FieldColumn):
                        field_name = col.field.name if hasattr(col.field, "name") else str(col.field)
                        field_names.add(field_name)

            # Recursively scan children if this is a ViewContainer
            if isinstance(element, ViewContainer):
                for child in element.view_elements:
                    scan_element_for_tables(child)

        # Iterate through all modules and screens to find Tables (including nested ones)
        for module in self.gui_model.modules:
            for screen in module.screens:
                for element in screen.view_elements:
                    scan_element_for_tables(element)

        return sorted(field_names)

    def _get_used_component_types(self) -> set:
        """
        Scan the GUI model to determine which component types are actually used.
        Recursively searches through all ViewContainers to find nested components.

        Returns:
            Set of component type names (e.g., 'LineChart', 'BarChart', 'Table', etc.)
        """
        used_types = set()

        def scan_element(element):
            """Recursively scan an element and its children for component types."""
            # Map component instances to their type names
            if isinstance(element, LineChart):
                used_types.add('LineChart')
            elif isinstance(element, BarChart):
                used_types.add('BarChart')
            elif isinstance(element, PieChart):
                used_types.add('PieChart')
            elif isinstance(element, RadarChart):
                used_types.add('RadarChart')
            elif isinstance(element, RadialBarChart):
                used_types.add('RadialBarChart')
            elif isinstance(element, Table):
                used_types.add('Table')
            elif isinstance(element, MetricCard):
                used_types.add('MetricCard')
            elif isinstance(element, Map):
                used_types.add('Map')
            elif isinstance(element, AgentComponent):
                used_types.add('AgentComponent')
            elif isinstance(element, LoginComponent):
                used_types.add('LoginComponent')
            elif isinstance(element, RecordDetails):
                used_types.add('RecordDetails')

            # Recursively scan children if this is a ViewContainer
            if isinstance(element, ViewContainer):
                for child in element.view_elements:
                    scan_element(child)

        # Scan all screens and their children
        for module in self.gui_model.modules:
            for screen in module.screens:
                for element in screen.view_elements:
                    scan_element(element)

        return used_types

    @staticmethod
    def _enum_value(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, Enum):
            return value.value if hasattr(value, "value") else value.name
        return str(value)

    def _get_entity_name_from_id(self, entity_id: str) -> Optional[str]:
        """Get entity name from the structural model by ID"""
        if not hasattr(self, 'model') or not self.model:
            return None

        # Search for class with matching name or component_id
        for cls in self.model.get_classes():
            if cls.name == entity_id or getattr(cls, 'component_id', None) == entity_id:
                return cls.name

        # If not found, return the ID as-is (it might already be a name)
        return entity_id

    @staticmethod
    def _infer_type(value: Any) -> str:
        """Infer parameter type from value"""
        if isinstance(value, bool):
            return 'boolean'
        elif isinstance(value, int):
            return 'number'
        elif isinstance(value, float):
            return 'number'
        elif isinstance(value, str):
            return 'string'
        else:
            return 'string'

    @staticmethod
    def _convert_style_keys(style: Dict[str, Any]) -> Dict[str, Any]:
        converted: Dict[str, Any] = {}
        for key, value in style.items():
            if value in (None, ""):
                continue
            # Strip !important flags as React inline styles don't support them
            clean_value = str(value).replace(" !important", "").replace("!important", "").strip() if isinstance(value, str) else value
            # Handle gradients - they need to go in backgroundImage, not backgroundColor
            camel_key = GuiSerializationMixin._to_camel_case(key)
            if camel_key == "backgroundImage" and isinstance(clean_value, str):
                # Already correct property for gradients
                converted[camel_key] = clean_value
            elif camel_key == "backgroundColor" and isinstance(clean_value, str) and ("linear-gradient" in clean_value or "radial-gradient" in clean_value):
                # Move gradients from backgroundColor to backgroundImage
                converted["backgroundImage"] = clean_value
            else:
                converted[camel_key] = clean_value
        return converted

    @staticmethod
    def _to_camel_case(name: str) -> str:
        if not name:
            return name
        parts = name.replace("-", "_").split("_")
        first, *rest = parts
        camel = first
        for part in rest:
            if part:
                camel += part[0].upper() + part[1:]
        return camel

    @staticmethod
    def _filter_style(style: Dict[str, Any]) -> Dict[str, Any]:
        filtered: Dict[str, Any] = {}
        for key, value in style.items():
            if value is None:
                continue
            if isinstance(value, str) and value == "":
                continue
            filtered[key] = value
        return filtered

    @staticmethod
    def _clean_dict(data: Dict[str, Any], preserve_keys: set = None) -> Dict[str, Any]:
        """Clean dict by removing empty/None values.

        Args:
            data: Dictionary to clean
            preserve_keys: Set of keys to preserve even if their value is empty
        """
        if preserve_keys is None:
            preserve_keys = {"components", "children"}  # Always preserve these for TypeScript compatibility

        cleaned: Dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, bool):
                cleaned[key] = value
                continue
            # Preserve specified keys even if empty (for TypeScript type safety)
            if key in preserve_keys:
                cleaned[key] = value if value is not None else []
                continue
            if value in (None, "", [], {}, ()):
                continue
            cleaned[key] = value
        return cleaned

