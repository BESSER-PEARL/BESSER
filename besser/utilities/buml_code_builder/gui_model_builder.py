"""
GUI BUML Code Builder

This module generates Python code from BUML GUI models.
It creates executable Python code that can recreate the GUI model programmatically.
"""

import os
from besser.BUML.metamodel.gui import GUIModel
from besser.utilities.gui_forms import form_inputs
from besser.utilities.utils import display_order_key, sort_by_timestamp
from besser.utilities.buml_code_builder.common import (
    _comment_safe, _escape_python_string, attribute_var_name, buml_header, identifier_part, method_var_name,
    safe_class_name, safe_var_name, NameDispenser,
)
from besser.BUML.metamodel.gui.graphical_ui import (
    ViewContainer,
    RecordDetails,
    Button,
    Text,
    Image,
    InputField,
    Form,
    Menu,
    DataList,
    Link,
    EmbeddedContent,
    Alert,
)
from besser.BUML.metamodel.gui.dashboard import (
    LineChart, BarChart, PieChart, RadarChart, RadialBarChart, Table, AgentComponent,
    FieldColumn, LookupColumn, ExpressionColumn, Map, MetricCard
)
from besser.BUML.metamodel.gui.events_actions import Transition, Create, Read, Update, Delete
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code


def _escape_string(value: str | None) -> str:
    """Escape a string for safe interpolation into generated Python source code."""
    if not value:
        return ""
    return _escape_python_string(value)


def _get_attr_name(element) -> str | None:
    """Return the name attribute of a BUML element if present."""
    return getattr(element, "name", None) if element is not None else None


def _build_styling_expr(styling):
    """Build an inline Styling(...) expression string. Returns None if no meaningful styles."""
    if not styling:
        return None

    parts = []

    # Size
    size = getattr(styling, 'size', None)
    if size:
        size_params = []
        for attr in ('width', 'height', 'padding', 'margin', 'font_size', 'line_height',
                      'font_weight', 'font_family', 'font_style', 'text_decoration', 'text_transform',
                      'letter_spacing', 'word_spacing', 'white_space', 'word_break',
                      'min_width', 'max_width', 'min_height', 'max_height',
                      'padding_top', 'padding_right', 'padding_bottom', 'padding_left',
                      'margin_top', 'margin_right', 'margin_bottom', 'margin_left'):
            val = getattr(size, attr, None)
            if val:
                size_params.append(f'{attr}="{_escape_string(val)}"')
        if getattr(size, 'unit_size', None):
            size_params.append(f'unit_size=UnitSize.{size.unit_size.name}')
        if size_params:
            parts.append(f'size=Size({", ".join(size_params)})')

    # Position
    pos = getattr(styling, 'position', None)
    if pos:
        pos_params = []
        if getattr(pos, 'p_type', None):
            pos_params.append(f'p_type=PositionType.{pos.p_type.name}')
        if getattr(pos, 'alignment', None):
            alignment_val = pos.alignment
            if hasattr(alignment_val, 'name'):
                pos_params.append(f'alignment=Alignment.{alignment_val.name}')
        for attr in ('top', 'left', 'right', 'bottom'):
            val = getattr(pos, attr, None)
            if val:
                pos_params.append(f'{attr}="{_escape_string(val)}"')
        if getattr(pos, 'z_index', None) is not None:
            pos_params.append(f'z_index={pos.z_index}')
        for attr in ('display', 'overflow', 'overflow_x', 'overflow_y', 'visibility',
                      'cursor', 'box_sizing', 'transform', 'transition', 'animation', 'filter'):
            val = getattr(pos, attr, None)
            if val:
                pos_params.append(f'{attr}="{_escape_string(val)}"')
        if pos_params:
            parts.append(f'position=Position({", ".join(pos_params)})')

    # Color
    color = getattr(styling, 'color', None)
    if color:
        color_params = []
        for attr in ('background_color', 'text_color', 'border_color', 'opacity',
                      'line_color', 'bar_color', 'color_palette', 'primary_color',
                      'border_radius', 'border_width', 'border_style', 'border',
                      'border_top', 'border_right', 'border_bottom', 'border_left',
                      'box_shadow', 'text_shadow',
                      'background_image', 'background_size', 'background_position', 'background_repeat'):
            val = getattr(color, attr, None)
            if val:
                color_params.append(f'{attr}="{_escape_string(val)}"')
        if color_params:
            parts.append(f'color=Color({", ".join(color_params)})')

    # Layout
    layout = getattr(styling, 'layout', None)
    if layout:
        layout_params = []
        if getattr(layout, 'layout_type', None):
            layout_params.append(f'layout_type=LayoutType.{layout.layout_type.name}')
        for attr in ('flex_direction', 'justify_content', 'align_items', 'flex_wrap',
                      'grid_template_columns', 'grid_template_rows', 'grid_gap', 'justify_items', 'gap',
                      'flex', 'flex_grow', 'flex_shrink', 'flex_basis', 'order', 'align_self'):
            val = getattr(layout, attr, None)
            if val:
                layout_params.append(f'{attr}="{_escape_string(val)}"')
        if layout_params:
            parts.append(f'layout=Layout({", ".join(layout_params)})')

    if styling.other_css:
        parts.append(f'other_css={styling.other_css!r}')

    if not parts:
        return None
    return f'Styling({", ".join(parts)})'


def _build_metadata_kwargs(component):
    """Build keyword argument strings for metadata fields. Returns list of param strings."""
    params = []
    cid = getattr(component, 'component_id', None)
    if cid:
        params.append(f'component_id="{_escape_string(cid)}"')
    tag = getattr(component, 'tag_name', None)
    if tag:
        params.append(f'tag_name="{_escape_string(tag)}"')
    do = getattr(component, 'display_order', None)
    if do is not None:
        params.append(f'display_order={do}')
    classes = getattr(component, 'css_classes', None)
    if classes:
        classes_str = '", "'.join(_escape_string(c) for c in classes if c)
        if classes_str:
            params.append(f'css_classes=["{classes_str}"]')
    attrs = getattr(component, 'custom_attributes', None)
    if attrs:
        items = []
        for k, v in attrs.items():
            if isinstance(v, str):
                items.append(f'"{_escape_string(k)}": "{_escape_string(v)}"')
            elif v is None:
                items.append(f'"{_escape_string(k)}": None')
            else:
                items.append(f'"{_escape_string(k)}": {repr(v)}')
        if items:
            params.append(f'custom_attributes={{{", ".join(items)}}}')
    return params


def _write_constructor(f, var_name, class_name, params, component):
    """Write a multi-line constructor call with styling and metadata included."""
    # Add styling
    styling_expr = _build_styling_expr(getattr(component, 'styling', None))
    if styling_expr:
        params.append(f'styling={styling_expr}')
    # Add metadata
    params.extend(_build_metadata_kwargs(component))
    # Write as multi-line constructor
    if len(params) <= 3:
        f.write(f'{var_name} = {class_name}({", ".join(params)})\n')
    else:
        f.write(f'{var_name} = {class_name}(\n')
        for i, p in enumerate(params):
            comma = ',' if i < len(params) - 1 else ''
            f.write(f'    {p}{comma}\n')
        f.write(')\n')


def gui_model_to_code(model: GUIModel, file_path: str, domain_model=None, model_var_name: str = "gui_model"):
    """
    Generates Python code for a BUML GUI model and writes it to a specified file.

    Args:
        model (GUIModel): The BUML GUI model containing modules, screens, and components
        file_path (str): The path where the generated code will be saved
        domain_model (DomainModel, optional): Structural model to emit before the GUI so that
            data bindings can reference the same `domain_model` variable.

    Outputs:
        A Python file containing the code representation of the BUML GUI model
    """
    output_path = file_path if file_path.endswith('.py') else f"{file_path}.py"
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if domain_model is not None:
        domain_model_to_code(domain_model, output_path)
        file_mode = 'a'
    else:
        file_mode = 'w'

    with open(output_path, file_mode, encoding='utf-8') as f:
        if domain_model is not None:
            f.write("\n\n")
        else:
            f.write(buml_header())

        # Write header
        f.write("###############\n")
        f.write("#  GUI MODEL  #\n")
        f.write("###############\n\n")

        # Write imports
        f.write("from besser.BUML.metamodel.gui import (\n")
        f.write("    GUIModel, Module, Screen,\n")
        f.write("    ViewComponent, ViewContainer,\n")
        f.write("    Button, ButtonType, ButtonActionType,\n")
        f.write("    Text, Image, Link, InputField, InputFieldType, SelectOption,\n")
        f.write("    Alert, AlertSeverity,\n")
        f.write("    Form, Menu, MenuItem, DataList, RecordDetails,\n")
        f.write("    DataSource, DataSourceElement, EmbeddedContent,\n")
        f.write("    Styling, Size, Position, Color, Layout, LayoutType,\n")
        f.write("    UnitSize, PositionType, Alignment\n")
        f.write(")\n")
        f.write("from besser.BUML.metamodel.gui.dashboard import (\n")
        f.write("    LineChart, BarChart, PieChart, RadarChart, RadialBarChart, Table, AgentComponent,\n")
        f.write("    Column, FieldColumn, LookupColumn, ExpressionColumn,\n")
        f.write("    Map, MapLayer, MapLayerType, WorldMap, LocationMap, MetricCard, Series\n")
        f.write(")\n")
        f.write("from besser.BUML.metamodel.gui.events_actions import (\n")
        f.write("    Event, EventType, Transition, Create, Read, Update, Delete, Parameter\n")
        f.write(")\n")
        f.write("from besser.BUML.metamodel.gui.binding import DataBinding\n")
        f.write("from besser.utilities.buml_code_builder.common import (\n")
        f.write("    bind_association_end, bind_class_members, bind_data_source, bind_domain_class, bind_domain_field,\n")
        f.write("    build_data_binding\n")
        f.write(")\n")
        f.write("\n")

        modules = sorted(model.modules, key=lambda m: m.name)
        # Screens and modules get their variables first: other elements refer to
        # them, so no component may take one of these names.
        names = NameDispenser(reserved={model_var_name, "domain_model"})
        screen_vars = {id(screen): names.unique(safe_var_name(screen.name))
                       for module in modules for screen in sorted(module.screens, key=lambda s: s.name)}
        module_vars = [names.unique(safe_var_name(module.name)) for module in modules]

        # Track created variables to avoid duplicates
        created_vars = {model_var_name, "domain_model", *screen_vars.values(), *module_vars}
        # Track pending button and form events to write after all screens are defined
        pending_button_events = []

        # Process each module
        for module, module_var in zip(modules, module_vars):
            f.write(f"# Module: {_comment_safe(module.name)}\n")

            # Process each screen in the module
            for screen in sorted(module.screens, key=lambda s: s.name):
                screen_var = screen_vars[id(screen)]

                f.write(f"\n# Screen: {_comment_safe(screen.name)}\n")

                # Create screen (view_elements is required, will be set after processing children)
                screen_params = [f'name="{_escape_string(screen.name)}"']
                screen_params.append(f'description="{_escape_string(screen.description)}"' if screen.description else 'description=""')
                screen_params.append('view_elements=set()')  # Required parameter, will be populated later
                if hasattr(screen, 'is_main_page') and screen.is_main_page:
                    screen_params.append('is_main_page=True')
                if hasattr(screen, 'route_path') and screen.route_path:
                    screen_params.append(f'route_path="{_escape_string(screen.route_path)}"')
                if hasattr(screen, 'x_dpi') and screen.x_dpi:
                    screen_params.append(f'x_dpi="{_escape_string(screen.x_dpi)}"')
                if hasattr(screen, 'y_dpi') and screen.y_dpi:
                    screen_params.append(f'y_dpi="{_escape_string(screen.y_dpi)}"')
                if hasattr(screen, 'screen_size') and screen.screen_size:
                    screen_params.append(f'screen_size="{_escape_string(screen.screen_size)}"')

                f.write(f"{screen_var} = Screen({', '.join(screen_params)})\n")
                if screen.record_class is not None:
                    _write_guarded(f, f"{screen_var}.record_class = bind_domain_class(domain_model, "
                                      f'"{_escape_string(screen.record_class.name)}")')

                # Write screen styling if present
                if screen.styling:
                    _write_styling(f, screen_var, screen.styling, created_vars)

                # Write screen metadata (page_id, component_id for React fidelity)
                if hasattr(screen, 'page_id') and screen.page_id:
                    f.write(f"{screen_var}.page_id = \"{_escape_string(screen.page_id)}\"\n")
                if hasattr(screen, 'component_id') and screen.component_id:
                    f.write(f"{screen_var}.component_id = \"{_escape_string(screen.component_id)}\"\n")

                # Process screen elements - preserve original order
                element_vars = []
                if hasattr(screen, 'view_elements') and screen.view_elements:
                    # Sort by display_order first (JSON order), then by name
                    sorted_elements = sorted(screen.view_elements, key=lambda e: (*display_order_key(e), e.name))
                    for elem in sorted_elements:
                        elem_var = _write_component(f, elem, created_vars, screen_var, pending_button_events)
                        if elem_var:
                            element_vars.append(elem_var)

                # Assign elements to screen - Screen requires view_elements in __init__ too,
                # but we set them after creation for code readability
                if element_vars:
                    f.write(f"{screen_var}.view_elements = {{{', '.join(element_vars)}}}\n")
                else:
                    f.write(f"{screen_var}.view_elements = set()\n")

                # Set screen layout if present
                if hasattr(screen, 'layout') and screen.layout:
                    layout_var = _write_layout(f, screen.layout, created_vars, f"{screen_var}_layout")
                    f.write(f"{screen_var}.layout = {layout_var}\n")

                f.write("\n")

            # Write deferred events after the screens of all modules are defined
            if pending_button_events and module is modules[-1]:
                f.write("# Button events and transitions (written after all screens defined to avoid forward references)\n")
                for button_var, button in pending_button_events:
                    # Write targetScreen assignment (deferred because target screen may be defined later)
                    if hasattr(button, 'targetScreen') and button.targetScreen:
                        f.write(f"{button_var}.targetScreen = {_screen_ref(button.targetScreen, screen_vars)}\n")
                    for reference in _SCREEN_REFERENCES:
                        if getattr(button, reference, None):
                            f.write(f"{button_var}.{reference} = {_screen_ref(getattr(button, reference), screen_vars)}\n")
                    if hasattr(button, 'events') and button.events:
                        for event_idx, event in enumerate(button.events):
                            event_var = f"{button_var}_event_{event_idx}"
                            _write_event(f, event_var, event, created_vars, screen_vars, button_var)
                            if event_idx == 0:
                                f.write(f"{button_var}.events = {{{event_var}}}\n")
                            else:
                                f.write(f"{button_var}.events.add({event_var})\n")
                f.write("\n")

            # Create module with screens
            module_screens = [screen_vars[id(s)] for s in sorted(module.screens, key=lambda s: s.name)]
            f.write(f"{module_var} = Module(\n")
            f.write(f'    name="{_escape_string(module.name)}",\n')
            f.write(f'    screens={{{", ".join(module_screens)}}}\n')
            f.write(")\n\n")

        # Create GUI model
        f.write("# GUI Model\n")
        # style_entries is only used for the editor round-trip (GrapesJS),
        # not by any code generator. Skipping it from the export.
        # style_entries = getattr(model, 'style_entries', None) or []
        # if style_entries:
        #     f.write("import json as _json\n")
        #     import json
        #     style_json = json.dumps(style_entries, ensure_ascii=False, indent=4)
        #     f.write(f"_style_entries = _json.loads('''{style_json}''')\n\n")

        f.write(f"{model_var_name} = GUIModel(\n")
        f.write(f'    name="{_escape_string(model.name)}",\n')
        f.write(f'    package="{_escape_string(model.package)}",\n')
        f.write(f'    versionCode="{_escape_string(model.versionCode)}",\n')
        f.write(f'    versionName="{_escape_string(model.versionName)}",\n')
        f.write(f'    modules={{{", ".join(module_vars)}}},\n')
        f.write(f'    description="{_escape_string(model.description)}"')
        stylesheet = getattr(model, 'stylesheet', '')
        if stylesheet:
            # One string literal per stylesheet line keeps the export readable.
            f.write(",\n    stylesheet=(\n")
            for line in stylesheet.splitlines(keepends=True):
                f.write(f'        "{_escape_string(line)}"\n')
            f.write("    )")
        if model.currency != "USD":
            f.write(f',\n    currency="{model.currency}"')
        f.write("\n)\n")

    print(f"GUI model code saved to {file_path}")


def _write_component(f, component, created_vars, parent_var="", pending_button_events=None, variables=None):
    """
    Write code for a GUI component.

    Args:
        f: File handle
        component: Component to write
        created_vars: Set of created variable names
        parent_var: Parent variable name (optional)
        pending_button_events: List to collect buttons with events for deferred writing
        variables: Dictionary that receives the variable name of each written component (optional)

    Returns:
        Variable name of the created component
    """
    if pending_button_events is None:
        pending_button_events = []
    comp_var = safe_var_name(component.name)
    base_var = comp_var
    counter = 1
    while comp_var in created_vars:
        comp_var = f"{base_var}_{counter}"
        counter += 1
    created_vars.add(comp_var)
    if variables is not None:
        variables[component] = comp_var

    # Determine component type and write creation code
    if isinstance(component, Button):
        _write_button(f, comp_var, component, created_vars, pending_button_events)
    elif isinstance(component, Text):
        _write_text(f, comp_var, component)
    elif isinstance(component, Image):
        _write_image(f, comp_var, component)
    elif isinstance(component, Link):
        _write_link(f, comp_var, component)
    elif isinstance(component, InputField):
        _write_input_field(f, comp_var, component)
    elif isinstance(component, Form):
        _write_form(f, comp_var, component, created_vars, pending_button_events)
    elif isinstance(component, Menu):
        _write_menu(f, comp_var, component, created_vars)
    elif isinstance(component, DataList):
        _write_data_list(f, comp_var, component, created_vars, pending_button_events)
    elif isinstance(component, RecordDetails):
        _write_record_details(f, comp_var, component)
    elif isinstance(component, EmbeddedContent):
        _write_embedded_content(f, comp_var, component)
    elif isinstance(component, Alert):
        _write_alert(f, comp_var, component)
    elif isinstance(component, LineChart):
        _write_line_chart(f, comp_var, component, created_vars)
    elif isinstance(component, BarChart):
        _write_bar_chart(f, comp_var, component, created_vars)
    elif isinstance(component, PieChart):
        _write_pie_chart(f, comp_var, component, created_vars)
    elif isinstance(component, RadarChart):
        _write_radar_chart(f, comp_var, component, created_vars)
    elif isinstance(component, RadialBarChart):
        _write_radial_bar_chart(f, comp_var, component, created_vars)
    elif isinstance(component, Table):
        _write_table(f, comp_var, component, pending_button_events)
    elif isinstance(component, MetricCard):
        _write_metric_card(f, comp_var, component)
    elif isinstance(component, Map):
        _write_map(f, comp_var, component, created_vars)
    elif isinstance(component, AgentComponent):
        _write_agent_component(f, comp_var, component)
    elif isinstance(component, ViewContainer):
        _write_container(f, comp_var, component, created_vars, pending_button_events, variables)
        # Metadata already written by _write_container
        return comp_var
    else:
        # Generic ViewComponent - check if it has children (acts as container)
        if hasattr(component, 'view_elements') and component.view_elements:
            # It's a container but not typed as ViewContainer
            child_vars = []
            # Sort by display_order first (JSON order), then by name
            sorted_children = sorted(component.view_elements, key=lambda e: (*display_order_key(e), e.name))
            for child in sorted_children:
                child_var = _write_component(f, child, created_vars, comp_var, pending_button_events)
                if child_var:
                    child_vars.append(child_var)

            children_str = f'{{{", ".join(child_vars)}}}' if child_vars else 'set()'
            f.write(f'{comp_var} = ViewContainer(name="{_escape_string(component.name)}", description="{_escape_string(component.description or "")}", view_elements={children_str})\n')

            if hasattr(component, 'layout') and component.layout:
                layout_var = _write_layout(f, component.layout, created_vars, f"{comp_var}_layout")
                f.write(f'{comp_var}.layout = {layout_var}\n')
        else:
            # Simple ViewComponent with no children; keeps its tag, attributes and
            # display order like every other component (an <br> or empty slot
            # otherwise re-imports as an unordered, tagless element).
            params = [
                f'name="{_escape_string(component.name)}"',
                f'description="{_escape_string(component.description or "")}"',
            ]
            _write_constructor(f, comp_var, 'ViewComponent', params, component)

    # Styling and metadata are now written by type-specific writers via _write_constructor

    return comp_var


def _write_button(f, var_name, button, created_vars, pending_button_events):
    """Write code for a Button component."""
    params = [f'name="{_escape_string(button.name)}"']
    params.append(f'description="{_escape_string(button.description)}"' if button.description else 'description=""')
    params.append(f'label="{_escape_string(button.label)}"' if hasattr(button, 'label') and button.label else 'label=""')

    if hasattr(button, 'buttonType') and button.buttonType:
        params.append(f'buttonType=ButtonType.{button.buttonType.name}')
    if hasattr(button, 'actionType') and button.actionType:
        params.append(f'actionType=ButtonActionType.{button.actionType.name}')

    # Add new button properties for method execution and CRUD
    if hasattr(button, 'method_btn') and button.method_btn:
        # Reference the method variable the domain model builder emitted.
        method_var = method_var_name(button.method_btn.owner.name, button.method_btn.name)
        params.append(f'method_btn={method_var}')

    if hasattr(button, 'entity_class') and button.entity_class:
        entity_var = safe_class_name(button.entity_class.name)
        params.append(f'entity_class={entity_var}')

    if hasattr(button, 'instance_source') and button.instance_source:
        # Handle instance_source as ViewComponent object or string
        if isinstance(button.instance_source, str):
            params.append(f'instance_source="{_escape_string(button.instance_source)}"')
        elif hasattr(button.instance_source, 'name'):
            # By the component's id, as the editor stores it: the component's
            # variable may be written after the button (or renamed on a clash).
            source_id = getattr(button.instance_source, 'component_id', None) or button.instance_source.name
            params.append(f'instance_source="{_escape_string(source_id)}"')
        else:
            # Fallback: convert to string
            params.append(f'instance_source="{_escape_string(str(button.instance_source))}"')

    if hasattr(button, 'is_instance_method') and button.is_instance_method:
        params.append(f'is_instance_method={button.is_instance_method}')

    if hasattr(button, 'confirmation_required') and button.confirmation_required:
        params.append(f'confirmation_required={button.confirmation_required}')

    if hasattr(button, 'confirmation_message') and button.confirmation_message:
        params.append(f'confirmation_message="{_escape_string(button.confirmation_message)}"')

    if button.target_url:
        params.append(f'target_url="{_escape_string(button.target_url)}"')

    # Don't write targetScreen here - deferred to after all screens are defined
    # to avoid forward reference issues

    _write_constructor(f, var_name, 'Button', params, button)

    # Store button info for later event/action/targetScreen writing (after all screens defined)
    has_events = hasattr(button, 'events') and button.events
    has_target = hasattr(button, 'targetScreen') and button.targetScreen
    if has_events or has_target:
        pending_button_events.append((var_name, button))


# What refers to a screen besides a button's targetScreen: written once every screen exists.
_SCREEN_REFERENCES = ("row_screen", "success_screen")


def _write_guarded(f, statement):
    """Write a statement that needs the domain model; a GUI model loaded on its own skips it."""
    f.write(f"try:\n    {statement}\nexcept NameError:\n    pass\n")


def _write_domain_fields(f, var_name, component, attributes):
    """Write the ``attributes`` of a component that hold an attribute of the domain model."""
    for attribute in attributes:
        field = getattr(component, attribute)
        if field is not None:
            owner = getattr(field.owner, "name", None) or component.data_binding.domain_concept.name
            _write_guarded(f, f"{var_name}.{attribute} = bind_domain_field(domain_model, "
                              f'"{_escape_string(owner)}", "{_escape_string(field.name)}")')


def _association_end_expr(end, end_name) -> str:
    """The call that finds an association end again: by its name and the class it starts from, which is
    the type of the opposite end (two classes may each have an end of the same name)."""
    opposite = end.opposite_end() if hasattr(end, "opposite_end") else None
    start = f', "{_escape_string(opposite.type.name)}"' if opposite is not None else ""
    return f'bind_association_end(domain_model, "{_escape_string(end_name)}"{start})'


def _screen_ref(screen, screen_vars) -> str:
    """The variable of ``screen``, or the one its name gives when no module has it."""
    return screen_vars.get(id(screen), safe_var_name(screen.name))


def _write_event(f, var_name, event, created_vars, screen_vars, triggered_by_var=None):
    """Write code for an Event."""
    created_vars.add(var_name)

    # Write actions first
    action_vars = []
    if hasattr(event, 'actions') and event.actions:
        for action_idx, action in enumerate(event.actions):
            action_var = f"{var_name}_action_{action_idx}"
            _write_action(f, action_var, action, created_vars, screen_vars)
            action_vars.append(action_var)

    # Write event
    event_type = f'EventType.{event.event_type.name}' if hasattr(event, 'event_type') and event.event_type else 'EventType.OnClick'
    actions_str = f'{{{", ".join(action_vars)}}}' if action_vars else '{}'
    f.write(f'{var_name} = Event(name="{_escape_string(event.name)}", event_type={event_type}, actions={actions_str})\n')

    # Set triggered_by on actions (bidirectional link back to the owning component)
    if triggered_by_var:
        for a_var in action_vars:
            f.write(f'{a_var}.triggered_by = {triggered_by_var}\n')


def _write_action(f, var_name, action, created_vars, screen_vars):
    """Write code for an Action."""
    created_vars.add(var_name)

    # Extract parameters if present
    params_code = ""
    if hasattr(action, 'parameters') and action.parameters:
        param_vars = []
        for param_idx, param in enumerate(action.parameters):
            param_var = f"{var_name}_param_{param_idx}"
            created_vars.add(param_var)
            param_type = _escape_string(getattr(param, 'param_type', 'str') or 'str')
            param_value = _escape_string(param.value if hasattr(param, "value") and param.value is not None else "")
            f.write(f'{param_var} = Parameter(name="{_escape_string(param.name)}", param_type="{param_type}", value="{param_value}")\n')
            param_vars.append(param_var)
        params_code = f', parameters={{{", ".join(param_vars)}}}'

    if isinstance(action, Transition):
        if hasattr(action, 'target_screen') and action.target_screen:
            target_screen = _screen_ref(action.target_screen, screen_vars)
        else:
            # The note must sit on its own line: inlined, the ``#`` would
            # comment out the rest of the constructor call.
            target_screen = 'None'
            f.write('# TODO: Set target_screen reference\n')
        f.write(f'{var_name} = Transition(name="{_escape_string(action.name)}", description="{_escape_string(action.description or "")}", target_screen={target_screen}{params_code})\n')

    elif isinstance(action, Create):
        target_class = 'None'
        if hasattr(action, 'target_class') and action.target_class:
            target_class = safe_class_name(action.target_class.name)
        f.write(f'{var_name} = Create(name="{_escape_string(action.name)}", description="{_escape_string(action.description or "")}", target_class={target_class}{params_code})\n')

    elif isinstance(action, Read):
        target_class = 'None'
        if hasattr(action, 'target_class') and action.target_class:
            target_class = safe_class_name(action.target_class.name)
        f.write(f'{var_name} = Read(name="{_escape_string(action.name)}", description="{_escape_string(action.description or "")}", target_class={target_class}{params_code})\n')

    elif isinstance(action, Update):
        target_class = 'None'
        if hasattr(action, 'target_class') and action.target_class:
            target_class = safe_class_name(action.target_class.name)
        f.write(f'{var_name} = Update(name="{_escape_string(action.name)}", description="{_escape_string(action.description or "")}", target_class={target_class}{params_code})\n')

    elif isinstance(action, Delete):
        target_class = 'None'
        if hasattr(action, 'target_class') and action.target_class:
            target_class = safe_class_name(action.target_class.name)
        f.write(f'{var_name} = Delete(name="{_escape_string(action.name)}", description="{_escape_string(action.description or "")}", target_class={target_class}{params_code})\n')


def _write_text(f, var_name, text):
    """Write code for a Text component."""
    content = _escape_string(text.content) if hasattr(text, 'content') and text.content else ""
    params = [f'name="{_escape_string(text.name)}"', f'content="{content}"', f'description="{_escape_string(text.description or "")}"']
    _write_constructor(f, var_name, 'Text', params, text)


def _write_image(f, var_name, image):
    """Write code for an Image component."""
    params = [f'name="{_escape_string(image.name)}"', f'description="{_escape_string(image.description or "")}"']
    image_source = getattr(image, "source", None)
    if image_source:
        params.append(f'source="{_escape_string(image_source)}"')
    _write_constructor(f, var_name, 'Image', params, image)


def _write_link(f, var_name, link):
    """Write code for a Link component."""
    params = [
        f'name="{_escape_string(link.name)}"',
        f'description="{_escape_string(link.description or "")}"',
        f'label="{_escape_string(getattr(link, "label", ""))}"',
    ]
    if getattr(link, "url", None):
        params.append(f'url="{_escape_string(link.url)}"')
    if getattr(link, "target", None):
        params.append(f'target="{_escape_string(link.target)}"')
    if getattr(link, "rel", None):
        params.append(f'rel="{_escape_string(link.rel)}"')
    _write_constructor(f, var_name, 'Link', params, link)


def _write_embedded_content(f, var_name, embedded):
    """Write code for embedded content components."""
    params = [
        f'name="{_escape_string(embedded.name)}"',
        f'description="{_escape_string(embedded.description or "")}"',
    ]
    if getattr(embedded, "source", None):
        params.append(f'source="{_escape_string(embedded.source)}"')
    if getattr(embedded, "content_type", None):
        params.append(f'content_type="{_escape_string(embedded.content_type)}"')
    _write_constructor(f, var_name, 'EmbeddedContent', params, embedded)


def _write_alert(f, var_name, alert):
    """Write code for an Alert component."""
    params = [f'name="{_escape_string(alert.name)}"']
    params.append(f'description="{_escape_string(alert.description or "")}"')
    content = getattr(alert, 'content', '') or ''
    params.append(f'content="{_escape_string(content)}"')
    severity = getattr(alert, 'severity', None)
    if severity and hasattr(severity, 'name'):
        params.append(f'severity=AlertSeverity.{severity.name}')
    title = getattr(alert, 'title', None)
    if title:
        params.append(f'title="{_escape_string(title)}"')
    if getattr(alert, 'dismissible', False):
        params.append('dismissible=True')
    _write_constructor(f, var_name, 'Alert', params, alert)


def _write_input_field(f, var_name, input_field):
    """Write code for an InputField component."""
    params = [f'name="{_escape_string(input_field.name)}"']
    params.append(f'description="{_escape_string(input_field.description or "")}"')
    if hasattr(input_field, 'field_type') and input_field.field_type:
        params.append(f'field_type=InputFieldType.{input_field.field_type.name}')
    if getattr(input_field, 'label', None):
        params.append(f'label="{_escape_string(input_field.label)}"')
    if getattr(input_field, 'placeholder', None):
        params.append(f'placeholder="{_escape_string(input_field.placeholder)}"')
    if getattr(input_field, 'required', False):
        params.append('required=True')
    if getattr(input_field, 'default_value', None) is not None:
        params.append(f'default_value="{_escape_string(str(input_field.default_value))}"')
    if getattr(input_field, 'options', None):
        opts = ", ".join(
            f'SelectOption(value="{_escape_string(o.value)}", label="{_escape_string(o.label)}")'
            for o in input_field.options
        )
        params.append(f'options=[{opts}]')
    if getattr(input_field, 'min_value', None) is not None:
        params.append(f'min_value={input_field.min_value}')
    if getattr(input_field, 'max_value', None) is not None:
        params.append(f'max_value={input_field.max_value}')
    if getattr(input_field, 'step', None) is not None:
        params.append(f'step={input_field.step}')
    if getattr(input_field, 'multiple', False):
        params.append('multiple=True')
    if input_field.rows is not None:
        params.append(f'rows={input_field.rows}')
    if input_field.accept:
        params.append(f'accept="{_escape_string(input_field.accept)}"')
    if hasattr(input_field, 'validationRules') and input_field.validationRules:
        params.append(f'validationRules="{_escape_string(input_field.validationRules)}"')
    _write_constructor(f, var_name, 'InputField', params, input_field)
    if getattr(input_field, 'data_binding', None):
        _write_data_binding_assignment(f, var_name, input_field.data_binding)


def _write_form(f, var_name, form, created_vars, pending_button_events):
    """Write code for a Form component."""
    # Write the content first: it holds the input fields, however deep
    variables = {}
    child_vars = [
        _write_component(f, element, created_vars, var_name, pending_button_events, variables)
        for element in sorted(form.view_elements, key=lambda e: (*display_order_key(e), e.name))
    ]
    field_vars = [
        variables.get(field) or _write_component(f, field, created_vars, var_name, pending_button_events)
        for field in form_inputs(form)
    ]

    fields_str = f'{{{", ".join(field_vars)}}}' if field_vars else '{}'
    params = [f'name="{_escape_string(form.name)}"', f'description="{_escape_string(form.description or "")}"', f'inputFields={fields_str}']
    if child_vars:
        params.append(f'view_elements={{{", ".join(child_vars)}}}')
    if getattr(form, 'title', None):
        params.append(f'title="{_escape_string(form.title)}"')
    if getattr(form, 'submit_label', 'Submit') != 'Submit':
        params.append(f'submit_label="{_escape_string(form.submit_label)}"')
    if form.mode != "create":
        params.append(f'mode="{form.mode}"')
    if form.success_message:
        params.append(f'success_message="{_escape_string(form.success_message)}"')
    _write_constructor(f, var_name, 'Form', params, form)
    if getattr(form, 'data_binding', None):
        _write_data_binding_assignment(f, var_name, form.data_binding)

    # Form events (e.g. OnSubmit) can name a screen written later, like button events.
    if (hasattr(form, 'events') and form.events) or form.success_screen:
        pending_button_events.append((var_name, form))


def _write_menu(f, var_name, menu, created_vars):
    """Write code for a Menu component."""
    # Write menu items first
    item_vars = []
    if hasattr(menu, 'menuItems') and menu.menuItems:
        # menuItems is a set of identity-hashed items: creation order is the editor's order.
        for item_idx, item in enumerate(sort_by_timestamp(menu.menuItems)):
            item_var = f"{var_name}_item_{item_idx}"
            created_vars.add(item_var)
            params = [f'label="{_escape_string(getattr(item, "label", ""))}"']
            if getattr(item, "url", None):
                params.append(f'url="{_escape_string(item.url)}"')
            if getattr(item, "target", None):
                params.append(f'target="{_escape_string(item.target)}"')
            if getattr(item, "rel", None):
                params.append(f'rel="{_escape_string(item.rel)}"')
            f.write(f'{item_var} = MenuItem({", ".join(params)})\n')
            item_vars.append(item_var)

    items_str = f'{{{", ".join(item_vars)}}}' if item_vars else '{}'
    params = [f'name="{_escape_string(menu.name)}"', f'description="{_escape_string(menu.description or "")}"', f'menuItems={items_str}']
    _write_constructor(f, var_name, 'Menu', params, menu)


def _write_record_details(f, var_name, details):
    """Write code for a RecordDetails component."""
    params = [f'name="{_escape_string(details.name)}"', f'description="{_escape_string(details.description or "")}"']
    _write_constructor(f, var_name, 'RecordDetails', params, details)
    if details.data_binding:
        _write_data_binding_assignment(f, var_name, details.data_binding)
        if details.fields:
            _write_guarded(f, f"{var_name}.fields = bind_class_members(domain_model, "
                              f'"{_escape_string(details.data_binding.domain_concept.name)}", '
                              f"{[field.name for field in details.fields]!r})")


def _write_data_list(f, var_name, data_list, created_vars, pending_button_events):
    """Write code for a DataList component."""
    # Write data sources first
    source_vars = []
    if hasattr(data_list, 'list_sources') and data_list.list_sources:
        for source_idx, source in enumerate(data_list.list_sources):
            source_var = f"{var_name}_source_{source_idx}"
            created_vars.add(source_var)
            source_name = _escape_string(getattr(source, "name", ""))
            f.write(f'{source_var} = DataSourceElement(name="{source_name}")\n')
            _update_data_source_element(f, source_var, source)
            source_vars.append(source_var)

    params = [f'name="{_escape_string(data_list.name)}"', f'description="{_escape_string(data_list.description or "")}"']
    if source_vars:
        params.append(f'list_sources={{{", ".join(source_vars)}}}')
    if data_list.layout != "cards":
        params.append(f'layout="{data_list.layout}"')
    if data_list.sort_direction != "asc":
        params.append(f'sort_direction="{data_list.sort_direction}"')
    _write_constructor(f, var_name, 'DataList', params, data_list)
    if data_list.data_binding:
        _write_data_binding_assignment(f, var_name, data_list.data_binding)
    _write_domain_fields(f, var_name, data_list,
                         ("title_field", "subtitle_field", "badge_field", "image_field", "sort_field"))
    if data_list.row_screen:
        pending_button_events.append((var_name, data_list))


def _write_line_chart(f, var_name, chart, created_vars=None):
    """Write code for a LineChart component."""
    if created_vars is None:
        created_vars = set()
    # Write series first
    series_vars = _write_series_list(f, var_name, getattr(chart, 'series', None), created_vars)

    params = [f'name="{_escape_string(chart.name)}"']
    if series_vars:
        params.append(f'series=[{", ".join(series_vars)}]')
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'line_width'):
        params.append(f'line_width={chart.line_width}')
    if hasattr(chart, 'show_grid'):
        params.append(f'show_grid={chart.show_grid}')
    if hasattr(chart, 'show_legend'):
        params.append(f'show_legend={chart.show_legend}')
    if hasattr(chart, 'show_tooltip'):
        params.append(f'show_tooltip={chart.show_tooltip}')
    if hasattr(chart, 'curve_type'):
        params.append(f'curve_type="{_escape_string(chart.curve_type)}"')
    if hasattr(chart, 'animate'):
        params.append(f'animate={chart.animate}')
    if hasattr(chart, 'legend_position'):
        params.append(f'legend_position="{_escape_string(chart.legend_position)}"')
    if hasattr(chart, 'grid_color'):
        params.append(f'grid_color="{_escape_string(chart.grid_color)}"')
    if hasattr(chart, 'dot_size'):
        params.append(f'dot_size={chart.dot_size}')

    _write_constructor(f, var_name, 'LineChart', params, chart)

    # Write top-level data binding if present (in addition to series-level bindings)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)


def _write_bar_chart(f, var_name, chart, created_vars=None):
    """Write code for a BarChart component."""
    if created_vars is None:
        created_vars = set()
    series_vars = _write_series_list(f, var_name, getattr(chart, 'series', None), created_vars)

    params = [f'name="{_escape_string(chart.name)}"']
    if series_vars:
        params.append(f'series=[{", ".join(series_vars)}]')
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'bar_width'):
        params.append(f'bar_width={chart.bar_width}')
    if hasattr(chart, 'orientation'):
        params.append(f'orientation="{_escape_string(chart.orientation)}"')
    if hasattr(chart, 'show_grid'):
        params.append(f'show_grid={chart.show_grid}')
    if hasattr(chart, 'show_legend'):
        params.append(f'show_legend={chart.show_legend}')
    if hasattr(chart, 'show_tooltip'):
        params.append(f'show_tooltip={chart.show_tooltip}')
    if hasattr(chart, 'stacked'):
        params.append(f'stacked={chart.stacked}')
    if hasattr(chart, 'animate'):
        params.append(f'animate={chart.animate}')
    if hasattr(chart, 'legend_position'):
        params.append(f'legend_position="{_escape_string(chart.legend_position)}"')
    if hasattr(chart, 'grid_color'):
        params.append(f'grid_color="{_escape_string(chart.grid_color)}"')
    if hasattr(chart, 'bar_gap'):
        params.append(f'bar_gap={chart.bar_gap}')

    _write_constructor(f, var_name, 'BarChart', params, chart)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)


def _write_pie_chart(f, var_name, chart, created_vars=None):
    """Write code for a PieChart component."""
    if created_vars is None:
        created_vars = set()
    series_vars = _write_series_list(f, var_name, getattr(chart, 'series', None), created_vars)

    params = [f'name="{_escape_string(chart.name)}"']
    if series_vars:
        params.append(f'series=[{", ".join(series_vars)}]')
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'show_legend'):
        params.append(f'show_legend={chart.show_legend}')
    if hasattr(chart, 'legend_position'):
        params.append(f'legend_position=Alignment.{chart.legend_position.name}')
    if hasattr(chart, 'show_labels'):
        params.append(f'show_labels={chart.show_labels}')
    if hasattr(chart, 'label_position'):
        params.append(f'label_position=Alignment.{chart.label_position.name}')
    if hasattr(chart, 'padding_angle'):
        params.append(f'padding_angle={chart.padding_angle}')
    if hasattr(chart, 'inner_radius'):
        params.append(f'inner_radius={chart.inner_radius}')
    if hasattr(chart, 'outer_radius'):
        params.append(f'outer_radius={chart.outer_radius}')
    if hasattr(chart, 'start_angle'):
        params.append(f'start_angle={chart.start_angle}')
    if hasattr(chart, 'end_angle'):
        params.append(f'end_angle={chart.end_angle}')

    _write_constructor(f, var_name, 'PieChart', params, chart)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)


def _write_radar_chart(f, var_name, chart, created_vars=None):
    """Write code for a RadarChart component."""
    if created_vars is None:
        created_vars = set()
    series_vars = _write_series_list(f, var_name, getattr(chart, 'series', None), created_vars)

    params = [f'name="{_escape_string(chart.name)}"']
    if series_vars:
        params.append(f'series=[{", ".join(series_vars)}]')
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'show_grid'):
        params.append(f'show_grid={chart.show_grid}')
    if hasattr(chart, 'show_tooltip'):
        params.append(f'show_tooltip={chart.show_tooltip}')
    if hasattr(chart, 'show_radius_axis'):
        params.append(f'show_radius_axis={chart.show_radius_axis}')
    if hasattr(chart, 'show_legend'):
        params.append(f'show_legend={chart.show_legend}')
    if hasattr(chart, 'legend_position'):
        params.append(f'legend_position="{_escape_string(chart.legend_position)}"')
    if hasattr(chart, 'dot_size'):
        params.append(f'dot_size={chart.dot_size}')
    if hasattr(chart, 'grid_type'):
        params.append(f'grid_type="{_escape_string(chart.grid_type)}"')
    if hasattr(chart, 'stroke_width'):
        params.append(f'stroke_width={chart.stroke_width}')

    _write_constructor(f, var_name, 'RadarChart', params, chart)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)


def _write_radial_bar_chart(f, var_name, chart, created_vars=None):
    """Write code for a RadialBarChart component."""
    if created_vars is None:
        created_vars = set()
    series_vars = _write_series_list(f, var_name, getattr(chart, 'series', None), created_vars)

    params = [f'name="{_escape_string(chart.name)}"']
    if series_vars:
        params.append(f'series=[{", ".join(series_vars)}]')
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'start_angle'):
        params.append(f'start_angle={chart.start_angle}')
    if hasattr(chart, 'end_angle'):
        params.append(f'end_angle={chart.end_angle}')
    if hasattr(chart, 'inner_radius'):
        params.append(f'inner_radius={chart.inner_radius}')
    if hasattr(chart, 'outer_radius'):
        params.append(f'outer_radius={chart.outer_radius}')
    if hasattr(chart, 'show_legend'):
        params.append(f'show_legend={chart.show_legend}')
    if hasattr(chart, 'legend_position'):
        params.append(f'legend_position="{_escape_string(chart.legend_position)}"')
    if hasattr(chart, 'show_tooltip'):
        params.append(f'show_tooltip={chart.show_tooltip}')

    _write_constructor(f, var_name, 'RadialBarChart', params, chart)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)


def _write_table(f, var_name, chart, pending_button_events):
    """Write code for a Table component."""
    params = [f'name="{_escape_string(chart.name)}"']
    if hasattr(chart, 'title') and chart.title:
        params.append(f'title="{_escape_string(chart.title)}"')
    if hasattr(chart, 'primary_color') and chart.primary_color:
        params.append(f'primary_color="{_escape_string(chart.primary_color)}"')
    if hasattr(chart, 'show_header'):
        params.append(f'show_header={chart.show_header}')
    if hasattr(chart, 'striped_rows'):
        params.append(f'striped_rows={chart.striped_rows}')
    if hasattr(chart, 'show_pagination'):
        params.append(f'show_pagination={chart.show_pagination}')
    if hasattr(chart, 'rows_per_page'):
        params.append(f'rows_per_page={chart.rows_per_page}')
    if hasattr(chart, 'action_buttons'):
        params.append(f'action_buttons={chart.action_buttons}')
    if not chart.searchable:
        params.append('searchable=False')
    if chart.sort_direction != "asc":
        params.append(f'sort_direction="{chart.sort_direction}"')
    # Write column objects before the Table constructor
    column_var_names = []
    if hasattr(chart, 'columns') and chart.columns:
        for i, col in enumerate(chart.columns):
            if not col:
                continue
            col_var = f'{var_name}_col_{i}'
            value_format = getattr(col, 'format', 'auto')
            format_param = f', format="{value_format}"' if value_format != 'auto' else ''
            if isinstance(col, FieldColumn):
                field_ref = col.field.name if hasattr(col.field, 'name') else str(col.field)
                # Reference the Property variable from the domain model.
                # The domain model builder names them ClassName_attributeName
                # after the class that *declares* the property, so resolve the
                # owner rather than the class the table is bound to. For an
                # inherited attribute the two differ, and naming it after the
                # binding emitted a reference to a variable that is never
                # defined: a table bound to Guest showed Person.id as Guest_id.
                owner = getattr(col.field, 'owner', None)
                binding = getattr(chart, 'data_binding', None)
                if owner is not None and getattr(owner, 'name', None):
                    field_var = attribute_var_name(owner.name, field_ref)
                elif binding and hasattr(binding, 'domain_concept') and binding.domain_concept:
                    field_var = attribute_var_name(binding.domain_concept.name, field_ref)
                else:
                    # Fallback: reference the property variable by bare name
                    field_var = identifier_part(field_ref)
                f.write(f'{col_var} = FieldColumn(label="{_escape_string(col.label)}", field={field_var}{format_param})\n')
            elif isinstance(col, LookupColumn):
                # path is an association end Property (defined inline in BinaryAssociation)
                # field is a Property on the target class
                path_name = col.path.name if hasattr(col.path, 'name') else str(col.path)
                field_name = col.field.name if hasattr(col.field, 'name') else str(col.field)
                # Resolve field: TargetClass_fieldName (e.g. Book_title)
                # Same owner rule as FieldColumn above: the property variable
                # is named after the class that declares the field, which is
                # not necessarily the association's target class.
                field_owner = getattr(col.field, 'owner', None)
                path_type = getattr(col.path, 'type', None)
                if field_owner is not None and getattr(field_owner, 'name', None):
                    field_ref = attribute_var_name(field_owner.name, field_name)
                elif path_type and hasattr(path_type, 'name'):
                    field_ref = attribute_var_name(path_type.name, field_name)
                else:
                    field_ref = identifier_part(field_name)
                # Path property lives inside a BinaryAssociation's ends, not as a standalone variable.
                # Generate a runtime lookup via domain_model.
                path_var = f'{col_var}_path'
                f.write(f'{path_var} = {_association_end_expr(col.path, path_name)}\n')
                f.write(f'{col_var} = LookupColumn(label="{_escape_string(col.label)}", path={path_var}, field={field_ref}{format_param})\n')
            elif isinstance(col, ExpressionColumn):
                f.write(f'{col_var} = ExpressionColumn(label="{_escape_string(col.label)}", expression="{_escape_string(col.expression)}"{format_param})\n')
            elif isinstance(col, str):
                # Legacy string columns — keep as-is
                column_var_names.append(f'"{_escape_string(col)}"')
                continue
            else:
                column_var_names.append(f'"{_escape_string(str(col))}"')
                continue
            column_var_names.append(col_var)

    if column_var_names:
        params.append(f'columns=[{", ".join(column_var_names)}]')

    _write_constructor(f, var_name, 'Table', params, chart)
    if hasattr(chart, 'data_binding') and chart.data_binding:
        _write_data_binding_assignment(f, var_name, chart.data_binding)
    _write_domain_fields(f, var_name, chart, ("sort_field",))
    if chart.row_screen:
        pending_button_events.append((var_name, chart))


def _write_container(f, var_name, container, created_vars, pending_button_events, variables=None):
    """Write code for a ViewContainer component."""
    # Write child elements first - preserve original order
    child_vars = []
    if hasattr(container, 'view_elements') and container.view_elements:
        # Sort by display_order first (JSON order), then by name
        sorted_children = sorted(container.view_elements, key=lambda e: (*display_order_key(e), e.name))
        for child in sorted_children:
            child_var = _write_component(f, child, created_vars, var_name, pending_button_events, variables)
            if child_var:
                child_vars.append(child_var)

    # Create ViewContainer with all params inline
    children_str = f'{{{", ".join(child_vars)}}}' if child_vars else 'set()'
    params = [f'name="{_escape_string(container.name)}"', f'description="{_escape_string(container.description or "")}"', f'view_elements={children_str}']
    _write_constructor(f, var_name, 'ViewContainer', params, container)
    # Layout is separate from Styling (ViewContainer has its own layout attribute)
    if hasattr(container, 'layout') and container.layout:
        layout_var = _write_layout(f, container.layout, created_vars, f"{var_name}_layout")
        f.write(f'{var_name}.layout = {layout_var}\n')


def _write_styling_object(f, styling_var, styling, created_vars):
    """Write code for a Styling object (Size, Position, Color, Layout).

    Returns the styling variable name. Does NOT assign to any component.
    """
    if styling_var in created_vars:
        return styling_var
    created_vars.add(styling_var)

    # Write Size, Position, Color objects
    size_var = f"{styling_var}_size"
    pos_var = f"{styling_var}_pos"
    color_var = f"{styling_var}_color"

    # Size
    if hasattr(styling, 'size') and styling.size:
        size_params = []
        if hasattr(styling.size, 'width') and styling.size.width:
            size_params.append(f'width="{_escape_string(styling.size.width)}"')
        if hasattr(styling.size, 'height') and styling.size.height:
            size_params.append(f'height="{_escape_string(styling.size.height)}"')
        if hasattr(styling.size, 'padding') and styling.size.padding:
            size_params.append(f'padding="{_escape_string(styling.size.padding)}"')
        if hasattr(styling.size, 'margin') and styling.size.margin:
            size_params.append(f'margin="{_escape_string(styling.size.margin)}"')
        if hasattr(styling.size, 'font_size') and styling.size.font_size:
            size_params.append(f'font_size="{_escape_string(styling.size.font_size)}"')
        if hasattr(styling.size, 'line_height') and styling.size.line_height:
            size_params.append(f'line_height="{_escape_string(styling.size.line_height)}"')
        if hasattr(styling.size, 'unit_size') and styling.size.unit_size:
            size_params.append(f'unit_size=UnitSize.{styling.size.unit_size.name}')
        # Typography
        for attr in ('font_weight', 'font_family', 'font_style', 'text_decoration', 'text_transform',
                      'letter_spacing', 'word_spacing', 'white_space', 'word_break'):
            val = getattr(styling.size, attr, None)
            if val:
                size_params.append(f'{attr}="{_escape_string(val)}"')
        # Min/max dimensions
        for attr in ('min_width', 'max_width', 'min_height', 'max_height'):
            val = getattr(styling.size, attr, None)
            if val:
                size_params.append(f'{attr}="{_escape_string(val)}"')
        # Per-side padding/margin
        for attr in ('padding_top', 'padding_right', 'padding_bottom', 'padding_left',
                      'margin_top', 'margin_right', 'margin_bottom', 'margin_left'):
            val = getattr(styling.size, attr, None)
            if val:
                size_params.append(f'{attr}="{_escape_string(val)}"')

        if size_params:
            f.write(f'{size_var} = Size({", ".join(size_params)})\n')
        else:
            f.write(f'{size_var} = Size()\n')
    else:
        f.write(f'{size_var} = Size()\n')

    # Position
    if hasattr(styling, 'position') and styling.position:
        pos_params = []
        if hasattr(styling.position, 'alignment') and styling.position.alignment:
            alignment_val = styling.position.alignment
            if hasattr(alignment_val, 'name'):
                pos_params.append(f'alignment=Alignment.{alignment_val.name}')
            elif isinstance(alignment_val, str):
                if 'Alignment.' in alignment_val:
                    enum_name = alignment_val.split('.')[-1]
                    pos_params.append(f'alignment=Alignment.{enum_name}')
                else:
                    alignment_map = {
                        'center': 'CENTER',
                        'left': 'LEFT',
                        'right': 'RIGHT',
                        'justify': 'JUSTIFY',
                        'top': 'TOP',
                        'bottom': 'BOTTOM'
                    }
                    mapped = alignment_map.get(alignment_val.lower())
                    if mapped:
                        pos_params.append(f'alignment=Alignment.{mapped}')
                    else:
                        pos_params.append(f'alignment="{_escape_string(alignment_val)}"')
        if hasattr(styling.position, 'top') and styling.position.top:
            pos_params.append(f'top="{_escape_string(styling.position.top)}"')
        if hasattr(styling.position, 'left') and styling.position.left:
            pos_params.append(f'left="{_escape_string(styling.position.left)}"')
        if hasattr(styling.position, 'right') and styling.position.right:
            pos_params.append(f'right="{_escape_string(styling.position.right)}"')
        if hasattr(styling.position, 'bottom') and styling.position.bottom:
            pos_params.append(f'bottom="{_escape_string(styling.position.bottom)}"')
        if hasattr(styling.position, 'z_index') and styling.position.z_index is not None:
            pos_params.append(f'z_index={styling.position.z_index}')
        if hasattr(styling.position, 'p_type') and styling.position.p_type:
            pos_params.append(f'p_type=PositionType.{styling.position.p_type.name}')
        # Display, overflow, effects
        for attr in ('display', 'overflow', 'overflow_x', 'overflow_y', 'visibility',
                      'cursor', 'box_sizing', 'transform', 'transition', 'animation', 'filter'):
            val = getattr(styling.position, attr, None)
            if val:
                pos_params.append(f'{attr}="{_escape_string(val)}"')

        if pos_params:
            f.write(f'{pos_var} = Position({", ".join(pos_params)})\n')
        else:
            f.write(f'{pos_var} = Position()\n')
    else:
        f.write(f'{pos_var} = Position()\n')

    # Color
    if hasattr(styling, 'color') and styling.color:
        color_params = []
        if hasattr(styling.color, 'background_color') and styling.color.background_color:
            color_params.append(f'background_color="{_escape_string(styling.color.background_color)}"')
        if hasattr(styling.color, 'text_color') and styling.color.text_color:
            color_params.append(f'text_color="{_escape_string(styling.color.text_color)}"')
        if hasattr(styling.color, 'border_color') and styling.color.border_color:
            color_params.append(f'border_color="{_escape_string(styling.color.border_color)}"')
        if hasattr(styling.color, 'opacity') and styling.color.opacity:
            color_params.append(f'opacity="{_escape_string(styling.color.opacity)}"')
        if hasattr(styling.color, 'line_color') and styling.color.line_color:
            color_params.append(f'line_color="{_escape_string(styling.color.line_color)}"')
        if hasattr(styling.color, 'bar_color') and styling.color.bar_color:
            color_params.append(f'bar_color="{_escape_string(styling.color.bar_color)}"')
        if hasattr(styling.color, 'color_palette') and styling.color.color_palette:
            color_params.append(f'color_palette="{_escape_string(styling.color.color_palette)}"')
        if hasattr(styling.color, 'primary_color') and styling.color.primary_color:
            color_params.append(f'primary_color="{_escape_string(styling.color.primary_color)}"')
        # Border, shadow, background extras
        for attr in ('border_radius', 'border_width', 'border_style', 'border',
                      'border_top', 'border_right', 'border_bottom', 'border_left',
                      'box_shadow', 'text_shadow',
                      'background_image', 'background_size', 'background_position', 'background_repeat'):
            val = getattr(styling.color, attr, None)
            if val:
                color_params.append(f'{attr}="{_escape_string(val)}"')

        if color_params:
            f.write(f'{color_var} = Color({", ".join(color_params)})\n')
        else:
            f.write(f'{color_var} = Color()\n')
    else:
        f.write(f'{color_var} = Color()\n')

    # Styling
    other_css = f', other_css={styling.other_css!r}' if styling.other_css else ''
    f.write(f'{styling_var} = Styling(size={size_var}, position={pos_var}, color={color_var}{other_css})\n')

    # Set layout if present
    if hasattr(styling, 'layout') and styling.layout:
        layout_var = _write_layout(f, styling.layout, created_vars, f"{styling_var}_layout")
        f.write(f'{styling_var}.layout = {layout_var}\n')

    return styling_var


def _write_styling(f, component_var, styling, created_vars):
    """Write code for Styling object and assign it to a component."""
    styling_var = f"{component_var}_styling"
    _write_styling_object(f, styling_var, styling, created_vars)
    # Assign styling to component
    f.write(f'{component_var}.styling = {styling_var}\n')


def _write_map_layer(f, layer_var, layer_comp, created_vars):
    """Write code for a single MapLayer (helper called from _write_map)."""
    params = [f'name="{_escape_string(layer_comp.name)}"']
    lt = getattr(layer_comp, "layer_type", None)
    if lt is not None:
        params.append(f"layer_type=MapLayerType.{lt.name}")

    f.write(f"{layer_var} = MapLayer({', '.join(params)})\n")
    created_vars.add(layer_var)

    if getattr(layer_comp, "styling", None):
        _write_styling(f, layer_var, layer_comp.styling, created_vars)

    # Data binding
    binding = getattr(layer_comp, "data_binding", None)
    if binding:
        _write_data_binding_assignment(f, layer_var, binding)

    # Re-attach field Property references from the bound domain class
    domain_name = _get_attr_name(getattr(binding, "domain_concept", None)) if binding else None
    if domain_name:
        _field_attrs = (
            ("latitude_field", getattr(layer_comp, "latitude_field", None)),
            ("longitude_field", getattr(layer_comp, "longitude_field", None)),
            ("label_field", getattr(layer_comp, "label_field", None)),
            ("weight_field", getattr(layer_comp, "weight_field", None)),
            ("geojson_field", getattr(layer_comp, "geojson_field", None)),
            ("value_field", getattr(layer_comp, "value_field", None)),
        )
        for attr_name, field_attr in _field_attrs:
            field_name = _get_attr_name(field_attr)
            if field_name:
                escaped_domain = _escape_string(domain_name)
                escaped_field = _escape_string(field_name)
                # domain_model may be absent when the GUI model is emitted
                # standalone, so the assignment is guarded and left unset.
                # Keep it to ONE call - see bind_domain_field.
                f.write("try:\n")
                f.write(
                    f"    {layer_var}.{attr_name} = "
                    f"bind_domain_field(domain_model, \"{escaped_domain}\", \"{escaped_field}\")\n"
                )
                f.write("except NameError:\n")
                f.write("    pass\n")


def _write_map(f, var_name, map_comp, created_vars):
    """Write code for a Map component and its layers."""
    params = [f'name="{_escape_string(map_comp.name)}"']
    if hasattr(map_comp, "title") and map_comp.title:
        params.append(f'title="{_escape_string(map_comp.title)}"')
    if hasattr(map_comp, "center_latitude") and map_comp.center_latitude is not None:
        params.append(f"center_latitude={map_comp.center_latitude}")
    if hasattr(map_comp, "center_longitude") and map_comp.center_longitude is not None:
        params.append(f"center_longitude={map_comp.center_longitude}")
    if hasattr(map_comp, "zoom") and map_comp.zoom is not None:
        params.append(f"zoom={map_comp.zoom}")
    if map_comp.fit_to_data is not None:
        params.append(f"fit_to_data={map_comp.fit_to_data}")

    # Preserve the concrete subclass (WorldMap / LocationMap) on round-trip
    _write_constructor(f, var_name, type(map_comp).__name__, params, map_comp)

    # Write each layer and collect variable names
    layer_var_names = []
    for idx, layer in enumerate(getattr(map_comp, "layers", None) or []):
        layer_var = f"{var_name}_layer_{idx}"
        _write_map_layer(f, layer_var, layer, created_vars)
        layer_var_names.append(layer_var)

    # Assign the layers list back to the map
    if layer_var_names:
        f.write(f"{var_name}.layers = [{', '.join(layer_var_names)}]\n")


def _write_agent_component(f, var_name, agent):
    """Write code for an AgentComponent."""
    params = [f'name="{_escape_string(agent.name)}"']
    params.append(f'description="{_escape_string(agent.description or "")}"')

    if hasattr(agent, 'agent_name') and agent.agent_name:
        params.append(f'agent_name="{_escape_string(agent.agent_name)}"')

    if hasattr(agent, 'agent_title') and agent.agent_title:
        params.append(f'agent_title="{_escape_string(agent.agent_title)}"')

    _write_constructor(f, var_name, 'AgentComponent', params, agent)


def _write_metric_card(f, var_name, card):
    """Write code for a MetricCard component."""
    params = [f'name="{_escape_string(card.name)}"']
    if hasattr(card, 'metric_title') and card.metric_title:
        params.append(f'metric_title="{_escape_string(card.metric_title)}"')
    if hasattr(card, 'format') and card.format:
        params.append(f'format="{_escape_string(card.format)}"')
    if hasattr(card, 'value_color') and card.value_color:
        params.append(f'value_color="{_escape_string(card.value_color)}"')
    if hasattr(card, 'value_size') and card.value_size:
        params.append(f'value_size={card.value_size}')
    if hasattr(card, 'show_trend'):
        params.append(f'show_trend={card.show_trend}')
    if hasattr(card, 'positive_color') and card.positive_color:
        params.append(f'positive_color="{_escape_string(card.positive_color)}"')
    if hasattr(card, 'negative_color') and card.negative_color:
        params.append(f'negative_color="{_escape_string(card.negative_color)}"')
    if hasattr(card, 'title') and card.title:
        params.append(f'title="{_escape_string(card.title)}"')
    if hasattr(card, 'primary_color') and card.primary_color:
        params.append(f'primary_color="{_escape_string(card.primary_color)}"')

    _write_constructor(f, var_name, 'MetricCard', params, card)
    if hasattr(card, 'data_binding') and card.data_binding:
        _write_data_binding_assignment(f, var_name, card.data_binding)


def _write_series_list(f, chart_var, series_list, created_vars):
    """Write code for a list of Series objects and return their variable names."""
    if not series_list:
        return []
    series_var_names = []
    for idx, series in enumerate(series_list):
        s_var = f"{chart_var}_series_{idx}"
        created_vars.add(s_var)

        # Write series data binding first if present
        binding_var_name = None
        if hasattr(series, 'data_binding') and series.data_binding:
            binding_var = f"{s_var}_binding"
            binding_var_name = _write_data_binding(f, binding_var, series.data_binding)

        # Write series styling if present (inline, without component assignment)
        styling_ref = "None"
        if hasattr(series, 'styling') and series.styling:
            styling_var = f"{s_var}_styling"
            _write_styling_object(f, styling_var, series.styling, created_vars)
            styling_ref = styling_var

        s_params = [f'name="{_escape_string(series.name)}"']
        label = getattr(series, 'label', None)
        s_params.append(f'label="{_escape_string(label)}"' if label else 'label=None')
        s_params.append(f'data_binding={binding_var_name if binding_var_name else "None"}')
        s_params.append(f'styling={styling_ref}')
        f.write(f'{s_var} = Series({", ".join(s_params)})\n')
        series_var_names.append(s_var)
    return series_var_names


def _write_data_binding(f, binding_var, binding):
    """Write code for a DataBinding object and return the variable name, or None."""
    if not binding:
        return None
    domain_name = _get_attr_name(getattr(binding, "domain_concept", None))
    binding_name = getattr(binding, "name", None)
    label_name = _get_attr_name(getattr(binding, "label_field", None))
    data_name = _get_attr_name(getattr(binding, "data_field", None))
    label_path = getattr(binding, "label_field_path", None)
    data_path = getattr(binding, "data_field_path", None)
    filter_expr = getattr(binding, "filter_expression", None)
    aggregation = getattr(binding, "aggregation", None)

    if not domain_name:
        f.write(f"# DataBinding for {binding_var} skipped: no domain concept specified.\n")
        return None

    # One guarded helper call - see bind_domain_field for why nothing is inlined.
    # The binding stays None when the helper or domain_model is absent (a GUI
    # model exported on its own) or the class is not in the domain model.
    binding_params = [f'"{_escape_string(domain_name)}"']
    if label_name:
        binding_params.append(f'label_field="{_escape_string(label_name)}"')
    if data_name:
        binding_params.append(f'data_field="{_escape_string(data_name)}"')
    if binding_name:
        binding_params.append(f'name="{_escape_string(binding_name)}"')
    if label_path:
        binding_params.append(f'label_field_path="{_escape_string(label_path)}"')
    if data_path:
        binding_params.append(f'data_field_path="{_escape_string(data_path)}"')
    if filter_expr:
        binding_params.append(f'filter_expression="{_escape_string(filter_expr)}"')
    if aggregation is not None:
        binding_params.append(f'aggregation="{aggregation.value}"')
    endpoint = binding.endpoint
    if endpoint:
        binding_params.append(f'endpoint="{_escape_string(endpoint)}"')
    if binding.context_end is not None:
        binding_params.append(f"context_end={_association_end_expr(binding.context_end, binding.context_end.name)}")
    if binding.group_by:
        binding_params.append(f'group_by="{binding.group_by}"')
    f.write(f"{binding_var} = None\n")
    f.write("try:\n")
    f.write(f"    {binding_var} = build_data_binding(domain_model, {', '.join(binding_params)})\n")
    f.write("except NameError:\n")
    f.write("    pass\n")
    return binding_var


def _write_data_binding_assignment(f, var_name, binding):
    """Write a DataBinding and assign it to var_name.data_binding."""
    binding_var = f"{var_name}_binding"
    result = _write_data_binding(f, binding_var, binding)
    if result:
        f.write(f"{var_name}.data_binding = {binding_var}\n")


def _update_data_source_element(f, var_name, source):
    domain_name = _get_attr_name(getattr(source, "dataSourceClass", None))
    field_names = [
        name
        for name in (
            _get_attr_name(field) for field in getattr(source, "fields", set())
        )
        if name
    ]
    extra_field_names = getattr(source, "field_names", None) or []
    for name in extra_field_names:
        if name and name not in field_names:
            field_names.append(name)

    label_name = (
        _get_attr_name(getattr(source, "label_field", None))
        or getattr(source, "label_field_name", None)
    )
    value_name = (
        _get_attr_name(getattr(source, "value_field", None))
        or getattr(source, "value_field_name", None)
    )

    if not any([domain_name, field_names, label_name, value_name]):
        return

    # The unresolved names first, so a model loaded without its domain model
    # keeps them; bind_data_source then adds the resolved class and properties.
    if field_names:
        f.write(f"{var_name}.field_names = {repr(field_names)}\n")
    if label_name:
        f.write(f"{var_name}.label_field_name = \"{_escape_string(label_name)}\"\n")
    if value_name:
        f.write(f"{var_name}.value_field_name = \"{_escape_string(value_name)}\"\n")
    if domain_name:
        source_params = [var_name, "domain_model", f'"{_escape_string(domain_name)}"']
        if field_names:
            source_params.append(f"field_names={repr(field_names)}")
        if label_name:
            source_params.append(f'label_field="{_escape_string(label_name)}"')
        if value_name:
            source_params.append(f'value_field="{_escape_string(value_name)}"')
        f.write("try:\n")
        f.write(f"    bind_data_source({', '.join(source_params)})\n")
        f.write("except NameError:\n")
        f.write("    pass\n")


def _write_layout(f, layout, created_vars, layout_var):
    """Write code for Layout object."""
    if layout_var in created_vars:
        return layout_var
    created_vars.add(layout_var)

    params = []
    if hasattr(layout, 'layout_type') and layout.layout_type:
        params.append(f'layout_type=LayoutType.{layout.layout_type.name}')
    if hasattr(layout, 'flex_direction') and layout.flex_direction:
        params.append(f'flex_direction="{_escape_string(layout.flex_direction)}"')
    if hasattr(layout, 'justify_content') and layout.justify_content:
        params.append(f'justify_content="{_escape_string(layout.justify_content)}"')
    if hasattr(layout, 'align_items') and layout.align_items:
        params.append(f'align_items="{_escape_string(layout.align_items)}"')
    if hasattr(layout, 'flex_wrap') and layout.flex_wrap:
        params.append(f'flex_wrap="{_escape_string(layout.flex_wrap)}"')
    if hasattr(layout, 'grid_template_columns') and layout.grid_template_columns:
        params.append(f'grid_template_columns="{_escape_string(layout.grid_template_columns)}"')
    if hasattr(layout, 'grid_template_rows') and layout.grid_template_rows:
        params.append(f'grid_template_rows="{_escape_string(layout.grid_template_rows)}"')
    if hasattr(layout, 'grid_gap') and layout.grid_gap:
        params.append(f'grid_gap="{_escape_string(layout.grid_gap)}"')
    if hasattr(layout, 'gap') and layout.gap:
        params.append(f'gap="{_escape_string(layout.gap)}"')
    # Flex item properties
    for attr in ('justify_items', 'flex', 'flex_grow', 'flex_shrink', 'flex_basis', 'order', 'align_self'):
        val = getattr(layout, attr, None)
        if val:
            params.append(f'{attr}="{_escape_string(val)}"')

    if params:
        f.write(f'{layout_var} = Layout({", ".join(params)})\n')
    else:
        f.write(f'{layout_var} = Layout()\n')

    return layout_var
