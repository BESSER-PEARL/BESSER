import re
from enum import Enum
from typing import Dict, List, Optional

from besser.BUML.metamodel.structural import NamedElement, Class, DomainModel, Property, Model, Element
from besser.BUML.metamodel.gui.style import Styling, Layout
from besser.BUML.metamodel.gui.binding import DataBinding

SORT_DIRECTIONS = ("asc", "desc")
LIST_LAYOUTS = ("cards", "list")
FORM_MODES = ("create", "edit")


def _require_optional(value, expected: type, attribute: str):
    """Return ``value`` when it is None or an ``expected`` instance, else raise a TypeError."""
    if value is not None and not isinstance(value, expected):
        raise TypeError(f"{attribute} must be an instance of {expected.__name__} or None")
    return value


def _require_choice(value: str, allowed: tuple[str, ...], attribute: str) -> str:
    """Return ``value`` when it is one of ``allowed``, else raise a ValueError."""
    if value not in allowed:
        raise ValueError(f"{attribute} must be one of {', '.join(allowed)}; got {value!r}")
    return value


# FileSourceType
class FileSourceType(Enum):
    """Represents the type of a file source.
    """
    FileSystem = "FileSystem"
    LocalStorage = "LocalStorage"
    DatabaseFileSystem = "DatabaseFileSystem"


# CollectionSourceType
class CollectionSourceType(Enum):
    """Represents the type of a collection source.
    """
    List = "List"
    Table = "Table"
    Tree = "Tree"
    Grid = "Grid"
    Array = "Array"
    Stack = "Stack"


# InputFieldType
class InputFieldType(Enum):
    """Represents the widget type of an InputField.

    Values are grouped by the kind of data they capture.  All original values are
    preserved for backward compatibility; new values add widget-level specificity
    required when agents generate forms programmatically.
    """
    # --- Text input widgets ---
    Text = "Text"                      # single-line text box
    TextArea = "TextArea"              # multi-line text box
    RichText = "RichText"              # WYSIWYG / rich-text editor
    Password = "Password"              # masked text
    Search = "Search"                  # search box with clear button
    Tags = "Tags"                      # tag / chip input (multi-value text)
    OTP = "OTP"                        # one-time-password / PIN code input
    Hidden = "Hidden"                  # hidden field (value not shown to user)

    # --- Formatted / validated text ---
    Email = "Email"
    URL = "URL"
    Tel = "Tel"

    # --- Numeric widgets ---
    Number = "Number"                  # numeric text box
    Slider = "Slider"                  # range slider
    Spinner = "Spinner"                # numeric stepper (up / down arrows)
    Rating = "Rating"                  # star or numeric rating (e.g. 1–5)
    Range = "Range"                    # kept for backward compatibility (= Slider)

    # --- Boolean widgets ---
    Checkbox = "Checkbox"              # single checkbox  (true / false)
    Toggle = "Toggle"                  # toggle / switch   (true / false)

    # --- Selection widgets ---
    Dropdown = "Dropdown"              # single-select dropdown
    RadioGroup = "RadioGroup"          # radio buttons (single selection)
    CheckboxGroup = "CheckboxGroup"    # checkbox list (multi-selection)
    MultiSelect = "MultiSelect"        # multi-select dropdown

    # --- Date / time widgets ---
    Date = "Date"                      # date picker
    Time = "Time"                      # time picker
    DateTime = "DateTime"              # combined date + time picker
    DateRange = "DateRange"            # date-range picker (start / end)

    # --- File widgets ---
    File = "File"                      # generic file upload
    ImageUpload = "ImageUpload"        # image-specific upload with preview

    # --- Miscellaneous ---
    Color = "Color"                    # colour picker


class SelectOption(Element):
    """A single selectable choice for Dropdown, RadioGroup, CheckboxGroup, or MultiSelect fields.

    Args:
        label (str): The human-readable text shown to the user.
        value (str): The underlying value sent on form submission.
    """

    def __init__(self, label: str, value: str):
        super().__init__()
        self.label = label
        self.value = value

    @property
    def label(self) -> str:
        """str: Display text shown to the user."""
        return self.__label

    @label.setter
    def label(self, label: str):
        self.__label = label

    @property
    def value(self) -> str:
        """str: Submitted value for this option."""
        return self.__value

    @value.setter
    def value(self, value: str):
        self.__value = value

    def __repr__(self):
        return f'SelectOption(label={self.label}, value={self.value})'


class AlertSeverity(Enum):
    """Visual severity level for an Alert component."""
    Info = "info"
    Success = "success"
    Warning = "warning"
    Error = "error"


class ButtonActionType(Enum):
    """Represents a button action type.
    """
    Navigate = "navigate"  # Navigate to another screen
    RunMethod = "run-method"  # Execute a class method
    Create = "create"  # Create entity instance
    Update = "update"  # Update entity instance
    Delete = "delete"  # Delete entity instance
    # Legacy action types (kept for backward compatibility)
    Add = "Add"
    ShowList = "Show List"
    OpenForm = "Open Form"
    SubmitForm = "Submit Form"
    Cancel = "Cancel"
    Save = "Save"
    Confirm = "Confirm"
    Search = "Search"
    Filter = "Filter"
    Sort = "Sort"
    Send = "Send"
    Share = "Share"
    Settings = "Settings"
    Back = "Back"
    Next = "Next"
    View = "View"
    Select = "Select"
    Login = "Login"
    Logout = "Sign Out"
    Help = "Help"
    About = "About"
    Exit = "Exit"
    Edit = "Edit"

class ButtonType(Enum):
    """Represents a button type.
    """
    RaisedButton = "Raised Button"
    TextButton = "Text Button"
    OutlinedButton = "Outlined Button"
    IconButton = "Icon Button"
    FloatingActionButton = "FloatingActionButton"
    DropdownButton = "Dropdown Button"
    ToggleButtons = "Toggle Buttons"
    iOSStyleButton = "iOS-style Button"
    CustomizableButton = "Customizable Button"

#DataSource
class DataSource(NamedElement):
    """Represents a data source.

    Args:
        name (str): The name of the data source.

    Attributes:
        name (str): The name of the data source.
    """

    def __init__(self, name: str):
        super().__init__(name)


    def __repr__(self):
        return f'DataSource({self.name})'

#DataSourceElement
class DataSourceElement(DataSource):
    """Represents a data source associated with a model element.

    Args:
        name (str): Display name of the data source.
        dataSourceClass (Class | None): Domain class backing the data source.
        fields (set[Property] | None): Subset of attributes included in the source.
        label_field (Property | None): Property used as label when rendering.
        value_field (Property | None): Property used as value when rendering.
        field_names (list[str] | None): Field names preserved when properties are unresolved.
        label_field_name (str | None): Label field name preserved when property is unresolved.
        value_field_name (str | None): Value field name preserved when property is unresolved.
    """

    def __init__(
        self,
        name: str,
        dataSourceClass: Class | None = None,
        fields: set[Property] | None = None,
        label_field: Property | None = None,
        value_field: Property | None = None,
        field_names: Optional[List[str]] = None,
        label_field_name: Optional[str] = None,
        value_field_name: Optional[str] = None,
    ):
        super().__init__(name)
        self.dataSourceClass = dataSourceClass
        self.fields = fields or set()
        self.field_names = field_names or []
        self.label_field = label_field
        self.value_field = value_field
        if label_field_name and not self.label_field_name:
            self.label_field_name = label_field_name
        if value_field_name and not self.value_field_name:
            self.value_field_name = value_field_name

    @property
    def dataSourceClass(self) -> Class | None:
        """Class | None: Get the class representing the data source."""
        return self.__dataSourceClass

    @dataSourceClass.setter
    def dataSourceClass(self, dataSourceClass: Class | None):
        """Assign the backing class for the data source."""
        self.__dataSourceClass = dataSourceClass

    @property
    def domain_concept(self) -> Class | None:
        """Alias to maintain backwards compatibility with older generators."""
        return self.dataSourceClass

    @domain_concept.setter
    def domain_concept(self, value: Class | None):
        self.dataSourceClass = value

    @property
    def fields(self) -> set[Property]:
        """set[Property]: Get the set of properties (fields) of the model element."""
        return self.__fields

    @fields.setter
    def fields(self, fields: set[Property] | None):
        """Set the subset of fields included in the data source."""
        if fields:
            normalized = set(fields)
            names = [field.name for field in normalized]
            if len(names) != len(set(names)):
                raise ValueError("A model element cannot have two fields with the same name.")
            self.__fields = normalized
            self.__field_names = names
        else:
            self.__fields = set()
            self.__field_names = []

    @property
    def field_names(self) -> List[str]:
        """List[str]: Names of fields kept when the domain model is unresolved."""
        return self.__field_names

    @field_names.setter
    def field_names(self, names: Optional[List[str]]):
        self.__field_names = list(names or [])

    @property
    def label_field(self) -> Property | None:
        """Property | None: Get the label field property."""
        return self.__label_field

    @label_field.setter
    def label_field(self, field: Property | None):
        self.__label_field = field
        self.__label_field_name = field.name if field is not None else getattr(self, "__label_field_name", None)

    @property
    def value_field(self) -> Property | None:
        """Property | None: Get the value field property."""
        return self.__value_field

    @value_field.setter
    def value_field(self, field: Property | None):
        self.__value_field = field
        self.__value_field_name = field.name if field is not None else getattr(self, "__value_field_name", None)

    @property
    def label_field_name(self) -> str | None:
        """str | None: Get the stored label field name."""
        return getattr(self, "__label_field_name", None)

    @label_field_name.setter
    def label_field_name(self, name: Optional[str]):
        self.__label_field_name = name

    @property
    def value_field_name(self) -> str | None:
        """str | None: Get the stored value field name."""
        return getattr(self, "__value_field_name", None)

    @value_field_name.setter
    def value_field_name(self, name: Optional[str]):
        self.__value_field_name = name

    def __repr__(self):
        return (
            f'DataSourceElement({self.name}, {self.dataSourceClass}, '
            f'fields={[field.name for field in self.fields]}, '
            f'label={self.label_field_name}, value={self.value_field_name})'
        )

#FileDataSource
class File(DataSource):
    """Represents a data source that is a file.

    Args:
        name (str): The name of the file data source.
        type (FileSourceType): The type of the file data source.

    Attributes:
        name (str): The name of the file data source.
        file_type (FileSourceType): The type of the file data source.
    """

    def __init__(self, name: str, file_type:FileSourceType):
        super().__init__(name)
        self.file_type: FileSourceType = file_type

    @property
    def file_type(self) -> FileSourceType:
        """FileSourceType: Get the type of the file data source."""
        return self.__file_type

    @file_type.setter
    def file_type(self, file_type: FileSourceType):
        """FileSourceType: Set the type of the file data source."""
        self.__file_type = file_type

    def __repr__(self):
        return f'File({self.name}, {self.file_type})'


#CollectionDataSource
class Collection(DataSource):
    """Represents a data source that is a collection.

    Args:
        name (str): The name of the collection data source.
        col_type (CollectionSourceType): The type of the collection data source.

    Attributes:
        name (str): The name of the collection data source.
        col_type (CollectionSourceType): The type of the collection data source.
    """
    def __init__(self, name: str, col_type: CollectionSourceType):
        super().__init__(name)
        self.col_type: CollectionSourceType = col_type

    @property
    def col_type(self) -> CollectionSourceType:
        """CollectionSourceType: Get the type of the collection data source."""
        return self.__col_type

    @col_type.setter
    def col_type(self, col_type: CollectionSourceType):
        """CollectionSourceType: Set the type of the collection data source."""
        self.__col_type = col_type

    def __repr__(self):
        return f'Collection({self.name}, {self.col_type})'

#ViewElement
class ViewElement(NamedElement):
    """
    Represents a view element with optional size, position, and color attributes.

    Args:
        name (str): The name of the view element.
        description (str): A brief description of the view element (optional).
        timestamp (datetime): Object creation datetime (default is current time).
        visibility (str, optional): Visibility scope (default: "public").
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).

    Attributes:
        name (str): The name of the view element.
        description (str): A brief description of the view element (optional).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        visibility (str): Visibility scope (default: "public").
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
        owner (ViewContainer | None): The container that owns this view element (if any).
        component_id (str | None): Original GrapesJS component ID for code generation fidelity.
        component_type (str | None): Original GrapesJS component type for code generation fidelity.
        tag_name (str | None): HTML tag name (e.g., "div", "button", "img").
        css_classes (list[str]): List of CSS class names applied to the component.
        custom_attributes (dict): Dictionary of custom HTML attributes.
        display_order (int): Order index from original JSON to preserve component sequence.
    """

    def __init__(
        self,
        name: str,
        description: str = "",
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        component_id: str = None,
        tag_name: str = None,
        css_classes: list = None,
        custom_attributes: dict = None,
        display_order: float = None,
        component_type: str = None,
        **kwargs,
    ):
        super().__init__(name, visibility=visibility, timestamp=timestamp)
        self.description: str = description
        self.styling: Styling = styling
        self._owner: "ViewContainer" = None
        self.component_id: str | None = component_id
        self.component_type: str | None = component_type
        self.tag_name: str | None = tag_name
        self.css_classes: list[str] = css_classes if css_classes is not None else []
        self.custom_attributes: dict = custom_attributes if custom_attributes is not None else {}
        self.display_order: float = display_order

    @property
    def description(self) -> str:
        """str: Get the description of the view element."""
        return self.__description

    @description.setter
    def description(self, description: str):
        """str: Set the description of the view element."""
        self.__description = description

    @property
    def styling(self) -> Styling:
        """Styling: Get the styling of the view element."""
        return self.__styling

    @styling.setter
    def styling(self, styling: Styling):
        """Styling: Set the styling of the view element."""
        self.__styling = styling


    @property
    def owner(self) -> "ViewContainer":
        """ViewContainer : Get the owner of the view element."""
        return self._owner

    @owner.setter
    def owner(self, owner: "ViewContainer"):
        """ViewContainer: Internal method for assigning the owner."""
        self._owner = owner

    def __repr__(self):
        return (
            "ViewElement("
            f"name={self.name}, description={self.description}, visibility={self.visibility}, "
            f"timestamp={self.timestamp}, styling={self.styling}"
            ")"
        )

#ViewComponent
class ViewComponent(ViewElement):
    """
    Represents a view component that extends a generic ViewElement.

    Args:
        name (str): The name of the view component.
        description (str): A brief description of the view component (optional).
        timestamp (datetime): Object creation datetime (default is current time).
        visibility (str, optional): The visibility scope (default: "public").
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
        data_binding (DataBinding | None, optional): The data binding configuration for the view component (if any).

    Attributes:
        name (str): The name of the view component.
        description (str): A brief description of the view component (optional).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        visibility (str): The visibility scope of the component.
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
        data_binding (DataBinding | None): The data binding configuration for the view component (if any).
    """

    def __init__(
        self,
        name: str,
        description: str = "",
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        data_binding: DataBinding = None,
        **kwargs,
    ):
        super().__init__(
            name,
            description=description,
            visibility=visibility,
            timestamp=timestamp,
            styling=styling,
            **kwargs,
        )
        self.data_binding: DataBinding = data_binding

    @property
    def data_binding(self) -> DataBinding:
        """DataBinding: Get the data binding of the view component."""
        return self.__data_binding

    @data_binding.setter
    def data_binding(self, data_binding: DataBinding):
        """DataBinding: Set the data binding of the view component."""
        self.__data_binding = data_binding

    def __repr__(self):
        return (
            f'ViewComponent({self.name}, description={self.description}, visibility={self.visibility}, '
            f'timestamp={self.timestamp}, styling={self.styling}, data_binding={self.data_binding})'
        )

#ViewContainer
class ViewContainer(ViewElement):
    """Represents a view container.

    Args:
        name (str): The name of the view container.
        description (str): The description of the view container.
        timestamp (datetime): Object creation datetime (default is current time).
        layout (Layout | None, optional): The layout settings of the container. Defaults to None.

    Attributes:
        name (str): The name of the view container.
        description (str): The description of the view container.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        layout (Layout | None): The layout settings of the container.
    """

    def __init__(
        self,
        name: str,
        description: str,
        view_elements: set[ViewElement],
        timestamp: int = None,
        layout: Layout = None,
        styling: Styling = None,
        **kwargs,
    ):
        super().__init__(
            name,
            description=description,
            timestamp=timestamp,
            styling=styling,
            **kwargs,
        )
        self.view_elements: set[ViewElement] = view_elements
        self.layout: Layout | None = layout  # Ensure layout is properly stored

    @property
    def view_elements(self) -> set[ViewElement]:
        """set[ViewComponent]: Get the set of view elements on the screen."""
        return self.__view_elements

    @view_elements.setter
    def view_elements(self, view_elements: set[ViewElement]):
        """set[ViewElement]: Set the set of view elements on the screen."""
        if view_elements is not None:
            names = [view_element.name for view_element in view_elements]
            if len(names) != len(set(names)):
                raise ValueError("A screen cannot have two elements with the same name.")
            for view_element in view_elements:
                view_element.owner = self
        self.__view_elements = view_elements

    @property
    def layout(self) -> Layout | None:
        """Layout | None: Get the layout settings of the container."""
        return self.__layout

    @layout.setter
    def layout(self, layout: Layout | None):
        """Layout | None: Set the layout settings of the container."""
        self.__layout = layout

    def __repr__(self):
        return (
            f"ViewContainer({self.name}, description={self.description}, timestamp={self.timestamp}, "
            f"view_elements={self.view_elements}, "
            f"layout={self.layout}, styling={self.styling})"
        )

#Screen
class Screen(ViewContainer):
    """Represents a screen.

    Args:
        name (str): The name of the screen.
        description (str): The description of the screen.
        timestamp (datetime): Object creation datetime (default is current time).
        view_elements (set[ViewElement]): The set of view elements on the screen.
        x_dpi (str): The X DPI (dots per inch) of the screen.
        y_dpi (str): The Y DPI (dots per inch) of the screen.
        screen_size (str): The size of the screen.
        is_main_page (bool): Indicates whether this screen is the main page.
        layout (Layout | None, optional): The layout settings (Defaults to None).
        record_class (Class | None, optional): The class of which this screen shows one
            record, addressed by ``<route_path>/:id`` (Defaults to None).

    Attributes:
        name (str): The name of the screen.
        description (str): The description of the screen.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        view_elements (set[ViewElement]): The set of view elements on the screen.
        x_dpi (str): The X DPI (dots per inch) of the screen.
        y_dpi (str): The Y DPI (dots per inch) of the screen.
        screen_size (str): The size of the screen.
        is_main_page (bool): wether this screen serves as the main page.
        layout (Layout | None, optional): The layout settings (Defaults to None)
        record_class (Class | None): The class of which this screen shows one record.
    """

    def __init__(
        self,
        name: str,
        description: str,
        view_elements: set[ViewElement],
        x_dpi: str = "",
        y_dpi: str = "",
        screen_size: str = "Medium",
        timestamp: int = None,
        is_main_page: bool = False,
        layout: Layout = None,
        styling: Styling = None,
        route_path: str | None = None,
        record_class: Class | None = None,
        **kwargs,
    ):
        super().__init__(
            name,
            description,
            view_elements,
            timestamp,
            layout,
            styling=styling,
            **kwargs,
        )
        self.x_dpi: str = x_dpi
        self.y_dpi: str = y_dpi
        self.screen_size: str = screen_size
        self.is_main_page: bool = is_main_page
        self.route_path = route_path or f"/{name}"
        self.record_class = record_class

    @property
    def x_dpi(self) -> str:
        """str: Get the X DPI (dots per inch) of the screen."""
        return self.__x_dpi

    @x_dpi.setter
    def x_dpi(self, x_dpi: str):
        """str: Set the X DPI (dots per inch) of the screen."""
        self.__x_dpi = x_dpi

    @property
    def y_dpi(self) -> str:
        """str: Get the Y DPI (dots per inch) of the screen."""
        return self.__y_dpi

    @y_dpi.setter
    def y_dpi(self, y_dpi: str):
        """str: Set the Y DPI (dots per inch) of the screen."""
        self.__y_dpi = y_dpi

    @property
    def screen_size(self) -> str:
        """str: Get the size of the screen."""
        return self.__screen_size

    @screen_size.setter
    def screen_size(self, screen_size: str):
        """str: Set the size of the screen.

        Raises:
            ValueError: If the size provided is not one of the allowed options: 'Small','Medium', 'Large', 'xLarge'
        """

        if screen_size not in ['Small', 'Medium', 'Large', 'xLarge']:
            raise ValueError("Invalid value of screen size")

        self.__screen_size = screen_size

    @property
    def route_path(self) -> str:
        """str: Get the route path for the screen."""
        return self.__route_path

    @route_path.setter
    def route_path(self, route_path: str | None):
        """str: Set the route path for the screen."""
        if not route_path:
            route_path = f"/{self.name}"
        self.__route_path = route_path

    @property
    def is_main_page(self) -> bool:
        """bool: Get whether the screen is main page."""
        return self.__is_main_page

    @is_main_page.setter
    def is_main_page(self, is_main_page: bool):
        """bool: Set whether the screen is main page."""
        self.__is_main_page = is_main_page

    @property
    def record_class(self) -> Class | None:
        """Class | None: Get the class of which the screen shows one record."""
        return self.__record_class

    @record_class.setter
    def record_class(self, record_class: Class | None):
        """Class | None: Set the class of which the screen shows one record.

        Raises:
            TypeError: If the value is neither a Class nor None.
        """
        self.__record_class = _require_optional(record_class, Class, "record_class")

    def __repr__(self):
        return (
            f"Screen({self.name}, description={self.description}, {self.x_dpi}, {self.y_dpi}, "
            f"{self.screen_size}, route_path={self.route_path}, timestamp={self.timestamp}, "
            f"{self.view_elements}, {self.is_main_page})"
        )

#Module
class Module(NamedElement):
    """Represents a module.

    Args:
        name (str): name (str): The name of the module.
        description (str): The description of the input field.
        screens (set[Screen]): The set of screens contained in the module.

    Attributes:
        name (str): name (str): The name of the module.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        screens (set[Screen]): The set of screens contained in the module.
    """

    def __init__(self, name: str, screens: set[Screen], visibility: str = "public", timestamp: int = None):
        super().__init__(name, visibility=visibility, timestamp=timestamp)
        self.screens: set[Screen] = screens

    @property
    def screens(self) -> set[Screen]:
        """set[Screen]: Get the set of screens contained."""
        return self.__screens

    @screens.setter
    def screens(self, screens: set[Screen]):
        """set[Screen]: Set the set of screens contained."""
        if screens is not None:
            names = [screen.name for screen in screens]
            if len(names) != len(set(names)):
                raise ValueError("A module cannot have two screens with the same name.")
        self.__screens = screens

    def __repr__(self):
        return f'Module({self.name}, {self.screens}, {self.visibility}, timestamp={self.timestamp})'

class RecordCollection(ViewComponent):
    """What components listing the records of their data binding share (``Table``, ``DataList``).

    Args:
        row_screen (Screen | None): The record page a click on a record opens.
        sort_field (Property | None): The attribute the records are first sorted by.
        sort_direction (str): ``"asc"`` or ``"desc"`` (default: ``"asc"``).
    """

    def __init__(self, *args, row_screen: Screen | None = None, sort_field: Property | None = None,
                 sort_direction: str = "asc", **kwargs):
        super().__init__(*args, **kwargs)
        self.row_screen = row_screen
        self.sort_field = sort_field
        self.sort_direction = sort_direction

    @property
    def row_screen(self) -> Screen | None:
        """Screen | None: Get the record page a click on a record opens."""
        return self.__row_screen

    @row_screen.setter
    def row_screen(self, row_screen: Screen | None):
        """Screen | None: Set the record page a click on a record opens."""
        self.__row_screen = _require_optional(row_screen, Screen, "row_screen")

    @property
    def sort_field(self) -> Property | None:
        """Property | None: Get the attribute the records are first sorted by."""
        return self.__sort_field

    @sort_field.setter
    def sort_field(self, sort_field: Property | None):
        """Property | None: Set the attribute the records are first sorted by."""
        self.__sort_field = _require_optional(sort_field, Property, "sort_field")

    @property
    def sort_direction(self) -> str:
        """str: Get the direction of the first sort, ``"asc"`` or ``"desc"``."""
        return self.__sort_direction

    @sort_direction.setter
    def sort_direction(self, sort_direction: str):
        """str: Set the direction of the first sort.

        Raises:
            ValueError: If the value is neither ``"asc"`` nor ``"desc"``.
        """
        self.__sort_direction = _require_choice(sort_direction, SORT_DIRECTIONS, "sort_direction")


# DataList lists named data sources, or the records of its data binding
class DataList(RecordCollection):
    """Represents a list: of named data sources, or of the records of its ``data_binding`` as cards or rows.

    ``row_screen``, ``sort_field`` and ``sort_direction`` are those of :class:`RecordCollection`.

    Args:
        name (str): The name of the list.
        timestamp (datetime): Object creation datetime (default is current time).
        list_sources (set[DataSource]): The set of data sources associated with the list.
        styling (Styling, optional): The styling configuration, which includes size, position, and color settings (default: None).
        layout (str): How the records are shown, ``"cards"`` or ``"list"`` (default: ``"cards"``).
        title_field (Property | None): The attribute shown as a record's title.
        subtitle_field (Property | None): The attribute shown under the title.
        badge_field (Property | None): The attribute shown as a badge.
        image_field (Property | None): The attribute holding the address of a record's picture.
        searchable (bool): Whether the records have a search box above them (default: False).

    Attributes:
        name (str): The name of the list.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        list_sources (set[DataSource]): The set of data sources associated with the list.
        styling (Styling, optional): The styling configuration, which includes size, position, and color settings (default: None).
        layout (str): How the records are shown, ``"cards"`` or ``"list"``.
        title_field (Property | None): The attribute shown as a record's title.
        subtitle_field (Property | None): The attribute shown under the title.
        badge_field (Property | None): The attribute shown as a badge.
        image_field (Property | None): The attribute holding the address of a record's picture.
        searchable (bool): Whether the records have a search box above them.
    """

    def __init__(self, name: str, description: str = "", list_sources: set[DataSource] = None, visibility: str = "public",
                 timestamp: int = None, styling: Styling = None, layout: str = "cards", title_field: Property | None = None,
                 subtitle_field: Property | None = None, badge_field: Property | None = None,
                 image_field: Property | None = None, searchable: bool = False, **kwargs):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.list_sources: set[DataSource] = list_sources if list_sources is not None else set()
        self.layout = layout
        self.title_field = title_field
        self.subtitle_field = subtitle_field
        self.badge_field = badge_field
        self.image_field = image_field
        self.searchable = searchable

    @property
    def list_sources(self) -> set[DataSource]:
        """set[DataSource]: Get the set of data sources associated with the list."""
        return self.__list_sources

    @list_sources.setter
    def list_sources(self, list_sources: set[DataSource]):
        """set[DataSource]: Set the set of data sources associated with the list."""
        if list_sources is not None:
            names = [data_source.name for data_source in list_sources]
            if len(names) != len(set(names)):
                raise ValueError("A list cannot have two items with the same name.")
        self.__list_sources = list_sources

    @property
    def layout(self) -> str:
        """str: Get how the records are shown, ``"cards"`` or ``"list"``."""
        return self.__layout

    @layout.setter
    def layout(self, layout: str):
        """str: Set how the records are shown.

        Raises:
            ValueError: If the value is neither ``"cards"`` nor ``"list"``.
        """
        self.__layout = _require_choice(layout, LIST_LAYOUTS, "layout")

    @property
    def title_field(self) -> Property | None:
        """Property | None: Get the attribute shown as a record's title."""
        return self.__title_field

    @title_field.setter
    def title_field(self, title_field: Property | None):
        """Property | None: Set the attribute shown as a record's title."""
        self.__title_field = _require_optional(title_field, Property, "title_field")

    @property
    def subtitle_field(self) -> Property | None:
        """Property | None: Get the attribute shown under the title."""
        return self.__subtitle_field

    @subtitle_field.setter
    def subtitle_field(self, subtitle_field: Property | None):
        """Property | None: Set the attribute shown under the title."""
        self.__subtitle_field = _require_optional(subtitle_field, Property, "subtitle_field")

    @property
    def badge_field(self) -> Property | None:
        """Property | None: Get the attribute shown as a badge."""
        return self.__badge_field

    @badge_field.setter
    def badge_field(self, badge_field: Property | None):
        """Property | None: Set the attribute shown as a badge."""
        self.__badge_field = _require_optional(badge_field, Property, "badge_field")

    @property
    def image_field(self) -> Property | None:
        """Property | None: Get the attribute holding the address of a record's picture."""
        return self.__image_field

    @image_field.setter
    def image_field(self, image_field: Property | None):
        """Property | None: Set the attribute holding the address of a record's picture."""
        self.__image_field = _require_optional(image_field, Property, "image_field")

    @property
    def searchable(self) -> bool:
        """bool: Get whether the records have a search box above them."""
        return self.__searchable

    @searchable.setter
    def searchable(self, searchable: bool):
        """bool: Set whether the records have a search box above them."""
        self.__searchable = bool(searchable)

    def __repr__(self):
        return f'DataList({self.name}, {self.description}, {self.list_sources}, {self.visibility}, {self.timestamp}, {self.styling})'

# RecordDetails is a type of ViewComponent
class RecordDetails(ViewComponent):
    """Shows fields of the open record of a page, read-only (see ``Screen.record_class``).

    Args:
        name (str): The name of the component.
        description (str): The description of the component.
        fields (list[Property] | None): The attributes or association ends shown, in order.

    Attributes:
        name (str): The name of the component.
        description (str): The description of the component.
        fields (list[Property]): The attributes or association ends shown, in order.
        data_binding (DataBinding | None): Inherited; its domain concept is the class of the record.
    """

    def __init__(self, name: str, description: str = "", fields: list[Property] | None = None, **kwargs):
        super().__init__(name, description, **kwargs)
        self.fields = fields

    @property
    def fields(self) -> list[Property]:
        """list[Property]: Get the attributes or association ends shown, in order."""
        return self.__fields

    @fields.setter
    def fields(self, fields: list[Property] | None):
        """list[Property]: Set the attributes or association ends shown, in order (None becomes empty).

        Raises:
            TypeError: If an entry is not a Property.
        """
        fields = list(fields or [])
        if not all(isinstance(field, Property) for field in fields):
            raise TypeError("fields must contain only instances of Property")
        self.__fields = fields

    def __repr__(self):
        return f'RecordDetails({self.name}, fields={[field.name for field in self.fields]})'

# Button is a type of ViewComponent
class Button(ViewComponent):
    """
    Represents a button component and encapsulates specific properties of a button, such as its name and label.

    Args:
        name (str): The name of the button.
        description (str): The description of the button.
        label (str): The display label of the button.
        buttonType (ButtonType): The visual type of the button.
        actionType (ButtonActionType): The action performed when clicked.
        targetScreen (Screen | None): Target screen for navigation actions.
        target_url (str | None): Address the button opens instead of a screen of the app
            (``https:``, ``http:`` or ``mailto:``).
        content (list[ViewComponent]): What the button shows instead of its label when it holds more than
            text, such as an icon, in the order it is shown.
        method_btn (Method | None): The actual Method object to execute (Run Method action).
        entity_class (Class | None): Target class for CRUD operations (Create/Update/Delete actions).
        instance_source (ViewComponent | str | None): Table/component providing instance data, or component ID.
        is_instance_method (bool): Whether the method is an instance method (has self parameter).
        confirmation_required (bool): Whether to show confirmation dialog before action.
        confirmation_message (str | None): Custom confirmation message text.
        timestamp (int | None): Creation timestamp.
        visibility (str): Visibility level.
        styling (Styling | None): Visual styling configuration.
    """

    def __init__(self, name: str, description: str, label: str, buttonType: ButtonType, actionType: ButtonActionType,
                 targetScreen: Screen = None, method_btn = None,
                 entity_class: Class = None, instance_source = None, is_instance_method: bool = False,
                 confirmation_required: bool = False, confirmation_message: str = None,
                 timestamp: int = None, visibility: str = "public", styling: Styling = None,
                 # Legacy parameters (kept for backward compatibility)
                 method_entity: Class = None, method_entity_id = None, method_parameters: dict = None,
                 method_class: Class = None, method_name: str = None, method = None,
                 target_url: str = None, content: list["ViewComponent"] = None, **kwargs):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.label = label
        self.content = content
        self.buttonType = buttonType
        self.actionType = actionType
        self.targetScreen = targetScreen
        self.target_url = target_url
        # Method execution properties
        self.method_btn = method_btn or method  # Support new name and legacy 'method'
        # CRUD properties
        self.entity_class = entity_class
        # Instance source can be ViewComponent object or string ID
        self.instance_source = instance_source or method_entity_id  # Support both old and new names
        # Other properties
        self.is_instance_method = is_instance_method
        self.confirmation_required = confirmation_required
        self.confirmation_message = confirmation_message
        # Legacy support (kept for backward compatibility but not used in new code)
        self._method_class = method_class or method_entity
        self._method_name = method_name
        self._method_parameters = method_parameters or {}

    @property
    def label(self) -> str:
        return self.__label

    @label.setter
    def label(self, label: str):
        self.__label = label

    @property
    def content(self) -> list["ViewComponent"]:
        """list[ViewComponent]: What the button shows instead of its label, such as an icon and words."""
        return self.__content

    @content.setter
    def content(self, content: Optional[list["ViewComponent"]]):
        self.__content = list(content or [])

    @property
    def buttonType(self) -> ButtonType:
        return self.__buttonType

    @buttonType.setter
    def buttonType(self, buttonType: ButtonType):
        self.__buttonType = buttonType

    @property
    def actionType(self) -> ButtonActionType:
        return self.__actionType

    @actionType.setter
    def actionType(self, actionType: ButtonActionType):
        self.__actionType = actionType

    @property
    def target_url(self) -> Optional[str]:
        """str | None: The address the button opens instead of a screen of the app."""
        return self.__target_url

    @target_url.setter
    def target_url(self, target_url: Optional[str]):
        """
        Set the address the button opens.

        Raises:
            ValueError: If it is not an ``https:``, ``http:`` or ``mailto:`` address.
        """
        if target_url and not target_url.lower().startswith(("https://", "http://", "mailto:")):
            raise ValueError(f"A button opens an https:, http: or mailto: address, not {target_url!r}.")
        self.__target_url = target_url or None

    @property
    def targetScreen(self) -> Screen:
        return self.__targetScreen

    @targetScreen.setter
    def targetScreen(self, targetScreen: Screen):
        if self.actionType == ButtonActionType.Navigate:
            if targetScreen is not None and not isinstance(targetScreen, Screen):
                print("Error: For 'Navigate' actionType, targetScreen must be a Screen object.")
        self.__targetScreen = targetScreen

    @property
    def method_btn(self):
        """Get the actual Method object to execute."""
        return self.__method_btn

    @method_btn.setter
    def method_btn(self, method_btn):
        """Set the actual Method object to execute."""
        self.__method_btn = method_btn

    @property
    def entity_class(self) -> Class:
        """Get the target class for CRUD operations."""
        return self.__entity_class

    @entity_class.setter
    def entity_class(self, entity_class: Class):
        """Set the target class for CRUD operations."""
        self.__entity_class = entity_class

    @property
    def instance_source(self):
        """Get the component providing instance data (ViewComponent object or string ID)."""
        return self.__instance_source

    @instance_source.setter
    def instance_source(self, instance_source):
        """Set the component providing instance data (ViewComponent object or string ID)."""
        self.__instance_source = instance_source

    @property
    def method_entity_id(self):
        """Legacy alias for instance_source."""
        return self.__instance_source

    @method_entity_id.setter
    def method_entity_id(self, method_entity_id):
        """Legacy alias for instance_source."""
        self.__instance_source = method_entity_id

    @property
    def confirmation_required(self) -> bool:
        """Check if confirmation is required before executing action."""
        return self.__confirmation_required

    @confirmation_required.setter
    def confirmation_required(self, confirmation_required: bool):
        """Set whether confirmation is required."""
        self.__confirmation_required = confirmation_required

    @property
    def confirmation_message(self) -> str:
        """Get the confirmation message text."""
        return self.__confirmation_message

    @confirmation_message.setter
    def confirmation_message(self, confirmation_message: str):
        """Set the confirmation message text."""
        self.__confirmation_message = confirmation_message

    @property
    def is_instance_method(self) -> bool:
        """Check if the method is an instance method (has self parameter)."""
        return self.__is_instance_method

    @is_instance_method.setter
    def is_instance_method(self, is_instance_method: bool):
        """Set whether the method is an instance method."""
        self.__is_instance_method = is_instance_method

    def __repr__(self):
        return (
            f'Button({self.name}, {self.label}, {self.description}, {self.visibility}, '
            f'{self.timestamp}, {self.label}, {self.buttonType}, {self.actionType}, {self.styling})'
        )


class Link(ViewComponent):
    """Represents a hyperlink component."""

    def __init__(
        self,
        name: str,
        description: str,
        label: str = "",
        url: Optional[str] = None,
        target: Optional[str] = None,
        rel: Optional[str] = None,
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        **kwargs,
    ):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.label = label
        self.url = url
        self.target = target
        self.rel = rel

    @property
    def label(self) -> str:
        return self.__label

    @label.setter
    def label(self, value: str):
        self.__label = value or ""

    @property
    def url(self) -> Optional[str]:
        return self.__url

    @url.setter
    def url(self, value: Optional[str]):
        self.__url = value

    @property
    def target(self) -> Optional[str]:
        return self.__target

    @target.setter
    def target(self, value: Optional[str]):
        self.__target = value

    @property
    def rel(self) -> Optional[str]:
        return self.__rel

    @rel.setter
    def rel(self, value: Optional[str]):
        self.__rel = value

    def __repr__(self):
        return f'Link({self.name}, label={self.label}, url={self.url}, target={self.target})'


class EmbeddedContent(ViewComponent):
    """Represents embedded content such as iframes or maps."""

    def __init__(
        self,
        name: str,
        description: str,
        source: Optional[str] = None,
        content_type: Optional[str] = None,
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        extra_props: Optional[Dict[str, str]] = None,
        **kwargs,
    ):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.source = source
        self.content_type = content_type
        self.extra_props = extra_props

    @property
    def source(self) -> Optional[str]:
        return self.__source

    @source.setter
    def source(self, value: Optional[str]):
        self.__source = value

    @property
    def content_type(self) -> Optional[str]:
        return self.__content_type

    @content_type.setter
    def content_type(self, value: Optional[str]):
        self.__content_type = value

    @property
    def extra_props(self) -> Dict[str, str]:
        return self.__extra_props

    @extra_props.setter
    def extra_props(self, props: Optional[Dict[str, str]]):
        self.__extra_props = {str(k): str(v) for k, v in (props or {}).items() if v is not None}

    def __repr__(self):
        return (
            f'EmbeddedContent({self.name}, source={"set" if self.source else None}, '
            f"content_type={self.content_type}, extra_props={bool(self.extra_props)})"
        )


# Image is a type of ViewComponent
class Image(ViewComponent):
    """Represents an image component and encapsulates image-specific properties.

    Args:
        name (str): The name of the image.
        description (str): The description of the image.
        timestamp (datetime): Object creation datetime (default is current time).
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
        source (str | None): Raw URI/base64 string representing the image source.

    Attributes:
        name (str): The name of the image.
        description (str): The description of the image.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
        source (str | None): Raw URI/base64 string representing the image source.
    """

    def __init__(
        self,
        name: str,
        description: str,
        timestamp: int = None,
        styling: Styling = None,
        source: str | None = None,
        **kwargs,
    ):
        super().__init__(
            name,
            description,
            timestamp=timestamp,
            styling=styling,
            **kwargs,
        )
        self.source = source

    @property
    def source(self) -> str | None:
        return self.__source

    @source.setter
    def source(self, value: str | None):
        self.__source = value

    def __repr__(self):
        return f'Image({self.name},{self.description}, {self.timestamp}, {self.styling}, source={"set" if self.source else None})'


# InputField is a type of ViewComponent
class InputField(ViewComponent):
    """Represents an input field component.

    Args:
        name (str): The name of the input field.
        description (str): The description of the input field.
        field_type (InputFieldType): The widget type of the input field.
        label (str): Human-readable label shown above or beside the field.
        placeholder (str): Hint text displayed inside the widget when empty.
        required (bool): Whether the field must be filled before form submission.
        default_value (str | None): Pre-filled value shown when the form loads.
        options (list[SelectOption] | None): Choices for Dropdown / RadioGroup /
            CheckboxGroup / MultiSelect fields.
        min_value (float | None): Minimum allowed value for numeric, Slider, or date fields.
        max_value (float | None): Maximum allowed value for numeric, Slider, or date fields.
        step (float | None): Increment size for Slider and Spinner fields.
        help_text (str | None): Explanatory text rendered below the field.
        disabled (bool): Whether the field is visible but non-interactive.
        readonly (bool): Whether the field value is shown but cannot be edited.
        multiple (bool): Whether multiple values can be selected (File / MultiSelect).
        rows (int | None): Number of text lines a TextArea shows.
        accept (str | None): File types a File field offers, as in HTML (``"image/*,.pdf"``).
        validationRules (str): Free-text validation rules (legacy).
        timestamp (int | None): Creation timestamp.
        visibility (str): Visibility scope.
        styling (Styling | None): Visual styling configuration.
    """

    def __init__(
        self,
        name: str,
        description: str,
        field_type: InputFieldType,
        label: str = "",
        placeholder: str = "",
        required: bool = False,
        default_value: str | None = None,
        options: "list[SelectOption] | None" = None,
        min_value: float | None = None,
        max_value: float | None = None,
        step: float | None = None,
        help_text: str | None = None,
        disabled: bool = False,
        readonly: bool = False,
        multiple: bool = False,
        timestamp: int = None,
        validationRules: str = None,
        visibility: str = "public",
        styling: Styling = None,
        rows: int | None = None,
        accept: str | None = None,
        **kwargs,
    ):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.field_type: InputFieldType = field_type
        self.label: str = label
        self.placeholder: str = placeholder
        self.required: bool = required
        self.default_value: str | None = default_value
        self.options: list = options if options is not None else []
        self.min_value: float | None = min_value
        self.max_value: float | None = max_value
        self.step: float | None = step
        self.help_text: str | None = help_text
        self.disabled: bool = disabled
        self.readonly: bool = readonly
        self.multiple: bool = multiple
        self.rows: int | None = rows
        self.accept: str | None = accept
        self.validationRules: str = validationRules

    @property
    def field_type(self) -> InputFieldType:
        """InputFieldType: Get the widget type of the input field."""
        return self.__field_type

    @field_type.setter
    def field_type(self, field_type: InputFieldType):
        self.__field_type = field_type

    @property
    def label(self) -> str:
        """str: Human-readable label for the field."""
        return self.__label

    @label.setter
    def label(self, label: str):
        self.__label = label or ""

    @property
    def placeholder(self) -> str:
        """str: Hint text shown inside the widget when empty."""
        return self.__placeholder

    @placeholder.setter
    def placeholder(self, placeholder: str):
        self.__placeholder = placeholder or ""

    @property
    def required(self) -> bool:
        """bool: Whether the field must be filled before submission."""
        return self.__required

    @required.setter
    def required(self, required: bool):
        self.__required = bool(required)

    @property
    def default_value(self) -> str | None:
        """str | None: Pre-filled value when the form loads."""
        return self.__default_value

    @default_value.setter
    def default_value(self, default_value: str | None):
        self.__default_value = default_value

    @property
    def options(self) -> list:
        """list[SelectOption]: Choices for selection-type fields."""
        return self.__options

    @options.setter
    def options(self, options):
        self.__options = list(options) if options is not None else []

    @property
    def min_value(self) -> float | None:
        """float | None: Minimum allowed value."""
        return self.__min_value

    @min_value.setter
    def min_value(self, min_value: float | None):
        self.__min_value = min_value

    @property
    def max_value(self) -> float | None:
        """float | None: Maximum allowed value."""
        return self.__max_value

    @max_value.setter
    def max_value(self, max_value: float | None):
        self.__max_value = max_value

    @property
    def step(self) -> float | None:
        """float | None: Increment for Slider / Spinner fields."""
        return self.__step

    @step.setter
    def step(self, step: float | None):
        self.__step = step

    @property
    def help_text(self) -> str | None:
        """str | None: Explanatory text below the field."""
        return self.__help_text

    @help_text.setter
    def help_text(self, help_text: str | None):
        self.__help_text = help_text

    @property
    def disabled(self) -> bool:
        """bool: Whether the field is visible but non-interactive."""
        return self.__disabled

    @disabled.setter
    def disabled(self, disabled: bool):
        self.__disabled = bool(disabled)

    @property
    def readonly(self) -> bool:
        """bool: Whether the field value is shown but not editable."""
        return self.__readonly

    @readonly.setter
    def readonly(self, readonly: bool):
        self.__readonly = bool(readonly)

    @property
    def multiple(self) -> bool:
        """bool: Whether multiple values are allowed."""
        return self.__multiple

    @multiple.setter
    def multiple(self, multiple: bool):
        self.__multiple = bool(multiple)

    @property
    def rows(self) -> int | None:
        """int | None: Number of text lines a TextArea shows."""
        return self.__rows

    @rows.setter
    def rows(self, rows: int | None):
        self.__rows = rows

    @property
    def accept(self) -> str | None:
        """str | None: File types a File field offers."""
        return self.__accept

    @accept.setter
    def accept(self, accept: str | None):
        self.__accept = accept

    @property
    def validationRules(self) -> str:
        """str: Validation rules for the input field."""
        return self.__validationRules

    @validationRules.setter
    def validationRules(self, validationRules: str):
        self.__validationRules = validationRules

    def __repr__(self):
        return (
            f'InputField({self.name}, {self.description}, {self.field_type}, '
            f'label={self.label!r}, required={self.required}, '
            f'{self.timestamp}, {self.validationRules}, {self.visibility}, {self.styling})'
        )

# Form is a ViewComponent that also contains other elements
class Form(ViewComponent, ViewContainer):
    """Represents a form component.

    ``view_elements`` is the content of the form as it is drawn: headings, layout containers, its
    input fields in their places and its buttons. A form without content shows its ``inputFields``
    one below the other, then the submit button.

    Args:
        name (str): The name of the form.
        description (str): The description of the form.
        inputFields (set[InputField]): The set of input fields contained in the form, at any depth.
        title (str | None): Optional heading displayed above the form fields.
        submit_label (str): Text shown on the primary submit button (default: "Submit").
        show_cancel (bool): Whether to render a secondary cancel button (default: False).
        cancel_label (str): Text shown on the cancel button (default: "Cancel").
        columns (int): Number of equal-width columns for the field grid layout (1–4, default: 1).
        mode (str): ``"create"`` adds a record, ``"edit"`` changes the open record of the page (default: ``"create"``).
        success_screen (Screen | None): The screen opened after a successful submit.
        success_message (str | None): The text shown after a successful submit.
        view_elements (set[ViewElement]): The content of the form (default: none).
        visibility (str): Visibility scope.
        timestamp (int | None): Creation timestamp.
        styling (Styling | None): Visual styling configuration.

    Attributes:
        inputFields (set[InputField]): The set of input fields contained in the form.
        title (str | None): Optional form heading.
        submit_label (str): Label for the submit button.
        show_cancel (bool): Whether a cancel button is shown.
        cancel_label (str): Label for the cancel button.
        columns (int): Number of layout columns (1–4).
        mode (str): ``"create"`` or ``"edit"``.
        success_screen (Screen | None): The screen opened after a successful submit.
        success_message (str | None): The text shown after a successful submit.
        view_elements (set[ViewElement]): The content of the form.
    """

    def __init__(
        self,
        name: str,
        description: str,
        inputFields: set,
        title: str | None = None,
        submit_label: str = "Submit",
        show_cancel: bool = False,
        cancel_label: str = "Cancel",
        columns: int = 1,
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        mode: str = "create",
        success_screen: Screen | None = None,
        success_message: str | None = None,
        view_elements: "set[ViewElement] | None" = None,
        **kwargs,
    ):
        super().__init__(name, description, visibility, timestamp, styling=styling,
                         view_elements=view_elements or set(), **kwargs)
        self.inputFields: set = inputFields
        self.title: str | None = title
        self.submit_label: str = submit_label
        self.show_cancel: bool = show_cancel
        self.cancel_label: str = cancel_label
        self.columns: int = columns
        self.mode: str = mode
        self.success_screen: Screen | None = success_screen
        self.success_message: str | None = success_message

    @property
    def inputFields(self) -> set:
        """set[InputField]: Get the set of input fields contained in the form."""
        return self.__inputFields

    @inputFields.setter
    def inputFields(self, inputFields: set):
        """set[InputField]: Set the set of input fields contained in the form."""
        self.__inputFields = inputFields

    @property
    def title(self) -> str | None:
        """str | None: Optional heading displayed above the form."""
        return self.__title

    @title.setter
    def title(self, title: str | None):
        self.__title = title

    @property
    def submit_label(self) -> str:
        """str: Text on the submit button."""
        return self.__submit_label

    @submit_label.setter
    def submit_label(self, submit_label: str):
        self.__submit_label = submit_label or "Submit"

    @property
    def show_cancel(self) -> bool:
        """bool: Whether a cancel button is rendered."""
        return self.__show_cancel

    @show_cancel.setter
    def show_cancel(self, show_cancel: bool):
        self.__show_cancel = bool(show_cancel)

    @property
    def cancel_label(self) -> str:
        """str: Text on the cancel button."""
        return self.__cancel_label

    @cancel_label.setter
    def cancel_label(self, cancel_label: str):
        self.__cancel_label = cancel_label or "Cancel"

    @property
    def columns(self) -> int:
        """int: Number of equal-width field columns (1–4)."""
        return self.__columns

    @columns.setter
    def columns(self, columns: int):
        if not isinstance(columns, int) or not (1 <= columns <= 4):
            raise ValueError("Form columns must be an integer between 1 and 4.")
        self.__columns = columns

    @property
    def mode(self) -> str:
        """str: ``"create"`` adds a record, ``"edit"`` changes the open record of the page."""
        return self.__mode

    @mode.setter
    def mode(self, mode: str):
        self.__mode = _require_choice(mode, FORM_MODES, "mode")

    @property
    def success_screen(self) -> Screen | None:
        """Screen | None: The screen opened after a successful submit."""
        return self.__success_screen

    @success_screen.setter
    def success_screen(self, success_screen: Screen | None):
        self.__success_screen = _require_optional(success_screen, Screen, "success_screen")

    @property
    def success_message(self) -> str | None:
        """str | None: The text shown after a successful submit (an empty text becomes None)."""
        return self.__success_message

    @success_message.setter
    def success_message(self, success_message: str | None):
        self.__success_message = _require_optional(success_message, str, "success_message") or None

    def __repr__(self):
        return (
            f'Form({self.name}, {self.description}, {self.inputFields}, '
            f'title={self.title!r}, columns={self.columns}, '
            f'{self.visibility}, {self.timestamp}, {self.styling})'
        )

# MenuItem
class MenuItem(Element):
    """Represents an item of a menu.

    Args:
        label (str): The label of the menu item.
        url (str | None): Destination URL associated with the item.
        target (str | None): Link target behaviour (e.g., "_blank").
        rel (str | None): Relationship attribute for the link.
    """

    def __init__(self, label: str, url: Optional[str] = None, target: Optional[str] = None, rel: Optional[str] = None):
        super().__init__()
        self.label: str = label
        self.url: Optional[str] = url
        self.target: Optional[str] = target
        self.rel: Optional[str] = rel

    def __repr__(self):
        return f'MenuItem(label={self.label}, url={self.url}, target={self.target})'


# Menu is a type of ViewComponent
class Menu(ViewComponent):
    """Represents a menu component and encapsulates the specific properties of a menu, such as its name.

    Args:
        name (str): The name of the menu.
        description (str): The description of the menu.
        timestamp (datetime): Object creation datetime (default is current time).
        menuItems (set[MenuItem]): The set of menu items contained in the menu.
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).

    Attributes:
        name (str): The name of the menu.
        description (str): The description of the menu.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        menuItems (set[MenuItem]): The set of menu items contained in the menu.
        styling (Styling, optional): The styling configuration for the view element, which includes size, position, and color settings (default: None).
    """

    def __init__(self, name: str, description: str, menuItems: set[MenuItem], visibility: str = "public", timestamp: int = None, styling: Styling = None, **kwargs):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.menuItems: set[MenuItem] = menuItems

    @property
    def menuItems(self) -> set[MenuItem]:
        """set[MenuItem]: Get the set of menuItems."""
        return self.__menuItems

    @menuItems.setter
    def menuItems(self, menuItems: set[MenuItem]):
        """set[MenuItem]: Set the set of menuItems."""
        self.__menuItems = menuItems

    def __repr__(self):
        return f'Menu({self.name},{self.description}, {self.menuItems}, {self.visibility}, {self.timestamp}, {self.styling})'

#Text
# The ``tag_name`` of a Text that is bare text beside other elements, without an element of its own
LOOSE_TEXT_TAG = "#text"


class Text(ViewComponent):
    """Represents a text component.

    A text with bold words, links or icons in it is a ``ViewContainer`` with the tag of the text, and its
    plain parts are ``Text`` elements whose ``tag_name`` is ``LOOSE_TEXT_TAG``. A newline in ``content`` is a
    line break.

    Args:
        name (str): The name of the text component.
        content (str): The content of the text component.
        description (str): The description of the text component.
        visibility (str): The visibility of the text component.
        timestamp (int): The timestamp of the text component.
        styling (Styling): The styling of the text component.

    Attributes:
        name (str): The name of the text component.
        content (str): The content of the text component.
        description (str): The description of the text component.
        visibility (str): The visibility of the text component.
        timestamp (int): The timestamp of the text component.
        styling (Styling): The styling of the text component.
    """

    def __init__(self, name: str, content: str, description: str = "", visibility: str = "public",
                 timestamp: int = None, styling: Styling = None, **kwargs):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.content = content

    @property
    def content(self) -> str:
        """str: Get the content of the text component."""
        return self.__content

    @content.setter
    def content(self, content: str):
        """str: Set the content of the text component."""
        self.__content = content

    def __repr__(self):
        return (f'Text({self.name}, {self.content}, {self.description}, '
                f'{self.visibility}, {self.timestamp}, {self.styling})')

class Alert(ViewComponent):
    """An inline message banner for displaying status, feedback, or informational content.

    Particularly useful for agent-generated GUIs where the agent needs to surface
    success confirmations, validation errors, warnings, or contextual information
    alongside forms or interactive components.

    Args:
        name (str): The name of the alert component.
        description (str): A brief description.
        content (str): The main message text to display.
        severity (AlertSeverity): Visual style indicating the nature of the message
            (Info, Success, Warning, Error). Defaults to AlertSeverity.Info.
        title (str | None): Optional bold heading shown above the content.
        dismissible (bool): Whether the user can close/dismiss the alert. Defaults to False.
        visibility (str): Visibility scope.
        timestamp (int | None): Creation timestamp.
        styling (Styling | None): Visual styling configuration.

    Attributes:
        content (str): The main message text.
        severity (AlertSeverity): Visual severity level.
        title (str | None): Optional heading.
        dismissible (bool): Whether the alert can be dismissed.
    """

    def __init__(
        self,
        name: str,
        description: str,
        content: str,
        severity: AlertSeverity = AlertSeverity.Info,
        title: str | None = None,
        dismissible: bool = False,
        visibility: str = "public",
        timestamp: int = None,
        styling: Styling = None,
        **kwargs,
    ):
        super().__init__(name, description, visibility, timestamp, styling=styling, **kwargs)
        self.content: str = content
        self.severity: AlertSeverity = severity
        self.title: str | None = title
        self.dismissible: bool = dismissible

    @property
    def content(self) -> str:
        """str: Main message text displayed in the alert."""
        return self.__content

    @content.setter
    def content(self, content: str):
        self.__content = content

    @property
    def severity(self) -> AlertSeverity:
        """AlertSeverity: Visual severity level of the alert."""
        return self.__severity

    @severity.setter
    def severity(self, severity: AlertSeverity):
        if not isinstance(severity, AlertSeverity):
            raise ValueError(f"severity must be an AlertSeverity value, got {severity!r}.")
        self.__severity = severity

    @property
    def title(self) -> str | None:
        """str | None: Optional heading shown above the content."""
        return self.__title

    @title.setter
    def title(self, title: str | None):
        self.__title = title

    @property
    def dismissible(self) -> bool:
        """bool: Whether the user can close the alert."""
        return self.__dismissible

    @dismissible.setter
    def dismissible(self, dismissible: bool):
        self.__dismissible = bool(dismissible)

    def __repr__(self):
        return (
            f'Alert({self.name}, severity={self.severity.value}, '
            f'title={self.title!r}, dismissible={self.dismissible})'
        )


#GUIModel
class GUIModel(Model):
    """It is a subclass of the NamedElement class and encapsulates the properties and behavior of the GUI part of an application, including its name,
       package, version code, version name, modules, description, and screen compatibility.

    Args:
        name (str): The name of the model.
        timestamp (datetime): Object creation datetime (default is current time).
        package (str): The package of the model.
        versionCode (str): The version code of the model.
        versionName (str): The version name of the model.
        modules (set[Module]): The set of modules contained in the model.
        description (str): The description of the model.
        screenCompatibility (bool): Indicates whether the model has screen compatibility.
        stylesheet (str): Raw CSS shared by the whole GUI (class, compound, ``:root``,
            ``@media`` and state rules) that cannot be expressed as per-element styling.
        currency (str): The ISO 4217 code of the currency amounts are shown in (default: ``"USD"``).

    Attributes:
        name (str): The name of the model.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        package (str): The package of the model.
        versionCode (str): The version code of the model.
        versionName (str): The version name of the model.
        modules (set[Module]): The set of modules contained in the model.
        description (str): The description of the model.
        screenCompatibility (bool): Indicates whether the model has screen compatibility.
        stylesheet (str): Raw CSS shared by the whole GUI.
        currency (str): The ISO 4217 code of the currency amounts are shown in.
    """
    def __init__(self, name: str, package: str, versionCode: str, versionName: str, modules: set[Module],
                 description: str, timestamp: int = None, screenCompatibility: bool = False,
                 style_entries: list = None, stylesheet: str = "", currency: str = "USD"):
        super().__init__(name, timestamp)
        self.package: str = package
        self.versionCode: str = versionCode
        self.versionName: str = versionName
        self.description: str = description
        self.modules: set[Module] = modules
        self.screenCompatibility: str = screenCompatibility
        self.style_entries: list = style_entries if style_entries is not None else []
        self.stylesheet: str = stylesheet
        self.currency: str = currency

    @property
    def stylesheet(self) -> str:
        """str: Get the raw CSS shared by the whole GUI."""
        return self.__stylesheet

    @stylesheet.setter
    def stylesheet(self, stylesheet: str):
        """str: Set the raw CSS shared by the whole GUI (None becomes an empty string)."""
        self.__stylesheet = stylesheet or ""

    @property
    def currency(self) -> str:
        """str: Get the ISO 4217 code of the currency amounts are shown in."""
        return self.__currency

    @currency.setter
    def currency(self, currency: str):
        """str: Set the currency, a three-letter ISO 4217 code such as ``"EUR"`` (stored in capitals).

        Raises:
            ValueError: If the value is not a three-letter code.
        """
        if not isinstance(currency, str) or not re.fullmatch(r"[A-Za-z]{3}", currency):
            raise ValueError(f"currency must be a three-letter ISO 4217 code such as 'EUR'; got {currency!r}")
        self.__currency = currency.upper()

    @property
    def package(self) -> str:
        """str: Get the package of the model."""
        return self.__package

    @package.setter
    def package(self, package: str):
        """str: Set the package of the model."""
        self.__package = package

    @property
    def versionCode(self) -> str:
        """str: Get the version code of the model."""
        return self.__versionCode

    @versionCode.setter
    def versionCode(self, versionCode: str):
        """str: Set the version code of the model."""
        self.__versionCode = versionCode

    @property
    def versionName(self) -> str:
        """str: Get the version name of the model."""
        return self.__versionName

    @versionName.setter
    def versionName(self, versionName: str):
        """str: Set the version name of the model."""
        self.__versionName = versionName

    @property
    def description(self) -> str:
        """str: Get the description of the model."""
        return self.__description

    @description.setter
    def description(self, description: str):
        """str: Set the description of the model."""
        self.__description = description

    @property
    def screenCompatibility(self) -> bool:
        """bool: Get the screen compatibility of the model."""
        return self.__screenCompatibility

    @screenCompatibility.setter
    def screenCompatibility(self, screenCompatibility: bool):
        """bool: Set the screen compatibility of the model."""
        self.__screenCompatibility = screenCompatibility

    @property
    def modules(self) -> set[Module]:
        """set[Module]: Get the set of modules contained in the model."""
        return self.__modules

    @modules.setter
    def modules(self, modules: set[Module]):
        """set[Module]: Set the set of modules contained in the model."""
        if modules is not None:
            names = [module.name for module in modules]
            if len(names) != len(set(names)):
                raise ValueError("An app cannot have two modules with the same name")
        self.__modules = modules

    def validate(self, domain_model: DomainModel = None, raise_exception: bool = True) -> dict:
        """Check the GUI model against the domain model its screens show.

        A screen keeps the classes, attributes, association ends and methods it shows as objects. Once one of
        them is removed from the domain model, or the screens are used with another copy of it, the reference
        leads nowhere. Generation still succeeds, so each such reference is a warning; it names the screen,
        the component and the element.

        Args:
            domain_model (DomainModel): The domain model the screens are generated with. Without it nothing
                is compared and the result has no finding.
            raise_exception (bool): As for the other models: raise ValueError when there are errors. This
                check gives warnings only.

        Returns:
            dict: ``success``, ``errors`` and ``warnings``, as ``DomainModel.validate`` returns them.
        """
        # Imported here: that module imports the elements this one defines.
        from besser.BUML.metamodel.gui._validation import references_outside

        warnings = references_outside(self, domain_model) if domain_model is not None else []
        return {"success": True, "errors": [], "warnings": warnings}

    def __repr__(self):
        return f'GUIModel({self.name}, {self.package}, {self.versionCode}, {self.versionName},{self.description},{self.timestamp}, {self.screenCompatibility}, {self.modules})'
