from enum import Enum

# LayoutType
class LayoutType(Enum):
    """
    Defines different layout types
    """
    GRID = "grid"          # Grid-based layout
    FLEX = "flex"          # Flexible layout
    STACK = "stack"         # Stack elements vertically
    ROW = "row"            # Elements in a horizontal row
    COLUMN = "column"      # Elements in a vertical column
    ABSOLUTE = "absolute"  # Free positioning

# JustificationType
class JustificationType(Enum):
    """
    Defines justification options
    """
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"
    SPACE_BETWEEN = "space-between"
    SPACE_AROUND = "space-around"

# Aligment
class Alignment(Enum):
    """
    Defines alignment options
    """
    START = "start"
    END = "end"
    CENTER = "center"
    STRETCH = "stretch"
    LEFT = "left"
    RIGHT = "right"
    JUSTIFY = "justify"
    TOP = "top"
    BOTTOM = "bottom"
    INSIDE = "inside"
    OUTSIDE = "outside"

# UnitSize
class UnitSize(Enum):
    """
    Defines unit types for size measurements
    """
    PIXELS = "px"   # Pixels: Fixed size, measured in pixels
    PERCENTAGE = "%"   # Percentage: Relative size based on the parent container
    EM = "em"       # Element-relative: Relative to the element’s font size
    REM = "rem"     # Root-relative: Relative to the root font size
    VH = "vh"       # Viewport Height: % of the browser window’s height
    VW = "vw"       # Viewport Width: % of the browser window’s width
    AUTO = "auto"   # auto: Let the browser decide based on content

class PositionType(Enum):
    """
    Enumerates the types of positioning for a UI element.
    """
    STATIC = "static"
    RELATIVE = "relative"
    ABSOLUTE = "absolute"
    FIXED = "fixed"
    STICKY = "sticky"
    INLINE = "Inline"

# Size
class Size:
    """Represents the size properties of a UI element.

    Args:
        width (str): The width of the element (e.g., "100px", "80%", "auto").
        height (str): The height of the element.
        padding (str, optional): The padding inside the element.
        margin (str, optional): The margin outside the element.
        font_size (str, optional): The font size for text-based elements.
        line_height (str, optional): The line height for text elements (e.g., "1.6", "24px").
        icon_size (str, optional): The size of icons inside elements.
        unit_size (UnitSize): The unit of measurement (px, %, em, etc.).

    Attributes:
        width (str): The width of the element.
        height (str): The height of the element.
        padding (str, optional): The padding inside the element.
        margin (str, optional): The margin outside the element.
        font_size (str, optional): The font size for text-based elements.
        line_height (str, optional): The line height for text elements.
        icon_size (str, optional): The size of icons inside elements.
        unit_size (UnitSize): The unit of measurement.
    """

    def __init__(self, width: str=None, height: str=None, padding: str=None, margin: str=None,
                 font_size: str=None, line_height: str=None, icon_size: str=None, unit_size: UnitSize=None,
                 # Typography
                 font_weight: str=None, font_family: str=None, font_style: str=None,
                 text_decoration: str=None, text_transform: str=None, letter_spacing: str=None,
                 word_spacing: str=None, white_space: str=None, word_break: str=None,
                 # Min/max dimensions
                 min_width: str=None, max_width: str=None, min_height: str=None, max_height: str=None,
                 # Per-side padding
                 padding_top: str=None, padding_right: str=None, padding_bottom: str=None, padding_left: str=None,
                 # Per-side margin
                 margin_top: str=None, margin_right: str=None, margin_bottom: str=None, margin_left: str=None):

        self.width: str = width
        self.height: str = height
        self.padding: str = padding
        self.margin: str = margin
        self.font_size: str = font_size
        self.line_height: str = line_height
        self.icon_size: str = icon_size
        self.unit_size = unit_size
        # Typography
        self.font_weight: str = font_weight
        self.font_family: str = font_family
        self.font_style: str = font_style
        self.text_decoration: str = text_decoration
        self.text_transform: str = text_transform
        self.letter_spacing: str = letter_spacing
        self.word_spacing: str = word_spacing
        self.white_space: str = white_space
        self.word_break: str = word_break
        # Min/max dimensions
        self.min_width: str = min_width
        self.max_width: str = max_width
        self.min_height: str = min_height
        self.max_height: str = max_height
        # Per-side padding/margin
        self.padding_top: str = padding_top
        self.padding_right: str = padding_right
        self.padding_bottom: str = padding_bottom
        self.padding_left: str = padding_left
        self.margin_top: str = margin_top
        self.margin_right: str = margin_right
        self.margin_bottom: str = margin_bottom
        self.margin_left: str = margin_left

    @property
    def width(self) -> str:
        """str: Get the width of the element."""
        return self.__width

    @width.setter
    def width(self, width: str):
        """Set the width of the element."""
        self.__width = width

    @property
    def height(self) -> str:
        """str: Get the height of the element."""
        return self.__height

    @height.setter
    def height(self, height: str):
        """Set the height of the element."""
        self.__height = height

    @property
    def padding(self) -> str:
        """str: Get the padding of the element."""
        return self.__padding

    @padding.setter
    def padding(self, padding: str):
        """Set the padding of the element."""
        self.__padding = padding

    @property
    def margin(self) -> str:
        """str: Get the margin of the element."""
        return self.__margin

    @margin.setter
    def margin(self, margin: str):
        """Set the margin of the element."""
        self.__margin = margin

    @property
    def line_height(self) -> str:
        """str: Get the line height of the element."""
        return self.__line_height

    @line_height.setter
    def line_height(self, line_height: str):
        """Set the line height of the element."""
        self.__line_height = line_height

    def __repr__(self):
        return (f"Size(width={self.width}, height={self.height}, padding={self.padding}, "
                f"unit={self.unit_size}, margin={self.margin}, font_size={self.font_size}, "
                f"line_height={self.line_height}, icon_size={self.icon_size})"
        )

class Position:
    """
    Represents the positioning properties of a UI element.

    This class allows defining an element's placement in a UI layout, supporting different positioning
    types (static, absolute, etc.), offsets (top, left, right, bottom), alignment, and stacking order (z-index).

    Args:
        p_type (PositionType): The positioning type (e.g., STATIC, ABSOLUTE, RELATIVE).
        top (str, optional): Distance from the top (e.g., '10px', '10%', None).
        left (str, optional): Distance from the left (e.g., '10px', '10%', None).
        right (str, optional): Distance from the right (e.g., '10px', '10%', None).
        bottom (str, optional): Distance from the bottom (e.g., '10px', '10%', None).
        alignment (str, optional): Defines how the element aligns within its container (e.g., "CENTER", "LEFT").
        z_index (int, optional): Determines the stacking order; higher values appear above lower ones.

    Attributes:
        p_type (PositionType): The positioning type (e.g., STATIC, ABSOLUTE, RELATIVE).
        top (str): Distance from the top (e.g., '10px', '10%', None).
        left (str): Distance from the left (e.g., '10px', '10%', None).
        right (str): Distance from the right (e.g., '10px', '10%', None).
        bottom (str): Distance from the bottom (e.g., '10px', '10%', None).
        alignment (str): Defines how the element aligns within its container (e.g., "CENTER", "LEFT").
        z_index (int): Determines the stacking order; higher values appear above lower ones.
    """

    def __init__(self, p_type: PositionType = None, top: str = None, left: str = None,
                 right: str = None, bottom: str = None, alignment: Alignment = None,
                 z_index: int = None,
                 # Display and box model
                 display: str=None, overflow: str=None, overflow_x: str=None, overflow_y: str=None,
                 visibility: str=None, cursor: str=None, box_sizing: str=None,
                 # Effects
                 transform: str=None, transition: str=None, animation: str=None, filter: str=None):

        self.p_type: PositionType = p_type
        self.top: str = top
        self.left: str = left
        self.right: str = right
        self.bottom: str = bottom
        self.alignment: str = alignment
        self.z_index: int = z_index
        # Display and box model
        self.display: str = display
        self.overflow: str = overflow
        self.overflow_x: str = overflow_x
        self.overflow_y: str = overflow_y
        self.visibility: str = visibility
        self.cursor: str = cursor
        self.box_sizing: str = box_sizing
        # Effects
        self.transform: str = transform
        self.transition: str = transition
        self.animation: str = animation
        self.filter: str = filter

    @property
    def p_type(self) -> PositionType:
        """PositionType: Get the position type."""
        return self.__p_type

    @p_type.setter
    def p_type(self, p_type: PositionType):
        """PositionType: Set the position type."""
        self.__p_type = p_type

    @property
    def top(self) -> str:
        """str: Get the distance from the top."""
        return self.__top

    @top.setter
    def top(self, top: str):
        """str: Set the distance from the top."""
        self.__top = top

    @property
    def left(self) -> str:
        """str: Get the distance from the left."""
        return self.__left

    @left.setter
    def left(self, left: str):
        """str: Set the distance from the left."""
        self.__left = left

    @property
    def right(self) -> str:
        """str: Get the distance from the right."""
        return self.__right

    @right.setter
    def right(self, right: str):
        """str: Set the distance from the right."""
        self.__right = right

    @property
    def bottom(self) -> str:
        """str: Get the distance from the bottom."""
        return self.__bottom

    @bottom.setter
    def bottom(self, bottom: str):
        """str: Set the distance from the bottom."""
        self.__bottom = bottom

    @property
    def alignment(self) -> str:
        """str: Get the alignment of the element."""
        return self.__alignment

    @alignment.setter
    def alignment(self, alignment: str):
        """str: Set the alignment of the element."""
        self.__alignment = alignment

    @property
    def z_index(self) -> int:
        """int: Get the z-index value."""
        return self.__z_index

    @z_index.setter
    def z_index(self, z_index: int):
        """int: Set the z-index value."""
        if z_index is None:
            self.__z_index = None
        elif isinstance(z_index, int):
            self.__z_index = z_index
        else:
            raise ValueError("z_index must be an integer or None.")

    def __repr__(self):
        return (f"Position(p_type={self.p_type}, top={self.top}, left={self.left}, right={self.right}, "
                f"bottom={self.bottom}, alignment={self.alignment}, z_index={self.z_index})")

# Color
class Color:
    """Represents the color properties of a ViewElement.

    Args:
        background_color (str): The background color (#FFFFFF as default).
        text_color (str): The text color (#000000 as default).
        border_color (str): The border color (#CCCCCC as default).
        line_color (str): The line color (#000000 as default).
        grid_color (str): The grid color (#CCCCCC as default).
        axis_color (str): The axis color (#CCCCCC as default).
        bar_color (str): The bar color (#CCCCCC as default).
        fill_color (str): The fill color (#CCCCCC as default).
        opacity (str): The opacity of the element (0.0 to 1.0, or percentage).
        color_palette (str): The color palette used for charts.
        primary_color (str): The primary/main color for charts and series.

    Attributes:
        background_color (str): The background color.
        text_color (str): The text color.
        border_color (str): The border color.
        line_color (str): The line color.
        grid_color (str): The grid color.
        axis_color (str): The axis color.
        bar_color (str): The bar color.
        fill_color (str): The fill color.
        opacity (str): The opacity of the element.
        color_palette (str): The color palette used for charts.
        primary_color (str): The primary/main color for charts and series.
    """

    def __init__(self, background_color: str = None, text_color: str = None,
                border_color: str = None, line_color: str = None,
                grid_color: str = None, axis_color: str = None,
                bar_color: str = None, label_color: str = None,
                fill_color: str = None, opacity: str = None, color_palette: str = "default",
                primary_color: str = None,
                # Border properties
                border_radius: str = None, border_width: str = None, border_style: str = None,
                border: str = None, border_top: str = None, border_right: str = None,
                border_bottom: str = None, border_left: str = None,
                # Shadow
                box_shadow: str = None, text_shadow: str = None,
                # Background extras
                background_image: str = None, background_size: str = None,
                background_position: str = None, background_repeat: str = None):
        self.background_color: str = background_color
        self.text_color: str = text_color
        self.border_color: str = border_color
        self.line_color: str = line_color
        self.grid_color: str = grid_color
        self.axis_color: str = axis_color
        self.bar_color: str = bar_color
        self.label_color: str = label_color
        self.fill_color: str = fill_color
        self.opacity: str = opacity
        self.color_palette: str = color_palette
        self.primary_color: str = primary_color
        # Border properties
        self.border_radius: str = border_radius
        self.border_width: str = border_width
        self.border_style: str = border_style
        self.border: str = border
        self.border_top: str = border_top
        self.border_right: str = border_right
        self.border_bottom: str = border_bottom
        self.border_left: str = border_left
        # Shadow
        self.box_shadow: str = box_shadow
        self.text_shadow: str = text_shadow
        # Background extras
        self.background_image: str = background_image
        self.background_size: str = background_size
        self.background_position: str = background_position
        self.background_repeat: str = background_repeat

    @property
    def background_color(self) -> str:
        """str: Get the background color."""
        return self.__background_color

    @background_color.setter
    def background_color(self, background: str):
        """str: Set the background color."""
        self.__background_color = background

    @property
    def text_color(self) -> str:
        """str: Get the text color."""
        return self.__text_color

    @text_color.setter
    def text_color(self, text: str):
        """str: Set the text color."""
        self.__text_color = text

    @property
    def border_color(self) -> str:
        """str: Get the border color."""
        return self.__border_color

    @border_color.setter
    def border_color(self, border: str):
        """str: Set the border color."""
        self.__border_color = border

    @property
    def line_color(self) -> str:
        """str: Get the line color."""
        return self.__line_color

    @line_color.setter
    def line_color(self, line: str):
        """str: Set the line color."""
        self.__line_color = line

    @property
    def grid_color(self) -> str:
        """str: Get the grid color."""
        return self.__grid_color

    @grid_color.setter
    def grid_color(self, grid: str):
        """str: Set the grid color."""
        self.__grid_color = grid

    @property
    def axis_color(self) -> str:
        """str: Get the axis color."""
        return self.__axis_color

    @axis_color.setter
    def axis_color(self, axis: str):
        """str: Set the axis color."""
        self.__axis_color = axis

    @property
    def bar_color(self) -> str:
        """str: Get the bar color."""
        return self.__bar_color

    @bar_color.setter
    def bar_color(self, bar_color: str):
        """str: Set the bar color."""
        self.__bar_color = bar_color

    @property
    def label_color(self) -> str:
        """str: Get the label color."""
        return self.__label_color

    @label_color.setter
    def label_color(self, label: str):
        """str: Set the label color."""
        self.__label_color = label

    @property
    def fill_color(self) -> str:
        """str: Get the fill color."""
        return self.__fill_color

    @fill_color.setter
    def fill_color(self, fill: str):
        """str: Set the fill color."""
        self.__fill_color = fill

    @property
    def opacity(self) -> str:
        """str: Get the opacity of the element."""
        return self.__opacity

    @opacity.setter
    def opacity(self, opacity: str):
        """str: Set the opacity of the element."""
        self.__opacity = opacity

    @property
    def color_palette(self) -> str:
        """Property: Get the color palette of the radial bar chart."""
        return self._color_palette

    @color_palette.setter
    def color_palette(self, value: str):
        """Property: Set the color palette of the radial bar chart."""
        self._color_palette = value

    @property
    def primary_color(self) -> str:
        """str: Get the primary/main color for charts and series."""
        return self.__primary_color

    @primary_color.setter
    def primary_color(self, primary_color: str):
        """str: Set the primary/main color for charts and series."""
        self.__primary_color = primary_color

    def __repr__(self):
        return (
            f"Color(background={self.background_color}, text={self.text_color}, "
            f"line={self.line_color}, grid={self.grid_color}, axis={self.axis_color}, "
            f"bar={self.bar_color}, label={self.label_color}, fill={self.fill_color}, "
            f"opacity={self.opacity}, color_palette={self.color_palette}, primary={self.primary_color})"
        )

# Styling
class Styling:
    """
    Represents the general styling properties of a UI element.

    Args:
        size (Size, optional): The size settings of the UI element (default: None).
        position (Position, optional): The position settings of the UI element (default: None).
        color (Color, optional): The color settings of the UI element (default: None).
        layout (Layout, optional): The layout settings for containers (default: None).
        other_css (dict[str, str], optional): CSS declarations that the parts above have no attribute
            for, by property name, e.g. ``{"float": "left"}`` (default: None).

    Attributes:
        size (Size | None): The size settings of the UI element.
        position (Position | None): The position settings of the UI element.
        color (Color | None): The color settings of the UI element.
        layout (Layout | None): The layout settings for containers.
        other_css (dict[str, str]): CSS declarations that the parts above have no attribute for.
    """
    def __init__(self, size:Size=None, position: Position=None, color: Color=None, layout=None,
                 other_css: dict[str, str] = None):
        self.other_css: dict[str, str] = dict(other_css or {})
        self.size: Size = size
        self.position: Position = position
        self.color: Color = color
        self.layout = layout

    @property
    def size(self) -> Size | None:
        """Size | None: Get the size settings of the styling."""
        return self.__size

    @size.setter
    def size(self, size: Size | None):
        """Size | None: Set the size settings of the styling."""
        self.__size = size

    @property
    def position(self) -> Position | None:
        """Position | None: Get the position settings of the styling."""
        return self.__position

    @position.setter
    def position(self, position: Position | None):
        """Size | None: Set the position settings of the styling."""
        self.__position = position

    @property
    def color(self) -> Color | None:
        """Color | None: Get the color settings of the styling."""
        return self.__color

    @color.setter
    def color(self, color: Color | None):
        """Size | None: Set the color settings of the styling."""
        self.__color = color

    @property
    def layout(self):
        """Layout | None: Get the layout settings."""
        return self.__layout

    @layout.setter
    def layout(self, layout):
        """Layout | None: Set the layout settings."""
        self.__layout = layout

    def __repr__(self):
        return f"Styling(size={self.size}, position={self.position}, color={self.color}, layout={self.layout})"

# Layout
class Layout:
    """Defines layout properties of a UI container.

    Args:
        layout_type (LayoutType): The type of layout (e.g., Flex, Grid). Defaults to Flex.
        orientation (str): The layout direction ('horizontal' or 'vertical'). Defaults to 'vertical'.
        padding (str): Space inside the container (e.g., "10px", "1em"). Defaults to "10px".
        margin (str): Space outside the container (e.g., "10px", "1em"). Defaults to "10px".
        gap (str): Space between elements (e.g., "5px", "0.5em"). Defaults to "5px".
        alignment (JustificationType): Justification of elements. Defaults to CENTER.
        wrap (bool): Whether elements wrap in a flex/grid container. Defaults to True.
        flex_direction (str): Flex direction ('row', 'column', 'row-reverse', 'column-reverse').
        justify_content (str): How to justify content ('flex-start', 'flex-end', 'center', 'space-between', etc.).
        align_items (str): How to align items ('flex-start', 'flex-end', 'center', 'stretch', 'baseline').
        flex_wrap (str): Flex wrap value ('nowrap', 'wrap', 'wrap-reverse').
        grid_template_columns (str): Grid column template (e.g., 'repeat(3, 1fr)').
        grid_template_rows (str): Grid row template (e.g., 'auto 100px').
        grid_gap (str): Gap in grid layout.
        justify_items (str): How to justify grid items.
        align_items (str): How to align grid items.

    Attributes:
        layout_type (LayoutType): The type of layout.
        orientation (str): The direction of the layout.
        padding (str): The padding inside the container.
        margin (str): The margin outside the container.
        gap (str): The gap between elements.
        alignment (JustificationType): The alignment of elements within the layout.
        wrap (bool): Whether elements wrap in flex/grid layout.
        flex_direction (str): Flex direction.
        justify_content (str): Justify content value.
        align_items (str): Align items value.
        flex_wrap (str): Flex wrap value.
        grid_template_columns (str): Grid columns template.
        grid_template_rows (str): Grid rows template.
        grid_gap (str): Grid gap value.
        justify_items (str): Grid justify items.
    """

    def __init__(self, layout_type=None, orientation: str = None,
                 padding: str = None, margin: str = None, gap: str = None,
                 alignment: JustificationType = None, wrap: bool = None,
                 flex_direction: str = None, justify_content: str = None,
                 align_items: str = None, flex_wrap: str = None,
                 grid_template_columns: str = None, grid_template_rows: str = None,
                 grid_gap: str = None, justify_items: str = None,
                 # Flex item properties
                 flex: str = None, flex_grow: str = None, flex_shrink: str = None,
                 flex_basis: str = None, order: str = None, align_self: str = None):
        self.layout_type: LayoutType = layout_type
        self.orientation: str = orientation
        self.padding: str = padding
        self.margin: str = margin
        self.gap: str = gap
        self.alignment: JustificationType = alignment
        self.wrap: bool = wrap
        self.flex_direction: str = flex_direction
        self.justify_content: str = justify_content
        self.align_items: str = align_items
        self.flex_wrap: str = flex_wrap
        self.grid_template_columns: str = grid_template_columns
        self.grid_template_rows: str = grid_template_rows
        self.grid_gap: str = grid_gap
        self.justify_items: str = justify_items
        # Flex item properties
        self.flex: str = flex
        self.flex_grow: str = flex_grow
        self.flex_shrink: str = flex_shrink
        self.flex_basis: str = flex_basis
        self.order: str = order
        self.align_self: str = align_self

    @property
    def layout_type(self) -> LayoutType:
        """LayoutType: Get the layout type."""
        return self.__layout_type

    @layout_type.setter
    def layout_type(self, layout_type: LayoutType):
        """LayoutType: Set the layout type."""
        self.__layout_type = layout_type

    @property
    def orientation(self) -> str:
        """str: Get the layout orientation ('horizontal' or 'vertical')."""
        return self.__orientation

    @orientation.setter
    def orientation(self, orientation: str):
        """str: Set the layout orientation ('horizontal' or 'vertical')."""
        if orientation is not None and orientation not in ["horizontal", "vertical"]:
            raise ValueError("Orientation must be either 'horizontal', 'vertical', or None.")
        self.__orientation = orientation

    @property
    def padding(self) -> str:
        """str: Get the padding value."""
        return self.__padding

    @padding.setter
    def padding(self, padding: str):
        """str: Set the padding value."""
        self.__padding = padding

    @property
    def margin(self) -> str:
        """str: Get the margin value."""
        return self.__margin

    @margin.setter
    def margin(self, margin: str):
        """str: Set the margin value."""
        self.__margin = margin

    @property
    def gap(self) -> str:
        """str: Get the gap value."""
        return self.__gap

    @gap.setter
    def gap(self, gap: str):
        """str: Set the gap value."""
        self.__gap = gap

    @property
    def alignment(self) -> JustificationType:
        """JustificationType: Get the alignment of elements."""
        return self.__alignment

    @alignment.setter
    def alignment(self, alignment: JustificationType):
        """JustificationType: Set the alignment of elements."""
        self.__alignment = alignment

    @property
    def wrap(self) -> bool:
        """bool: Get whether elements wrap in a flex/grid container."""
        return self.__wrap

    @wrap.setter
    def wrap(self, wrap: bool):
        """bool: Set whether elements wrap in a flex/grid container."""
        self.__wrap = wrap

    @property
    def flex_direction(self) -> str:
        """str: Get flex direction."""
        return self.__flex_direction

    @flex_direction.setter
    def flex_direction(self, value: str):
        """str: Set flex direction."""
        self.__flex_direction = value

    @property
    def justify_content(self) -> str:
        """str: Get justify content."""
        return self.__justify_content

    @justify_content.setter
    def justify_content(self, value: str):
        """str: Set justify content."""
        self.__justify_content = value

    @property
    def align_items(self) -> str:
        """str: Get align items."""
        return self.__align_items

    @align_items.setter
    def align_items(self, value: str):
        """str: Set align items."""
        self.__align_items = value

    @property
    def flex_wrap(self) -> str:
        """str: Get flex wrap."""
        return self.__flex_wrap

    @flex_wrap.setter
    def flex_wrap(self, value: str):
        """str: Set flex wrap."""
        self.__flex_wrap = value

    @property
    def grid_template_columns(self) -> str:
        """str: Get grid template columns."""
        return self.__grid_template_columns

    @grid_template_columns.setter
    def grid_template_columns(self, value: str):
        """str: Set grid template columns."""
        self.__grid_template_columns = value

    @property
    def grid_template_rows(self) -> str:
        """str: Get grid template rows."""
        return self.__grid_template_rows

    @grid_template_rows.setter
    def grid_template_rows(self, value: str):
        """str: Set grid template rows."""
        self.__grid_template_rows = value

    @property
    def grid_gap(self) -> str:
        """str: Get grid gap."""
        return self.__grid_gap

    @grid_gap.setter
    def grid_gap(self, value: str):
        """str: Set grid gap."""
        self.__grid_gap = value

    @property
    def justify_items(self) -> str:
        """str: Get justify items."""
        return self.__justify_items

    @justify_items.setter
    def justify_items(self, value: str):
        """str: Set justify items."""
        self.__justify_items = value

    def __repr__(self):
        return (f'LayoutClass(type={self.layout_type}, orientation={self.orientation}, '
                f'padding={self.padding}, margin={self.margin}, gap={self.gap}, '
                f'alignment={self.alignment}, wrap={self.wrap}, '
                f'flex_direction={self.flex_direction}, justify_content={self.justify_content})')
