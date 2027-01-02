import warnings
from enum import Enum
from typing import Optional, Sequence
from besser.BUML.metamodel.gui.graphical_ui import RecordCollection, ViewComponent, _require_choice
from besser.BUML.metamodel.gui.style import Alignment
from besser.BUML.metamodel.gui.binding import DataBinding
from besser.BUML.metamodel.gui.style import Styling
from besser.BUML.metamodel.structural import Property
from besser.utilities.utils import display_order_key, sort_screens

DEFAULT_AGENT_TITLE = "BESSER Agent"
"""The title the web editor gives every new agent component: one its user has not titled."""


class AgentComponent(ViewComponent):
    """Represents a BESSER Agent component in the GUI.

    Args:
        name (str): The name of the agent component.
        agent_name (str | None): The name of the agent diagram to reference.
        agent_title (str | None): Display title for the agent component. ``None`` and
            ``DEFAULT_AGENT_TITLE`` both mean that it has no title of its own.
    """

    def __init__(
        self,
        name: str,
        agent_name: Optional[str] = None,
        agent_title: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.agent_name = agent_name
        self.agent_title = agent_title


    @property
    def agent_name(self) -> Optional[str]:
        """Optional[str]: Name of the agent diagram to reference."""
        return self._agent_name

    @agent_name.setter
    def agent_name(self, value: Optional[str]):
        self._agent_name = value

    @property
    def agent_title(self) -> Optional[str]:
        """Optional[str]: Display title for the agent component."""
        return self._agent_title

    @agent_title.setter
    def agent_title(self, value: Optional[str]):
        self._agent_title = value


LOGIN_PROVIDERS = ("google", "microsoft")
"""The OpenID providers a ``LoginComponent`` can offer."""


class LoginComponent(ViewComponent):
    """Where people sign in to the app. An app with one on any of its pages asks for a signed-in person on all of them.

    The client ids and secrets of the providers are no part of the model: the generated app reads them from its
    environment.

    Args:
        name (str): The name of the login component.
        providers (Sequence[str]): The OpenID providers to choose from, out of ``LOGIN_PROVIDERS``. Defaults to none.
        password (bool): Whether it also asks for a user name and a password. Defaults to True.
        title (str | None): Its heading. ``None`` is the generated app's own, ``""`` none.
    """

    def __init__(
        self,
        name: str,
        providers: Sequence[str] = (),
        password: bool = True,
        title: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.providers = providers
        self.password = password
        self.title = title

    @property
    def providers(self) -> list[str]:
        """list[str]: The OpenID providers to choose from, each once, in the order they are shown."""
        return list(self._providers)

    @providers.setter
    def providers(self, value: Sequence[str]):
        if isinstance(value, str):
            raise ValueError(f"providers must be a list, not the text {value!r}")
        self._providers = list(dict.fromkeys(_require_choice(item, LOGIN_PROVIDERS, "providers") for item in value or ()))

    @property
    def password(self) -> bool:
        """bool: Whether it asks for a user name and a password."""
        return self._password

    @password.setter
    def password(self, value: bool):
        if not isinstance(value, bool):
            raise ValueError(f"password must be True or False, got {value!r}")
        self._password = value

    @property
    def title(self) -> Optional[str]:
        """Optional[str]: Its heading."""
        return self._title

    @title.setter
    def title(self, value: Optional[str]):
        self._title = value


def login_components(gui_model) -> list[LoginComponent]:
    """The login components of a GUI model, at any depth, in the order of its pages. None for no GUI model."""
    found = []

    def look(elements):
        for element in sorted(elements or (), key=lambda element: (*display_order_key(element), element.name)):
            if isinstance(element, LoginComponent):
                found.append(element)
            look(getattr(element, "view_elements", None))

    for module in sorted(getattr(gui_model, "modules", None) or (), key=lambda module: module.name):
        for screen in sort_screens(module.screens):
            look(screen.view_elements)
    return found


def login_providers(gui_model) -> list[str]:
    """The OpenID providers that the login components of a GUI model offer, each once, in the order of
    ``LOGIN_PROVIDERS``."""
    chosen = {provider for component in login_components(gui_model) for provider in component.providers}
    return [provider for provider in LOGIN_PROVIDERS if provider in chosen]


class Series(ViewComponent):
    """Represents a data series in a chart.

    Args:
        name (str): The name of the series.
        label (str | None): Label for the series.
        data_binding (DataBinding): The data binding for the series.
        styling (Styling): The styling for the series.
    """
    def __init__(self, name: str, label: Optional[str], data_binding: DataBinding, styling: Styling):
        super().__init__(name, data_binding=data_binding, styling=styling)
        self.label = label

    def __repr__(self):
        return f"Series(name={self.name}, label={self.label}, data_binding={self.data_binding}, styling={self.styling})"

class Chart(ViewComponent):
    """Represents a chart component in the dashboard.

    Args:
        name (str): The name of the chart.
        title (str | None): Optional display title of the chart.
        primary_color (str | None): Optional primary color used by the chart.
        series (list[Series]): List of data series in the chart.
    """

    def __init__(
        self,
        name: str,
        series: Optional[Sequence[Series]] = None,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.title = title
        self.primary_color = primary_color
        self.series = series

    @property
    def title(self) -> Optional[str]:
        """Optional[str]: Display title for the chart."""
        return self._title

    @title.setter
    def title(self, value: Optional[str]):
        self._title = value

    @property
    def primary_color(self) -> Optional[str]:
        """Optional[str]: Main color used by the chart."""
        return self._primary_color

    @primary_color.setter
    def primary_color(self, value: Optional[str]):
        self._primary_color = value

    @property
    def series(self) -> list[Series]:
        """list[Series]: List of data series in the chart."""
        return self._series

    @series.setter
    def series(self, value: Optional[Sequence[Series]]):
        if value is None:
            self._series = []
        else:
            self._series = list(value)

class LineChart(Chart):
    """Represents a line chart component in the dashboard.

    Args:
        name (str): The name of the line chart.
        line_width (int): The width of the line in the chart.
        show_grid (bool): Whether to show the grid in the chart.
        show_legend (bool): Whether to show the legend in the chart.
        show_tooltip (bool): Whether to show tooltips.
        curve_type (str): The curve type ('linear', 'monotone', 'step').
        animate (bool): Whether to animate the chart.
        legend_position (str): Position of the legend ('top', 'right', 'bottom', 'left').
        grid_color (str): Color of the grid lines.
        dot_size (int): Size of the data point dots.

    Attributes:
        name (str): The name of the line chart.
        line_width (int): The width of the line in the chart.
        show_grid (bool): Whether to show the grid.
        show_legend (bool): Whether to show the legend.
        show_tooltip (bool): Whether to show tooltips.
        curve_type (str): The curve type.
        animate (bool): Whether to animate the chart.
        legend_position (str): Position of the legend.
        grid_color (str): Color of the grid lines.
        dot_size (int): Size of the data point dots.
    """

    def __init__(
        self,
        name: str,
        line_width: int = 2,
        show_grid: bool = True,
        show_legend: bool = True,
        show_tooltip: bool = True,
        curve_type: str = "monotone",
        animate: bool = True,
        legend_position: str = "top",
        grid_color: str = "#e0e0e0",
        dot_size: int = 5,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, title=title, primary_color=primary_color, **kwargs)
        self.line_width = line_width
        self.show_grid = show_grid
        self.show_legend = show_legend
        self.show_tooltip = show_tooltip
        self.curve_type = curve_type
        self.animate = animate
        self.legend_position = legend_position
        self.grid_color = grid_color
        self.dot_size = dot_size

    @property
    def line_width(self) -> int:
        """Property: Get the line width of the line chart."""
        return self._line_width

    @line_width.setter
    def line_width(self, value: int):
        """Property: Set the line width of the line chart."""
        self._line_width = value

    @property
    def show_grid(self) -> bool:
        """Property: Get whether to show grid."""
        return self._show_grid

    @show_grid.setter
    def show_grid(self, value: bool):
        """Property: Set whether to show grid."""
        self._show_grid = value

    @property
    def show_legend(self) -> bool:
        """Property: Get whether to show legend."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value: bool):
        """Property: Set whether to show legend."""
        self._show_legend = value

    @property
    def show_tooltip(self) -> bool:
        """Property: Get whether to show tooltip."""
        return self._show_tooltip

    @show_tooltip.setter
    def show_tooltip(self, value: bool):
        """Property: Set whether to show tooltip."""
        self._show_tooltip = value

    @property
    def curve_type(self) -> str:
        """Property: Get the curve type."""
        return self._curve_type

    @curve_type.setter
    def curve_type(self, value: str):
        """Property: Set the curve type."""
        self._curve_type = value

    @property
    def animate(self) -> bool:
        """Property: Get whether to animate."""
        return self._animate

    @animate.setter
    def animate(self, value: bool):
        """Property: Set whether to animate."""
        self._animate = value

    @property
    def legend_position(self) -> str:
        """Property: Get legend position."""
        return self._legend_position

    @legend_position.setter
    def legend_position(self, value: str):
        """Property: Set legend position."""
        self._legend_position = value

    @property
    def grid_color(self) -> str:
        """Property: Get grid color."""
        return self._grid_color

    @grid_color.setter
    def grid_color(self, value: str):
        """Property: Set grid color."""
        self._grid_color = value

    @property
    def dot_size(self) -> int:
        """Property: Get dot size."""
        return self._dot_size

    @dot_size.setter
    def dot_size(self, value: int):
        """Property: Set dot size."""
        self._dot_size = value

    def __repr__(self):
        return (
            f"LineChart(name={self.name}, line_width={self.line_width}, "
            f"show_grid={self.show_grid}, show_legend={self.show_legend}, "
            f"curve_type={self.curve_type})"
        )

class BarChart(Chart):
    """Represents a bar chart component in the dashboard.

    Args:
        name (str): The name of the bar chart.
        bar_width (int): The width of the bars in the chart.
        orientation (str): Orientation of bars ('vertical' or 'horizontal').
        show_grid (bool): Whether to show the grid.
        show_legend (bool): Whether to show the legend.
        show_tooltip (bool): Whether to show tooltips.
        stacked (bool): Whether to stack bars.
        animate (bool): Whether to animate the chart.
        legend_position (str): Position of the legend.
        grid_color (str): Color of the grid lines.
        bar_gap (int): Gap between bars.

    Attributes:
        name (str): The name of the bar chart.
        bar_width (int): The width of the bars in the chart.
        orientation (str): Orientation of bars.
        show_grid (bool): Whether to show the grid.
        show_legend (bool): Whether to show the legend.
        show_tooltip (bool): Whether to show tooltips.
        stacked (bool): Whether to stack bars.
        animate (bool): Whether to animate.
        legend_position (str): Position of the legend.
        grid_color (str): Color of the grid.
        bar_gap (int): Gap between bars.
    """

    def __init__(
        self,
        name: str,
        bar_width: int = 30,
        orientation: str = "vertical",
        show_grid: bool = True,
        show_legend: bool = True,
        show_tooltip: bool = True,
        stacked: bool = False,
        animate: bool = True,
        legend_position: str = "top",
        grid_color: str = "#e0e0e0",
        bar_gap: int = 4,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, title=title, primary_color=primary_color, **kwargs)
        self.bar_width = bar_width
        self.orientation = orientation
        self.show_grid = show_grid
        self.show_legend = show_legend
        self.show_tooltip = show_tooltip
        self.stacked = stacked
        self.animate = animate
        self.legend_position = legend_position
        self.grid_color = grid_color
        self.bar_gap = bar_gap

    @property
    def bar_width(self) -> int:
        """Property: Get the bar width of the bar chart."""
        return self._bar_width

    @bar_width.setter
    def bar_width(self, value: int):
        """Property: Set the bar width of the bar chart."""
        self._bar_width = value

    @property
    def orientation(self) -> str:
        """Property: Get orientation."""
        return self._orientation

    @orientation.setter
    def orientation(self, value: str):
        """Property: Set orientation."""
        self._orientation = value

    @property
    def show_grid(self) -> bool:
        """Property: Get whether to show grid."""
        return self._show_grid

    @show_grid.setter
    def show_grid(self, value: bool):
        """Property: Set whether to show grid."""
        self._show_grid = value

    @property
    def show_legend(self) -> bool:
        """Property: Get whether to show legend."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value: bool):
        """Property: Set whether to show legend."""
        self._show_legend = value

    @property
    def show_tooltip(self) -> bool:
        """Property: Get whether to show tooltip."""
        return self._show_tooltip

    @show_tooltip.setter
    def show_tooltip(self, value: bool):
        """Property: Set whether to show tooltip."""
        self._show_tooltip = value

    @property
    def stacked(self) -> bool:
        """Property: Get whether bars are stacked."""
        return self._stacked

    @stacked.setter
    def stacked(self, value: bool):
        """Property: Set whether bars are stacked."""
        self._stacked = value

    @property
    def animate(self) -> bool:
        """Property: Get whether to animate."""
        return self._animate

    @animate.setter
    def animate(self, value: bool):
        """Property: Set whether to animate."""
        self._animate = value

    @property
    def legend_position(self) -> str:
        """Property: Get legend position."""
        return self._legend_position

    @legend_position.setter
    def legend_position(self, value: str):
        """Property: Set legend position."""
        self._legend_position = value

    @property
    def grid_color(self) -> str:
        """Property: Get grid color."""
        return self._grid_color

    @grid_color.setter
    def grid_color(self, value: str):
        """Property: Set grid color."""
        self._grid_color = value

    @property
    def bar_gap(self) -> int:
        """Property: Get bar gap."""
        return self._bar_gap

    @bar_gap.setter
    def bar_gap(self, value: int):
        """Property: Set bar gap."""
        self._bar_gap = value

    def __repr__(self):
        return (
            f"BarChart(name={self.name}, bar_width={self.bar_width}, "
            f"orientation={self.orientation}, stacked={self.stacked})"
        )

class PieChart(Chart):
    """Represents a pie chart component in the dashboard.

    Args:
        name (str): The name of the pie chart.
        show_legend (bool): Whether to show the legend in the pie chart.
        legend_position (Alignment): The position of the legend in the pie chart.
        show_labels (bool): Whether to show labels in the pie chart.
        label_position (Alignment): The position of the labels in the pie chart.
        padding_angle (int): The padding angle between slices in the pie chart.
        inner_radius (int): Inner radius for donut charts (0-100).
        outer_radius (int): Outer radius percentage (0-100).
        start_angle (int): Start angle in degrees.
        end_angle (int): End angle in degrees.

    Attributes:
        name (str): The name of the pie chart.
        show_legend (bool): Whether to show the legend in the pie chart.
        legend_position (Alignment): The position of the legend in the pie chart.
        show_labels (bool): Whether to show labels in the pie chart.
        label_position (Alignment): The position of the labels in the pie chart.
        padding_angle (int): The padding angle between slices in the pie chart.
        inner_radius (int): Inner radius for donut charts.
        outer_radius (int): Outer radius percentage.
        start_angle (int): Start angle in degrees.
        end_angle (int): End angle in degrees.
    """

    def __init__(
        self,
        name: str,
        show_legend: bool = True,
        legend_position: Alignment = Alignment.LEFT,
        show_labels: bool = True,
        label_position: Alignment = Alignment.INSIDE,
        padding_angle: int = 0,
        inner_radius: int = 0,
        outer_radius: int = 80,
        start_angle: int = 0,
        end_angle: int = 360,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, title=title, primary_color=primary_color, **kwargs)
        self.show_legend: bool = show_legend
        self.legend_position: Alignment = legend_position
        self.show_labels: bool = show_labels
        self.label_position: Alignment = label_position
        self.padding_angle: int = padding_angle
        self.inner_radius: int = inner_radius
        self.outer_radius: int = outer_radius
        self.start_angle: int = start_angle
        self.end_angle: int = end_angle

    @property
    def show_legend(self) -> bool:
        """Property: Get whether to show the legend of the pie chart."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value: bool):
        """Property: Set whether to show the legend of the pie chart."""
        self._show_legend = value

    @property
    def legend_position(self) -> Alignment:
        """Property: Get the legend position of the pie chart."""
        return self._legend_position

    @legend_position.setter
    def legend_position(self, value: Alignment):
        """Property: Set the legend position of the pie chart."""
        self._legend_position = value

    @property
    def show_labels(self) -> bool:
        """Property: Get whether to show the labels of the pie chart."""
        return self._show_labels

    @show_labels.setter
    def show_labels(self, value: bool):
        """Property: Set whether to show the labels of the pie chart."""
        self._show_labels = value

    @property
    def label_position(self) -> Alignment:
        """Property: Get the label position of the pie chart."""
        return self._label_position

    @label_position.setter
    def label_position(self, value: Alignment):
        """Property: Set the label position of the pie chart."""
        self._label_position = value

    @property
    def padding_angle(self) -> int:
        """Property: Get the padding angle of the pie chart."""
        return self._padding_angle

    @padding_angle.setter
    def padding_angle(self, value: int):
        """Property: Set the padding angle of the pie chart."""
        self._padding_angle = value

    @property
    def inner_radius(self) -> int:
        """Property: Get the inner radius."""
        return self._inner_radius

    @inner_radius.setter
    def inner_radius(self, value: int):
        """Property: Set the inner radius."""
        self._inner_radius = value

    @property
    def outer_radius(self) -> int:
        """Property: Get the outer radius."""
        return self._outer_radius

    @outer_radius.setter
    def outer_radius(self, value: int):
        """Property: Set the outer radius."""
        self._outer_radius = value

    @property
    def start_angle(self) -> int:
        """Property: Get the start angle."""
        return self._start_angle

    @start_angle.setter
    def start_angle(self, value: int):
        """Property: Set the start angle."""
        self._start_angle = value

    @property
    def end_angle(self) -> int:
        """Property: Get the end angle."""
        return self._end_angle

    @end_angle.setter
    def end_angle(self, value: int):
        """Property: Set the end angle."""
        self._end_angle = value

    def __repr__(self):
        return (
            f"PieChart(name={self.name}, show_legend={self.show_legend}, "
            f"legend_position={self.legend_position}, show_labels={self.show_labels}, "
            f"label_position={self.label_position}, padding_angle={self.padding_angle})"
        )

class RadarChart(Chart):
    """Represents a radar chart component in the dashboard.

    Args:
        name (str): The name of the radar chart.
        show_grid (bool): Whether to show the grid in the radar chart.
        show_tooltip (bool): Whether to show the tooltip in the radar chart.
        show_radius_axis (bool): Whether to show the radius axis in the radar chart.
        show_legend (bool): Whether to show the legend.
        legend_position (str): Position of the legend.
        dot_size (int): Size of data point dots.
        grid_type (str): Type of grid ('polygon' or 'circle').
        stroke_width (int): Width of the stroke lines.

    Attributes:
        name (str): The name of the radar chart.
        show_grid (bool): Whether to show the grid in the radar chart.
        show_tooltip (bool): Whether to show the tooltip in the radar chart.
        show_radius_axis (bool): Whether to show the radius axis in the radar chart.
        show_legend (bool): Whether to show the legend.
        legend_position (str): Position of the legend.
        dot_size (int): Size of data point dots.
        grid_type (str): Type of grid.
        stroke_width (int): Width of the stroke lines.
    """

    def __init__(
        self,
        name: str,
        show_grid: bool = True,
        show_tooltip: bool = True,
        show_radius_axis: bool = True,
        show_legend: bool = True,
        legend_position: str = "top",
        dot_size: int = 3,
        grid_type: str = "polygon",
        stroke_width: int = 2,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, title=title, primary_color=primary_color, **kwargs)
        self.show_grid = show_grid
        self.show_tooltip = show_tooltip
        self.show_radius_axis = show_radius_axis
        self.show_legend = show_legend
        self.legend_position = legend_position
        self.dot_size = dot_size
        self.grid_type = grid_type
        self.stroke_width = stroke_width

    @property
    def show_grid(self) -> bool:
        """Property: Get the show_grid option of the radar chart."""
        return self._show_grid

    @show_grid.setter
    def show_grid(self, value: bool):
        """Property: Set the show_grid option of the radar chart."""
        self._show_grid = value

    @property
    def show_tooltip(self) -> bool:
        """Property: Get the show_tooltip option of the radar chart."""
        return self._show_tooltip

    @show_tooltip.setter
    def show_tooltip(self, value: bool):
        """Property: Set the show_tooltip option of the radar chart."""
        self._show_tooltip = value

    @property
    def show_radius_axis(self) -> bool:
        """Property: Get the show_radius_axis option of the radar chart."""
        return self._show_radius_axis

    @show_radius_axis.setter
    def show_radius_axis(self, value: bool):
        """Property: Set the show_radius_axis option of the radar chart."""
        self._show_radius_axis = value

    @property
    def show_legend(self) -> bool:
        """Property: Get whether to show legend."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value: bool):
        """Property: Set whether to show legend."""
        self._show_legend = value

    @property
    def legend_position(self) -> str:
        """Property: Get legend position."""
        return self._legend_position

    @legend_position.setter
    def legend_position(self, value: str):
        """Property: Set legend position."""
        self._legend_position = value

    @property
    def dot_size(self) -> int:
        """Property: Get dot size."""
        return self._dot_size

    @dot_size.setter
    def dot_size(self, value: int):
        """Property: Set dot size."""
        self._dot_size = value

    @property
    def grid_type(self) -> str:
        """Property: Get grid type."""
        return self._grid_type

    @grid_type.setter
    def grid_type(self, value: str):
        """Property: Set grid type."""
        self._grid_type = value

    @property
    def stroke_width(self) -> int:
        """Property: Get stroke width."""
        return self._stroke_width

    @stroke_width.setter
    def stroke_width(self, value: int):
        """Property: Set stroke width."""
        self._stroke_width = value

    def __repr__(self):
        return (
            f"RadarChart(name={self.name}, show_grid={self.show_grid}, show_tooltip={self.show_tooltip}, "
            f"show_radius_axis={self.show_radius_axis}, grid_type={self.grid_type})"
        )

class RadialBarChart(Chart):
    """Represents a radial bar chart component in the dashboard.

    Args:
        name (str): The name of the radial bar chart.
        start_angle (int): The start angle of the radial bar chart.
        end_angle (int): The end angle of the radial bar chart.
        inner_radius (int): Inner radius percentage (0-100).
        outer_radius (int): Outer radius percentage (0-100).
        show_legend (bool): Whether to show the legend.
        legend_position (str): Position of the legend.
        show_tooltip (bool): Whether to show tooltips.

    Attributes:
        name (str): The name of the radial bar chart.
        start_angle (int): The start angle of the radial bar chart.
        end_angle (int): The end angle of the radial bar chart.
        inner_radius (int): Inner radius percentage.
        outer_radius (int): Outer radius percentage.
        show_legend (bool): Whether to show the legend.
        legend_position (str): Position of the legend.
        show_tooltip (bool): Whether to show tooltips.
    """

    def __init__(
        self,
        name: str,
        start_angle: int = 0,
        end_angle: int = 360,
        inner_radius: int = 30,
        outer_radius: int = 80,
        show_legend: bool = True,
        legend_position: str = "top",
        show_tooltip: bool = True,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, title=title, primary_color=primary_color, **kwargs)
        self.start_angle = start_angle
        self.end_angle = end_angle
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.show_legend = show_legend
        self.legend_position = legend_position
        self.show_tooltip = show_tooltip

    @property
    def start_angle(self) -> int:
        """Property: Get the start angle of the radial bar chart."""
        return self._start_angle

    @start_angle.setter
    def start_angle(self, value: int):
        """Property: Set the start angle of the radial bar chart."""
        self._start_angle = value

    @property
    def end_angle(self) -> int:
        """Property: Get the end angle of the radial bar chart."""
        return self._end_angle

    @end_angle.setter
    def end_angle(self, value: int):
        """Property: Set the end angle of the radial bar chart."""
        self._end_angle = value

    @property
    def inner_radius(self) -> int:
        """Property: Get the inner radius."""
        return self._inner_radius

    @inner_radius.setter
    def inner_radius(self, value: int):
        """Property: Set the inner radius."""
        self._inner_radius = value

    @property
    def outer_radius(self) -> int:
        """Property: Get the outer radius."""
        return self._outer_radius

    @outer_radius.setter
    def outer_radius(self, value: int):
        """Property: Set the outer radius."""
        self._outer_radius = value

    @property
    def show_legend(self) -> bool:
        """Property: Get whether to show legend."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value: bool):
        """Property: Set whether to show legend."""
        self._show_legend = value

    @property
    def legend_position(self) -> str:
        """Property: Get legend position."""
        return self._legend_position

    @legend_position.setter
    def legend_position(self, value: str):
        """Property: Set legend position."""
        self._legend_position = value

    @property
    def show_tooltip(self) -> bool:
        """Property: Get whether to show tooltip."""
        return self._show_tooltip

    @show_tooltip.setter
    def show_tooltip(self, value: bool):
        """Property: Set whether to show tooltip."""
        self._show_tooltip = value

    def __repr__(self):
        return (
            f"RadialBarChart(name={self.name}, start_angle={self.start_angle}, "
            f"end_angle={self.end_angle}, inner_radius={self.inner_radius})"
        )

COLUMN_FORMATS = ("auto", "number", "currency", "percent", "badge", "link", "image")


class Column:
    """Represents a column in a table.

    Args:
        label (str): The display label of the column.
        format (str): How the values are shown: ``"auto"`` (from the attribute's type), ``"number"``,
            ``"currency"``, ``"percent"``, ``"badge"``, ``"link"`` or ``"image"`` (default: ``"auto"``).

    Attributes:
        label (str): The display label of the column.
        format (str): How the values are shown.
    """
    def __init__(self, label: str, format: str = "auto"):
        self.label = label
        self.format = format

    @property
    def label(self) -> str:
        """Property: Get the label of the column."""
        return self._label

    @label.setter
    def label(self, value: str):
        """Property: Set the label of the column."""
        self._label = value

    @property
    def format(self) -> str:
        """Property: Get how the values of the column are shown."""
        return self._format

    @format.setter
    def format(self, value: str):
        """Property: Set how the values of the column are shown.

        Raises:
            ValueError: If the value is not one of ``COLUMN_FORMATS``.
        """
        self._format = _require_choice(value, COLUMN_FORMATS, "format")

class FieldColumn(Column):
    """Represents a field column in a table.

    Args:
        label (str): The display label of the column.
        field (Property): The property representing the field.
    Attributes:
        label (str): The display label of the column.
        field (Property): The property representing the field.
    """

    def __init__(self, label: str, field: Property, format: str = "auto"):
        super().__init__(label, format)
        self.field = field

    @property
    def field(self) -> Property:
        """Property: Get the field property of the column."""
        return self._field

    @field.setter
    def field(self, value: Property):
        """Property: Set the field property of the column."""
        self._field = value

    def __repr__(self):
        return f"FieldColumn(label={self.label}, field={self.field.name})"

class LookupColumn(Column):
    """Represents a lookup column in a table.

    Args:
        label (str): The display label of the column.
        path (Property): The property representing the lookup path.
        field (Property): The property representing the lookup field.

    Attributes:
        label (str): The display label of the column.
        path (Property): The property representing the lookup path.
        field (Property): The property representing the lookup field.
    """

    def __init__(
        self,
        label: str,
        path: Property,
        field: Property,
        format: str = "auto",
    ):
        super().__init__(label, format)
        self.path = path
        self.field = field

    @property
    def path(self) -> Property:
        """Property: Get the path property of the lookup column."""
        return self._path

    @path.setter
    def path(self, value: Property):
        """Property: Set the path property of the lookup column."""
        self._path = value

    @property
    def field(self) -> Property:
        """Property: Get the field property of the lookup column."""
        return self._field

    @field.setter
    def field(self, value: Property):
        """Property: Set the field property of the lookup column."""
        self._field = value

    def __repr__(self):
        return f"LookupColumn(label={self.label}, field={self.field.name})"

class ExpressionColumn(Column):
    """Represents an expression column in a table.

    Args:
        label (str): The display label of the column.
        expression (str): The expression used to compute the column value.

    Attributes:
        label (str): The display label of the column.
        expression (str): The expression used to compute the column value.
    """

    def __init__(self, label: str, expression: str, format: str = "auto"):
        super().__init__(label, format)
        self.expression = expression

    @property
    def expression(self) -> str:
        """Property: Get the expression of the column."""
        return self._expression

    @expression.setter
    def expression(self, value: str):
        """Property: Set the expression of the column."""
        self._expression = value

    def __repr__(self):
        return f"ExpressionColumn(label={self.label}, expression={self.expression})"

class Table(RecordCollection):
    """Represents a table component in the dashboard.

    ``row_screen``, ``sort_field`` and ``sort_direction`` are those of :class:`RecordCollection`.

    Args:
        name (str): The name of the table.
        show_header (bool): Whether to render the table header.
        striped_rows (bool): Whether to alternate row background colors.
        show_pagination (bool): Whether to display pagination information.
        rows_per_page (int): Number of rows shown per page.
        title (str | None): Optional title of the table.
        primary_color (str | None): Optional primary color used for the header/background.
        searchable (bool): Whether the table has a search box (default: True).

    Attributes:
        show_header (bool): Whether to render the table header.
        striped_rows (bool): Whether to alternate row backgrounds.
        show_pagination (bool): Whether to display pagination controls.
        rows_per_page (int): Number of rows per page when pagination is enabled.
        searchable (bool): Whether the table has a search box.
    """

    def __init__(
        self,
        name: str,
        show_header: bool = True,
        striped_rows: bool = False,
        show_pagination: bool = False,
        rows_per_page: int = 5,
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        columns: Optional[Sequence[Column]] = None,
        action_buttons: bool = False,
        searchable: bool = True,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.title = title
        self.primary_color = primary_color
        self.show_header = show_header
        self.striped_rows = striped_rows
        self.show_pagination = show_pagination
        self.rows_per_page = rows_per_page
        self.columns = list(columns or [])
        self.action_buttons = action_buttons
        self.searchable = searchable

    @property
    def title(self) -> Optional[str]:
        """Property: Get the title of the table."""
        return self._title

    @title.setter
    def title(self, value: Optional[str]):
        """Property: Set the title of the table."""
        self._title = value

    @property
    def primary_color(self) -> Optional[str]:
        """Property: Get the primary color of the table."""
        return self._primary_color

    @primary_color.setter
    def primary_color(self, value: Optional[str]):
        """Property: Set the primary color of the table."""
        self._primary_color = value

    @property
    def show_header(self) -> bool:
        """Property: Get whether the table header is displayed."""
        return self._show_header

    @show_header.setter
    def show_header(self, value: bool):
        """Property: Set whether the table header is displayed."""
        self._show_header = bool(value)

    @property
    def striped_rows(self) -> bool:
        """Property: Get whether striped rows are enabled."""
        return self._striped_rows

    @striped_rows.setter
    def striped_rows(self, value: bool):
        """Property: Set whether striped rows are enabled."""
        self._striped_rows = bool(value)

    @property
    def show_pagination(self) -> bool:
        """Property: Get whether pagination info is displayed."""
        return self._show_pagination

    @show_pagination.setter
    def show_pagination(self, value: bool):
        """Property: Set whether pagination info is displayed."""
        self._show_pagination = bool(value)

    @property
    def rows_per_page(self) -> int:
        """Property: Get the number of rows per page."""
        return self._rows_per_page

    @rows_per_page.setter
    def rows_per_page(self, value: int):
        """Property: Set the number of rows per page (minimum 1)."""
        try:
            int_value = int(value)
        except (TypeError, ValueError):
            int_value = 5
        self._rows_per_page = max(1, int_value)

    @property
    def columns(self) -> list[Column]:
        """Property: Get the configured column names."""
        return self._columns

    @columns.setter
    def columns(self, value: Sequence[Column]):
        """Property: Set the configured column names."""
        if value is None:
            self._columns = []
            return
        self._columns = [item for item in value if item]

    @property
    def action_buttons(self) -> bool:
        """Property: Get whether action buttons are displayed."""
        return self._action_buttons

    @action_buttons.setter
    def action_buttons(self, value: bool):
        """Property: Set whether action buttons are displayed."""
        self._action_buttons = bool(value)

    @property
    def searchable(self) -> bool:
        """Property: Get whether the table has a search box."""
        return self._searchable

    @searchable.setter
    def searchable(self, value: bool):
        """Property: Set whether the table has a search box."""
        self._searchable = bool(value)

    def __repr__(self):
        return (
            f"Table(name={self.name}, show_header={self.show_header}, "
            f"striped_rows={self.striped_rows}, rows_per_page={self.rows_per_page}, "
            f"columns={self.columns}, action_buttons={self.action_buttons})"
        )

class MetricCard(ViewComponent):
    """Represents a metric card / KPI card component in the dashboard.

    Args:
        name (str): The name of the metric card.
        metric_title (str): The title displayed on the metric card (default: ``title``, when that is given).
        format (str): The format for displaying the value ('number', 'currency', 'percentage', 'time').
        value_color (str): The color of the value text.
        value_size (int): The font size of the value text.
        show_trend (bool): Whether to show the trend indicator.
        positive_color (str): Color for positive trends.
        negative_color (str): Color for negative trends.
        title (str | None): Optional title for the metric card container.
        primary_color (str | None): Optional primary color.

    Attributes:
        metric_title (str): The title displayed on the metric card.
        format (str): The format for displaying the value.
        value_color (str): The color of the value text.
        value_size (int): The font size of the value text.
        show_trend (bool): Whether to show the trend indicator.
        positive_color (str): Color for positive trends.
        negative_color (str): Color for negative trends.
    """

    def __init__(
        self,
        name: str,
        metric_title: str = "Metric Title",
        format: str = "number",
        value_color: str = "#2c3e50",
        value_size: int = 32,
        show_trend: bool = True,
        positive_color: str = "#27ae60",
        negative_color: str = "#e74c3c",
        title: Optional[str] = None,
        primary_color: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        # Every other component calls it ``title``: a card given only that one shows it.
        self.metric_title = title if title and metric_title == "Metric Title" else metric_title
        self.format = format
        self.value_color = value_color
        self.value_size = value_size
        self.show_trend = show_trend
        self.positive_color = positive_color
        self.negative_color = negative_color
        self.title = title
        self.primary_color = primary_color

    @property
    def metric_title(self) -> str:
        """Property: Get the metric title."""
        return self._metric_title

    @metric_title.setter
    def metric_title(self, value: str):
        """Property: Set the metric title."""
        self._metric_title = value

    @property
    def format(self) -> str:
        """Property: Get the display format."""
        return self._format

    @format.setter
    def format(self, value: str):
        """Property: Set the display format."""
        self._format = value

    @property
    def value_color(self) -> str:
        """Property: Get the value color."""
        return self._value_color

    @value_color.setter
    def value_color(self, value: str):
        """Property: Set the value color."""
        self._value_color = value

    @property
    def value_size(self) -> int:
        """Property: Get the value font size."""
        return self._value_size

    @value_size.setter
    def value_size(self, value: int):
        """Property: Set the value font size."""
        self._value_size = value

    @property
    def show_trend(self) -> bool:
        """Property: Get whether to show trend."""
        return self._show_trend

    @show_trend.setter
    def show_trend(self, value: bool):
        """Property: Set whether to show trend."""
        self._show_trend = value

    @property
    def positive_color(self) -> str:
        """Property: Get the positive trend color."""
        return self._positive_color

    @positive_color.setter
    def positive_color(self, value: str):
        """Property: Set the positive trend color."""
        self._positive_color = value

    @property
    def negative_color(self) -> str:
        """Property: Get the negative trend color."""
        return self._negative_color

    @negative_color.setter
    def negative_color(self, value: str):
        """Property: Set the negative trend color."""
        self._negative_color = value

    @property
    def title(self) -> Optional[str]:
        """Optional[str]: Optional title for the metric card container."""
        return self._title

    @title.setter
    def title(self, value: Optional[str]):
        """Property: Set the title."""
        self._title = value

    @property
    def primary_color(self) -> Optional[str]:
        """Optional[str]: Optional primary color."""
        return self._primary_color

    @primary_color.setter
    def primary_color(self, value: Optional[str]):
        """Property: Set the primary color."""
        self._primary_color = value

    def __repr__(self):
        return (
            f"MetricCard(name={self.name}, metric_title={self.metric_title}, "
            f"format={self.format}, show_trend={self.show_trend})"
        )

class MapLayerType(Enum):
    """Supported rendering types for a :class:`MapLayer`.

    * ``points``     — ``latitude + longitude`` → Leaflet marker + popup
    * ``geojson``    — ``geometry`` (GeoJSON string) → Leaflet ``L.geoJSON`` layer
    * ``choropleth`` — ``geometry + value`` → ``GeoJSON`` with colour-scale style function + legend
    * ``heatmap``    — ``latitude + longitude [+ weight]`` → ``leaflet.heat`` heatmap
    """

    points = "points"
    geojson = "geojson"
    choropleth = "choropleth"
    heatmap = "heatmap"


class MapLayer(ViewComponent):
    """Represents a single data-bound layer on a :class:`Map`.

    A map may contain multiple ``MapLayer`` instances stacked on one tile base. Each layer binds
    to its own domain ``Class`` (DB table) and declares a ``layer_type`` controlling how rows are
    visualised. If ``layer_type`` is ``None``, :meth:`effective_layer_type` auto-detects from the
    field configuration (priority order below).

    Column contracts per ``layer_type``:

    +-------------+-------------------------------------------+----------+
    | layer_type  | Required columns                          | Optional |
    +=============+===========================================+==========+
    | points      | latitude:float, longitude:float           | label    |
    +-------------+-------------------------------------------+----------+
    | geojson     | geometry:str (GeoJSON string)             | label    |
    +-------------+-------------------------------------------+----------+
    | choropleth  | geometry:str, value:float                 | label    |
    +-------------+-------------------------------------------+----------+
    | heatmap     | latitude:float, longitude:float           | weight   |
    +-------------+-------------------------------------------+----------+

    Args:
        name (str): The name of the layer.
        layer_type (MapLayerType | None): Explicit layer type; auto-detected when ``None``.
        latitude_field (Property | None): Attribute holding latitude (points / heatmap).
        longitude_field (Property | None): Attribute holding longitude (points / heatmap).
        label_field (Property | None): Attribute used as popup label.
        weight_field (Property | None): Attribute holding heatmap intensity weight.
        geojson_field (Property | None): Attribute holding a GeoJSON string (geojson / choropleth).
        value_field (Property | None): Numeric attribute for choropleth colour scale.
        label (str | None): What the legend calls the layer; its ``name`` when ``None``.
        **kwargs: Forwarded to :class:`ViewComponent` (e.g. ``data_binding``, ``styling``).
    """

    def __init__(
        self,
        name: str,
        layer_type: Optional[MapLayerType] = None,
        latitude_field: Optional[Property] = None,
        longitude_field: Optional[Property] = None,
        label_field: Optional[Property] = None,
        weight_field: Optional[Property] = None,
        geojson_field: Optional[Property] = None,
        value_field: Optional[Property] = None,
        label: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.label = label
        self.layer_type = layer_type
        self.latitude_field = latitude_field
        self.longitude_field = longitude_field
        self.label_field = label_field
        self.weight_field = weight_field
        self.geojson_field = geojson_field
        self.value_field = value_field

    # --- layer_type ---
    @property
    def layer_type(self) -> Optional[MapLayerType]:
        """Optional[MapLayerType]: Explicit layer type; ``None`` triggers auto-detection."""
        return self._layer_type

    @layer_type.setter
    def layer_type(self, value: Optional[MapLayerType]):
        if value is not None and not isinstance(value, MapLayerType):
            raise ValueError(f"layer_type must be a MapLayerType value, got {value!r}.")
        self._layer_type = value

    # --- latitude_field ---
    @property
    def latitude_field(self) -> Optional[Property]:
        """Optional[Property]: Attribute holding latitude values (points / heatmap)."""
        return self._latitude_field

    @latitude_field.setter
    def latitude_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"latitude_field must be a Property instance, got {type(value)}")
        self._latitude_field = value

    # --- longitude_field ---
    @property
    def longitude_field(self) -> Optional[Property]:
        """Optional[Property]: Attribute holding longitude values (points / heatmap)."""
        return self._longitude_field

    @longitude_field.setter
    def longitude_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"longitude_field must be a Property instance, got {type(value)}")
        self._longitude_field = value

    # --- label_field ---
    @property
    def label_field(self) -> Optional[Property]:
        """Optional[Property]: Attribute used as the marker / polygon popup label."""
        return self._label_field

    @label_field.setter
    def label_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"label_field must be a Property instance, got {type(value)}")
        self._label_field = value

    # --- weight_field ---
    @property
    def weight_field(self) -> Optional[Property]:
        """Optional[Property]: Attribute holding the heatmap intensity weight (0.0–1.0)."""
        return self._weight_field

    @weight_field.setter
    def weight_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"weight_field must be a Property instance, got {type(value)}")
        self._weight_field = value

    # --- geojson_field ---
    @property
    def geojson_field(self) -> Optional[Property]:
        """Optional[Property]: Attribute holding a GeoJSON string (geojson / choropleth)."""
        return self._geojson_field

    @geojson_field.setter
    def geojson_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"geojson_field must be a Property instance, got {type(value)}")
        self._geojson_field = value

    # --- value_field ---
    @property
    def value_field(self) -> Optional[Property]:
        """Optional[Property]: Numeric attribute used for choropleth colour scaling."""
        return self._value_field

    @value_field.setter
    def value_field(self, value: Optional[Property]):
        if value is not None and not isinstance(value, Property):
            raise TypeError(f"value_field must be a Property instance, got {type(value)}")
        self._value_field = value

    def effective_layer_type(self) -> MapLayerType:
        """Return the effective :class:`MapLayerType`, auto-detecting from field config when unset.

        Detection priority:
        1. Explicit ``layer_type`` — returned as-is.
        2. ``geojson_field`` **and** ``value_field`` set → ``choropleth``
        3. ``geojson_field`` set → ``geojson``
        4. ``weight_field`` set → ``heatmap``
        5. ``latitude_field`` **and** ``longitude_field`` set → ``points``
        6. Attribute-name inspection of the bound domain class:

           - attribute ``geometry`` present → ``geojson`` (``choropleth`` if ``value`` also present)
           - attributes ``latitude``/``lat`` **and** ``longitude``/``lng``/``lon`` + ``weight``
             → ``heatmap``
           - attributes ``latitude``/``lat`` **and** ``longitude``/``lng``/``lon`` → ``points``

        7. Default: ``points``.
        """
        if self._layer_type is not None:
            return self._layer_type

        # Field-reference hints (explicit bindings take priority over name inspection)
        if self._geojson_field is not None:
            return MapLayerType.choropleth if self._value_field is not None else MapLayerType.geojson
        if self._weight_field is not None:
            return MapLayerType.heatmap
        if self._latitude_field is not None and self._longitude_field is not None:
            return MapLayerType.points

        # Attribute-name inspection of the bound domain class
        domain_class = self.data_binding.domain_concept if self.data_binding else None
        if domain_class is not None:
            attr_names = {a.name.lower() for a in domain_class.all_attributes()}
            if "geometry" in attr_names:
                return MapLayerType.choropleth if "value" in attr_names else MapLayerType.geojson
            has_lat = bool(attr_names & {"latitude", "lat"})
            has_lng = bool(attr_names & {"longitude", "lng", "lon"})
            if has_lat and has_lng:
                return MapLayerType.heatmap if "weight" in attr_names else MapLayerType.points

        return MapLayerType.points

    def __repr__(self):
        return (
            f"MapLayer(name={self.name}, layer_type={self.layer_type}, "
            f"data_binding={self.data_binding})"
        )


# The centre and zoom of a map nobody set them on: this metamodel's, and what the web editor writes.
_DEFAULT_MAP_VIEWS = {(0.0, 0.0, 10), (49.6116, 6.1319, 12)}


class Map(ViewComponent):
    """Represents an interactive map component that displays OpenStreetMap tiles via Leaflet.

    A map contains one or more :class:`MapLayer` instances stacked on a single tile base. Each
    layer binds to its own domain ``Class`` (DB table) and declares a ``layer_type`` controlling
    how rows are visualised. When the map has no layers a static tile view is shown at the
    configured centre and zoom.

    Args:
        name (str): The name of the map component.
        title (str | None): Optional display title shown above the map.
        center_latitude (float): Initial map centre latitude (default: 0.0).
        center_longitude (float): Initial map centre longitude (default: 0.0).
        zoom (int): Initial zoom level (default: 10).
        fit_to_data (bool | None): Whether the map opens on its markers and shapes instead of the
            centre and zoom. ``None`` (default) decides: see :meth:`effective_fit_to_data`.
        layers (list[MapLayer] | None): Data layers to render; defaults to an empty list.
        data (list | None): Deprecated, ignored — kept so pre-7.14 ``Map(name, data=[...])``
            callers fail softly instead of binding the list to another parameter.
        **kwargs: Forwarded to :class:`ViewComponent` (e.g. ``styling``).
    """

    def __init__(
        self,
        name: str,
        *,
        title: Optional[str] = None,
        center_latitude: float = 0.0,
        center_longitude: float = 0.0,
        zoom: int = 10,
        fit_to_data: Optional[bool] = None,
        layers: Optional[list] = None,
        data: Optional[list] = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.title = title
        self.center_latitude = center_latitude
        self.center_longitude = center_longitude
        self.zoom = zoom
        self.fit_to_data = fit_to_data
        self.layers = layers
        if data is not None:
            warnings.warn(
                "Map(data=...) is deprecated and ignored; bind rows through MapLayer "
                "data bindings instead.",
                DeprecationWarning,
                stacklevel=2,
            )

    # --- title ---
    @property
    def title(self) -> Optional[str]:
        """Optional[str]: Display title shown above the map."""
        return self._title

    @title.setter
    def title(self, value: Optional[str]):
        """Set the display title."""
        self._title = value

    # --- center_latitude ---
    @property
    def center_latitude(self) -> Optional[float]:
        """Optional[float]: Initial map centre latitude."""
        return self._center_latitude

    @center_latitude.setter
    def center_latitude(self, value: Optional[float]):
        """Set the initial map centre latitude."""
        self._center_latitude = value

    # --- center_longitude ---
    @property
    def center_longitude(self) -> Optional[float]:
        """Optional[float]: Initial map centre longitude."""
        return self._center_longitude

    @center_longitude.setter
    def center_longitude(self, value: Optional[float]):
        """Set the initial map centre longitude."""
        self._center_longitude = value

    # --- zoom ---
    @property
    def zoom(self) -> Optional[int]:
        """Optional[int]: Initial zoom level."""
        return self._zoom

    @zoom.setter
    def zoom(self, value: Optional[int]):
        """Set the initial zoom level."""
        self._zoom = value

    # --- fit_to_data ---
    @property
    def fit_to_data(self) -> Optional[bool]:
        """Optional[bool]: Whether the map opens on its data; ``None`` when it was not said."""
        return self._fit_to_data

    @fit_to_data.setter
    def fit_to_data(self, value: Optional[bool]):
        """Set whether the map opens on its data."""
        self._fit_to_data = value

    def effective_fit_to_data(self) -> bool:
        """Whether the map opens on its data: as set, else when nobody chose a centre or a zoom."""
        if self._fit_to_data is not None:
            return self._fit_to_data
        return (self.center_latitude, self.center_longitude, self.zoom) in _DEFAULT_MAP_VIEWS

    # --- layers ---
    @property
    def layers(self) -> list:
        """list[MapLayer]: Data layers rendered on this map (in order, bottom to top)."""
        return self._layers

    @layers.setter
    def layers(self, value: Optional[list]):
        """Set the layers list; each item must be a :class:`MapLayer` instance."""
        if value is None:
            self._layers = []
        else:
            for item in value:
                if not isinstance(item, MapLayer):
                    raise TypeError(f"Each layer must be a MapLayer instance, got {type(item)}")
            self._layers = list(value)

    def __repr__(self):
        return (
            f"Map(name={self.name}, title={self.title}, "
            f"center=({self.center_latitude}, {self.center_longitude}), zoom={self.zoom}, "
            f"layers={self.layers})"
        )


class WorldMap(Map):
    """Represents a world-scale map component.

    Thin subclass of :class:`Map` — accepts all the same keyword arguments and forwards them
    unchanged.  Provides a semantic distinction for components that display a global map view.

    Args:
        name (str): The name of the world map.
        **kwargs: Forwarded to :class:`Map`.
    """

    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)


class LocationMap(Map):
    """Represents a location/point-of-interest map component.

    Thin subclass of :class:`Map` — accepts all the same keyword arguments and forwards them
    unchanged.  Provides a semantic distinction for components focused on one or more specific
    locations (e.g. a store-locator or delivery-tracking view).

    Args:
        name (str): The name of the location map.
        **kwargs: Forwarded to :class:`Map`.
    """

    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)
