"""
React generator entry point.
Splits rendering and serialization logic into mixins for clarity.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Dict, Tuple

from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.generators.gui.gui_audio import ReadAloudBudget
from besser.utilities.generation_trace import traced_environment

from .api_client import API_CLIENT_TEMPLATES, api_client_context, register_api_client_filters
from .editor_colors import follow_dark_setting
from .page_builder import PageBuilderMixin
from .serialization import GuiSerializationMixin

logger = logging.getLogger(__name__)


def _copy_template_file(src: str, dest: str) -> None:
    """Copy a non-Jinja template file, normalising CRLF in text files.

    git checks these templates out with CRLF on Windows (core.autocrlf), so a
    verbatim copy shipped CRLF into the generated workspace while every
    Jinja-rendered file stayed LF. Text files are rewritten (copy2's metadata
    is not preserved for them); binary assets are copied byte-for-byte.
    """
    with open(src, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        shutil.copy2(src, dest)
        return
    with open(dest, mode="w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


class ReactGenerator(GuiSerializationMixin, PageBuilderMixin, GeneratorInterface):
    """
    Generates React code based on BUML and GUI models.
    Walks templates, renders them with serialized GUI metadata, and builds pages.
    """

    regenerable = True
    # The generated app loads what this file exports (src/extensions.runtime.tsx): hand-written pages, menu
    # entries, table columns and links, sections of a page. It is the user's: not generated, kept by regenerate.
    frontend_extension_file = "src/extensions.tsx"
    # The border of a generated field follows the device's dark setting; one the design sets replaces it.
    _FORM_CONTROL_STYLE = {**PageBuilderMixin._FORM_CONTROL_STYLE, "border": "1px solid var(--bsr-border, #cbd5e1)"}

    def __init__(self, model: DomainModel, gui_model: GUIModel, output_dir: str = None, app_name: str = None,
                 built_with_besser: bool = True,
                 read_aloud_audio: bool = False, openai_api_key: str = None,
                 read_aloud_budget: ReadAloudBudget = None):
        """
        ``read_aloud_audio``: synthesize the audio of read-aloud texts while generating (the one
        step that calls an external service); off by default. When on and no TTS key is
        available this raises ``ReadAloudAudioError``.
        ``openai_api_key``: key for that call; falls back to ``OPENAI_API_KEY``.
        ``read_aloud_budget``: the request's audio cap, shared by every app one request generates.
        """
        super().__init__(model, output_dir)
        self.read_aloud_audio = read_aloud_audio
        self.openai_api_key = openai_api_key
        self.read_aloud_budget = read_aloud_budget or ReadAloudBudget()
        self.gui_model = gui_model
        # The application's name as its users see it (browser tab, README)
        self.app_name = app_name
        # A small "Built with BESSER" link at the foot of the app
        self.built_with_besser = built_with_besser
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        self.env = traced_environment(
            templates_path,
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.do"],
            variable_start_string="[[",
            variable_end_string="]]",
        )
        register_api_client_filters(self.env)
        self.env.filters["follow_dark_setting"] = follow_dark_setting
        self._style_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self._api_context: Dict[str, Any] = {}
        self._deferred_ends = None  # filled in on first use (_is_deferred)

    def generate(self):
        """
        Generates React TS code based on the provided BUML and GUI models.
        Generates all files from the templates directory, preserving structure and file names (removing .j2 extension).
        Generates all chart component files (ChartBlock imports them unconditionally).
        """

        self._api_context = api_client_context(self.model)
        context = self._build_generation_context()
        context.update(self._api_context)
        used_component_types = self._get_used_component_types()

        def generate_file_from_template(rel_template_path: str):
            if rel_template_path.endswith(".j2"):
                rel_output_path = rel_template_path[:-3]
            else:
                rel_output_path = rel_template_path

            file_path = self.build_generation_path(file_name=rel_output_path)
            try:
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                template = self.env.get_template(rel_template_path.replace("\\", "/"))
                generated_code = template.render(**context)
                # Written with "\n" endings: a text-mode write turns "\n" into os.linesep,
                # so a Windows host produced a CRLF workspace from LF templates.
                self._write_traced(rel_output_path.replace("\\", "/"), generated_code)
            except Exception as exc:
                logger.error("Error generating %s from %s: %s", file_path, rel_template_path, exc)
                raise

        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        for root, _, files in os.walk(templates_path):
            for file_name in files:
                abs_template_path = os.path.join(root, file_name)
                rel_template_path = os.path.relpath(abs_template_path, templates_path)

                if not self._should_generate_file(rel_template_path, used_component_types):
                    continue

                if file_name.endswith(".j2"):
                    generate_file_from_template(rel_template_path)
                else:
                    rel_output_path = rel_template_path
                    dest_path = self.build_generation_path(file_name=rel_output_path)
                    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                    _copy_template_file(abs_template_path, dest_path)

        self._generate_pages()

    def generate_api_client(self) -> list:
        """Write only the typed API client (``src/api/generated/``), exactly as ``generate`` does.

        It needs the domain model alone, so a frontend without a GUI model gets it too.
        Returns the paths written, relative to the output directory.
        """
        written = []
        with self._placeholders_pruned():
            context = api_client_context(self.model)
            for template in API_CLIENT_TEMPLATES:
                self._write_traced(template[:-3], self.env.get_template(template).render(**context))
                written.append(template[:-3])
        return written

    def _should_generate_file(self, rel_path: str, used_component_types: set) -> bool:
        """Determine if a file should be generated based on component usage."""
        # MapBlock (and its leaflet deps in package.json.j2) only ship when the
        # GUI model actually contains a Map component.
        if os.path.basename(rel_path) == "MapBlock.tsx":
            return "Map" in used_component_types

        # TableBlock imports the table components, which ship with a table (component_template_map below).
        if os.path.basename(rel_path) == "TableBlock.tsx":
            return "Table" in used_component_types

        # The agent chat widget and its background image only ship with an agent component.
        if os.path.basename(rel_path) in ("AgentComponent.tsx.j2", "agent_back.png"):
            return "AgentComponent" in used_component_types

        # design.css (and its import in index.tsx) only ship with a stylesheet.
        if os.path.basename(rel_path) == "design.css.j2":
            return bool(getattr(self.gui_model, "stylesheet", ""))

        if "charts" + os.sep not in rel_path and "table" + os.sep not in rel_path:
            return True

        if "charts" + os.sep in rel_path:
            return True

        component_template_map = {
            "LineChart": ["LineChartComponent.tsx.j2"],
            "BarChart": ["BarChartComponent.tsx.j2"],
            "PieChart": ["PieChartComponent.tsx.j2"],
            "RadarChart": ["RadarChartComponent.tsx.j2"],
            "RadialBarChart": ["RadialBarChartComponent.tsx.j2"],
            "Table": [
                "TableComponent.tsx.j2",
                "TableComponent.css.j2",
                "ColumnFilter.tsx.j2",
                "ColumnSort.tsx.j2",
                "tableData.ts",
            ],
            "MetricCard": ["MetricCardComponent.tsx.j2"],
        }

        file_name = os.path.basename(rel_path)
        for component_type, template_files in component_template_map.items():
            if file_name in template_files:
                return component_type in used_component_types

        return True
