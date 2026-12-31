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
from .element_styles import element_rule, embedded_fonts, over_inline_styles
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

    def __init__(self, model: DomainModel, gui_model: GUIModel, output_dir: str = None, app_name: str = None,
                 built_with_besser: bool = True,
                 read_aloud_audio: bool = False, openai_api_key: str = None,
                 read_aloud_budget: ReadAloudBudget = None, list_search: bool = False,
                 accounts: bool = False, chats: Dict[str, str | None] = None, uniform_responses: bool = False,
                 route_choice=None):
        """
        ``read_aloud_audio``: synthesize the audio of read-aloud texts while generating (the one
        step that calls an external service); off by default. When on and no TTS key is
        available this raises ``ReadAloudAudioError``.
        ``openai_api_key``: key for that call; falls back to ``OPENAI_API_KEY``.
        ``read_aloud_budget``: the request's audio cap, shared by every app one request generates.
        ``list_search``: whether the backend is generated with it (the types of the API client).
        ``uniform_responses``: whether the backend is generated with it (what the API client reads from an answer).
        ``route_choice``: the routes the backend is generated with (``backend/route_choice.py``); None for all.
        ``accounts``: people sign in before they see the app (``src/accounts``), for a backend generated with
        ``accounts``, which answers only them. With a ``LoginComponent`` in the GUI model they do so on its page;
        without ``accounts`` that component only says that it needs the backend.
        ``chats``: by the ``agent_name`` of a chat (``""`` without one), why it has no agent to talk to, which the
        chat then shows instead of connecting. A chat with ``None``, or not in here, connects.
        """
        super().__init__(model, output_dir)
        self.read_aloud_audio = read_aloud_audio
        self.openai_api_key = openai_api_key
        self.read_aloud_budget = read_aloud_budget or ReadAloudBudget()
        self.gui_model = gui_model
        self.list_search = list_search
        self.uniform_responses = uniform_responses
        # The application's name as its users see it (browser tab, README)
        self.app_name = app_name
        # A small "Built with BESSER" link at the foot of the app
        self.built_with_besser = built_with_besser
        self.accounts = accounts
        self.route_choice = route_choice
        self.chats = dict(chats or {})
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
        self.env.filters["over_inline_styles"] = over_inline_styles
        self._style_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self._api_context: Dict[str, Any] = {}

    def generate(self):
        """
        Generates React TS code based on the provided BUML and GUI models.
        Generates all files from the templates directory, preserving structure and file names (removing .j2 extension).
        Generates all chart component files (ChartBlock imports them unconditionally).
        """

        self._api_context = api_client_context(self.model, self.list_search, self.uniform_responses, self.route_choice)
        context = self._build_generation_context()
        context.update(self._api_context)
        used_component_types = self._get_used_component_types()
        context["chats_without_agent"] = {name: why for name, why in self.chats.items() if why}
        context["a_chat_connects"] = ("AgentComponent" in used_component_types
                                      and (not self.chats or None in self.chats.values()))

        # Files that depend on the styles of the elements the pages render: written after the pages.
        style_files = ("index.css.j2", "design.css.j2", "index.tsx.j2")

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

                if file_name in style_files or os.path.basename(root) == "fonts":
                    continue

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

        context["element_rules"] = [element_rule(*entry) for entry in self._element_styles.items()]
        context["inline_styled"] = self._inline_styled
        context["has_design"] = bool(self.gui_model.stylesheet or context["element_rules"])
        context["embedded_fonts"] = embedded_fonts("\n".join([self.gui_model.stylesheet, *context["element_rules"]]))
        for file_name in style_files:
            if context["has_design"] or file_name != "design.css.j2":
                generate_file_from_template(os.path.join("src", file_name))
        if context["embedded_fonts"]:
            fonts = os.path.join("src", "fonts")
            os.makedirs(self.build_generation_path(file_name=fonts), exist_ok=True)
            for font_file in ("OFL.txt", *(f"{family}-Variable.woff2" for family in context["embedded_fonts"])):
                _copy_template_file(os.path.join(templates_path, fonts, font_file),
                                    self.build_generation_path(file_name=os.path.join(fonts, font_file)))

    def generate_api_client(self) -> list:
        """Write only the typed API client (``src/api/generated/``), exactly as ``generate`` does.

        It needs the domain model alone, so a frontend without a GUI model gets it too.
        Returns the paths written, relative to the output directory.
        """
        written = []
        with self._placeholders_pruned():
            context = api_client_context(self.model, self.list_search, self.uniform_responses, self.route_choice)
            for template in API_CLIENT_TEMPLATES:
                self._write_traced(template[:-3], self.env.get_template(template).render(**context))
                written.append(template[:-3])
        return written

    def _should_generate_file(self, rel_path: str, used_component_types: set) -> bool:
        """Determine if a file should be generated based on component usage."""
        if os.path.join("src", "accounts") + os.sep in rel_path:
            if os.path.basename(rel_path) in ("SignInPanel.tsx", "providers.ts", "signIn.css"):
                return self.accounts and "LoginComponent" in used_component_types
            return self.accounts

        # MapBlock (and its leaflet deps in package.json.j2) only ship when the
        # GUI model actually contains a Map component.
        if os.path.basename(rel_path) == "MapBlock.tsx":
            return "Map" in used_component_types

        # TableBlock imports the table components, which ship with a table (component_template_map below).
        if os.path.basename(rel_path) == "TableBlock.tsx":
            return "Table" in used_component_types

        if os.path.basename(rel_path) in ("RecordDetails.tsx", "RecordDetails.css"):
            return "RecordDetails" in used_component_types

        # The agent chat widget and its background image only ship with an agent component.
        if os.path.basename(rel_path) in ("AgentComponent.tsx.j2", "agent_back.png"):
            return "AgentComponent" in used_component_types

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
            # tableData.ts is not listed: a card list uses it too
            "Table": [
                "TableComponent.tsx.j2",
                "TableComponent.css.j2",
                "ColumnFilter.tsx.j2",
                "ColumnSort.tsx.j2",
            ],
            "MetricCard": ["MetricCardComponent.tsx.j2"],
        }

        file_name = os.path.basename(rel_path)
        for component_type, template_files in component_template_map.items():
            if file_name in template_files:
                return component_type in used_component_types

        return True
