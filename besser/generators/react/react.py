"""
React generator entry point.
Splits rendering and serialization logic into mixins for clarity.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from typing import Any, Dict, Sequence, Set, Tuple

from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.generators.gui.gui_audio import ReadAloudBudget
from besser.generators.regeneration import EarlierOutput
from besser.utilities.generation_trace import traced_environment

from .api_client import API_CLIENT_TEMPLATES, api_client_context, register_api_client_filters
from .editor_colors import follow_dark_setting
from .element_styles import element_rule, embedded_fonts, over_inline_styles
from .page_builder import PageBuilderMixin
from .serialization import GuiSerializationMixin
from .used_files import (
    ACCOUNTS, CHARTS, STYLESHEET, TEMPLATES, charts_to_load, component_names, imported_files, library_templates,
    packages_left_out, users_code, without_packages,
)

logger = logging.getLogger(__name__)


def _copy_template_file(src: str, dest: str) -> str:
    """Copy a non-Jinja template file, normalising CRLF in text files. Returns its text, empty for a binary file.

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
        return ""
    text = text.replace("\r\n", "\n")
    with open(dest, mode="w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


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
                 route_choice=None, components: Sequence[str] = None):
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
        ``components``: components to write although no page uses them, for code of your own: ``["FormBlock"]``.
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
        self.components = list(components or ())
        unknown = sorted(set(self.components) - set(component_names()))
        if unknown:
            raise ValueError(f"components: there is no {', '.join(unknown)}. There are: {', '.join(component_names())}")
        self.env = traced_environment(
            TEMPLATES,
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
        # What the run wrote, by path; empty for a file that is not text
        self._texts: Dict[str, str] = {}

    def generate(self):
        """
        Generates React TS code based on the provided BUML and GUI models: the files every app has, the pages, and of the
        component library the files they and the user's own code import (``used_files``).
        """
        earlier = self._earlier_output()
        users = users_code(earlier)
        # Files of the user's own, which no generated one may replace, and pages edited with a menu written on them
        own = {rel for rel in users if earlier.recorded and rel not in earlier.recorded}
        self._own_component_names = {os.path.basename(rel).partition(".")[0] for rel in own}
        self._own_menu_pages = {rel for rel in users if "<MenuExtras" in earlier.recorded.get(rel, "")}
        self._pages_edited_without_top = {rel: text for rel, text in users.items()
                                          if "<PageExtras" in (page := earlier.recorded.get(rel, "")) and " top />" not in page}
        self._uses_page_tops = "pageTops" in users.get(self.frontend_extension_file, "")
        self._texts = {}
        self._api_context = api_client_context(self.model, self.list_search, self.uniform_responses, self.route_choice)
        context = self._build_generation_context()
        context.update(self._api_context)
        used_component_types = self._get_used_component_types()
        context["chats_without_agent"] = {name: why for name, why in self.chats.items() if why}
        context["a_chat_connects"] = ("AgentComponent" in used_component_types
                                      and (not self.chats or None in self.chats.values()))

        # Written after the pages, with their styles, and after the components, with what the app uses of them.
        style_files = ("src/design.css.j2", "src/index.tsx.j2")
        last_files = ("src/index.css.j2", "vite.config.ts.j2", "package.json.j2", "package-lock.json.j2")
        library = library_templates()
        for root, _, files in os.walk(TEMPLATES):
            for file_name in files:
                template = os.path.relpath(os.path.join(root, file_name), TEMPLATES).replace(os.sep, "/")
                if (template not in (*style_files, *last_files, *library.values())
                        and not template.startswith("src/fonts/")):
                    self._write_template(template, context)

        self._generate_pages()

        context["element_rules"] = [element_rule(*entry) for entry in self._element_styles.items()]
        context["inline_styled"] = self._inline_styled
        context["has_design"] = bool(self.gui_model.stylesheet or context["element_rules"])
        context["embedded_fonts"] = embedded_fonts("\n".join([self.gui_model.stylesheet, *context["element_rules"]]))
        for template in style_files:
            if context["has_design"] or template != "src/design.css.j2":
                self._write_template(template, context)
        if context["embedded_fonts"]:
            for font_file in ("OFL.txt", *(f"{family}-Variable.woff2" for family in context["embedded_fonts"])):
                self._write_template(f"src/fonts/{font_file}", context)

        self._write_library(library, earlier, users, own, context, used_component_types)

        code = [*users.values(), *self._texts.values()]
        naming = [*(text for rel, text in users.items() if rel != STYLESHEET), *self._texts.values()]
        before = "" if earlier.drop_unused else earlier.recorded.get(STYLESHEET) or earlier.text(STYLESHEET) or ""
        # A rule of index.css for the class ``name`` is written when code uses it, or when the app has the rule
        context["uses"] = lambda name: (any(name in text for text in naming)
                                        or bool(re.search(rf"^ *(?::where\()?\.{name}[\w-]*[ ,]", before, re.MULTILINE)))
        context["files"] = self._texts
        left_out = packages_left_out(library, self._texts, code)
        for template in last_files:
            self._write_template(template, context, left_out if template.startswith("package") else ())

    def _write_template(self, template: str, context: Dict[str, Any], left_out: Set[str] = frozenset()) -> None:
        """Write the file of ``template``, a path in the templates folder, and keep its text. ``left_out`` are the npm
        packages that a package file must not name."""
        rel_path = template.removesuffix(".j2")
        file_path = self.build_generation_path(file_name=rel_path)
        try:
            if template.endswith(".j2"):
                rendered = self.env.get_template(template).render(**context)
                # Written with "\n" endings: a text-mode write turns "\n" into os.linesep,
                # so a Windows host produced a CRLF workspace from LF templates.
                self._write_traced(rel_path, without_packages(rendered, left_out) if left_out else rendered)
            else:
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                self._texts[rel_path] = _copy_template_file(os.path.join(TEMPLATES, template), file_path)
        except Exception as exc:
            logger.error("Error generating %s from %s: %s", file_path, template, exc)
            raise

    def _as_written(self, template: str, context: Dict[str, Any]) -> str:
        """The text that :meth:`_write_template` writes for ``template``."""
        if template.endswith(".j2"):
            return self.env.get_template(template).render(**context)
        with open(os.path.join(TEMPLATES, template), encoding="utf-8") as source:
            return source.read()

    def _write_traced(self, relative_path: str, rendered: str, *sources, **options) -> str:
        code = super()._write_traced(relative_path, rendered, *sources, **options)
        self._texts[relative_path] = code
        return code

    def _write_library(self, library: Dict[str, str], earlier: EarlierOutput, users: Dict[str, str], own: Set[str],
                       context: Dict[str, Any], used_component_types: Set[str]) -> None:
        """Write the files of the component library that the files written so far, and ``users``, the user's own code,
        reach; those the option ``components`` names; and those the app has already. ``own`` are files the user wrote
        under a name of the library: they stay."""
        offered = {rel: template for rel, template in library.items()
                   if not rel.startswith(ACCOUNTS) or self._takes_accounts_file(rel, used_component_types)}
        wanted = {component_names()[name] for name in self.components} | (users.keys() & offered.keys())
        if not earlier.drop_unused:
            wanted |= {rel for rel in offered if not rel.startswith(ACCOUNTS) and earlier.has(rel)}
        for rel, text in (*self._texts.items(), *users.items()):
            wanted |= imported_files(rel, text, offered)
        # Its owner deleted it, and importing it would break the build
        deleted = {rel for rel in wanted if rel in earlier.recorded and earlier.text(rel) is None}
        charts = charts_to_load(users, list(self._texts.values()), wanted - deleted)
        context["charts"] = {name: os.path.basename(CHARTS[name]).removesuffix(".tsx") for name in charts}
        while wanted:
            rel = min(wanted)
            wanted.discard(rel)
            # A file as BESSER writes it is not the user's: a plain generate() left it there without recording it
            if rel in own and users[rel].replace("\r\n", "\n") != self._as_written(offered[rel], context):
                if any(imported_files(path, text, [rel]) for path, text in self._texts.items()):
                    logger.warning("%s is your own file and is kept: the generated code uses it in place of BESSER's", rel)
                self._texts[rel] = users[rel]
                continue
            self._write_template(offered[rel], context)
            wanted |= imported_files(rel, self._texts[rel], offered) - self._texts.keys()

    def _takes_accounts_file(self, rel_path: str, used_component_types: Set[str]) -> bool:
        """Whether an app gets this file of ``src/accounts``: with accounts, and to sign in on a page, with a login
        component."""
        if os.path.basename(rel_path) in ("SignInPanel.tsx", "providers.ts", "signIn.css"):
            return self.accounts and "LoginComponent" in used_component_types
        return self.accounts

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
