from __future__ import annotations

import json
import logging
import os
import re
from typing import AbstractSet, Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from jinja2 import DictLoader

from besser.BUML.metamodel.gui.graphical_ui import LOOSE_TEXT_TAG
from besser.utilities.generation_trace import extract_trace_regions, trace_source, traced_environment
from besser.utilities.provenance import BESSER_URL

from .current_link import CURRENT_CLASS, mark_current_links
from .login import NO_BACKEND, holds_login
from .menu_button import NO_MENU_TAGS, add_menu_buttons, is_menu
from .routes import page_route
from .serialization import readable_name
from .shared_parts import OWN_MENU, SharedPart, find_shared_parts, link_address

logger = logging.getLogger(__name__)

# Inline SVG elements, by lowercase name, with the casing React needs.
_SVG_TAGS = {name.lower(): name for name in (
    "svg", "g", "defs", "symbol", "use", "image", "path", "rect", "circle", "ellipse",
    "line", "polyline", "polygon", "text", "tspan", "textPath", "desc",
    "linearGradient", "radialGradient", "stop", "pattern", "clipPath", "mask", "marker",
    "filter", "feGaussianBlur", "feOffset", "feDropShadow", "feFlood", "feComposite",
    "feColorMatrix", "feBlend", "feMerge", "feMergeNode",
)}


# Wraps text built in Python in the trace markers of the element it renders: the pages are built from strings
# rather than templates, but their regions are recorded by the same tag.
_TRACED_TEXT = traced_environment(
    DictLoader({"page_builder.py": "{% trace element, label %}{{ text }}{% endtrace %}"})
).get_template("page_builder.py")

# A small link back to BESSER at the foot of every page.
_BUILT_WITH_BESSER = (
    "        <footer style={{ padding: \"12px 16px\", textAlign: \"center\", fontSize: \"12px\", opacity: 0.7 }}>\n"
    f"          <a href=\"{BESSER_URL}\" target=\"_blank\" rel=\"noopener noreferrer\" style={{{{ color: \"inherit\" }}}}>\n"
    "            Built with BESSER\n"
    "          </a>\n"
    "        </footer>\n"
)


# Names App.tsx and the page files import or declare: a page component of the same name would shadow them.
_RESERVED_COMPONENT_NAMES = frozenset({
    "App", "React", "Routes", "Route", "Navigate", "TableProvider",
    "PageExtras", "MenuExtras", "ReadAloud", "ChartBlock", "TableBlock", "MetricCardBlock", "MapBlock",
    "DataListBlock", "CardListBlock", "AgentComponent", "MethodButton", "FormBlock", "FormSubmit", "CrudButton",
    "LookupSelect", "LookupMultiSelect",
    "AlertBlock", "ToggleInput", "SliderInput", "RatingInput", "TagsInput", "OTPInput", "DateRangeInput",
    "MultiSelectInput", "ColorInput", "RecordDetails", "RecordProvider", "MenuButton",
})
# Those of an app with a login component
_LOGIN_COMPONENT_NAMES = frozenset({"SignInPanel", "SignedInOnly"})
# What a page to sign in on shows to everybody. Anything else asks the API of the app, which answers only somebody
# signed in; buttons and forms are looked at one by one (_needs_account).
_OPEN_TYPES = frozenset({
    "container", "wrapper", "component", "text", "link", "link-button", "image", "menu", "menu-button", "input", "alert",
    "embedded-content", "agent-component", "login",
})
# What src/extensions.tsx adds above the content of a page, as the page shows it
_PAGE_TOP = re.compile(r"(?: *<SignedInOnly>\n)? *<PageExtras [^\n]* top />\n(?: *</SignedInOnly>\n)?")
_PLAIN_ATTRIBUTE = re.compile(r"(aria|data)(-[a-z0-9]+)+")
"""An HTML attribute that TSX takes on every element, whatever its name."""


_HTML_ENTITY = re.compile(r"&#?\w+;")


def jsx_attribute(name: str, value: str) -> str:
    """``name="value"`` as a JSX attribute that holds exactly ``value``.

    JSX reads the text between the quotes as it stands, except that it decodes HTML entities: a value that
    JSON has to escape (``"``, ``\\``, a line break) or that holds an entity is written as ``name={"value"}``.
    """
    text = json.dumps(value, ensure_ascii=False)
    return f"{name}={{{text}}}" if "\\" in text or _HTML_ENTITY.search(text) else f"{name}={text}"


def json_lines(value: Any, indent: int, width: int) -> str:
    """``value`` as JSON, a list or object across lines only when it does not fit in ``width`` from ``indent`` on."""
    text = json.dumps(value, ensure_ascii=False)
    if indent + len(text) <= width or not value or not isinstance(value, (list, dict)):
        return text
    inner = " " * (indent + 2)
    if isinstance(value, dict):
        entries = [f"{json.dumps(key, ensure_ascii=False)}: {json_lines(item, indent + 2, width)}"
                   for key, item in value.items()]
    else:
        entries = [json_lines(item, indent + 2, width) for item in value]
    opening, closing = "{}" if isinstance(value, dict) else "[]"
    return opening + "\n" + inner + (",\n" + inner).join(entries) + "\n" + " " * indent + closing


# What a table and its columns are without the setting (TableComponent.tsx): a page says only what differs
_TABLE_DEFAULTS = {"showHeader": True, "stripedRows": False, "showPagination": True}
_COLUMN_DEFAULTS = {"required": False, "nullable": False, "defaultValue": None}


def _without_defaults(options: Dict[str, Any]) -> Dict[str, Any]:
    """The options of a table without those that say what holds anyway."""
    def told(entries: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in entries.items() if key not in defaults or value is not defaults[key]}

    return {
        key: [told(column, _COLUMN_DEFAULTS) if isinstance(column, dict) else column for column in value]
        if key in ("columns", "formColumns") and isinstance(value, list) else value
        for key, value in told(options, _TABLE_DEFAULTS).items()
    }


def _is_page_address(address: Optional[str]) -> bool:
    """Whether *address* opens a page of the web or of the app, not code (``javascript:``) or a document it holds
    (``data:``). A browser skips the control characters and spaces that a scheme is written with."""
    text = "".join(char for char in str(address or "") if char > " ")
    scheme = re.match(r"([a-z][a-z0-9+.-]*):", text, re.IGNORECASE)
    return bool(text) and (scheme is None or scheme[1].lower() in ("http", "https"))


def _shown_parts(node: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """``node`` and the parts in it, without the boxes whose links are not the menu of the page."""
    yield node
    for child in node.get("children") or []:
        if (child.get("tag") or "").lower() not in NO_MENU_TAGS:
            yield from _shown_parts(child)


def _page_top(components: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Where the content of a serialized page begins: the list that holds it, and the place in that list. This is the
    start of its ``<main>``, and behind the menu or header that comes before the first table, form or the like."""
    boxes = list(components)
    for node in boxes:
        if (node.get("tag") or "").lower() == "main" and node.get("type") == "container" and node.get("children"):
            components = node["children"]
            break
        boxes += node.get("children") or []
    for index, node in enumerate(components):
        tag = (node.get("tag") or "").lower()
        if tag == "header" or is_menu(node):
            return components, index + 1
        if tag in NO_MENU_TAGS:
            break
        parts = list(_shown_parts(node))
        has_data = any(part.get("type") not in _OPEN_TYPES | {"button", "action-button"} for part in parts)
        if any(map(is_menu, parts)):
            after = [part for part in components[index + 1:]
                     if (part.get("tag") or "").lower() not in ("footer", LOOSE_TEXT_TAG)]
            # A bar with the menu in it, or a box around the whole page
            return (components, index + 1) if after and not has_data else _page_top(node["children"])
        if has_data:
            break
    return components, 0


class _PageRenderContext:
    def __init__(self, record_class: Optional[str] = None) -> None:
        self.imports: Set[str] = set()
        self.needs_navigate: bool = False
        # The class whose record the page shows, and whether something on the page leads on with that record
        self.record_class = record_class
        self.needs_record: bool = False
        # Named input components imported from InputComponents
        self.input_components: Set[str] = set()
        # Alert component
        self.needs_alert_block: bool = False
        # A part that several pages use marks the link to the page it is told
        self.is_shared_part: bool = False
        # A page to sign in on is open to everybody
        self.is_sign_in_page: bool = False
        # The names of such parts on the page
        self.shared_parts: Set[str] = set()
        # Whether the form being rendered saves its inputs, and whether it changes a record
        self.form_is_bound: bool = False
        self.form_is_edit: bool = False


class PageBuilderMixin:
    def _generate_pages(self):
        """Build real TSX pages and App.tsx, and remove legacy renderer artifacts."""
        components_payload, _, meta = self._serialize_gui_model()
        pages = components_payload.get("pages", [])
        self._page_path_map = self._build_page_path_map(pages)
        self._record_pages = {page.get("route_path"): page["record_class"] for page in pages if page.get("record_class")}
        selector_style_map = self._build_selector_style_map()
        # Style of each rendered element by its id, written to src/design.css: a phone or hover rule of the
        # design could not win over an inline style.
        self._element_styles: Dict[str, Dict[str, Any]] = {}
        # The components that get their base style inline: id -> what leads from it to the part with that style
        self._inline_styled: Dict[str, str] = {}
        # Tags of the containers around the element being rendered
        self._open_tags: List[str] = []

        page_infos = self._write_page_components(pages, selector_style_map)
        self._write_app_tsx(page_infos, meta)

    @staticmethod
    def _with_page_extras(jsx: str, extras: str) -> str:
        """The page's JSX with the section ``src/extensions.tsx`` adds to it (``pageSections``) as the last
        child of its root element, so hand-written content needs no edit of the generated page."""
        closing = "    </div>\n"
        if jsx.endswith(closing):
            return jsx[:-len(closing)] + extras + closing
        return "    <>\n" + extras.replace(" />", " top />") + jsx + extras + "    </>\n"

    def _build_selector_style_map(self) -> Dict[str, Dict[str, Any]]:
        selector_style_map: Dict[str, Dict[str, Any]] = {}
        for entry in self._style_map.values():
            for selector in entry.get("selectors", []) or []:
                if selector not in selector_style_map:
                    selector_style_map[selector] = entry.get("style", {}) or {}
        return selector_style_map

    @classmethod
    def page_names_of(cls, screens: Sequence[Any]) -> List[str]:
        """The name of the page of each of the GUI model's ``screens``, in the generator's order: its file in
        ``src/pages`` and its key in ``pageTops`` and ``pageSections``."""
        return cls._page_names([screen.description or cls._humanize(screen.name) for screen in screens],
                               _RESERVED_COMPONENT_NAMES)

    @classmethod
    def _page_names(cls, titles: Sequence[Optional[str]], reserved_names: AbstractSet[str]) -> List[str]:
        names: List[str] = []
        for number, title in enumerate(titles, 1):
            name = cls._to_pascal_case(title or "") or f"Page{number}"
            if name[0].isdigit():
                name = f"Page{name}"
            if name in reserved_names:
                name = f"{name}Page"
            base_name, counter = name, 1
            while name in names:
                counter += 1
                name = f"{base_name}{counter}"
            names.append(name)
        return names

    def _write_page_components(
        self, pages: List[Dict[str, Any]], selector_style_map: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        pages_dir = self.build_generation_path("src/pages")
        os.makedirs(pages_dir, exist_ok=True)

        sign_in_pages = [any(map(holds_login, page.get("components") or [])) for page in pages]
        reserved_names = _RESERVED_COMPONENT_NAMES | (_LOGIN_COMPONENT_NAMES if any(sign_in_pages) else frozenset())
        component_names = self._page_names([page.get("name") or page.get("id") for page in pages], reserved_names)
        used_names = set(component_names)
        page_infos: List[Dict[str, Any]] = []

        for page, component_name in zip(pages, component_names):
            # A record page is in no menu: the mark its menu was stored with (the list it belongs to) stays
            if not page.get("record_class"):
                mark_current_links(page.get("components") or [], page.get("route_path"))
            add_menu_buttons(page.get("components") or [])
            if f"src/pages/{component_name}.tsx" in self._own_menu_pages:
                self._keep_menus(page.get("components") or [])
            if page.get("components"):
                holder, place = _page_top(page["components"])
                holder.insert(place, {"type": "page-top", "page": component_name})

        self._shared_parts = find_shared_parts(
            pages,
            style_of=lambda node: self._compute_style(node.get("id") or "", node.get("class_list") or [], selector_style_map),
            stylesheet=self.gui_model.stylesheet or "",
            leads_to_record=self._leads_to_record,
            taken=used_names | reserved_names | self._own_component_names,
        )
        for part in dict.fromkeys(self._shared_parts.values()):
            self._write_shared_part(part, selector_style_map)

        for page, component_name, is_sign_in_page in zip(pages, component_names, sign_in_pages):
            context = _PageRenderContext(record_class=page.get("record_class"))
            # The page of a record is not open: login_context
            context.is_sign_in_page = is_sign_in_page and self.accounts and not context.record_class
            extras = f"      <PageExtras page={json.dumps(component_name)} />"
            if context.is_sign_in_page:
                extras = self._signed_in_only(f"  {extras}", context, 6)
            jsx = self._with_page_extras(self._render_page_jsx(page, selector_style_map, context), extras + "\n")

            imports = self._build_page_imports(context)
            hooks = "  const navigate = useNavigate();\n" if context.needs_navigate else ""
            if context.needs_record:
                imports += 'import { useRecord } from "../components/runtime/recordContext";\n'
                hooks += "  const record = useRecord();\n"

            file_contents = (
                "import React from \"react\";\n"
                + ("import { useNavigate } from \"react-router-dom\";\n" if context.needs_navigate else "")
                + imports
                + "\n"
                + f"const {component_name}: React.FC = () => {{\n"
                + hooks
                + "  return (\n"
                + jsx
                + "  );\n"
                + "};\n\n"
                + f"export default {component_name};\n"
            )

            file_contents = self._without_top_on_an_edit(component_name, file_contents)
            self._write_traced(f"src/pages/{component_name}.tsx", file_contents,
                               trace_source(self._element_of(page), "page_builder.py#screen"))

            page_infos.append(
                {
                    "element": self._element_of(page),
                    "component_name": component_name,
                    "file_name": f"./pages/{component_name}",
                    "route_path": page.get("route_path") or "/",
                    "is_main": bool(page.get("is_main")),
                    "page_id": page.get("id"),
                    "record_class": page.get("record_class"),
                    "record_key_fields": page.get("record_key_fields") or ["id"],
                    "record_type_field": page.get("record_type_field"),
                }
            )

        return page_infos

    def _without_top_on_an_edit(self, page: str, code: str) -> str:
        """``code`` without the place for ``pageTops`` when its owner edited that line of the page before pages had the
        place: both changes at one line would be a conflict."""
        edited = self._pages_edited_without_top.get(f"src/pages/{page}.tsx")
        if edited is None:
            return code
        before, after = _PAGE_TOP.split(extract_trace_regions(code)[0])
        if f"{before.splitlines()[-1]}\n{after.splitlines()[0]}\n" in edited.replace("\r\n", "\n"):
            return code
        if self._uses_page_tops and not _PAGE_TOP.search(edited.replace("\r\n", "\n")):
            logger.warning('src/pages/%s.tsx is edited where pageTops of src/extensions.tsx shows: to show it there, add '
                           '<PageExtras page="%s" top /> to the page', page, page)
        return _PAGE_TOP.sub("", code)

    @classmethod
    def _keep_menus(cls, components: List[Dict[str, Any]]) -> None:
        for node in components:
            if node.get("type") == "menu":
                node[OWN_MENU] = True
            cls._keep_menus(node.get("children") or [])

    def _write_shared_part(self, part: SharedPart, selector_style_map: Dict[str, Dict[str, Any]]) -> None:
        """Write the component of a menu, header or footer that several pages show alike."""
        context = _PageRenderContext()
        context.is_shared_part = True
        mark_current_links([part.node], None)
        jsx = self._render_component(part.node, selector_style_map, context, indent=4)
        imports = self._build_page_imports(context, folder="src/components")
        marks = "current ===" in jsx
        self._write_traced(
            f"src/components/{part.name}.tsx",
            "import React from \"react\";\n"
            + ("import { useNavigate } from \"react-router-dom\";\n" if context.needs_navigate else "")
            + imports
            + f"\n/** What several pages show alike.{' `current` is the address of the page its link is marked for.' if marks else ''} */\n"
            + f"export const {part.name}: React.FC{'<{ current?: string }>' if marks else ''} = "
            + f"({'{ current }' if marks else ''}) => {{\n"
            + ("  const navigate = useNavigate();\n" if context.needs_navigate else "")
            + f"  return (\n{jsx}\n  );\n}};\n",
            trace_source(self._element_of(part.node), "page_builder.py#shared_part"))

    def _leads_to_record(self, node: Dict[str, Any]) -> bool:
        """Whether a node opens a record page, which takes the record of the page it stands on."""
        if any(item.get("url") in self._record_pages for item in node.get("items") or []):
            return True
        return self._is_link(node) and any(address in self._record_pages for address in (
            self._resolve_target_path(node), link_address(node), self._page_path_map.get(self._node_text(node).strip())))

    @staticmethod
    def _build_page_path_map(pages: List[Dict[str, Any]]) -> Dict[str, str]:
        page_path_map: Dict[str, str] = {}
        for page in pages or []:
            page_id = page.get("id")
            route_path = page.get("route_path")
            if not route_path:
                name = page.get("name") or page_id
                route_path = PageBuilderMixin._path_from_name(name)
            if not route_path:
                continue
            if page_id:
                page_path_map[page_id] = route_path
                page_path_map[f"page:{page_id}"] = route_path
            if page.get("name"):
                page_path_map[str(page["name"])] = route_path
        return page_path_map

    def _build_page_imports(self, context: _PageRenderContext, folder: str = "src/pages") -> str:
        """The imports of a page, or of a component in ``src/components``."""
        names = [*(["MenuExtras"] if "MenuExtras" in context.imports else []),
                 *(["PageExtras"] if folder == "src/pages" else [])]
        imports: List[str] = [f'import {{ {", ".join(names)} }} from "../extensions.runtime";'] if names else []
        for part in sorted(context.shared_parts):
            imports.append(f'import {{ {part} }} from "../components/{part}";')
        if "ReadAloud" in context.imports:
            imports.append('import { ReadAloud } from "../components/runtime/ReadAloud";')
        if "ChartBlock" in context.imports:
            imports.append("import { ChartBlock } from \"../components/runtime/ChartBlock\";")
        if "TableBlock" in context.imports:
            imports.append("import { TableBlock } from \"../components/runtime/TableBlock\";")
        if "MetricCardBlock" in context.imports:
            imports.append("import { MetricCardBlock } from \"../components/runtime/MetricCardBlock\";")
        if "MapBlock" in context.imports:
            imports.append("import { MapBlock } from \"../components/runtime/MapBlock\";")
        if "DataListBlock" in context.imports:
            imports.append("import { DataListBlock } from \"../components/runtime/DataListBlock\";")
        if "CardListBlock" in context.imports:
            imports.append("import { CardListBlock } from \"../components/runtime/CardListBlock\";")
        if "RecordDetails" in context.imports:
            imports.append("import { RecordDetails } from \"../components/runtime/RecordDetails\";")
        if "AgentComponent" in context.imports:
            imports.append("import { AgentComponent } from \"../components/AgentComponent\";")
        if "SignInPanel" in context.imports:
            imports.append("import { SignInPanel } from \"../accounts/SignInPanel\";")
        if "SignedInOnly" in context.imports:
            imports.append("import { SignedInOnly } from \"../accounts/AccountGate\";")
        if "MethodButton" in context.imports:
            imports.append("import { MethodButton } from \"../components/MethodButton\";")
        for module, names in (("FormBlock", ("FormBlock", "FormSubmit")),
                              ("LookupSelect", ("LookupMultiSelect", "LookupSelect"))):
            used = [name for name in names if name in context.imports]
            if used:
                imports.append(f'import {{ {", ".join(used)} }} from "../components/runtime/{module}";')
        if "MenuButton" in context.imports:
            imports.append("import { MenuButton } from \"../components/runtime/MenuButton\";")
        if "onPlainClick" in context.imports:
            imports.append("import { onPlainClick } from \"../components/runtime/onPlainClick\";")
        if "CrudButton" in context.imports:
            imports.append("import { CrudButton } from \"../components/runtime/CrudButton\";")

        # Specialized input / alert components
        all_input_components: List[str] = sorted(context.input_components)
        if context.needs_alert_block:
            all_input_components = ["AlertBlock"] + all_input_components
        if all_input_components:
            named = ", ".join(all_input_components)
            imports.append(f"import {{ {named} }} from \"../components/InputComponents\";")

        # useState is needed for complex input components
        if context.input_components or context.needs_alert_block:
            imports.insert(0, "import { useState } from \"react\";")

        if not imports:
            return ""
        text = "\n".join(imports) + "\n"
        return text if folder == "src/pages" else text.replace('"../components/', '"./')

    def _render_page_jsx(
        self,
        page: Dict[str, Any],
        selector_style_map: Dict[str, Dict[str, Any]],
        context: _PageRenderContext,
    ) -> str:
        page_id = page.get("id") or ""
        components = page.get("components") or []

        page_style = self._compute_style(
            component_id=page_id,
            class_list=[],
            selector_style_map=selector_style_map,
        )

        props = self._build_element_props(
            component_id=page_id,
            class_list=[],
            style=page_style,
            attributes={},
            on_click_expr=None,
        )

        children_jsx = self._render_component_list(components, selector_style_map, context, indent=6)
        if children_jsx:
            return (
                f"    <div{props}>\n"
                + children_jsx
                + "\n    </div>\n"
            )
        return f"    <div{props} />\n"

    def _render_component_list(
        self,
        components: List[Dict[str, Any]],
        selector_style_map: Dict[str, Dict[str, Any]],
        context: _PageRenderContext,
        indent: int,
    ) -> str:
        rendered = []
        for component in components:
            hidden = context.is_sign_in_page and self._needs_account(component, context)
            jsx = self._traced_component(
                component, self._render_component(component, selector_style_map, context, indent + 2 if hidden else indent)
            )
            rendered.append(self._signed_in_only(jsx, context, indent) if hidden and jsx else jsx)
        return "\n".join([line for line in rendered if line])

    @staticmethod
    def _signed_in_only(jsx: str, context: _PageRenderContext, indent: int) -> str:
        """``jsx`` for whoever is signed in; anybody else sees nothing in its place."""
        context.imports.add("SignedInOnly")
        return f"{' ' * indent}<SignedInOnly>\n{jsx}\n{' ' * indent}</SignedInOnly>"

    @classmethod
    def _needs_account(cls, node: Dict[str, Any], context: _PageRenderContext) -> bool:
        """Whether a part of a page asks the app's API, which refuses whoever is signed out. Of a form around a login
        component these are the inputs and the button, not the form."""
        kind = node.get("type") or "component"
        if kind in ("button", "action-button"):
            return bool(node.get("crud")) or cls._runs_method(node)
        if kind == "form":
            return cls._saves_records(node) and not holds_login(node)
        if kind in ("form-field", "form-label", "form-submit"):
            return context.form_is_bound
        return kind not in _OPEN_TYPES

    def _traced_component(self, node: Dict[str, Any], jsx: str) -> str:
        """``jsx`` inside the trace markers of the GUI element ``node`` was serialized from, if it has an id."""
        element = self._element_of(node)
        if element is None or not jsx:
            return jsx
        return _TRACED_TEXT.render(element=element, label="component", text=jsx)

    def _render_component(
        self,
        node: Dict[str, Any],
        selector_style_map: Dict[str, Dict[str, Any]],
        context: _PageRenderContext,
        indent: int,
    ) -> str:
        part = None if context.is_shared_part else self._shared_parts.get(id(node))
        if part:
            context.shared_parts.add(part.name)
            current = f" {self._format_prop('current', node['current'])}" if node.get("current") else ""
            return f"{' ' * indent}<{part.name}{current} />"

        comp_type = node.get("type") or "component"
        component_id = node.get("id") or ""
        class_list = node.get("class_list") or []
        attributes = dict(node.get("attributes") or {})
        if (node.get("tag") or "").lower() in _SVG_TAGS:
            attributes = self._react_svg_attributes(attributes)
        children = node.get("children") or []

        style = self._compute_style(
            component_id=component_id,
            class_list=class_list,
            selector_style_map=selector_style_map,
        )
        if comp_type == "menu" or (node.get("tag") or "").lower() == "nav":
            style = self._nav_style(style)

        indent_str = " " * indent
        # Continuation lines of a multi-line prop align under this component.
        self._prop_indent = indent

        # Link: also a container drawn as <a>, around an image or styled words
        if self._is_link(node):
            return self._render_link(node, component_id, class_list, style, attributes, selector_style_map,
                                     context, indent)

        # Containers
        if comp_type in {"container", "wrapper", "component"}:
            tag = self._select_container_tag(node.get("tag"), self._open_tags[-1:])
            props = self._build_element_props(component_id, class_list, style, self._table_attributes(attributes), None)
            if tag in ("nav", "ul", "ol"):
                self._mark_menu(node)
            children_jsx = self._render_inside(tag, children, selector_style_map, context, indent + 2)
            if node.get("menu_link_class") is not None:
                children_jsx += "\n" + self._menu_extras(node, tag, context, indent + 2)
            if not children_jsx:
                return f"{indent_str}<{tag}{props} />"
            jsx = f"{indent_str}<{tag}{props}>\n{children_jsx}\n{indent_str}</{tag}>"
            if attributes.get("data-besser-read-aloud") in (True, "true"):
                return self._with_read_aloud(jsx, self._as_prose(node), attributes, context, indent_str)
            return jsx

        # Text
        if comp_type == "text":
            content = node.get("content") or ""
            if node.get("tag") == LOOSE_TEXT_TAG:
                return f"{indent_str}{self._text_jsx(content)}"
            tag = self._select_text_tag(node.get("tag"), self._open_tags[-1:])
            attributes.pop("data-besser-audio", None)  # Ignore legacy backend cache references.
            props = self._build_element_props(component_id, class_list, style, self._table_attributes(attributes), None)
            text_jsx = f"{indent_str}<{tag}{props}>{self._text_jsx(content, keep_lines=tag == 'pre')}</{tag}>"
            if attributes.get("data-besser-read-aloud") in (True, "true"):
                return self._with_read_aloud(
                    text_jsx, {"type": "text", "content": content, "attributes": attributes}, attributes, context,
                    indent_str)
            return text_jsx

        # Button
        if comp_type in {"button", "action-button"}:
            return self._render_button(node, component_id, class_list, style, attributes, selector_style_map,
                                       context, indent)

        # Image
        if comp_type == "image":
            img_attrs = dict(attributes)
            img_attrs.pop("src", None)
            img_attrs.pop("alt", None)
            props = self._build_element_props(
                component_id,
                class_list,
                style,
                img_attrs,
                None,
                extra_props={
                    "src": node.get("src") or "",
                    "alt": node.get("alt") or node.get("description") or "",
                },
            )
            return f"{indent_str}<img{props} />"

        # Input
        if comp_type == "input":
            return self._render_input(node, component_id, class_list, style, attributes, indent_str, context)

        # Alert
        if comp_type == "alert":
            return self._render_alert(node, component_id, class_list, style, attributes, indent_str, context)

        # Form
        if comp_type == "form":
            return self._render_form(node, component_id, class_list, style, selector_style_map, context, indent)
        if comp_type == "form-field":
            return self._render_form_field(node, selector_style_map, context, indent)
        if comp_type == "form-label":
            return self._render_field_label(node["field"], selector_style_map, indent_str, context.form_is_edit)
        if comp_type == "form-submit":
            context.imports.add("FormSubmit")
            return f"{indent_str}<FormSubmit />"

        # Menu
        if comp_type == "menu":
            items = node.get("items") or []
            props = self._build_element_props(component_id, class_list, style, attributes, None)
            menu_list_style = self._format_prop(
                "style",
                {"listStyle": "none", "padding": 0, "margin": 0},
            )
            list_item_style = self._format_prop(
                "style",
                {"display": "inline-block", "marginRight": "15px"},
            )
            item_lines = []
            for item in items:
                label = item.get("label") or ""
                url = self._link_url(item.get("url"), label)
                address = self._address(url, label, context)
                target = item.get("target")
                rel = item.get("rel")
                on_click = ""
                current = ' aria-current="page"' if item.get("current") else ""
                if context.is_shared_part and self._page_route(url):
                    current = f' aria-current={{current === {json.dumps(url, ensure_ascii=False)} ? "page" : undefined}}'
                if address and target != "_blank" and self._page_route(url):
                    context.needs_navigate = True
                    on_click = f" onClick={{{self._router_click(address, context)}}}"
                label_expr = f"{{{json.dumps(label, ensure_ascii=False)}}}"
                item_lines.append(
                    f"{indent_str}    <li {list_item_style}>"
                    "<a"
                    + self._href(url, address)
                    + current
                    + on_click
                    + (" " + jsx_attribute("target", target) if target else "")
                    + (" " + jsx_attribute("rel", rel) if rel else "")
                    + f">{label_expr}</a></li>"
                )
            # The entries src/extensions.tsx adds (menuLinks), styled as the generated ones.
            context.imports.add("MenuExtras")
            item_lines.append(f"{indent_str}    <MenuExtras {list_item_style.replace('style=', 'itemStyle=', 1)} />")
            items_jsx = "\n".join(item_lines)
            button = ""
            if node.get("menu_button"):
                context.imports.add("MenuButton")
                button = f"{indent_str}  <MenuButton />\n"
            return (
                f"{indent_str}<nav{props}>\n"
                + button +
                f"{indent_str}  <ul {menu_list_style}>\n"
                + items_jsx
                + f"\n{indent_str}  </ul>\n"
                + f"{indent_str}</nav>"
            )

        if comp_type == "page-top":
            return f"{indent_str}<PageExtras page={json.dumps(node['page'])} top />"

        if comp_type == "menu-button":
            context.imports.add("MenuButton")
            return f"{indent_str}<MenuButton />"

        # Data List
        if comp_type == "data-list":
            context.imports.add("DataListBlock")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "dataSources": node.get("data_sources") or [],
                },
                style_as_rule=True,
            )
            return f"{indent_str}<DataListBlock{props} />"

        if comp_type == "record-details":
            context.imports.add("RecordDetails")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "entity": (node.get("data_binding") or {}).get("entity"),
                    "titleField": node.get("title_field"),
                    "titleType": node.get("title_type"),
                    "fields": node.get("fields"),
                },
                style_as_rule=True,
            )
            return f"{indent_str}<RecordDetails{props} />"

        # Card list
        if comp_type == "card-list":
            context.imports.add("CardListBlock")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "list": node.get("list"),
                    "dataBinding": node.get("data_binding"),
                },
                style_as_rule=True,
            )
            return f"{indent_str}<CardListBlock{props} />"

        # Embedded content (iframe)
        if comp_type == "embedded-content":
            if not _is_page_address(node.get("src")):
                logger.warning("Embedded content %r has no address of a web page: the app leaves it out.", component_id)
                return ""
            # A document of its own (srcdoc) would run as part of the app
            iframe_attrs = {key: value for key, value in attributes.items()
                            if key.lower() not in {"src", "srcdoc", "title", "allowfullscreen"}}
            props = self._build_element_props(
                component_id,
                class_list,
                style,
                iframe_attrs,
                None,
                extra_props={
                    "src": node.get("src") or "",
                    "title": node.get("description") or node.get("name") or "Embedded content",
                    "allowFullScreen": True,
                },
            )
            return f"{indent_str}<iframe{props} />"

        # Charts
        if comp_type in {"bar-chart", "line-chart", "pie-chart", "radar-chart", "radial-bar-chart"}:
            context.imports.add("ChartBlock")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "chartType": comp_type,
                    "title": node.get("title"),
                    "color": node.get("color"),
                    "chart": node.get("chart"),
                    "series": node.get("series"),
                    "dataBinding": node.get("data_binding"),
                },
                style_prop_name="styles",
            )
            return f"{indent_str}<ChartBlock{props} />"

        # Table
        if comp_type == "table":
            context.imports.add("TableBlock")
            if style.get("minHeight") == "400px":  # the editor's former default: empty space below a few rows
                del style["minHeight"]
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "title": node.get("title"),
                    "options": _without_defaults(node.get("chart") or {}),
                    "dataBinding": node.get("data_binding"),
                },
                style_prop_name="styles",
            )
            return f"{indent_str}<TableBlock{props} />"

        # Metric card
        if comp_type == "metric-card":
            context.imports.add("MetricCardBlock")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "metric": node.get("metric"),
                    "dataBinding": node.get("data_binding"),
                },
                style_prop_name="styles",
            )
            return f"{indent_str}<MetricCardBlock{props} />"

        # Map component (Leaflet / OpenStreetMap)
        if comp_type == "map":
            context.imports.add("MapBlock")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "title": node.get("title"),
                    "mapConfig": node.get("map_config"),
                    "layers": node.get("layers"),
                },
                style_prop_name="styles",
                include_class_name=False,
            )
            self._inline_styled[component_id] = " > .map-box"  # The map without its title
            return f"{indent_str}<MapBlock{props} />"

        # Agent component
        if comp_type == "agent-component":
            context.imports.add("AgentComponent")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "agent-name": node.get("agent-name") or node.get("agent_name") or "",
                    "agent-title": node.get("agent-title") or node.get("agent_title"),
                },
                style_prop_name="styles",
                include_class_name=False,
            )
            return f"{indent_str}<AgentComponent{props} />"

        if comp_type == "login":
            extra_props = {}
            if self.accounts:
                context.imports.add("SignInPanel")
                login = node["login"]
                extra_props = {"title": login.get("title"), "providers": login.get("providers") or None,
                               "password": None if login["password"] else False}
            props = self._build_component_props(component_id, class_list, style, extra_props, style_as_rule=True)
            return f"{indent_str}<SignInPanel{props} />" if self.accounts else f"{indent_str}<p{props}>{NO_BACKEND}</p>"

        # Fallback
        tag = self._select_container_tag(node.get("tag"))
        props = self._build_element_props(component_id, class_list, style, attributes, None)
        if children:
            children_jsx = self._render_component_list(children, selector_style_map, context, indent + 2)
            return (
                f"{indent_str}<{tag}{props}>\n"
                + children_jsx
                + f"\n{indent_str}</{tag}>"
            )
        return f"{indent_str}<{tag}{props} />"

    # ------------------------------------------------------------------ #
    # Text, links and link lists
    # ------------------------------------------------------------------ #
    def _render_inside(self, tag: str, children: List[Dict[str, Any]],
                       selector_style_map: Dict[str, Dict[str, Any]], context: _PageRenderContext, indent: int) -> str:
        """The children of an element ``tag``."""
        self._open_tags.append(tag)
        try:
            return self._render_component_list(children, selector_style_map, context, indent)
        finally:
            self._open_tags.pop()

    @staticmethod
    def _text_jsx(text: str, keep_lines: bool = False) -> str:
        """``text`` as a JSX expression, a newline as ``<br />``."""
        lines = [text] if keep_lines else text.split("\n")
        if len(lines) == 1:
            return f"{{{json.dumps(text, ensure_ascii=False)}}}"
        return "<br />".join(f"{{{json.dumps(line, ensure_ascii=False)}}}" if line else "" for line in lines)

    @staticmethod
    def _is_link(node: Dict[str, Any]) -> bool:
        return node.get("type") in ("link", "link-button") or (
            node.get("type") in ("container", "component", "text") and (node.get("tag") or "").lower() == "a")

    @classmethod
    def _node_text(cls, node: Dict[str, Any]) -> str:
        """The text a node shows."""
        return str(node.get("label") or node.get("content") or "") + "".join(
            cls._node_text(child) for child in node.get("children") or [])

    def _link_url(self, url: Optional[str], label: str) -> Optional[str]:
        """Where a link leads: its address when a browser may open it, else the page its label names, else None."""
        url = str(url or "").strip()
        if url and url != "#":
            # Browsers ignore control characters and spaces in a scheme
            scheme = re.match(r"([a-z][a-z0-9+.-]*):", re.sub(r"[\x00-\x20]", "", url), re.IGNORECASE)
            if not scheme or scheme[1].lower() in ("http", "https", "mailto", "tel"):
                return url
        page = self._page_path_map.get(label.strip())
        if not page:
            logger.warning("Link %r has no target page or address (%r): it is generated as a link that does nothing.",
                           label, url)
        return page

    def _render_link(
        self,
        node: Dict[str, Any],
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        attributes: Dict[str, Any],
        selector_style_map: Dict[str, Dict[str, Any]],
        context: _PageRenderContext,
        indent: int,
    ) -> str:
        indent_str = " " * indent
        children = node.get("children") or []
        label = self._node_text(node)
        link_attrs = {key: value for key, value in attributes.items() if key not in ("href", "target", "rel")}
        inside_link = "a" in self._open_tags
        tag = "span" if inside_link else "a"  # HTML has no link in a link
        link_props: Dict[str, Any] = {}
        href = ""
        on_click_expr = None
        if not inside_link:
            target = node.get("target") or attributes.get("target")
            target_path = self._resolve_target_path(node)
            url = target_path or self._link_url(node.get("url") or attributes.get("href"),
                                                label or str(attributes.get("aria-label") or ""))
            address = self._address(url, label, context)
            if target != "_blank":
                target_path = target_path or self._page_route(url)
            if target_path and address:
                context.needs_navigate = True
                on_click_expr = self._router_click(address, context)
            to_record = url in self._record_pages
            href = self._href(url, address) if to_record else ""
            link_props = {"href": None if to_record else url, "target": target,
                          "rel": node.get("rel") or attributes.get("rel")}
        if not label and not children:
            logger.warning("Link %r has no text or image: nothing of it is visible.", component_id)
        props = self._build_element_props(component_id, class_list, style, link_attrs, on_click_expr,
                                          extra_props=link_props) + href
        if context.is_shared_part and self._page_route(link_address(node)):
            is_current = f"current === {json.dumps(link_address(node), ensure_ascii=False)}"
            props += f" aria-current={{{is_current} ? \"page\" : undefined}}"
            if "screen-link" in class_list:
                names = " ".join(class_list)
                props = props.replace(f' className="{names}"',
                                      f' className={{{is_current} ? "{names} {CURRENT_CLASS}" : "{names}"}}')
        if children:
            inner = self._render_inside(tag, children, selector_style_map, context, indent + 2)
            return f"{indent_str}<{tag}{props}>\n{inner}\n{indent_str}</{tag}>"
        return f"{indent_str}<{tag}{props}>{self._text_jsx(label)}</{tag}>"

    def _mark_menu(self, node: Dict[str, Any]) -> None:
        """Mark, in a navigation bar or list that holds only links, the element around the links: the entries
        of ``src/extensions.tsx`` follow them, with the class of the last one that is not the current page."""
        links = []

        def parts(element: Dict[str, Any]) -> List[Dict[str, Any]]:
            # The spaces between the links are no content, nor is the button that opens them
            return [child for child in element.get("children") or [] if child.get("type") != "menu-button"
                    and (child.get("tag") != LOOSE_TEXT_TAG or child.get("content", "").strip())]

        def only_links(element: Dict[str, Any]) -> bool:
            if self._is_link(element):
                links.append(element)
                return True
            children = parts(element)
            return bool(children) and element.get("type") == "container" and all(map(only_links, children))

        if not only_links(node):
            return
        host = node
        while not any(self._is_link(child) or child.get("tag") == "li" for child in host["children"]):
            host = parts(host)[-1]
        classes = next((link["class_list"] for link in reversed(links)
                        if link.get("class_list") and "aria-current" not in (link.get("attributes") or {})
                        and not any(name == "active" or name.endswith("-current") for name in link["class_list"])), [])
        host["menu_link_class"] = " ".join(name.lstrip(".") for name in classes)

    @staticmethod
    def _menu_extras(node: Dict[str, Any], tag: str, context: _PageRenderContext, indent: int) -> str:
        context.imports.add("MenuExtras")
        props = "" if tag in ("ul", "ol") else " inList={false}"
        if node["menu_link_class"]:
            props += " " + jsx_attribute("linkClassName", node["menu_link_class"])
        return f"{' ' * indent}<MenuExtras{props} />"

    @classmethod
    def _as_prose(cls, node: Dict[str, Any]) -> Dict[str, Any]:
        """A text with bold words or links as the component ``reading_text`` reads."""
        kinds = {"container": "text", "text": "text", "link": "text"}
        tag = node.get("tag") or "p"
        prose = {"type": kinds.get(node.get("type"), node.get("type")), "attributes": node.get("attributes") or {},
                 "content": str(node.get("content") or node.get("label") or "")}
        if tag != LOOSE_TEXT_TAG:
            prose["tagName"] = tag
        prose["components"] = [cls._as_prose(child) for child in node.get("children") or []]
        return prose

    def _with_read_aloud(self, text_jsx: str, prose: Dict[str, Any], attributes: Dict[str, Any],
                         context: _PageRenderContext, indent_str: str) -> str:
        """``text_jsx`` with a button that plays it, when this generation makes audio."""
        if not getattr(self, "read_aloud_audio", False):
            return text_jsx
        from besser.generators.gui.gui_audio import (
            ReadAloudAudioError, reading_text, synthesize_audio_text, audio_signature,
        )
        from besser.generators.gui.tts import create_text2speech
        from besser.llm.environment_key import EnvironmentKeyRefused
        spoken_content = reading_text(prose)
        if spoken_content:
            self.read_aloud_budget.spend(spoken_content)
            provider = getattr(self, "_gui_tts_provider", None)
            if provider is None:
                try:
                    provider = self._gui_tts_provider = create_text2speech(getattr(self, "openai_api_key", None))
                except ValueError as error:
                    raise ReadAloudAudioError(
                        "Read-aloud audio needs a text-to-speech service, but none is available "
                        "(no OpenAI API key is configured)."
                    ) from error
            language = attributes.get("lang")
            asset_id = audio_signature(spoken_content, language, provider.configuration)
            audio_dir = self.build_generation_path("public/audio")
            os.makedirs(audio_dir, exist_ok=True)
            audio_path = os.path.join(audio_dir, f"{asset_id}.wav")
            if not os.path.isfile(audio_path):
                try:
                    clip = synthesize_audio_text(spoken_content, provider, language=language)
                except EnvironmentKeyRefused as refused:
                    raise ReadAloudAudioError(f"Read-aloud audio is not available. {refused}") from refused
                with open(audio_path, "wb") as stream:
                    stream.write(clip)
            context.imports.add("ReadAloud")
            summary = "true" if attributes.get("data-besser-gui-summary") else "false"
            return f'{indent_str}<ReadAloud src={{import.meta.env.BASE_URL + "audio/{asset_id}.wav"}} summary={{{summary}}}>\n{text_jsx}\n{indent_str}</ReadAloud>'
        return text_jsx

    def _render_alert(
        self,
        node: Dict[str, Any],
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        attributes: Dict[str, Any],
        indent_str: str,
        context: Optional[_PageRenderContext] = None,
    ) -> str:
        if context is not None:
            context.needs_alert_block = True

        severity = (node.get("severity") or "Info").lower()
        title = node.get("title")
        content = node.get("content") or ""
        dismissible = node.get("dismissible", False)

        props = self._build_component_props(
            component_id=component_id,
            class_list=class_list,
            style=style,
            extra_props={
                "severity": severity,
                "title": title,
                "content": content,
                "dismissible": dismissible or None,
            },
        )
        return f"{indent_str}<AlertBlock{props} />"

    @staticmethod
    def _number(value: Any) -> Any:
        """``value`` as a number, or None when it is none."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return int(number) if number.is_integer() else number

    @classmethod
    def _whole_number(cls, value: Any) -> Optional[int]:
        number = cls._number(value)
        return int(number) if number is not None else None

    def _render_input(
        self,
        node: Dict[str, Any],
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        attributes: Dict[str, Any],
        indent_str: str,
        context: _PageRenderContext,
    ) -> str:
        input_type = node.get("input_type") or attributes.get("type") or "Text"
        label = node.get("label") or ""
        placeholder = node.get("placeholder") or attributes.get("placeholder") or ""
        required = node.get("required", False)
        min_value = node.get("min_value")
        max_value = node.get("max_value")
        step = node.get("step")
        multiple = node.get("multiple", False)
        options = node.get("options") or []
        # The controls of an edit form start from the record: `initial` holds its values
        initial = node.get("initial")
        default_value = None if initial else node.get("default_value")
        text_rules = {"maxLength": self._whole_number(node.get("max_length")),
                      "minLength": self._whole_number(node.get("min_length")), "pattern": node.get("pattern")}

        base_attrs = dict(attributes)
        base_attrs.pop("type", None)
        base_attrs.pop("placeholder", None)
        # Written as React props below
        for key in ("value", "checked", "maxlength", "minlength", "pattern", "rows", "accept"):
            base_attrs.pop(key, None)

        def ep(**kw: Any) -> Dict[str, Any]:
            return {k: v for k, v in kw.items() if v is not None and v is not False and v != ""}

        def defaults(props: str, prop: str = "defaultValue", value: Any = None, expression: str = "") -> str:
            """``props`` with what the control starts from: ``value``, or ``expression`` in an edit form."""
            if initial:
                return f"{props} {prop}={{{expression or initial}}}"
            return f"{props} {self._format_prop(prop, value)}" if value not in (None, "", False) else props

        as_number = f'{initial} === "" ? undefined : Number({initial})'
        default_text = None if default_value is None else str(default_value)  # "None" can be one of the options
        is_checked = str(default_value).lower() in ("true", "1", "yes")
        chosen = [item.strip() for item in str(default_value or "").split(",") if item.strip()]
        name = base_attrs.get("name") or component_id or None
        # The default look of a control without a class of its own (src/index.css)
        control_classes = class_list or ["bsr-control"]

        def with_label(inner_jsx: str) -> str:
            """Wrap input in label+div when a label is present."""
            if not label:
                return inner_jsx
            lbl_style = self._format_prop("style", {"fontSize": "0.875em", "fontWeight": 500, "color": "var(--ds-text, var(--bsr-text, #374151))"})
            wrap_style = self._format_prop("style", {"display": "flex", "flexDirection": "column", "gap": "4px"})
            req_span = self._required_star() if required else ""
            return (
                f'{indent_str}<div {wrap_style}>\n'
                f'{indent_str}  <label {self._format_prop("htmlFor", component_id)} {lbl_style}>'
                f'{{{json.dumps(label)}}}{req_span}</label>\n'
                + inner_jsx + "\n"
                + f'{indent_str}</div>'
            )

        # ── Components from InputComponents.tsx ──────────────────────────────

        # Toggle — ToggleInput handles its own label inline
        if input_type == "Toggle":
            context.input_components.add("ToggleInput")
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, label=label or None, required=required or None),
            ), "defaultChecked", is_checked)
            return f"{indent_str}<ToggleInput{props} />"

        # Slider — shows live value next to thumb
        if input_type == "Slider":
            context.input_components.add("SliderInput")
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, min=min_value, max=max_value, step=step),
            ), value=self._number(default_value), expression=f'{initial} === "" ? null : Number({initial})')
            return with_label(f"{indent_str}  <SliderInput{props} />") if label else f"{indent_str}<SliderInput{props} />"

        # Rating — interactive star buttons
        if input_type == "Rating":
            context.input_components.add("RatingInput")
            max_stars = int(max_value) if max_value is not None else 5
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, maxStars=max_stars, required=required or None),
            ), value=self._whole_number(default_value), expression=as_number)
            return with_label(f"{indent_str}  <RatingInput{props} />") if label else f"{indent_str}<RatingInput{props} />"

        # Tags — chip-based text input
        if input_type == "Tags":
            context.input_components.add("TagsInput")
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, placeholder=placeholder or None, required=required or None),
            ), value=default_value)
            return with_label(f"{indent_str}  <TagsInput{props} />") if label else f"{indent_str}<TagsInput{props} />"

        # OTP — segmented digit boxes
        if input_type == "OTP":
            context.input_components.add("OTPInput")
            length = int(max_value) if max_value is not None else 6
            props = self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, length=length),
            )
            return with_label(f"{indent_str}  <OTPInput{props} />") if label else f"{indent_str}<OTPInput{props} />"

        # DateRange — two linked date pickers
        if input_type == "DateRange":
            context.input_components.add("DateRangeInput")
            props = self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, required=required or None),
            )
            return with_label(f"{indent_str}  <DateRangeInput{props} />") if label else f"{indent_str}<DateRangeInput{props} />"

        # MultiSelect — click-to-toggle chip list
        if input_type == "MultiSelect":
            context.input_components.add("MultiSelectInput")
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=[], style={},
                extra_props=ep(name=name, options=options or None, required=required or None),
            ), value=chosen or None)
            return with_label(f"{indent_str}  <MultiSelectInput{props} />") if label else f"{indent_str}<MultiSelectInput{props} />"

        # ── Pure-HTML types ───────────────────────────────────────────────────

        # TextArea / RichText
        if input_type in {"TextArea", "RichText"}:
            props = defaults(self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(placeholder=placeholder or None, required=required or None,
                               rows=node.get("rows") or 3, **{**text_rules, "pattern": None}),
            ), value=default_value)
            inner = f"{indent_str}<textarea{props}></textarea>"
            return with_label(inner) if label else inner

        # Dropdown
        if input_type == "Dropdown":
            literal = next((o["value"] for o in options if default_text in (o["value"], o["label"])), None)
            props = defaults(self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(required=required or None),
            ), value=literal)
            # Always one to start from, so that no choice is made for the user
            placeholder_opt = f'{indent_str}  <option value="">— Select —</option>\n'
            opt_lines = "\n".join(
                f'{indent_str}  <option {self._format_prop("value", o.get("value", ""))}>'
                f'{{{json.dumps(o.get("label", ""))}}}</option>'
                for o in options
            )
            inner = (
                f"{indent_str}<select{props}>\n"
                + placeholder_opt
                + opt_lines
                + f"\n{indent_str}</select>"
            )
            return with_label(inner) if label else inner

        # RadioGroup
        if input_type == "RadioGroup":
            row_style = self._format_prop("style", {"display": "flex", "alignItems": "center", "gap": "6px"})
            grp_style = self._format_prop("style", {"display": "flex", "flexDirection": "column", "gap": "6px"})
            lines = [f'{indent_str}<div role="radiogroup" {self._format_prop("id", component_id)} {grp_style}>']
            radio_required = " required" if required else ""
            for o in options:
                value = json.dumps(o.get("value", ""))
                value_prop = self._format_prop("value", o.get("value", ""))
                checked = defaults("", "defaultChecked", default_text in (o.get("value"), o.get("label")),
                                   f"{initial} === {value}")
                lines.append(
                    f'{indent_str}  <label {row_style}>'
                    f'<input type="radio" {self._format_prop("name", name)} {value_prop}'
                    f'{radio_required}{checked} />'
                    f' {{{json.dumps(o.get("label", ""))}}}</label>'
                )
            lines.append(f"{indent_str}</div>")
            inner = "\n".join(lines)
            return with_label(inner) if label else inner

        # CheckboxGroup
        if input_type == "CheckboxGroup":
            row_style = self._format_prop("style", {"display": "flex", "alignItems": "center", "gap": "6px"})
            grp_style = self._format_prop("style", {"display": "flex", "flexDirection": "column", "gap": "6px"})
            tag = "RequiredGroup" if required and options else "div"
            if tag != "div":
                context.input_components.add(tag)
            lines = [f'{indent_str}<{tag} {self._format_prop("id", component_id)} {grp_style}>']
            for o in options:
                value = json.dumps(o.get("value", ""))
                value_prop = self._format_prop("value", o.get("value", ""))
                checked = defaults("", "defaultChecked", o.get("value") in chosen, f"{initial}.includes({value})")
                lines.append(
                    f'{indent_str}  <label {row_style}>'
                    f'<input type="checkbox" {self._format_prop("name", name)} {value_prop}{checked} />'
                    f' {{{json.dumps(o.get("label", ""))}}}</label>'
                )
            lines.append(f"{indent_str}</{tag}>")
            inner = "\n".join(lines)
            return with_label(inner) if label else inner

        # Checkbox — inline [box] label layout
        if input_type == "Checkbox":
            lbl_style = self._format_prop("style", {"display": "inline-flex", "alignItems": "center", "gap": "6px", "cursor": "pointer", "userSelect": "none", "fontSize": "0.875em", "fontWeight": 500, "color": "var(--ds-text, var(--bsr-text, #374151))"})
            req_span = self._required_star() if required else ""
            lbl_text = f"{{{json.dumps(label)}}}{req_span}" if label else ""
            # One `name` only: a second one from the attributes spread is TS2783
            checkbox_attrs = {k: v for k, v in base_attrs.items() if k != "name"}
            inner_props = defaults(self._build_element_props(
                component_id, class_list, {}, checkbox_attrs, None,
                extra_props=ep(name=name, required=required or None),
            ), "defaultChecked", is_checked)
            return (
                f'{indent_str}<div>\n'
                f'{indent_str}  <label {self._format_prop("htmlFor", component_id)} {lbl_style}>\n'
                f'{indent_str}    <input type="checkbox"{inner_props} />\n'
                f'{indent_str}    {lbl_text}\n'
                f'{indent_str}  </label>\n'
                f'{indent_str}</div>'
            )

        # Range
        if input_type == "Range":
            props = defaults(self._build_element_props(
                component_id, class_list, {"flex": "1", **style}, base_attrs, None,
                extra_props=ep(min=min_value, max=max_value, step=step),
            ), value=default_value)
            inner = f'{indent_str}<input type="range"{props} />'
            return with_label(inner) if label else inner

        # Spinner (number with step)
        if input_type == "Spinner":
            props = defaults(self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(min=min_value, max=max_value, step=step, required=required or None),
            ), value=default_value)
            inner = f'{indent_str}<input type="number"{props} />'
            return with_label(inner) if label else inner

        # ImageUpload
        if input_type == "ImageUpload":
            props = self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(accept=node.get("accept") or "image/*", multiple=multiple or None, required=required or None),
            )
            inner = f'{indent_str}<input type="file"{props} />'
            return with_label(inner) if label else inner

        # File
        if input_type == "File":
            props = self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(accept=node.get("accept"), multiple=multiple or None, required=required or None),
            )
            inner = f'{indent_str}<input type="file"{props} />'
            return with_label(inner) if label else inner

        # Color — small square swatch
        if input_type == "Color":
            context.input_components.add("ColorInput")
            props = defaults(self._build_component_props(
                component_id=component_id, class_list=class_list, style=style,
                extra_props=ep(name=name, required=required or None),
            ), value=default_value)
            inner = f'{indent_str}<ColorInput{props} />'
            return with_label(inner) if label else inner

        # DateTime
        if input_type == "DateTime":
            props = defaults(self._build_element_props(
                component_id, control_classes, style, base_attrs, None,
                extra_props=ep(required=required or None),
            ), value=default_value)
            inner = f'{indent_str}<input type="datetime-local"{props} />'
            return with_label(inner) if label else inner

        # Remaining types: direct HTML input type mapping
        html_type_map = {
            "Text": "text", "Email": "email", "Number": "number", "Password": "password",
            "Date": "date", "Time": "time", "URL": "url", "Tel": "tel",
            "Search": "search", "Hidden": "hidden",
        }
        html_type = html_type_map.get(input_type, str(input_type).lower())
        extra_kw = ep(placeholder=placeholder or None, required=required or None)
        if input_type == "Number":
            extra_kw.update(ep(min=min_value, max=max_value, step=step))
        elif input_type not in ("Date", "Time", "Hidden"):
            extra_kw.update(ep(**text_rules))
        props = defaults(self._build_element_props(
            component_id, class_list if input_type == "Hidden" else control_classes, style,
            base_attrs, None,
            extra_props=extra_kw or None,
        ), value=default_value)
        inner = f'{indent_str}<input type={json.dumps(html_type)}{props} />'
        return with_label(inner) if label else inner

    def _render_form(self, node: Dict[str, Any], component_id: str, class_list: List[str], style: Dict[str, Any],
                     selector_style_map: Dict[str, Dict[str, Any]], context: _PageRenderContext, indent: int) -> str:
        """A form: its content around a FormBlock, which saves the inputs that are bound to the class."""
        indent_str = " " * indent
        binding = node.get("data_binding") or {}
        fields = [self._form_block_field(field, node.get("mode") == "edit") for field in node.get("inputs") or [] if field.get("field")]
        bound = self._saves_records(node)
        is_edit = bound and node.get("mode") == "edit"
        children = list(node.get("children") or [])
        # A submit button in the last place is the one FormBlock adds; a form whose buttons all do
        # something else gets one only when it has something to save
        ends_with_submit = bool(children) and children[-1]["type"] == "form-submit"
        if ends_with_submit:
            children.pop()
        placed = not ends_with_submit and self._holds_submit(children)
        append_submit = ends_with_submit or (not placed and (bound or not node.get("has_buttons")))
        if append_submit and bound and context.is_sign_in_page and holds_login(node):  # only whoever is signed in sees it
            children.append({"type": "form-submit"})
            append_submit = False

        context.imports.add("FormBlock")
        outer = context.form_is_bound, context.form_is_edit
        context.form_is_bound, context.form_is_edit = bound, is_edit
        inner = self._render_inside("form", children, selector_style_map, context, indent + (6 if is_edit else 2))
        context.form_is_bound, context.form_is_edit = outer
        self._prop_indent = indent
        submit_style = selector_style_map.get(f"#{node.get('submit_id')}")
        if submit_style:
            self._element_styles[node["submit_id"]] = submit_style
        props = self._build_component_props(
            component_id=component_id,
            class_list=class_list,
            style=style,
            extra_props={
                "endpoint": binding.get("endpoint") if bound else None,
                "entity": binding.get("entity") if bound else None,
                "fields": fields if bound else None,
                "mode": "edit" if is_edit else None,
                "kept": node.get("kept") if is_edit else None,
                "openAs": node.get("open_as") if is_edit else None,
                "linksToAdd": node.get("links_to_add") if bound else None,
                "successPath": node.get("success_path"),
                "successRecord": node.get("success_record"),
                "keyFields": node.get("success_key_fields"),
                "successMessage": node.get("success_message"),
                "submitLabel": node.get("submit_label"),
                "submitId": node.get("submit_id"),
                "submitClassName": node.get("submit_class"),
                "appendSubmit": None if append_submit else False,
            },
            style_as_rule=True,
        )
        if is_edit:
            inner = f"{indent_str}  {{(initial) => (\n{indent_str}    <>\n{inner}\n{indent_str}    </>\n{indent_str}  )}}"
        return f"{indent_str}<FormBlock{props}>\n{inner}\n{indent_str}</FormBlock>"

    @staticmethod
    def _saves_records(node: Dict[str, Any]) -> bool:
        """Whether a form saves what is entered: it is bound to a class, and so is an input of it."""
        return bool((node.get("data_binding") or {}).get("endpoint")
                    and any(field.get("field") for field in node.get("inputs") or []))

    @classmethod
    def _holds_submit(cls, nodes: List[Dict[str, Any]]) -> bool:
        return any(node["type"] == "form-submit" or cls._holds_submit(node.get("children") or []) for node in nodes)

    @staticmethod
    def _form_block_field(field: Dict[str, Any], is_edit: bool) -> Dict[str, Any]:
        """What FormBlock needs to read one input."""
        lookup = field.get("lookup") or {}
        entry = {
            "name": field["id"], "field": field["field"], "type": field.get("field_type") or "str",
            # The runtime reads the name of the attribute as a label itself
            "label": field["label"] if field["label"] != readable_name(field["field"]) else None,
            "multiple": field.get("many"),
            "target": lookup.get("targetField") if is_edit or field.get("many") else None,
            "nullable": field.get("nullable") if is_edit else None,
            # A record can be saved without this link; the form then says that it is still to add
            "later": field.get("later"),
        }
        return {key: value for key, value in entry.items() if value is not None}

    def _render_field_label(self, field: Dict[str, Any], selector_style_map: Dict[str, Dict[str, Any]],
                            indent_str: str, edit: bool = False) -> str:
        """The label of a form's input: as designed, else in the default look (src/index.css)."""
        label_id = field.get("label_id")
        default_look = ["bsr-label", "ds-label"] if field.get("is_block") else ["bsr-label"]
        props = self._build_element_props(
            label_id, field.get("label_class") or default_look, selector_style_map.get(f"#{label_id}") or {}, {}, None)
        text = f"{{{json.dumps(field['label'], ensure_ascii=False)}}}"
        later_style = self._format_prop("style", {"fontWeight": "normal", "opacity": 0.75})
        later = f"<span {later_style}> (can be added later)</span>"
        if field.get("required"):
            text += self._required_star()
        elif field.get("later") and edit:
            # A record that has the link keeps one
            text += f"{{{self._has_link(field)} ? {self._required_star()} : {later}}}"
        elif field.get("later"):
            text += later
        html_for = self._format_prop("htmlFor", self._control_id(field))
        return f"{indent_str}<label {html_for}{props}>{text}</label>"

    def _required_star(self) -> str:
        """The mark of a field that must be filled in: a red that reads on white and on the grey of a page."""
        style = self._format_prop("style", {"color": "var(--bsr-danger, #d42424)", "marginLeft": "2px"})
        return f"<span {style}>*</span>"

    @staticmethod
    def _has_link(field: Dict[str, Any]) -> str:
        """In an edit form: whether the open record has a record at the end the field sets."""
        return f"initial[{json.dumps(field['id'])}].length > 0"

    @staticmethod
    def _control_id(field: Dict[str, Any]) -> str:
        """The id of the control: an editor block gives its own id to the box around the control."""
        return field["id"] if field.get("is_block") else field.get("dom_id") or field["id"]

    def _render_form_field(self, node: Dict[str, Any], selector_style_map: Dict[str, Dict[str, Any]],
                           context: _PageRenderContext, indent: int) -> str:
        """An input with its label, unless the form shows that elsewhere (``own_label``)."""
        field = node["field"]
        control_id = self._control_id(field)
        style = selector_style_map.get(f"#{field.get('dom_id')}") or {}
        class_list = field.get("class_list") or []
        is_block = bool(field.get("is_block"))
        has_label = node.get("own_label") is not False and not field.get("hidden_label")
        # Inside a container of the design the input stands as it does there, without a box of its own
        boxed = is_block or node.get("boxed") or has_label
        inner_indent = indent + 2 if boxed else indent
        indent_str = " " * inner_indent
        initial = f"initial[{json.dumps(field['id'])}]" if context.form_is_edit and field.get("field") else None
        # In a block of the editor the parts have the classes they have on the canvas
        control_classes = class_list
        if is_block:  # a tick box is no box to type in
            control_classes = [] if field.get("type") == "Checkbox" else ["bsr-control", "ds-input"]
        control_style = {} if is_block else style

        lookup = field.get("lookup")
        if lookup and context.form_is_bound:
            # Related records are chosen from the records of their class
            component = "LookupMultiSelect" if field.get("many") else "LookupSelect"
            context.imports.add(component)
            props = self._build_component_props(
                component_id=control_id,
                class_list=control_classes or ["bsr-control"],
                style=control_style,
                include_class_name=component == "LookupSelect",
                extra_props={"name": field["id"], **lookup, "required": field.get("required") or None},
                style_as_rule=True,
            )
            if initial:
                props += f" defaultValue={{{initial}}}"
            if initial and field.get("later"):
                props += f" required={{{self._has_link(field)}}}"
            control = f"{indent_str}<{component}{props} />"
        else:
            attributes = {"name": field["id"]}
            if field.get("hidden_label"):
                attributes["aria-label"] = field["label"]
            control = self._render_input(
                {"input_type": field.get("type"), "initial": initial,
                 **{key: field.get(key) for key in (
                     "placeholder", "required", "options", "min_value", "max_value", "step", "multiple",
                     "default_value", "rows", "accept", "max_length", "min_length", "pattern")}},
                control_id, control_classes, control_style, attributes, indent_str, context)

        if field.get("fixed"):
            # What a disabled control shows is sent back as it is stored
            control = f'{indent_str}<fieldset disabled className="bsr-fixed">\n{control}\n{indent_str}</fieldset>'
        lines = [self._render_field_label(field, selector_style_map, indent_str, context.form_is_edit)] if has_label else []
        lines.append(control)
        if has_label and is_block and field.get("type") in ("Checkbox", "Toggle"):
            # Its label stands beside it, as on the canvas
            lines = [f'{indent_str}<div className="bsr-check">', *reversed(lines), f"{indent_str}</div>"]
        if not boxed:
            return control
        box = self._build_element_props(
            field.get("dom_id") if is_block else "", (class_list if is_block else []) or ["bsr-field"],
            style if is_block else {}, {}, None)
        outer = " " * indent
        return f"{outer}<div{box}>\n" + "\n".join(lines) + f"\n{outer}</div>"

    @staticmethod
    def _runs_method(node: Dict[str, Any]) -> bool:
        return node.get("action_type") == "run-method" or "endpoint" in (node.get("attributes") or {})

    def _render_button(
        self,
        node: Dict[str, Any],
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        attributes: Dict[str, Any],
        selector_style_map: Dict[str, Dict[str, Any]],
        context: _PageRenderContext,
        indent: int,
    ) -> str:
        indent_str = " " * indent
        # An icon or styled words in the button, shown instead of its label
        content = self._render_inside("button", node.get("children") or [], selector_style_map, context, indent + 2)

        def element(tag: str, props: str) -> str:
            return f"{indent_str}<{tag}{props}>\n{content}\n{indent_str}</{tag}>" if content \
                else f"{indent_str}<{tag}{props} />"

        crud = node.get("crud")
        if crud:
            # Create/update/delete: run through the bound table's dialog/endpoint
            context.imports.add("CrudButton")
            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "label": attributes.get("button-label") or node.get("label") or node.get("name"),
                    "action": crud.get("action"),
                    "tableId": crud.get("tableId"),
                    "onOpenRecord": crud.get("onOpenRecord"),
                    "entity": crud.get("entity"),
                    "targetPath": crud.get("targetPath"),
                    "confirmMessage": crud.get("confirmMessage"),
                },
                style_as_rule=True,
            )
            return element("CrudButton", props)

        if self._runs_method(node):
            context.imports.add("MethodButton")
            endpoint = attributes.get("endpoint")
            is_instance_method = attributes.get("is-instance-method")
            instance_source = attributes.get("instance-source")
            input_params = attributes.get("input-parameters") or {}
            parameters: List[Dict[str, Any]] = []
            if isinstance(input_params, dict):
                for name, param_meta in input_params.items():
                    if isinstance(param_meta, dict):
                        parameter: Dict[str, Any] = {
                            "name": name,
                            "type": str(param_meta.get("type", "any")),
                            "required": bool(param_meta.get("required", True)),
                        }
                        if "default" in param_meta:
                            parameter["default"] = param_meta.get("default")
                        if param_meta.get("input_kind"):
                            parameter["inputKind"] = str(param_meta.get("input_kind"))
                        if param_meta.get("entity"):
                            parameter["entity"] = str(param_meta.get("entity"))
                        if param_meta.get("lookup_field"):
                            parameter["lookupField"] = str(param_meta.get("lookup_field"))
                            parameter["lookupType"] = param_meta.get("lookup_type")
                        if param_meta.get("type_field"):
                            parameter["typeField"] = param_meta.get("type_field")
                        if param_meta.get("target_field"):
                            parameter["targetField"] = str(param_meta.get("target_field"))
                            parameter["targetType"] = str(param_meta.get("target_type"))
                        if isinstance(param_meta.get("options"), list):
                            parameter["options"] = param_meta.get("options")
                        parameters.append(parameter)
                    else:
                        parameters.append({"name": name, "type": str(param_meta), "required": True})
            elif isinstance(input_params, list):
                for item in input_params:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name")
                    if not name:
                        continue
                    parameter: Dict[str, Any] = {
                        "name": name,
                        "type": str(item.get("type", "any")),
                        "required": bool(item.get("required", True)),
                    }
                    if "default" in item:
                        parameter["default"] = item.get("default")
                    if item.get("inputKind"):
                        parameter["inputKind"] = str(item.get("inputKind"))
                    if item.get("entity"):
                        parameter["entity"] = str(item.get("entity"))
                    if item.get("lookupField"):
                        parameter["lookupField"] = str(item.get("lookupField"))
                    if isinstance(item.get("options"), list):
                        parameter["options"] = item.get("options")
                    parameters.append(parameter)
            label = attributes.get("button-label") or node.get("label") or node.get("name") or "Execute"

            props = self._build_component_props(
                component_id=component_id,
                class_list=class_list,
                style=style,
                extra_props={
                    "endpoint": endpoint,
                    "label": label,
                    "parameters": parameters if parameters else None,
                    "isInstanceMethod": self._to_bool(is_instance_method),
                    "instanceSourceTableId": instance_source,
                    "onOpenRecord": attributes.get("on-open-record"),
                    "instanceKeyFields": attributes.get("instance-key-fields"),
                    "instanceEntity": attributes.get("instance-entity"),
                    "instanceDisplayField": attributes.get("instance-display-field") or None,
                    "instanceDisplayType": attributes.get("instance-display-type"),
                    "instanceTypeField": attributes.get("instance-type-field"),
                    "instanceType": attributes.get("instance-type"),
                    "confirmMessage": attributes.get("confirm-message"),
                },
                style_as_rule=True,
            )
            return element("MethodButton", props)

        target_path = self._resolve_target_path(node)
        label = node.get("label") or node.get("name") or "Button"
        address = self._address(target_path, label, context)
        on_click_expr = None
        if address:
            context.needs_navigate = True
            on_click_expr = f"navigate({address})"
        elif node.get("target_url"):
            on_click_expr = f"window.location.assign({json.dumps(node['target_url'])})"
        if on_click_expr:
            if node.get("confirm_message"):
                on_click_expr = f"{{ if (window.confirm({json.dumps(node['confirm_message'])})) {on_click_expr}; }}"
            on_click_expr = f"() => {on_click_expr}"

        props = self._build_element_props(component_id, class_list, style, attributes, on_click_expr)
        if not on_click_expr and not target_path:
            logger.warning(
                "Button %r (%s) has no action, method or target page: it is generated as a button "
                "that does nothing.", label, component_id,
            )
        if content:
            return element("button", props)
        content_expr = f"{{{json.dumps(label, ensure_ascii=False)}}}"
        return f"{indent_str}<button{props}>{content_expr}</button>"

    # ------------------------------------------------------------------ #
    # Prop helpers
    # ------------------------------------------------------------------ #
    def _build_element_props(
        self,
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        attributes: Dict[str, Any],
        on_click_expr: Optional[str],
        extra_props: Optional[Dict[str, Any]] = None,
    ) -> str:
        props: List[str] = []
        if component_id:
            props.append(f" {self._format_prop('id', component_id)}")

        class_names = [cls[1:] if cls.startswith(".") else cls for cls in (class_list or []) if cls]
        if class_names:
            props.append(f" {self._format_prop('className', ' '.join(class_names))}")

        if style and component_id:
            self._element_styles[component_id] = style
        elif style:
            props.append(f" {self._format_prop('style', self._inline_style(style))}")

        if on_click_expr:
            props.append(" onClick={" + on_click_expr + "}")

        cleaned_attrs = dict(attributes or {})
        # React props, not HTML attributes: dangerouslySetInnerHTML would inject markup from the GUI JSON.
        for key in ("id", "class", "className", "style", "dangerouslySetInnerHTML", "ref", "key"):
            cleaned_attrs.pop(key, None)

        if extra_props:
            for key, value in extra_props.items():
                if value is not None and value != "":
                    props.append(f" {self._format_prop(key, value)}")

        for key in [key for key, value in cleaned_attrs.items()
                    if isinstance(value, str) and _PLAIN_ATTRIBUTE.fullmatch(key)]:
            props.append(f" {jsx_attribute(key, cleaned_attrs.pop(key))}")
        if cleaned_attrs:
            props.append(f" {{...{json.dumps(cleaned_attrs, ensure_ascii=False)}}}")

        return "".join(props)

    def _build_component_props(
        self,
        component_id: str,
        class_list: List[str],
        style: Dict[str, Any],
        extra_props: Dict[str, Any],
        style_prop_name: str = "style",
        include_class_name: bool = True,
        style_as_rule: bool = False,
    ) -> str:
        """``style_as_rule``: the component puts its ``id`` and ``className`` on the element the style is for,
        so the style is written as a rule of that id like any element's."""
        props: List[str] = []
        if component_id:
            props.append(f" {self._format_prop('id', component_id)}")

        if include_class_name:
            class_names = [cls[1:] if cls.startswith(".") else cls for cls in (class_list or []) if cls]
            if class_names:
                props.append(f" {self._format_prop('className', ' '.join(class_names))}")

        if component_id and style_prop_name == "styles":
            self._inline_styled[component_id] = ""
        if style and component_id and style_as_rule:
            self._element_styles[component_id] = style
        elif style:
            props.append(f" {self._format_prop(style_prop_name, self._inline_style(style))}")

        for key, value in (extra_props or {}).items():
            if value is None or value == "":
                continue
            props.append(f" {self._format_prop(key, value)}")

        return "".join(props)

    # A structured prop longer than this is written across lines: a line of several thousand characters
    # (a whole table) cannot be edited reliably, one column per line can.
    _MAX_LINE = 160

    def _format_prop(self, name: str, value: Any) -> str:
        if isinstance(value, bool):
            return f"{name}={{{str(value).lower()}}}"
        if isinstance(value, (int, float)):
            return f"{name}={{{value}}}"
        if isinstance(value, (list, dict)):
            return f"{name}={{{json_lines(value, getattr(self, '_prop_indent', 0) + 2, self._MAX_LINE)}}}"
        return jsx_attribute(name, value)

    # ------------------------------------------------------------------ #
    # Style helpers for page rendering
    # ------------------------------------------------------------------ #
    @staticmethod
    def _inline_style(style: Dict[str, Any]) -> Dict[str, Any]:
        """``style`` for a ``style`` or ``styles`` prop, where React drops a value marked ``!important``."""
        return {
            key: re.sub(r"\s*!important", "", value) if isinstance(value, str) else value
            for key, value in style.items()
        }

    @staticmethod
    def _nav_style(style: Dict[str, Any]) -> Dict[str, Any]:
        """A navigation bar's fixed height becomes its minimum height, so the bar
        grows when its items wrap on a narrow screen (``src/index.css``) instead
        of spilling over the page. A bar that scrolls inside its height, is laid
        out against the viewport (fixed, absolute) or is collapsed (0) keeps it."""
        height = str(style.get("height", "")).strip()
        if not height or height == "auto" or "minHeight" in style or re.fullmatch(r"0(\.0*)?[a-z%]*", height):
            return style
        if str(style.get("position", "")).strip() in ("fixed", "absolute"):
            return style
        if any(str(style.get(key, "visible")).strip() != "visible" for key in ("overflow", "overflowX", "overflowY")):
            return style
        style = {key: value for key, value in style.items() if key != "height"}
        style["minHeight"] = height
        return style

    def _compute_style(
        self,
        component_id: str,
        class_list: List[str],
        selector_style_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        style: Dict[str, Any] = {}
        if component_id:
            selector = f"#{component_id}"
            if selector in selector_style_map:
                style.update(selector_style_map[selector])

        for cls in class_list or []:
            selector = cls if cls.startswith((".", "#")) else f".{cls}"
            if selector in selector_style_map:
                style.update(selector_style_map[selector])

        return style

    # ------------------------------------------------------------------ #
    # Navigation helpers
    # ------------------------------------------------------------------ #
    def _resolve_target_path(self, node: Dict[str, Any]) -> Optional[str]:
        if node.get("target_screen_path"):
            return node.get("target_screen_path")
        target_screen_id = node.get("target_screen_id")
        if target_screen_id:
            mapped = getattr(self, "_page_path_map", {}).get(target_screen_id)
            if mapped:
                return mapped

        events = node.get("events") or []
        for event in events:
            actions = event.get("actions") or []
            for action in actions:
                if action.get("kind") == "Transition":
                    target_path = action.get("target_screen_path")
                    if not target_path:
                        target_id = action.get("target_screen_id") or action.get("target_screen")
                        if target_id:
                            target_path = getattr(self, "_page_path_map", {}).get(target_id)
                    return target_path or self._path_from_name(action.get("target_screen"))
        return None

    def _address(self, url: Optional[str], label: str, context: _PageRenderContext) -> Optional[str]:
        """``url`` as a JavaScript expression. A record page is opened with the record of the current page; None
        when that shows none of its class: without a record in the address the app opens its start page."""
        if not url or url not in self._record_pages:
            return json.dumps(url) if url else None
        record_class = self._record_pages[url]
        if record_class == context.record_class:
            context.needs_record = True
            return f'{json.dumps(url + "/")} + record.id + (record.query ?? "")'
        logger.warning("%r leads to the page %r, which shows one %s, but no %s is open where it stands: it does "
                       "nothing. Open that page with a click on a row of a table or a card list.",
                       label, url, record_class, record_class)
        return None

    def _href(self, url: Optional[str], address: Optional[str]) -> str:
        """The ``href`` of a link to ``url``, whose ``_address`` is given; empty when it leads nowhere."""
        if not address:
            return ""
        return f" href={{{address}}}" if url in self._record_pages else f" {self._format_prop('href', url)}"

    @staticmethod
    def _router_click(address: str, context: _PageRenderContext) -> str:
        """The click handler of an anchor that opens an ``_address`` through the router."""
        context.imports.add("onPlainClick")
        return f"onPlainClick(() => navigate({address}))"

    def _page_route(self, url: Optional[str]) -> Optional[str]:
        """``url`` when it is the route of one of the app's own pages."""
        return url if url and url in getattr(self, "_page_path_map", {}).values() else None

    @staticmethod
    def _path_from_name(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        return page_route(name)

    # ------------------------------------------------------------------ #
    # Tag helpers
    # ------------------------------------------------------------------ #
    # Where the parts of a table may stand; anywhere else they are a ``div``
    _TABLE_PARTS = {
        "caption": {"table"}, "thead": {"table"}, "tbody": {"table"}, "tfoot": {"table"},
        "tr": {"table", "thead", "tbody", "tfoot"}, "th": {"tr"}, "td": {"tr"},
    }

    @staticmethod
    def _table_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
        """The attributes with those of a table cell named as React expects them."""
        names = {"colspan": "colSpan", "rowspan": "rowSpan"}
        cells = {name: int(attributes[key]) for key, name in names.items() if str(attributes.get(key)).strip().isdecimal()}
        return {**{key: value for key, value in attributes.items() if key not in names}, **cells}

    @classmethod
    def _select_container_tag(cls, tag: Optional[str], parent: Sequence[str] = ()) -> str:
        """The tag of an element with children; ``parent``: the tag of the element around it, if any."""
        valid_tags = {
            "section",
            "article",
            "header",
            "footer",
            "nav",
            "aside",
            "main",
            "div",
            "ul",
            "ol",
            "li",
            "span",
            "table",
            "figure",
            "fieldset",
            "details",
            "dl",
            "hr",
        }
        tag_value = (tag or "").lower()
        if tag_value in cls._TABLE_PARTS:
            return tag_value if cls._TABLE_PARTS[tag_value].intersection(parent) else "div"
        if tag_value in valid_tags:
            return tag_value
        # A heading or paragraph with bold words, a link or an icon in it
        return _SVG_TAGS.get(tag_value) or (tag_value if tag_value in cls._TEXT_ELEMENT_TAGS else "div")

    # Tags a text element keeps (``label`` stays a ``p``: its ``for`` is not a React prop)
    _TEXT_ELEMENT_TAGS = {
        "h1", "h2", "h3", "h4", "h5", "h6", "p", "span", "div", "li", "text", "tspan",
        "strong", "em", "b", "i", "u", "s", "strike", "small", "mark", "del", "ins", "sub", "sup",
        "code", "kbd", "samp", "var", "abbr", "cite", "q", "dfn", "time",
        "blockquote", "pre", "figcaption", "summary", "dt", "dd", "address", "legend",
    }

    @classmethod
    def _select_text_tag(cls, tag: Optional[str], parent: Sequence[str] = ()) -> str:
        """The tag of a text element: its own, else the one a container of that tag
        gets (``nav`` stays, ``td`` outside a table becomes ``div``); ``p`` when it has none."""
        tag_value = (tag or "").lower()
        if not tag_value or tag_value == "label":
            return "p"
        if tag_value in cls._TEXT_ELEMENT_TAGS:
            return tag_value
        return cls._select_container_tag(tag_value, parent)

    @staticmethod
    def _react_svg_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
        """SVG attribute names as React expects them: ``stroke-width`` -> ``strokeWidth``."""
        return {
            key if key.startswith(("aria-", "data-"))
            else re.sub(r"[-:](\w)", lambda m: m.group(1).upper(), key): value
            for key, value in attributes.items()
        }

    # ------------------------------------------------------------------ #
    # Utility helpers for pages
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_pascal_case(value: str) -> str:
        if not value:
            return ""
        parts = re.split(r"[^a-zA-Z0-9]+", value)
        return "".join(part.capitalize() for part in parts if part)

    @staticmethod
    def _to_bool(value: Any) -> Optional[bool]:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)

    # ------------------------------------------------------------------ #
    # App.tsx generation for page routing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _route_pattern(page: Dict[str, Any]) -> str:
        """The route of a page; a record page takes the key of its record ("/order/:id")."""
        keys = page["record_key_fields"] if page["record_class"] else []
        return "/".join([page["route_path"], *(f":id{index or ''}" for index in range(len(keys)))])

    def _page_element(self, page: Dict[str, Any]) -> str:
        """The JSX of a page; a record page loads its record for everything on it."""
        element = f"<{page['component_name']} />"
        if not page["record_class"]:
            return element
        type_field = f" {self._format_prop('typeField', page['record_type_field'])}" if page["record_type_field"] else ""
        return (f"<RecordProvider {self._format_prop('cls', page['record_class'])} "
                f"keyFields={{{json.dumps(page['record_key_fields'], ensure_ascii=False)}}}{type_field}>"
                f"{element}</RecordProvider>")

    def _write_app_tsx(self, page_infos: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
        if not page_infos:
            return

        default_route = None
        main_page_id = meta.get("main_page_id")
        for page in page_infos:
            if main_page_id and page.get("page_id") == main_page_id:
                default_route = page.get("route_path")
                break
        if not default_route:
            main_page = next((p for p in page_infos if p.get("is_main")), None)
            default_route = (main_page or page_infos[0]).get("route_path")

        import_lines = []
        for page in page_infos:
            import_lines.append(
                _TRACED_TEXT.render(
                    element=page.get("element"), label="import",
                    text=f"import {page['component_name']} from \"{page['file_name']}\";",
                )
            )
        imports = "\n".join(import_lines)

        routes = "\n".join(
            [
                _TRACED_TEXT.render(
                    element=p.get("element"), label="route",
                    text=f"            <Route {self._format_prop('path', self._route_pattern(p))} element={{{self._page_element(p)}}} />",
                )
                for p in page_infos
            ]
        )

        to_start_page = f"<Navigate {self._format_prop('to', default_route)} replace />"
        app_contents = (
            "import React from \"react\";\n"
            "import { Routes, Route, Navigate } from \"react-router-dom\";\n"
            "import { TableProvider } from \"./contexts/TableContext\";\n"
            + ("import { RecordProvider } from \"./components/runtime/recordContext\";\n"
               if any(page["record_class"] for page in page_infos) else "")
            + "import { extensionRoutes } from \"./extensions.runtime\";\n"
            + imports
            + "\n\n"
            "function App() {\n"
            "  return (\n"
            "    <TableProvider>\n"
            "      <div className=\"app-container\">\n"
            "        <main className=\"app-main\">\n"
            "          <Routes>\n"
            + routes
            + "\n"
            "            {extensionRoutes()}\n"
            f"            <Route path=\"/\" element={{{to_start_page}}} />\n"
            f"            <Route path=\"*\" element={{{to_start_page}}} />\n"
            "          </Routes>\n"
            "        </main>\n"
            + (_BUILT_WITH_BESSER if self.built_with_besser else "")
            + "      </div>\n"
            "    </TableProvider>\n"
            "  );\n"
            "}\n"
            "export default App;\n"
        )

        self._write_traced("src/App.tsx", app_contents)
    # --------------------------------------------------------------------- #
    # Context builders
    # --------------------------------------------------------------------- #

