"""Build a React app from editor-shaped GUI JSON (class diagram + GrapesJS pages)."""
import os

import pytest

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)


def class_diagram(classes, associations=()):
    """v4 class diagram JSON (``{nodes, edges}``). ``classes`` = {Name: [(attr, type), ...]}, an
    attribute optionally with a dict of extra fields (``{"isExternalId": True}``);
    the class id is ``cls-<Name>`` and an attribute id ``attr-<Name>-<attr>``.
    ``associations`` = [(name, (Class, role, multiplicity), (Class, role, multiplicity)), ...]."""
    nodes = []
    for index, (class_name, attributes) in enumerate(classes.items()):
        class_id = f"cls-{class_name}"
        rows = [
            {
                "id": f"attr-{class_name}-{attr_name}", "name": attr_name,
                "visibility": "public", "attributeType": attr_type,
                "isOptional": False, "isDerived": False, "isId": False,
                **(extra[0] if extra else {}),
            }
            for attr_name, attr_type, *extra in attributes
        ]
        nodes.append({
            "id": class_id, "type": "class",
            "position": {"x": index * 300, "y": 0}, "width": 220, "height": 200,
            "data": {"name": class_name, "stereotype": None, "attributes": rows, "methods": []},
        })
    edges = [
        {
            "id": f"rel-{name}", "type": "ClassBidirectional",
            "source": f"cls-{source[0]}", "target": f"cls-{target[0]}",
            "data": {
                "name": name,
                "sourceRole": source[1], "sourceMultiplicity": source[2],
                "targetRole": target[1], "targetMultiplicity": target[2],
                "points": [],
            },
        }
        for name, source, target in associations
    ]
    return {"version": "4.0.0", "type": "ClassDiagram", "size": {"width": 2000, "height": 1000},
            "nodes": nodes, "edges": edges, "interactive": {"elements": {}, "relationships": {}},
            "assessments": {}}


def gui_json(pages):
    """GrapesJS project JSON; ``pages`` = {Name: [component, ...]}, or {Name: {"components":
    [...], other page keys such as "id" or "route_path"}}."""
    project_pages = []
    for name, content in pages.items():
        page = dict(content) if isinstance(content, dict) else {"components": content}
        components = page.pop("components")
        project_pages.append({"id": f"page-{name.lower()}", "name": name, **page,
                              "frames": [{"component": {"type": "wrapper", "components": components}}]})
    return {"pages": project_pages, "styles": []}


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class GeneratedApp:
    def __init__(self, gui_model, src, class_json=None, gui_json=None):
        self.gui_model = gui_model
        self.src = src
        self.class_json = class_json
        self.gui_json = gui_json

    def page(self, name):
        return _read(os.path.join(self.src, "pages", f"{name}.tsx"))

    def file(self, *parts):
        return _read(os.path.join(self.src, *parts))


@pytest.fixture
def build_app(tmp_path):
    def build(classes, pages, associations=(), link_classes=None):
        """``link_classes`` = {association name: class name} makes that class the
        association class of that association."""
        class_json = class_diagram(classes, associations)
        for association, class_name in (link_classes or {}).items():
            class_json["edges"].append({
                "id": f"link-{class_name}", "type": "ClassLinkRel",
                "source": f"rel-{association}", "target": f"cls-{class_name}",
                "data": {"name": "", "points": []},
            })
        project_gui = gui_json(pages)
        domain = process_class_diagram({"title": "Domain", "model": class_json})
        gui_model = process_gui_diagram(project_gui, class_json, domain)
        ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
        return GeneratedApp(gui_model, os.path.join(str(tmp_path), "src"), class_json, project_gui)

    return build


def jsx_tag(source, tag, contains=None):
    """The first ``<tag ... />`` (or ``<tag ...>``) of the page source, optionally
    the first one containing ``contains``."""
    start = 0
    while True:
        begin = source.index(f"<{tag}", start)
        depth, i = 0, begin
        while True:
            char = source[i]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            elif char == ">" and depth == 0:
                break
            i += 1
        snippet = source[begin:i + 1]
        if contains is None or contains in snippet:
            return snippet
        start = i


@pytest.fixture
def jsx():
    return jsx_tag
