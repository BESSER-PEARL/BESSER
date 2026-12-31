"""Build a React app from editor-shaped GUI JSON (class diagram + GrapesJS pages)."""
import contextlib
import html
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from besser.generators.backend import BackendGenerator
from besser.generators.react import ReactGenerator
from besser.generators.react.used_files import component_names, library_templates
from besser.spec_driven_agent.validation.ui_probe import find_browser
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.backend.generated_app import booted


def class_diagram(classes, associations=()):
    """v4 class diagram JSON (``{nodes, edges}``). ``classes`` = {Name: [(attr, type), ...]},
    an attribute optionally with a dict of extra fields (``{"isExternalId": True}``);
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
            "sourceHandle": "right", "targetHandle": "left",
            "data": {"name": name, "sourceRole": source[1], "sourceMultiplicity": source[2],
                     "targetRole": target[1], "targetMultiplicity": target[2], "points": []},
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
    def __init__(self, gui_model, src, class_json=None, gui_json=None, domain=None):
        self.gui_model = gui_model
        self.domain = domain
        self.src = src
        self.class_json = class_json
        self.gui_json = gui_json

    def page(self, name):
        return _read(os.path.join(self.src, "pages", f"{name}.tsx"))

    def with_library(self):
        """The same app with every component of the library."""
        folder = f"{os.path.dirname(self.src)}-library"
        if not os.path.exists(folder):
            ReactGenerator(self.domain, self.gui_model, output_dir=folder, components=list(component_names())).generate()
        return GeneratedApp(self.gui_model, os.path.join(folder, "src"), self.class_json, self.gui_json, self.domain)

    def file(self, *parts):
        """A file of ``src``. One of the component library that the app did not get, as it would get it: the tests of a
        component read its source from any app."""
        path = os.path.join(self.src, *parts)
        if not os.path.exists(path) and "/".join(("src", *parts)) in library_templates():
            path = os.path.join(self.with_library().src, *parts)
        return _read(path)

    @contextlib.contextmanager
    def backend(self):
        """A test client of the backend generated for the same classes, on an empty database."""
        folder = os.path.join(self.src, "..", "backend")
        BackendGenerator(model=self.domain, output_dir=folder, tests=True).generate()
        with booted(os.path.abspath(folder)) as (client, _samples):
            yield client


@pytest.fixture
def build_app(tmp_path):
    def build(classes, pages, associations=(), link_classes=None, one_way=()):
        """``link_classes`` = {association name: class name} makes that class the
        association class of that association; those named in ``one_way`` can be
        followed from their first class to the second only."""
        class_json = class_diagram(classes, associations)
        for edge in class_json["edges"]:
            if edge["data"]["name"] in one_way:
                edge["type"] = "ClassUnidirectional"
        for association, class_name in (link_classes or {}).items():
            class_json["edges"].append({
                "id": f"link-{class_name}", "type": "ClassLinkRel",
                "source": f"rel-{association}", "target": f"cls-{class_name}", "data": {"points": []},
            })
        project_gui = gui_json(pages)
        domain = process_class_diagram({"title": "Domain", "model": class_json})
        gui_model = process_gui_diagram(project_gui, class_json, domain)
        ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
        return GeneratedApp(gui_model, os.path.join(str(tmp_path), "src"), class_json, project_gui, domain)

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


def _node_running_typescript():
    """Node.js 22.6+ runs TypeScript by stripping its types; None without one."""
    node = shutil.which("node")
    if not node:
        return None
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    try:
        major, minor = (int(part) for part in version.split(".")[:2])
    except ValueError:
        return None
    return node if (major, minor) >= (22, 6) else None


def function_source(source, start):
    """The text of the arrow function of a generated file that begins with ``start``
    (indented two spaces, ending at the first ``  };`` line)."""
    begin = source.index(start)
    return source[begin:source.index("\n  };\n", begin) + 5]


def module_source(app, *paths):
    """The generated TypeScript modules ``paths`` (relative to ``src``) as one script: their
    imports of each other removed, their declarations in one scope."""
    return "\n".join(re.sub(r"^import\b[^;]*;$", "", app.file(*path.split("/")), flags=re.M) for path in paths)


def _luminance(colour):
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def wcag_contrast(one, other):
    """The WCAG contrast of two ``#rrggbb`` colours: 1 (the same) to 21."""
    low, high = sorted((_luminance(one), _luminance(other)))
    return (high + 0.05) / (low + 0.05)


@pytest.fixture
def contrast():
    return wcag_contrast


@pytest.fixture
def ts_modules():
    return module_source


@pytest.fixture
def ts_function():
    return function_source


@pytest.fixture
def run_ts(tmp_path):
    """Run a TypeScript snippet with Node.js and return what it prints as JSON;
    skips the test when no Node.js 22.6+ is installed."""
    node = _node_running_typescript()
    if node is None:
        pytest.skip("needs Node.js 22.6+ to run TypeScript")

    def run(code, name="snippet.ts"):
        script = tmp_path / name
        script.write_text(code, encoding="utf-8")
        result = subprocess.run([node, "--experimental-strip-types", "--no-warnings", str(script)],
                                capture_output=True, text=True, check=True, cwd=str(tmp_path))
        return json.loads(result.stdout)

    return run


def _headless(tmp_path, content, *options):
    """Open an HTML page in a headless browser; skips the test when no Chromium-family browser is installed."""
    browser = find_browser()
    if browser is None:
        pytest.skip("needs a Chromium-family browser")
    page = tmp_path / "layout.html"
    page.write_text(content, encoding="utf-8")
    sandbox = ["--no-sandbox"] if sys.platform.startswith("linux") else []
    return subprocess.run([browser, "--headless", "--disable-gpu", "--no-first-run", *sandbox,
                           f"--user-data-dir={tmp_path / 'browser'}", *options, page.as_uri()],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)


@pytest.fixture
def lay_out(tmp_path):
    """Lay out ``body`` with ``css`` in a headless browser, on a screen ``width`` px wide, and return the value of the
    JavaScript expression ``measure``."""
    def run(css, body, measure, width=390):
        # In a frame: a browser window has a minimum width, and media queries read that of the frame.
        screen = (f"<!DOCTYPE html><style>{css}</style><body>{body}"
                  f"<script>parent.document.body.dataset.measured = JSON.stringify({measure})</script>")
        result = _headless(tmp_path, f'<!DOCTYPE html><meta charset="utf-8"><body><iframe srcdoc="{html.escape(screen)}" '
                           f'style="border: 0; width: {width}px; height: 844px"></iframe>', "--dump-dom")
        measured = re.search(r'data-measured="([^"]*)"', result.stdout)
        assert measured, result.stderr[-2000:]
        return json.loads(html.unescape(measured.group(1)))

    return run


@pytest.fixture
def picture(tmp_path):
    """The PNG file, as bytes, of ``body`` with ``css`` in a headless browser."""
    def run(css, body):
        target = tmp_path / "picture.png"
        target.unlink(missing_ok=True)
        result = _headless(tmp_path, f'<!DOCTYPE html><meta charset="utf-8"><style>{css}</style><body>{body}',
                           "--window-size=500,200", f"--screenshot={target}")
        assert target.is_file(), result.stderr[-2000:]
        return target.read_bytes()

    return run


@pytest.fixture
def printed(tmp_path):
    """The PDF file, as bytes and without its dates, of ``body`` with ``css`` in a headless browser."""
    def run(css, body):
        target = tmp_path / "printed.pdf"
        target.unlink(missing_ok=True)
        result = _headless(tmp_path, f'<!DOCTYPE html><meta charset="utf-8"><style>{css}</style><body>{body}',
                           "--no-pdf-header-footer", f"--print-to-pdf={target}")
        assert target.is_file(), result.stderr[-2000:]
        return re.sub(rb"/(?:Creation|Mod)Date \([^)]*\)", b"", target.read_bytes())

    return run
