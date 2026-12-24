"""``besser view``: a picture of a model, as Mermaid text, an HTML page or an SVG image."""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

from besser.cli import commands
from besser.cli.browser import open_for_user
from besser.cli.files import write_file
from besser.cli.loading import LoadedModel, LoadedModels, ModelLoadError, load_models
from besser.cli.processes import run_bounded
from besser.cli.output import EXIT_FAILED, EXIT_USAGE, Result, ShownPath, failure, stdout_to_stderr

# The build of Mermaid a page loads. The hash is that of the file: a browser refuses any other content.
MERMAID_URL = "https://cdn.jsdelivr.net/npm/mermaid@13.0.0/dist/mermaid.min.js"
MERMAID_INTEGRITY = "sha384-TxQHtmX41zT7+Usuq2Lc2q3Scx8O5jnvSSzQp9Gc4i6ikEsihcZ8gi3eLehP3b5F"
# Mermaid refuses a diagram over these limits unless its configuration raises them, as ours does.
_DEFAULT_LIMITS = {"maxTextSize": 50_000, "maxEdges": 500}
_RAISED_LIMITS = {"maxTextSize": 10_000_000, "maxEdges": 100_000}

# Kind of model -> its diagram type in the editor, for the kinds the editor's render server draws well: it lays
# the lines of component and deployment diagrams across their boxes, and leaves out the icons of a neural network.
_EDITOR_DIAGRAMS = {
    "domain": "ClassDiagram", "object": "ObjectDiagram", "state_machine": "StateMachineDiagram",
    "agent": "AgentDiagram", "bpmn": "BPMN",
}
_EDITOR_SERVER_ENV = "WME_NODE_SERVER_URL"
_EDITOR_TIMEOUT_SECONDS = 30
_MMDC_TIMEOUT_SECONDS = 120  # it starts a browser

_PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2937; background: #fff; }}
h1 {{ font-size: 1.25rem; }}
h2 {{ font-size: 1rem; margin-top: 2rem; }}
pre, .diagram {{ overflow-x: auto; }}
.problem {{ color: #b91c1c; }}
</style>
</head>
<body>
<h1>{title}</h1>
{sections}
<script src="{url}" integrity="{integrity}" crossorigin="anonymous"></script>
<script>
(async () => {{
  const report = (element, text) => {{
    const line = document.createElement("p");
    line.className = "problem";
    line.textContent = text;
    element.before(line);
  }};
  const sources = [...document.querySelectorAll("pre")];
  if (!window.mermaid) {{
    report(sources[0], "Mermaid, which draws this page, did not load from cdn.jsdelivr.net. The text of the diagram:");
    return;
  }}
  mermaid.initialize({config});
  for (const [index, source] of sources.entries()) {{
    try {{
      const {{ svg }} = await mermaid.render(`diagram-${{index}}`, source.textContent);
      const drawing = document.createElement("div");
      drawing.className = "diagram";
      drawing.innerHTML = svg;
      source.replaceWith(drawing);
    }} catch (error) {{
      report(source, `Mermaid cannot draw this diagram: ${{error.message}}`);
    }}
  }}
}})();
</script>
</body>
</html>
"""


class _CannotDraw(Exception):
    """One way to draw an SVG image is not available (``EXIT_USAGE``) or failed (``EXIT_FAILED``); the message
    says why."""

    def __init__(self, message: str, exit_code: int = EXIT_USAGE) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def add_parser(add_command: Callable[..., argparse.ArgumentParser]) -> None:
    view = add_command(
        "view", "draw a model: Mermaid text, an HTML page or an SVG image",
        "Draw the models of a file. The extension of -o says as what:\n\n"
        "  .mmd   the text of a Mermaid diagram, which GitHub, GitLab, VS Code and most documentation tools draw\n"
        "  .html  a page that draws every model of the file (it loads Mermaid from cdn.jsdelivr.net)\n"
        f"  .svg   an image, drawn by the editor's render server ({_EDITOR_SERVER_ENV}, default\n"
        "         http://localhost:8080) or by Mermaid's own command, mmdc, when it is installed\n\n"
        "Without -o the page is written to a temporary folder and opened in the browser; its path is\n"
        "printed instead with --json, in CI and when standard output is not a terminal.\n\n"
        "Every kind of model is drawn but a GUI model. A .py model is Python code and is executed to load it.",
    )
    view.add_argument("model", help="a B-UML .py file or an editor .json export; - reads either from standard input")
    view.add_argument("-o", "--output", metavar="FILE",
                      help="the .mmd, .html or .svg file to write; overwritten if it exists")
    view.add_argument("--use", action="append", default=[], metavar="NAME",
                      help="the model to draw when the file holds several; repeat to draw several on an .html page")


def run(args: argparse.Namespace) -> Result:
    from besser.cli.mermaid import draw

    data: dict[str, Any] = {"model": args.model, "output": args.output, "models": [], "opened": False}
    form = ".html" if args.output is None else Path(args.output).suffix.lower()
    if form not in (".mmd", ".html", ".svg"):
        return failure("view", f"view writes a .mmd, .html or .svg file; got {Path(args.output).name or repr('')}",
                       data=data)
    problem = commands._output_file_problem(Path(args.output)) if args.output else None
    if problem:
        return failure("view", problem, data=data)
    try:
        loaded = load_models(args.model)
        models, warnings = _drawn_models(loaded, args.use, one=form != ".html")
    except ModelLoadError as exc:
        return failure("view", str(exc), data=data, cause=exc)
    warnings = [*loaded.errors, *loaded.warnings, *warnings]
    try:
        drawings = [(model, draw(model.kind, model.model)) for model in models]
    except Exception as exc:  # an invalid model may lack what its diagram shows
        return failure("view", f"cannot draw {loaded.path}: {type(exc).__name__}: {exc} ('besser validate "
                               f"{args.model}' checks the model)", EXIT_FAILED, data, exc)
    data["models"] = [{"name": model.name, "kind": model.kind, "type": type(model.model).__name__} for model in models]

    title = "model" if loaded.path.name == "<stdin>" else loaded.path.name
    if form == ".mmd":
        text = drawings[0][1].text
        if len(text) > _DEFAULT_LIMITS["maxTextSize"] or drawings[0][1].links > _DEFAULT_LIMITS["maxEdges"]:
            warnings.append(f"the diagram is over Mermaid's default limits ({_DEFAULT_LIMITS['maxTextSize']} characters, "
                            f"{_DEFAULT_LIMITS['maxEdges']} links), so a tool such as GitHub may refuse to draw it; "
                            "an .html page draws it")
    elif form == ".html":
        text = _page(title, [(model.label, drawing.text) for model, drawing in drawings])
    else:
        try:
            text, data["renderer"], problems = _svg(loaded, models[0], drawings[0][1].text)
        except _CannotDraw as exc:
            return failure("view", str(exc), exc.exit_code, data)
        warnings += problems

    target = ShownPath(args.output or Path(tempfile.mkdtemp(prefix="besser_view_"), f"{Path(title).stem}.html"))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_file(target, text)
    except OSError as exc:
        return failure("view", f"{target.as_posix()} cannot be written: {exc.strerror}", data=data)
    data["output"] = target.as_posix()
    names = ", ".join(model.label for model in models)
    if args.output is None:
        data["opened"] = open_for_user(target.resolve().as_uri(), args)
    report = f"Drew {names} in {target}" + (", opened in the browser" if data["opened"] else "")
    return Result(command="view", warnings=warnings, files=[target.as_posix()], data=data, text=report,
                  text_is_result=args.output is None)


def _drawn_models(loaded: LoadedModels, use: Sequence[str], one: bool) -> tuple[list[LoadedModel], list[str]]:
    """The models to draw (a single one for a format that holds ``one``), and a warning per model left out.

    Raises:
        ModelLoadError: ``use`` names none, none has a diagram, or several could be the one.
    """
    from besser.cli.mermaid import DRAWN_KINDS

    held = ", ".join(model.label for model in loaded.models)
    named = loaded.only(use).models
    drawn = [model for model in named if model.kind in DRAWN_KINDS]
    if not drawn:
        raise ModelLoadError(f"{loaded.path} holds no model to draw (it holds: {held}): a gui model is a set of pages, "
                             "which 'besser info' describes and the editor shows ('besser open')")
    if one and len(use) == 1 and len(drawn) > 1:
        raise ModelLoadError(f"--use {use[0]} names {len(drawn)} models of {loaded.path} "
                             f"({', '.join(m.diagram or m.label for m in drawn)}) and the file takes one: give them "
                             "names of their own, or write an .html page, which draws them all")
    if one and len(drawn) > 1:
        raise ModelLoadError(f"{'--use names' if use else f'{loaded.path} holds'} {len(drawn)} models to draw "
                             f"({', '.join(m.label for m in drawn)}) "
                             "and the file takes one: name it with --use NAME, or write an .html page, which draws "
                             "them all")
    return drawn, [f"{model.label} was left out: there is no diagram for a {model.kind} model"
                   for model in named if model not in drawn]


def _page(title: str, diagrams: Sequence[tuple[str, str]]) -> str:
    """A page that draws each ``(heading, Mermaid text)``; without Mermaid (no network) it shows the text."""
    sections = "\n".join(f"<section>\n<h2>{html.escape(heading)}</h2>\n<pre>{html.escape(text)}</pre>\n</section>"
                         for heading, text in diagrams)
    return _PAGE.format(title=html.escape(title), sections=sections, url=MERMAID_URL, integrity=MERMAID_INTEGRITY,
                        config=json.dumps({"startOnLoad": False, "securityLevel": "strict", **_RAISED_LIMITS}))


def _svg(loaded: LoadedModels, model: LoadedModel, text: str) -> tuple[str, str, list[str]]:
    """``model`` as SVG, what drew it, and a warning when that is not the server the user named.

    Raises:
        _CannotDraw: Neither the editor's render server nor ``mmdc`` can.
    """
    try:
        return _editor_svg(loaded, model), "editor", []
    except _CannotDraw as exc:
        no_editor = str(exc)
    try:
        svg = _mmdc_svg(text)
    except _CannotDraw as exc:
        raise _CannotDraw(
            f"an .svg image needs the editor's render server or Mermaid's command. Server: {no_editor}. Command: {exc}. "
            "An .html page needs neither: -o FILE.html", exc.exit_code
        ) from exc
    warned = [f"drawn by mmdc, not by the editor's render server: {no_editor}"] if os.environ.get(_EDITOR_SERVER_ENV) \
        else []
    return svg, "mmdc", warned


def _editor_svg(loaded: LoadedModels, model: LoadedModel) -> str:
    """``model`` drawn as in the editor by its render server, the one behind the backend's ``/get-svg``."""
    if model.kind not in _EDITOR_DIAGRAMS:
        raise _CannotDraw(f"it is not used for a {model.kind} model")
    import requests

    try:
        from besser.utilities.web_modeling_editor.backend.services.svg_postprocess import fit_svg_viewbox_to_content
        from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

        server = BackendSettings().wme_node_server_url.rstrip("/")
        diagram = _editor_diagram(loaded, model)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in ("", "besser"):
            raise
        raise _CannotDraw(f"it needs the Python package '{exc.name}', which is not installed") from exc
    except Exception as exc:  # the converters raise what the metamodel's setters raise, and KeyError, TypeError
        raise _CannotDraw(f"the model does not convert to an editor diagram ({type(exc).__name__}: {exc})") from exc
    try:
        response = requests.post(f"{server}/api/svg", json={"model": diagram, "autoLayout": True},
                                 timeout=_EDITOR_TIMEOUT_SECONDS)
        answer = response.json()
        svg, said = answer.get("svg"), answer.get("error", "")
    except requests.ConnectionError as exc:
        raise _CannotDraw(f"none answers at {server} ({_EDITOR_SERVER_ENV} names another)") from exc
    except (requests.RequestException, ValueError, AttributeError) as exc:
        raise _CannotDraw(f"{server} is not one, or failed ({type(exc).__name__})") from exc
    if not svg:
        raise _CannotDraw(f"{server} drew nothing (HTTP {response.status_code}) {said}".rstrip())
    return fit_svg_viewbox_to_content(svg)


def _editor_diagram(loaded: LoadedModels, model: LoadedModel) -> dict[str, Any]:
    """``model`` as the editor's JSON holds it; an object model is converted with the classes of its file."""
    from besser.BUML.metamodel.project import Project
    from besser.utilities.buml_code_builder.project_builder import project_to_code
    from besser.utilities.web_modeling_editor.backend.services.converters import project_to_json

    classes = [other.model for other in loaded.of_kind("domain")] if model.kind == "object" else []
    with stdout_to_stderr(), tempfile.TemporaryDirectory(prefix="besser_view_") as scratch:
        code = Path(scratch, "project.py")
        project_to_code(project=Project(name="view", models=[*classes, model.model]), file_path=str(code))
        project = project_to_json(code.read_text(encoding="utf-8"))
    return project["diagrams"][_EDITOR_DIAGRAMS[model.kind]][0]["model"]


def _mmdc_svg(text: str) -> str:
    """The Mermaid ``text`` drawn by ``mmdc``. It is given fixed file names in a scratch folder: nothing the
    user wrote is on its command line, which on Windows goes through a .cmd file."""
    command = shutil.which("mmdc")
    if command is None:
        raise _CannotDraw("mmdc is not installed (npm install -g @mermaid-js/mermaid-cli)")
    with tempfile.TemporaryDirectory(prefix="besser_view_") as scratch:
        Path(scratch, "in.mmd").write_text(text, encoding="utf-8")
        Path(scratch, "config.json").write_text(json.dumps(_RAISED_LIMITS), encoding="utf-8")
        try:
            # Runs any command; it stops the browser that mmdc started too, after the timeout or Ctrl-C.
            status, said = run_bounded([command, "-i", "in.mmd", "-o", "out.svg", "-c", "config.json"],
                                               Path(scratch), _MMDC_TIMEOUT_SECONDS)
        except OSError as exc:
            raise _CannotDraw(f"mmdc did not run: {exc}", EXIT_FAILED) from exc
        if status is None:
            raise _CannotDraw(f"mmdc was stopped: it ran for over {_MMDC_TIMEOUT_SECONDS} seconds", EXIT_FAILED)
        drawn = Path(scratch, "out.svg")
        if status or not drawn.is_file():
            raise _CannotDraw(f"mmdc failed (exit status {status}): {' '.join(said.split())[:300]}", EXIT_FAILED)
        return drawn.read_text(encoding="utf-8")
