"""The name a generated app shows: the project's, else the model's, never an editor default."""

import re

# The editor's names for a class diagram tab ("Class Diagram", "Class Diagram 2", which is also
# the model's name then) and for a project ("New_Project") that nobody renamed: they name no app.
DEFAULT_NAME_RE = re.compile(r"class diagram(?: \d+)?|new project", re.IGNORECASE)
NEUTRAL_APP_NAME = "Generated app"
# The SQLite file of a model whose name is an editor default.
NEUTRAL_DATABASE_NAME = "app"


def readable_name(name) -> str:
    """``name`` with underscores as spaces and runs of whitespace collapsed."""
    return " ".join(str(name or "").replace("_", " ").split())


def is_default_name(name) -> bool:
    """Whether ``name`` is one of the editor's default names."""
    return bool(DEFAULT_NAME_RE.fullmatch(readable_name(name)))


def resolve_app_name(project_name, model_name) -> tuple[str, str]:
    """The app's name as its users read it and where it came from: ``project``, ``model`` or ``default``."""
    for candidate, source in ((project_name, "project"), (model_name, "model")):
        name = readable_name(candidate)
        if name and not is_default_name(name):
            return name, source
    return NEUTRAL_APP_NAME, "default"


def database_name(model_name) -> str:
    """The SQLite file name (without ``.db``) for a model: its name, unless that is an editor default."""
    return NEUTRAL_DATABASE_NAME if not model_name or is_default_name(model_name) else model_name
