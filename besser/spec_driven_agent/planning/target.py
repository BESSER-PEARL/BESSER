"""What a run builds: decided by the Phase 1 selector's LLM call.

Users name what they want ("a mobile app", "a Windows 11 app", "a CLI"),
not a framework. Every web-specific gate (the React CRUD rule, the
frontend checklist task, the missing-frontend blocker, the HTTP-write
contract) applies only to a ``web_app`` target. ``None`` means the decision
failed; callers then keep the pre-target behaviour. A modify run asks the same call whether the
request changes the existing app's target (``pipeline/modify_run.py``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

WEB_APP = "web_app"
BACKEND = "backend"
OTHER = "other"
TARGET_KINDS = (WEB_APP, BACKEND, OTHER)

# Shared by the forced selector tool and the recipe, so both carry one shape.
TARGET_TOOL_PROPERTIES = {
    "target_kind": {"type": "string", "enum": list(TARGET_KINDS)},
    "target_description": {
        "type": "string",
        "description": "What will be built, in a few words, e.g. 'native Android/iOS app'.",
    },
    "has_user_interface": {"type": "boolean"},
}

TARGET_RULES = """\
TARGET — decide WHAT the user wants built, from their words:
- web_app: anything used in a browser: web app, website, dashboard, portal, PWA,
  a "mobile-friendly" or "responsive" web app. Also a bare "app" or "application"
  with no platform named (the default).
- backend: API-only / headless: a REST API, a backend, a server, also "an API
  for my mobile app", in any language (a REST API in Go or Kotlin is a backend).
- other: anything that is not a web app or a backend: a native mobile app
  (Android / iOS / "mobile app"), a desktop app (Windows / macOS / Linux,
  "local", Electron, Tauri, WPF), a CLI, a game, a browser or IDE extension,
  embedded / Arduino code, a bot, a library, plain classes.
Platform words that are not the target do not count: "deploy on a Windows
server", "cancellation windows", "native speakers".
An app that USES an API is that app: "a mobile app that syncs through a REST
API" is other, not backend.
An architecture pattern (MVC, MVVM, layered, hexagonal) says how to structure
the app, not where it runs: "a library system following the MVC pattern" is a
web_app unless a platform is named.
target_description names the product in a few words ("native Android/iOS app",
"Windows 11 desktop app", "Python CLI"), with the framework only if the user named one.
has_user_interface: true when people use the result through screens (web, mobile,
desktop, game), false for APIs, CLIs, libraries and classes."""

# A stack no generator builds means "write it from scratch", whatever the
# answer's generator field says; without one, a Python web app or backend
# always gets a generator (the keyword fallback fills a NONE).
STACK_TOOL_PROPERTIES = {
    "unsupported_stack": {
        "type": "string",
        "description": ("The language or framework the user asks the software to be built with, "
                        "when no BESSER generator produces it, e.g. 'Rust + Axum', 'Flutter', "
                        "'Next.js', 'Spring Boot'; '' when the user names none or names one BESSER "
                        "generates."),
    },
}

STACK_RULES = """unsupported_stack: a language or framework the user asks the software to be built with
that BESSER does not generate. BESSER generates Python (FastAPI, Django, SQLAlchemy,
Pydantic, plain classes), Java classes, SQL, React frontends on a FastAPI backend,
Supabase, Qiskit, PyTorch, TensorFlow, BESSER agents (BAF) and BPMN: naming one of
those is ''. Words of the domain are not stacks, even when they spell one: "an express
checkout", "a Java coffee shop", "rust-proof paint", "Go-karts", "the key of F#"."""


# The patterns that leave the generator choice to the answer; any other value names none.
ARCHITECTURE_PATTERNS = ("mvc", "mvvm", "layered", "hexagonal", "microservices")

# Asked only on a create run, which picks a generator.
CREATE_TOOL_PROPERTIES = {
    "architecture": {
        "type": "string",
        "enum": ["none", *ARCHITECTURE_PATTERNS],
        "description": "The architecture pattern the user asks for by name, else none. REST and client-server are none.",
    },
}

# Asked only on a modify run, which changes an app that already exists.
MODIFY_TOOL_PROPERTIES = {
    "changes_target": {"type": "boolean"},
    "is_failure_report": {"type": "boolean"},
    "reported_entity": {"type": "string"},
}
# There the stack is also what tells a rewrite into BESSER's own stack from a feature.
MODIFY_STACK_PROPERTIES = {
    "unsupported_stack": {
        "type": "string",
        "description": (STACK_TOOL_PROPERTIES["unsupported_stack"]["description"]
                        + " When the request rebuilds the existing app in another stack: that stack, "
                          "also one BESSER generates, e.g. 'Django'."),
    },
}

MODIFY_RULES = """\
EXISTING APP: this request changes an app that already exists (described below).
- changes_target: true only when the request asks to turn the WHOLE app into another
  kind of software ("turn it into a mobile app", "drop the UI, I only want the API",
  "make it a CLI") or to rebuild it in another stack ("rewrite it in Vue"). Giving an
  API-only backend a web UI is one too: it becomes a web_app. Everything else is false:
  new features, endpoints, status codes, error handling, logging, fixes, and naming the
  same target in other words.
- unsupported_stack here: when the request rebuilds the app in another stack than the
  one it has, name the new one, also when BESSER generates it ("rewrite it in Django":
  "Django"; "move it to React and FastAPI": "React + FastAPI").
- target_kind / target_description: the whole app after this request. Unless
  changes_target is true, answer the existing app's kind and description, even when
  the request is about one part of it (the API, a screen, the database).
- is_failure_report: true only when the newest user message reports something the
  existing app does wrong today, as the user saw it: an error or crash they got, a
  wrong value on screen, a page or button that does not do what it should ("I get a
  500 when I save", "the price shows NaN", "after saving, the new loan is not listed").
  False for a rule about how the app should behave, even worded in the present tense or
  naming errors and status codes ("the orders API returns 401 for anonymous users",
  "convert ValueError into a 422"), for layout wording ("pin the footer to the
  bottom"), and for general instructions ("make sure the app has no bugs").
- reported_entity: for a failure report, the model class it is about (one of the
  model classes below), else a short noun for the feature; '' otherwise."""


def json_object_in(text: str) -> dict | None:
    """The JSON object that ``text`` holds, whatever is around it; ``None`` without one."""
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def answer_text(value) -> str:
    """A free-text field of a model's answer, or ``""`` when it names nothing: some models
    send an empty value as ``'""'``, ``"-"`` or ``"null"``, and quote a real one."""
    text = str(value or "").strip("\"'` \t\r\n")
    if text.lower() in ("null", "none", "n/a") or not any(char.isalnum() for char in text):
        return ""
    return text[:120]


# Caps the judge prompt on a large model; the classes past it stay unlisted.
_MAX_ENTITY_REQUIREMENTS = 20


@dataclass(frozen=True)
class Target:
    kind: str
    description: str
    has_user_interface: bool

    @property
    def is_web_app(self) -> bool:
        return self.kind == WEB_APP

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload) -> Target | None:
        """Parse a selector tool payload or a recipe entry; ``None`` when unusable."""
        if not isinstance(payload, dict):
            return None
        kind = payload.get("kind", payload.get("target_kind"))
        if kind not in TARGET_KINDS:
            return None
        description = answer_text(payload.get("description", payload.get("target_description")))
        has_ui = payload.get("has_user_interface")
        if not isinstance(has_ui, bool):
            has_ui = kind == WEB_APP
        return cls(kind=kind, description=description, has_user_interface=has_ui)


def gains_first_ui(previous: Target | None, target: Target | None) -> bool:
    """A modify run gives software without screens a web app's ones."""
    return (previous is not None and not previous.has_user_interface
            and target is not None and target.is_web_app)


ENTITY_CRUD_KIND = "entity_crud"


def entity_requirements(target: Target | None, domain_model) -> list[dict]:
    """Create/view/edit/delete per entity, for a non-web app used through screens.

    A web app's entities are measured by the acceptance matrix (routes and
    pages). A native app has no such parser, so the requirements judge reads
    the code instead. Like the matrix, the result is reported, never a
    blocker: an app may leave reference data or a single user without screens.
    """
    if target is None or target.kind != OTHER or not target.has_user_interface or domain_model is None:
        return []
    names = sorted(c.name for c in domain_model.get_classes() if not c.is_abstract)
    where = target.description or "app"
    return [
        {"kind": ENTITY_CRUD_KIND,
         "text": f"Users can create, view, edit and delete {name} records from the {where}'s screens."}
        for name in names[:_MAX_ENTITY_REQUIREMENTS]
    ]


@dataclass(frozen=True)
class Routing:
    """One answer of the forced ``choose_generator`` call."""

    target: Target | None
    generator: str  # a generator name, "NONE", or "" when the answer has none
    unsupported_stack: str = ""
    architecture: str = ""
    changes_target: bool = False
    is_failure_report: bool = False
    reported_entity: str = ""

    @classmethod
    def from_payload(cls, payload) -> Routing:
        payload = payload if isinstance(payload, dict) else {}

        pattern = answer_text(payload.get("architecture")).lower()

        def _flag(key: str) -> bool:
            # Some providers send a forced tool's boolean as a string.
            return str(payload.get(key)).lower() == "true"

        return cls(
            target=Target.from_payload(payload),
            generator=str(payload.get("generator") or "").strip("\"'` \t\r\n")[:120],
            unsupported_stack=answer_text(payload.get("unsupported_stack")),
            architecture=pattern if pattern in ARCHITECTURE_PATTERNS else "",
            changes_target=_flag("changes_target"),
            is_failure_report=_flag("is_failure_report"),
            reported_entity=answer_text(payload.get("reported_entity")),
        )

    @classmethod
    def from_text(cls, text: str) -> Routing | None:
        """The answer as a JSON object in prose (a gateway without forced tools), or ``None``."""
        payload = json_object_in(text)
        return cls.from_payload(payload) if payload else None
