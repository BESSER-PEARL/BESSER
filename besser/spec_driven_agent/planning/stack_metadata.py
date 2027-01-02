"""What the routed stack changes in the prompts.

The routing answer names a stack no BESSER generator builds (``unsupported_stack``).
From that name come the idiom block of the system prompt and the frontend framework
the prompts name. The rival frameworks of a generated Python scaffold are here too.
"""

from __future__ import annotations

import re


# Rust and its web crates. Bare "cargo" and "rocket" are left out: they are
# far more often the domain ("a cargo tracking company", "a model rocket club")
# than the build tool or the framework.
_RUST_KEYWORDS: tuple[str, ...] = ("rust", "axum", "actix", "tokio", "serde", "cargo.toml", "rocket.rs")
# A routing answer that is the bare name alone ("Rocket", "cargo", "Rocket framework")
# names Rust; in a longer stack name ("Python rocket simulator") the words are the domain.
_ROUTED_RUST_NAME_RE = re.compile(r"(?:rocket|cargo)(?: framework)?")


def _routed_name_is_rust(routed_stack: str) -> bool:
    return bool(_ROUTED_RUST_NAME_RE.fullmatch(" ".join(routed_stack.lower().split())))


def _contains_word(text: str, needle: str) -> bool:
    r"""Case-insensitive match, bounded only at the ends that are word chars.

    A boundary belongs where the needle's own edge is alphanumeric -- that is
    what stops ``rust`` matching ``trustworthy``. Anchoring an edge that is
    punctuation does the opposite: ``\b`` before the ``.`` of ``.net`` requires
    the PRECEDING character to be a word character, so ``\b\.net\b`` matches
    only inside ``asp.net`` and never in "Build a .NET 8 API".
    """
    lowered = text.lower()
    needle = needle.lower()
    if not needle:
        return False
    prefix = r"\b" if needle[0].isalnum() else ""
    suffix = r"\b" if needle[-1].isalnum() else ""
    return bool(re.search(prefix + re.escape(needle) + suffix, lowered))


# ---------------------------------------------------------------------------
# Idiomatic-conventions prompt injection
# ---------------------------------------------------------------------------
#
# Without stack-specific guidance the LLM defaults to what is most common in
# its training data rather than what an experienced dev on that stack would
# write: `Int` instead of `Long` ids in Spring Boot entities, money stored as
# `float`, axum handlers that `unwrap()` instead of returning `Result`,
# entities reused as request bodies instead of dedicated DTOs.
#
# This section adds a SHORT, targeted "idiomatic conventions" block to the
# system prompt when the routing answer names a stack no generator builds
# (``unsupported_stack``). It's guidance, not a spec: a handful of bullets,
# not a style guide -- long enough to redirect the model's defaults, short
# enough not to drown out the Rules above it. A run on a generated scaffold
# gets none: the scaffold's code is the convention to follow.

_IDIOM_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Spring Boot conventions apply whether the request says Java or Kotlin.
    ("spring_boot", ("spring boot", "springboot", "spring-boot")),
    # Rust web frameworks bundle together -- axum-specific bullets are a
    # minority of the block; the Result/Option guidance applies just as
    # well to actix/rocket handlers.
    ("rust_axum", _RUST_KEYWORDS),
    ("python_web", ("flask", "fastapi", "fast api")),
)

# Stacks without a dedicated idiom block above, but common enough as routed
# stacks to warrant the generic fallback rather than silence.
_GENERIC_IDIOM_KEYWORDS: tuple[str, ...] = (
    "next.js", "nextjs", "next js", "express", "nestjs", "django",
    "laravel", "rails", "golang", "angular", "vue", "svelte", "nuxt",
    "asp.net", "dotnet", ".net", "csharp", "c#", "php", "ruby",
)


_IDIOM_BLOCKS: dict[str, str] = {
    "spring_boot": (
        "- Entity IDs are `Long` (boxed), never `Int`/`int` — matches "
        "JPA/Hibernate `@GeneratedValue` and avoids overflow on "
        "auto-increment PKs.\n"
        "- Signal errors with `ResponseStatusException` (or a "
        "`@ControllerAdvice` handler for a custom exception) — never let "
        "an unchecked exception fall through to a bare 500.\n"
        "- Keep the layers separate: `@RestController` → `@Service` → "
        "`@Repository`. No business logic in controllers, no `@Entity` "
        "returned directly from an endpoint.\n"
        "- Dedicated request/response DTOs (records or classes) at the "
        "controller boundary — never the `@Entity` itself. Validate DTOs "
        "with `jakarta.validation` annotations (`@NotNull`, `@Size`, …).\n"
        "- RESTful resource naming: plural nouns, nested paths for owned "
        "relationships (`/orders/{id}/items`), correct verb-to-status-code "
        "mapping (`POST` → 201, `DELETE` → 204)."
    ),
    "python_web": (
        "- Money/currency fields are `Decimal`, never `float` — floats "
        "silently corrupt totals.\n"
        "- Separate request schema, response schema, and ORM/DB model — "
        "don't reuse the SQLAlchemy (or Django) model as the request "
        "body.\n"
        "- `snake_case` for functions, variables, and JSON field names; "
        "`PascalCase` reserved for classes.\n"
        "- Raise `HTTPException` (FastAPI) or a registered error handler "
        "(Flask) with the correct status code — don't let a bare "
        "exception 500 or return 200 with an error payload.\n"
        "- RESTful resource naming: plural nouns (`/orders`, "
        "`/orders/{id}`), and type-hint every function signature."
    ),
    "rust_axum": (
        "- Update-DTO fields are `Option<T>` so \"not provided\" and "
        "\"set to null/default\" stay distinguishable on a PATCH.\n"
        "- Handlers return `Result<T, AppError>` with `AppError` "
        "implementing `IntoResponse` — no `unwrap()`/`expect()` on "
        "request-derived data.\n"
        "- Separate `#[derive(Deserialize)]` request structs and "
        "`#[derive(Serialize)]` response structs from the internal "
        "domain struct.\n"
        "- `snake_case` for fields/functions, `PascalCase` for "
        "structs/enums (rustfmt defaults, not optional style).\n"
        "- Map `AppError` variants to real HTTP status codes — avoid a "
        "single catch-all 500."
    ),
    "generic": (
        "- Separate request/response DTOs from the persistence/domain "
        "model — never expose the ORM entity directly through the API.\n"
        "- RESTful resource naming: plural nouns, nested paths for owned "
        "relationships, correct HTTP verb-to-status-code mapping.\n"
        "- Use the target language's idiomatic casing consistently "
        "(`snake_case`, `camelCase`, or `PascalCase` — whichever that "
        "language/framework expects) rather than mixing conventions.\n"
        "- Centralised error handling with real status codes — no bare "
        "500s or silently swallowed exceptions.\n"
        "- Validate input at the DTO/schema boundary, not with scattered "
        "manual `if` checks deeper in the code."
    ),
}

_IDIOM_STACK_LABEL: dict[str, str] = {
    "spring_boot": "Spring Boot",
    "python_web": "Flask / FastAPI (Python)",
    "rust_axum": "Rust (axum)",
    "generic": "this stack",
}


def _named_idioms(text: str) -> list[tuple[str, str]]:
    """``(idiom id, keyword)`` for every stack keyword in ``text``, in priority order."""
    if not text or not text.strip():
        return []
    named = [(idiom_id, needle) for idiom_id, needles in _IDIOM_KEYWORDS
             for needle in needles if _contains_word(text, needle)]
    named += [("generic", needle) for needle in _GENERIC_IDIOM_KEYWORDS if _contains_word(text, needle)]
    return named


def detect_idiom_stack(routed_stack: str | None) -> str | None:
    """Identify which idiom block (if any) applies to the routed stack.

    Returns one of ``"spring_boot"``, ``"python_web"``, ``"rust_axum"``,
    ``"generic"``, or ``None``.

    ``routed_stack`` is the routing answer's ``unsupported_stack``: "" for a
    stack BESSER generates and ``None`` without a routing answer give no block.
    The request's own words never pick one.
    """
    if not routed_stack or not routed_stack.strip():
        return None
    if _routed_name_is_rust(routed_stack):
        return "rust_axum"
    named = _named_idioms(routed_stack)
    return named[0][0] if named else None


# Frontend frameworks a routed stack may name, by display name; a meta-framework
# before the library it builds on.
_FRONTEND_FRAMEWORK_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Next.js", ("next.js", "nextjs", "next js")), ("Nuxt", ("nuxt",)), ("SvelteKit", ("sveltekit",)),
    ("Svelte", ("svelte",)), ("Vue", ("vue", "vuejs")), ("AngularJS", ("angularjs", "angular.js")),
    ("Angular", ("angular",)), ("Remix", ("remix",)), ("SolidJS", ("solidjs", "solid.js", "solid js")),
    ("Ember", ("ember", "emberjs")), ("Blazor", ("blazor",)),
    ("React", ("react", "reactjs", "react.js")),
)
# A version written against the name ("Vue3", "Angular17") is split off before matching.
_VERSION_SUFFIX_RE = re.compile(r"(?<=[a-z])(?=\d)", re.IGNORECASE)


def routed_frontend_framework(routed_stack: str | None) -> str:
    """The frontend framework the routed stack names, or ""."""
    stack = _VERSION_SUFFIX_RE.sub(" ", (routed_stack or "").strip())
    return next((name for name, needles in _FRONTEND_FRAMEWORK_KEYWORDS
                 if any(_contains_word(stack, needle) for needle in needles)), "")


def idiom_guidance_section(routed_stack: str | None) -> str:
    """Render the "idiomatic conventions" prompt block for the routed stack.

    ``routed_stack`` as in :func:`detect_idiom_stack`.

    Returns ``""`` when no target stack is recognised — callers should
    not emit an empty heading in that case. Ends with a blank line (two
    trailing newlines) when non-empty so it composes cleanly between two
    ``##`` sections in the caller's prompt template; returns "" (no
    newlines at all) when nothing was detected so it's a true no-op.
    """
    idiom_id = detect_idiom_stack(routed_stack)
    if idiom_id is None:
        return ""

    label = _IDIOM_STACK_LABEL.get(idiom_id, idiom_id)
    bullets = _IDIOM_BLOCKS[idiom_id]
    return (
        f"## Idiomatic conventions for {label}\n\n"
        "An experienced developer on this stack would expect:\n\n"
        f"{bullets}\n\n"
    )


# Python web frameworks that cannot coexist in one app, keyed by the family the
# Phase 1 scaffold committed to.
_PYTHON_WEB_RIVALS: dict[str, tuple[str, ...]] = {
    "fastapi": ("flask", "django"),
    "django": ("flask", "fastapi"),
}


# The stack of each family's scaffold: its name in the prompts, and its backend and its frontend as a
# routing answer may word them.
_FAMILY_STACKS: dict[str, tuple[str, str, str]] = {
    "fastapi": ("FastAPI + React", r"fast ?api", r"react(?:\.?js)?"),
    "django": ("Django", r"django(?: rest framework)?|drf", r"django templates?"),
}
_STACK_FILLER = r"python|backend|frontend|web|app|and|with|[\s\d.,+/&()-]"
# Languages and frameworks that take the place of a scaffold's backend.
_BACKEND_KEYWORDS: tuple[str, ...] = (
    "django", "flask", "fastapi", "fast api", "spring", "java", "kotlin", "express", "nestjs", "node", "node.js",
    "laravel", "php", "rails", "ruby", "golang", "go", "asp.net", "dotnet", ".net", "csharp", "c#", *_RUST_KEYWORDS)


def scaffold_stack(family: str | None) -> str:
    """What the scaffold of ``family`` is built with, or ""."""
    return _FAMILY_STACKS[family][0] if family else ""


def is_scaffold_stack(family: str | None, stack: str) -> bool:
    """``stack`` names nothing but what the scaffold of ``family`` is built with."""
    if not family:
        return False
    _name, backend, frontend = _FAMILY_STACKS[family]
    return bool(re.fullmatch(rf"(?:{frontend}|{backend}|{_STACK_FILLER})+", stack.lower()))


def replaces_scaffold(family: str | None, stack: str) -> bool:
    """An app rebuilt in ``stack`` no longer has the backend the scaffold of ``family`` gave it."""
    return bool(family and not re.search(_FAMILY_STACKS[family][1], stack.lower())
                and any(_contains_word(stack, needle) for needle in _BACKEND_KEYWORDS))


def effective_rivals(family: str | None, instructions: str) -> tuple[str, ...]:
    r"""Rival frameworks that would be a SWITCH, excluding any the user asked for.

    The framework-switch guard stops a model rewriting the scaffold into an
    unbootable hybrid (e.g. FastAPI into Flask). Comparing imports against the
    scaffold alone would also block a user who asked for Flask but got a
    FastAPI scaffold (the selector maps "backend"/"API"/"REST" to FastAPI).
    The gap sanitizer, Phase 3 validation and the per-write lint share this
    rule so they cannot drift apart. Naming the rival is enough: "do not use
    Flask" also suppresses the blocker, which is the safe direction.
    """
    rivals = _PYTHON_WEB_RIVALS.get(family or "")
    if not rivals:
        return ()
    asked = (instructions or "").lower()
    return tuple(r for r in rivals if r not in asked)
