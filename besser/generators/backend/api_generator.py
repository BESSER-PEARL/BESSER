"""Renders the modular FastAPI layer (``main_api.py`` + ``database.py`` + ``database_update.py`` +
``bal_stdlib.py`` + one ``routers/<class>.py`` per resource) for the
:class:`~besser.generators.backend.backend_generator.BackendGenerator`.

This used to be a single ~1,600-line ``main_api.py`` produced by
``RESTAPIGenerator`` (backend=True mode). That monolith is now split into a
slim ``main_api.py`` (app setup + router includes, still importable as
``main_api:app`` for uvicorn/Docker/deployment tooling that expects that
filename) plus one router module per B-UML class.

The split is structural, but a few deliberate behavior fixes ride along
(each also noted where it is implemented):

- ``/search/`` endpoints now actually expose their filter parameters (the
  old type check never matched converter-produced attributes) and cover
  inherited attributes; a class hierarchy with no searchable attribute gets
  no ``/search/`` route at all.
- Path parameters and FK payload fields use the declared type of the
  target's primary key instead of a hardcoded ``int``.
- A modeled method without an implementation returns ``501`` instead of a
  fake ``{"result": null}`` success, and an ``HTTPException`` raised inside
  a method body keeps its status instead of being swallowed into a 500.
- A surrogate ``id`` (named ``id`` but not declared ``is_id``) is
  server-owned: excluded from create/update payload reads. The primary key
  — whatever its name — is immutable through PUT.
- ``/health`` actually executes ``SELECT 1`` instead of hardcoding
  ``"connected"``.

Everything else — the association-class link contract, OCL enforcement,
real-PK routing, method-code normalization and the error-response shape
(``detail`` carries the endpoint's actual message) — is unchanged from the
monolith, just relocated.
"""

import ast
import difflib
import inspect
import logging
import os
import posixpath
import re
from functools import partial
from typing import Callable, Collection, Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

from jinja2 import Environment
from besser.utilities.generation_trace import trace_source, traced_environment

from besser.BUML.metamodel.structural import UNLIMITED_MAX_MULTIPLICITY, AssociationClass, Class, DomainModel
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators.default_literals import register_default_literals
from besser.generators.action_language.RESTGenerator import bal_to_rest
from besser.generators.backend.list_queries import list_queries, without_list_queries
from besser.generators.backend.nn_methods import collect_nn_modules, nn_method_code
from besser.generators.backend.ocl_invariants import collect_computed, collect_invariants, needs_more_helpers
from besser.generators.python_names import (
    discriminator_name, free_name, generated_names, is_reserved_word, join_table_names, parameter_variables, python_safe_model,
    register_table_names, router_modules, with_own_members_in_links,
)
from besser.generators.regeneration import EarlierOutput, text_on_disk
from besser.generators.sql_alchemy.sql_alchemy_generator import orm_attribute_names
from besser.generators.structural_utils import (
    create_schema_accepts_end,
    end_key,
    get_deferred_fk_associations,
    get_demanded_ends,
    get_foreign_keys,
    get_pk_py_types,
    is_many_valued,
    key_attribute,
    NAME_WORDS_PATTERN,
    PASSWORD_TRAILING_WORDS,
    PASSWORD_WORD_PATTERN,
    is_password_field,
    is_password_name,
    is_secret_attribute,
    is_server_owned_attribute,
    is_shadowed_by_association_end,
    is_tableless,
    normalize_method_code,
    path_parameters,
)
from besser.generators.template_names import TemplateNames
from besser.utilities.app_name import resolve_app_name
from besser.utilities.unused_imports import defined_names, without_unused
from besser.utilities.utils import sort_by_timestamp

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

# Defaults for the FastAPI app metadata; overridable through BackendGenerator.
DEFAULT_API_DESCRIPTION = (
    "Auto-generated REST API with full CRUD operations, relationship management, and advanced features"
)
DEFAULT_API_VERSION = "1.0.0"
#: Written with the option ``accounts``: sign-in, sessions and the two roles.
ACCOUNTS_FILE = "accounts.py"
#: Its tables, beside those of the model, and what it needs installed.
ACCOUNTS_TABLES = ("besser_account", "besser_session", "besser_invitation")
ACCOUNTS_REQUIREMENTS = ("argon2-cffi>=23.1.0", "limits>=3.13")
#: Written beside it when people can also sign in with a provider: the OpenID sign-in.
PROVIDERS_FILE = "sign_in_providers.py"
PROVIDERS_TABLES = ("besser_email", "besser_identity", "besser_sign_in", "besser_removed")
PROVIDERS_REQUIREMENTS = ("pyjwt[crypto]>=2.9", "httpx>=0.27.0")
PROVIDER_LABELS = {"google": "Google", "microsoft": "Microsoft"}
#: What each needs in the environment: the client id, the secret, and any other.
PROVIDER_VARIABLES = {
    "google": ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
    "microsoft": ("MICROSOFT_CLIENT_ID", "MICROSOFT_CLIENT_SECRET", "MICROSOFT_TENANT"),
}


def provider_variables(providers) -> "list[str]":
    """Every environment variable of a backend's sign-in with these providers (``sign_in_providers.py``)."""
    return ["APP_URL", "API_URL", "SIGN_IN_DOMAINS",
            *(name for provider in providers for name in PROVIDER_VARIABLES[provider])] if providers else []


def provider_texts(providers) -> dict:
    """What a README's text on signing in with these providers (``providers_setup.md.j2``) is written with."""
    labels = [PROVIDER_LABELS[provider] for provider in providers]
    return {"providers": labels, "labels": " or ".join(labels), "variables": provider_variables(providers)}

# Endpoint-name suffixes/prefixes that identify a function as belonging to a
# given class's router. Used by ``cross_router_calls`` to detect when a
# BAL/CODE method body (rendered to Python source before we ever see it)
# calls another class's endpoint function directly, so we can emit a local
# import for it instead of relying on a module-level import (which could
# deadlock on circular router imports when two classes reference each
# other).
_SIMPLE_FUNC_TEMPLATES = (
    "create_{c}",
    "bulk_create_{c}",
    "update_{c}",
    "delete_{c}",
    "bulk_delete_{c}",
    "get_{c}",
    "get_all_{c}",
    "get_count_{c}",
    "get_paginated_{c}",
    "search_{c}",
    "{c}_",  # class-level method endpoints are named "<class>_<method>"
)


def clean_method_name(name):
    """Extract just the method name without parameters."""
    if '(' in str(name):
        return str(name).split('(')[0].strip()
    return str(name).strip()


def method_route_code(model: DomainModel, cls, method, nn_modules) -> str:
    """The Python body a method's route runs (normalized), or ``""`` when the method has none.

    A body without a ``self`` parameter makes the route class-level (``/<class>/methods/<name>/``);
    every other method, including one with no body, is routed per instance.
    """
    kind = method.implementation_type.name
    if kind == "BAL":
        code = bal_to_rest(parse_bal(model, cls, method.code), cls.name)
    elif kind == "CODE":
        code = method.code
    elif kind == "NEURAL_NETWORK":
        code = nn_method_code(method, nn_modules)
    else:
        code = ""
    return normalize_method_code(code, method.name)


def is_class_level(code: str) -> bool:
    """Whether a method runs on its class, not on one record: only when its code has no ``self`` parameter.
    A method without code is an instance method."""
    return bool(code) and re.search(r"\(\s*self", code) is None


def sent_parameters(method) -> list:
    """The parameters a client sends to the method's route: all but the ``database`` of a class-level method,
    which its code declares to get the database session."""
    injected = {"database"} if method.implementation_type.name == "CODE" and is_class_level(method.code) else ()
    return [parameter for parameter in method.parameters if parameter.name not in injected]


def filter_variables(filters: list, used: Iterable[str]) -> Dict[str, str]:
    """The argument of a route for each of its ``filters`` (see ``lists`` in ``router.py.j2``), by the name the client
    uses: the filter's own name unless the route has it in ``used``. An attribute comes before the range of another."""
    taken, variables = set(used), {}
    for name, shown, *_ in sorted(filters, key=lambda entry: entry[4] in (">=", "<=", "refused")):
        if name not in taken:
            variables[shown] = name
            taken.add(name)
    for name, shown, *_ in filters:
        if shown not in variables:
            variable = f"{name}_filter"
            variables[shown] = free_name(variable, taken) if variable in taken else variable
            taken.add(variables[shown])
    return variables


def nearest_function(name, class_names):
    """The function that the app runs by its name, ``check_X``, ``before_delete_X`` or ``after_change_X`` for a class
    X, that ``name`` is or nearly is; None when it is like none of them."""
    names = {f"{kind}_{cls}" for kind in ("check", "before_delete", "after_change") for cls in class_names}
    if name in names:
        return name
    plain = {known.replace("_", "").lower(): known for known in sorted(names)}
    return next((plain[near] for near in difflib.get_close_matches(name.replace("_", "").lower(), plain, 1, 0.8)), None)


def listener_names(source):
    """The functions that ``source`` gives to SQLAlchemy's ``listens_for`` or ``listen``: SQLAlchemy runs them."""
    def called(node):
        function = getattr(node, "func", None)
        return getattr(function, "attr", getattr(function, "id", None))

    found = set()
    for node in ast.walk(ast.parse(source or "")):
        if any(called(decorator) == "listens_for" for decorator in getattr(node, "decorator_list", ())):
            found.add(node.name)
        elif called(node) == "listen":
            found.update(given.id for given in node.args if isinstance(given, ast.Name))
    return found


class _Bound(NamedTuple):
    """What a name of a module stands for, as far as its source says."""

    file: str
    line: int
    #: The function; None when only running the module would tell.
    value: Optional[ast.AST] = None
    #: SQLAlchemy or FastAPI runs it.
    is_given_away: bool = False


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_ROUTES = {"get", "post", "put", "patch", "delete", "head", "options", "api_route", "websocket", "middleware",
           "exception_handler", "on_event"}


def _statements(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """``nodes`` and what is in them, in an ``if`` or a ``try`` too, but not what is inside a function or a class."""
    for node in nodes:
        yield node
        if not isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.expr)):
            yield from _statements(ast.iter_child_nodes(node))


def _module_names(read: Callable[[str], Optional[str]], file: str = "extensions.py",
                  seen: FrozenSet[str] = frozenset()) -> Dict[str, _Bound]:
    """The functions, and what may be one, that the module ``file`` of an app has once imported, by name: its own, assigned
    and imported ones. ``read`` gives the text of a file of the app; nothing is run."""
    source = None if file in seen else read(file)
    try:
        nodes, listeners = ast.parse(source or "").body, listener_names(source)
    except SyntaxError:  # the app says it
        return {}
    found: Dict[str, _Bound] = {}
    for node in _statements(nodes):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_route = any(getattr(getattr(decorator, "func", None), "attr", None) in _ROUTES
                           for decorator in node.decorator_list)
            found[node.name] = _Bound(file, node.lineno, node, is_route)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if value is None or isinstance(value, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict)):
                continue
            bound = found.get(value.id) if isinstance(value, ast.Name) else None
            bound = bound or _Bound(file, 0, value if isinstance(value, ast.Lambda) else None)
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    found[target.id] = bound._replace(file=file, line=node.lineno)
        elif isinstance(node, ast.ImportFrom):
            folder = posixpath.join(file, *[".."] * node.level) if node.level else ""
            module = posixpath.normpath(posixpath.join(folder, *(node.module or "").split(".")))
            names = next((names for name in (f"{module}.py", f"{module}/__init__.py")
                          if (names := _module_names(read, name, seen | {file}))), {})
            for alias in node.names:
                if alias.name == "*":
                    found.update(names)
                else:
                    found[alias.asname or alias.name] = names.get(alias.name, _Bound(file, 0))._replace(
                        file=file, line=alias.lineno)
    return {name: bound._replace(is_given_away=True) if name in listeners else bound for name, bound in found.items()}


def _takes_record_and_session(function: ast.AST, kind: str = "") -> bool:
    """Whether the app can call ``function`` as ``function(record, db)``, or a check as ``check_X(x, db, before)``."""
    names = [arg.arg for arg in function.args.posonlyargs + function.args.args]
    given, most = len(names), 3 if kind == "check" and len(names) > 2 and _SESSION_NAME.search(names[1]) else 2
    return (not isinstance(function, ast.AsyncFunctionDef) and given - len(function.args.defaults) <= most
            and (given >= 2 or function.args.vararg is not None) and None not in function.args.kw_defaults)


def _has_record_functions(read: Callable[[str], Optional[str]], class_names: List[str]) -> bool:
    """Whether the extensions.py of the app has a function that the app runs by its name. One whose name
    nearly fits is logged, and counts: the app says it too when it starts."""
    try:
        own = ast.parse(read("extensions.py") or "").body
    except SyntaxError as error:
        logger.warning("extensions.py is not read, so none of its functions runs by its name: %s", error)
        return False
    found, nearly = False, set()
    own = {node.name for node in own if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list}
    for name, bound in _module_names(read).items():
        rule = _RULE_NAME.fullmatch(name)
        if bound.is_given_away:
            continue
        if rule and rule[2] in class_names:
            found = True
        elif (name in own and (near := nearest_function(name, class_names))
              and _takes_record_and_session(bound.value, _RULE_NAME.fullmatch(near)[1])):
            logger.warning("extensions.py: %s is not run by its name. Is it meant to be %s?", name, near)
            nearly.add(name)
    for file, _, name in _rules_without_class(read, class_names):
        if name not in nearly:
            logger.warning("%s: %s is not run, as the model has no class %s", file, name, _RULE_NAME.fullmatch(name)[2])
    for file, _, name, works in _rules_with_other_parameters(read, class_names):
        logger.warning("%s: %s is not run by its name: write it as def %s%s", file, name, name, works)
    return found or bool(nearly)


_RULE_NAME = re.compile(r"(check|before_delete|after_change)_(\w+)")
_SESSION_NAME = re.compile("db|session|^_")


def _rules_without_class(read: Callable[[str], Optional[str]], class_names: Collection[str]) -> List[Tuple[str, int, str]]:
    """The file, line and name of each function that the app would run by its name if the model had the class in it."""
    return [(bound.file, bound.line, name) for name, bound in _module_names(read).items()
            if (rule := _RULE_NAME.fullmatch(name)) and rule[2] not in class_names and not bound.is_given_away
            and _is_rule(rule[1], rule[2], bound.value)]


def _rules_with_other_parameters(read: Callable[[str], Optional[str]],
                                 class_names: Collection[str]) -> List[Tuple[str, int, str, str]]:
    """The file, line and name of each function named after a class of the model that the app cannot call, and the
    parameters that work. What a decorator returns is not known. ``main_api.py.j2`` says the same when the app starts."""
    found = []
    for name, bound in _module_names(read).items():
        rule, function = _RULE_NAME.fullmatch(name), bound.value
        if (rule and rule[2] in class_names and not bound.is_given_away and function is not None
                and not getattr(function, "decorator_list", ()) and not _takes_record_and_session(function, rule[1])):
            given = sum(isinstance(node, ast.arg) for node in ast.iter_child_nodes(function.args))
            works = "(record, db, before)" if rule[1] == "check" and given == 3 else "(record, db)"
            found.append((bound.file, bound.line, name, works))
    return found


def _is_rule(kind: str, class_name: str, function: Optional[ast.AST]) -> bool:
    """Whether ``function``, None when it is not known, is written as a rule. ``check_password(password, hashed)`` and
    ``check_vat(number, db)`` are helpers: for a class with a small letter the function has to take the session, and
    after ``check_`` a record too: a parameter named after the class, or one whose attributes it reads."""
    if function is not None and not getattr(function, "decorator_list", ()) and not _takes_record_and_session(
            function, kind):
        return False
    if not class_name[0].islower():
        return True
    names = [arg.arg for arg in function.args.posonlyargs + function.args.args] if function is not None else []
    if len(names) < 2 or not _SESSION_NAME.search(names[1]):
        return False
    if kind != "check":
        return True
    record, cls = names[0].replace("_", "").lower(), class_name.replace("_", "")
    called = {id(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)}
    return record in cls or cls in record or any(
        isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == names[0]
        and id(node) not in called for node in ast.walk(function))


def _class_names(models: str) -> List[str]:
    """The classes of a generated sql_alchemy.py."""
    return re.findall(r"^class (\w+)\((?!.*enum\.Enum)", models, re.MULTILINE)


def rules_without_class(folder: str) -> List[Tuple[str, int, str]]:
    """See ``_rules_without_class``, for the app in ``folder``; empty when it holds no backend."""
    models = text_on_disk(folder, "sql_alchemy.py")
    return _rules_without_class(partial(text_on_disk, folder), _class_names(models)) if models else []


def rules_with_other_parameters(folder: str) -> List[Tuple[str, int, str, str]]:
    """See ``_rules_with_other_parameters``, for the app in ``folder``; empty when it holds no backend."""
    models = text_on_disk(folder, "sql_alchemy.py")
    return _rules_with_other_parameters(partial(text_on_disk, folder), _class_names(models)) if models else []


def functions_not_run(folder: str) -> bool:
    """Whether extensions.py of the app in ``folder`` has functions that run by their name, and the app was generated
    before the first of them, without the code that runs them."""
    models, database = (text_on_disk(folder, name) for name in ("sql_alchemy.py", "database.py"))
    if not (models and database) or "\nFUNCTIONS = {" in database:
        return False
    return _has_record_functions(partial(text_on_disk, folder), _class_names(models))


def _link_limits(model: DomainModel, renamed: Dict[str, str], assoc_by_association: Dict[str, str]) -> List[dict]:
    """The association ends with a most of 2 or more: ``key`` is the column of a link that holds the record the end
    belongs to, a member of ``sql_alchemy.py``. An end of one record is a unique column."""
    limits, foreign_keys, tables = [], get_foreign_keys(model), join_table_names(model)
    for association in sorted(model.associations, key=lambda association: association.name):
        if len(association.ends) != 2:
            continue
        for end in sorted(association.ends, key=lambda end: end.name):
            if not 1 < end.multiplicity.max < UNLIMITED_MAX_MULTIPLICITY:
                continue
            near = end.opposite_end()
            if association.name in assoc_by_association:
                key = f"{assoc_by_association[association.name]}.{near.name}_id"
            elif association.name in foreign_keys:
                key = f"{foreign_keys[association.name][0]}.{near.name}_id"
            else:
                key = f'{tables[association.name][0]}.c["{near.name}"]'
            limits.append({"key": key, "class_name": near.type.name, "end": renamed.get(end.name, end.name),
                           "most": end.multiplicity.max})
    return limits


def method_body(code: str) -> str:
    """The lines of ``code``, a normalized method, after its signature, which can span several lines."""
    first, _, rest = code.partition("\n")
    try:
        compile(f"{first}\n    pass", "<signature>", "exec")
        return rest
    except SyntaxError:
        pass
    function = next((node for node in ast.parse(code).body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if function is None:
        return rest
    lines = code.split("\n")
    start = function.body[0]
    before = lines[start.lineno - 1].encode()[:start.col_offset]
    if not before.strip():
        return "\n".join(lines[start.lineno - 1:])
    # def total(self): return self.price
    return "    " + lines[start.lineno - 1].encode()[start.col_offset:].decode()


def get_pk_names(model: DomainModel) -> Dict[str, str]:
    """Map every class name to the name of its primary-key attribute.

    The attribute of ``structural_utils.key_attribute``, like the SQLAlchemy
    generator, else the ``id`` column of its table. Used by the ``pk`` Jinja
    filter so routers address each resource by its real primary key (e.g.
    ``Seat.code``), not a hardcoded ``.id``.
    """
    keys = {cls.name: key_attribute(cls) for cls in model.get_classes()}
    return {name: key.name if key else "id" for name, key in keys.items()}


def get_association_classes(model: DomainModel) -> Dict[str, dict]:
    """Describe each association class of the model.

    An association carrying an association class is materialized by the
    SQLAlchemy generator as a mapped class (one ``<end>_id`` FK per end plus
    the association-class attributes) instead of a plain secondary table, so
    the REST layer reads and writes the links through that class. Returns
    ``{assoc_class_name: {association, ends, attributes}}`` — the same shape
    the monolithic ``RESTAPIGenerator`` consumes, so both generators share
    one association-class contract.
    """
    assoc_classes: Dict[str, dict] = {}
    for cls in model.get_classes():
        if not isinstance(cls, AssociationClass):
            continue
        assoc_classes[cls.name] = {
            "association": cls.association.name,
            "ends": [
                {"name": end.name, "type_name": end.type.name}
                for end in sorted(cls.association.ends, key=lambda end: end.name)
            ],
            "attributes": [
                {
                    "name": attribute.name,
                    "type_name": attribute.type.name,
                    "is_enum": attribute.type.__class__.__name__ == "Enumeration" and not is_many_valued(attribute),
                    "is_id": attribute.is_id,
                    "is_optional": attribute.is_optional,
                    "is_required": not attribute.is_optional and attribute.default_value is None,
                }
                for attribute in sort_by_timestamp(cls.attributes)
                if not is_server_owned_attribute(attribute)
            ],
        }
    return assoc_classes


#: The heading of a group of helpers in bal_stdlib.py, when no helper is left under it.
_EMPTY_GROUP = re.compile(r"^#{44}\n#\n(?:#   [^\n]*\n)+#\n#{44}\n(?:#[^\n]*\n|\n)*(?=#{44}\n#\n|\Z)", re.MULTILINE)

#: The last line of bal_stdlib.py: a helper that a later version of the model needs comes above it, so that it does not
#: clash with what the user added at the end.
_LAST_LINE = "# The end of the generated helpers."


def _with_helpers_in_use(stdlib: str, routers: List[str], before: str) -> str:
    """``stdlib``, the code of bal_stdlib.py, with the helpers that the ``routers`` name, or that ``before``, this file
    of the app as it was, has. A router with code that can call a helper without naming it keeps all of them.

    The file of an app made before 9.1.0 has no ``_LAST_LINE`` and no line break at its end. It stays so: a changed end
    clashes with what the user added there."""
    end = f"\n\n\n{_LAST_LINE}\n" if not before or _LAST_LINE in before else ""
    named = {word for router in routers for word in re.findall(r"\w+", router)}
    if named & {"eval", "exec", "globals"}:
        return stdlib.rstrip() + end
    lean = without_unused(stdlib, keep=named | (defined_names(before) if before else set()), helpers=defined_names(stdlib))
    return _EMPTY_GROUP.sub("", lean).rstrip() + end


def _deleted_classes(classes: List[Class]) -> Set[str]:
    """The names of the classes whose records a delete route deletes: every class but a read-only one, and with a
    record of these the subclass it is of and its parts, which can be read-only."""
    found = {cls.name for cls in classes if not cls.is_read_only}
    pending = [cls for cls in classes if not cls.is_read_only]
    while pending:
        cls = pending.pop()
        with_it = [subclass for subclass in cls.all_specializations() if not subclass.is_abstract]
        with_it += [end.type for owner in (cls, *cls.all_parents()) for association in owner.associations
                    if len(association.ends) == 2 for end in association.ends
                    if end.opposite_end().is_composite and end.opposite_end().type == owner]
        for other in with_it:
            if other.name not in found:
                found.add(other.name)
                pending.append(other)
    return found


def cross_router_calls(method_code: str, current_class_name: str, class_names: List[str]) -> List[Tuple[str, str]]:
    """Find function calls in a rendered method body that target another
    class's router module.

    BAL-derived method bodies (see ``besser.generators.action_language.RESTGenerator``)
    can call another class's CRUD/relationship/method endpoint functions
    directly, e.g. ``await update_manager(...)`` or ``await create_book(...)``.
    When routes lived in a single ``main_api.py`` file those names were all in
    the same module namespace. Now that each class has its own router module
    (and a second one for its method endpoints), such calls need an explicit
    import, including calls to the method's own class's CRUD functions. We
    detect it here (instead of importing every router into every other
    router at module scope) to avoid circular imports between routers that
    reference each other.

    Returns a sorted, de-duplicated list of ``(target_module, function_name)``
    tuples. Method endpoints live in ``<class>_methods``, everything else in
    ``<class>``; the current class's own method endpoints are skipped because
    the caller is that module, but its CRUD functions are imported.
    """
    if not method_code:
        return []

    current_lower = current_class_name.lower()
    candidate_names = set(re.findall(r"\b(\w+)\s*\(", method_code))

    found = set()
    for target in class_names:
        target_lower = target.lower()
        simple_names = {tmpl.format(c=target_lower) for tmpl in _SIMPLE_FUNC_TEMPLATES}
        for name in candidate_names:
            if name.startswith(f"execute_{target_lower}_"):
                if target_lower != current_lower:
                    found.add((f"{target_lower}_methods", name))
            elif (
                name in simple_names
                or name.endswith(f"_of_{target_lower}")
                or (name.startswith("add_") and name.endswith(f"_to_{target_lower}"))
                or (name.startswith("remove_") and name.endswith(f"_from_{target_lower}"))
            ):
                found.add((target_lower, name))

    return sorted(found)


def _make_env() -> Environment:
    env = traced_environment(
        _TEMPLATES_DIR,
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=['jinja2.ext.do'],
    )
    env.filters['clean_method_name'] = clean_method_name
    env.globals.update(
                       # router.py.j2's _client_supplied used to re-implement
                       # this and its own comment said it MUST mirror the
                       # pydantic template's copy. Three copies of one rule is
                       # how they drift: when the schema learned to exclude
                       # derived attributes, a stale copy here would have read
                       # them off the payload and returned 500 on every create.
                       create_schema_accepts_end=create_schema_accepts_end,
                       is_server_owned_attribute=is_server_owned_attribute,
                       is_secret_attribute=is_secret_attribute,
                       is_shadowed_by_association_end=is_shadowed_by_association_end,
                       # One password rule for the PUT body, the contract and the response filter.
                       is_password_field=is_password_field,
                       name_words_pattern=NAME_WORDS_PATTERN,
                       password_word_pattern=PASSWORD_WORD_PATTERN,
                       password_trailing_words=PASSWORD_TRAILING_WORDS)
    # Method-parameter defaults are unvalidated request JSON rendered into a
    # FastAPI app that /besser_api/deploy-app runs. Same sink the SQLAlchemy
    # template had: emit literals, never expressions.
    register_default_literals(env)
    return env


#: Writes a render to a path relative to the output folder and records what it was rendered from:
#: ``GeneratorInterface._write_traced`` bound to the calling generator and its output folder.
WriteTraced = Callable[..., str]


def default_api_title(model: DomainModel) -> str:
    """The API's title unless one is given, in its docs and its README."""
    return f"{resolve_app_name(None, model.name)[0]} API"


def generate_modular_api(
    model: DomainModel,
    http_methods: List[str],
    nested_creations: bool,
    port: int,
    output_dir: str,
    write: WriteTraced,
    api_title: Optional[str] = None,
    api_description: Optional[str] = None,
    api_version: Optional[str] = None,
    uniform_responses: bool = False,
    list_search: bool = False,
    accounts: bool = False,
    sign_in_providers: Sequence[str] = (),
    served: Optional[frozenset] = None,
    launcher: bool = True,
    earlier: Optional[EarlierOutput] = None,
) -> None:
    """Render ``main_api.py``, ``database.py``, ``database_update.py``, ``bal_stdlib.py`` and one
    ``routers/<class>.py`` per class into ``output_dir``; with ``accounts``, also ``accounts.py``
    (sign-in, sessions and the two roles), which ``main_api.py`` then requires on every route.

    With ``uniform_responses``, ``POST /x/``, ``PUT /x/{x_id}/`` and the items of
    ``GET /x/paginated/?detailed=true`` answer what ``GET /x/{x_id}/`` answers for
    every class that is not an association class; without it they answer the bare
    object unless the class has a to-many end. With ``list_search``, the lists that filter
    also take ``search`` and the range of a number. ``served`` has the extra routes to write (see ``route_choice.py``),
    each as its class, operation and end (None for one without), or is None for all of them: the function of any other
    is written only when the code of a method calls it, and as no route.

    Every file is written with ``write(relative_path, rendered, *sources)``, which records what it
    was rendered from in the calling generator's ``traced_files``: a router is generated as a whole
    from its class, a methods module has one block per method, and ``main_api.py`` one
    ``include_router`` block per class (see ``besser.utilities.generation_trace``).

    ``main_api.py`` keeps its historical filename (and still exposes the
    module-level ``app`` object) so that existing tooling which shells out to
    ``uvicorn main_api:app`` (Docker images, the GitHub deployment service)
    keeps working unmodified; only its *contents* shrink to app setup plus
    ``include_router`` calls.

    ``earlier`` is the folder of the app as it was before: a shared helper that no router calls is left out of
    ``bal_stdlib.py``, unless the app has it, as code of its own may call it. None: a new app.
    """
    given_model = model
    model, renamed = python_safe_model(with_own_members_in_links(model))
    queries = {cls.name: list_queries(cls, warn=True) for cls in model.get_classes()} if "GET" in http_methods else {}
    model = without_list_queries(model)
    classes = model.classes_sorted_by_inheritance()
    class_names = [cls.name for cls in classes]
    fkeys: Dict[str, List[str]] = get_foreign_keys(model)
    deferred_fks = get_deferred_fk_associations(model)
    # Class name -> python type of its primary key (default 'int'). Path
    # params and FK payload fields must use the model's declared id type —
    # a `guest_id: int` param for a String PK 404s on every real id. Shared
    # with the SQLAlchemy generator so FK columns and path params agree.
    pk_types: Dict[str, str] = get_pk_py_types(model)

    # Association-class support: which classes ARE association classes, and
    # which plain associations are materialized by one. Shared shape with the
    # monolithic RESTAPIGenerator so both produce the identical link contract.
    assoc_classes = get_association_classes(model)
    assoc_by_association = {
        info["association"]: assoc_class_name
        for assoc_class_name, info in assoc_classes.items()
    }
    # Attributes named like a name SQLAlchemy's declarative base reserves are mapped under
    # another name; `orm` gives the name routers read and write a record's attribute by.
    orm_names = orm_attribute_names(model)
    pk_names = {name: orm_names.get(pk, pk) for name, pk in get_pk_names(model).items()}

    modules = router_modules(model)
    crud_modules = {name.lower(): module for name, module in modules.items()}

    env = _make_env()
    # A class called Depends or query keeps its name; the templates' own gives way to it.
    imported = generated_names(model)
    names = TemplateNames(env, imported)
    # `import *` leaves out a name with a leading underscore.
    env.globals['underscore_classes'] = sorted(name for name in class_names if name.startswith("_"))
    env.globals['underscore_types'] = sorted(
        type_.name for type_ in (*classes, *model.get_enumerations()) if type_.name.startswith("_"))
    register_table_names(env, model)
    # The name a client uses for a member the code has another name for.
    env.globals['renames_members'] = bool(renamed)
    env.globals['path_parameters'] = path_parameters
    env.globals['aliases_paths'] = not all(name.isascii() for name in (
        *class_names, *(end["name"] for info in assoc_classes.values() for end in info["ends"])))
    env.filters['model_name'] = lambda name: renamed.get(name, name)
    env.filters['router_module'] = modules.__getitem__
    demanded_ends = get_demanded_ends(model)
    env.tests['demanded'] = lambda end: end_key(end) in demanded_ends
    env.filters['orm'] = lambda name: orm_names.get(name, name)
    env.globals['cross_router_calls'] = (
        lambda method_code, current_class_name: [
            (crud_modules.get(module, module), function)
            for module, function in cross_router_calls(method_code, current_class_name, class_names)]
    )
    # `pk` returns the primary-key attribute name of a class, so routers query
    # and join by the real PK (e.g. Seat.code) instead of a hardcoded `.id`.
    env.filters['pk'] = lambda class_name: pk_names.get(str(class_name), "id")
    # An abstract class whose records are in the tables of its direct subclasses: the name their class is answered and
    # asked under ("" for any other class), and those subclasses.
    spread = {cls.name: cls for cls in classes if is_tableless(cls) and cls.specializations()}
    env.filters['kind_parameter'] = lambda class_name: (
        discriminator_name(spread[class_name]) if class_name in spread else "")
    # An association class is no member of the union: its records have the keys of the two objects they link.
    env.filters['tables_of_records'] = lambda class_name: ", ".join(sorted(
        child.name for child in spread[class_name].specializations() if not isinstance(child, AssociationClass)))
    # The abstract class whose own identifier a class is created with, when others are created with it too.
    env.filters['shares_key_of'] = lambda class_name: next(
        (root.name for root in spread.values() if len(root.specializations()) > 1 and class_name in {
            cls.name for cls in root.all_specializations()}
         and any(attribute.is_id for attribute in root.attributes)), "")
    # NEURAL_NETWORK methods get a generated body calling nn_runtime.run_network.
    nn_modules = collect_nn_modules(model)
    type_names = [type_.name for type_ in (*classes, *model.get_enumerations())]
    env.filters['free_variable'] = lambda name: free_name(name, imported) if name in imported else name
    env.globals['filter_variables'] = lambda filters, used: filter_variables(filters, map(names.resolve, used))
    env.globals['parameter_variables'] = lambda method: parameter_variables(method, type_names)
    env.filters['method_body'] = method_body
    env.filters['sent_parameters'] = sent_parameters
    env.tests['class_level'] = is_class_level
    env.tests['many_valued'] = lambda attribute: not isinstance(attribute, dict) and is_many_valued(attribute)
    env.tests['reserved_word'] = is_reserved_word
    env.tests['tableless'] = is_tableless
    env.globals['method_route_code'] = lambda cls, method: method_route_code(model, cls, method, nn_modules)
    # The method routes that BAL code calls.
    called = {route for cls in classes for method in cls.methods if method.implementation_type.name == "BAL"
              for route in re.findall(r"\bexecute_\w+(?=\()", method_route_code(model, cls, method, nn_modules))}
    env.tests['called_by_methods'] = lambda cls, name: f"execute_{cls.name.lower()}_{name}" in called

    called_functions = {function for cls in classes for method in cls.methods
                        for _, function in cross_router_calls(
                            method_route_code(model, cls, method, nn_modules), cls.name, class_names)
                        } if "POST" in http_methods else set()
    env.tests['called_by_methods_code'] = called_functions.__contains__

    deleted_classes = _deleted_classes(classes) | {
        cls.name for cls in classes if f"bulk_delete_{cls.name.lower()}" in called_functions}

    routers_dir = os.path.join(output_dir, "routers")
    os.makedirs(routers_dir, exist_ok=True)
    with open(os.path.join(routers_dir, "__init__.py"), mode="w", encoding="utf-8") as f:
        f.write("")

    # database.py: engine/session setup shared by main_api.py and every router.
    database_template = _make_env().get_template("database.py.j2")
    # The OCL rules the schemas cannot check are checked by database.py before each commit.
    # A refusal gives the description of the rule, or quotes the rule as the model has it.
    expressions = {inv["name"]: inv["description"] or inv["expression"] for inv in collect_invariants(given_model)}
    invariants = [
        {**inv, "name_repr": repr(inv["name"]), "expression_repr": repr(expressions[inv["name"]])}
        for inv in collect_invariants(model)
    ]
    computed = collect_computed(model, warn=True)
    functions = _has_record_functions(earlier.text, class_names) if earlier else False
    write("database.py", database_template.render(
        name=model.name, invariants=invariants, computed=computed, functions=functions,
        more_ocl_helpers=needs_more_helpers(invariants + computed),
        link_limits=_link_limits(model, renamed, assoc_by_association)))
    # database_update.py: brings a database of an earlier model to this one when the app starts. A model file lists in
    # <model>.renames what 'besser model rename' renamed.
    write("database_update.py", _make_env().get_template("database_update.py.j2").render(
        has_decimals=any(attribute.precision for cls in classes for attribute in cls.attributes),
        renames=[(repr(str(old)), repr(str(new))) for old, new in getattr(given_model, "renames", [])]))

    if accounts:
        # The same file for every model: it has its own tables and reads no class.
        labels = " or ".join(PROVIDER_LABELS[provider] for provider in sign_in_providers)
        write(ACCOUNTS_FILE, _make_env().get_template("accounts.py.j2").render(providers=labels))
        if sign_in_providers:
            write(PROVIDERS_FILE, _make_env().get_template("sign_in_providers.py.j2").render(
                providers=sign_in_providers, labels=labels, port=port, variables=PROVIDER_VARIABLES))

    # Whether the ORM deletes records with another one: the links of an association class, the parts of a whole.
    had = earlier.generated if earlier else lambda rel: None
    deletes_parts = bool(assoc_classes) or any(
        end.is_composite and end.multiplicity.max <= 1 for association in model.associations for end in association.ends)

    # One router module per class.
    routers = []
    router_template = env.get_template("router.py.j2")
    methods_template = env.get_template("router_methods.py.j2")
    for cls in classes:
        env.tests['served'] = lambda op, name=cls.name: served is None or (
            renamed.get(name, name), *((op, None) if isinstance(op, str) else op)) in served
        router_code = names.resolve(router_template.render(
            **{
                "class": cls,
                "classes": classes,
                "http_methods": http_methods,
                "nested_creations": nested_creations,
                "uniform_responses": uniform_responses,
                # Without a delete route only an app that has the function keeps it, for code of its own.
                "deleted_classes": deleted_classes if "DELETE" in http_methods or "_delete_conflict(" in (
                    had(f"routers/{modules[cls.name]}.py") or "") else (),
                "list_search": list_search,
                "queries": queries.get(cls.name),
                "fkeys": fkeys,
                "deferred_fks": deferred_fks,
                "model": model,
                "pk_types": pk_types,
                "assoc_classes": assoc_classes,
                "assoc_by_association": assoc_by_association,
            }
        ))
        routers.append(write(os.path.join("routers", f"{modules[cls.name]}.py"), router_code,
                             trace_source(cls, f"{router_template.name}#router")))

        # Modeled-method endpoints live in their own module: they are the
        # hand-written half of the generation gap, and keeping them out of
        # the CRUD file keeps the LLM's edit target small enough to read.
        if getattr(cls, "methods", None):
            methods_code = names.resolve(methods_template.render(
                {
                    "class": cls,
                    "classes": classes,
                    "http_methods": http_methods,
                    "nested_creations": nested_creations,
                    "fkeys": fkeys,
                    "deferred_fks": deferred_fks,
                    "model": model,
                    "pk_types": pk_types,
                    "assoc_classes": assoc_classes,
                    "assoc_by_association": assoc_by_association,
                }
            ))
            routers.append(write(os.path.join("routers", f"{cls.name.lower()}_methods.py"), methods_code))

    # bal_stdlib.py: the BESSER Action Language standard library and the other helpers that the routers share.
    write("bal_stdlib.py", _with_helpers_in_use(
        names.resolve(env.get_template("bal_stdlib.py.j2").render(
            deletes_parts=deletes_parts, declares_addresses=any(queries.values()))), routers,
        had("bal_stdlib.py") or ""))

    # main_api.py: slim app setup + router includes (keeps its historical
    # filename so `uvicorn main_api:app` / Docker / deployment tooling that
    # expects it keeps working).
    main_api_template = env.get_template("main_api.py.j2")
    main_api_code = main_api_template.render(
        name=model.name,
        model=model,
        classes=classes,
        http_methods=http_methods,
        nested_creations=nested_creations,
        port=port,
        fkeys=fkeys,
        # User-supplied strings: emit Python literals (repr), never raw text.
        api_title=repr(api_title or default_api_title(model)),
        api_description=repr(api_description or DEFAULT_API_DESCRIPTION),
        api_version=repr(api_version or DEFAULT_API_VERSION),
        # Answers carry the model's names: {mapped name: model name}.
        password_named=sorted({name for name in (*(cls.name.lower() for cls in classes),
                                                 *(end.name for association in given_model.associations
                                                   for end in association.ends)) if is_password_name(name)}),
        model_names={**{mapped: name for name, mapped in orm_names.items()}, **renamed},
        accounts=accounts,
        launcher=launcher,
        computed=computed,
        nearest_function=inspect.getsource(nearest_function) if functions else "",
        session_name=_SESSION_NAME.pattern,
        listener_names=inspect.getsource(listener_names) if functions else "",
    )
    write("main_api.py", names.resolve(main_api_code))

    logger.info("Code generated in the location: %s", os.path.join(output_dir, "main_api.py"))
