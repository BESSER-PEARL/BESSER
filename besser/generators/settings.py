"""The settings of the generators: the check of the options that the registry declares, and the environment variables."""

from __future__ import annotations

from typing import Annotated, Any, Callable, Mapping

from pydantic import BeforeValidator, Field
from pydantic_core import PydanticUseDefault
from pydantic_settings import BaseSettings, SettingsConfigDict

from besser.generators.registry import EXTRA_ROUTES, GeneratorOption, get_generator

# Django's startproject/startapp and the SQL DDL dump take a few seconds;
# two minutes leaves room for a slow host while still freeing a stuck worker.
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 120.0


def _positive_float(value) -> float:
    """A blank, unparsable or non-positive value gives the default."""
    try:
        parsed = float(str(value).strip())
    except ValueError:
        raise PydanticUseDefault() from None
    if not parsed > 0:
        raise PydanticUseDefault()
    return parsed


class GeneratorSettings(BaseSettings):
    """The generators' environment variables (all optional). Read per call."""

    model_config = SettingsConfigDict(case_sensitive=True, extra="ignore", validate_default=False)

    subprocess_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)] = Field(
        DEFAULT_SUBPROCESS_TIMEOUT_SECONDS, validation_alias="BESSER_GENERATOR_SUBPROCESS_TIMEOUT",
        description="Seconds a generator's child process (Django's startproject/startapp, the SQL DDL script) may run.")


def subprocess_timeout() -> float:
    """The timeout, in seconds, for a generator's child process."""
    return GeneratorSettings().subprocess_timeout_seconds


def type_name(value: Any) -> str:
    return type(value).__name__


def _is_integer(value: Any) -> bool:
    # bool is an int subclass: True must not pass as 1
    return isinstance(value, int) and not isinstance(value, bool)


# JSON Schema type -> (check, how an error names the type)
_TYPE_CHECKS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "boolean": (lambda value: isinstance(value, bool), "true or false"),
    "integer": (_is_integer, "an integer"),
    "string": (lambda value: isinstance(value, str), "a string"),
    "array": (lambda value: isinstance(value, (list, tuple)), "a list"),
}


def option_problem(name: str, schema: Mapping[str, Any], value: Any) -> str | None:
    """Why ``value`` does not fit the option's schema, or ``None`` when it does."""
    check, expected = _TYPE_CHECKS[schema["type"]]
    if not check(value):
        return f"{name} must be {expected}, got {type_name(value)}"
    if schema["type"] == "array":
        for item in value:
            problem = option_problem(f"each value of {name}", schema["items"], item)
            if problem:
                return problem
    allowed = schema.get("enum")
    if allowed and value not in allowed:
        return f"{name} must be one of {', '.join(map(str, allowed))}, got {value!r}"
    return None


def listed(option: GeneratorOption, value: Any) -> Any:
    """``value``, as a list when it is one that may be given by itself (``extra_routes="auto"``)."""
    return [value] if isinstance(value, str) and value in option.alone else value


def check_values(generator_id: str, values: Mapping[str, Any]) -> None:
    """Refuse what a generator's constructor was given for its declared options; None = left out.

    Raises:
        ValueError: Naming every value that is none of the option's.
    """
    problems = [option_problem(option.name, option.schema(), listed(option, values[option.name]))
                for option in get_generator(generator_id).declared if values.get(option.name) is not None]
    if any(problems):
        raise ValueError("; ".join(filter(None, problems)))


def check_app_settings(generator_id: str, **values: Any) -> list[str] | None:
    """:func:`check_values`, and that the settings of an app work together. Returns ``extra_routes`` as a list, None
    when it was left out.

    Raises:
        ValueError: Saying what to change.
    """
    if isinstance(values["http_methods"], (list, tuple, set, frozenset)):
        values["http_methods"] = [str(method).upper() for method in values["http_methods"]]
    check_values(generator_id, values)
    option = next(option for option in get_generator(generator_id).declared if option.name == "extra_routes")
    every = ("GET", "POST", "PUT", "DELETE")
    extra, methods = listed(option, values["extra_routes"]), values["http_methods"] or every
    if extra is not None:
        extra = list(dict.fromkeys(extra)) or ["none"]
        alone = [value for value in extra if value in option.alone]
        if alone and len(extra) > 1:
            raise ValueError(f"extra_routes={alone[0]} stands by itself: give either {alone[0]} or a list of "
                             f"{', '.join(EXTRA_ROUTES)}")
        needs = {"bulk": ("POST", "DELETE"), "paginated": ("GET",), "links": ("GET", "POST", "DELETE")}
        # All three mean the same as leaving the option out (the web editor sends them): those that the methods allow
        for group in extra if set(extra) != set(EXTRA_ROUTES) else ():
            if group in needs and not set(needs[group]) & set(methods):
                raise ValueError(f"extra_routes={group} has only routes of the methods {', '.join(needs[group])}: add one "
                                 f"of them to http_methods, or leave {group} out of extra_routes")
    if values["docker"] and values["launcher"] is False:
        raise ValueError("The Docker files start the app with its launcher: with launcher=False also give docker=False, "
                         "or leave the launcher on")
    return extra
