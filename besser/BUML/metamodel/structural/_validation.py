"""Collection checks shared by structural model setters. These never mutate the model."""

from collections import Counter
from collections.abc import Iterable
from typing import TypeVar

_T = TypeVar("_T")


def require_instance(value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise TypeError(
            f"Expected {expected.__name__} instance, but got {type(value).__name__} instance: {value}"
        )


def checked_set(values: Iterable[_T] | None, expected: type[_T]) -> set[_T]:
    """Accept legacy iterable inputs and always return a mutable set."""
    if values is None:
        return set()
    items = values if isinstance(values, set) else set(values)
    for value in items:
        require_instance(value, expected)
    return items


def require_unique_names(names: Iterable[str], message: str) -> None:
    """Report each conflicting name once, regardless of iteration order."""
    counts = Counter(names)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"{message} with duplicate names: {', '.join(duplicates)}")
