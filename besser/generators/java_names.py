"""Names of Java library types that a class or enumeration of the model has as well."""

import re
from collections.abc import Collection

_IMPORT = re.compile(r"^import ([\w.]+)\.(\w+);\n", re.M)

#: What the templates read from a library type without calling it. An enumeration of that name has other constants.
_LIBRARY_MEMBERS = r"\.(?:STRING|IDENTITY|REMOVE|APPLICATION_JSON)\b|::ok\b"


def qualify_library_types(code: str, model_types: Collection[str], model_package: str | None = None) -> str:
    """``code`` with the full name of each imported library type that ``model_types`` has too, without its import.

    A restaurant has a ``Table`` and JPA has one: the entity ``Table`` could not be compiled, and in another entity
    the name meant the annotation. Without such a class ``code`` is returned as it is.

    A model class is never an annotation, never has type parameters and no generated code calls a static method of
    it, which tells the two apart. A library type written any other way needs its full name from the caller.

    Args:
        code: A generated file.
        model_types: The Java names of the classes and enumerations of the model.
        model_package: The package the file imports those from, when they are in another one.
    """
    for package, name in _IMPORT.findall(code):
        if name in model_types and package != model_package:
            code = code.replace(f"import {package}.{name};\n", "")
            code = re.sub(rf"(?<![\w.]){name}(?=<|\.\w+\(|{_LIBRARY_MEMBERS})|(?<=@){name}\b", f"{package}.{name}",
                          code)
    return code
