"""Write the tables of ``docs/source/generators/options.rst`` from the generator registry.

Run it after changing an option in ``besser/generators/registry.py``::

    python docs/write_generator_options.py
"""

from pathlib import Path

from besser.generators.registry import GENERATORS

PAGE = Path(__file__).parent / "source" / "generators" / "options.rst"
MARK = ".. The rest of this page is written by docs/write_generator_options.py from besser/generators/registry.py.\n"


def _shown(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "on" if value else "off"
    return ", ".join(f"``{item}``" for item in (value if isinstance(value, list) else [value]))


def _values(option) -> str:
    if option.choices:
        listed = _shown(list(option.choices))
        return f"any of {listed}" if option.type == "array" else listed
    if option.names:
        return f"a {option.names} of the model" + (", or empty" if option.optional else "")
    return {"boolean": "on, off", "integer": "a number", "string": "text", "array": "a list"}[option.type]


def tables() -> str:
    """A section with the options of every generator that takes any."""
    lines = []
    for spec in GENERATORS:
        if not spec.declared:
            continue
        title = f"{spec.summary} (``{spec.id}``)"
        lines += ["", title, "-" * len(title), "", ".. list-table::", "   :header-rows: 1", "   :widths: 20 42 23 15", "",
                  "   * - Option", "     - What it does", "     - Values", "     - Default"]
        for option in spec.declared:
            needs = f" Needs {option.needs} in the model." if option.needs else ""
            lines += [f"   * - ``{option.name}``", f"     - {option.description}.{needs}",
                      f"     - {_values(option)}", f"     - {_shown(option.effective_default)}"]
    return "\n".join(lines) + "\n"


def page(current: str) -> str:
    """``current`` with its tables written anew."""
    return current[:current.index(MARK) + len(MARK)] + tables()


if __name__ == "__main__":
    PAGE.write_text(page(PAGE.read_text(encoding="utf-8")), encoding="utf-8")
