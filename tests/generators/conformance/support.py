"""What the generators do not do with a concept. ``test_conformance.py`` proves every line of it, and the
documentation page is made from it: ``python -m tests.generators.conformance.support`` writes the page.
"""

from dataclasses import dataclass

from besser.generators.python_names import UnusableModelError

PAGE = "docs/source/generators/class_diagram_support.rst"

#: Column titles. The backend of the web app is the FastAPI one: its pages are not part of the table.
GENERATORS = {"python": "Python", "pydantic": "Pydantic", "sqlalchemy": "SQLAlchemy", "sql": "SQL",
              "backend": "FastAPI, web app", "django": "Django", "jsonschema": "JSON Schema"}

#: Row titles by group, each with the concepts it stands for.
TITLES = (
    ("Attributes", "Primitive types, ``any`` included", tuple(
        f"type_{name}" for name in ("str", "int", "float", "bool", "date", "time", "datetime", "timedelta", "any"))),
    ("Attributes", "Default value", tuple(
        f"default_{name}" for name in ("str", "int", "float", "bool", "date", "time", "datetime", "timedelta"))),
    ("Attributes", "Optional (``0..1``)", ("optional",)),
    ("Attributes", "Several values (``0..*``)", ("many_values",)),
    ("Attributes", "Several values with bounds (``1..3``)", ("many_values_bounds",)),
    ("Attributes", "Enumeration, also with a default or optional",
     ("enumeration", "enumeration_default", "enumeration_optional")),
    ("Attributes", "Several literals of an enumeration", ("enumeration_many",)),
    ("Attributes", "Maximum length", ("max_length",)),
    ("Attributes", "Value range", ("value_range",)),
    ("Attributes", "Read-only", ("read_only",)),
    ("Attributes", "Derived", ("derived",)),
    ("Attributes", "Private", ("private",)),
    ("Identity", "Identifier (number or text)", ("identifier_int", "identifier_str")),
    ("Identity", "External id, alone or several together", ("external_id", "external_id_pair")),
    ("Classes", "Abstract class", ("abstract_class",)),
    ("Classes", "Inheritance, over several levels too", ("inheritance", "inheritance_levels", "inheritance_link")),
    ("Classes", "Two parents", ("inheritance_two_parents",)),
    ("Associations", "One to many", ("one_to_many_optional", "one_to_many_required")),
    ("Associations", "One to many, at least one (``1..*``)", ("one_to_many_min_one",)),
    ("Associations", "Many to many", ("many_to_many_optional", "many_to_many_required")),
    ("Associations", "One to one", ("one_to_one_optional", "one_to_one_required")),
    ("Associations", "Bounds of a link (``2..3``)", ("link_bounds",)),
    ("Associations", "Navigable one way", ("navigability",)),
    ("Associations", "Composition", ("composition", "composition_optional")),
    ("Associations", "Aggregation", ("aggregation",)),
    ("Associations", "Association class", ("association_class",)),
    ("Associations", "Three or more ends", ("three_ends",)),
    ("Associations", "A class linked to itself", ("self_association_one", "self_association", "self_association_many")),
    ("Associations", "Two associations between the same classes", ("two_associations",)),
    ("Behaviour", "Method with code", ("method_code",)),
    ("Behaviour", "Method without code", ("method_signature",)),
    ("Behaviour", "OCL invariant", ("invariant",)),
    ("Behaviour", "OCL invariant that compares two attributes", ("invariant_two_attributes",)),
    ("Description", "Description", ("description",)),
    ("Description", "Synonyms", ("synonyms",)),
    ("Description", "Package", ("package",)),
)


@dataclass(frozen=True)
class Gap:
    """The ``checks`` of a concept that do not hold for the code of ``generators``, and what happens instead."""

    concept: str
    generators: tuple[str, ...]
    checks: tuple[str, ...]
    note: str


def _gap(concept: str, generators: str, checks: str, note: str) -> Gap:
    return Gap(concept, tuple(generators.split()), tuple(checks.split()), note)


GAPS = (
    _gap("default_timedelta", "sql", "a_value_left_out_is_the_default",
         "the default of a duration is not in the script, since no form of it works in every database."),
    _gap("many_values", "sql", "one_of_another_type_is_refused", "the column is text and does not check the values."),
    _gap("many_values", "jsonschema", "values_left_out_are_an_empty_list", "a list left out is absent, not empty."),
    _gap("many_values_bounds", "python sqlalchemy sql", "fewer_values_are_refused more_values_are_refused",
         "the number of values is not checked."),
    _gap("enumeration", "sqlalchemy", "another_word_is_refused",
         "SQLite takes any text; PostgreSQL, MySQL and MariaDB have a type for it."),
    _gap("enumeration_many", "sql", "another_word_is_refused", "the column is text and does not check the values."),
    _gap("max_length", "python", "a_longer_text_is_refused", "the length is not checked."),
    _gap("value_range", "python", "a_value_outside_the_bounds_is_refused a_single_bound_holds",
         "the range is not checked."),
    _gap("read_only", "python pydantic sqlalchemy django", "the_value_cannot_be_changed", "the value can be changed."),
    _gap("private", "python pydantic backend django jsonschema", "the_value_is_not_public",
         "a private attribute is written like a public one. An API leaves out passwords and secrets, by their name."),
    _gap("abstract_class", "django jsonschema", "no_record_of_the_class_itself_is_made",
         "a record of the class itself is accepted."),
    _gap("one_to_many_required", "python jsonschema", "a_player_without_its_required_team_is_refused",
         "a required link can be missing."),
    _gap("one_to_many_min_one", "python sqlalchemy sql backend django", "a_team_without_a_required_player_is_refused",
         "a record can be saved before its first link."),
    _gap("many_to_many_required", "python sqlalchemy sql", "a_team_without_a_required_player_is_refused",
         "the least number of links is not checked."),
    _gap("one_to_one_required", "python jsonschema", "a_player_without_its_required_team_is_refused",
         "a required link can be missing."),
    _gap("link_bounds", "python sqlalchemy sql django", "fewer_links_are_refused more_links_are_refused",
         "the number of links is not checked."),
    _gap("navigability", "sqlalchemy backend django", "the_other_end_is_not", "the link can be followed both ways."),
    _gap("three_ends", "python pydantic sqlalchemy sql backend django jsonschema", "a_link_joins_one_record_of_each",
         "the association is left out. Replace it with a class for the link and an association to each of the others."),
    _gap("method_signature", "pydantic sqlalchemy jsonschema", "the_method_is_offered", "the method is left out."),
    _gap("invariant", "python jsonschema", "a_record_that_breaks_it_is_refused", "the rule is not checked."),
    _gap("invariant_two_attributes", "python jsonschema", "a_record_that_breaks_it_is_refused",
         "the rule is not checked."),
    _gap("description", "python pydantic sqlalchemy sql backend django",
         "the_text_about_the_class_is_in_the_code the_text_about_the_attribute_is_in_the_code",
         "the text is left out."),
    _gap("synonyms", "python pydantic sqlalchemy sql backend django jsonschema", "the_synonym_is_in_the_code",
         "they are left out."),
    _gap("package", "python pydantic sqlalchemy sql backend django jsonschema", "its_name_is_in_the_code",
         "the classes are generated as if there were no package."),
)

#: The generator stops with this error, which says what to change.
REFUSED = {(generator, "inheritance_two_parents"): UnusableModelError for generator in ("sqlalchemy", "backend")}

#: Nothing in the code can answer: a schema sees one object and stores nothing.
NOT_ASKED = frozenset({
    ("jsonschema", "aggregation"),
    ("jsonschema", "composition"),
    ("jsonschema", "composition_optional"),
    ("jsonschema", "many_to_many_optional"),
    ("jsonschema", "method_code"),
    ("jsonschema", "one_to_many_optional"),
    ("jsonschema", "one_to_one_optional"),
    ("jsonschema", "self_association"),
    ("jsonschema", "self_association_many"),
    ("jsonschema", "self_association_one"),
    ("jsonschema", "two_associations"),
    ("pydantic", "aggregation"),
    ("pydantic", "composition"),
    ("pydantic", "many_to_many_optional"),
    ("pydantic", "method_code"),
    ("pydantic", "self_association"),
    ("pydantic", "self_association_many"),
    ("pydantic", "self_association_one"),
    ("pydantic", "two_associations"),
    ("sql", "method_code"),
    ("sql", "method_signature"),
    ("sql", "navigability"),
})


def gaps(generator: str, concept: str) -> set[str]:
    return {check for gap in GAPS if gap.concept == concept and generator in gap.generators for check in gap.checks}


def _cell(generator: str, concepts: tuple[str, ...]) -> str:
    if any((generator, concept) in REFUSED for concept in concepts):
        return "refused"
    if all((generator, concept) in NOT_ASKED for concept in concepts):
        return "–"
    return "gap" if any(gaps(generator, concept) for concept in concepts) else "yes"


def page() -> str:
    """The documentation page, as reStructuredText."""
    lines = [
        ".. Written by ``python -m tests.generators.conformance.support``: change that file, not this one.", "",
        "What the Generators Do With a Class Diagram", "=" * 43, "",
        "The table says whether the generated code does what the diagram says. Each cell is proven by a test that",
        "generates a small model, runs the result and uses it: it stores a record, reads it, links it, deletes it.", "",
        "- **yes**: the code does what the diagram says.",
        "- **gap**: a part of it is missing. The notes below the table say which.",
        "- **refused**: the generator stops and says what to change.",
        "- **–**: the question has no answer there. A schema does not know which records exist.", "",
        "SQL is proven with SQLite. The Java, Spring, Supabase, RDF and Flutter generators are not in the table, and",
        "neither are the pages of a web app: this test does not run them.", ""]
    for group in dict.fromkeys(group for group, _, _ in TITLES):
        lines += [group, "-" * len(group), "", ".. list-table::", "   :header-rows: 1", "",
                  "   * - Concept", *(f"     - {title}" for title in GENERATORS.values())]
        rows = [(title, concepts) for in_group, title, concepts in TITLES if in_group == group]
        for title, concepts in rows:
            lines += [f"   * - {title}", *(f"     - {_cell(generator, concepts)}" for generator in GENERATORS)]
        lines.append("")
        for title, concepts in rows:
            for gap in GAPS:
                if gap.concept in concepts:
                    names = ", ".join(GENERATORS[generator] for generator in gap.generators)
                    lines.append(f"- {title}. {names}: {gap.note}")
        lines += [""] if lines[-1] else []
    lines += [
        "Not in the Table", "----------------", "",
        "- Two parents are tested with abstract ones. SQL refuses a class with two parents that both have a table, as",
        "  SQLAlchemy and FastAPI do.",
        "- SQLAlchemy checks OCL invariants and value ranges with the option ``ocl_check_constraints=True``. It is off by",
        "  default.",
        "- An OCL invariant or a value range on an attribute with several values is not checked as if it held one value.",
        "- An association with three or more ends is left out by every generator. ``validate()`` and the web editor warn",
        "  about it.",
        "- Whether the subclasses of a class are disjoint and complete (``GeneralizationSet``) is kept in the model, and no",
        "  generator reads it.",
        "- The metamodel has no static attribute, and one identifier per class. A key of several attributes is written as",
        "  several external ids.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    from pathlib import Path

    Path(__file__).parents[3].joinpath(PAGE).write_text(page(), encoding="utf-8")
