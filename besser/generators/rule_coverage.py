"""Which OCL rules of a model a generated application does not check."""

from besser.BUML.metamodel.structural import DomainModel

#: The generators whose applications check the rules of the model, as the key of the registry names them, each with
#: the application in words.
CHECKING_GENERATORS = {"backend": "a FastAPI backend", "web_app": "a web application", "django": "a Django project"}


def unchecked_rules(model: DomainModel, generator: str) -> dict[str, str]:
    """The invariants of ``model`` that the application of ``generator`` does not check: rule name -> reason.

    The generators' own translations decide, so the answer is what the generated code says in its TODO comments.

    Args:
        model (DomainModel): The model, valid.
        generator (str): One of :data:`CHECKING_GENERATORS`.
    """
    # Imported here: the generators import much of the package.
    from besser.generators.backend.ocl_invariants import collect_computed, collect_invariants
    from besser.generators.django.django_generator import _rules_of
    from besser.generators.pydantic_classes.ocl_utils import build_constraints_map, skip_rules_on_server_owned_attributes
    from besser.generators.sql_alchemy import SQLAlchemyGenerator
    from besser.generators.sql_alchemy.ocl_check_constraints import get_unique_invariants

    if generator == "django":
        unique = {rule for rule, _ in get_unique_invariants(model, list(model.get_classes()))}
        entries = [entry for rules in _rules_of(model, unique).values() for entry in rules if "notice" in entry]
        checked = set()
    else:
        rules = build_constraints_map(model, include_model_level=True, include_skipped=True)
        skip_rules_on_server_owned_attributes(rules, model)
        entries = [entry for found in rules.values() for entry in found if entry.get("skipped")]
        checked = {invariant["name"] for invariant in collect_invariants(model)}
        checked |= {rule["name"] for rule in collect_computed(model)}
        checked |= {rule.name for rule, _ in SQLAlchemyGenerator(model).get_unique_invariants()}
    # A rule the editor could not read is not in the model: it is reported where it was read.
    known = {rule.name for rule in model.constraints}
    return {entry["constraint_name"]: entry.get("reason", "it is outside the OCL that generated code can check")
            for entry in entries if entry["constraint_name"] in known - checked}
