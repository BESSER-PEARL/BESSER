"""Naming conventions for association roles derived from class names."""


def renamed_role(role_name: str, old_name: str, new_name: str) -> str:
    """Preserve case and number when renaming a derived role. Keep custom roles intact."""
    role = role_name.lower()
    old = old_name.lower()
    # Check exact names first, including singular names ending in s (Status).
    if role == old:
        return _match_role_case(role_name, new_name)
    if role == _pluralize(old) or old in _possible_stems(role):
        return _match_role_case(role_name, _pluralize(new_name))
    return role_name


def _possible_stems(role: str) -> set[str]:
    """Accept alternative plural spellings, including ambiguous endings like houses."""
    stems = set()
    if role.endswith("ies") and len(role) > 3:
        stems.add(role[:-3] + "y")
    if role.endswith("es") and role[:-2].endswith(("s", "sh", "ch", "x", "z")):
        stems.add(role[:-2])
    if role.endswith("s") and not role.endswith("ss") and len(role) > 1:
        stems.add(role[:-1])
    return stems


def _pluralize(word: str) -> str:
    """Regular English plural of ``word`` (``box`` -> ``boxes``, ``city`` -> ``cities``)."""
    lower = word.lower()
    if lower.endswith("is") and len(word) > 2:
        return word[:-2] + "es"  # analysis -> analyses
    if lower.endswith("z") and len(word) > 1 and lower[-2] in "aeiou":
        return word + "zes"  # quiz -> quizzes
    if lower.endswith(("ss", "us", "as", "os", "sh", "ch", "x", "z")):
        return word + "es"
    if lower.endswith("s"):
        # Already plural (``Settings``).
        return word
    if lower.endswith("y") and len(word) > 1 and lower[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _match_role_case(template: str, candidate: str) -> str:
    """Adapt ``candidate`` to mirror the casing convention of ``template``.

    Heuristic:

    - If ``template`` is all lowercase -> return ``candidate.lower()``.
    - If ``template`` is all uppercase -> return ``candidate.upper()``.
    - If ``template`` starts with a lowercase letter (camelCase-ish role
      like ``borrowedBooks``) -> first char lowercase, rest as-is from
      ``candidate``.
    - Otherwise return ``candidate`` unchanged (preserves PascalCase).
    """
    if not template:
        return candidate
    if template.islower():
        return candidate.lower()
    if template.isupper():
        return candidate.upper()
    if template[0].islower() and candidate:
        return candidate[0].lower() + candidate[1:]
    return candidate
