"""Element ids: which ids the editor can use, and carrying ids over to a rebuilt model."""

import logging
import re
from contextlib import contextmanager

from besser.BUML.metamodel.structural import DomainModel, Enumeration, ValidationIssue
from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

logger = logging.getLogger(__name__)

# Editor ids are 36-character uuids; the cap stops a hostile id from bloating every reference to it.
MAX_ELEMENT_ID_LENGTH = 128

# The editor keys plain objects by id and the GUI parser splits a field reference at '.', so
# only these characters are kept ('__proto__' matches but would hit the object prototype).
_ELEMENT_ID_PATTERN = re.compile(rf"[A-Za-z0-9_:-]{{1,{MAX_ELEMENT_ID_LENGTH}}}")


def is_valid_element_id(value) -> bool:
    """True when ``value`` can be used as an editor element id."""
    return isinstance(value, str) and bool(_ELEMENT_ID_PATTERN.fullmatch(value)) and value != "__proto__"


@contextmanager
def errors_about(*element_ids):
    """Mark a conversion error raised inside the block as being about these editor elements.

    The ``ConversionError`` or ``ValueError`` gets ``element_ids`` (most specific first) unless an
    inner block gave it some already; ``/validate-diagram`` points its finding at them.
    """
    try:
        yield
    except (ConversionError, ValueError) as error:
        if not getattr(error, "element_ids", ()):
            error.element_ids = tuple(i for i in element_ids if is_valid_element_id(i))
        raise


def error_issues(error: Exception) -> list[ValidationIssue]:
    """The lines of a conversion error, each pointing at the elements it is about."""
    issues = getattr(error, "issues", ()) or (
        ValidationIssue(str(error) or type(error).__name__, *getattr(error, "element_ids", ())),)
    return [ValidationIssue(line, *issue.element_ids) for issue in issues for line in issue.splitlines()]


class ConversionProblems:
    """Collects the errors of the elements of a diagram, so that one answer names every one of them."""

    def __init__(self):
        self.issues: list[ValidationIssue] = []

    @contextmanager
    def about(self, *element_ids, where: str = ""):
        """Keep a conversion error raised inside the block instead of raising it.

        It is about these elements (most specific first), unless an inner block gave it some already;
        ``where`` names them in front of its text.
        """
        try:
            with errors_about(*element_ids):
                yield
        except (ConversionError, ValueError) as error:
            for issue in error_issues(error):
                self.issues.append(ValidationIssue(f"{where}: {issue}" if where else issue, *issue.element_ids))


class EditorIds:
    """Gives the elements of one model their editor ids (``Element.id``), each id at most once.

    A trace refers to a model element by the id the editor gave it, so a processor that builds
    an element from an editor element gives it that element's id. An id that is not a valid
    editor id, or that another element of the model already has, is not given (and logged): the
    element is then rendered untraced, which changes nothing else.
    """

    def __init__(self):
        self._used = set()

    def assign(self, element, editor_id) -> bool:
        """Give ``element`` the id ``editor_id``; True when it was given."""
        if element is None or not is_valid_element_id(editor_id):
            return False
        if editor_id in self._used:
            logger.warning("%s %r has the editor id %.60r of another element; it is left without one.",
                           type(element).__name__, getattr(element, "name", ""), editor_id)
            return False
        element.id = editor_id
        self._used.add(editor_id)
        return True


def element_id_taker():
    """Return ``take(element)``: the id to write for ``element`` in the editor JSON.

    The element's own ``id`` while it is valid and unused, else the editor id a processor kept in
    its ``layout`` (BPMN, deployment and component elements), else a minted id (``new_id``). Reusing the id
    keeps it stable across a JSON -> B-UML -> JSON round trip, so a trace that refers to the
    element still finds it; the uniqueness check keeps two elements that share an id (a copied
    element, a merged model) from overwriting each other in the JSON maps. Each call returns a
    taker with its own record of the ids used.
    """
    used = set()

    def take(element) -> str:
        element_id = getattr(element, "id", None)
        if element_id is not None:
            if is_valid_element_id(element_id) and element_id not in used:
                used.add(element_id)
                return element_id
            reason = "duplicate" if element_id in used else "invalid"
            logger.warning("Replacing %s element id %.60r of %s %r with a new one.",
                           reason, element_id, type(element).__name__, getattr(element, "name", ""))
        layout = getattr(element, "layout", None)
        stashed = layout.get("id") if isinstance(layout, dict) else None
        if isinstance(stashed, str) and stashed and stashed not in used:
            used.add(stashed)
            return stashed
        element_id = new_id()
        used.add(element_id)
        return element_id

    return take


def adopt_element_ids(model: DomainModel, previous: DomainModel) -> None:
    """Give each id-less element of ``model`` the id of its counterpart in ``previous``.

    For a model rebuilt on top of an existing one (an image merged into a
    diagram), so the elements that were already there keep the ids other
    diagrams refer to. Counterparts are matched by id when both carry one,
    otherwise by case-insensitive name within the same parent (types by kind
    and name, members within their class or enumeration, generalizations
    within their specific class). An id is never given twice, and renames
    are not guessed.
    """
    used = {element.id for element in _all_elements(model) if element.id}

    def adopt(new, old):
        if new.id is None and old.id is not None and old.id not in used:
            new.id = old.id
            used.add(old.id)

    for new_type, old_type in _counterparts(model.types, previous.types, _type_key):
        adopt(new_type, old_type)
        for members in ("attributes", "methods", "literals"):
            for new, old in _counterparts(getattr(new_type, members, ()), getattr(old_type, members, ()), _name_key):
                adopt(new, old)
    for new, old in _counterparts(model.associations, previous.associations, _name_key):
        adopt(new, old)
    for new, old in _counterparts(model.generalizations, previous.generalizations, _generalization_key):
        adopt(new, old)


def _name_key(element):
    return (element.name or "").lower()


def _type_key(element):
    return isinstance(element, Enumeration), _name_key(element)


def _generalization_key(generalization):
    return _name_key(generalization.specific), _name_key(generalization.general)


def _counterparts(new_elements, old_elements, key):
    """Pairs ``(new, old)``: same id when the new element has one, else the same key.

    A key shared by two old elements matches neither.
    """
    old_by_id = {old.id: old for old in old_elements if old.id}
    old_by_key, ambiguous = {}, set()
    for old in old_elements:
        k = key(old)
        if k in old_by_key:
            ambiguous.add(k)
        old_by_key[k] = old
    for new in new_elements:
        if new.id is not None:
            old = old_by_id.get(new.id)
        elif key(new) in ambiguous:
            logger.warning("Not reusing an element id for %s %r: the previous model has several matches.",
                           type(new).__name__, getattr(new, "name", ""))
            old = None
        else:
            old = old_by_key.get(key(new))
        if old is not None:
            yield new, old


def _all_elements(model: DomainModel):
    for model_type in model.types:
        yield model_type
        for members in ("attributes", "methods", "literals"):
            yield from getattr(model_type, members, ())
    yield from model.associations
    yield from model.generalizations


def type_layout_key(type_) -> str:
    """The key of a class or enumeration in a model's saved diagram layout: its name, or its id when it is
    a placeholder (``"..."``), since several placeholders share that name."""
    return type_.id if getattr(type_, "is_placeholder", False) else type_.name


def generalization_layout_key(specific, general) -> str:
    """The key of a generalization in a model's saved diagram layout."""
    return f"gen_{type_layout_key(specific)}_{type_layout_key(general)}"
