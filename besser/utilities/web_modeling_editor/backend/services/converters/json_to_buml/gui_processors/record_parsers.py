"""Parsers of the components that show records: the details of one record, and a list of cards or rows."""

import json
import logging
from typing import Any, Dict, List, Optional

from besser.BUML.metamodel.gui import DataList, RecordDetails
from besser.BUML.metamodel.gui.graphical_ui import LIST_LAYOUTS
from besser.BUML.metamodel.structural import AssociationClass, Class, Property

from .chart_parsers import _attach_chart_metadata, _build_data_binding, parse_sort
from .utils import find_attribute, get_element_by_id, parse_bool, parse_choice, record_ends

logger = logging.getLogger(__name__)

# DataList attribute -> the editor attribute naming it (an attribute id, or its name)
_CARD_FIELDS = {
    "title_field": "title-field",
    "subtitle_field": "subtitle-field",
    "badge_field": "badge-field",
    "image_field": "image-field",
}


def parse_record_details(component: Dict[str, Any], class_model, domain_model) -> RecordDetails:
    """Parse a ``record-details`` component: the fields of the open record, in their order."""
    attrs = component.get("attributes") or {}
    binding = _build_data_binding(attrs, class_model, domain_model, owner="record details", reads_endpoint=False)
    details = RecordDetails(
        name="RecordDetails",
        data_binding=binding,
        fields=_parse_fields(attrs.get("fields"), binding.domain_concept, class_model) if binding else [],
    )
    _attach_chart_metadata(details, component)
    return details


def _parse_fields(raw: Any, domain_class: Class, class_model) -> List[Property]:
    """The attributes and association ends a ``fields`` list (or its JSON text) names; unknown ones are left out."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            logger.warning("Could not parse the fields JSON of the details of %s", domain_class.name)
            raw = None
    ends = {end.name: end for end in record_ends(domain_class)}
    fields = []
    for entry in raw if isinstance(raw, list) else []:
        name = entry.get("field") if isinstance(entry, dict) else entry
        field_id = entry.get("fieldId") if isinstance(entry, dict) else None
        # An end without a role is stored by its class ("Library"), whose lower-case name is the name of the end
        field = (find_attribute(domain_class, class_model, field_id, name) or ends.get(str(name))
                 or ends.get(str(name).lower()))
        if field is None:
            logger.warning("The details of %s name the unknown field %r; it is left out", domain_class.name, name)
        elif field not in fields:
            fields.append(field)
    return fields


def parse_card_list(component: Dict[str, Any], class_model, domain_model) -> DataList:
    """Parse a ``card-list`` component: the records of a class as cards or rows."""
    attrs = component.get("attributes") or {}
    binding = _build_data_binding(attrs, class_model, domain_model, owner="card list", reads_endpoint=False)
    domain_class = binding.domain_concept if binding else None
    card_list = DataList(
        name="CardList",
        data_binding=binding,
        layout=parse_choice(attrs, "layout", LIST_LAYOUTS, "cards"),
        searchable=parse_bool(attrs.get("searchable"), False),
        **{field: find_attribute(domain_class, class_model, attrs.get(key)) for field, key in _CARD_FIELDS.items()},
        **parse_sort(attrs, domain_class, class_model),
    )
    _attach_chart_metadata(card_list, component)
    return card_list


def find_context_end(reference: str, record_class: Optional[Class], bound_class: Class, class_model) -> Optional[Property]:
    """The association end that leads from the record class of a page to the class a component shows.

    ``reference`` is the end's role or, for an end without a role, the class it leads to (its name or id).
    An end also leads to the association class of its links (from a student over ``courses`` to the enrollments).
    Returns None, with a warning, when no end fits.
    """
    links = bound_class.association.ends if isinstance(bound_class, AssociationClass) else ()
    ends = sorted(
        (end for end in (record_class.all_association_ends() if record_class else ())
         if end in links or end.type is bound_class or end.type in bound_class.all_parents()
         or bound_class in end.type.all_parents()),
        key=lambda end: end.name,
    )
    matches = [end for end in ends if end.name == reference]
    if not matches:
        class_element = get_element_by_id(class_model, reference)
        class_name = (class_element or {}).get("name") or reference
        matches = [end for end in ends if end.type.name == class_name]
    if not matches:
        logger.warning("%s has no association end %r leading to %s; %s",
                       record_class.name if record_class else "A page without a record class", reference, bound_class.name,
                       "the component stays empty" if record_class else "all records are shown")
        return None
    if len(matches) > 1:
        logger.warning("%s reaches %s through several association ends; using %r. Give the ends role names "
                       "to choose another.", record_class.name, bound_class.name, matches[0].name)
    return matches[0]
