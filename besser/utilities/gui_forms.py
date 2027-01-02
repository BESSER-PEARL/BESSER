"""How the elements of a GUI form belong together: its content in order, the label of each input and
the button that submits it."""

from typing import Any, Dict, Iterable, List, Optional, Tuple

from besser.BUML.metamodel.gui import Button, ButtonActionType, Form, InputField, InputFieldType, Text, ViewContainer
from besser.BUML.metamodel.structural import Enumeration
from besser.utilities.utils import display_order_key


# The control of an attribute by its type; any other type is typed into a text box
_CONTROL_BY_TYPE = {
    "int": InputFieldType.Number, "float": InputFieldType.Number, "bool": InputFieldType.Checkbox,
    "date": InputFieldType.Date, "time": InputFieldType.Time, "datetime": InputFieldType.DateTime,
}


def control_for(attribute: Any) -> InputFieldType:
    """The control that suits an attribute: a number field, a date, a tick box, a choice of the values of its
    enumeration. Several values are typed into a text box."""
    attribute_type = getattr(attribute, "type", None)
    if attribute.multiplicity.max > 1:
        return InputFieldType.Text
    if isinstance(attribute_type, Enumeration):
        return InputFieldType.Dropdown
    return _CONTROL_BY_TYPE.get(getattr(attribute_type, "name", None), InputFieldType.Text)


def elements_in_order(elements: Iterable[Any]) -> List[Any]:
    """Elements and their descendants in document order."""
    flat: List[Any] = []
    for element in sorted(elements or [], key=display_order_key):
        flat.append(element)
        if isinstance(element, ViewContainer):
            flat.extend(elements_in_order(element.view_elements))
    return flat


def form_inputs(form: Form) -> List[InputField]:
    """The input fields of a form in the order it shows them; those outside its content come last."""
    placed = [element for element in elements_in_order(form.view_elements) if element in form.inputFields]
    others = sorted((f for f in form.inputFields if f not in placed), key=lambda f: (*display_order_key(f), f.name))
    return placed + others


def submit_button(form: Form) -> Optional[Button]:
    """The button in the content of a form that submits it."""
    return next((element for element in elements_in_order(form.view_elements)
                 if isinstance(element, Button) and element.actionType == ButtonActionType.SubmitForm), None)


def button_actions(button: Button) -> List[Any]:
    """What a button does when it is clicked."""
    return [action for event in getattr(button, "events", None) or () for action in event.actions]


def is_radio_button(field: Any) -> bool:
    """An ``<input type="radio">``: one choice of the group its ``name`` forms."""
    return (
        isinstance(field, InputField) and field.field_type == InputFieldType.RadioGroup
        and str((field.custom_attributes or {}).get("type") or "").lower() == "radio"
    )


def field_labels(elements: Iterable[Any]) -> List[Tuple[Text, InputField]]:
    """Each ``<label>`` with the input it belongs to: the one its ``for`` names, else the next one.
    A radio button may have two: its own, and the one before it, which names its group."""
    ordered = elements_in_order(elements)
    by_key: Dict[str, List[InputField]] = {}
    for field in ordered:
        if isinstance(field, InputField):
            for key in {field.component_id, (field.custom_attributes or {}).get("name"), field.name}:
                if key:
                    by_key.setdefault(str(key), []).append(field)
    pairs: List[Tuple[Text, InputField]] = []
    labelled = set()
    pending = None
    for element in ordered:
        if isinstance(element, Text) and (element.tag_name or "").lower() == "label":
            named = by_key.get(str((element.custom_attributes or {}).get("for") or ""))
            if named is None:
                pending = element
                continue
            if not is_radio_button(named[0]):
                pending = None
            # Radio buttons share a name: each label takes the next one
            field = next((f for f in named if f not in labelled), None)
            if field is not None:
                pairs.append((element, field))
                labelled.add(field)
        elif isinstance(element, InputField):
            if pending is not None and (element not in labelled or is_radio_button(element)):
                pairs.append((pending, element))
                labelled.add(element)
            pending = None
    return pairs
