"""An exported object model keeps every object and every value.

A duration slot was written without quotes (``dur=1 day, 2:03:04``), so the file could not be
read again, and two objects such as ``Alice`` and ``alice`` were written to one variable, so
the second one replaced the first.
"""
import datetime
import enum
import runpy
from decimal import Decimal
from fractions import Fraction

import pytest

from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import (
    AnyType, BinaryAssociation, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, Multiplicity,
    Property, StringType, TimeDeltaType,
)
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    class_buml_to_json, json_to_buml_project, object_buml_to_json, parse_buml_content, project_to_json,
)


def _run(domain, objects, tmp_path):
    path = tmp_path / "model.py"
    domain_model_to_code(domain, str(path), objectmodel=objects)
    return runpy.run_path(str(path)), path.read_text(encoding="utf-8")


def _through_the_editor(domain, objects, tmp_path):
    path = tmp_path / "project.py"
    project_to_code(Project(name="P", models=[domain, objects]), str(path))
    project = ProjectInput.model_validate(project_to_json(path.read_text(encoding="utf-8")))
    [result] = [model for model in json_to_buml_project(project).models if isinstance(model, ObjectModel)]
    return result


def _slot_values(object_model):
    return {obj.name_: {slot.attribute.name: slot.value.value for slot in obj.slots} for obj in object_model.objects}


@pytest.mark.parametrize("duration", [
    datetime.timedelta(days=1, hours=2, minutes=3, seconds=4), datetime.timedelta(hours=1, minutes=30),
    datetime.timedelta(0), datetime.timedelta(hours=-5),
], ids=str)
def test_a_duration_is_kept(duration, tmp_path):
    task = Class(name="Task", attributes={Property(name="takes", type=TimeDeltaType)})
    domain = DomainModel(name="Plan", types={task})
    objects = ObjectModel(name="Today", objects={task("wash").attributes(takes=duration).build()})
    expected = {"wash": {"takes": duration}}

    ran, content = _run(domain, objects, tmp_path)
    shown = object_buml_to_json(content, class_buml_to_json(parse_buml_content(content)))

    assert _slot_values(ran["object_model"]) == expected
    assert [row["value"] for node in shown["nodes"] for row in node["data"]["attributes"]] == [str(duration)]
    assert _slot_values(_through_the_editor(domain, objects, tmp_path)) == expected


def test_a_duration_below_a_second_is_written_in_full(tmp_path):
    duration = datetime.timedelta(seconds=1, microseconds=250)
    task = Class(name="Task", attributes={Property(name="takes", type=TimeDeltaType)})
    objects = ObjectModel(name="Today", objects={task("wash").attributes(takes=duration).build()})

    ran, _ = _run(DomainModel(name="Plan", types={task}), objects, tmp_path)

    assert _slot_values(ran["object_model"]) == {"wash": {"takes": duration}}


def test_default_values_are_written_as_python(tmp_path):
    """A date or an enumeration literal was written as its text form."""
    color = Enumeration(name="Color", literals={EnumerationLiteral("RED"), EnumerationLiteral("BLUE")})
    [red] = [literal for literal in color.literals if literal.name == "RED"]
    values = {"day": datetime.date(2026, 1, 2), "takes": datetime.timedelta(hours=1), "count": 3, "text": 'a "b"'}
    task = Class(name="Task", attributes={
        Property(name="day", type=DateType, default_value=values["day"]),
        Property(name="takes", type=TimeDeltaType, default_value=values["takes"]),
        Property(name="count", type=AnyType, default_value=values["count"]),
        Property(name="text", type=StringType, default_value=values["text"]),
        Property(name="color", type=color, default_value=red),
    })

    ran, content = _run(DomainModel(name="Plan", types={task, color}), None, tmp_path)

    for model in (ran["domain_model"], parse_buml_content(content)):
        defaults = {attr.name: attr.default_value for attr in model.get_class_by_name("Task").attributes}
        assert defaults.pop("color").name == "RED"
        assert defaults == values


def test_a_value_without_a_python_form_is_refused(tmp_path):
    """It was written as its text form, which gave a file that could not be read."""
    box = Class(name="Box", attributes={Property(name="content", type=AnyType)})
    objects = ObjectModel(name="Boxes", objects={box("first").attributes(content=object).build()})

    with pytest.raises(ValueError, match="cannot be written to B-UML code"):
        _run(DomainModel(name="Boxes", types={box}), objects, tmp_path)


class _Level(enum.IntEnum):
    HIGH = 3


class _Measure(float):
    """Prints as ``numpy.float64`` does."""

    def __repr__(self):
        return f"np.float64({float(self)})"


NUMBERS = {
    "float-subclass": (lambda: _Measure(1.5), 1.5), "int-enum": (lambda: _Level.HIGH, 3),
    "decimal": (lambda: Decimal("1.5"), 1.5), "fraction": (lambda: Fraction(3, 2), 1.5),
    "bool": (lambda: True, True),
    "np.float64": (lambda: pytest.importorskip("numpy").float64(1.5), 1.5),
    "np.float32": (lambda: pytest.importorskip("numpy").float32(1.5), 1.5),
    "np.int64": (lambda: pytest.importorskip("numpy").int64(4), 4),
    "np.bool": (lambda: pytest.importorskip("numpy").bool_(True), True),
}


@pytest.mark.parametrize("name", NUMBERS)
def test_a_number_of_another_type_is_written_as_the_plain_number(name, tmp_path):
    """A number whose ``repr`` is not a literal was refused, although its text was one."""
    make, expected = NUMBERS[name]
    box = Class(name="Box", attributes={Property(name="size", type=AnyType, default_value=make())})
    objects = ObjectModel(name="Boxes", objects={box("first").attributes(size=make()).build()})

    ran, content = _run(DomainModel(name="Boxes", types={box}), objects, tmp_path)

    [attribute] = ran["domain_model"].get_class_by_name("Box").attributes
    [attribute_read] = parse_buml_content(content).get_class_by_name("Box").attributes
    for value in (_slot_values(ran["object_model"])["first"]["size"], attribute.default_value,
                  attribute_read.default_value):
        assert (type(value), value) == (type(expected), expected)


@pytest.mark.parametrize("name", ["float-subclass", "int-enum", "np.float64"])
def test_a_range_bound_of_another_type_is_written_as_the_plain_number(name, tmp_path):
    """The bound was written with its ``repr``: ``name 'np' is not defined``."""
    make, expected = NUMBERS[name]
    box = Class(name="Box", attributes={Property(name="size", type=FloatType, min_value=make(), max_value=make())})

    ran, _ = _run(DomainModel(name="Boxes", types={box}), None, tmp_path)

    [attribute] = ran["domain_model"].get_class_by_name("Box").attributes
    assert (attribute.min_value, attribute.max_value) == (expected, expected)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), _Measure("inf"), Decimal("NaN"), Decimal("Infinity")],
                         ids=str)
def test_a_number_without_a_literal_is_refused(value, tmp_path):
    box = Class(name="Box", attributes={Property(name="size", type=AnyType, default_value=value)})

    with pytest.raises(ValueError, match="cannot be written to B-UML code"):
        _run(DomainModel(name="Boxes", types={box}), None, tmp_path)


@pytest.mark.parametrize("names", [("Alice", "alice"), ("x y", "x-y"), ("bob", "carol")], ids="/".join)
def test_objects_whose_names_give_the_same_variable_are_all_kept(names, tmp_path):
    person = Class(name="Person", attributes={Property(name="nick", type=StringType)})
    knows = BinaryAssociation(name="knows", ends={
        Property(name="known_by", type=person, multiplicity=Multiplicity(0, "*")),
        Property(name="knows", type=person, multiplicity=Multiplicity(0, "*")),
    })
    domain = DomainModel(name="People", types={person}, associations={knows})
    first, second = (person(name).attributes(nick=name.upper() + name).build() for name in names)
    first.knows = second
    objects = ObjectModel(name="Friends", objects={first, second})

    ran, _ = _run(domain, objects, tmp_path)

    for result in (ran["object_model"], _through_the_editor(domain, objects, tmp_path)):
        assert _slot_values(result) == {name: {"nick": name.upper() + name} for name in names}
        [link] = result.links
        assert {end.association_end.name: end.object.name_ for end in link.connections} == {"known_by": names[0], "knows": names[1]}


def test_an_object_does_not_take_the_variable_of_a_class(tmp_path):
    """The object ``box`` was written to ``box_obj``, the name of the class it is made from."""
    box = Class(name="box_obj", attributes={Property(name="size", type=StringType)})
    objects = ObjectModel(name="Boxes", objects={
        box("box").attributes(size="S").build(), box("crate").attributes(size="L").build()})

    ran, _ = _run(DomainModel(name="Boxes", types={box}), objects, tmp_path)

    assert _slot_values(ran["object_model"]) == {"box": {"size": "S"}, "crate": {"size": "L"}}
