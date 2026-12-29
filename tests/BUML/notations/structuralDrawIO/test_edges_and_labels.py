"""How Draw.io edges and their labels become associations.

The diagrams are written here from the style strings of Draw.io's UML shape
library; they are not exports of the application.
"""

import re
from xml.sax.saxutils import quoteattr

import pytest

from besser.BUML.notations.structuralDrawIO import structural_drawio_to_buml

ORTHOGONAL = "edgeStyle=orthogonalEdgeStyle;rounded=0;"
WHOLE_AT_SOURCE = "endArrow=open;html=1;endSize=12;startArrow=diamondThin;startSize=14;startFill=1;"
WHOLE_AT_TARGET = "endArrow=diamondThin;endFill=1;endSize=24;html=1;"


def _swimlane(cell_id, name):
    return (f'<mxCell id="{cell_id}" value="{name}" style="swimlane;fontStyle=1;" vertex="1" parent="1"/>'
            f'<mxCell id="{cell_id}a" value="+ id: int" style="text;" vertex="1" parent="{cell_id}"/>')


def _html_shape(cell_id, name):
    value = (f'<p style="margin:0px;margin-top:4px;text-align:center;"><b>{name}</b></p><hr size="1"/>'
             '<p style="margin:0px;margin-left:4px;">+ id: int</p>')
    return (f'<mxCell id="{cell_id}" value={quoteattr(value)} vertex="1" parent="1" '
            'style="verticalAlign=top;align=left;overflow=fill;html=1;"/>')


def _association(tmp_path, style, label=None, shape=_swimlane):
    """Import ``Order --edge--> Line`` and return its ``(order_end, line_end)``. ``label`` sits at the target."""
    label_cell = "" if label is None else (
        f'<mxCell id="l" value={quoteattr(label)} style="edgeLabel;html=1;" vertex="1" parent="e">'
        '<mxGeometry x="0.9" relative="1" as="geometry"/></mxCell>')
    path = tmp_path / "model.drawio"
    path.write_text(
        '<mxfile><diagram><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        + shape("o", "Order") + shape("i", "Line")
        + f'<mxCell id="e" style="{style}" edge="1" parent="1" source="o" target="i"/>' + label_cell
        + "</root></mxGraphModel></diagram></mxfile>", encoding="utf-8")
    (association,) = structural_drawio_to_buml(str(path)).associations
    ends = {end.type.name: end for end in association.ends}
    return ends["Order"], ends["Line"]


@pytest.mark.parametrize("shape", [_swimlane, _html_shape])
@pytest.mark.parametrize("routing", ["", ORTHOGONAL])
@pytest.mark.parametrize("style, whole", [
    (WHOLE_AT_SOURCE, "Order"),
    (WHOLE_AT_TARGET, "Line"),
    ("endArrow=none;startArrow=diamondThin;startFill=1;", "Order"),
    ("endArrow=open;endFill=1;startArrow=diamondThin;startFill=1;", "Order"),
    ("endArrow=none;startArrow=diamondThin;", "Order"),
])
def test_filled_diamond_is_a_composition(tmp_path, style, whole, routing, shape):
    """With orthogonal routing a diamond at the target became a one-way association, and
    with ``endArrow=none`` the edge was added twice: "cannot have two association ends with the same name"."""
    ends = _association(tmp_path, style + routing, shape=shape)
    assert {end.type.name for end in ends if end.is_composite} == {whole}
    assert all(end.is_navigable for end in ends)


@pytest.mark.parametrize("routing", ["", ORTHOGONAL])
@pytest.mark.parametrize("style", [
    "endArrow=open;html=1;startArrow=diamondThin;startFill=0;",
    "endArrow=none;startArrow=diamondThin;startFill=0;",
])
def test_empty_diamond_is_not_a_composition(tmp_path, style, routing):
    order, line = _association(tmp_path, style + routing)
    assert not order.is_composite and not line.is_composite
    assert order.is_navigable and line.is_navigable


@pytest.mark.parametrize("style, navigable", [
    ("endArrow=block;endFill=1;html=1;" + ORTHOGONAL, (False, True)),
    ("endArrow=none;endFill=1;html=1;" + ORTHOGONAL, (True, True)),
    ("endArrow=block;startArrow=block;endFill=1;startFill=1;" + ORTHOGONAL, (True, True)),
])
def test_orthogonal_plain_and_one_way_associations(tmp_path, style, navigable):
    """The last two matched both the one-way and the plain case, and raised a duplicate end name."""
    order, line = _association(tmp_path, style)
    assert (order.is_navigable, line.is_navigable) == navigable


@pytest.mark.parametrize("style", [
    "endArrow=none;html=1;", "endArrow=block;endFill=1;html=1;" + ORTHOGONAL, WHOLE_AT_SOURCE,
])
@pytest.mark.parametrize("label, name, multiplicity", [
    ("lines [0..*]", "lines", (0, 9999)),
    ("lines [*]", "lines", (0, 9999)),
    ("lines [1..n]", "lines", (1, 9999)),
    ("lines [2]", "lines", (2, 2)),
    ("lines", "lines", (1, 1)),
    ("[1..*]", "Line", (1, 9999)),
    ("0..n", "Line", (0, 9999)),
    ("*", "Line", (0, 9999)),
    ("<b>0..1</b>", "Line", (0, 1)),
])
def test_labels_read_the_same_on_every_kind_of_edge(tmp_path, style, label, name, multiplicity):
    """On a composition ``lines [0..*]`` raised ``invalid literal for int()`` and ``[*]``
    ``UnboundLocalError``; a formatted ``<b>0..1</b>`` became the name of the end."""
    _, line = _association(tmp_path, style, label)
    assert line.name == name
    assert (line.multiplicity.min, line.multiplicity.max) == multiplicity


EVERY_KIND_OF_EDGE = pytest.mark.parametrize("style", [
    "endArrow=none;html=1;", "endArrow=block;endFill=1;html=1;" + ORTHOGONAL,
    "endArrow=open;html=1;startArrow=diamondThin;startFill=0;", WHOLE_AT_SOURCE,
])


@EVERY_KIND_OF_EDGE
@pytest.mark.parametrize("label, name, multiplicity", [
    ("0..N", "Line", (0, 9999)),
    ("lines [1..N]", "lines", (1, 9999)),
    ("0..*&nbsp;", "Line", (0, 9999)),
    ("&nbsp;1..*", "Line", (1, 9999)),
    ("lines&nbsp;[0..*]", "lines", (0, 9999)),
    ("&nbsp;", "Line", (1, 1)),
])
def test_capital_n_and_non_breaking_spaces_in_labels(tmp_path, style, label, name, multiplicity):
    """``0..N`` and ``0..*&nbsp;`` became the name of the end, with multiplicity 1."""
    _, line = _association(tmp_path, style, label)
    assert line.name == name
    assert (line.multiplicity.min, line.multiplicity.max) == multiplicity


@EVERY_KIND_OF_EDGE
@pytest.mark.parametrize("label", ["N", "M", "<b>N</b>", "[N]", "[M]"])
def test_an_n_or_m_at_an_end_is_many(tmp_path, style, label):
    """A bare ``N`` or ``M`` became the name of the association, and the end had multiplicity 1."""
    order, line = _association(tmp_path, style, label)
    assert (line.name, line.multiplicity.min, line.multiplicity.max) == ("Line", 0, 9999)
    assert line.owner.name == "Order_Line"


@EVERY_KIND_OF_EDGE
@pytest.mark.parametrize("label", ["Manages", "NM", "Many", "Near"])
def test_a_longer_word_with_a_capital_at_an_end_names_the_association(tmp_path, style, label):
    _, line = _association(tmp_path, style, label)
    assert (line.owner.name, line.multiplicity.max) == (label, 1)


@EVERY_KIND_OF_EDGE
@pytest.mark.parametrize("label", ["0..x", "0..", "1,*", "**"])
def test_label_that_starts_like_a_multiplicity_but_is_not_one_is_named(tmp_path, style, label):
    """Without a space in it, such a label became the name of the end, with multiplicity 1."""
    with pytest.warns(UserWarning, match=re.escape(f'"{label}"')):
        _, line = _association(tmp_path, style, label)
    assert line.name == "Line"


def test_character_references_in_a_class(tmp_path):
    """A type written ``int&nbsp;`` was read as text, and the class was called ``Order&nbsp;``."""
    path = tmp_path / "model.drawio"
    path.write_text(
        '<mxfile><diagram><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        + _swimlane("o", "Order&amp;nbsp;").replace("id: int", "id: int&amp;nbsp;")
        + "</root></mxGraphModel></diagram></mxfile>", encoding="utf-8")
    (order,) = structural_drawio_to_buml(str(path)).get_classes()
    assert order.name == "Order"
    assert [(a.name, a.type.name) for a in order.attributes] == [("id", "int")]
