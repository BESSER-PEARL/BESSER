"""Class diagrams as draw.io writes them: the shapes of its UML library, compressed pages, and what is no class.

The cells are written here with the style strings of the library; they are not exports of the application.
"""

import base64
import urllib.parse
import zlib
from xml.sax.saxutils import quoteattr

import pytest

from besser.BUML.metamodel.structural import AssociationClass
from besser.BUML.notations.structuralDrawIO import DrawIOError, read_drawio

LANE = "swimlane;fontStyle=1;childLayout=stackLayout;startSize=26;whiteSpace=wrap;html=1;"
ROW = "text;strokeColor=none;align=left;verticalAlign=top;whiteSpace=wrap;html=1;"
HTML = "verticalAlign=top;align=left;overflow=fill;html=1;whiteSpace=wrap;"
TITLE = '<p style="margin:0px;margin-top:4px;text-align:center;">{}</p><hr size="1"/>'
SECTION = '<p style="margin:0px;margin-left:4px;">{}</p>'


def _box(cell_id, value, style=LANE, parent="1", y=0):
    return (f'<mxCell id="{cell_id}" value={quoteattr(value)} style="{style}" vertex="1" parent="{parent}">'
            f'<mxGeometry y="{y}" width="160" height="90" as="geometry"/></mxCell>')


def _line(cell_id, style, source, target, *labels, value=""):
    """A line; each label is ``(place, text)``, the place from -1 (the source) to 1 (the target)."""
    ends = "".join(f' {name}="{end}"' for name, end in (("source", source), ("target", target)) if end)
    texts = "".join(f'<mxCell id="{cell_id}-{x}" value={quoteattr(text)} style="edgeLabel;html=1;" vertex="1" '
                    f'connectable="0" parent="{cell_id}"><mxGeometry x="{x}" relative="1" as="geometry"/></mxCell>'
                    for x, text in labels)
    return (f'<mxCell id="{cell_id}" value={quoteattr(value)} style="{style}" edge="1" parent="1"{ends}>'
            f'<mxGeometry relative="1" as="geometry"/></mxCell>{texts}')


def _graph(*cells):
    return ('<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells)
            + "</root></mxGraphModel>")


def _packed(xml):
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    return base64.b64encode(packer.compress(urllib.parse.quote(xml, safe="").encode()) + packer.flush()).decode()


def _members(model, name):
    return {attribute.name: attribute.type.name for attribute in model.get_class_by_name(name).attributes}


def _ends(association):
    return {(end.type.name, end.multiplicity.min, end.multiplicity.max, end.is_composite) for end in association.ends}


def test_the_class_shapes_of_the_library():
    model, left_out = read_drawio(_graph(
        _box("c", "Customer"), _box("c1", "+ email: string<br>- vip: boolean = false", ROW, "c"),
        _box("c2", "", "line;", "c"), _box("c3", "+ pay(amount: double, when: Date): boolean", ROW, "c"),
        _box("o", TITLE.format("<b>Order</b>") + SECTION.format("+ placed: Date<br/>+ status: Status")
             + '<hr size="1"/>' + SECTION.format("+ cancel()"), HTML),
        _box("p", TITLE.format("<i>&lt;&lt;Interface&gt;&gt;</i><br/><b>Payable</b>") + SECTION.format("+ due: date"),
             HTML),
        _box("s", "«enumeration»<br><b>Status</b>"), _box("s1", "NEW<br>PAID", ROW, "s"), _box("s2", "SENT", ROW, "s"),
        _box("a", "Animal", LANE.replace("fontStyle=1", "fontStyle=3")), _box("r", "Room", "rounded=0;html=1;")))

    assert _members(model, "Customer") == {"email": "str", "vip": "bool"}
    (pay,) = model.get_class_by_name("Customer").methods
    assert {(parameter.name, parameter.type.name) for parameter in pay.parameters} == {("amount", "float"),
                                                                                       ("when", "date")}
    assert _members(model, "Order") == {"placed": "date", "status": "Status"}
    assert {method.name for method in model.get_class_by_name("Order").methods} == {"cancel"}
    assert {literal.name for literal in model.get_type_by_name("Status").literals} == {"NEW", "PAID", "SENT"}
    assert {cls.name for cls in model.get_classes() if cls.is_abstract} == {"Payable", "Animal"}
    assert model.get_class_by_name("Room")
    assert left_out == ["read as abstract classes: interface Payable"]


def test_lines_and_their_labels():
    def read(style, *labels, value=""):
        model, _ = read_drawio(_graph(_box("a", "A"), _box("a1", "+ x: int", ROW, "a"), _box("b", "B"),
                                      _line("e", style, "a1", "b", *labels, value=value)))
        return model

    # A line without a word about its arrow: draw.io's default connector. It was dropped without a word.
    (plain,) = read("html=1;", (0, "places"), (-0.9, "1"), (0.9, "0..*")).associations
    assert plain.name == "places" and _ends(plain) == {("A", 1, 1, False), ("B", 0, 9999, False)}
    (whole,) = read("endArrow=open;startArrow=diamondThin;startFill=1;edgeStyle=orthogonalEdgeStyle;",
                    (1, "0..*"), (0.8, "parts"), value="Holds").associations
    assert whole.name == "Holds" and _ends(whole) == {("A", 1, 1, True), ("B", 0, 9999, False)}
    assert {end.name for end in whole.ends} == {"A", "parts"}
    (crows_feet,) = read("endArrow=ERzeroToMany;startArrow=ERmandOne;").associations
    assert _ends(crows_feet) == {("A", 1, 1, False), ("B", 0, 9999, False)}
    for style in ("endArrow=block;endFill=0;", "endArrow=block;endFill=0;dashed=1;"):
        (generalization,) = read(style).generalizations
        assert (generalization.specific.name, generalization.general.name) == ("A", "B")


@pytest.mark.parametrize("label, role, least, most", [
    ("books", "books", 0, 9999), ("name", "name", 0, 9999), ("books2", "books2", 0, 9999),
    ("2..5", "Book", 2, 5), ("books [2..5]", "books", 2, 5), ("books 2..5", "books", 2, 5)])
def test_a_role_at_a_crows_foot_end_keeps_its_multiplicity(label, role, least, most):
    """The role took the place of the crow's foot: the end was read as 1..1."""
    model, _ = read_drawio(_graph(_box("a", "Author"), _box("b", "Book"), _line(
        "e", "startArrow=ERmandOne;endArrow=ERzeroToMany;", "a", "b", (0.8, label))))
    (association,) = model.associations
    assert {(end.name, end.multiplicity.min, end.multiplicity.max) for end in association.ends} == {
        ("Author", 1, 1), (role, least, most)}


@pytest.mark.parametrize("title, is_abstract", [
    ("Shape {abstract}", True), ("Shape<br>{Abstract}", True), ("{abstract}<br>Shape", True), ("<i>Shape</i>", True),
    ("<b><em>Shape</em></b>", True), ('<span style="font-style: italic;">Shape</span>', True),
    ("&lt;&lt;entity&gt;&gt; <i>Shape</i>", True), ("<i>&lt;&lt;entity&gt;&gt;</i><br>Shape", False), ("Shape", False)])
def test_an_abstract_class_is_marked_by_a_property_or_by_italics_of_its_text(title, is_abstract):
    model, left_out = read_drawio(_graph(_box("a", title), _box("a1", "+ <i>area(): int</i>", ROW, "a")))
    (shape,) = model.get_classes()
    assert (shape.name, shape.is_abstract) == ("Shape", is_abstract)
    assert not any("abstract" in message for message in left_out)


def test_a_line_to_a_line_is_an_association_class():
    model, _ = read_drawio(_graph(_box("a", "Student"), _box("b", "Course"), _box("c", "Grade"),
                                  _box("c1", "points: int", ROW, "c"), _line("e", "endArrow=none;", "a", "b"),
                                  _line("f", "endArrow=none;dashed=1;", "c", "e")))
    grade = model.get_class_by_name("Grade")
    assert isinstance(grade, AssociationClass)
    assert {end.type.name for end in grade.association.ends} == {"Student", "Course"}


def test_what_is_no_class_is_named():
    model, left_out = read_drawio(_graph(
        _box("f", "Billing", "swimlane;html=1;"), _box("i", "Invoice", LANE, "f"),
        _box("w", "until May", "text;", "f"), _box("t", "Shop model", "text;"),
        _box("n", "Ask Ben about this", "shape=note;"), _line("e", "endArrow=none;", "i", "", (0, "belongs to")),
        _box("d", "Draft"), _line("g", "endArrow=open;dashed=1;", "d", "i")))
    assert {cls.name for cls in model.get_classes()} == {"Invoice", "Draft"}
    assert left_out == ["Frames were left out, the classes in them are in the model: Billing",
                        "Shapes that are no class were left out: until May, Shop model, Ask Ben about this",
                        "Lines that do not connect two classes were left out: belongs to",
                        "dependencies were left out: Draft to Invoice"]


def test_every_page_is_read_compressed_or_not():
    text = (f'<mxfile><diagram name="1">{_packed(_graph(_box("a", "Año")))}</diagram>'
            f'<diagram name="2">{_graph(_box("a", "B"))}</diagram><diagram name="Old">###</diagram></mxfile>')
    model, left_out = read_drawio(text)
    assert {cls.name for cls in model.get_classes()} == {"Año", "B"}
    assert left_out == ["Pages that cannot be read were left out: Old"]


def test_a_shape_with_its_own_properties():
    model, _ = read_drawio(_graph(f'<UserObject label="Product" id="p" owner="Ana"><mxCell style="{LANE}" vertex="1" '
                                  'parent="1"/></UserObject>', _box("p1", "sku: string", ROW, "p")))
    assert _members(model, "Product") == {"sku": "str"}


@pytest.mark.parametrize("text, reason", [
    ("", "not a draw.io drawing"), ("<html/>", "begins with <html>"), ("<mxfile/>", "No class"),
    (_graph(_box("t", "a title", "text;")), "No class"),
    ('<!DOCTYPE x [<!ENTITY a SYSTEM "file:///etc/passwd">]><mxfile>&a;</mxfile>', "DOCTYPE"),
    ("<mxfile>" + f"<diagram>{_packed(_graph('<x/>' * 1024 * 1024))}</diagram>" * 3 + "</mxfile>", "too large"),
])
def test_a_file_that_is_no_class_diagram_is_refused_with_the_reason(text, reason):
    with pytest.raises(DrawIOError, match=reason):
        read_drawio(text)
