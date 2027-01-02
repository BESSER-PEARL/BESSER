"""What the table's Add/Edit dialog offers and sends: only what the backend can store without a side effect."""
import json

import pytest

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import Table
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.react import ReactGenerator


TABLE_APP = ({"A": [("x", "str")]}, {"P": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-A"}}]})


def _end(name, cls, low, high):
    return Property(name=name, type=cls, multiplicity=Multiplicity(low, high))


def _chart(domain, class_name):
    return _table(domain, class_name)["chart"]


def _table(domain, class_name):
    cls = domain.get_class_by_name(class_name)
    table = Table(name="t", action_buttons=True, data_binding=DataBinding(domain_concept=cls), component_id="t")
    gui = GUIModel(name="G", package="", versionCode="1", versionName="1", description="", modules={
        Module(name="M", screens={Screen(name="S", description="S", view_elements={table}, is_main_page=True)})})
    payload = json.loads(ReactGenerator(model=domain, gui_model=gui)._build_generation_context()["components_json"])
    return payload["pages"][0]["components"][0]


@pytest.mark.parametrize("opposite, chosen_here", [((1, 1), False), ((0, 1), True), ((0, "*"), True)])
@pytest.mark.parametrize("minimum", [0, 1])
def test_a_form_does_not_take_records_from_their_owner(opposite, chosen_here, minimum):
    """Ticking a line of order A while adding order B moved it to B without a word, and an order with 1..*
    lines could not be added at all while no line was free."""
    order, line = (Class(name=name, attributes={Property(name="code", type=StringType)}) for name in ("Order", "Line"))
    lines = BinaryAssociation(name="lines", ends={_end("order", order, *opposite), _end("lines", line, minimum, "*")})
    domain = DomainModel(name="Shop", types={order, line}, associations={lines})

    assert ("lines" in [column["field"] for column in _chart(domain, "Order")["formColumns"]]) is chosen_here
    # The line still names its order
    assert "order" in [column["field"] for column in _chart(domain, "Line")["formColumns"]]


@pytest.mark.parametrize("with_association", [True, False])
def test_an_abstract_class_offers_only_what_its_routes_do(with_association):
    """Add on the Person page always answered "Method Not Allowed". Without an association two subclasses can both
    have the record 1: Edit and Remove say which one is meant."""
    person = Class(name="Person", is_abstract=True, attributes={Property(name="name", type=StringType)})
    student, teacher, club = Class(name="Student"), Class(name="Teacher"), Class(name="Club")
    domain = DomainModel(name="School", types={person, student, teacher, club}, generalizations={
        Generalization(general=person, specific=student), Generalization(general=person, specific=teacher)},
        associations={BinaryAssociation(name="members", ends={
            _end("members", person, 0, "*"), _end("clubs", club, 0, "*")})} if with_association else set())

    table = _table(domain, "Person")
    chart = table["chart"]
    assert (chart["canCreate"], chart["actionButtons"]) == (False, True)
    assert table["data_binding"].get("row_type_field") == (None if with_association else "type")
    assert "canCreate" not in _chart(domain, "Student") and _chart(domain, "Student")["actionButtons"]


def test_an_empty_optional_value_of_a_link_is_sent_as_null(build_app, run_ts, ts_function, ts_modules):
    """An empty optional date of an enrollment was sent as "" and refused, an empty optional grade became 0."""
    level = Enumeration(name="Level", literals={EnumerationLiteral(name="A")})
    student, course = (Class(name=name, attributes={Property(name="name", type=StringType)})
                       for name in ("Student", "Course"))
    enrolled = BinaryAssociation(name="enrolled", ends={_end("students", student, 0, "*"), _end("courses", course, 0, "*")})
    enrollment = AssociationClass(name="Enrollment", association=enrolled, attributes={
        Property(name="grade", type=FloatType, is_optional=True), Property(name="until", type=DateType, is_optional=True),
        Property(name="note", type=StringType, is_optional=True), Property(name="level", type=level, is_optional=True),
        Property(name="paid", type=BooleanType, is_optional=True), Property(name="active", type=BooleanType),
        Property(name="year", type=IntegerType)})
    domain = DomainModel(name="School", types={student, course, enrollment, level}, associations={enrolled})
    column = next(c for c in _chart(domain, "Student")["formColumns"] if c["field"] == "courses")
    fields = {field["name"]: field for field in column["association_class"]["fields"]}
    assert {name for name, field in fields.items() if field.get("nullable")} == {"grade", "until", "note", "level", "paid"}

    app = build_app(*TABLE_APP)
    table = app.file("components", "table", "TableComponent.tsx")
    coerce = (ts_modules(app, "components/runtime/formData.ts").replace("export ", "")
              + ts_function(table, "  const coerceLinkAttrValue = ("))
    values = [["grade", ""], ["until", ""], ["note", ""], ["level", ""], ["grade", 0], ["grade", "1.5"], ["year", ""],
              ["until", "2026-01-02"], ["year", "2026.5"], ["grade", "1,5"], ["paid", ""], ["paid", False], ["paid", True], ["active", ""], ["paid", None]]
    sent = run_ts(f"{coerce}\nconst fields: any = {json.dumps(fields)};\n"
                  f"console.log(JSON.stringify({json.dumps(values)}.map(([name, value]: any) => "
                  "({ sent: coerceLinkAttrValue(fields[name], value) }))));")
    # A value without a key is not in the request, so the backend applies its default
    assert sent == [{"sent": None}, {"sent": None}, {"sent": None}, {"sent": None}, {"sent": 0}, {"sent": 1.5}, {},
                    {"sent": "2026-01-02"}, {"sent": "2026.5"}, {"sent": "1,5"},
                    # Stored without an answer it stays so; the box of a new link that nobody ticked is "no"
                    {"sent": None}, {"sent": False}, {"sent": True}, {"sent": False}, {"sent": False}]


def test_a_row_opens_the_page_of_its_record(build_app, run_ts, ts_function):
    app = build_app(*TABLE_APP)
    table = app.file("components", "table", "TableComponent.tsx")
    links = table[table.index("const getNestedValue = "):table.index("// Selection follows the record")]
    record_path = app.file("components", "runtime", "recordPath.ts")
    code = (f"{record_path}\n{links}\nconst open = (options: any, rowKeyFields: string[], row: any) => {{\n  const rowTypeField = undefined;\n"
            '  const resolvedOptions = { rowLink: "", rowScreenPath: "", ...options };\n'
            f"{ts_function(table, '  const rowTarget = (')}\n  return rowTarget(row) ?? null;\n}};\n"
            'console.log(JSON.stringify([open({ rowScreenPath: "/order" }, ["id"], { id: 7 }),'
            'open({ rowScreenPath: "/enrollment" }, ["courses_id", "élèves_id"], { "élèves_id": 2, courses_id: "A/1" }),'
            'open({ rowLink: "/by/{élan}" }, ["id"], { id: 7, "élan": "a b" }), open({}, ["id"], { id: 7 })]));')
    assert run_ts(code) == ["/order/7", "/enrollment/A%2F1/2", "/by/a%20b", None]


def test_the_dialog_sends_a_number_as_typed_or_leaves_it_out(build_app, ts_modules, run_ts):
    """1,5 was saved as 1, 1e3 as 1 and an empty number as 0, without a message."""
    app = build_app(*TABLE_APP)
    table = app.file("components", "table", "TableComponent.tsx")
    start = table.index("const typed = String(value ?? '');")
    branch = table[start:table.index("} else if", start)]
    cases = [["int", "12"], ["int", "1e3"], ["int", "1,5"], ["int", "2.5"], ["float", "1.5"], ["float", "1,5"],
             ["int", 0], ["float", ""], ["int", None]]
    sent = run_ts(ts_modules(app, "components/runtime/formData.ts") + f"""
console.log(JSON.stringify({json.dumps(cases)}.map(([type, value]: any) => {{
  const col: any = {{ type, field: "n" }}, processedValues: any = {{}};
  {branch}
  return processedValues;
}})));""")
    assert sent == [{"n": 12}, {"n": 1000}, {"n": "1,5"}, {"n": "2.5"}, {"n": 1.5}, {"n": "1,5"}, {"n": 0}, {}, {}]
    assert "parseInt" not in table and "= parseFloat(value)" not in table
