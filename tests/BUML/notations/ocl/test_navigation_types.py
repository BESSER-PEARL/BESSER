"""``x.name`` is looked up on the type of ``x``, in both visitors.

The lookup fell back to the constraint's context class even when the type of ``x`` was known, so
``self.dept.age`` was bound to ``Employee.age``; the type of a cast was not known, so a valid
``self.oclAsType(Manager).bonus`` was refused; and an inner iterator removed the outer one of the
same name.
"""

import pytest
from antlr4 import CommonTokenStream, InputStream

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.BUML.notations.ocl import parse_ocl
from besser.BUML.notations.ocl.BOCLLexer import BOCLLexer
from besser.BUML.notations.ocl.BOCLParser import BOCLParser
from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError
from besser.BUML.notations.ocl.visitor import BOCLVisitorImpl


@pytest.fixture(scope="module")
def company():
    """Department <- Employee (dept / emps), Employee -> Employee (reports / boss), Manager(bonus) is an Employee."""
    department = Class("Department", attributes={Property("title", StringType), Property("budget", FloatType)})
    employee = Class("Employee", attributes={Property("age", IntegerType)})
    manager = Class("Manager", attributes={Property("bonus", FloatType)})
    works_in = BinaryAssociation("WorksIn", ends={
        Property("dept", department), Property("emps", employee, multiplicity=Multiplicity(0, "*")),
    })
    reports_to = BinaryAssociation("ReportsTo", ends={
        Property("boss", employee, multiplicity=Multiplicity(0, 1)),
        Property("reports", employee, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel("Company", types={department, employee, manager}, associations={works_in, reports_to},
                       generalizations={Generalization(general=employee, specific=manager)})


def _parse_ocl(text, model):
    return parse_ocl(text, model).ast


def _parse_for_evaluation(text, model):
    """As ``bocl.OCLWrapper`` does, with the base visitor."""
    context = model.get_class_by_name(text.split()[1])
    tree = BOCLParser(CommonTokenStream(BOCLLexer(InputStream(text)))).oclFile()
    return BOCLVisitorImpl(model, None, context).visit(tree)


@pytest.fixture(params=[_parse_ocl, _parse_for_evaluation])
def parse(request):
    return request.param


@pytest.mark.parametrize("body, receiver", [
    ("self.dept.age > 3", "Department"),
    ("self.dept.title.age > 3", "str"),
    ("self.reports->forAll(e | e.dept.age > 3)", "Department"),
    ("self.reports->collect(e | e.dept)->forAll(d | d.age > 3)", "Department"),
    ("self.dept.emps->first().dept.age > 3", "Department"),
])
def test_a_property_the_receiver_does_not_have_is_refused(company, parse, body, receiver):
    with pytest.raises(BOCLSyntaxError) as error:
        parse(f"context Employee inv: {body}", company)

    assert str(error.value).startswith("Property 'age' not found in context 'Employee'")
    assert f"'{receiver}'" in str(error.value)
    assert error.value.missing_element == f"{receiver}.age"


@pytest.mark.parametrize("text", [
    "context Employee inv: self.oclAsType(Manager).bonus > 0",
    "context Department inv: self.emps->forAll(e | e.oclAsType(Manager).bonus > 0)",
    "context Department inv: self.emps->first().age > 3",
    "context Department inv: self.emps->select(e | e.age > 3)->last().age > 3",
    "context Department inv: self.emps->collect(e | e.boss)->forAll(b | b.age > 3)",
    "context Department inv: self.emps->collect(e | e.dept)->forAll(d | d.budget > 3)",
])
def test_a_property_of_the_receiver_is_found(company, parse, text):
    parse(text, company)


def test_an_inner_iterator_hides_the_outer_one_only_in_its_body(company, parse):
    parse("context Department inv: self.emps->forAll(e | e.reports->forAll(e | e.age > 1) and e.age > 2)", company)


def test_a_receiver_of_unknown_type_still_uses_the_context_class(company, parse):
    """A method's return type is not looked up, so nothing better is known."""
    parse("context Employee inv: self.mentor().age > 3", company)
