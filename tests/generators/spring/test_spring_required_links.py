"""An end with at least one object is a mandatory foreign key, and the generated tests save the object it needs."""

import re

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator


def _class(name, *attributes, **settings):
    return Class(name, attributes={Property("id", IntegerType, is_id=True), *attributes}, **settings)


def _link(name, first, second):
    """``first`` and ``second`` are ``(role, class, lower bound, upper bound)``, with ``False`` last for an end
    without a field."""
    return BinaryAssociation(name, {
        Property(role, cls, multiplicity=Multiplicity(low, high), is_navigable=not way or way[0])
        for role, cls, low, high, *way in (first, second)})


def _generate(tmp_path, types, associations, generalizations=()):
    SpringBackendGenerator(DomainModel("Shop", types=set(types), associations=set(associations),
                                       generalizations=set(generalizations)), output_dir=str(tmp_path)).generate()
    return {cls.name: re.findall(r"    @(\w+To\w+.*)\n    @JoinColumn\((.*)\)", next(
        tmp_path.rglob(f"entity/{cls.name}.java")).read_text(encoding="utf-8")) for cls in types}


def _samples(tmp_path, name):
    """The methods that make samples in the generated test of ``name`` -> the objects each one saves first."""
    java = next(tmp_path.rglob(f"{name}ControllerTests.java")).read_text(encoding="utf-8")
    return {method: re.findall(r"entity\.set(\w+)\(saved(\w+)\(\)\)", body)
            for method, body in re.findall(r"private \w+ (sample|saved\w+)\(\).*?\{\n(.*?)\n    \}", java, re.S)}


def test_a_required_end_is_a_mandatory_column(tmp_path):
    customer, purchase, coupon = _class("Customer"), _class("Purchase"), _class("Coupon")
    columns = _generate(tmp_path, [customer, purchase, coupon], [
        _link("Buys", ("customer", customer, 1, 1), ("purchases", purchase, 0, "*")),
        _link("Uses", ("coupon", coupon, 0, 1), ("uses", purchase, 0, "*"))])
    assert columns == {"Customer": [], "Coupon": [], "Purchase": [
        ("ManyToOne(optional = false)", 'name = "customer_id", nullable = false'),
        ("ManyToOne", 'name = "coupon_id"')]}
    assert _samples(tmp_path, "Purchase") == {"sample": [("Customer", "Customer")], "savedCustomer": []}
    assert _samples(tmp_path, "Customer") == {"sample": []}


def test_a_one_to_one_is_stored_by_the_side_that_needs_it(tmp_path):
    """The column was in the table of the account, which nothing requires, as ``account`` comes first."""
    account, subscription = _class("Account"), _class("Subscription")
    assert _generate(tmp_path, [account, subscription], [
        _link("Has", ("account", account, 1, 1), ("subscription", subscription, 0, 1))]) == {
            "Account": [],
            "Subscription": [("OneToOne(optional = false)", 'name = "account_id", nullable = false')]}
    assert '@OneToOne(mappedBy = "account")' in next(tmp_path.rglob("Account.java")).read_text(encoding="utf-8")


def test_two_classes_that_require_each_other_can_be_saved(tmp_path):
    guest, booking = _class("Guest"), _class("Booking")
    columns = _generate(tmp_path, [guest, booking], [
        _link("Contact", ("contact", guest, 1, 1), ("contactOf", booking, 0, "*")),
        _link("Stays", ("booking", booking, 1, 1), ("guests", guest, 0, "*"))])
    assert sorted("nullable" in column for cls in columns.values() for _, column in cls) == [False, True]


def test_a_subclass_in_the_table_of_its_parent_stays_optional(tmp_path):
    """The other payments of that table have no card. Under an abstract parent the subclass has its own table."""
    for abstract, mandatory in ((False, False), (True, True)):
        card, payment, by_card = _class("Card"), _class("Payment", is_abstract=abstract), Class("CardPayment")
        columns = _generate(tmp_path / str(abstract), [card, payment, by_card], [
            _link("Cards", ("card", card, 1, 1), ("payments", by_card, 0, "*"))],
            [Generalization(general=payment, specific=by_card)])
        assert ("nullable = false" in columns["CardPayment"][0][1]) is mandatory


def test_a_column_the_other_class_cannot_fill_stays_optional(tmp_path):
    """A one-way list stores its key in the table of the elements, which have no field to set it with."""
    person, address = _class("Person"), _class("Address")
    assert _generate(tmp_path, [person, address], [
        _link("Homes", ("resident", person, 1, 1, False), ("homes", address, 0, "*"))])["Person"] == [
            ("OneToMany", 'name = "resident_id"')]


def test_a_sample_is_linked_to_a_kind_that_does_not_need_it(tmp_path):
    """An answer belongs to a post, and both an answer and a question are posts: the sample needs a question."""
    post, answer, question = Class("Post", is_abstract=True), Class("Answer"), Class("Question")
    author = _class("Author", Property("name", StringType))
    post.attributes = {Property("id", IntegerType, is_id=True)}
    _generate(tmp_path, [post, answer, question, author], [
        _link("Replies", ("post", post, 1, 1), ("answers", answer, 0, "*")),
        _link("Writes", ("author", author, 1, 1), ("posts", post, 0, "*"))],
        [Generalization(general=post, specific=cls) for cls in (answer, question)])
    assert _samples(tmp_path, "Answer") == {
        "sample": [("Author", "Author"), ("Post", "Question")], "savedAuthor": [],
        "savedQuestion": [("Author", "Author")]}
