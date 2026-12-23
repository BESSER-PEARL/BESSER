"""Association classes as generators need them: a class with an ordinary link to each class it connects."""

import copy
from collections.abc import Collection

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Multiplicity, Property, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.python_names import is_reserved_word

#: What a lower-case class name and an ``s`` can spell that a generated class cannot use: keywords of Java
#: (``Throw``) and the manager of a Django model (``Object``).
_NOT_A_LIST_NAME = frozenset({"extends", "implements", "this", "throws", "objects"})


class LinkAssociation(BinaryAssociation):
    """The many-to-one association from an association class to one of the classes it links.

    An association class ``Enrollment`` on ``Student.courses`` -- ``Course.students`` has two. In the one to ``Student``:

    Attributes:
        link_class (AssociationClass): ``Enrollment``.
        end (Property): ``Course.students``, the end of the original association that ``role`` stands for.
        role (Property): ``Enrollment.students``: the one student of a link, required. It is the composite end,
            because a link is deleted with either object it links.
        rows (Property): ``Student.enrollments``, the links of a student.
        other (LinkAssociation): The association from ``Enrollment`` to ``Course``.
        is_unique (bool): Whether an object has one link at most, because the opposite end holds one object.
    """

    def __init__(self, name: str, link_class: AssociationClass, end: Property, role_name: str, rows_name: str):
        association = link_class.association
        self.link_class = link_class
        self.end = end
        self.other: LinkAssociation = None
        self.is_unique = next(other for other in association.ends if other is not end).multiplicity.max == 1
        self.role = Property(role_name, end.type, multiplicity=Multiplicity(1, 1), is_composite=True,
                             timestamp=end.timestamp, metadata=end.metadata)
        self.role.traced_as, self.traced_as = end, association
        self.rows = Property(rows_name, link_class, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY),
                             timestamp=end.timestamp)
        super().__init__(name, {self.role, self.rows}, timestamp=association.timestamp, metadata=association.metadata)


def with_association_class_links(model: DomainModel, keep_direct: bool = False,
                                 key_fields: bool = False) -> DomainModel:
    """``model`` with each association class linked to the classes it connects by ordinary associations.

    The names are those of ``sql_alchemy.py``: the class has the ends of its association, and a linked class lists
    its links under the lower-case class name and an ``s``. When one object can be at both ends (a self
    association), the list says at which: ``requirements_as_prerequisite``. A name that is taken gets the prefix
    ``linked_``: Django refuses the trailing underscore other names get, and Java field names lose it.

    Args:
        model: The model; never modified.
        keep_direct: Keep the association itself (``Student.courses``) as well. A generator of code that links
            objects leaves it out, or the same link would be stored twice.
        key_fields: Give an end ``student`` the prefix as well when a member is called ``student_id``, which is the
            field Django adds to a foreign key ``student``.

    Returns:
        ``model`` itself when it has no association class; otherwise a copy.
    """
    if not any(isinstance(cls, AssociationClass) for cls in model.get_classes()):
        return model
    linked = copy.deepcopy(model)
    link_classes = sorted((cls for cls in linked.get_classes() if isinstance(cls, AssociationClass)),
                          key=lambda cls: cls.name)
    association_names = {association.name for association in linked.associations}
    for link_class in link_classes:
        ends = sorted(link_class.association.ends, key=lambda end: end.name)
        holders = [{end.type, *end.type.all_specializations()} for end in ends]
        shared = len(set().union(*holders)) < sum(map(len, holders))
        links = []
        for end in ends:
            rows_name = f"{link_class.name.lower()}s" + (f"_as_{end.name}" if shared else "")
            name = unused_name(f"{link_class.association.name}_{end.name}", association_names)
            association_names.add(name)
            taken = _member_names(link_class) | {"objects"}  # the manager of a Django model
            if key_fields:
                taken |= {name.removesuffix("_id") for name in taken | {other.name for other in ends}
                          if name.endswith("_id")}
            role_name = unused_name(end.name, taken)
            # The two ends of an association have different names: ``Loan`` on an association with an end ``loans``.
            rows_name = unused_name(rows_name, _member_names(end.type) | {role_name} | _NOT_A_LIST_NAME)
            links.append(LinkAssociation(name, link_class, end, role_name, rows_name))
        links[0].other, links[1].other = links[1], links[0]
        direct = set() if keep_direct else {link_class.association}
        linked.associations = (linked.associations - direct) | set(links)
    return linked


def class_links(cls: Class, inherited: bool = False) -> list[LinkAssociation]:
    """The associations from the association class ``cls`` to the classes it links, by the name of their end;
    with those of its parents when ``inherited``. Empty for any other class."""
    owners = {cls, *cls.all_parents()} if inherited else {cls}
    return sorted((association for owner in owners for association in owner.associations
                   if isinstance(association, LinkAssociation) and association.link_class is owner),
                  key=lambda link: link.role.name)


def linked_rows(cls: Class) -> list[LinkAssociation]:
    """The associations by which the instances of ``cls`` are linked through an association class, by the name
    of the list of links."""
    return sorted((association for association in cls.associations
                   if isinstance(association, LinkAssociation) and association.end.type is cls),
                  key=lambda link: link.rows.name)


def link_owners(cls: Class) -> list[Class]:
    """The association classes among ``cls`` and its parents, by name: each links two objects."""
    return sorted((owner for owner in {cls, *cls.all_parents()} if class_links(owner)), key=lambda owner: owner.name)


def method_name(cls: Class, name: str) -> str:
    """``name`` for a method generators add to the association class ``cls``, changed when a member has it.

    All classes that inherit from each other, however far, have the same: an overriding method calls its parent's.
    """
    family, pending = set(), {cls}
    while pending:
        member = pending.pop()
        family.add(member)
        pending |= {*member.all_parents(), *member.all_specializations()} - family
    return unused_name(name, set().union(*map(_member_names, family)))


def _member_names(cls: Class) -> set[str]:
    """The names of the attributes, association ends and methods of every class an instance of ``cls`` can be."""
    reach = {cls, *cls.all_specializations()}
    reach |= {parent for member in reach for parent in member.all_parents()}
    return {member.name for owner in reach
            for member in (*owner.attributes, *owner.association_ends(), *owner.methods)}


def unused_name(name: str, taken: Collection[str]) -> str:
    """``name``, with the prefix ``linked_`` while it is taken or a word Python reserves."""
    while name in taken or is_reserved_word(name):
        name = f"linked_{name}"
    return name
