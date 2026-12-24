"""Object links keep the drawn direction: the source object's end first, the target's second.

The processor walked ``association.ends``, a set, so the end order (and with it the B-UML export of a
link) changed from run to run; on a self-association both ends were given the source object.
"""

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    process_object_diagram,
)


def _domain():
    person = Class("Person", set())
    team = Class("Team", set())
    member_of = BinaryAssociation("memberOf", {
        Property("members", person, multiplicity=Multiplicity(0, "*")),
        Property("team", team, multiplicity=Multiplicity(0, 1)),
    })
    mentors = BinaryAssociation("mentors", {
        Property("mentor", person, multiplicity=Multiplicity(0, 1)),
        Property("mentee", person, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel("Org", types={person, team}, associations={member_of, mentors}), person, team


def _object(node_id, name, class_id):
    return {"id": node_id, "type": "objectName", "position": {"x": 0, "y": 0}, "width": 160, "height": 60,
            "data": {"name": name, "classId": class_id, "attributes": [], "methods": []}}


def _link(edge_id, source, target, name):
    return {"id": edge_id, "type": "ObjectLink", "source": source, "target": target, "data": {"name": name}}


def _links(edges, domain, person, team):
    person.id, team.id = "c-person", "c-team"
    payload = {"title": "Org objects", "model": {"version": "4.0.0", "type": "ObjectDiagram", "nodes": [
        _object("o-ana", "ana", "c-person"), _object("o-ben", "ben", "c-person"), _object("o-red", "red", "c-team"),
    ], "edges": edges}}
    return {link.name: link for link in process_object_diagram(payload, domain).links}


def test_each_link_starts_at_its_drawn_source_in_both_directions():
    domain, person, team = _domain()
    for _ in range(5):  # a set's order would have flipped one of the two at least once
        links = _links([_link("l1", "o-ana", "o-red", "anaInRed"), _link("l2", "o-red", "o-ben", "redHasBen")],
                       domain, person, team)
        assert [end.object.name for end in links["anaInRed"].connections] == ["ana", "red"]
        assert [end.object.name for end in links["redHasBen"].connections] == ["red", "ben"]


def test_a_self_association_link_joins_two_different_objects():
    domain, person, team = _domain()
    links = _links([_link("l1", "o-ana", "o-ben", "anaMentorsBen")], domain, person, team)

    assert [end.object.name for end in links["anaMentorsBen"].connections] == ["ana", "ben"]


def test_a_self_association_link_leads_to_the_end_it_is_named_after():
    """``ana.mentee = ben`` is imported as a link "mentee" from ana to ben; it was read as ana being ben's mentee."""
    domain, person, team = _domain()
    for role, other in (("mentee", "mentor"), ("mentor", "mentee")):
        link = _links([_link("l1", "o-ana", "o-ben", role)], domain, person, team)[role]
        assert [(end.association_end.name, end.object.name) for end in link.connections] == [
            (other, "ana"), (role, "ben")]


def test_the_b_uml_export_writes_links_in_a_stable_order(tmp_path):
    from besser.utilities.buml_code_builder.domain_model_builder import object_model_to_code

    domain, person, team = _domain()
    links = [_link("l1", "o-red", "o-ben", "redHasBen"), _link("l2", "o-ana", "o-red", "anaInRed"),
             _link("l3", "o-ana", "o-ben", "anaMentorsBen")]
    person.id, team.id = "c-person", "c-team"
    payload = {"title": "Org objects", "model": {"version": "4.0.0", "type": "ObjectDiagram", "nodes": [
        _object("o-ana", "ana", "c-person"), _object("o-ben", "ben", "c-person"), _object("o-red", "red", "c-team"),
    ], "edges": links}}
    path = tmp_path / "objects.py"
    object_model_to_code(process_object_diagram(payload, domain), str(path))
    link_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if "_obj." in line and " = " in line]

    assert link_lines == sorted(link_lines) and len(link_lines) == 3


def _shop_links(edges):
    """Vip -> Customer -> Party; "places" and "knows" (a self-association) are Party's, "returned" is Vip's."""
    party, customer, vip, order = (Class(name) for name in ("Party", "Customer", "Vip", "Order"))
    for class_ in (party, customer, vip, order):
        class_.id = f"c-{class_.name}"

    def association(name, source, target):
        return BinaryAssociation(name, {
            Property(f"{name}_from", source, multiplicity=Multiplicity(0, "*")),
            Property(f"{name}_to", target, multiplicity=Multiplicity(0, "*")),
        })

    domain = DomainModel(
        "Shop", types={party, customer, vip, order},
        associations={association("places", party, order), association("knows", party, party),
                      association("a_returned", vip, order)},
        generalizations={Generalization(party, customer), Generalization(customer, vip)},
    )
    for assoc in domain.associations:
        assoc.id = f"a-{assoc.name}"
    payload = {"title": "Shop objects", "model": {"version": "4.0.0", "type": "ObjectDiagram", "nodes": [
        _object("vera", "vera", "c-Vip"), _object("carl", "carl", "c-Customer"), _object("o1", "o1", "c-Order"),
    ], "edges": edges, "referenceDiagramData": {"nodes": [], "edges": [
        {"id": "a-places", "data": {"name": "places"}}, {"id": "a-knows", "data": {"name": "knows"}}]}}}
    return list(process_object_diagram(payload, domain).links)


def test_a_link_may_use_an_association_of_any_ancestor():
    """Only the direct superclass was looked at: a link of a grandchild through its grandparent's
    association was refused with "Expected 2 link ends but got 0"."""
    places = _link("l1", "vera", "o1", "l1")
    places["data"]["associationId"] = "a-places"
    knows = _link("l2", "carl", "vera", "l2")
    knows["data"]["associationId"] = "a-knows"
    links = {link.name: link for link in _shop_links([places, knows])}
    assert {name: link.association.name for name, link in links.items()} == {"l1": "places", "l2": "knows"}
    assert [end.object.name for end in links["l1"].connections] == ["vera", "o1"]
    assert [end.object.name for end in links["l2"].connections] == ["carl", "vera"]


def test_a_link_without_association_id_takes_the_association_it_is_named_after():
    """The first association that fits was taken, whatever the link was called."""
    [link] = _shop_links([_link("l1", "vera", "o1", "places")])
    assert link.association.name == "places"
