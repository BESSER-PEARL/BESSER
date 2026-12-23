"""Tests for OWL restriction handling in the KG → class-diagram converter.

Following rules D22-D25 and O07-O15, every ``owl:Restriction`` materialises a
dedicated auxiliary class (e.g. ``_min_1_hasName_str``) that the restricted
class generalizes to, rather than lifting the cardinality onto the property's
own ``Multiplicity``. An object-property restriction gives the aux class its
own association carrying the restricted multiplicity; a data-property
restriction gives it an OCL invariant.

OWL property characteristics (``owl:FunctionalProperty``) *are* lifted directly
onto the property's own attribute/association — those aren't restrictions but
global property-level facts, so they don't get an aux class. A data property
that is not functional stays many-valued, per D11/D36.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from besser.BUML.notations.kg_to_buml import kg_to_class_diagram
from besser.BUML.notations.kg_rdf import owl_file_to_knowledge_graph, serialize_knowledge_graph


def _write_ttl(tmp_path: Path, content: str) -> str:
    p = tmp_path / "ontology.ttl"
    p.write_text(content.strip(), encoding="utf-8")
    return str(p)


def _attribute(domain_model, class_name: str, attr_name: str):
    cls = next(c for c in domain_model.types if getattr(c, "name", None) == class_name)
    return next(a for a in cls.attributes if a.name == attr_name)


def _association(domain_model, name: str):
    return next(a for a in domain_model.associations if a.name == name)


def _class(domain_model, name: str):
    return next(c for c in domain_model.types if getattr(c, "name", None) == name)


def _generalizes_to(domain_model, specific_name: str, general_name: str) -> bool:
    return any(
        g.specific.name == specific_name and g.general.name == general_name
        for g in domain_model.generalizations
    )


def test_min_cardinality_materializes_aux_class(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :hasName ;
            owl:minCardinality "1"^^xsd:nonNegativeInteger
        ] .
    :hasName a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    # Person declares no "hasName" of its own: the aux class above it declares
    # the attribute with the restriction's multiplicity, and Person's own
    # unconstrained copy is the redundant one. Object properties have always
    # worked this way — `_min_1_owns_Pet.owns [1..*]` supersedes
    # `Person.owns [0..*]` — and data properties now match.
    assert not [a for a in _class(result.domain_model, "Person").attributes]
    seen = [a for a in _class(result.domain_model, "Person").all_attributes()
            if a.name == "hasName"]
    assert len(seen) == 1
    assert (seen[0].multiplicity.min, seen[0].multiplicity.max) == (1, 9999)
    # The restriction lives on a dedicated aux class Person generalizes to, and
    # that class declares the attribute it constrains — with the restriction's
    # own multiplicity, not the property's. An object restriction has always
    # linked the association to its aux class; a data restriction does the same
    # with the attribute, so the invariant it carries resolves where it sits.
    aux = _class(result.domain_model, "_min_1_hasName_str")
    assert _generalizes_to(result.domain_model, "Person", "_min_1_hasName_str")
    restricted = _attribute(result.domain_model, "_min_1_hasName_str", "hasName")
    assert (restricted.multiplicity.min, restricted.multiplicity.max) == (1, 9999)
    bodies = [c.expression for c in result.domain_model.constraints if c.context is aux]
    assert any("self.hasName->asSet()->select(v | v.oclIsKindOf(str))->size() >= 1" in b for b in bodies)


def test_max_cardinality_materializes_aux_class(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :hasNickname ;
            owl:maxCardinality "3"^^xsd:nonNegativeInteger
        ] .
    :hasNickname a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    aux = _class(result.domain_model, "_max_3_hasNickname_str")
    assert _generalizes_to(result.domain_model, "Person", "_max_3_hasNickname_str")
    bodies = [c.expression for c in result.domain_model.constraints if c.context is aux]
    assert any("self.hasNickname->asSet()->select(v | v.oclIsKindOf(str))->size() <= 3" in b for b in bodies)


def test_exact_cardinality_materializes_aux_class(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :ssn ;
            owl:cardinality "1"^^xsd:nonNegativeInteger
        ] .
    :ssn a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    aux = _class(result.domain_model, "_exact_1_ssn_str")
    assert _generalizes_to(result.domain_model, "Person", "_exact_1_ssn_str")
    bodies = [c.expression for c in result.domain_model.constraints if c.context is aux]
    assert any("self.ssn->asSet()->select(v | v.oclIsKindOf(str))->size() = 1" in b for b in bodies)


def test_some_values_from_materializes_aux_class(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .

    :Pet    a owl:Class .
    :Person a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :owns ;
            owl:someValuesFrom :Pet
        ] .
    :owns a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Pet .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    # The someValuesFrom restriction materialises an aux class that Person
    # specialises, carrying the association to Pet with target end 1..*.
    aux = _class(result.domain_model, "_some_owns_Pet")
    assert _generalizes_to(result.domain_model, "Person", "_some_owns_Pet")
    aux_assoc = _association(result.domain_model, "owns")
    aux_src_end = next(e for e in aux_assoc.ends if e.type is aux)
    aux_target_end = next(e for e in aux_assoc.ends if e is not aux_src_end)
    assert aux_target_end.type.name == "Pet"
    assert (aux_target_end.multiplicity.min, aux_target_end.multiplicity.max) == (1, 9999)
    # Person's own rdfs:domain/range "owns" is subsumed by the aux's: BUML
    # forbids a class and its ancestor both owning the role name, and the
    # ancestor's is the one that carries the restriction's tighter bound, so
    # Person inherits `owns [1..*]` rather than redeclaring `owns [0..*]`.
    assert sum(1 for a in result.domain_model.associations if a.name == "owns") == 1
    assert any(
        w.code == "ASSOC_INHERITED_SHADOWED" and "Person.owns" in w.message
        for w in result.warnings
    )


def test_functional_property_caps_max_to_one(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class .
    :birthDate a owl:DatatypeProperty , owl:FunctionalProperty ;
        rdfs:domain :Person ;
        rdfs:range xsd:date .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    attr = _attribute(result.domain_model, "Person", "birthDate")
    assert attr.multiplicity.max == 1


def test_abox_bump_applies_where_no_restriction_supersedes_it(tmp_path: Path):
    """The ABox multi-valued-literal heuristic bumps a property it sees carrying
    several values — unless a cardinality restriction declares that same property
    above it, in which case the restriction's multiplicity is the one that
    survives, exactly as it does for an object property.

    Both facts are still recorded for the restricted property: the structure
    carries "= 1" and so does the OCL invariant on the aux class."""
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :name ;
            owl:cardinality "1"^^xsd:nonNegativeInteger
        ] .
    :name     a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
    :nickname a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .

    :alice a :Person ; :name "Alice" , "Alicia" ; :nickname "Ali" , "Al" .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    # Unrestricted: the heuristic bumps Person's own declaration.
    bumped = _attribute(result.domain_model, "Person", "nickname")
    assert bumped.multiplicity.max == 9999
    # Restricted: the aux class's "= 1" declaration is what Person sees.
    restricted = _attribute(result.domain_model, "_exact_1_name_str", "name")
    assert (restricted.multiplicity.min, restricted.multiplicity.max) == (1, 1)
    assert [a.name for a in _class(result.domain_model, "Person").attributes] == ["nickname"]
    # The exact-cardinality restriction still independently enforces "= 1"
    # through its own aux class, regardless of what Person's own attribute allows.
    aux = _class(result.domain_model, "_exact_1_name_str")
    assert _generalizes_to(result.domain_model, "Person", "_exact_1_name_str")
    bodies = [c.expression for c in result.domain_model.constraints if c.context is aux]
    assert any("self.name->asSet()->select(v | v.oclIsKindOf(str))->size() = 1" in b for b in bodies)


def test_has_value_data_restriction_materializes_aux_class(tmp_path: Path):
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .

    :Adult a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :country ;
            owl:hasValue "US"
        ] .
    :country a owl:DatatypeProperty ; rdfs:domain :Adult .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    aux = _class(result.domain_model, "_hasValue_country_US")
    assert _generalizes_to(result.domain_model, "Adult", "_hasValue_country_US")
    bodies = [c.expression for c in result.domain_model.constraints if c.context is aux]
    assert any("self.country->asSet()->includes('US')" in b for b in bodies)
    codes = {w.code for w in result.warnings}
    assert "ADV_RESTRICTION_UNSUPPORTED" not in codes


def test_restriction_on_unknown_property_does_not_crash(tmp_path: Path):
    """Restriction whose ``on_property`` we never lifted into BUML must be
    silently skipped (the preflight surfaces this as an ``UNATTACHED``
    issue; the converter must not crash)."""
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Thing a owl:Class ;
        rdfs:subClassOf [
            a owl:Restriction ;
            owl:onProperty :ghost ;
            owl:cardinality "1"^^xsd:nonNegativeInteger
        ] .
    """
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    result = kg_to_class_diagram(kg)
    # No crash; "ghost" is not a property of the domain model.
    cls = next(c for c in result.domain_model.types if getattr(c, "name", None) == "Thing")
    assert cls is not None


_ORDER_TTL = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Order a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ; %s ] .
    :p a owl:DatatypeProperty ; rdfs:domain :Order %s .
"""


def _restricted_order(tmp_path: Path, restriction: str, xsd_range: str | None):
    """The restriction class of an ``Order`` whose data property ``p`` is restricted, and its invariants."""
    declared = f"; rdfs:range xsd:{xsd_range}" if xsd_range else ""
    ttl = _ORDER_TTL % (restriction, declared)
    model = kg_to_class_diagram(owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))).domain_model
    (aux,) = _class(model, "Order").parents()
    return aux, [c.expression for c in model.constraints if c.context is aux]


@pytest.mark.parametrize("predicate", ["minCardinality", "maxCardinality", "cardinality"])
@pytest.mark.parametrize("xsd_range, expected", [
    ("decimal", "float"), ("dateTime", "datetime"), ("integer", "int"), ("string", "str"), (None, "str"),
])
def test_unqualified_data_cardinality_keeps_the_declared_range(tmp_path, predicate, xsd_range, expected):
    """An ``owl:maxCardinality 1`` without ``owl:onDataRange`` ignored the
    property's ``rdfs:range``: a decimal or dateTime property became text."""
    aux, bodies = _restricted_order(tmp_path, f"owl:{predicate} 1", xsd_range)
    (attr,) = aux.attributes
    assert attr.type.name == expected
    assert aux.name.endswith(f"_1_p_{expected}")
    assert any(f"v.oclIsKindOf({expected})" in body for body in bodies)


@pytest.mark.parametrize("value, xsd_range, expected, literal", [
    ("3", "integer", "int", "3"),
    ('"3"', "integer", "int", "3"),
    ("3", "decimal", "float", "3"),
    ("2.50", "decimal", "float", "2.50"),
    ("true", "boolean", "bool", "true"),
    ("3", None, "int", "3"),
    ('"US"', "string", "str", "'US'"),
    ('"US"', None, "str", "'US'"),
])
def test_has_value_keeps_the_declared_range(tmp_path, value, xsd_range, expected, literal):
    """``owl:hasValue 3`` on an integer property typed it ``str``, the import dropped
    the literal's datatype, and a decimal value was quoted, so the invariant
    compared a number with a string."""
    aux, bodies = _restricted_order(tmp_path, f"owl:hasValue {value}", xsd_range)
    (attr,) = aux.attributes
    assert attr.type.name == expected
    assert any(f"->includes({literal})" in body for body in bodies)


def test_decimal_facet_is_a_number_in_ocl(tmp_path: Path):
    """``xsd:minInclusive 0.5`` (a decimal in Turtle) came out as ``v >= '0.5'``."""
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Order a owl:Class .
    :total a owl:DatatypeProperty ; rdfs:domain :Order ; rdfs:range
        [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ; owl:withRestrictions ( [ xsd:minInclusive 0.5 ] ) ] .
    """
    model = kg_to_class_diagram(owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))).domain_model
    assert any("v >= 0.5)" in c.expression for c in model.constraints)


@pytest.mark.parametrize("vocab", ["owl", "shacl", "both"])
def test_exported_cardinality_keeps_the_attribute_type_on_reimport(tmp_path: Path, vocab):
    """Exporting a graph with a cardinality and importing it again turned the decimal into text."""
    ttl = _ORDER_TTL % ("owl:maxCardinality 1", "; rdfs:range xsd:decimal")
    kg = owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl))
    exported = tmp_path / "exported.ttl"
    exported.write_text(serialize_knowledge_graph(kg, fmt="turtle", vocab=vocab), encoding="utf-8")
    model = kg_to_class_diagram(owl_file_to_knowledge_graph(str(exported))).domain_model
    types = {a.type.name for c in model.get_classes() for a in c.attributes if a.name == "p"}
    assert types == {"float"}


def test_negative_decimal_bounds_keep_the_invariant(tmp_path):
    """The parser refused ``-90.0`` and the whole invariant was dropped, with its positive bound."""
    ttl = """
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Place a owl:Class .
    :latitude a owl:DatatypeProperty ; rdfs:domain :Place ; rdfs:range
        [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ;
          owl:withRestrictions ( [ xsd:minInclusive -90.0 ] [ xsd:maxInclusive 90.0 ] ) ] .
    """
    result = kg_to_class_diagram(owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl)))
    assert any("v >= -90.0 and v <= 90.0" in c.expression for c in result.domain_model.constraints)


@pytest.mark.parametrize("value, xsd_range", [("-2.5", "decimal"), ("-2.5", None), ("-3", "integer")])
def test_has_value_with_a_negative_number(tmp_path, value, xsd_range):
    _, bodies = _restricted_order(tmp_path, f"owl:hasValue {value}", xsd_range)
    assert any(f"->includes({value})" in body for body in bodies)


_MIN_EMAIL = "a owl:Restriction ; owl:onProperty :email ; owl:minCardinality 1"
_MAX_EMAIL = "a owl:Restriction ; owl:onProperty :email ; owl:maxCardinality 3"


@pytest.mark.parametrize("axioms, joining_class", [
    (f":Person rdfs:subClassOf [ {_MIN_EMAIL} ] , [ {_MAX_EMAIL} ] .", "Person"),
    (""":Person rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :email ; owl:someValuesFrom xsd:string ] ,
            [ a owl:Restriction ; owl:onProperty :email ; owl:allValuesFrom xsd:string ] .""", "Person"),
    (f""":Person rdfs:subClassOf [ {_MIN_EMAIL} ] .
        :Student a owl:Class ; rdfs:subClassOf :Person , [ {_MAX_EMAIL} ] .""", "Student"),
], ids=["min and max", "some and all", "refined in a subclass"])
def test_two_restrictions_on_one_data_property_give_a_valid_model(tmp_path: Path, axioms, joining_class):
    """Each restriction is a parent class with its own ``email``. Validation called that an error,
    and the editor generated nothing from the converted ontology."""
    ttl = f"""
    @prefix : <http://ex.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    :Person a owl:Class .
    :email a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:string .
    {axioms}
    """
    result = kg_to_class_diagram(owl_file_to_knowledge_graph(_write_ttl(tmp_path, ttl)))
    validation = result.domain_model.validate(raise_exception=False)

    assert validation["errors"] == []
    assert [w for w in validation["warnings"] if f"class '{joining_class}' inherits more than one attribute" in w]
