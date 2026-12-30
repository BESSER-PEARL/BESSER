"""Converting one model twice gives the same ids for the elements the model does not hold (links, comment box).

A re-sync merges two conversions of the recovered schema element by element, by id."""

from pathlib import Path

from besser.BUML.metamodel.structural import Metadata
from besser.BUML.notations.db_to_buml import db_to_buml
from besser.utilities.web_modeling_editor.backend.services.converters import class_buml_to_json

SHOP = (Path(__file__).parents[5] / "BUML" / "notations" / "db_to_buml" / "shop_mysql.sql").read_text(encoding="utf-8")


def _extras(diagram):
    """Id and type of the nodes and edges that are not a class, an association or an enumeration."""
    return sorted((e["id"], e["type"]) for e in [*diagram["nodes"], *diagram["edges"]]
                  if e["type"] in {"comment", "ClassOCLLink", "ClassLinkRel"})


def test_the_links_and_comment_boxes_of_a_model_keep_their_ids_between_conversions():
    model = db_to_buml(SHOP, kind="ddl", dialect="mysql", name="shop.sql").model
    model.metadata = Metadata(description="The shop")
    first = class_buml_to_json(model)
    extras = _extras(first)
    assert any(kind == "ClassOCLLink" for _, kind in extras), "the shop schema has a CHECK, so an OCL link"
    assert extras == _extras(class_buml_to_json(model))
