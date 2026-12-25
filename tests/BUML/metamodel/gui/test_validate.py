"""``GUIModel.validate``: a screen that refers to an element the domain model no longer holds."""
import copy

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import FieldColumn, LookupColumn, Table
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType,
)


def _models():
    title = Property(name="title", type=StringType)
    name = Property(name="name", type=StringType)
    book = Class(name="Book", attributes={title})
    author = Class(name="Author", attributes={name})
    written_by = Property(name="author", type=author, multiplicity=Multiplicity(1, 1))
    wrote = BinaryAssociation(name="wrote", ends={
        written_by, Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))})
    domain = DomainModel(name="Library", types={book, author}, associations={wrote})
    table = Table(name="book_list", data_binding=DataBinding(domain_concept=book), columns=[
        FieldColumn("Title", title), LookupColumn("Author", written_by, name)])
    screen = Screen(name="Books", description="", view_elements={table})
    gui = GUIModel(name="App", package="", versionCode="1", versionName="1", description="",
                   modules={Module(name="main", screens={screen})})
    return domain, gui


def _warnings(domain, gui):
    result = gui.validate(domain)
    assert result["success"] and result["errors"] == []
    return result["warnings"]


def test_screens_of_the_model_they_show_have_no_finding():
    assert _warnings(*_models()) == []


def test_it_is_called_like_the_validate_of_the_other_models():
    """``besser validate`` and the editor call ``validate(raise_exception=False)`` on every model that has one."""
    _, gui = _models()
    assert gui.validate(raise_exception=False) == {"success": True, "errors": [], "warnings": []}


def test_a_renamed_element_is_still_the_same_element():
    domain, gui = _models()
    domain.get_class_by_name("Book").name = "Volume"
    next(iter(domain.get_class_by_name("Volume").attributes)).name = "heading"
    assert _warnings(domain, gui) == []


def test_a_removed_attribute_is_named_with_its_screen_and_component():
    domain, gui = _models()
    domain.get_class_by_name("Book").attributes = set()
    assert _warnings(domain, gui) == [
        "Element outside the domain model: Screen 'Books', Table 'book_list' refers to attribute 'title', which "
        "is not in the domain model 'Library'. The generated screen shows nothing for it or asks the API for "
        "something it does not have. Remove it from the screen, or add the element back to the domain model."
    ]


def test_a_removed_association_and_class_are_each_reported_once():
    domain, gui = _models()
    domain.remove_association(next(iter(domain.associations)))
    domain.remove_type(domain.get_class_by_name("Author"))
    found = [warning.split(" refers to ")[1].split(",")[0] for warning in _warnings(domain, gui)]
    assert found == ["association end 'author' of 'wrote'", "attribute 'name' of 'Author'"]


def test_screens_used_with_a_copy_of_the_model_refer_to_none_of_its_elements():
    domain, gui = _models()
    assert len(_warnings(copy.deepcopy(domain), gui)) == 4


def test_components_that_share_one_data_binding_are_each_named():
    """Three tables on one binding gave one warning, for whichever table the walk met first."""
    domain, gui = _models()
    book = domain.get_class_by_name("Book")
    binding = DataBinding(domain_concept=book)
    tables = {Table(name=name, data_binding=binding) for name in ("first", "second", "third")}
    screen = Screen(name="Shared", description="", view_elements=tables)
    shared = GUIModel(name="App", package="", versionCode="1", versionName="1", description="",
                      modules={Module(name="main", screens={screen})})
    domain.remove_association(next(iter(domain.associations)))
    domain.remove_type(book)
    named = [warning.split(" refers to ")[0].split("Table ")[1] for warning in _warnings(domain, shared)]
    assert named == ["'first'", "'second'", "'third'"]


def test_a_finding_carries_the_ids_of_the_component_the_screen_and_the_element():
    domain, gui = _models()
    book = domain.get_class_by_name("Book")
    title = next(iter(book.attributes))
    screen = next(iter(next(iter(gui.modules)).screens))
    table = next(iter(screen.view_elements))
    title.id, screen.id, table.id = "attribute-1", "screen-1", "table-1"
    book.attributes = set()
    assert _warnings(domain, gui)[0].element_ids == ("table-1", "screen-1", "attribute-1")
