"""Tests that `is_id` / `is_external_id` flow through the Django generator.

Covers:
- `is_id=True` -> `primary_key=True` in the generated field
- `is_external_id=True` (non-PK) -> `unique=True` in the generated field
- `is_external_id` attributes drive the generated `__str__` (issue #225)
- Composite external id: `__str__` joins all of them

We compile the rendered ``models.py`` to validate syntax; we don't spin up
Django itself because the backend tests should stay lightweight. The field
calls are introspected as plain strings.
"""

import os

import pytest
from besser.utilities.generation_trace import traced_environment

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, IntegerType, PrimitiveDataType, Property,
    StringType,
)
from besser.generators.django import DjangoGenerator
from besser.utilities import sort_by_timestamp


@pytest.fixture
def render_models():
    """Return a render() function bound to the Django models template."""
    templates_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))),
        "besser", "generators", "django", "templates",
    )
    env = traced_environment(
        templates_path,
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.do"],
    )
    env.tests["is_primitive_data_type"] = lambda v: isinstance(v, PrimitiveDataType)
    env.tests["is_enumeration"] = lambda v: isinstance(v, Enumeration)
    env.globals["sort_by_timestamp"] = sort_by_timestamp
    tpl = env.get_template("models.py.j2")

    def _render(model: DomainModel) -> str:
        return tpl.render(
            model=model, one_to_one={}, fkeys={}, many_to_many={},
            external_id_keys=DjangoGenerator.get_external_id_keys(model, {}, {}),
        )

    return _render


def _book_with_pk_and_external_id() -> DomainModel:
    """Surrogate PK id + `isbn` as external id + plain `title`."""
    book = Class(name="Book")
    book.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True),
        Property(name="title", type=StringType),
    }
    model = DomainModel(name="Shop")
    model.add_type(book)
    return model


def test_is_id_emits_primary_key(render_models):
    rendered = render_models(_book_with_pk_and_external_id())
    # Grab the `id = ...` line (surrogate PK)
    id_line = next(
        line for line in rendered.splitlines()
        if line.strip().startswith("id =")
    )
    assert "primary_key=True" in id_line


def test_external_id_emits_unique(render_models):
    rendered = render_models(_book_with_pk_and_external_id())
    isbn_line = next(
        line for line in rendered.splitlines()
        if line.strip().startswith("isbn =")
    )
    title_line = next(
        line for line in rendered.splitlines()
        if line.strip().startswith("title =")
    )
    assert "unique=True" in isbn_line
    # Plain attribute must stay plain.
    assert "unique=True" not in title_line
    assert "primary_key=True" not in title_line


def test_str_uses_external_id(render_models):
    """__str__ returns the external id, not the first primitive attribute."""
    rendered = render_models(_book_with_pk_and_external_id())
    assert "return str(self.isbn)" in rendered
    # It must not fall back to the surrogate PK or the title.
    assert "return str(self.id)" not in rendered
    assert "return str(self.title)" not in rendered


def test_str_composite_external_id(render_models):
    """With multiple external-id attrs, __str__ joins them with ' - '."""
    person = Class(name="Person")
    person.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="first_name", type=StringType, is_external_id=True),
        Property(name="last_name", type=StringType, is_external_id=True),
    }
    model = DomainModel(name="Directory")
    model.add_type(person)

    rendered = render_models(model)
    assert 'str(x) for x in (self.first_name, self.last_name)' in rendered \
        or 'str(x) for x in (self.last_name, self.first_name)' in rendered
    assert '" - ".join' in rendered


def test_str_fallback_without_external_id(render_models):
    """If no external id is declared, __str__ falls back to the first primitive
    attribute — the pre-existing behavior is preserved."""
    cls = Class(name="Widget")
    cls.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="label", type=StringType),
    }
    model = DomainModel(name="WidgetModel")
    model.add_type(cls)

    rendered = render_models(model)
    # Either the PK ('id') or 'label' may come first by timestamp; both are
    # valid fallbacks — the point is that the composite-external-id branch
    # is NOT used.
    assert '" - ".join' not in rendered
    assert "return str(self." in rendered


def test_rendered_models_are_valid_python(render_models):
    """The generated models.py must be syntactically valid Python so that
    Django's runtime loader can import it."""
    rendered = render_models(_book_with_pk_and_external_id())
    # Compile with a fake filename; raises SyntaxError on bad output.
    compile(rendered, "<rendered-models>", "exec")


def _generated_models(model: DomainModel, tmp_path) -> str:
    from besser.generators.django import DjangoGenerator

    DjangoGenerator(model, project_name="proj", app_name="shop", output_dir=str(tmp_path)).generate_models()
    return (tmp_path / "proj" / "shop" / "models.py").read_text(encoding="utf-8")


def _field_line(rendered: str, name: str) -> str:
    return next(line for line in rendered.splitlines() if line.strip().startswith(f"{name} ="))


def test_two_external_ids_form_one_composite_unique_constraint(tmp_path):
    """Several external ids are one key: unique together, not each on its own."""
    edition = Class(name="Edition")
    edition.attributes = {
        Property(name="year", type=IntegerType, is_external_id=True),
        Property(name="title", type=StringType, is_external_id=True),
    }
    model = DomainModel(name="Shop")
    model.add_type(edition)

    rendered = _generated_models(model, tmp_path)
    assert "unique=True" not in _field_line(rendered, "title")
    assert "unique=True" not in _field_line(rendered, "year")
    assert ('        constraints = [\n'
            '            models.UniqueConstraint(fields=["title", "year"], name="uq_edition_title_year"),\n'
            '        ]') in rendered
    compile(rendered, "<rendered-models>", "exec")


def test_parent_and_child_external_ids_are_each_unique(tmp_path):
    """Inherited external ids are the parent's key; the child's own are its key."""
    from besser.BUML.metamodel.structural import Generalization

    vehicle = Class(name="Vehicle", attributes={Property(name="code", type=StringType, is_external_id=True)})
    car = Class(name="Car", attributes={Property(name="vin", type=StringType, is_external_id=True)})
    model = DomainModel(name="Fleet", types={vehicle, car},
                        generalizations={Generalization(general=vehicle, specific=car)})

    rendered = _generated_models(model, tmp_path)
    assert "unique=True" in _field_line(rendered, "code")
    assert "unique=True" in _field_line(rendered, "vin")
    assert "UniqueConstraint" not in rendered


def _book_keyed_by_title_and_author(author_end_max) -> DomainModel:
    from besser.BUML.metamodel.structural import BinaryAssociation, Multiplicity

    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType, is_external_id=True),
                                          Property(name="author", type=StringType, is_external_id=True)})
    wrote = BinaryAssociation(name="wrote", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, author_end_max)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Lib", types={author, book}, associations={wrote})


def test_external_id_named_like_a_to_one_end_is_its_foreign_key_in_the_key(tmp_path):
    rendered = _generated_models(_book_keyed_by_title_and_author(1), tmp_path)
    assert 'models.UniqueConstraint(fields=["author", "title"], name="uq_book_author_title"),' in rendered
    assert "author = models.ForeignKey(" in rendered


def test_key_whose_member_has_no_field_is_not_shrunk(tmp_path):
    rendered = _generated_models(_book_keyed_by_title_and_author("*"), tmp_path)
    assert "UniqueConstraint" not in rendered
    assert "unique=True" not in _field_line(rendered, "title")


def test_constraint_names_are_capped_and_never_collide(tmp_path):
    import re

    model = DomainModel(name="Names", types={
        Class(name="A_b", attributes={Property(name="c", type=StringType, is_external_id=True),
                                      Property(name="d", type=StringType, is_external_id=True)}),
        Class(name="A", attributes={Property(name="b_c", type=StringType, is_external_id=True),
                                    Property(name="d", type=StringType, is_external_id=True)}),
        Class(name="AVeryLongClassNameForTesting", attributes={
            Property(name="firstIdentifyingAttribute", type=StringType, is_external_id=True),
            Property(name="secondIdentifyingAttribute", type=StringType, is_external_id=True)}),
    })
    names = re.findall(r'UniqueConstraint\(fields=\[[^]]*\], name="([^"]+)"\)', _generated_models(model, tmp_path))
    assert len(names) == 3 and len(set(names)) == 3
    assert all(len(name) <= 30 for name in names)


def _unique_rule(cls: Class, attribute: str, name: str):
    from besser.BUML.metamodel.structural import Constraint
    return Constraint(name=name, context=cls, language="OCL",
                      expression=f"context {cls.name} inv {name}: {cls.name}.allInstances()->isUnique({attribute})")


def test_unique_invariant_makes_its_field_unique_next_to_the_composite_key(tmp_path):
    customer = Class(name="Customer", attributes={
        Property(name="region", type=StringType, is_external_id=True),
        Property(name="number", type=IntegerType, is_external_id=True),
        Property(name="login", type=StringType),
        Property(name="nickname", type=StringType),
    })
    model = DomainModel(name="Shop", types={customer})
    model.constraints = {_unique_rule(customer, "login", "uniqueLogin")}

    rendered = _generated_models(model, tmp_path)
    assert _field_line(rendered, "login").endswith("models.CharField(max_length=255, unique=True)")
    assert "unique=True" not in _field_line(rendered, "nickname")
    assert 'models.UniqueConstraint(fields=["number", "region"], name="uq_customer_number_region"),' in rendered
    compile(rendered, "<rendered-models>", "exec")


def test_unique_invariant_on_an_inherited_attribute_is_not_enforced(tmp_path):
    """The parent's table holds the column and the rows of every subclass: a child's rule
    would constrain only some of them."""
    from besser.BUML.metamodel.structural import Generalization

    vehicle = Class(name="Vehicle", attributes={Property(name="plate", type=StringType),
                                                Property(name="color", type=StringType)})
    car = Class(name="Car", attributes={Property(name="vin", type=IntegerType)})
    model = DomainModel(name="Fleet", types={vehicle, car},
                        generalizations={Generalization(general=vehicle, specific=car)})
    model.constraints = {_unique_rule(vehicle, "plate", "byPlate"), _unique_rule(car, "vin", "byVin"),
                         _unique_rule(car, "color", "byColor")}

    rendered = _generated_models(model, tmp_path)
    assert "unique=True" in _field_line(rendered, "plate")
    assert _field_line(rendered, "vin").endswith("models.IntegerField(unique=True)")
    assert "unique=True" not in _field_line(rendered, "color")
