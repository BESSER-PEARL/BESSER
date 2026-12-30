import os
import pytest
from besser.generators.json import JSONSchemaGenerator


# Use the shared library_book_author_model fixture from tests/conftest.py


@pytest.fixture
def domain_model(library_book_author_model):
    """Alias the shared fixture so existing test signatures stay unchanged."""
    return library_book_author_model


def test_json_schema_generator(domain_model, tmpdir):
    # Create an instance of the generator
    output_dir = tmpdir.mkdir("output")
    generator = JSONSchemaGenerator(model=domain_model, output_dir=str(output_dir))

    # Generate the JSON schema
    generator.generate()

    # Check if the file was created
    output_file = os.path.join(str(output_dir), "json_schema.json")
    assert os.path.isfile(output_file)

    # Read the generated file
    with open(output_file, "r") as f:
        generated_code = f.read()

    # Check if the generated code contains expected content
    assert '"Library"' in generated_code
    assert '"Book"' in generated_code
    assert '"Author"' in generated_code


def _length_model():
    from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=50),
        Property(name="bio", type=StringType),
    })
    return DomainModel(name="People", types={person})


@pytest.mark.parametrize("mode", ["regular", "smart_data"])
def test_max_length_becomes_max_length_keyword(tmpdir, mode):
    import json

    output_dir = tmpdir.mkdir(f"output_{mode}")
    JSONSchemaGenerator(model=_length_model(), output_dir=str(output_dir), mode=mode).generate()
    # smart_data writes <Class>/schema.json, the regular mode json_schema.json
    path = os.path.join(str(output_dir), "Person", "schema.json") if mode == "smart_data" \
        else os.path.join(str(output_dir), "json_schema.json")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    schema = json.loads(text)

    found = []

    def walk(node):
        if isinstance(node, dict):
            if "name" in node and isinstance(node["name"], dict):
                found.append(node["name"])
            if "bio" in node and isinstance(node["bio"], dict):
                found.append(node["bio"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    name_defs = [d for d in found if d.get("type") == "string" and "maxLength" in d]
    assert name_defs and all(d["maxLength"] == 50 for d in name_defs)
    assert text.count("maxLength") == len(name_defs)  # bio has none


@pytest.mark.parametrize("mode", ["regular", "smart_data"])
def test_precision_and_scale_bound_the_number(tmpdir, mode):
    import json

    from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, Property

    item = Class(name="Item", attributes={
        Property(name="price", type=FloatType, precision=10, scale=2),
        Property(name="whole", type=FloatType, precision=3),
        Property(name="ratio", type=FloatType),
    })
    output_dir = tmpdir.mkdir(f"decimal_{mode}")
    JSONSchemaGenerator(model=DomainModel(name="Shop", types={item}), output_dir=str(output_dir), mode=mode).generate()
    path = os.path.join(str(output_dir), "Item", "schema.json") if mode == "smart_data" \
        else os.path.join(str(output_dir), "json_schema.json")
    with open(path, encoding="utf-8") as f:
        schema = json.load(f)

    properties = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("price"), dict):
                properties.append((node["price"], node["whole"], node["ratio"]))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    assert properties
    for price, whole, ratio in properties:
        assert "multipleOf" not in price  # validators compute it in binary: 0.01 would refuse 19.99
        assert (whole["multipleOf"], whole["exclusiveMaximum"]) == (1, 1000)
        assert price["exclusiveMinimum"] == -10 ** 8 and price["exclusiveMaximum"] == 10 ** 8
        assert "exclusiveMaximum" not in ratio


@pytest.mark.parametrize("precision, scale, example", [(10, 2, 3.14), (3, 2, 3.14), (2, 1, 3.1), (3, 3, 0.999)])
def test_the_smart_data_example_of_a_float_fits_its_precision(tmpdir, precision, scale, example):
    import json

    from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, Property

    item = Class(name="Item", attributes={Property(name="price", type=FloatType, precision=precision, scale=scale)})
    output_dir = tmpdir.mkdir("example")
    JSONSchemaGenerator(model=DomainModel(name="Shop", types={item}), output_dir=str(output_dir),
                        mode="smart_data").generate()
    with open(os.path.join(str(output_dir), "Item", "examples", "example.json"), encoding="utf-8") as f:
        assert json.load(f)["price"] == example
