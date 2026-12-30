import ast
import logging
import os
import json
import re
from datetime import timedelta
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, Property, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators import GeneratorInterface
from besser.generators.association_classes import LinkAssociation, with_association_class_links
from besser.generators.attribute_defaults import TEMPORAL_TYPES, default_values, has_default, temporal_default
from besser.generators.default_literals import InvalidDefaultValueError, enum_default, python_default
from besser.generators.generator_interface import path_inside
from besser.generators.json.json_trace import JsonTraceBuilder, write_json_traced
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import trace_source, traced_environment

logger = logging.getLogger(__name__)


class JSONSchemaGenerator(GeneratorInterface):
    """
    JSONSchemaGenerator is a class that implements the GeneratorInterface and is responsible for generating
    JSONSchema code based on B-UML models.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
        mode (str, optional): The generation mode, either 'regular' or 'smart_data'. Defaults to 'regular'.
    """

    # B-UML primitive name -> JSON Schema type; None: a value of any type
    TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
             "date": "string", "datetime": "string", "time": "string", "timedelta": "string", "any": None}
    # B-UML primitive name -> format of the string that holds the value
    FORMATS = {"date": "date", "datetime": "date-time", "time": "time", "timedelta": "duration"}
    # B-UML primitive name -> value in the smart_data example files; any other type gets a text
    EXAMPLES = {"int": 10, "float": 3.14, "bool": True, "date": "2025-06-25", "datetime": "2025-06-25T08:00:00Z",
                "time": "08:00:00Z", "timedelta": "PT8H"}

    regenerable = True

    @classmethod
    def _placing_options(cls, paths, read):
        if "json_schema.json" in paths:
            return [{"mode": "regular"}]
        is_smart_data = any(path.count("/") == 1 and path.endswith("/ADOPTERS.yaml") for path in paths)
        return [{"mode": "smart_data"}] if is_smart_data else []

    def __init__(self, model: DomainModel, output_dir: str = None, mode: str = 'regular'):
        super().__init__(model, output_dir)
        self.mode = mode
        # Add enums to TYPES dictionary

    def _get_property_type(self, property_type):
        """
        Maps B-UML types to JSON schema types and returns format when needed.

        Args:
            property_type: The B-UML type to map.

        Returns:
            tuple: (type, format), each None if not applicable
        """
        if isinstance(property_type, Enumeration):
            return "string", None
        return self.TYPES.get(property_type.name, "string"), self.FORMATS.get(property_type.name)

    @staticmethod
    def _decimal_bounds(attr) -> dict:
        """The bounds of a float with a precision: a value has at most ``precision - scale`` digits before the point,
        so it lies strictly between -10^(precision - scale) and 10^(precision - scale). With scale 0 it is whole.
        Other scales are not in the schema: validators compute ``multipleOf`` in binary, and 0.01 would refuse 19.99.
        Empty for any other attribute."""
        if attr.type.name != "float" or attr.precision is None:
            return {}
        limit = 10 ** (attr.precision - attr.scale)
        return {"exclusiveMinimum": -limit, "exclusiveMaximum": limit, **({} if attr.scale else {"multipleOf": 1})}

    @staticmethod
    def _json_default(attr):
        """The default of ``attr`` as the JSON value its schema accepts. A date-time or time needs an offset
        there: one without is written as UTC.

        Raises:
            InvalidDefaultValueError: If the default is no value of the attribute's type.
        """
        owner = f"{attr.owner.name}.{attr.name}" if attr.owner else attr.name
        type_name = attr.type.name

        def convert(raw):
            if isinstance(attr.type, Enumeration):
                enum_default(raw, type_name, members=attr.type.literals, owner=owner)
                return str(raw).strip().removeprefix(f"{type_name}.")
            if type_name in TEMPORAL_TYPES:
                value = temporal_default(raw, type_name, owner=owner)
                if isinstance(value, timedelta):
                    return f"PT{value.total_seconds():.15g}S"
                if type_name in ("datetime", "time") and value.tzinfo is None:
                    return f"{value.isoformat()}Z"
                return value.isoformat()
            if type_name in ("int", "float", "bool", "str"):
                literal = python_default(raw, type_name, owner=owner)
                if literal in ("nan", "inf", "-inf"):
                    raise InvalidDefaultValueError(f"default value {raw!r} for {owner}: JSON has no such number")
                return ast.literal_eval(literal)
            return raw if isinstance(raw, (bool, int, float, str)) else str(raw)

        values = [convert(raw) for raw in default_values(attr)]
        return values if attr.multiplicity.max > 1 else values[0]

    def _get_property_description(self, attr, prop_type):
        """
        Generate proper description format for Smart Data Models.

        Args:
            attr: The attribute object
            prop_type: The JSON schema type

        Returns:
            str: Formatted description
        """
        # Map JSON schema types to schema.org URLs
        schema_org_mapping = {
            "integer": "https://schema.org/Number",
            "number": "https://schema.org/Number",
            "string": "https://schema.org/Text",
            "boolean": "https://schema.org/Boolean"
        }

        model_url = schema_org_mapping.get(prop_type, "https://schema.org/Text")

        if attr.metadata and attr.metadata.description:
            return f"Property. Model:'{model_url}'. {attr.metadata.description}"
        else:
            return f"Property. Model:'{model_url}'. {attr.name} value"

    def _smart_data_members(self, class_def: Class) -> tuple[list[Property], list[tuple[BinaryAssociation, Property]]]:
        """The attributes of ``class_def``, and its links as (association, end at the other side), with those of its
        parents. Each class has a schema of its own that no other schema extends. Those of the class itself come
        last, so that they replace an inherited member of the same name."""
        ancestors = class_def.all_parents()
        lineage = [cls for cls in self.model.classes_sorted_by_inheritance() if cls in ancestors] + [class_def]
        attributes = [attribute for cls in lineage for attribute in sort_by_timestamp(cls.attributes)]
        links = [(association, other) for cls in lineage for association in sort_by_timestamp(self.model.associations)
                 for end in sort_by_timestamp(association.ends) if end.type == cls
                 for other in [other for other in association.ends if other != end][:1] if other.name]
        return attributes, links

    def _prepare_smart_data_schema_for_class(self, class_def, trace: JsonTraceBuilder = None):
        """
        Prepares schema data for Smart Data format for a specific class.

        Args:
            class_def: The class to prepare the schema for.
            trace: Optional collector that is told which part of the schema each attribute and
                association end is rendered into.

        Returns:
            dict: A dictionary containing the schema data.
        """
        # Build class-specific properties
        class_properties = {}
        properties_path = ("allOf", 2, "properties")  # where class_properties ends up in the schema

        # Add the mandatory type property
        class_properties["type"] = {
            "type": "string",
            "enum": [class_def.name],
            "description": "Property. NGSI Entity type"
        }

        attributes, links = self._smart_data_members(class_def)
        for attr in attributes:
            prop_type, prop_format = self._get_property_type(attr.type)
            prop_def = {"type": prop_type} if prop_type else {}

            if prop_format is not None:
                prop_def["format"] = prop_format
            if attr.max_length is not None:
                prop_def["maxLength"] = attr.max_length
            prop_def.update(self._decimal_bounds(attr))

            # Use the proper description format
            prop_def["description"] = self._get_property_description(attr, prop_type)

            if hasattr(attr.type, '__class__') and attr.type.__class__.__name__ == 'Enumeration':
                prop_def["enum"] = [lit.name for lit in sort_by_timestamp(attr.type.literals)]
                prop_def["type"] = "string"

            if hasattr(attr, 'multiplicity') and attr.multiplicity.max > 1:
                prop_def = {
                    "type": "array",
                    "items": prop_def
                }

            class_properties[attr.name] = prop_def
            if trace:
                trace.drop_path(properties_path + (attr.name,))
                trace.add(attr, "attribute", properties_path + (attr.name,))

        for association, other_end in links:
            if trace:
                # The end replaces an attribute of the same name, and the association is what it is rendered from.
                path = properties_path + (other_end.name,)
                trace.drop_path(path)
                trace.add(association, "association", path)
                trace.add(other_end, "association_end", path)
            relationship_def = {
                "description": f"Relationship. Model:'https://schema.org/URL'. Reference to {other_end.type.name}",
                "type": "string",
                "format": "uri"
            }
            class_properties[other_end.name] = (
                {"type": "array", "items": relationship_def} if other_end.multiplicity.max > 1 else relationship_def)

        # Create the complete schema structure
        schema_data = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$schemaVersion": "0.0.1",
            "$id": f"https://smart-data-models.github.io/dataModel.{self.model.name}/{class_def.name}/schema.json",
            "title": f"Smart Data models - {class_def.name} schema",
            "modelTags": "",
            "description": (
                class_def.metadata.description if class_def.metadata and class_def.metadata.description
                else f"This class represents {class_def.name} for smart data models implementation"
            ),
            "type": "object",
            "required": ["id", "type"],
            "allOf": [
                {
                    "$ref": "https://smart-data-models.github.io/data-models/common-schema.json#/definitions/GSMA-Commons"
                },
                {
                    "$ref": "https://smart-data-models.github.io/data-models/common-schema.json#/definitions/Location-Commons"
                },
                {
                    "properties": class_properties
                }
            ],
            "derivedFrom": "3GPP TS 28.541",
            "license": ""
        }

        return schema_data

    def _prepare_schema(self, trace: JsonTraceBuilder = None):
        """Builds the regular-mode schema: one entry per class under both
        ``properties`` and ``definitions``, plus the enumerations.

        ``trace`` optionally collects which part of the schema each element is rendered into."""
        enumerations = sorted(self.model.get_enumerations(), key=lambda e: e.name)

        def ref(name):
            return {"$ref": f"#/definitions/{name}"}

        def item_count(member):
            least, most = member.multiplicity.min, member.multiplicity.max
            return {**({"minItems": least} if least else {}),
                    **({"maxItems": most} if most < UNLIMITED_MAX_MULTIPLICITY else {})}

        def class_schema(class_def):
            properties = {}
            local = []  # (element, label, path inside the class schema), traced at each place the class is dumped
            parents = sorted(class_def.parents(), key=lambda c: c.name)
            properties_path = ("allOf", len(parents), "properties")  # the object block follows the parent refs

            def claim(path, *elements):
                # A property replaces an earlier one of the same name: only the last is in the document.
                local[:] = [entry for entry in local if entry[2] != path]
                local.extend((element, label, path) for element, label in elements)

            for parent in parents:
                generalization = next((g for g in class_def.generalizations if g.general is parent), None)
                if generalization is not None:
                    local.append((generalization, "generalization", ("allOf", parents.index(parent))))
            required = []
            for attr in sort_by_timestamp(class_def.attributes):
                if isinstance(attr.type, (Class, Enumeration)):
                    prop_def = ref(attr.type.name)
                else:
                    keywords = zip(("type", "format"), self._get_property_type(attr.type))
                    prop_def = {keyword: value for keyword, value in keywords if value}
                if attr.value_range_constraint() is not None:
                    bounds = {"minimum": attr.min_value, "maximum": attr.max_value}
                    prop_def.update({keyword: bound for keyword, bound in bounds.items() if bound is not None})
                if attr.max_length is not None:
                    prop_def["maxLength"] = attr.max_length
                prop_def.update(self._decimal_bounds(attr))
                if attr.multiplicity.max > 1:
                    prop_def = {"type": "array", "items": prop_def, **item_count(attr)}
                described = {"description": attr.metadata.description} if (
                    attr.metadata and attr.metadata.description) else {}
                if attr.is_read_only:
                    described["readOnly"] = True
                if described:
                    # draft-07 ignores what stands beside a $ref
                    prop_def = {**({"allOf": [prop_def]} if "$ref" in prop_def else prop_def), **described}
                if has_default(attr):
                    if "$ref" in prop_def:
                        prop_def = {"allOf": [prop_def]}  # draft-07 ignores what stands beside a $ref
                    prop_def["default"] = self._json_default(attr)
                elif not (attr.is_optional or attr.is_derived or isinstance(attr.type, Class)):
                    required.append(attr.name)
                properties[attr.name] = prop_def
                claim(properties_path + (attr.name,), (attr, "attribute"))
            for end in sort_by_timestamp(class_def.association_ends()):
                if end.is_navigable:
                    end_def = ref(end.type.name)
                    properties[end.name] = (
                        {"type": "array", "items": end_def, **item_count(end)} if end.multiplicity.max > 1 else end_def
                    )
                    claim(properties_path + (end.name,), (end.owner, "association"), (end, "association_end"))
                    # An end holds the whole other object, which may hold this one: it is not required.
                    required = [name for name in required if name != end.name]
                    if isinstance(end.owner, LinkAssociation) and end is end.owner.role:
                        required.append(end.name)  # nothing requires a link, so the objects it needs end there
            for child in sorted(class_def.specializations(), key=lambda c: c.name):
                properties[child.name] = ref(child.name)
                claim(properties_path + (child.name,))
            if trace is not None:
                trace_by_class[class_def.name] = local
            described = {"description": class_def.metadata.description} if (
                class_def.metadata and class_def.metadata.description) else {}
            return {**described, "allOf": [ref(parent.name) for parent in parents]
                    + [{"type": "object", "properties": properties, "required": required}]}

        trace_by_class = {}
        classes = {c.name: class_schema(c) for c in self.model.classes_sorted_by_inheritance()}
        definitions = {enum.name: {"type": "string",
                                   "enum": [lit.name for lit in sort_by_timestamp(enum.literals)]}
                       for enum in enumerations}
        definitions.update(classes)
        if trace is not None:
            for class_def in self.model.classes_sorted_by_inheritance():
                for root in (("properties",), ("definitions",)):
                    class_path = root + (class_def.name,)
                    trace.add(class_def, "class", class_path)
                    for element, label, path in trace_by_class[class_def.name]:
                        trace.add(element, label, class_path + path)
            for enum in enumerations:
                if enum.name in classes:
                    continue  # a class of the same name replaced the enumeration's definition
                trace.add(enum, "enumeration", ("definitions", enum.name))
                for position, literal in enumerate(sort_by_timestamp(enum.literals)):
                    trace.add(literal, "literal", ("definitions", enum.name, "enum", position))
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": "Generated JSON Schema",
            "type": "object",
            "properties": classes,
            "definitions": definitions,
        }

    def generate(self):
        """
        Generates JSONSchema code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output
        folder.

        Returns:
            None, but store the generated code as a file
        """
        templates_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "templates")
        env = traced_environment(templates_path)

        env.filters['tojson_ordered'] = self.tojson_ordered
        model = self.model
        self.model = with_association_class_links(model, keep_direct=True)
        try:
            self._render(env)
        finally:
            self.model = model

    def _render(self, env):
        """Write the schema, or the schemas and examples of the smart data mode."""
        if self.mode == 'smart_data':
            # Smart Data mode - generate a schema for each class
            template = env.get_template('smart_data_schema.json.j2')

            # Get all classes from the model
            classes = [c for c in self.model.types if isinstance(c, Class)]

            for class_def in classes:
                # Create a directory for each class
                class_dir = path_inside(self.output_dir, class_def.name)
                os.makedirs(class_dir, exist_ok=True)

                # Create examples directory
                examples_dir = os.path.join(class_dir, "examples")
                os.makedirs(examples_dir, exist_ok=True)

                # Prepare schema data for this class
                schema_trace = JsonTraceBuilder("smart_data_schema.json.j2")
                schema_data = self._prepare_smart_data_schema_for_class(class_def, schema_trace)

                # Generate schema.json file
                file_path = os.path.join(class_dir, "schema.json")
                generated_code = template.render(schema=schema_data)
                write_json_traced(self, f"{class_def.name}/schema.json", generated_code, schema_data, schema_trace,
                                  trace_source(class_def, "smart_data_schema.json.j2#schema"),
                                  output_dir=self.output_dir)

                # Generate all required example files; each is generated from the class as a whole, and its
                # keys from the class's attributes and association ends.
                example_trace = JsonTraceBuilder("example.json")
                base_example = self.generate_base_example(class_def, example_trace)
                example_source = trace_source(class_def, "example.json#example")

                def write_example(file_name, document):
                    write_json_traced(self, f"{class_def.name}/examples/{file_name}", json.dumps(document, indent=2),
                                      document, example_trace, example_source, output_dir=self.output_dir)

                # example.json (key-value format)
                write_example("example.json", base_example)

                # example-normalized.json (NGSI v2 normalized format)
                write_example("example-normalized.json", self.generate_normalized_example(base_example))

                # example.jsonld (JSON-LD format)
                write_example("example.jsonld", self.generate_jsonld_example(base_example))

                # example-normalized.jsonld (NGSI-LD normalized format)
                write_example("example-normalized.jsonld",
                              self.generate_normalized_jsonld_example(base_example))

                # Create ADOPTERS.yaml and notes.yaml in each class directory
                adopters_file_path = os.path.join(class_dir, "ADOPTERS.yaml")
                notes_file_path = os.path.join(class_dir, "notes.yaml")

                with open(adopters_file_path, mode="w", encoding='utf-8') as f:
                    f.write("# List of adopters\n")

                with open(notes_file_path, mode="w", encoding='utf-8') as f:
                    f.write("# Notes about the data model\n")

                logger.info("Smart Data schema for %s generated in: %s", class_def.name, file_path)
        else:
            # Regular JSON Schema mode
            template = env.get_template('json_schema.json.j2')
            file_path = self.build_generation_path(file_name="json_schema.json")

            schema_trace = JsonTraceBuilder("json_schema.json.j2")
            schema = self._prepare_schema(schema_trace)
            generated_code = template.render(schema=schema)
            write_json_traced(self, "json_schema.json", generated_code, schema, schema_trace)
            logger.info("Code generated in the location: %s", file_path)

    def generate_example(self, schema_str):
        """Generates an example JSON based on the rendered schema string."""
        schema = json.loads(schema_str)

        title = schema.get('title', 'Entity')
        match = re.search(r'Smart Data models - (\w+)', title)
        model_name = match.group(1) if match else title

        # Extract all properties
        all_props = {}
        if 'properties' in schema:
            all_props = schema['properties']
        else:
            for block in schema.get('allOf', []):
                if 'properties' in block:
                    all_props.update(block['properties'])

        # Build NGSI-LD example
        example_obj = {
            "id": f"urn:ngsi-ld:{model_name}:{model_name}-001",
            "type": model_name
        }

        for prop, details in all_props.items():
            ngsi_type, value = extract_example_and_type(prop, details)
            example_obj[prop] = {
                "type": ngsi_type,
                "value": value
            }

        return json.dumps(example_obj, indent=4)

    def generate_base_example(self, class_def, trace: JsonTraceBuilder = None):
        """Generate a base example in key-value format.

        ``trace`` optionally collects which key each attribute and association end is rendered into."""
        example = {
            "id": f"urn:ngsi-ld:{class_def.name}:{class_def.name}-001",
            "type": class_def.name
        }

        # Add common Smart Data Model properties
        example.update({
            "name": "example-name",
            "description": "example-description",
            "dateCreated": "2025-06-25T08:00:00Z",
            "dateModified": "2025-06-30T14:15:00Z",
            "source": "https://example.org/source"
        })

        attributes, links = self._smart_data_members(class_def)
        for attr in attributes:
            value = self._get_example_value_for_attribute(attr)
            example[attr.name] = [value] if attr.multiplicity.max > 1 else value
            if trace:
                trace.drop_path((attr.name,))
                trace.add(attr, "attribute", (attr.name,))

        for association, other_end in links:
            reference = f"urn:ngsi-ld:{other_end.name}:{other_end.name}-01"
            example[other_end.name] = [reference] if other_end.multiplicity.max > 1 else reference
            if trace:
                trace.drop_path((other_end.name,))
                trace.add(association, "association", (other_end.name,))
                trace.add(other_end, "association_end", (other_end.name,))

        return example

    def generate_normalized_example(self, base_example):
        """Generate NGSI v2 normalized example."""
        normalized = {}

        for key, value in base_example.items():
            if key in ["id", "type"]:
                normalized[key] = value
            else:
                # Determine the NGSI type based on the value
                if _is_reference(value):
                    normalized[key] = {
                        "type": "Relationship",
                        "value": value
                    }
                elif isinstance(value, str) and ("date" in key.lower() or "time" in key.lower()):
                    normalized[key] = {
                        "type": "DateTime",
                        "value": value
                    }
                elif isinstance(value, bool):
                    normalized[key] = {
                        "type": "Boolean",
                        "value": value
                    }
                elif isinstance(value, (int, float)):
                    normalized[key] = {
                        "type": "Number",
                        "value": value
                    }
                elif isinstance(value, list):
                    normalized[key] = {
                        "type": "StructuredValue",
                        "value": value
                    }
                else:
                    normalized[key] = {
                        "type": "Text",
                        "value": value
                    }

        return normalized

    def generate_jsonld_example(self, base_example):
        """Generate JSON-LD example."""
        jsonld = base_example.copy()
        jsonld["@context"] = [
            "https://smartdatamodels.org/context.jsonld"
        ]
        return jsonld

    def generate_normalized_jsonld_example(self, base_example):
        """Generate NGSI-LD normalized example."""
        normalized_jsonld = {}

        for key, value in base_example.items():
            if key in ["id", "type"]:
                normalized_jsonld[key] = value
            else:
                # Create NGSI-LD format
                if _is_reference(value):
                    normalized_jsonld[key] = {
                        "type": "Relationship",
                        "object": value
                    }
                elif isinstance(value, str) and ("date" in key.lower() or "time" in key.lower()):
                    normalized_jsonld[key] = {
                        "type": "Property",
                        "value": {
                            "@type": "DateTime",
                            "@value": value
                        }
                    }
                else:
                    normalized_jsonld[key] = {
                        "type": "Property",
                        "value": value
                    }

        normalized_jsonld["@context"] = [
            "https://smartdatamodels.org/context.jsonld"
        ]

        return normalized_jsonld

    def _get_example_value_for_attribute(self, attr):
        """Get example value for a specific attribute."""
        if isinstance(attr.type, Enumeration):
            return sort_by_timestamp(attr.type.literals)[0].name if attr.type.literals else "enum-value"
        if attr.type.name == "float" and attr.precision is not None:
            # An example that fits the DECIMAL(precision, scale) the value is stored in
            largest = 10 ** min(attr.precision - attr.scale, 1) - 10 ** -attr.scale
            return round(min(self.EXAMPLES["float"], largest), attr.scale)
        return self.EXAMPLES.get(attr.type.name, f"example-{attr.name}")

    @staticmethod
    def tojson_ordered(value, indent=4, base_indent=0):
        """
        Serializes ordered JSON with additional indentation only for internal lines,
        keeping the first line without extra indentation.

        Args:
            value (dict or list): The JSON structure to serialize.
            indent (int): Number of spaces to indent per level.
            base_indent (int): Extra spaces added to all lines except the first.

        Returns:
            str: JSON string with properly formatted indentation.
        """
        json_str = json.dumps(value, indent=indent)
        lines = json_str.splitlines()

        if base_indent > 0 and len(lines) > 1:
            pad = ' ' * base_indent
            lines = [lines[0]] + [pad + line for line in lines[1:]]

        return '\n'.join(lines)


def _is_reference(value) -> bool:
    """Whether an example value refers to another entity, or is a list that does."""
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(isinstance(item, str) and item.startswith("urn:ngsi-ld:") for item in values)


def extract_example_and_type(prop, details):
    """Infer NGSI type and value based on JSON schema, handling anyOf, array, and formats."""

    # anyOf: look for 'format' or 'type'
    if 'anyOf' in details:
        option = details['anyOf'][-1]  # Take the last option only
        ngsi_type, value = extract_example_and_type(prop, option)
        return ngsi_type, value

    # array: process items
    if details.get('type') == 'array':
        items = details.get('items', {})
        ngsi_type, item_value = extract_example_and_type(prop, items)
        return ngsi_type, [item_value]

    # Use type and format to determine NGSI type
    ngsi_type = get_ngsi_type(details)
    value = get_example_value(prop, details)

    return ngsi_type, value

def get_example_value(prop, details):
    """Returns a mock example value based on the schema property definition."""

    # Handle anyOf by recursively checking the first valid option
    if 'anyOf' in details:
        for option in details['anyOf']:
            val = get_example_value(prop, option)
            if val is not None:
                return val

    # Handle arrays by generating example for each item
    if details.get('type') == 'array':
        items = details.get('items', {})
        item_val = get_example_value(prop, items)
        return [item_val]

    t = details.get('type')
    fmt = details.get('format')
    enum = details.get('enum')

    if enum:
        return enum[0]

    # Generate values based on type/format
    if t == 'string':
        if fmt == 'uri':
            return f"urn:ngsi-ld:{prop}:{prop}-001"
        elif fmt == 'date':
            return "2023-10-01"
        elif fmt == 'date-time':
            return "2023-10-01T12:00:00Z"
        elif fmt == 'time':
            return "14:30:00Z"
        elif fmt == 'duration':
            return "PT8H"
        else:
            return f"example-{prop}"

    if t == 'integer':
        return 30

    if t == 'number':
        return 30 if "money" in prop.lower() else 3.14

    if t == 'boolean':
        return True

    if t == 'object':
        return {"exampleKey": "exampleValue"}

    return f"example-{prop}"

def get_ngsi_type(details):
    """Determines the NGSI type label based on JSON Schema field definition."""

    t = details.get('type')
    fmt = details.get('format')

    # Direct relationship: string + uri format
    if t == 'string' and fmt == 'uri':
        return 'Relationship'

    # Arrays may contain relationships via anyOf in items
    if t == 'array':
        items = details.get('items', {})

        # If items has anyOf, check if any option is uri
        if isinstance(items, dict) and 'anyOf' in items:
            for option in items['anyOf']:
                # If option is a relationship, return it
                if option.get('type') == 'string' and option.get('format') == 'uri':
                    return 'Relationship'

        # If items is directly a uri string type
        if isinstance(items, dict) and items.get('type') == 'string' and items.get('format') == 'uri':
            return 'Relationship'

        # Fallback for arrays
        return 'Property'

    # Format-based DateTime detection (handle case-insensitive)
    if fmt and fmt.lower() in ('date-time', 'datetime', 'date', 'time'):
        return 'DateTime'

    # Default mapping
    mapping = {
        'string': 'Text',
        'integer': 'Number',
        'number': 'Number',
        'boolean': 'Boolean',
        'object': 'StructuredValue'
    }

    return mapping.get(t, 'Property')
