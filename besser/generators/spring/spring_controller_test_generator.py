"""Writes the JUnit 5 + MockMvc tests of the REST controllers of a generated Spring Boot project."""

from functools import cached_property

from besser.BUML.metamodel.structural import Class, DomainModel, Enumeration, Property
from besser.generators.association_classes import class_links
from besser.utilities.generation_trace import trace_source
from besser.generators.spring._sub_generator import SpringSubGenerator, build_environment
from besser.generators.spring.spring_entity_generator import GENERATED_ID_TYPES
from besser.generators.spring.java_types import (
    SAMPLE_JAVA_VALUES,
    get_id_attribute,
    is_many,
    java_type_for,
    java_type_import,
    to_java_accessor_suffix,
    to_java_class_name,
    to_java_identifier,
    validate_java_package,
)

#: Imports every controller test uses.
TEST_IMPORTS = (
    "com.fasterxml.jackson.databind.ObjectMapper",
    "org.junit.jupiter.api.Test",
    "org.springframework.beans.factory.annotation.Autowired",
    "org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc",
    "org.springframework.boot.test.context.SpringBootTest",
    "org.springframework.http.MediaType",
    "org.springframework.test.web.servlet.MockMvc",
)

UUID_LENGTH = 36


class SpringControllerTestGenerator(SpringSubGenerator):
    """Generates one ``<Class>ControllerTests`` per controller: a create, read, update, delete round trip
    (internal helper)."""

    def __init__(self, model: DomainModel,
                 entity_package_name: str,
                 output_dir: str = "./generated/controller",
                 package_name: str = "com.example.controller"):
        super().__init__(model, output_dir)

        self.package_name: str = validate_java_package(package_name)
        self.entity_package_name: str = validate_java_package(entity_package_name)

    def generate(self):
        for cls in self.concrete_classes():
            self._generate_test_file(cls)

    def _generate_test_file(self, cls: Class):
        class_name: str = to_java_class_name(cls.name)
        env = build_environment(trim_blocks=True, lstrip_blocks=True)
        template = env.get_template("controller_test.java.j2")

        imports: set[str] = {*TEST_IMPORTS, f"{self.entity_package_name}.{class_name}"}
        values = self._sample_values(cls, imports)
        linked = self._linked_samples(cls, imports)
        id_attr = get_id_attribute(cls)
        id_type: str = java_type_for(id_attr.type, self.model_type_names)
        # The update round trip changes a String attribute other than the key, when there is one.
        updated = next((value for value in values if value["type"] == "String" and not value["is_id"]), None)

        context = {
            "package": self.package_name,
            "imports": sorted(imports),
            "static_imports": self._static_imports(updated is not None),
            "cls": class_name,
            "route": class_name[0].lower() + class_name[1:],
            "values": values,
            "links": self._sample_links(cls),
            "linked": linked,
            "id_type": id_type,
            "id_accessor": to_java_accessor_suffix(id_attr.name),
            "updated": updated,
            "updated_text": "updated"[:updated["max_length"]] if updated else None,
        }

        self.write(f"{class_name}ControllerTests.java", template.render(**context),
                   trace_source(cls, "controller_test.java.j2#class"))

    def _required_ends(self, cls: Class) -> list[Property]:
        """What a sample of ``cls`` is refused without: the ends of an association class and the mandatory ones."""
        return [*(link.role for link in class_links(cls, inherited=True)),
                *sorted((end for end in cls.all_association_ends() if end in self.required_ends),
                        key=lambda end: end.name)]

    @cached_property
    def _rounds(self) -> dict[Class, int]:
        """When a sample of each class can be saved: those that require no other object first."""
        rounds: dict[Class, int] = {}
        for number, _ in enumerate(self.classes):
            ready = [cls for cls in self.concrete_classes() if cls not in rounds
                     and all(any(kind in rounds for kind in self._kinds(end.type)) for end in self._required_ends(cls))]
            rounds.update(dict.fromkeys(ready, number))
        return rounds

    def _links(self, cls: Class) -> list[tuple[Property, Class]]:
        """The ends a sample of ``cls`` sets and the class of the object it links there. For an abstract class that
        is the first of its subclasses whose own sample does not need one of ``cls`` again."""
        own_round = self._rounds.get(cls, len(self.classes))
        links = []
        for end in self._required_ends(cls):
            kinds = [kind for kind in self._kinds(end.type) if self._rounds.get(kind, own_round) < own_round]
            links.extend((end, kind) for kind in kinds[:1])
        return links

    def _sample_links(self, cls: Class) -> list[dict]:
        """The setter calls that link a sample to the objects it requires."""
        return [{"accessor": to_java_accessor_suffix(end.name), "cls": to_java_class_name(linked.name)}
                for end, linked in self._links(cls)]

    def _linked_samples(self, cls: Class, imports: set[str]) -> list[dict]:
        """The classes a sample of ``cls`` is linked to, directly or through another object it requires."""
        found: list[Class] = []
        pending = [cls]
        while pending:
            for _, linked in self._links(pending.pop()):
                if linked not in found:
                    found.append(linked)
                    pending.append(linked)
        samples = []
        for linked in sorted(found, key=lambda c: c.name):
            name = to_java_class_name(linked.name)
            imports.add(f"{self.entity_package_name}.{name}")
            values = self._sample_values(linked, imports)
            for value in values:
                # Each call saves a new object: saving the same two twice would link the same pair twice.
                if value["is_id"] and value["type"] == "String":
                    value["literal"] = "java.util.UUID.randomUUID().toString()"
                    if value["max_length"] is not None and value["max_length"] < UUID_LENGTH:
                        value["literal"] += f".substring(0, {value['max_length']})"
            samples.append({"cls": name, "route": name[0].lower() + name[1:],
                            "values": values, "links": self._sample_links(linked)})
        return samples

    def _required_ends(self, cls: Class) -> list[Property]:
        """What a sample of ``cls`` is refused without: the ends of an association class and the mandatory ones."""
        return [*(link.role for link in class_links(cls, inherited=True)),
                *sorted((end for end in cls.all_association_ends() if end in self.required_ends),
                        key=lambda end: end.name)]

    @staticmethod
    def _kinds(cls: Class) -> list[Class]:
        """The classes an object of type ``cls`` can have."""
        return [kind for kind in (cls, *sorted(cls.all_specializations(), key=lambda c: c.name))
                if not kind.is_abstract]

    def _sample_values(self, cls: Class, imports: set[str]) -> list[dict]:
        """The setter calls that fill a sample entity: every single-valued attribute, inherited ones included,
        except a database-generated key. Lists stay empty; types with no sample value are left unset."""
        values = []
        for attr in sorted(cls.all_attributes(), key=lambda a: a.name):
            java_type = java_type_for(attr.type, self.model_type_names)
            if is_many(attr.multiplicity) or (attr.is_id and java_type in GENERATED_ID_TYPES):
                continue
            if isinstance(attr.type, Enumeration) and attr.type.literals:
                literal = sorted(to_java_identifier(literal.name) for literal in attr.type.literals)[0]
                sample = f"{java_type}.{literal}"
                imports.add(f"{self.entity_package_name}.{java_type}")
            elif (short_name := java_type.rsplit(".", 1)[-1]) in SAMPLE_JAVA_VALUES:
                sample = SAMPLE_JAVA_VALUES[short_name].replace(f"{short_name}.", f"{java_type}.")
                type_import = java_type_import(java_type)
                if type_import:
                    imports.add(type_import)
            else:
                continue
            if java_type == "String":
                sample = f'"{sample[1:-1][:attr.max_length]}"'
            elif java_type == "Double" and attr.precision is not None:
                sample = self._decimal_sample(attr.precision, attr.scale)
            values.append({"accessor": to_java_accessor_suffix(attr.name), "literal": sample,
                           "type": java_type, "is_id": attr.is_id, "max_length": attr.max_length})
        return values

    @staticmethod
    def _decimal_sample(precision: int, scale: int) -> str:
        """A Java ``Double`` literal that fits a DECIMAL(precision, scale) column: 1.5 when it has a digit before and
        after the point, else the one digit that does."""
        if precision == scale:
            return "0.5"
        return "1.5" if scale else "1.0"

    @staticmethod
    def _static_imports(asserts_a_value: bool) -> list[str]:
        assertions = ["org.junit.jupiter.api.Assertions.assertEquals"] if asserts_a_value else []
        requests = "org.springframework.test.web.servlet.request.MockMvcRequestBuilders"
        return [*assertions, "org.junit.jupiter.api.Assertions.assertNotNull",
                *(f"{requests}.{verb}" for verb in ("delete", "get", "post", "put")),
                "org.springframework.test.web.servlet.result.MockMvcResultMatchers.status"]
