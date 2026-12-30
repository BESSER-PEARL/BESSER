"""The generated Java compiles, checked with ``javac`` against stand-ins of the Spring, JPA and Jackson types it uses.

The stand-ins have the signatures the templates need and do nothing: no library is downloaded.
"""

import re
import subprocess

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization,
    IntegerType, Method, Multiplicity, Parameter, Property, StringType, TimeDeltaType,
)
from besser.generators.spring import SpringBackendGenerator

JPA, WEB = "jakarta.persistence.", "org.springframework.web.bind.annotation."
MAPPED = 'String mappedBy() default ""; '
COLUMN = 'String name() default ""; boolean nullable() default true; '
#: Annotation -> its elements.
ANNOTATIONS = {
    **{JPA + name: "" for name in ("Entity", "Id", "MappedSuperclass")},
    JPA + "Table": 'String name(); UniqueConstraint[] uniqueConstraints() default {};',
    JPA + "UniqueConstraint": "String[] columnNames();",
    JPA + "Column": COLUMN + "int length() default 255;",
    JPA + "JoinColumn": COLUMN,
    JPA + "JoinTable": "String name(); JoinColumn[] joinColumns(); JoinColumn[] inverseJoinColumns();",
    JPA + "OneToOne": MAPPED + "boolean optional() default true;",
    JPA + "ManyToOne": "boolean optional() default true;",
    JPA + "OneToMany": MAPPED + "CascadeType[] cascade() default {};",
    JPA + "ManyToMany": MAPPED,
    JPA + "GeneratedValue": "GenerationType strategy();",
    JPA + "Enumerated": "EnumType value();",
    "com.fasterxml.jackson.annotation.JsonIgnore": "",
    "com.fasterxml.jackson.annotation.JsonIgnoreProperties": "String[] value();",
    **{WEB + name: "" for name in ("RestController", "PathVariable", "RequestBody")},
    **{WEB + name + "Mapping": "String[] value() default {};" for name in ("Request", "Get", "Post", "Put", "Delete")},
    "org.springframework.beans.factory.annotation.Autowired": "",
    "org.springframework.data.jpa.repository.Query": "String value();",
    "org.springframework.stereotype.Service": "",
    "org.springframework.stereotype.Repository": "",
    "org.springframework.boot.autoconfigure.SpringBootApplication": "",
}
TYPES = {
    JPA + "CascadeType": "enum CascadeType { REMOVE }",
    JPA + "GenerationType": "enum GenerationType { IDENTITY }",
    JPA + "EnumType": "enum EnumType { STRING }",
    "org.springframework.boot.SpringApplication":
        "class SpringApplication { public static void run(Class<?> main, String[] args) { } }",
    "org.springframework.data.jpa.repository.JpaRepository":
        "interface JpaRepository<T, ID> { java.util.List<T> findAll(); java.util.Optional<T> findById(ID id); "
        "<S extends T> S save(S entity); void delete(T entity); }",
    "org.springframework.http.ResponseEntity":
        "class ResponseEntity<T> { public static <T> ResponseEntity<T> ok(T body) { return null; } "
        "public interface Builder { <T> ResponseEntity<T> build(); } "
        "public static Builder notFound() { return null; } public static Builder noContent() { return null; } "
        "public static Builder status(int status) { return null; } }",
}


@pytest.fixture
def compile_project(tmp_path, javac):
    """Generates the project of a model and compiles its main sources. Returns a function: class -> its entity."""
    def compile_(model):
        stubs = tmp_path / "stubs"
        for name, body in {**{name: f"@interface {name.rpartition('.')[2]} {{ {elements} }}"
                              for name, elements in ANNOTATIONS.items()}, **TYPES}.items():
            path = stubs / f"{name.replace('.', '/')}.java"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"package {name.rpartition('.')[0]};\npublic {body}\n", encoding="utf-8")
        project = tmp_path / "project"
        SpringBackendGenerator(model, output_dir=str(project)).generate()
        done = subprocess.run([javac, "-d", str(tmp_path / "classes"), *map(str, stubs.rglob("*.java")),
                               *map(str, (project / "src/main").rglob("*.java"))],
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        return lambda name: next(project.rglob(f"entity/{name}.java")).read_text(encoding="utf-8")
    return compile_


def _class(name, *attributes, **settings):
    return Class(name, attributes={Property("id", IntegerType, is_id=True), *attributes}, **settings)


def _list_of(first, second, low=1):
    return BinaryAssociation(f"{first.name}_{second.name}", {
        Property("owner", first, multiplicity=Multiplicity(low, 1)),
        Property(f"{second.name.lower()}s", second, multiplicity=Multiplicity(0, "*"))})


def test_an_ordinary_model(compile_project):
    customer = _class("Customer", Property("name", StringType, max_length=40))
    purchase = _class("Purchase", Property("total", FloatType, default_value=9.5))
    entity = compile_project(DomainModel("Shop", types={customer, purchase}, associations={_list_of(customer, purchase)}))
    assert "import jakarta.persistence.Table;" in entity("Customer")


@pytest.mark.parametrize("name", [
    "Table", "Service", "Entity", "Column", "Id", "List", "Optional", "Repository", "ArrayList", "ResponseEntity"])
def test_a_class_called_like_a_library_type(compile_project, name):
    """A restaurant has tables and a salon has services."""
    named, guest = _class(name, Property("label", StringType)), _class("Guest")
    compile_project(DomainModel("Shop", types={named, guest}, associations={
        _list_of(named, guest), BinaryAssociation("Likes", {
            Property("fans", guest, multiplicity=Multiplicity(0, "*")),
            Property("liked", named, multiplicity=Multiplicity(0, "*"))})}))


def test_an_enumeration_called_like_a_library_type(compile_project):
    duration = Enumeration("Duration", {EnumerationLiteral("SHORT"), EnumerationLiteral("LONG")})
    kind = Enumeration("EnumType", {EnumerationLiteral("NEW")})
    visit = _class("Visit", Property("size", duration, default_value="LONG"), Property("kind", kind),
                   Property("lasts", TimeDeltaType, default_value="1:30:00"), Property("day", DateType))
    entity = compile_project(DomainModel("Shop", types={duration, kind, visit}))("Visit")
    assert "Duration size = Duration.LONG;" in entity
    assert "java.time.Duration lasts = java.time.Duration.ofSeconds(5400);" in entity


def test_an_operation_that_is_an_accessor_is_written_once(compile_project):
    """The accessor stays: an operation without a body would lose the value, and its name is that of the JSON."""
    account = _class("Account", Property("name", StringType), methods={
        Method("getName", type=StringType), Method("setName", parameters=[Parameter("value", StringType)]),
        Method("getTasks", type=StringType)})
    task = _class("Task")
    entity = compile_project(DomainModel("Shop", types={account, task}, associations={_list_of(account, task)}))("Account")
    assert re.findall(r"public (\S+) (get\w+)\(", entity) == [
        ("Integer", "getId"), ("String", "getName"), ("List<Task>", "getTasks")]
    assert "return this.name;" in entity


def test_attributes_with_names_that_clash_or_that_spring_misreads(compile_project):
    page = _class("Page", *(Property(name, StringType) for name in (
        "web_page", "webpage", "webPage", "hidden", "_hidden", "aB", "ab", "URL", "class", "class_", "Class", "_1st", "é", "ü")))
    query = _class("Query", Property("opens_at", DateType), Property("_pages", StringType), Property("Class", IntegerType))
    seat = _class("Seat")
    compile_project(DomainModel("Shop", types={page, query, seat}, associations={
        _list_of(query, page), BinaryAssociation("Seats", {
            Property("Class", seat, multiplicity=Multiplicity(1, 1)),
            Property("pages", page, multiplicity=Multiplicity(0, "*"))})}))


def test_what_is_left_out_is_in_the_warnings(tmp_path):
    boat, car = _class("Boat"), Class("Car", {Property("doors", IntegerType)})
    amphi = Class("Amphi", {Property("name", StringType)}, methods={
        Method("getName", type=StringType, code="return this.name.trim();")})
    SpringBackendGenerator(DomainModel("Shop", types={boat, car, amphi}, generalizations={
        Generalization(general=parent, specific=amphi) for parent in (boat, car)}), output_dir=str(tmp_path)).generate()
    warnings = (tmp_path / "GENERATION_WARNINGS.md").read_text(encoding="utf-8")
    assert "Amphi.getName(): its body in the model is left out" in warnings
    assert "Amphi extends Boat only" in warnings and "Car are left out" in warnings


def test_what_the_database_and_the_api_refuse(compile_project, tmp_path):
    """The names of H2 (``order``, ``value``, ``Group``) stopped the table from being made; a second record with the key
    of a first replaced it; a required enumeration was stored empty."""
    kind = Enumeration("Kind", {EnumerationLiteral("ROAD"), EnumerationLiteral("CITY")})
    group = Class("Group", {Property("order", IntegerType), Property("value", StringType), Property("code", StringType, is_id=True),
                            Property("webKind", kind), Property("other", kind, is_optional=True)})
    entity = compile_project(DomainModel("Shop", types={kind, group}))("Group")
    assert re.findall(r"@Enumerated\(EnumType.STRING\)\s+(@Column\(nullable = false\))?\s*public Kind (\w+);", entity) == [
        ("", "other"), ("@Column(nullable = false)", "webKind")]
    sources = {path.name: path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file()
               and path.name in ("application.properties", "GroupController.java")}
    assert "spring.jpa.properties.hibernate.auto_quote_keyword=true" in sources["application.properties"].splitlines()
    create = sources["GroupController.java"].split("@PostMapping")[1].split("@PutMapping")[0]
    assert create.index("status(409)") < create.index("ResponseEntity.ok")
