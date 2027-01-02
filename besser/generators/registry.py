"""The one list of BESSER's code generators.

The web editor backend (``SUPPORTED_GENERATORS``) and the Spec-Driven Agent
(its ``generate_*`` tools) are both derived from ``GENERATORS``. Registering a
generator is one entry here. Generator classes are imported only on
``load_class()``, so importing this module pulls in no generator or optional
dependency.

What a user can choose is declared here too, once per option (``GeneratorOption``):
the check of the values (``runner.check_options``), the command line, the web editor's
generate dialog (``GET /besser_api/generators``), the agent's tool parameters and the
tables of ``docs/source/generators/options.rst`` are derived from ``GeneratorSpec.declared``.
"""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class GeneratorOption:
    """One option of a generator: a keyword argument of its constructor."""

    name: str
    # A few words, the option's name in the web editor.
    label: str
    # What the option does, in one plain sentence.
    description: str
    # JSON Schema type: boolean, integer, string or array (of strings, or of ``items``).
    type: str = "boolean"
    # The allowed values, for an array those of its items; empty = any value of the type.
    choices: tuple[str, ...] = ()
    # How the web editor shows them, in the same order; empty = as they are.
    choice_labels: tuple[str, ...] = ()
    # Values the web editor proposes for a text that can be any other one.
    suggestions: tuple[str, ...] = ()
    # Passed to the generator when a caller leaves the option out. None = nothing is passed,
    # and ``unset`` says what the generator then does.
    default: Any = None
    # The value the constructor uses when it is given none, for an option without ``default``.
    unset: Any = None
    items: str = "string"
    # Values of a saved configuration that are still taken and change nothing; not offered.
    also_accepted: tuple[str, ...] = ()
    # What the value names in the model: "class" = one of its classes. ``build_generator`` checks it.
    names: str | None = None
    # The option can be switched off by giving it no value.
    optional: bool = False
    # What a request to the web editor's API may also call it, from before it had one name everywhere.
    former_name: str | None = None
    # What the model must hold for the option to have an effect, in a few words; None = nothing.
    needs: str | None = None
    # Values of an array that are given by themselves, also without a list: "auto".
    alone: tuple[str, ...] = ()
    # Offered to the Spec-Driven Agent as a parameter of the generator's tool. False for what only the owner decides.
    agent: bool = True
    # Offered in the web editor. False for what only matters to an app that is there already: the editor writes a new one.
    editor: bool = True
    # Rarely needed: the web editor folds it under the others.
    more: bool = False

    @property
    def effective_default(self) -> Any:
        """The value that applies when the option is left out; None when that is no value of its own."""
        return copy.deepcopy(self.unset if self.default is None else self.default)

    def schema(self) -> dict[str, Any]:
        """The option as a JSON Schema property."""
        schema: dict[str, Any] = {"type": self.type}
        if self.type == "array":
            accepted = [*self.choices, *self.also_accepted]
            schema["items"] = {"type": self.items, **({"enum": accepted} if accepted else {})}
        elif self.choices:
            schema["enum"] = list(self.choices)
        schema["description"] = self.description
        if self.default is not None:
            schema["default"] = copy.deepcopy(self.default)
        return schema


@dataclass(frozen=True)
class AgentTool:
    """How the Spec-Driven Agent offers a generator as an LLM tool."""

    name: str
    # What the generator produces, in a few words; not sent to the LLM.
    label: str
    description: str
    # Models the tool needs loaded: domain, gui, quantum, object, agent, bpmn, nn. The
    # generator's ``model`` is the domain model when one is needed, else the one listed.
    requires: frozenset[str]
    # The workspace folder the generator writes into.
    output_dir: str
    # JSON Schema ``properties`` of the tool's input; each is passed to the generator's
    # constructor by name, its ``default`` when the call omits it. ``GeneratorSpec`` fills it
    # with the options declared for the agent.
    parameters: dict[str, Any] = field(default_factory=dict)
    # What the generator takes from the run besides its model and the parameters, by
    # constructor argument: ``gui_model``, ``app_name``, ``readme`` (off: the run writes one for
    # the whole output), ``agent_model`` (with its ``agent_config``, given only when a screen of
    # the GUI uses the agent).
    inputs: tuple[str, ...] = ()

    def schema(self) -> dict[str, Any]:
        """The tool definition sent to the LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {"type": "object", "properties": copy.deepcopy(self.parameters)},
        }


@dataclass(frozen=True)
class GeneratorSpec:
    """One code generator and where it is offered."""

    id: str
    class_path: str  # "package.module:ClassName"
    category: str
    output_type: str  # "file" or "zip"
    file_extension: str
    requires_class_diagram: bool = True
    # The non-class diagram the generator consumes (e.g. ``NNDiagram``); None = the class diagram.
    required_diagram_type: str | None = None
    # Download name; None falls back to ``<id>_output<file_extension>``.
    download_filename: str | None = None
    # Single-file generators: download under the name the generator chose.
    keep_generated_filename: bool = False
    # What the generator needs besides one diagram (e.g. a GUI model), so
    # ``/generate-output``, which carries one, cannot run it; None = one is enough.
    needs_beyond_one_diagram: str | None = None
    agent_tool: AgentTool | None = None
    # The models the constructor takes, in argument order, before ``output_dir``:
    # domain, gui, object, agent, quantum, nn, bpmn, deployment (the cloud
    # infrastructure Terraform provisions) or uml_deployment (a UML deployment diagram).
    models: tuple[str, ...] = ("domain",)
    # The options, in the order they are shown. Adding one is one entry here.
    declared: tuple[GeneratorOption, ...] = ()
    # Options written as JSON Schema ``properties``: those of a registered generator (``besser.toml``).
    extra_options: dict[str, Any] = field(default_factory=dict)
    # What the generator produces, for a generator without an agent tool; see ``summary``.
    label: str | None = None

    def __post_init__(self) -> None:
        if self.agent_tool:
            offered = {option.name: option.schema() for option in self.declared if option.agent}
            object.__setattr__(self, "agent_tool", replace(self.agent_tool, parameters=offered))

    @property
    def summary(self) -> str:
        """What the generator produces, in a few words: the agent tool's label, else ``label``."""
        return self.agent_tool.label if self.agent_tool else self.label

    @property
    def options(self) -> dict[str, Any]:
        """JSON Schema ``properties`` of every option ``run_generator`` accepts.

        Each is a keyword argument of the generator's constructor: the ``declared``
        ones plus ``extra_options``.
        """
        return {**{option.name: option.schema() for option in self.declared}, **copy.deepcopy(self.extra_options)}

    def load_class(self) -> type:
        module_name, _, class_name = self.class_path.partition(":")
        return getattr(importlib.import_module(module_name), class_name)

    @property
    def supports_regenerate(self) -> bool:
        """Whether the generator takes part in ``regenerate()`` (its class sets ``regenerable``).

        Imports the generator class. One built with certain options can still refuse
        (``GeneratorInterface._regeneration_refusal``).
        """
        return bool(self.load_class().regenerable)


_DOMAIN = frozenset({"domain"})
_DOMAIN_GUI = frozenset({"domain", "gui"})
_RULES = GeneratorOption(
    name="ocl_check_constraints",
    label="Rules checked by the database",
    description="Write the simple OCL constraints of the model as CHECK constraints of the tables",
    default=False, needs="an OCL constraint",
)
_COMPONENTS = GeneratorOption(
    name="components", label="Extra components", type="array", more=True,
    description="Components to write although no page uses them, for code of your own, such as FormBlock",
)
_UNIFORM_RESPONSES = GeneratorOption(
    # Off by default: deployed apps and their clients read the historical shapes. ``besser init`` turns it on.
    name="uniform_responses",
    label="Same answer shape for every class",
    description=(
        "Creating, updating and listing answer in the same JSON shape as reading one record, for every class; "
        "otherwise the shape depends on the links of the class"
    ),
    default=False,
)
_LIST_SEARCH = GeneratorOption(
    name="list_search",
    label="Search and number ranges in lists",
    description=(
        "Lists of the API can also be searched by one text in all text attributes (search=) and filtered by the "
        "lowest and highest value of a number (price_from=, price_to=)"
    ),
    default=False,
)
#: The groups of routes that ``extra_routes`` names (see ``backend/route_choice.py``).
EXTRA_ROUTES = ("bulk", "paginated", "links")
_ROUTE_GROUPS = "bulk = /x/bulk/, paginated = /x/paginated/, links = /x/{id}/<end>/; none = no such route; auto = "


def _extra_routes(auto: str) -> GeneratorOption:
    # No default: left out, every route is written, as before the option existed.
    return GeneratorOption(
        name="extra_routes", label="Extra routes", type="array", choices=("auto", "none", *EXTRA_ROUTES),
        choice_labels=("Automatic", "None", "Several records at once", "Pages of a list", "Links of a record"),
        alone=("auto", "none"), unset=list(EXTRA_ROUTES), more=True,
        description=f"Routes besides create, read, update, delete and search: {_ROUTE_GROUPS}{auto}",
    )


_DOCS = GeneratorOption(
    name="docs", label="README and API.md", unset=True, more=True,
    description="Write README.md (how to run it) and API.md (its routes); api_contract.json is always written",
)
_REMOVE_LEFT_OUT = GeneratorOption(
    name="remove_left_out", label="Remove what the settings leave out", default=False, agent=False, editor=False,
    description=(
        "Generating again keeps the routes and files that the app has and the settings leave out, and a warning lists "
        "them. This takes them out"
    ),
)
_API_TESTS = GeneratorOption(
    name="tests",
    label="API tests",
    description="Also write tests that create, read, update and delete a record of each class (pytest, in tests/)",
    unset=False,  # left out, an app that was generated with them keeps them
)
_DBMS = {
    "choices": ("sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"),
    "choice_labels": ("SQLite", "PostgreSQL", "MySQL", "MS SQL Server", "MariaDB", "Oracle"),
}
_ACCOUNTS = GeneratorOption(
    # No default: left out, an app that asks people to sign in goes on doing so (``backend/sign_in.py``).
    name="accounts",
    label="People sign in",
    description=(
        "Only people with an account see and change the data. Whoever has the setup code that the app shows when it "
        "starts makes the first account, the administrator, who adds the others. Everyone signed in sees and changes "
        "all records. "
        "The API's docs and health check stay public. When it is off, everyone who reaches the app can change its data"
    ),
    unset=False, agent=False,
)


def _http_methods(description: str, *choices: str, also_accepted: tuple[str, ...] = ()) -> GeneratorOption:
    # No default: check_options would fill it in, and the constructor's (every method) applies.
    return GeneratorOption(name="http_methods", label="HTTP methods", description=description, type="array",
                           choices=choices, also_accepted=also_accepted, unset=list(choices), agent=True)


def _generation_type(library: str) -> GeneratorOption:
    return GeneratorOption(
        name="generation_type", label="Code style", type="string", choices=("subclassing", "sequential"),
        choice_labels=("Subclassing", "Sequential"),
        description=f"{library} code style (default: subclassing)", unset="subclassing", agent=True,
    )


_CHANNEL_LAST = GeneratorOption(
    name="channel_last", label="Channels last",
    description="Permute the input and output of conv layers to the TensorFlow convention",
    default=False, needs="a convolution layer",
)


# Ordered as the web editor lists them (``/besser_api/`` ``supported_generators``).
GENERATORS: tuple[GeneratorSpec, ...] = (
    # Object-oriented generators (class diagram based)
    GeneratorSpec(
        id="python",
        class_path="besser.generators.python_classes:PythonGenerator",
        category="object_oriented",
        output_type="file",
        file_extension=".py",
        download_filename="classes.py",
        agent_tool=AgentTool(
            name="generate_python_classes",
            label="plain Python classes",
            description=(
                "Generate plain Python classes with __init__, getters/setters, relationships. "
                "Output: classes.py"
            ),
            requires=_DOMAIN,
            output_dir="python",
        ),
    ),
    GeneratorSpec(
        id="java",
        class_path="besser.generators.java_classes:JavaGenerator",
        declared=(
            GeneratorOption(
                name="package_name", label="Package", type="string", optional=True,
                description="Java package of the classes, for example org.acme.library",
            ),
        ),
        category="object_oriented",
        output_type="zip",
        file_extension=".zip",
        download_filename="java_classes.zip",
        agent_tool=AgentTool(
            name="generate_java_classes",
            label="Java classes",
            description="Generate Java classes from the domain model. Output: .java files zipped.",
            requires=_DOMAIN,
            output_dir="java",
        ),
    ),
    GeneratorSpec(
        id="pydantic",
        class_path="besser.generators.pydantic_classes:PydanticGenerator",
        declared=(
            GeneratorOption(
                name="backend", label="Classes for a web API",
                description="Write the classes of an API's request bodies, named <Class>Create, that give links as ids",
                default=False, agent=True,
            ),
            GeneratorOption(
                name="nested_creations", label="Create linked objects in one request",
                description="An object of a many-to-many link can be given in full, and not only by its id",
                default=False, needs="a many-to-many association", agent=True,
            ),
        ),
        category="object_oriented",
        output_type="file",
        file_extension=".py",
        download_filename="pydantic_classes.py",
        agent_tool=AgentTool(
            name="generate_pydantic",
            label="Pydantic models",
            description=(
                "Generate Pydantic BaseModel classes from the domain model. "
                "Produces validated data models with type hints and field validators. "
                "Output: pydantic_classes.py"
            ),
            requires=_DOMAIN,
            output_dir="pydantic",
        ),
    ),
    # Not an agent tool: none was ever added.
    GeneratorSpec(
        id="test_case",
        class_path="besser.generators.testgen:TestCaseGenerator",
        label="pytest + Hypothesis test suite",
        category="object_oriented",
        output_type="file",
        file_extension=".py",
        download_filename="test_hypothesis.py",
    ),
    # Web framework generators (class diagram based)
    GeneratorSpec(
        id="django",
        class_path="besser.generators.django:DjangoGenerator",
        declared=(
            GeneratorOption(
                name="project_name", label="Project name", type="string",
                description="Name of the Django project and of its folder", default="myproject", agent=True,
            ),
            GeneratorOption(
                name="app_name", label="App name", type="string",
                description="Name of the Django app that holds the models; it must differ from the project name",
                default="myapp", agent=True,
            ),
            GeneratorOption(
                name="containerization", label="Docker and PostgreSQL",
                description="Add the files that run the project in Docker with a PostgreSQL database", default=False,
            ),
        ),
        category="web_framework",
        output_type="zip",
        file_extension=".zip",
        download_filename="django_project.zip",
        agent_tool=AgentTool(
            name="generate_django",
            label="Django project (models + views + admin)",
            description=(
                "Generate a full Django project with models, views, templates, URL routing, "
                "and admin panel. Output: full Django project directory"
            ),
            requires=_DOMAIN,
            output_dir="django",
            inputs=("gui_model",),
        ),
    ),
    # Not an agent tool: the agent writes a Spring Boot request from scratch.
    GeneratorSpec(
        id="spring",
        class_path="besser.generators.spring.spring_backend_generator:SpringBackendGenerator",
        declared=(
            GeneratorOption(
                name="app_name", label="Application name", type="string",
                description="Name of the application and of its main class", unset="Application",
            ),
            GeneratorOption(
                name="spring_boot_version", label="Spring Boot version", type="string",
                description="Version of Spring Boot the project is built with", unset="3.4.4",
                suggestions=("3.5.6", "3.4.4", "3.3.13"),
            ),
            GeneratorOption(
                name="java_version", label="Java version", type="string",
                description="Java version the project is compiled for", unset="21", suggestions=("17", "21", "25"),
            ),
            GeneratorOption(
                name="package_name", label="Java package", type="string",
                description="Java package that holds the generated sources, in lowercase", unset="com.example",
            ),
        ),
        label="Spring Boot backend (JPA entities, repositories, services, REST controllers)",
        category="web_framework",
        output_type="zip",
        file_extension=".zip",
        download_filename="spring_boot_project.zip",
    ),
    GeneratorSpec(
        id="backend",
        class_path="besser.generators.backend:BackendGenerator",
        declared=(
            _http_methods("Which operations the API offers: read, create, update, delete",
                          "GET", "POST", "PUT", "DELETE", also_accepted=("PATCH",)),
            _UNIFORM_RESPONSES,
            _LIST_SEARCH,
            _API_TESTS,
            _ACCOUNTS,
            GeneratorOption(
                name="docker", former_name="docker_image", label="Docker files", unset=False,
                description="Also write a Dockerfile that builds an image of the API",
            ),
            _extra_routes("every one, as who calls the API is not known"),
            _DOCS,
            GeneratorOption(
                name="launcher", label="Start with python main_api.py", unset=True, more=True,
                description="End main_api.py with the lines that start it; without them, uvicorn main_api:app does",
            ),
            _REMOVE_LEFT_OUT,
        ),
        category="web_framework",
        output_type="zip",
        file_extension=".zip",
        download_filename="fastapi_backend.zip",
        agent_tool=AgentTool(
            name="generate_fastapi_backend",
            label="FastAPI backend (CRUD + ORM + schemas)",
            description=(
                "Generate a complete, MODULAR FastAPI backend with CRUD endpoints, SQLAlchemy ORM, "
                "and Pydantic models. This is the most complete backend generator. "
                "Output: main_api.py (slim app) + database.py + routers/<Class>.py (endpoints per "
                "class) + sql_alchemy.py + pydantic_classes.py + bal_stdlib.py + requirements.txt"
            ),
            requires=_DOMAIN,
            output_dir="backend",
            inputs=("readme",),
        ),
    ),
    GeneratorSpec(
        id="web_app",
        class_path="besser.generators.web_app:WebAppGenerator",
        models=("domain", "gui"),
        declared=(
            _UNIFORM_RESPONSES, _LIST_SEARCH, _API_TESTS, _ACCOUNTS, _COMPONENTS,
            GeneratorOption(
                # Unset by default: an app that has records in Docker would start without them. ``besser init`` sets it.
                name="docker_name", label="Name in Docker", type="string", optional=True, more=True,
                description=(
                    "Name of the app's containers and of the volume with its records, instead of the folder's name: apps "
                    "in folders of the same name then keep their own records. Under a new name the app starts without records"
                ),
            ),
            _http_methods("Which operations the API offers. The pages need those that they use",
                          "GET", "POST", "PUT", "DELETE", also_accepted=("PATCH",)),
            _extra_routes("those that the pages use"),
            GeneratorOption(
                name="docker", label="Docker files", unset=True,
                description="Write docker-compose.yml and the Dockerfiles",
            ),
            _DOCS,
            GeneratorOption(
                name="launcher", label="Start with start.py", unset=True, more=True,
                description="Write start.py and end main_api.py with the lines that start it; the Docker files need them",
            ),
            _REMOVE_LEFT_OUT,
        ),
        category="web_framework",
        output_type="zip",
        file_extension=".zip",
        download_filename="web_app.zip",
        needs_beyond_one_diagram=(
            "a GUI model (GUINoCodeDiagram) as well as the ClassDiagram; "
            "use /generate-output-from-project with a project that has both"
        ),
        agent_tool=AgentTool(
            name="generate_web_app",
            label="full-stack web app (FastAPI + React + Docker)",
            description=(
                "Generate a complete full-stack web app: React frontend + FastAPI backend "
                "+ Docker deployment. REQUIRES a GUI model. "
                "Output: frontend/ + backend/ + docker-compose.yml"
            ),
            requires=_DOMAIN_GUI,
            output_dir="web_app",
            inputs=("gui_model", "agent_model", "app_name"),
        ),
    ),
    # Database generators (class diagram based)
    GeneratorSpec(
        id="sqlalchemy",
        class_path="besser.generators.sql_alchemy:SQLAlchemyGenerator",
        declared=(
            GeneratorOption(
                name="dbms", label="Database", type="string", **_DBMS,
                description="Database the tables are written for and the file connects to", default="sqlite", agent=True,
            ),
            _RULES,
        ),
        category="database",
        output_type="file",
        file_extension=".py",
        download_filename="sql_alchemy.py",
        agent_tool=AgentTool(
            name="generate_sqlalchemy",
            label="SQLAlchemy ORM models",
            description=(
                "Generate SQLAlchemy ORM models from the domain model. "
                "Produces table definitions with relationships, foreign keys, and inheritance. "
                "Output: sql_alchemy.py"
            ),
            requires=_DOMAIN,
            output_dir="sqlalchemy",
        ),
    ),
    GeneratorSpec(
        id="sql",
        class_path="besser.generators.sql:SQLGenerator",
        declared=(
            GeneratorOption(
                name="sql_dialect", former_name="dialect", label="Database", type="string", **_DBMS,
                description="Database the CREATE TABLE statements are written for", default="sqlite",
            ),
            replace(_RULES, default=True),
        ),
        category="database",
        output_type="file",
        file_extension=".sql",
        download_filename="tables.sql",
        agent_tool=AgentTool(
            name="generate_sql",
            label="SQL CREATE TABLE statements",
            description="Generate raw SQL CREATE TABLE statements. Output: tables.sql",
            requires=_DOMAIN,
            output_dir="sql",
        ),
    ),
    GeneratorSpec(
        id="supabase",
        class_path="besser.generators.supabase:SupabaseGenerator",
        declared=(
            GeneratorOption(
                name="user_root", label="Class of the signed-in users", type="string", names="class", optional=True,
                description="Class whose records are the people who sign in with Supabase; each person sees only "
                            "their own rows (default: User)",
                unset="User", needs="a class for the people who sign in", agent=True,
            ),
        ),
        category="database",
        output_type="file",
        file_extension=".sql",
        keep_generated_filename=True,
        agent_tool=AgentTool(
            name="generate_supabase",
            label="Supabase schema and client configuration",
            description=(
                "Generate Supabase-flavoured PostgreSQL DDL from the domain model — "
                "UUID primary keys, auth.users mirroring, and Row-Level-Security (RLS) "
                "policies. Output: a .sql file."
            ),
            requires=_DOMAIN,
            output_dir="supabase",
        ),
    ),
    # Data format generators. "Smart Data Models" in the frontend is jsonschema
    # with mode="smart_data" (a zip in that mode), not a separate generator.
    GeneratorSpec(
        id="jsonschema",
        class_path="besser.generators.json:JSONSchemaGenerator",
        declared=(
            GeneratorOption(
                name="mode", label="Kind of schema", type="string", choices=("regular", "smart_data"),
                choice_labels=("JSON Schema", "Smart Data Models"),
                description="regular writes one JSON Schema of the model, smart_data a Smart Data Models folder for each class",
                default="regular", agent=True,
            ),
        ),
        category="data_format",
        output_type="file",
        file_extension=".json",
        download_filename="json_schema.json",
        agent_tool=AgentTool(
            name="generate_json_schema",
            label="JSON Schema",
            description="Generate JSON Schema from the domain model. Output: json_schema.json",
            requires=_DOMAIN,
            output_dir="jsonschema",
        ),
    ),
    GeneratorSpec(
        id="jsonobject",
        class_path="besser.generators.json:JSONObjectGenerator",
        models=("object",),
        category="object_model",
        output_type="file",
        file_extension=".json",
        requires_class_diagram=False,
        download_filename="object_model.json",
        agent_tool=AgentTool(
            name="generate_json_object",
            label="JSON object seed data",
            description=(
                "Generate a JSON document of the object (instance) model — the concrete "
                "instances and their attribute/relationship values (useful as seed data / "
                "fixtures). REQUIRES an object model. Output: <model>.json"
            ),
            requires=frozenset({"object"}),
            output_dir="json_object",
        ),
    ),
    # AI agent generator (agent diagram based)
    GeneratorSpec(
        id="agent",
        class_path="besser.generators.agents.baf_generator:BAFGenerator",
        models=("agent",),
        category="ai_agent",
        output_type="zip",
        file_extension=".zip",
        requires_class_diagram=False,
        download_filename="agent_output.zip",
        agent_tool=AgentTool(
            name="generate_baf",
            label="BESSER Agent Framework chatbot",
            description=(
                "Generate a BESSER Agent Framework (BAF) chatbot/agent project from the "
                "agent model. REQUIRES an agent model. Output: a Python BAF agent project."
            ),
            requires=frozenset({"agent"}),
            output_dir="baf",
        ),
    ),
    GeneratorSpec(
        id="qiskit",
        class_path="besser.generators.qiskit:QiskitGenerator",
        models=("quantum",),
        declared=(
            GeneratorOption(
                name="backend_type", former_name="backend", label="Where the circuit runs", type="string",
                description="Qiskit backend (default: aer_simulator)", unset="aer_simulator", agent=True,
            ),
            GeneratorOption(
                name="shots", label="Number of shots", type="integer",
                description="Number of shots for the simulation (default: 1024)", unset=1024, agent=True,
            ),
            GeneratorOption(
                name="provider", label="Provider", type="string", choices=("ibm", "quobly"),
                description="Who runs the circuit: IBM (Aer, IBM Quantum; default) or Quobly's Pioneer emulator",
                unset="ibm",
            ),
        ),
        category="quantum",
        output_type="file",
        file_extension=".py",
        requires_class_diagram=False,
        required_diagram_type="QuantumCircuitDiagram",
        download_filename="qiskit_circuit.py",
        agent_tool=AgentTool(
            name="generate_qiskit",
            label="Qiskit circuit code",
            description=(
                "Generate a Qiskit Python script from the Quantum Circuit model. "
                "REQUIRES a quantum circuit. Output: qiskit_circuit.py"
            ),
            requires=frozenset({"quantum"}),
            output_dir="qiskit",
        ),
    ),
    GeneratorSpec(
        id="rdf",
        class_path="besser.generators.rdf:RDFGenerator",
        category="data_format",
        output_type="file",
        file_extension=".ttl",
        download_filename="vocabulary.ttl",
        agent_tool=AgentTool(
            name="generate_rdf",
            label="RDF / OWL vocabulary",
            description="Generate RDF/OWL vocabulary (Turtle format). Output: vocabulary.ttl",
            requires=_DOMAIN,
            output_dir="rdf",
        ),
    ),
    GeneratorSpec(
        id="rest_api",
        class_path="besser.generators.rest_api:RESTAPIGenerator",
        declared=(
            _http_methods("Which operations the API offers: read, create, replace, change, delete",
                          "GET", "POST", "PUT", "PATCH", "DELETE"),
        ),
        category="web_framework",
        output_type="zip",
        file_extension=".zip",
        download_filename="rest_api.zip",
        agent_tool=AgentTool(
            name="generate_rest_api",
            label="FastAPI REST endpoints",
            description=(
                "Generate FastAPI REST endpoints + Pydantic models. "
                "Lighter than generate_fastapi_backend (no ORM). "
                "Output: rest_api.py + pydantic_classes.py"
            ),
            requires=_DOMAIN,
            output_dir="rest_api",
        ),
    ),
    # Frontend generators (class diagram + GUI model)
    GeneratorSpec(
        id="react",
        class_path="besser.generators.react:ReactGenerator",
        models=("domain", "gui"),
        declared=(_UNIFORM_RESPONSES, _COMPONENTS),
        category="frontend",
        output_type="zip",
        file_extension=".zip",
        download_filename="react_app.zip",
        needs_beyond_one_diagram="a GUI model (GUINoCodeDiagram) as well as the ClassDiagram",
        agent_tool=AgentTool(
            name="generate_react",
            label="React frontend",
            description=(
                "Generate a React TypeScript frontend from the domain model + GUI model. "
                "REQUIRES a GUI model — fails without one. Output: full React app directory"
            ),
            requires=_DOMAIN_GUI,
            output_dir="react",
            inputs=("gui_model", "app_name"),
        ),
    ),
    # Not an agent tool: dropped in #694, the agent writes a mobile target from
    # scratch in the stack the user names.
    GeneratorSpec(
        id="flutter",
        class_path="besser.generators.flutter:FlutterGenerator",
        label="Flutter mobile app",
        models=("domain", "gui"),
        category="frontend",
        output_type="zip",
        file_extension=".zip",
        download_filename="flutter_app.zip",
        needs_beyond_one_diagram="a GUI model (GUINoCodeDiagram) as well as the ClassDiagram",
    ),
    # Deployment generators. Not agent tools: the agent loads no deployment model.
    GeneratorSpec(
        id="terraform",
        class_path="besser.generators.terraform:TerraformGenerator",
        label="Terraform configuration for multi-cloud deployment",
        models=("deployment",),
        category="deployment",
        output_type="zip",
        file_extension=".zip",
        requires_class_diagram=False,
        download_filename="terraform.zip",
        needs_beyond_one_diagram="a deployment model (the cloud clusters to provision), which no editor diagram holds",
    ),
    # Vendor-neutral BPMN 2.0 XML from a BPMNDiagram
    GeneratorSpec(
        id="bpmn",
        class_path="besser.generators.bpmn:BPMNGenerator",
        models=("bpmn",),
        category="business_process",
        output_type="file",
        file_extension=".bpmn",
        requires_class_diagram=False,
        # Project bucket key ("BPMN"); the model inside has type "BPMNDiagram".
        required_diagram_type="BPMN",
        download_filename="bpmn_diagram.bpmn",
        agent_tool=AgentTool(
            name="generate_bpmn",
            label="BPMN process XML",
            description=(
                "Generate vendor-neutral BPMN 2.0 XML from the BPMN process model. "
                "REQUIRES a BPMN model. Output: bpmn_diagram.bpmn"
            ),
            requires=frozenset({"bpmn"}),
            output_dir="bpmn",
        ),
    ),
    # A ZIP holding docker-compose.yml plus one baked BAF build context per linked agent.
    GeneratorSpec(
        id="docker_compose",
        class_path="besser.generators.docker_compose:DockerComposeGenerator",
        label="Docker Compose deployment",
        models=("uml_deployment",),
        category="deployment",
        output_type="zip",
        file_extension=".zip",
        requires_class_diagram=False,
        required_diagram_type="DeploymentDiagram",
        download_filename="docker_compose.zip",
    ),
    # Formal methods (class diagram based). A ZIP holding the Alloy
    # specification model.als plus the library modules it opens.
    GeneratorSpec(
        id="alloy",
        class_path="besser.generators.alloy:AlloyGenerator",
        category="formal_methods",
        output_type="zip",
        file_extension=".zip",
        download_filename="alloy_specification.zip",
        label="Alloy specification (model.als + library modules)",
    ),
    # Neural network generators
    GeneratorSpec(
        id="pytorch",
        class_path="besser.generators.nn.pytorch.pytorch_code_generator:PytorchGenerator",
        models=("nn",),
        declared=(_generation_type("PyTorch"), _CHANNEL_LAST),
        category="neural_network",
        output_type="file",
        file_extension=".py",
        requires_class_diagram=False,
        required_diagram_type="NNDiagram",
        download_filename="pytorch_nn.py",
        agent_tool=AgentTool(
            name="generate_pytorch",
            label="PyTorch neural network",
            description=(
                "Generate PyTorch neural-network training/eval code from the NN model. "
                "REQUIRES a neural-network model (and PyTorch installed). Output: pytorch_nn.py"
            ),
            requires=frozenset({"nn"}),
            output_dir="pytorch",
        ),
    ),
    GeneratorSpec(
        id="tensorflow",
        class_path="besser.generators.nn.tf.tf_code_generator:TFGenerator",
        models=("nn",),
        declared=(_generation_type("TensorFlow"),),
        category="neural_network",
        output_type="file",
        file_extension=".py",
        requires_class_diagram=False,
        required_diagram_type="NNDiagram",
        download_filename="tf_nn.py",
        agent_tool=AgentTool(
            name="generate_tensorflow",
            label="TensorFlow neural network",
            description=(
                "Generate TensorFlow/Keras neural-network training/eval code from the NN "
                "model. REQUIRES a neural-network model (and TensorFlow installed). "
                "Output: tf_nn.py"
            ),
            requires=frozenset({"nn"}),
            output_dir="tensorflow",
        ),
    ),
    # Writes ``forecaster_<model name>.py``; the download keeps that name.
    # Not an agent tool: none was ever added.
    GeneratorSpec(
        id="forecaster",
        class_path="besser.generators.nn.forecaster:TimeSeriesForecasterGenerator",
        label="PyTorch time-series forecaster",
        models=("nn",),
        declared=(
            GeneratorOption(name="window", label="Past values read", type="integer",
                            description="Number of past values the network sees", unset=24),
            GeneratorOption(name="horizon", label="Future values returned", type="integer",
                            description="Number of future values it returns", unset=12),
            GeneratorOption(name="season", label="Season", type="integer",
                            description="Period of the series (12 for monthly data)", unset=12),
            GeneratorOption(name="difference", label="Difference", type="integer",
                            description="Lag of the difference: 0, 1 or the season"),
            GeneratorOption(name="log", label="Logarithm",
                            description="Forecast the logarithm of a positive series", unset=True),
            GeneratorOption(name="calendar", label="Calendar",
                            description="Add the position in the season as inputs", unset=True),
            GeneratorOption(name="standardize", label="Standardize",
                            description="Centre and scale on the training data", unset=True),
            GeneratorOption(name="seed", label="Seed", type="integer",
                            description="Train one network with this seed", unset=0),
            GeneratorOption(name="seeds", label="Seeds", type="array", items="integer",
                            description="Train one network per seed and average their forecasts"),
            GeneratorOption(name="description", label="Description", type="string",
                            description="Text for the generated module's docstring"),
            _CHANNEL_LAST,
        ),
        # The fields of ``ForecastConfig``, which checks them, and ``channel_last``.
        category="neural_network",
        output_type="file",
        file_extension=".py",
        requires_class_diagram=False,
        required_diagram_type="NNDiagram",
        keep_generated_filename=True,
    ),
)

# The agent's tool order, which is part of its prompt. Every generator with an
# ``agent_tool`` must be listed; ``agent_tools()`` raises otherwise.
AGENT_TOOL_ORDER: tuple[str, ...] = (
    "pydantic", "sqlalchemy", "backend", "django", "python", "java", "sql", "jsonschema",
    "rest_api", "react", "web_app", "rdf", "qiskit", "supabase", "jsonobject", "agent",
    "bpmn", "pytorch", "tensorflow",
)


# Generators that are not BESSER's own, by id: a project's (``[generator.NAME]`` of ``besser.toml``) or a
# package's. They are offered where ``all_generators()`` is read (the command line), not by the web
# editor or the Spec-Driven Agent, which list ``GENERATORS``.
_REGISTERED: dict[str, GeneratorSpec] = {}


def register_generator(spec: GeneratorSpec) -> None:
    """Add a generator that is not one of BESSER's; registering the same id again replaces the entry.

    Its class is a :class:`~besser.generators.generator_interface.GeneratorInterface` whose
    constructor takes the models ``spec.models`` names, in order, then ``output_dir`` and the
    options as keyword arguments.

    Raises:
        ValueError: ``spec.id`` is the id of one of BESSER's generators, or ``class_path`` is not
            ``package.module:ClassName``.
    """
    if any(spec.id == own.id for own in GENERATORS):
        raise ValueError(f"'{spec.id}' is one of BESSER's generators: give yours another name")
    module_name, _, class_name = spec.class_path.partition(":")
    if not module_name or not class_name:
        raise ValueError(f"the class of the '{spec.id}' generator must be written 'package.module:ClassName', "
                         f"not {spec.class_path!r}")
    _REGISTERED[spec.id] = spec


def clear_registered_generators() -> None:
    """Forget every registered generator: a process that serves several projects starts each from none."""
    _REGISTERED.clear()


def all_generators() -> tuple[GeneratorSpec, ...]:
    """BESSER's generators, then the registered ones (``register_generator``) in the order they were added."""
    return GENERATORS + tuple(_REGISTERED.values())


def get_generator(generator_id: str) -> GeneratorSpec:
    """The registry entry of ``generator_id``: one of BESSER's generators or a registered one.

    Raises:
        KeyError: No generator has that id.
    """
    for spec in GENERATORS:
        if spec.id == generator_id:
            return spec
    if generator_id in _REGISTERED:
        return _REGISTERED[generator_id]
    raise KeyError(generator_id)


def agent_tools() -> tuple[AgentTool, ...]:
    """The Spec-Driven Agent's generator tools, in prompt order."""
    rank = {gid: i for i, gid in enumerate(AGENT_TOOL_ORDER)}
    specs = [spec for spec in GENERATORS if spec.agent_tool is not None]
    unranked = [spec.id for spec in specs if spec.id not in rank]
    if unranked:
        raise ValueError(f"Agent tools missing from AGENT_TOOL_ORDER: {unranked}")
    specs.sort(key=lambda spec: rank[spec.id])
    return tuple(spec.agent_tool for spec in specs)
