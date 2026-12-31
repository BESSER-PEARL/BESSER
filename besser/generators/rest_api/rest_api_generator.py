import functools
import logging
import os
from typing import Optional

from jinja2 import FileSystemLoader
from besser.BUML.metamodel.structural import Class, DomainModel
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators import GeneratorInterface
from besser.generators.association_classes import with_association_class_links
from besser.generators.python_names import python_safe_model
from besser.generators.regeneration import EarlierOutput
from besser.generators.structural_utils import get_pk_py_types, normalize_method_code
from besser.generators.action_language.RESTGenerator import bal_to_rest
from besser.generators.pydantic_classes import PydanticGenerator
from besser.utilities.template_cache import CachedEnvironment

logger = logging.getLogger(__name__)

HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
#: What database_update.py of a generated backend needs installed: every file of an app that names Alembic takes it from
#: here. A range, as the images differ in their Python: Alembic 1.20 needs 3.10, and one image has 3.9.
ALEMBIC_REQUIREMENT = "alembic>=1.13.1,<2"
#: The routers of the full backend have no PATCH route.
BACKEND_HTTP_METHODS = ("GET", "POST", "PUT", "DELETE")


def supported_http_methods(requested: Optional[list], allowed: tuple) -> list:
    """The ``requested`` methods among ``allowed``, in upper case; all of them when it is None.

    A method that is not allowed is left out with a warning.

    Raises:
        ValueError: When no requested method is allowed, or an empty list is given, as the API would have no route.
    """
    if requested is None:
        return list(allowed)
    if not requested:
        raise ValueError(f"http_methods is empty, and an API without methods has no routes: name at least one of "
                         f"{', '.join(allowed)}, or leave http_methods out to have them all")
    methods = [method.upper() for method in requested]
    invalid = [method for method in methods if method not in allowed]
    if len(invalid) == len(methods):
        raise ValueError(f"No supported HTTP method in {list(requested)}. Allowed methods are: {', '.join(allowed)}")
    if invalid:
        logger.warning("Invalid HTTP methods ignored: %s. Allowed methods are: %s", invalid, list(allowed))
    return [method for method in methods if method in allowed]


def _key_name(cls: Class) -> str:
    """The field that identifies a record in ``pydantic_classes.py``; a class without one gets an ``id``."""
    for owner in (cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)):
        declared = next((attribute.name for attribute in owner.attributes if attribute.is_id), None)
        if declared or any(attribute.name == "id" for attribute in owner.attributes):
            return declared or "id"
    return "id"


def _related_ends(cls: Class) -> list:
    """The ends of ``cls``, its parents' included, that name records of their own: the ids of a many-to-many
    end, and the record of a many-to-one end. Only navigable ends: the Pydantic class has a field for no other."""
    ends = {}
    for owner in (cls, *cls.all_parents()):
        for association in owner.associations:
            if len(association.ends) != 2:
                continue
            for end in association.ends:
                other = end.opposite_end()
                if end.is_navigable and other.type.name == owner.name and other.multiplicity.max > 1:
                    records = [f"*{kind.name.lower()}_list" for kind in (
                        end.type, *sorted(end.type.all_specializations(), key=lambda kind: kind.name))]
                    ends[end.name] = {
                        "name": end.name, "type": end.type.name, "key": _key_name(end.type),
                        "many": end.multiplicity.max > 1,
                        "records": records[0][1:] if len(records) == 1 else f"[{', '.join(records)}]",
                    }
    return [ends[name] for name in sorted(ends)]


class RESTAPIGenerator(GeneratorInterface):
    """
    Rest_API_Generator is a class that implements the GeneratorInterface and is responsible for generating
    the Rest API domain model code based on the input B-UML model. This version of the generator allows
    specifying which HTTP methods (e.g., GET, POST, PATCH) should be included in the generated code. It can
    generate code for one or more specified methods, enabling more customizable API endpoint generation.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        http_methods (list): A list of strings representing the HTTP methods for which code should be generated.
                         Each element should be one of "GET", "POST", "PUT","PATCH","DELETE". This allows generating
                         only the parts of the API that are needed.
        backend (bool, optional): A boolean flag indicating whether the generator should generate code for a backend API.
        nested_creations (bool, optional): This parameter determines how entities are linked in the API request.
                                            If set to True, both nested creations and linking by the ID of the entity
                                            are enabled. If set to False, only the ID of the linked entity will be used.
                                            The default value is False.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
    """
    regenerable = True
    # The forms and uploads of FastAPI need it: no generated route has any, code of the user can.
    _FORMS = "python-multipart>=0.0.6"
    _PACKAGES_OF_BACKEND = ("typing-extensions>=4.6.0", "sqlalchemy>=2.0.0", _FORMS)

    def __init__(self, model: DomainModel, http_methods: list = None, nested_creations: bool = False, backend: bool = False, port: int = None, output_dir: str = None):
        super().__init__(model, output_dir)
        self.http_methods = supported_http_methods(http_methods, BACKEND_HTTP_METHODS if backend else HTTP_METHODS)
        self.backend = backend
        self.nested_creations = nested_creations
        self.port = port

    def generate_requirements(self, extra: tuple = (), earlier: "EarlierOutput | None" = None):
        """
        Generates requirements.txt file with necessary dependencies

        Args:
            extra (tuple, optional): Requirements added after the usual ones.
            earlier (EarlierOutput, optional): The app as it was before, if it is a full backend: it keeps the package
                for forms when it was generated with it.
        """
        requirements = [
            "fastapi>=0.110.0",
            "uvicorn>=0.15.0",
            "pydantic>=2.0.0",
            *self._PACKAGES_OF_BACKEND,
        ]
        if self.backend:
            requirements.append(ALEMBIC_REQUIREMENT)
        requirements.extend(extra)

        if self.backend and "python-multipart" not in ((earlier and earlier.generated("requirements.txt")) or "").lower():
            requirements.remove(self._FORMS)
        full = "\n".join(requirements)
        text = full if self.backend else "\n".join(
            package for package in requirements if package not in self._PACKAGES_OF_BACKEND)
        if text != full:
            self._packages_left_out("requirements.txt", text, full)
        with open(self.build_generation_path(file_name="requirements.txt"), "w") as f:
            f.write(text)

    def generate(self):
        """
        Generates Rest API model code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output
        folder.

        Returns:
            None, but store the generated code as a file named rest_api.py and uses the Pydantic_Generator to generate
            the Pydantic classes
        """
        # Generate requirements.txt first
        earlier = (self._earlier or EarlierOutput(self.build_generation_dir())) if self.backend else None
        self.generate_requirements(earlier=earlier)

        # Custom Jinja filter to extract clean method name (remove parameters if included)
        def clean_method_name(name):
            """Extract just the method name without parameters."""
            if '(' in str(name):
                return str(name).split('(')[0].strip()
            return str(name).strip()

        if self.backend:
            # The FastAPI application layer comes from the modular per-file
            # renderer shared with BackendGenerator (main_api.py +
            # routers/<class>.py + database.py + bal_stdlib.py), so the
            # association-class / OCL / method-normalization logic cannot drift
            # between the two generators. Only the API layer is rendered here:
            # sql_alchemy.py and pydantic_classes.py stay the caller's
            # responsibility, so nothing here overwrites a file it does not own.
            # Imported lazily to avoid a circular import.
            from besser.generators.backend.api_generator import generate_modular_api
            api_output_dir = os.path.dirname(self.build_generation_path(file_name="main_api.py"))
            generate_modular_api(
                model=self.model,
                http_methods=self.http_methods,
                nested_creations=self.nested_creations,
                port=self.port,
                output_dir=api_output_dir,
                write=functools.partial(self._write_traced, output_dir=api_output_dir),
                earlier=earlier,
            )

        else:
            pydantic_model = PydanticGenerator(model=self.model, backend=self.backend, nested_creations=self.nested_creations, output_dir=self.output_dir)
            pydantic_model.generate()
            self._merge_traced_files(pydantic_model)

            file_path = self.build_generation_path(file_name="rest_api.py")
            templates_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "templates")
            env = CachedEnvironment(loader=FileSystemLoader(templates_path),
                                    trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.do'])
            env.globals.update(parse_bal=parse_bal, bal_to_rest=bal_to_rest,
                               normalize_code=normalize_method_code)
            # The names pydantic_classes.py uses.
            model, model_names = python_safe_model(self.model)
            model = with_association_class_links(model, keep_direct=True)
            env.filters["model_name"] = lambda name: model_names.get(name, name)
            classes = model.classes_sorted_by_inheritance()
            key_types = get_pk_py_types(model)
            template = env.get_template('fast_api_template.py.j2')
            self._write_python("rest_api.py", template.render(
                classes=classes,
                http_methods=self.http_methods,
                model=model,
                keys={cls.name: (_key_name(cls), key_types.get(cls.name, "int")) for cls in classes},
                # With nested creations a related record may be a new one.
                related_ends={cls.name: [] if self.nested_creations else _related_ends(cls) for cls in classes},
            ))
            logger.info("Code generated in the location: %s", file_path)
