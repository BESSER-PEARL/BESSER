import configparser
import functools
import json
import logging
import os
import re
from collections.abc import Sequence
from urllib.parse import quote

from jinja2 import FileSystemLoader

from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.generators.generated_header import README_MARKER, find_readme
from besser.generators.generator_interface import require_database_file_name, require_valid_identifiers
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.rest_api.rest_api_generator import (
    ALEMBIC_REQUIREMENT, BACKEND_HTTP_METHODS, supported_http_methods,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.backend.api_contract import build_api_contract, render_api_markdown
from besser.generators.backend.api_generator import (
    ACCOUNTS_FILE, ACCOUNTS_REQUIREMENTS, ACCOUNTS_TABLES, PROVIDER_LABELS, PROVIDERS_FILE, PROVIDERS_REQUIREMENTS,
    PROVIDERS_TABLES, default_api_title, generate_modular_api, provider_texts,
)
from besser.generators.backend.api_tests import (
    _ApiShape, _json_value, _Planner, _Unbuildable, generate_api_tests,
)
from besser.generators.backend import sign_in
from besser.generators.backend.docker_files import generate_docker_files
from besser.generators.backend.route_choice import AppBefore, RouteChoice
from besser.generators.backend.nn_methods import NN_PACKAGE, TORCH_REQUIREMENT, generate_nn_methods
from besser.generators.python_names import (
    join_table_names, require_usable_model, with_own_members_in_links, with_required_ends_navigable,
    without_repetitions,
)
from besser.generators.regeneration import EarlierOutput, text_on_disk
from besser.generators.settings import check_app_settings
from besser.utilities.template_cache import CachedEnvironment

logger = logging.getLogger(__name__)

#: The API's routes and shapes, machine-readable and as a reference, next to ``main_api.py``.
API_CONTRACT_FILE = "api_contract.json"
API_DOC_FILE = "API.md"


class BackendGenerator(GeneratorInterface):
    """
    BackendGenerator is a class that implements the GeneratorInterface and is responsible for generating
    a Backend model code with a REST API using FAST API framework, SQLAlchemy and a Pydantic model based on the input B-UML model.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        http_methods (list, optional): A list of HTTP methods to be used in the REST API. Defaults to All.
        nested_creations (bool, optional): This parameter specifies how entities are linked in the API request. If set to True, the API expects
                                identifiers and links entities based on these IDs. If set to False, the API handles the creation of
                                new entities based on the data provided in the request. Defaults to True
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
        docker_image (bool, optional): The earlier name of ``docker``.
        docker_config_path (str, optional): The path to the docker configuration file to auto upload the image. Defaults to None.
        port (int, optional): Port embedded in the generated ``uvicorn.run`` call. Takes precedence over the
                                docker configuration's ``docker_port``. Defaults to None (docker config, else 8000).
        api_title (str, optional): Title of the generated FastAPI app (OpenAPI docs and ``/``). Defaults to
                                ``"<model name> API"``, with the underscores of the name as spaces.
        api_description (str, optional): Description shown in the generated API docs. Defaults to a generic
                                description of the generated API.
        api_version (str, optional): Version of the generated API. Defaults to ``"1.0.0"``.
        uniform_responses (bool, optional): ``POST /x/``, ``PUT /x/{x_id}/`` and the items of
                                ``GET /x/paginated/?detailed=true`` answer what ``GET /x/{x_id}/`` answers
                                (``{"x": object}`` plus the ids per to-many end) for every class but an
                                association class. Defaults to False: they answer that only when the class has a
                                to-many end, else the bare object.
        tests (bool, optional): Also write ``tests/conftest.py`` (a ``client`` fixture: a TestClient on an
                                empty temporary SQLite database, and a ``make`` fixture), ``tests/test_generated_api.py``
                                (a create, read, list, update and delete test of each class) and ``tests/samples.py``
                                (``make(client, "<Class>", **values)``: a valid object with the objects it requires,
                                for your own tests; run as a script, it fills a running backend). Defaults to False.
        readme (bool, optional): Also write ``README.md``: how to run the backend and create a first record.
                                Defaults to True. Off for a backend inside an app that has its own README.
        list_search (bool, optional): ``GET /x/paginated/`` and ``GET /x/search/`` also take ``search``, a text
                                looked for in every text attribute, and for each number its range
                                (``price_from``, ``price_to``). Defaults to False.
        accounts (bool, optional): People sign in. Also write ``accounts.py``: every route then needs a signed-in
                                account (``Authorization: Bearer``), also one added in ``extensions.py``. The first
                                account is made with ``POST /auth/sign-up`` and is the administrator, who adds the
                                others; passwords are stored as argon2 hashes, sessions end after 12 hours. The
                                accounts have their own tables: no class of the model is an account. With False the
                                API answers anyone who reaches it. Left out, a backend that is generated over one
                                with accounts keeps them, and any other has none.
        sign_in_providers (sequence, optional): With ``accounts``, also write ``sign_in_providers.py``: people can
                                sign in with these OpenID providers (``"google"``, ``"microsoft"``) too, once their
                                client ids and secrets are in the environment. Defaults to none.
        extra_routes (str or list, optional): Which routes the API has besides create, read, update, delete and
                                search: ``"none"``, or a list of ``"bulk"``, ``"paginated"`` and ``"links"`` (the routes
                                under ``/x/{x_id}/<end>/``). Left out, and with ``"auto"``, all of them: who calls a
                                backend alone is not known.
        docker (bool, optional): Also write a Dockerfile and what it needs. Left out, a backend that
                                was generated with it keeps it, as with ``tests``, and any other has none.
        docs (bool, optional): Write ``README.md`` and ``API.md``. Defaults to True.
        launcher (bool, optional): End ``main_api.py`` with the lines that start it (``python main_api.py``).
                                Defaults to True. Without them, ``uvicorn main_api:app`` starts it.
        remove_left_out (bool, optional): Routes and files that the app in the folder has, and these settings leave
                                out, stay when it is generated again, and a warning lists them. True takes them out.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, what each traced file was rendered from,
            by path relative to the output folder: ``sql_alchemy.py``, ``pydantic_classes.py``,
            ``main_api.py`` and the routers (see ``besser.utilities.generation_trace``).
    """

    regenerable = True
    # Loaded by main_api.py when present; see the extension point in main_api.py.j2.
    extension_file = "extensions.py"
    # Where it writes without an ``output_dir``, in the current folder.
    _DEFAULT_FOLDER = "output_backend"

    def __init__(self, model: DomainModel, http_methods: list = None, nested_creations: bool = False, output_dir: str = None, docker_image: bool = False, docker_config_path: str = None, port: int = None,
                 api_title: str = None, api_description: str = None, api_version: str = None,
                 uniform_responses: bool = False, tests: bool = None, readme: bool = True,
                 list_search: bool = False, accounts: bool = None, sign_in_providers: Sequence[str] = None,
                 extra_routes: "str | list[str]" = None, docker: bool = None, docs: bool = True, launcher: bool = True,
                 remove_left_out: bool = False):
        super().__init__(model, output_dir)
        docker = docker_image or None if docker is None else docker
        self.extra_routes = check_app_settings(
            "backend", http_methods=http_methods, uniform_responses=uniform_responses, list_search=list_search, tests=tests,
            accounts=accounts, docker=docker, extra_routes=extra_routes, docs=docs, launcher=launcher,
            remove_left_out=remove_left_out)
        self.http_methods = supported_http_methods(http_methods, BACKEND_HTTP_METHODS)
        self._before = AppBefore(output_dir or self._DEFAULT_FOLDER, agreed=remove_left_out)
        #: The routes to generate, for a caller that has settled them (a web app, for its client too).
        self.route_choice: "RouteChoice | None" = None
        self.nested_creations = nested_creations
        self.docker_image = self._before.switch("docker", docker, at_once=True)
        self.docs = self._before.switch("docs", docs)
        self.launcher = self.docker_image or self._before.starts_itself(launcher)
        self.docker_config_path = docker_config_path
        self.port = port
        self.api_title = api_title
        self.api_description = api_description
        self.api_version = api_version
        self.uniform_responses = uniform_responses
        self.tests = self._before.switch("tests", tests, at_once=True)
        self.readme = readme
        self.list_search = list_search
        self._sign_in = sign_in.SignIn(accounts, output_dir or self._DEFAULT_FOLDER, "backend")
        self.accounts = self._sign_in.on
        if sign_in_providers is None:
            sign_in_providers = self._sign_in.providers if self.accounts else ()
        unknown = [provider for provider in sign_in_providers if provider not in PROVIDER_LABELS]
        if unknown or (sign_in_providers and not self.accounts):
            raise ValueError(f"sign_in_providers takes {' and '.join(PROVIDER_LABELS)}, not {', '.join(unknown)}"
                             if unknown else "sign_in_providers needs accounts=True")
        self.sign_in_providers = tuple(sign_in_providers)
        self.config = self.load_config()
        self.has_nn_methods = False

    def load_config(self):
        """
        Loads the configuration from the specified config file path if provided.

        Returns:
            dict: A dictionary containing the Docker configuration, or None if the config file path is not provided or file not found.
        """
        if self.docker_config_path and os.path.exists(self.docker_config_path):
            config = configparser.ConfigParser()
            config.read(self.docker_config_path)
            return {
                "docker_username": config.get("DEFAULT", "docker_username"),
                "docker_password": config.get("DEFAULT", "docker_password"),
                "docker_image_name": config.get("DEFAULT", "docker_image_name"),
                "docker_repository": config.get("DEFAULT", "docker_repository"),
                "docker_tag": config.get("DEFAULT", "docker_tag"),
                "docker_port": config.get("DEFAULT", "docker_port"),
            }
        else:
            if not self.docker_config_path:
                logger.debug("No Docker configuration file provided.")
            else:
                logger.warning("Docker configuration file not found at path: %s", self.docker_config_path)
            return None

    def _regeneration_refusal(self) -> "str | None":
        if self.docker_image and self.config:
            return "with docker_image and a Docker configuration it builds and pushes an image without your edits."
        return None

    def _say_after_run(self, read, dry_run: bool = False) -> None:
        self._sign_in.say(read, dry_run)
        self._before.say(dry_run)

    def _choose_routes(self) -> RouteChoice:
        """The routes to generate, with those that the app in the folder keeps."""
        everything = set(self.http_methods) == set(BACKEND_HTTP_METHODS) and self.extra_routes in (None, ["auto"])
        if everything:
            return RouteChoice(frozenset(BACKEND_HTTP_METHODS), BACKEND_HTTP_METHODS)
        return self._before.choose(self.model, build_api_contract(self.model)["routes"], self.http_methods,
                                   self.extra_routes)

    def generate(self):
        """
        Generates Backend model code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output_backend folder.

        Returns:
            None, but stores the generated code as files main_api.py, sql_alchemy.py and pydantic_classes.py,
            the API's routes as api_contract.json and API.md, and how to run it as README.md (option ``readme``)
        """
        require_valid_identifiers(self.model)
        require_database_file_name(self.model)
        require_usable_model(self.model)
        model = with_required_ends_navigable(with_own_members_in_links(self.model))
        # Refused before any file is written: a folder with half an app looks generated.
        sql_alchemy = SQLAlchemyGenerator(model=model, output_dir=self.output_dir, api_names=True)
        sql_alchemy.validate_model()
        sql_alchemy.validate_attribute_types()
        if self.accounts:
            tables = {cls.name.lower() for cls in model.get_classes()} | {name for _, name in join_table_names(model).values()}
            own_tables = ACCOUNTS_TABLES + (PROVIDERS_TABLES if self.sign_in_providers else ())
            if tables & set(own_tables):
                raise ValueError(
                    f"With accounts, the tables {', '.join(own_tables[:-1])} and {own_tables[-1]} hold the accounts: "
                    f"rename the class or association of the model that has the table "
                    f"{sorted(tables & set(own_tables))[0]}.")
        if self.output_dir is not None:
            backend_folder_path = self.output_dir
            os.makedirs(backend_folder_path, exist_ok=True)
            logger.info("Backend folder created at %s", backend_folder_path)
        else:
            backend_folder_path = os.path.join(os.path.abspath(''), self._DEFAULT_FOLDER)
            os.makedirs(backend_folder_path, exist_ok=True)
            logger.info("Backend folder created at %s", backend_folder_path)

        # An explicitly requested port wins over the docker configuration; 8000 is the fallback.
        docker_port = self.port or (self.config["docker_port"] if self.config else 8000)

        # requirements.txt is shared boilerplate with the standalone REST API
        # generator; reuse it instead of duplicating the dependency list here.
        earlier = self._earlier or EarlierOutput(backend_folder_path)
        RESTAPIGenerator(model=self.model, backend=True, output_dir=backend_folder_path).generate_requirements(
            extra=self._account_requirements(), earlier=earlier)

        # The routes as data: what is not in here is not written.
        choice = self.route_choice or self._choose_routes()
        http_methods = list(choice.core_methods)
        served_model = without_repetitions(model)
        contract = build_api_contract(served_model, None, self.list_search, self.uniform_responses, choice,
                                      self.accounts, bool(self.sign_in_providers))

        # main_api.py (slim app + router includes) + database.py + database_update.py + bal_stdlib.py
        # + routers/<class>.py, one router per resource.
        generate_modular_api(
            model=model,
            http_methods=http_methods,
            nested_creations=self.nested_creations,
            port=docker_port,
            output_dir=backend_folder_path,
            write=functools.partial(self._write_traced, output_dir=backend_folder_path),
            api_title=self.api_title,
            api_description=self.api_description,
            api_version=self.api_version,
            uniform_responses=self.uniform_responses,
            list_search=self.list_search,
            accounts=self.accounts,
            sign_in_providers=self.sign_in_providers,
            served=frozenset((route["entity"], route["op"], route.get("end")) for route in contract["routes"]
                             if route["group"] in ("crud", "relation")),
            launcher=self.launcher,
            earlier=earlier,
        )

        # A name is text, not markup: "_draft_" and "C#" stay as they are.
        title = re.sub(r"([\\`*_\[\]<>#])", r"\\\1", " ".join((self.api_title or default_api_title(self.model)).split()))
        self._write_file(API_CONTRACT_FILE, json.dumps(contract, indent=2) + "\n", output_dir=backend_folder_path)
        if self.docs:
            self._write_file(API_DOC_FILE, render_api_markdown(contract, title), output_dir=backend_folder_path)

        if self.readme and self.docs:
            self._write_readme(served_model, http_methods, title, docker_port, backend_folder_path)

        sql_alchemy.output_dir = backend_folder_path
        sql_alchemy.generate()

        pydantic_model = PydanticGenerator(model=model, output_dir=backend_folder_path, backend=True, nested_creations=self.nested_creations,
                                           rules_checked_at_commit=True)
        pydantic_model.generate()

        # The files of the generators this one is built from, by path in the output folder.
        self._merge_traced_files(sql_alchemy)
        self._merge_traced_files(pydantic_model)

        # Methods implemented by a neural network: PyTorch modules + runtime + torch requirement.
        self.has_nn_methods = generate_nn_methods(self.model, backend_folder_path)

        if self.tests:
            generate_api_tests(served_model, http_methods, backend_folder_path, accounts=self.accounts,
                               sign_in_providers=bool(self.sign_in_providers), left_out=self._left_out(served_model, contract))

        if self.docker_image:
            if self.config:
                self.build_and_push_docker_image(backend_folder_path)
            else:
                generate_docker_files(backend_folder_path, include_nn=self.has_nn_methods, accounts=self.accounts,
                                      sign_in_providers=bool(self.sign_in_providers))

        if (self.output_dir or self._DEFAULT_FOLDER) == self._sign_in.folder:  # else into another, such as a scratch folder
            self._say_after_run(lambda rel: text_on_disk(backend_folder_path, rel))

    @staticmethod
    def _left_out(model: DomainModel, contract: dict) -> "list[tuple[str, str]]":
        """The routes that the settings leave out, for the generated tests: 1 for each id."""
        served = {(route["method"], route["path"]) for route in contract["routes"]}
        return [(route["method"], re.sub(r"\{[^}]*\}", "1", route["path"]))
                for route in build_api_contract(model)["routes"] if (route["method"], route["path"]) not in served]

    def _account_requirements(self) -> tuple:
        return ((ACCOUNTS_REQUIREMENTS if self.accounts else ())
                + (PROVIDERS_REQUIREMENTS if self.sign_in_providers else ()))

    def _write_readme(self, served_model: DomainModel, http_methods: list, title: str, port: "int | str", backend_folder_path: str) -> None:
        """Write the README that tells how to run the backend and create a first record."""
        name, is_users = find_readme(backend_folder_path)
        if is_users:
            logger.warning("%s was not written by BESSER and is kept as it is.", os.path.join(backend_folder_path, name))
            return
        env = CachedEnvironment(loader=FileSystemLoader(os.path.join(os.path.dirname(__file__), "templates")),
                                trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
        self._write_file(name, env.get_template("backend_readme.md.j2").render(
            title=title,
            url=f"http://localhost:{port}",
            record=self._first_record(served_model, http_methods),
            start="python main_api.py" if self.launcher else f"python -m uvicorn main_api:app --port {port}",
            tests=self.tests,
            accounts=self.accounts,
            tables=PROVIDERS_TABLES,
            **provider_texts(self.sign_in_providers),
            marker=README_MARKER,
        ), output_dir=backend_folder_path)

    @staticmethod
    def _first_record(model: DomainModel, http_methods: list) -> "dict | None":
        """A record the API accepts in an empty database, by the rules its generated tests follow: the first class,
        by name, that needs no other record. None when no class can be created that way."""
        if "POST" not in http_methods:
            return None
        shape = _ApiShape(model, http_methods)
        for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
            checked_at_commit = any(owner.name in shape.commit_rules for owner in (cls, *cls.all_parents()))
            if not shape.is_creatable(cls) or shape.required_ends(cls) or checked_at_commit:
                continue
            try:
                values = _Planner(shape).values(cls, 1)
            except _Unbuildable:
                continue
            values = {name: _json_value(value) for name, value in values.items()}
            route = f"/{cls.name.lower()}/"
            # In a quoted argument, a command prompt, PowerShell, bash and zsh each read some characters in their own
            # way: any but the plain ones is written as its JSON escape.
            body = re.sub(r"""\\[\\"]|[^\w\s{}\[\]",:.+/\\-]""", lambda found: f"\\u{ord(found[0][-1]):04x}",
                          json.dumps(values))
            return {
                "route": route,
                "path": quote(route),
                "json": json.dumps(values, ensure_ascii=False),
                "body": body,
                "can_be_read": "GET" in http_methods,
            }
        return None

    def build_and_push_docker_image(self, backend_folder_path):
        """
        Builds and pushes the Docker image based on the provided backend folder path.

        Args:
            backend_folder_path (str): The path to the backend folder containing the generated code.

        Returns:
            None
        """
        docker_port = self.config["docker_port"]

        nn_lines = ""
        if self.has_nn_methods:
            nn_lines = (f"COPY nn_runtime.py /app\n        COPY {NN_PACKAGE}/ /app/{NN_PACKAGE}/\n"
                        f"        RUN pip install \"{TORCH_REQUIREMENT}\"\n")

        accounts_copy = f"COPY {ACCOUNTS_FILE} /app\n        " if self.accounts else ""
        if self.sign_in_providers:
            accounts_copy += f"COPY {PROVIDERS_FILE} /app\n        "
        accounts_install = "".join(
            f'RUN pip install "{requirement}"\n        ' for requirement in self._account_requirements())

        dockerfile_content = f"""
        FROM python:3.9-slim
        WORKDIR /app

        COPY main_api.py extensions.py* old_records.py* /app/
        {accounts_copy}COPY database.py database_update.py /app/
        COPY bal_stdlib.py /app
        COPY pydantic_classes.py /app
        COPY sql_alchemy.py /app
        COPY routers/ /app/routers/

        RUN pip install requests==2.31.0
        RUN pip install fastapi==0.110.0
        RUN pip install pydantic==2.6.3
        RUN pip install uvicorn==0.28.0
        RUN pip install SQLAlchemy==2.0.29
        RUN pip install "{ALEMBIC_REQUIREMENT}"
        RUN pip install httpx==0.27.0
        {accounts_install}{nn_lines}

        EXPOSE {docker_port}
        CMD ["python", "main_api.py"]
        """

        with open(os.path.join(backend_folder_path, 'Dockerfile'), 'w') as dockerfile:
            dockerfile.write(dockerfile_content)

        image_name = self.config["docker_image_name"]
        repository = self.config["docker_repository"]
        tag = self.config["docker_tag"]
        full_image_name = f"{repository}/{image_name}:{tag}"

        try:
            import docker
        except ImportError as exc:
            raise ImportError(
                'Building the Docker image needs the docker package: pip install "besser[docker]"'
            ) from exc

        # Create docker client
        client = docker.from_env()

        # Create docker image
        image, build_logs = client.images.build(
            path=backend_folder_path,
            rm=True,
            tag=full_image_name
        )

        for log in build_logs:
            logger.info("%s", log)

        # Docker login
        username = self.config["docker_username"]
        password = self.config["docker_password"]
        client.login(username=username, password=password)

        # Push Docker image
        resp = client.api.push(full_image_name, stream=True, decode=True)
        for line in resp:
            logger.info("%s", line)
