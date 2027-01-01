import logging
import os
import re
from jinja2 import FileSystemLoader
from besser.BUML.metamodel.gui import GUIModel, ViewContainer
from besser.BUML.metamodel.gui.dashboard import AgentComponent, login_components, login_providers
from besser.BUML.metamodel.structural import DomainModel
from besser.generators.backend import BackendGenerator, sign_in
from besser.generators.backend.api_contract import ALL_HTTP_METHODS, build_api_contract
from besser.generators.backend.api_generator import provider_texts, provider_variables
from besser.generators.backend.route_choice import AppBefore, RouteChoice
from besser.generators.react import ReactGenerator
from besser.generators import GeneratorInterface
from besser.generators.generated_header import without_header
from besser.generators.generator_interface import require_database_file_name
from besser.generators.ignore_files import with_missing_lines
from besser.generators.regeneration import text_on_disk
from besser.generators.rest_api.rest_api_generator import supported_http_methods
from besser.generators.settings import check_app_settings
from besser.generators.agents.baf_generator import start_command
from besser.generators.agents.baf_version import BAF_VERSION, PYARROW_REQUIREMENT
from besser.generators.web_app import start_file
from besser.generators.web_app.page_routes import called_routes, page_needs, refuse_unserved
from besser.generators.web_app.streamlit_ports import DEFAULT_PORT, assign_ports, configured_port, with_port
from besser.utilities.app_name import is_default_name, resolve_app_name
from besser.utilities.buml_code_builder.common import safe_var_name
from besser.utilities.template_cache import CachedEnvironment

logger = logging.getLogger(__name__)

FIRST_AGENT_PORT = 8765
"""The port of the first agent; each other one gets the next. ``README.md`` and ``docker-compose.yml`` count alike."""

WEBAPP_DB_MOUNT = "/app/webapp_data"
"""Where each agent container mounts the backend's ``sqlite_data`` volume.

The backend keeps its SQLite file at ``/app/data/<model name>.db``; agents keep
their own ``/app/data`` volume, so the shared one is mounted next to it.
"""


def webapp_database_file(model_name: str) -> str:
    """Path of the web app's SQLite database inside an agent container."""
    return f"{WEBAPP_DB_MOUNT}/{model_name}.db"


def agent_slug(name) -> str:
    """Canonical filesystem slug for an agent.

    Reused across the web-app generator (``agents/<slug>/`` directories,
    docker-compose build contexts) and the GitHub/Render deploy pipeline.
    Accepts either a string or an object exposing ``.name``.

    Filesystem paths, container names, and hostnames are conventionally
    lowercase. ``lowercase=True`` is currently ``safe_var_name``'s default,
    but we pass it explicitly here to document the requirement and to keep
    this slug stable if the default ever changes.
    """
    raw = getattr(name, "name", name) if not isinstance(name, str) else name
    return safe_var_name(raw, lowercase=True) if raw else "agent"


def resolve_intent_recognition_technology(agent_config) -> str:
    """Read the intent-recognition technology from flat or structured agent config.

    The chatbot's Render blueprint reads it too, so local Docker builds agree with
    Render builds on when the classical (PyTorch-based) intent classifier is in play.
    """
    if not isinstance(agent_config, dict):
        return ""

    value = agent_config.get("intentRecognitionTechnology")
    if isinstance(value, str) and value.strip():
        return value.strip().lower()

    system_section = agent_config.get("system")
    if isinstance(system_section, dict):
        nested_value = system_section.get("intentRecognitionTechnology")
        if isinstance(nested_value, str) and nested_value.strip():
            return nested_value.strip().lower()

    return ""


##############################
#   Web Application Generator
##############################
class WebAppGenerator(GeneratorInterface):
    """
    WebAppGenerator is responsible for generating a web application structure based on
    input B-UML and GUI models. It implements the GeneratorInterface and facilitates
    the creation of a web application.

    Args:
        model (DomainModel): The B-UML model representing the application's domain.
        gui_model (GUIModel): The GUI model instance containing necessary configurations.
        output_dir (str, optional): Directory where generated code will be saved. Defaults to None.
        agent_models (list, optional): List of agent models. Each agent is generated into
            ``agents/<name>/`` under the output directory.
        agent_configs (dict, optional): Mapping of ``agent.name`` -> config dict, passed
            per agent to the underlying :class:`BAFGenerator`.
        agent_model: **Deprecated.** Single-agent back-compat shim. Prefer ``agent_models``.
        agent_config: **Deprecated.** Single-agent back-compat shim. Prefer ``agent_configs``.
        agent_config_yamls (dict, optional): Mapping of ``agent.name`` -> user-authored
            ``config.yaml`` text, written instead of the default agent config. The port of its
            Streamlit UI is set when it names none, or 5000 as another agent's does, so that
            the agents of an app can run at the same time.
        link_agent_database (bool, optional): Connect every agent to the web app's
            database (default ``True``). The agent's ``db1`` -- the database a
            ``DBReply`` with ``db_selection_type='default'`` queries -- becomes the
            backend's SQLite file, and ``docker-compose.yml`` mounts the backend's
            ``sqlite_data`` volume into each agent container at ``/app/webapp_data``.
            A user-authored ``db1`` that holds no ``YOUR-...`` placeholder is kept.
            Pass ``False`` when the services do not share a volume (e.g. separate
            hosting services); the agent config then keeps its placeholders.
        app_name (str, optional): The application's name as its users see it: the
            browser tab title, the README headings and the API title. Without it, or when
            it is an editor default (``New_Project``), the app is named after the domain
            model, and when that is a default too (``Class_Diagram_2``), ``Generated app``.
        built_with_besser (bool, optional): Put a small "Built with BESSER" link at the
            foot of the web app (default ``True``).
        uniform_responses (bool, optional): Passed to the :class:`BackendGenerator` of
            ``backend/``: its ``POST`` and ``PUT`` answer what ``GET /x/{x_id}/`` answers
            for every class. Defaults to False. The typed client of the React app reads the same.
        tests (bool, optional): Also write the backend's API tests in ``backend/tests/`` (see the
            ``tests`` option of :class:`BackendGenerator`). Defaults to False.
        list_search (bool, optional): Passed to the :class:`BackendGenerator` of ``backend/``: its lists
            also take a text to look for in every text attribute, and number ranges. Defaults to False.
        accounts (bool, optional): People sign in. The backend answers only a signed-in account (see the
            ``accounts`` option of :class:`BackendGenerator`) and the React app shows a sign-in screen, a screen
            for the first account, an account menu and, for the administrator, the accounts. With False everyone
            who reaches the app can read and change its data. Left out, an app that is generated over one with accounts
            keeps them, and any other has none. A
            :class:`~besser.BUML.metamodel.gui.dashboard.LoginComponent` in the GUI model turns it on: people then sign
            in on its page, also with the OpenID providers it names, once the environment has their client id and secret.
        docker_name (str, optional): The name Docker Compose gives the app's containers and the volume with its
            records: lowercase letters, digits, ``-`` and ``_``. Without it Compose names them after the folder of
            ``docker-compose.yml``, so two apps in folders of the same name share one volume. ``besser init`` sets it.
            Setting it for an app that has records in Docker starts it on a new, empty volume.
        http_methods (list, optional): The operations the API offers (see :class:`BackendGenerator`). Defaults to all.
            Methods that a page needs cannot be left out.
        extra_routes (str or list, optional): Which routes the API has besides create, read, update, delete and
            search: ``"auto"`` (those the pages use), ``"none"``, or a list of ``"bulk"``, ``"paginated"`` and
            ``"links"``. Left out, all of them.
        docker (bool, optional): Write ``docker-compose.yml`` and the Dockerfiles. Defaults to True.
        docs (bool, optional): Write ``README.md`` and ``backend/API.md``. Defaults to True.
        launcher (bool, optional): Write ``start.py``, and end ``main_api.py`` with the lines that start it, which the
            Docker files need. Defaults to True.
        remove_left_out (bool, optional): Routes and files that the app in the folder has, and these settings leave
            out, stay when it is generated again, and a warning lists them. True takes them out.
        components (list, optional): Passed to the :class:`~besser.generators.react.ReactGenerator` of ``frontend/``:
            components to write although no page uses them, for code of your own. ``besser component add`` sets it.
    """

    regenerable = True
    # The backend it writes in backend/ loads hand-written code from this file (see BackendGenerator).
    extension_file = "backend/extensions.py"
    # ... and the React app it writes in frontend/ loads hand-written UI from this one (see ReactGenerator).
    frontend_extension_file = "frontend/src/extensions.tsx"

    def __init__(self, model: DomainModel, gui_model: GUIModel, output_dir: str = None,
                 agent_models=None, agent_configs=None,
                 agent_model=None, agent_config=None,
                 agent_config_yamls=None, link_agent_database: bool = True, app_name: str = None,
                 built_with_besser: bool = True,
                 read_aloud_audio: bool = False, openai_api_key: str = None, read_aloud_budget=None,
                 uniform_responses: bool = False, tests: bool = None, list_search: bool = False,
                 accounts: bool = None, docker_name: str = None,
                 http_methods: list = None, extra_routes: "str | list[str]" = None, docker: bool = True,
                 docs: bool = True, launcher: bool = True, remove_left_out: bool = False,
                 components: list = None):
        super().__init__(model, output_dir)
        self.extra_routes = check_app_settings(
            "web_app", http_methods=http_methods, uniform_responses=uniform_responses, list_search=list_search,
            tests=tests, accounts=accounts, docker=docker, extra_routes=extra_routes, docs=docs, launcher=launcher,
            docker_name=docker_name, remove_left_out=remove_left_out)
        self.http_methods = supported_http_methods(http_methods, ALL_HTTP_METHODS)
        self._before = AppBefore(output_dir or "", "backend/", agreed=remove_left_out)
        self.docker = self._before.switch("docker", docker, "docker-compose.yml")
        self.docs = self._before.switch("docs", docs, "README.md")
        self._main_api_starts = self.docker or self._before.starts_itself(launcher)
        self.launcher = self._before.switch("launcher", launcher, start_file.START_FILE)
        if docker_name is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", docker_name):
            raise ValueError(f"docker_name must be lowercase letters, digits, '-' and '_', and start with a letter or a "
                             f"digit, as Docker Compose asks; got {docker_name!r}.")
        self.docker_name = docker_name
        self.components = components
        self.tests = self._before.switch("tests", tests, at_once=True)
        self.list_search = list_search
        self._sign_in = sign_in.SignIn(accounts, output_dir or "", "web_app", bool(login_components(gui_model)))
        self.accounts = self._sign_in.on
        self.sign_in_providers = login_providers(gui_model)
        self.read_aloud_audio = read_aloud_audio
        self.openai_api_key = openai_api_key
        self.read_aloud_budget = read_aloud_budget
        self.gui_model = gui_model
        self.app_name = app_name
        self.uniform_responses = uniform_responses
        self.built_with_besser = built_with_besser
        self.link_agent_database = link_agent_database
        if agent_model is not None and not agent_models:
            agent_models = [agent_model]
        if agent_config is not None and not agent_configs:
            name = getattr(agent_model, "name", "agent") if agent_model is not None else "agent"
            agent_configs = {name: agent_config}
        self.agent_models = list(agent_models or [])
        self.agent_configs = dict(agent_configs or {})
        self.agent_config_yamls = dict(agent_config_yamls or {})
        #: The port of each agent once it is generated; None for one on Telegram, which opens none.
        self._agent_ports: "list[int | None]" = []
        #: The folder of each agent in ``agents/``: two names that differ in capitals only need two.
        self._agent_folders: "list[str]" = []
        # Jinja environment configuration
        generators = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        templates_paths = [os.path.join(generators, name, "templates") for name in ("web_app", "backend")]
        self.env = CachedEnvironment(loader=FileSystemLoader(templates_paths), trim_blocks=True,
                                     lstrip_blocks=True, extensions=['jinja2.ext.do'])
        self.env.filters['agent_slug'] = agent_slug
        self.env.globals['start_command'] = start_command
        self._choose_routes()  # refuses settings that a page cannot work with

    def _regeneration_refusal(self) -> "str | None":
        from besser.generators.agents.baf_generator import _config_has_personalization_content

        for agent in self.agent_models:
            if _config_has_personalization_content(self.agent_configs.get(getattr(agent, "name", None))):
                return "a personalized agent calls an LLM, so its output differs from run to run."
        return None

    def _say_after_run(self, read, dry_run: bool = False) -> None:
        self._sign_in.say(read, dry_run)
        self._before.say(dry_run)

    def _choose_routes(self) -> "RouteChoice | None":
        """The routes to generate, with those that the app in the folder keeps; None for all of them."""
        if set(self.http_methods) == set(ALL_HTTP_METHODS) and self.extra_routes is None:
            return None
        routes = build_api_contract(self.model)["routes"]
        needs = page_needs(self.gui_model, routes)
        choice = self._before.choose(self.model, routes, self.http_methods, self.extra_routes, called_routes(needs))
        refuse_unserved(needs, choice, routes)
        return choice

    def _users_files(self, folder: str) -> set[str]:
        return {start_file.START_FILE} if start_file.is_users(folder) else set()

    def _generated_before(self, recorded: dict[str, bytes], found: dict[str, bytes],
                          generated: dict[str, bytes]) -> dict[str, bytes]:
        name = start_file.START_FILE
        content = found.get(name)
        if content is None:
            return recorded
        if start_file.is_unchanged(content):
            return {**recorded, name: content}
        before = start_file.with_last_line_of(generated[name], recorded.get(name, generated[name]))
        if without_header(content) == content:  # as in a download: the header is not a line that the user deleted
            before = without_header(before)
        return {**recorded, name: before}

    @property
    def agent_model(self):
        """Deprecated: returns the first agent model, if any."""
        return self.agent_models[0] if self.agent_models else None

    @property
    def agent_config(self):
        """Deprecated: returns the config of the first agent, if any."""
        if not self.agent_models:
            return None
        return self.agent_configs.get(getattr(self.agent_models[0], "name", None))

    def generate(self):
        """
        Generates web application code based on the provided B-UML and GUI models.
        If any agent models are provided, also generates agent code (one per agent).

        Returns:
            None, but store the generated code in the specified output directory.
        """
        require_database_file_name(self.model)  # the backend refuses it too, but after the agents are written
        if self.agent_models:
            self._generate_agent(self.env)
        self._generate_frontend(self.env)  # after the agents: a chat says so when its agent is on Telegram
        self._generate_backend(self.env)
        self._generate_docker_files(self.env)
        if self.launcher:
            self._generate_start_file(self.env)
        self._generate_readme(self.env)
        if (self.output_dir or "") == self._sign_in.folder:  # else into another, such as a scratch folder
            self._say_after_run(lambda rel: text_on_disk(self._sign_in.folder, rel))

    def generate_model_output(self):
        """Write only the output that is no screen, as ``generate`` writes it: the backend and the
        frontend's typed API client (``backend/`` and ``frontend/src/api/generated/``). Of the GUI
        model it needs only the login components: without one the backend has accounts only when
        the option ``accounts`` asks for them."""
        with self._placeholders_pruned():
            self._generate_backend(self.env)
            if self.docker:
                self._generate_backend_dockerfile(self.env)
                self._generate_dockerignore(self.env, "backend")
            frontend_dir = os.path.join(self.output_dir, "frontend") if self.output_dir else "frontend"
            client = ReactGenerator(self.model, None, output_dir=frontend_dir, app_name=self.app_name,
                                    accounts=self.accounts, uniform_responses=self.uniform_responses,
                                    list_search=self.list_search, route_choice=self._choose_routes())
            client.generate_api_client()
            self._merge_traced_files(client, "frontend")

    def generate_run_files(self):
        """Write what says how to run the app, as ``generate`` writes it: ``README.md`` and ``docker-compose.yml``,
        with the Dockerfiles and ignore files. No agent is generated, so one on Telegram gets a port in them too."""
        self._agent_ports = [FIRST_AGENT_PORT + place for place in range(len(self.agent_models))]
        self._generate_docker_files(self.env)
        self._generate_readme(self.env)

    def _generate_frontend(self, env):
        # Generate frontend code in 'frontend' subfolder
        frontend_dir = os.path.join(self.output_dir, "frontend") if self.output_dir else "frontend"
        frontend_gen = ReactGenerator(self.model, self.gui_model, output_dir=frontend_dir, app_name=self.app_name,
                                      built_with_besser=self.built_with_besser,
                                  read_aloud_audio=self.read_aloud_audio, openai_api_key=self.openai_api_key,
                                  read_aloud_budget=self.read_aloud_budget, list_search=self.list_search,
                                  accounts=self.accounts, chats=self._chats_and_reasons(),
                                  uniform_responses=self.uniform_responses, route_choice=self._choose_routes(),
                                  components=self.components)
        frontend_gen._earlier = self._earlier_output().inside("frontend")
        frontend_gen.generate()
        self._merge_traced_files(frontend_gen, "frontend")

    def _generate_backend(self, env):
        # Generate backend code in 'backend' subfolder
        backend_dir = os.path.join(self.output_dir, "backend") if self.output_dir else "backend"
        # Without a project name the backend keeps its default title, "<model name> API".
        api_title = f"{self._title()} API" if self.app_name and not is_default_name(self.app_name) else None
        backend_gen = BackendGenerator(self.model, api_title=api_title,
                                       uniform_responses=self.uniform_responses, tests=self.tests, readme=False,
                                       list_search=self.list_search, accounts=self.accounts,
                                       sign_in_providers=self.sign_in_providers, docs=self.docs,
                                       launcher=self._main_api_starts, remove_left_out=True)  # kept here, not there
        backend_gen.route_choice = self._choose_routes()
        backend_gen.output_dir = backend_dir  # not above: what becomes of the sign-in there is said for the whole app
        backend_gen._earlier = self._earlier.inside("backend") if self._earlier else None
        backend_gen.generate()
        self._merge_traced_files(backend_gen, "backend")

    def _title(self) -> str:
        """The application's name as its users read it."""
        return resolve_app_name(self.app_name, self.model.name)[0]

    def _generate_agent(self, env):
        """Generate agent code for every configured agent model.

        Each agent is emitted into ``agents/<slug>/`` under the output directory
        so that multi-agent projects don't collide.
        """
        from besser.generators.agents.baf_generator import BAFGenerator

        agents_root = os.path.join(self.output_dir, "agents") if self.output_dir else "agents"
        os.makedirs(agents_root, exist_ok=True)
        default_db = self.agent_default_db()
        config_yamls = [self.agent_config_yamls.get(getattr(agent, "name", None)) for agent in self.agent_models]
        with_chat = set(self._agent_of_each_chat().values())

        seen_slugs = set()
        self._agent_ports = []
        self._agent_folders = []
        for place, (agent, cfg_yaml, port) in enumerate(
                zip(self.agent_models, config_yamls, assign_ports(config_yamls))):
            slug = agent_slug(agent)
            # Defensive dedupe in case the upstream uniqueness guards fail.
            base = slug
            suffix = 2
            while slug in seen_slugs:
                slug = f"{base}_{suffix}"
                suffix += 1
            seen_slugs.add(slug)
            self._agent_folders.append(slug)

            agent_dir = os.path.join(agents_root, slug)
            os.makedirs(agent_dir, exist_ok=True)
            cfg = self.agent_configs.get(getattr(agent, "name", None))
            agent_gen = BAFGenerator(agent, output_dir=agent_dir, config=cfg, config_yaml=cfg_yaml,
                                     default_db=default_db, web_app_port=FIRST_AGENT_PORT + place,
                                     web_app_chat=agent.name in with_chat)
            agent_gen.generate()
            self._agent_ports.append(None if agent_gen.on_telegram else FIRST_AGENT_PORT + place)
            if configured_port(cfg_yaml) not in (None, port):
                logger.warning("Agent '%s': another agent of the app has port %s for its Streamlit UI too, so this "
                               "one's config.yaml gets port %s.", agent.name, configured_port(cfg_yaml), port)
            self._set_streamlit_port(os.path.join(agent_dir, "config.yaml"), port)
            self._merge_traced_files(agent_gen, f"agents/{slug}")

    def _agent_of_each_chat(self) -> "dict[str, str | None]":
        """The agent that each chat on the screens talks to, by the name that the chat has for it.

        It is the agent of that name, in which a space or a hyphen is an underscore, as in ``AgentComponent.tsx``. A
        chat without a name talks to the first agent. In an app with one agent every chat talks to that one: the editor
        keeps the old name in a chat when its agent is renamed. ``None`` when the app has no such agent.
        """
        names = [agent.name for agent in self.agent_models]
        found = {}
        pending = [element for module in self.gui_model.modules for screen in module.screens
                   for element in screen.view_elements]
        while pending:
            element = pending.pop()
            if isinstance(element, AgentComponent):
                name = element.agent_name or ""
                agent = name if name in names else re.sub("[ -]", "_", name)
                if agent not in names:
                    agent = names[0] if not name or len(names) == 1 else None
                found[name] = agent
            elif isinstance(element, ViewContainer):
                pending.extend(element.view_elements)
        return found

    def _chats_and_reasons(self) -> "dict[str, str | None]":
        """Why a chat has no agent to talk to, by the name that the chat has for its agent; ``None`` when it has one."""
        if not self.agent_models:
            return {}
        on_telegram = [agent.name for agent, port in zip(self.agent_models, self._agent_ports) if not port]
        reasons = {}
        for name, agent in sorted(self._agent_of_each_chat().items()):
            reasons[name] = None
            if agent is None:
                reasons[name] = f'This app has no agent called "{name}".'
            elif agent in on_telegram:
                as_typed = name if re.sub("[ -]", "_", name) == agent else agent
                reasons[name] = f"{as_typed} is on Telegram. It has no chat here."
            if reasons[name]:
                logger.warning("The chat with agent '%s' connects to nothing: %s", name, reasons[name])
        return reasons

    @staticmethod
    def _set_streamlit_port(config_path: str, port: int) -> None:
        """Put the Streamlit UI of a generated agent on ``port``, unless its ``config.yaml`` does already."""
        if not os.path.isfile(config_path):
            return
        with open(config_path, encoding="utf-8", newline="") as f:
            config_yaml = f.read()
        if (configured_port(config_yaml) or DEFAULT_PORT) != port:
            with open(config_path, "w", encoding="utf-8", newline="") as f:
                f.write(with_port(config_yaml, port))

    def agent_default_db(self):
        """The ``db1`` entry pointing the agents at the web app's SQLite database.

        Returns ``None`` when ``link_agent_database`` is off, so the agent config
        keeps its placeholders.
        """
        if not self.link_agent_database:
            return None
        return {"dialect": "sqlite", "file": webapp_database_file(self.model.name)}

    def _generate_start_file(self, env):
        """Write ``start.py``, which installs, starts and opens the app without Docker, unless the user wrote the one
        that is there. It is the same for every app with accounts, and for every one without."""
        path = os.path.join(self.output_dir, start_file.START_FILE)
        if start_file.is_users(self.output_dir):
            logger.warning("%s was not written by BESSER and is kept as it is.", path)
            return
        with open(path, "wb") as f:
            f.write(start_file.signed(env.get_template("start.py.j2").render(accounts=self.accounts).encode("utf-8")
                                      + b"\n"))

    def _generate_readme(self, env):
        """Write the README that tells how to run the generated application."""
        if not self.docs:
            return
        readme_path = os.path.join(self.output_dir, "README.md")
        with open(readme_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(env.get_template("README.md.j2").render(
                title=self._title(),
                agent_models=self.agent_models,
                agent_ports=self._agent_ports,
                accounts=self.accounts,
                docker=self.docker,
                launcher=self.launcher,
                start="python main_api.py" if self._main_api_starts else "python -m uvicorn main_api:app --port 8000",
                **provider_texts(self.sign_in_providers),
                url="http://localhost:8000",
                login_page=bool(login_components(self.gui_model)),
            ))

    def _generate_backend_dockerfile(self, env):
        backend_dockerfile_template = env.get_template('backend.Dockerfile.j2')
        backend_dockerfile_path = os.path.join(self.output_dir, 'backend', 'Dockerfile')
        os.makedirs(os.path.dirname(backend_dockerfile_path), exist_ok=True)
        with open(backend_dockerfile_path, 'w') as f:
            f.write(backend_dockerfile_template.render())

    def _generate_docker_files(self, env):
        """
        Generates Docker-related files for deployment.

        Args:
            env: The Jinja2 environment for template rendering.
        """
        if not self.docker:
            self._write_ignore_file('.gitignore', env.get_template('gitignore.j2').render())
            return
        # Generate docker-compose.yml
        docker_compose_template = env.get_template('docker-compose.yml.j2')
        docker_compose_path = os.path.join(self.output_dir, 'docker-compose.yml')
        with open(docker_compose_path, 'w', encoding='utf-8') as f:
            f.write(docker_compose_template.render(
                agent_models=self.agent_models,
                # Back-compat: keep the scalar variable populated so any out-of-tree
                # template fork that still reads ``agent_model`` keeps working.
                agent_model=self.agent_models[0] if self.agent_models else None,
                agent_ports=self._agent_ports,
                agent_addresses=[(agent.name, port) for agent, port in zip(self.agent_models, self._agent_ports)
                                 if port],
                name=self.model.name,
                link_agent_database=self.link_agent_database,
                webapp_db_mount=WEBAPP_DB_MOUNT,
                docker_name=self.docker_name,
                accounts=self.accounts,
                provider_variables=provider_variables(self.sign_in_providers),
            ))

        # Generate frontend Dockerfile
        frontend_dockerfile_template = env.get_template('frontend.Dockerfile.j2')
        frontend_dockerfile_path = os.path.join(self.output_dir, 'frontend', 'Dockerfile')
        os.makedirs(os.path.dirname(frontend_dockerfile_path), exist_ok=True)
        with open(frontend_dockerfile_path, 'w') as f:
            f.write(frontend_dockerfile_template.render())

        self._generate_backend_dockerfile(env)

        # Generate one Dockerfile per agent under agents/<slug>/Dockerfile
        if self.agent_models:
            agent_dockerfile_template = env.get_template('agent.Dockerfile.j2')
            for agent in self.agent_models:
                slug = agent_slug(agent)
                agent_dockerfile_path = os.path.join(self.output_dir, 'agents', slug, 'Dockerfile')
                os.makedirs(os.path.dirname(agent_dockerfile_path), exist_ok=True)
                cfg = self.agent_configs.get(getattr(agent, "name", None))
                needs_torch = resolve_intent_recognition_technology(cfg) == "classical"
                with open(agent_dockerfile_path, 'w') as f:
                    f.write(agent_dockerfile_template.render(
                        agent_model=agent, needs_torch=needs_torch, baf_version=BAF_VERSION,
                        pyarrow_requirement=PYARROW_REQUIREMENT))

        self._generate_ignore_files(env)

    def _generate_ignore_files(self, env):
        """Keep what a local run leaves behind (database, virtualenv, node_modules) out of git and of the images."""
        self._write_ignore_file('.gitignore', env.get_template('gitignore.j2').render())
        for folder in ['frontend', 'backend', *(os.path.join('agents', folder) for folder in self._agent_folders)]:
            self._generate_dockerignore(env, folder)

    def _generate_dockerignore(self, env, folder):
        self._write_ignore_file(os.path.join(folder, '.dockerignore'),
                                env.get_template('dockerignore.j2').render(frontend=folder == 'frontend'))

    def _write_ignore_file(self, relative_path, generated):
        """Write an ignore file. One that is there keeps every line and gets those it lacks."""
        path = os.path.join(self.output_dir, relative_path)
        kept = ""
        if os.path.exists(path):
            # Any bytes: the names in it can be in another encoding
            with open(path, encoding="utf-8-sig", errors="surrogateescape") as f:
                kept = f.read()
        content = with_missing_lines(kept, generated)
        if content != kept:
            with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
                f.write(content)
