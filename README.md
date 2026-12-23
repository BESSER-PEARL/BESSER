<div align="center">
  <img src="https://raw.githubusercontent.com/BESSER-PEARL/BESSER/master/docs/source/_static/besser_logo_light.png" alt="BESSER" width="420"/>

  <h3>Draw a model. Get a working app.</h3>

  <p>BESSER is an open-source, model-driven low-code platform in Python.<br/>
  Design your app as a UML model — in the browser or in Python — and generate the code:<br/>
  FastAPI backends, React frontends, Django, Spring Boot, Flutter, databases, agents and more.</p>

  <p>
    <a href="https://editor.besser-pearl.org"><b>Try it in your browser</b></a> ·
    <a href="https://besser.readthedocs.io/en/latest/">Docs</a> ·
    <a href="https://github.com/BESSER-PEARL/BESSER-examples">Examples</a> ·
    <a href="https://github.com/BESSER-PEARL/Built-with-BESSER">Built with BESSER</a>
  </p>

[![PyPI version](https://img.shields.io/pypi/v/besser?logo=pypi&logoColor=white)](https://pypi.org/project/besser/)
[![PyPI - Downloads](https://static.pepy.tech/badge/besser)](https://pypi.org/project/besser/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue?logo=python&logoColor=gold)](https://pypi.org/project/besser/)
[![License: MIT](https://img.shields.io/pypi/l/besser)](https://opensource.org/license/MIT)
[![GitHub Repo stars](https://img.shields.io/github/stars/besser-pearl/besser?style=social)](https://github.com/BESSER-PEARL/BESSER/stargazers)

</div>

BESSER is a [low-modeling](https://modeling-languages.com/welcome-to-the-low-modeling-revolution/) [low-code](https://lowcode-book.com/) open-source platform. BESSER (Building bEtter Smart Software fastER) is funded thanks to an [FNR Pearl grant](https://modeling-languages.com/a-smart-low-code-platform-for-smart-software-in-luxembourg-goodbye-barcelona/) led by the [Luxembourg Institute of Science and Technology](https://www.list.lu/) with the participation of the [SnT/University of Luxembourg](https://www.uni.lu/snt-en/) and open to all your contributions!

![Draw a model in the BESSER editor, generate a web app, and run it](https://raw.githubusercontent.com/BESSER-PEARL/BESSER/master/docs/source/img/besser_quickstart.gif)

## Quickstart

**No install:** open the [BESSER Web Modeling Editor](https://editor.besser-pearl.org), draw a class diagram (or describe your app and let the AI assistant draw it), and click **Generate**.

**On your own machine:** `docker run -p 8080:80 -v besser-data:/data ghcr.io/besser-pearl/besser`, then open http://localhost:8080 ([details](https://besser.readthedocs.io/en/latest/web_editor_all_in_one.html)).

**In Python:**

    pip install besser          # or, to try the command without installing: uvx besser init

```python
from besser.BUML.metamodel.structural import DomainModel, Class, Property, StringType, IntegerType
from besser.generators.backend import BackendGenerator

book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                      Property(name="pages", type=IntegerType)})
model = DomainModel(name="Library", types={book})

BackendGenerator(model, output_dir="library_api").generate()   # FastAPI + SQLAlchemy + Pydantic
```

    pip install -r library_api/requirements.txt
    python library_api/main_api.py      # then open http://localhost:8000/docs

That's a working REST API with a database, CRUD endpoints and validation, generated from five lines of model.

**From the command line:** the same install gives you the `besser` command, for a terminal, a CI job or a coding agent ([docs](https://besser.readthedocs.io/en/latest/cli.html)):

    besser init                                     # a starter project in an empty folder: model.py, besser.toml, ...
    besser schema domain                            # the B-UML classes and arguments to write a model with
    besser info model.py                            # its classes and the generators that read it
    besser model add-attribute Book "isbn:str?"     # change the model in place: add, rename, remove, ...
    besser validate model.py --json                 # its errors and warnings
    besser build                                    # every output listed in besser.toml, edits kept
    besser run --install --check                    # start what was built, see that it answers (without --check: use it)
    besser generators                               # every generator and its options
    besser generate sqlalchemy model.py -o tables   # run one, print the files it wrote
    besser regenerate sqlalchemy model.py -o tables # after a model change: keeps your hand edits
    besser convert model.py -o models/library.json  # B-UML <-> editor project
    besser validate models/ --ocl                   # every editor export in a folder, with OCL constraints
    besser convert model.py -o model.plantuml       # export a diagram
    besser convert model.plantuml -o imported.py    # import PlantUML, draw.io, CSV, RDF/OWL, SDMX, Python code
    besser view model.py -o model.html              # draw it (also .mmd, .svg); besser open: in the web editor
    besser push me/library --create                 # put the project on GitHub (pip install "besser[github]")
    eval "$(besser completion bash)"                # tab completion (bash, zsh, fish)

A chatbot is a model too, and the same command adds its intents, states, replies and LLMs.

    besser init chatbot --kind agent && cd chatbot
    besser model add-intent renew_loan "Can I keep my book longer?" "Renew my loan"
    besser model add-state renewal --reply "Your loan is renewed for two weeks."
    besser model add-transition idle renewal --intent renew_loan
    besser apply                                    # validate, generate, keep your edits

Every other kind of model is changed the same way (`besser schema operations` lists the changes). With your own API key, `besser spec-driven run --model model.py --spec "..." -o app` lets a language model write what the model does not say; no other command calls one, except `convert --from image`.

`generate` records what it wrote; `regenerate` (or `generate --keep-edits`) then merges the model's changes into code you have edited and lists the conflicts, and needs `pip install "besser[regen]"`. `--dry-run` on `generate`, `regenerate` and `convert` shows what would change and writes nothing. `besser mcp` serves the same commands to an AI agent as MCP tools (`pip install "besser[mcp]"`).

A `.py` model is Python code and is executed to load it, so only pass files you trust; in a folder, `validate` loads only the `.json` exports unless you add `--exec-py`.

**With your AI coding agent** (Claude Code, Cursor, Copilot, Cline, …): install the [BESSER Skills](https://github.com/BESSER-PEARL/besser-skills) and just ask, e.g. *"model a library with books and authors in BESSER and generate a FastAPI backend"*. The agent builds a correct B-UML model and runs the right generator for you.

    npx skills add BESSER-PEARL/besser-skills --all

## What you can generate

| You want… | BESSER generates |
|---|---|
| A full-stack web app | React frontend + FastAPI backend + database (`WebAppGenerator`) |
| A backend / REST API | FastAPI, SQLAlchemy, Pydantic · Spring Boot · Django · Supabase |
| A database | SQL DDL (PostgreSQL, MySQL, SQLite, …) · SQLAlchemy models |
| A mobile app | Flutter |
| Plain code & schemas | Python classes · Java classes · JSON Schema · RDF |
| Agents & chatbots | [BESSER Agentic Framework](https://github.com/BESSER-PEARL/BESSER-Agentic-Framework) agents from agent diagrams |
| ML & quantum | PyTorch · TensorFlow · Qiskit |
| Deployment | Docker Compose · Terraform |

See the [full list of generators](https://besser.readthedocs.io/en/latest/generators.html).

## Why model first?

- **Deterministic.** The same model always produces the same code. No prompt roulette for the parts that should be boring.
- **AI where templates stop.** The experimental [Spec-Driven Agent](https://besser.readthedocs.io/en/latest/spec_driven_agent/index.html) starts from the generated scaffold, lets an LLM add what the templates don't cover (auth, Docker, tests, other stacks), then validates the result. Where a free tier is configured, it runs without an API key.
- **The model stays the source of truth.** Change the model, regenerate, keep going. Class, object, state machine, agent, GUI, BPMN, neural network and quantum models all live in one project.

## Use BESSER from your AI coding agent

[BESSER Skills](https://github.com/BESSER-PEARL/besser-skills) and [UML Drawing](https://github.com/BESSER-PEARL/uml-drawing) package BESSER as [Agent Skills](https://agentskills.io) for Claude Code, Cursor, Copilot, Cline and others:

    npx skills add BESSER-PEARL/besser-skills --all
    npx skills add BESSER-PEARL/uml-drawing --all

Without skills, `besser init` writes the rules an agent needs to `AGENTS.md` (and `CLAUDE.md`), and `besser mcp` serves the commands as MCP tools (`--exec-py` lets them load and change `.py` models, which executes them):

    claude mcp add besser -- uvx --from "besser[mcp]" besser mcp --root . --exec-py

## Contributing

Contributions are welcome: new generators, metamodels, bug fixes and docs. Start with [CONTRIBUTING.md](https://github.com/BESSER-PEARL/BESSER/blob/master/CONTRIBUTING.md) (local setup, tests) and the [Contributor Guide](https://besser.readthedocs.io/en/latest/contributor_guide.html). Look for [`good first issue`](https://github.com/BESSER-PEARL/BESSER/labels/good%20first%20issue) to get started.

If BESSER is useful to you, a ⭐ helps others find it.

## About

BESSER is built on [B-UML](https://besser.readthedocs.io/en/latest/buml_language.html), our Python-based interpretation of a "Universal Modeling Language", heavily inspired by UML.

- **Cite:** use the "Cite this repository" button (CITATION.cff).
- **Code of Conduct:** [CODE_OF_CONDUCT.md](https://github.com/BESSER-PEARL/BESSER/blob/master/CODE_OF_CONDUCT.md) · **Governance:** [GOVERNANCE.md](https://github.com/BESSER-PEARL/BESSER/blob/master/GOVERNANCE.md)
- **Contact:** [info@besser-pearl.org](mailto:info@besser-pearl.org) · [besser-pearl.org](https://besser-pearl.org) · [LinkedIn](https://www.linkedin.com/company/besser-pearl)
- **License:** [MIT](https://github.com/BESSER-PEARL/BESSER/blob/master/LICENSE.md). Some optional features rely on third-party software; see [THIRD_PARTY_LICENSES.md](https://github.com/BESSER-PEARL/BESSER/blob/master/THIRD_PARTY_LICENSES.md).
