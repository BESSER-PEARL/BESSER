<div align="center">
  <img src="https://raw.githubusercontent.com/BESSER-PEARL/BESSER/master/docs/source/_static/besser_logo_light.png" alt="BESSER" width="420"/>

  <h3>Draw a model. Get a working app.</h3>

  <p>BESSER is an open-source low-code platform in Python.<br/>
  Describe your application as a UML model, in the browser or in Python, and generate the code:<br/>
  FastAPI, React, Django, Spring Boot, SQL, agents and more.</p>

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

![Draw a model in the BESSER editor, generate a web app, and run it](https://raw.githubusercontent.com/BESSER-PEARL/BESSER/master/docs/source/img/besser_quickstart.gif)

The code comes from generators, not from a language model: the same model gives the same code every time, at no cost, and you can read it, edit it and generate it again. AI is optional. It can draw the model from your description, and it can write the parts no generator covers.

## From a model to a running app

1. **Model.** Open the [BESSER editor](https://editor.besser-pearl.org), nothing to install. Draw a class diagram, describe your application to the assistant, or import what you have. You see your classes and how they are linked.
2. **Generate.** Choose **Generate > Web > Web Application**, and let the editor create the screens from your classes. You get a ZIP file with a React frontend, a FastAPI backend and a database.
3. **Run.** Unzip it and run `python3 start.py` in its folder (Python 3.11+ and Node.js 22+). Your app opens in the browser, with a page for each class where you can add, change and delete records.
4. **Go further.** For what a model cannot say, such as a payment provider or another framework, ask the assistant. The experimental [Spec-Driven Agent](https://besser.readthedocs.io/en/latest/spec_driven_agent/index.html) starts from the generated code and lets a language model write the rest.

[The same path step by step](https://besser.readthedocs.io/en/latest/start/browser.html) · [Generator or agent: when to use which, and what it costs](https://besser.readthedocs.io/en/latest/guides/choose-generator.html)

## In Python

    pip install besser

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

That is a REST API with a database, from five lines of model: it creates, reads, updates and deletes books, and refuses a page count that is not a number.

## In a terminal

The same install gives you the `besser` command, for a terminal, a CI job or a coding agent:

    besser init                                  # a starter project: model.py and besser.toml
    besser model add-attribute Book "isbn:str?"  # change the model in place
    besser build                                 # generate every output listed in besser.toml
    besser run --install --check                 # install its requirements, start it, see that it answers
    besser generate sqlalchemy model.py -o tables   # run one generator
    besser view model.py -o model.html           # draw the model

`besser generators` lists every generator and its options. `besser init --kind gui` starts with web pages, `--kind agent` with a chatbot. `besser convert` imports PlantUML, draw.io, CSV and more. With `pip install "besser[regen]"`, `besser regenerate` keeps the edits you made to generated code. See the [command-line guide](https://besser.readthedocs.io/en/latest/cli.html). A `.py` model is Python code and is executed when it is loaded, so only pass files you trust.

## The editor on your own machine

    docker run -p 8080:80 -v besser-data:/data ghcr.io/besser-pearl/besser

Then open http://localhost:8080 ([details](https://besser.readthedocs.io/en/latest/web_editor_all_in_one.html)).

## With your AI coding agent

An agent that uses BESSER generates the routine code instead of writing it, and spends its effort on what is specific to your application.

    npx skills add BESSER-PEARL/besser-skills --all    # Agent Skills for Claude Code, Cursor, Copilot, Cline and others
    claude mcp add besser -- uvx --from "besser[mcp]" besser mcp --root . --exec-py   # or the commands as MCP tools

`besser init` also writes the rules an agent needs to `AGENTS.md`. Then ask, for example: *"model a library with books and authors in BESSER and generate a FastAPI backend"*. `--exec-py` lets the tools load and change `.py` models, which executes them. To draw UML diagrams for your documents, there are also the [UML Drawing](https://github.com/BESSER-PEARL/uml-drawing) skills.

## What you can generate

| You want | BESSER generates |
|---|---|
| A full-stack web app | React frontend, FastAPI backend and database |
| A backend or REST API | FastAPI, SQLAlchemy, Pydantic · Spring Boot · Django · Supabase |
| A database | SQL DDL (PostgreSQL, MySQL, SQLite and others) · SQLAlchemy models |
| Plain code and schemas | Python classes · Java classes · JSON Schema · RDF |
| Agents and chatbots | [BESSER Agentic Framework](https://github.com/BESSER-PEARL/BESSER-Agentic-Framework) agents from agent diagrams |
| ML and quantum | PyTorch · TensorFlow · Qiskit |
| Deployment | Docker Compose · Terraform |

[All generators and their options](https://besser.readthedocs.io/en/latest/generators.html)

## Why model first

- **The same result every time.** Nothing in a generator is left to chance, so you can review its code once and trust the next run.
- **The model stays the source of truth.** Change the model, generate again, keep your edits. Class, object, state machine, agent, GUI, BPMN, neural network and quantum models live in one project.
- **AI where the generators stop.** Routine code costs nothing; a language model is only used for what is specific to your application.

## Contributing

Contributions are welcome: new generators, metamodels, bug fixes and docs. Start with [CONTRIBUTING.md](https://github.com/BESSER-PEARL/BESSER/blob/master/CONTRIBUTING.md) (local setup, tests) and the [Contributor Guide](https://besser.readthedocs.io/en/latest/contributor_guide.html). Look for [`good first issue`](https://github.com/BESSER-PEARL/BESSER/labels/good%20first%20issue) to get started. Questions go to [Discussions](https://github.com/BESSER-PEARL/BESSER/discussions).

If BESSER is useful to you, a ⭐ helps others find it.

## About

BESSER (Building bEtter Smart Software fastER) is a [low-modeling](https://modeling-languages.com/welcome-to-the-low-modeling-revolution/), [low-code](https://lowcode-book.com/) platform, funded thanks to an [FNR Pearl grant](https://modeling-languages.com/a-smart-low-code-platform-for-smart-software-in-luxembourg-goodbye-barcelona/) led by the [Luxembourg Institute of Science and Technology](https://www.list.lu/) with the participation of the [SnT/University of Luxembourg](https://www.uni.lu/snt-en/). Its modeling language, [B-UML](https://besser.readthedocs.io/en/latest/buml_language.html), is a Python-based language inspired by UML.

- **Cite:** use the "Cite this repository" button (CITATION.cff).
- **Code of Conduct:** [CODE_OF_CONDUCT.md](https://github.com/BESSER-PEARL/BESSER/blob/master/CODE_OF_CONDUCT.md) · **Governance:** [GOVERNANCE.md](https://github.com/BESSER-PEARL/BESSER/blob/master/GOVERNANCE.md)
- **Contact:** [info@besser-pearl.org](mailto:info@besser-pearl.org) · [besser-pearl.org](https://besser-pearl.org) · [LinkedIn](https://www.linkedin.com/company/besser-pearl)
- **License:** [MIT](https://github.com/BESSER-PEARL/BESSER/blob/master/LICENSE.md). Some optional features rely on third-party software; see [THIRD_PARTY_LICENSES.md](https://github.com/BESSER-PEARL/BESSER/blob/master/THIRD_PARTY_LICENSES.md).
