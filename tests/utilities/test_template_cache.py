"""Environments of the same configuration share compiled templates, and nothing of a model goes with them."""
import pytest
from jinja2 import DictLoader, Environment, pass_context

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator
from besser.generators.template_names import TemplateNames
from besser.utilities import template_cache
from besser.utilities.template_cache import CachedEnvironment


@pytest.fixture(autouse=True)
def compiled(monkeypatch):
    """The source of each template that was compiled, from an empty cache."""
    monkeypatch.setattr(template_cache, "_compiled", {})
    sources = []
    compile_ = Environment.compile
    monkeypatch.setattr(Environment, "compile", lambda self, source, *args: sources.append(source)
                        or compile_(self, source, *args))
    return sources


def _render(source, filters=None, env=None, **options):
    env = env or CachedEnvironment(loader=DictLoader({"t": source}), **options)
    env.filters.update(filters or {})
    return env.get_template("t").render(x="x")


def test_a_template_is_compiled_once(compiled):
    assert [_render("{{ x }}!") for _ in range(3)] == ["x!"] * 3
    assert compiled == ["{{ x }}!"]


def test_a_changed_template_is_compiled_again(compiled):
    assert (_render("{{ x }}1"), _render("{{ x }}2")) == ("x1", "x2")
    assert len(compiled) == 2


def test_a_filter_of_one_model_is_not_kept_for_the_next(compiled):
    """Jinja calls a filter on a constant while it compiles, so the code held the answer of the first model."""
    assert _render("{{ 'Book' | table }}", {"table": lambda name: "book_1"}) == "book_1"
    assert _render("{{ 'Book' | table }}", {"table": lambda name: "book_2"}) == "book_2"
    assert len(compiled) == 1


def test_a_filter_that_takes_the_context_is_another_configuration():
    source = "{{ 'a' | f }}"
    assert _render(source, {"f": lambda value: value}) == "a"
    assert _render(source, {"f": pass_context(lambda context, value: value + context["x"])}) == "ax"


def test_each_option_is_another_configuration():
    source = "{% if x %}\n<{{ '&' }}>\n{% endif %}"
    for options in ({}, {"trim_blocks": True}, {"autoescape": True}, {"finalize": lambda value: "f"}):
        expected = Environment(loader=DictLoader({"t": source}), **options).get_template("t").render(x=1)
        assert _render(source, **options) == expected


def test_the_names_a_model_takes_from_a_template_stay_its_own(compiled):
    source = "Depends = {{ x }}"

    def render(*names):
        env = CachedEnvironment(loader=DictLoader({"t": source}))
        template_names = TemplateNames(env, names)
        return template_names.resolve(_render(source, env=env))

    assert render("Depends") == "Depends_ = x"
    assert render("Book") == render("Author") == "Depends = x"
    assert len(compiled) == 2  # with the clash and without: other names of a model change nothing


def test_the_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(template_cache, "MAX_ENTRIES", 2)
    for number in range(5):
        assert _render(f"{number}") == str(number)
    assert len(template_cache._compiled) == 2


def test_a_second_backend_compiles_nothing_and_holds_its_own_model(tmp_path, compiled):
    def generate(name):
        model = DomainModel(name, types={Class(name, attributes={Property("title", StringType)})})
        BackendGenerator(model, output_dir=str(tmp_path / name)).generate()
        return "".join(path.read_text(encoding="utf-8") for path in (tmp_path / name).rglob("*") if path.is_file())

    generate("Planet")
    compiled.clear()
    assert "planet" not in generate("Author").lower()
    assert compiled == []


def test_a_render_during_a_compile_keeps_its_filters(monkeypatch):
    """The Python, Java and Spring environments are shared by the threads of the backend."""
    env = CachedEnvironment(loader=DictLoader({"t": "{{ x | twice }}", "other": "{{ 'a' | twice }}"}))
    env.filters["twice"] = lambda value: value * 2
    template = env.get_template("t")
    compile_ = Environment.compile
    rendered = []

    def compile_while_rendering(self, *args):
        rendered.append(template.render(x="x"))
        return compile_(self, *args)

    monkeypatch.setattr(Environment, "compile", compile_while_rendering)
    assert env.get_template("other").render() == "aa"
    assert rendered == ["xx"]
