"""An option that decides where files go and is left out when a folder is regenerated keeps the value that the folder was
generated with: with its default, the files were deleted there and written elsewhere."""
import json

import pytest

from besser.generators.registry import all_generators, get_generator
from besser.generators.regeneration import RECORD_FILENAME, RegenerationError
from besser.generators.runner import GeneratorInputError, kept_options, preview_generator, run_generator
from tests.generators.regenerable_builders import BUILDERS, library

#: What to try for an option that takes any text or number, by name.
OTHER_VALUES = {"package_name": "org.acme.shop", "java_version": "17", "spring_boot_version": "3.5.6",
                "seeds": [0, 1], "backend_type": "fake_backend", "docker_name": "shop",
                "components": ["FormBlock"]}


def _other_value(option):
    if option.name in OTHER_VALUES:
        return OTHER_VALUES[option.name]
    if option.choices:
        others = [choice for choice in option.choices if choice != option.effective_default]
        return others[:1] if option.type == "array" else others[0]
    return {"string": "Other", "integer": 3, "array": [3]}[option.type]


def _switches_apart(spec):
    # A switch adds files or leaves them out. It moves none, and its files do not tell whether the model asked for them.
    return [option for option in spec.declared if option.type != "boolean"]


@pytest.mark.parametrize("generator_id", [spec.id for spec in all_generators()
                                          if spec.supports_regenerate and _switches_apart(spec)])
def test_every_option_that_moves_files_is_kept(tmp_path, generator_id):
    if generator_id == "django":
        pytest.importorskip("django")
    spec = get_generator(generator_id)
    generator = BUILDERS[generator_id](str(tmp_path / "unused"))
    models = {kind: generator.gui_model if kind == "gui" else generator.model for kind in spec.models}
    usual = set(preview_generator(generator_id, models, str(tmp_path / "usual")))
    for option in _switches_apart(spec):
        folder, options = str(tmp_path / option.name), {option.name: _other_value(option)}
        try:
            paths = set(preview_generator(generator_id, models, folder, options))
        except GeneratorInputError:
            assert generator_id in ("forecaster", "web_app")  # a network fits one window and horizon, pages need methods
            continue
        if usual <= paths:
            continue
        run_generator(generator_id, models, folder, options, record=True)
        assert kept_options(generator_id, folder) == options


@pytest.fixture
def spring(tmp_path):
    """A recorded project whose application has the name of a class, and characters that no Java class has."""
    run_generator("spring", {"domain": library()}, str(tmp_path / "shop"),
                  {"app_name": "book-shop", "package_name": "org.acme"}, record=True)
    return tmp_path / "shop"


def test_an_option_that_is_given_is_not_kept(spring):
    assert kept_options("spring", spring) == {"app_name": "book-shop", "package_name": "org.acme"}
    assert kept_options("spring", spring, {"package_name": "com.example"}) == {"app_name": "book-shop"}


def test_a_folder_without_a_record_is_read_itself(spring):
    (spring / RECORD_FILENAME).unlink()
    assert kept_options("spring", spring) == {"app_name": "book-shop", "package_name": "org.acme"}


def test_nothing_is_kept_of_an_empty_folder_or_of_another_generator_s(spring, tmp_path):
    assert kept_options("spring", tmp_path / "missing") == {}
    with pytest.raises(RegenerationError, match="holds the output of SpringBackendGenerator"):
        kept_options("sql", spring)


def test_a_folder_with_several_outputs_asks_which_one_is_meant(tmp_path):
    for dialect in ("mysql", "postgresql"):
        run_generator("sql", {"domain": library()}, str(tmp_path), {"sql_dialect": dialect})
    with pytest.raises(GeneratorInputError, match="sql_dialect=postgresql; sql_dialect=mysql|"
                                                  "sql_dialect=mysql; sql_dialect=postgresql"):
        kept_options("sql", tmp_path)
    assert kept_options("sql", tmp_path, {"sql_dialect": "mysql"}) == {}


def test_a_record_of_another_version_says_it_too(spring):
    record = json.loads((spring / RECORD_FILENAME).read_text(encoding="utf-8"))
    record["besser_version"] = "9.0.3"
    (spring / RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    assert kept_options("spring", spring) == {"app_name": "book-shop", "package_name": "org.acme"}
