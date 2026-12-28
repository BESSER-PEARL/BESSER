"""``DjangoGenerator.generate`` must not destroy user content, and must not
report success when it produced nothing.

Two defects, both found in the v8.0.0 release review:

* ``project_dir`` is just ``<output_dir>/<project_name>``, and the generator
  ``rmtree``'d it unconditionally "for idempotency" — so pointing the generator
  at a directory that already held hand-written code under that name deleted it
  with no warning and no confirmation.
* ``generate()`` caught every exception, printed it, and returned normally, so
  a failed generation was indistinguishable from a successful one. The web
  editor's ``/generate-output`` packaged the result and reported success.
"""
import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, PrimitiveDataType, Property,
)


def _model():
    attr = Property(name="title", type=PrimitiveDataType("str"))
    attr.default_value = "ok"
    book = Class(name="Book")
    book.attributes = {
        Property(name="id", type=PrimitiveDataType("int"), is_id=True), attr,
    }
    return DomainModel(name="M", types={book})

def test_django_refuses_to_delete_unrelated_content(tmp_path):
    """``project_dir`` is just ``<output_dir>/<project_name>``, so a user
    directory that happens to share the name used to be rmtree'd silently."""
    import os

    from besser.generators.django import DjangoGenerator

    model = _model()
    gen = DjangoGenerator(model=model, project_name="myproject",
                          app_name="app", output_dir=str(tmp_path))
    victim = tmp_path / "myproject"
    victim.mkdir()
    (victim / "important.py").write_text("# a year of work", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        gen.generate()

    assert (victim / "important.py").read_text() == "# a year of work"


def test_a_run_that_fails_leaves_the_project_as_it_was(tmp_path, monkeypatch):
    """The project folder was removed before the first command ran."""
    import subprocess

    from besser.generators.django import DjangoGenerator

    project = tmp_path / "myproject"
    project.mkdir()
    (project / "manage.py").write_text("# from a previous run", encoding="utf-8")
    (project / "db.sqlite3").write_bytes(b"the records")

    def _stop(*a, **kw):
        raise RuntimeError("stopped")

    monkeypatch.setattr(subprocess, "run", _stop)
    with pytest.raises(RuntimeError, match="stopped"):
        DjangoGenerator(model=_model(), project_name="myproject", app_name="app", output_dir=str(tmp_path)).generate()

    assert {path.name: path.read_bytes() for path in project.iterdir()} == {
        "manage.py": b"# from a previous run", "db.sqlite3": b"the records"}


def test_update_settings_raises_when_settings_file_is_missing(tmp_path):
    """update_settings() printed I/O errors and returned, so generate() went on
    to report success for a project whose settings.py was never configured."""
    from besser.generators.django import DjangoGenerator

    gen = DjangoGenerator(model=_model(), project_name="myproject",
                          app_name="app", output_dir=str(tmp_path))
    with pytest.raises(OSError):
        gen.update_settings()
