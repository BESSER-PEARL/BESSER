import contextlib
import copy
import functools
import os
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, List, Optional, Sequence, Set

from besser.BUML.metamodel.structural import Class, DomainModel, Model

# The trace module is imported where a run uses it: every ``besser`` command imports this module.
if TYPE_CHECKING:
    from besser.BUML.metamodel.traceability import LLM
    from besser.generators.regeneration import EarlierOutput, RegenerationReport
    from besser.utilities.generation_trace import FileTrace, TraceRegion, TraceSource

class UnsafeOutputPathError(ValueError):
    """A path a generator would write to, built from a model's names, leads out of its output folder."""


def path_inside(folder: str, relative: str) -> str:
    """``relative`` joined to ``folder``, refusing a path that would leave it.

    Generators build file names from model names (an agent's, a class's), which come from
    the user's model: ``../x`` or an absolute path there must not write outside the output.

    Raises:
        UnsafeOutputPathError: ``relative`` is absolute or goes up out of ``folder``.
    """
    rel = os.path.relpath(os.path.normpath(os.path.join(folder, relative)), os.path.normpath(folder))
    if os.path.isabs(relative) or rel == os.pardir or rel.startswith(os.pardir + os.sep):
        raise UnsafeOutputPathError(f"{relative!r} cannot be written: it leads out of the output folder "
                                    "(a name in the model holds '..' or a path separator)")
    return os.path.join(folder, relative)


class InvalidIdentifierError(ValueError):
    """A model name that a generator would write into code is not a valid identifier."""


def require_valid_identifiers(model: DomainModel) -> None:
    """Refuse to render ``model`` while any name it emits as code is not an identifier.

    The ``NamedElement.name`` setter stays lenient so saved models keep loading;
    generators that write names verbatim into Python call this before rendering,
    so a name such as ``A=1;...`` can never become a statement in generated code.

    Raises:
        InvalidIdentifierError: With every offending name, one per line.
    """
    errors = model.invalid_identifier_names()
    if errors:
        raise InvalidIdentifierError("Cannot generate code from this model:\n" + "\n".join(errors))


def require_database_file_name(model: DomainModel) -> None:
    """Refuse a model whose name cannot name the SQLite file of the generated code.

    Raises:
        InvalidIdentifierError: If the name holds a slash.
    """
    if "/" in (model.name or ""):
        raise InvalidIdentifierError(f"Cannot generate code from this model:\nThe model's name {model.name!r} holds a "
                                     "slash: the SQLite database file is named after it, and would be in another "
                                     "folder. Remove that character.")


def _package(requirement: str) -> str:
    """The name in a line of a ``requirements.txt``."""
    return re.match(r"[\w.-]*", requirement.strip()).group().lower()


def _one_run(generate: Callable) -> Callable:
    """``generate`` as one run: ``traced_files``, ``ai_files`` and ``ai_llm`` start empty, so they
    describe this run only, and its trace markers carry a nonce of their own (``trace_run``).

    A ``generate()`` that calls its base class's is part of the same run.
    """
    @functools.wraps(generate)
    def run(self, *args, **kwargs):
        if self.__dict__.get("_in_run"):
            return generate(self, *args, **kwargs)
        from besser.utilities.generation_trace import trace_run

        self.traced_files.clear()
        self._unused_left_out.clear()
        self.ai_files = set()
        self.ai_llm = None
        self._in_run = True
        try:
            with trace_run(), self._placeholders_pruned():
                return generate(self, *args, **kwargs)
        finally:
            self._in_run = False
    return run


class GeneratorInterface(ABC):
    """A code generator: ``generate()`` writes code derived from ``model`` into ``output_dir``.

    Tracing: ``traced_files`` maps each file the generator wrote with :meth:`_write_traced`
    (by path relative to its output directory, ``/``-separated) to the
    :class:`~besser.utilities.generation_trace.FileTrace` of what it was rendered from. It is
    always present and empty for a generator that records nothing, whose files still get
    file-level links (``besser.utilities.generation_trace.collect_generated_files``).
    ``ai_files`` are the files (same paths) an LLM wrote or changed during the run, with
    ``ai_llm`` the LLM that did: a trace records them with AI evidence, not a rule
    (``build_generation_trace(ai_files=..., llm=...)``). Both are empty for a deterministic run.
    """

    # Opt-in for regenerate(): the output must be byte-identical for one model, or a merge
    # could not tell a model change from noise (tests/generators/test_regenerable_generators.py).
    regenerable = False
    # The file, beside the generated entry point, that the generated code loads hand-written code
    # from and that no generation writes (``extensions.py`` of the backend); None when there is none.
    extension_file = None

    # The file of a generated frontend that is the user's, relative to the output folder: the frontend
    # loads what it exports (pages, menu entries, columns), so hand-written UI needs no edit of a
    # generated page. Not generated, and kept by regenerate. None: the generator has no such file.
    frontend_extension_file = None

    # Set on a generator before ``regenerate()``: generated files that nothing uses leave the folder, once its owner
    # agreed (``besser component remove-unused``).
    drop_unused = False
    # The folder a run through a scratch folder is for; see _earlier_output
    _earlier = None

    # What ``AGENTS.md`` of a ``besser`` project tells a coding agent about this generator's output, in
    # place of the guide to BESSER's own backend and web app: where hand-written code goes, what the
    # generated API looks like. Markdown; ``{dir}`` is replaced by the output's folder. None: the
    # generator has nothing of its own to say.
    agent_guide = None

    @classmethod
    def check_model(cls, *models: Model, **options: Any) -> List[str]:
        """What of ``models`` this generator cannot generate, one message per problem; empty when it
        generates all of it, which is what a generator that does not override this answers.

        ``besser model`` calls it on the model a change would leave, for a generator a project declares in
        ``besser.toml`` (``[generator.NAME]``), and writes nothing when the change adds a problem: the
        refusal comes with the command that causes it, not at the next build. A problem the model had
        before the change does not stop it. A message names the element and says what to do instead.

        Args:
            *models: The models the constructor takes, in its order (the domain model, then the GUI model
                of a generator that reads both).
            **options: The options the constructor takes, as the project sets them for the output.

        Returns:
            list[str]: The problems; empty when there are none.
        """
        return []

    @classmethod
    def describe_class(cls, model: DomainModel, class_: Class, **options: Any) -> Optional[Dict[str, List[str]]]:
        """What this generator writes for the class ``class_`` of ``model``, for ``besser info --class``:
        lists of short texts by what they are, such as ``{"routes": ["GET /book/"], "code": ["models.Book"]}``
        (``routes``, as ``"METHOD /path/"``, are printed with the methods of one path joined). None, which
        is what a generator that does not override this answers: nothing of its own to say.

        A project whose outputs are all written by generators that override it is described by them
        alone: ``besser info`` then leaves out the routes and names of BESSER's own backend.

        Args:
            model: The domain model.
            class_: One of its classes.
            **options: The options the constructor takes, as the project sets them for the output.

        Returns:
            dict[str, list[str]] | None: The texts by label, in the order to print them.
        """
        return None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "generate" in cls.__dict__:
            cls.generate = _one_run(cls.__dict__["generate"])

    @abstractmethod
    def __init__(self, model: Model, output_dir: str = None):
        self.model = model
        self.output_dir = output_dir

    @abstractmethod
    def generate(self):
        pass

    def regenerate(self, adopt: bool = False) -> "RegenerationReport":
        """Bring the output folder up to this generator's model, keeping edits made in it.

        ``generate()`` overwrites; this runs it in a scratch folder and merges the result
        against what was generated last time, recorded in the folder. An edit is kept or
        flagged, never overwritten, and files the generator does not produce are left alone.
        Needs ``pip install "besser[regen]"`` and an explicit ``output_dir``.

        Args:
            adopt: Record a folder generated before this existed as this model's output,
                changing no file that is there and writing those that are missing. Run it once,
                with the model and the version of BESSER those files came from.

        Returns:
            RegenerationReport: What changed, and what needs attention.

        Raises:
            RegenerationError: The folder cannot be regenerated safely; no generated file was changed.
        """
        from besser.generators.regeneration import regenerate_output, text_on_disk

        report = regenerate_output(self, adopt)
        self._say_after_run(lambda rel: text_on_disk(self.output_dir, rel))
        return report

    def _regeneration_refusal(self) -> "str | None":
        """Why this instance cannot regenerate, as its options stand; ``None`` when it can."""
        return None

    def _earlier_output(self) -> "EarlierOutput":
        """The folder this run generates into, as it was before: the output folder, also when the run goes through a
        scratch folder."""
        from besser.generators.regeneration import EarlierOutput

        return self._earlier or EarlierOutput.read(self.build_generation_dir(), self.drop_unused)

    def _keep_generated_values(self, previous: dict[str, bytes], generated: dict[str, bytes]) -> dict[str, bytes]:
        """``generated`` with any value that must stay the same across regenerations taken from ``previous``.

        An import, a helper or a package that this run left out as unused, and ``previous`` has, stays: an edit, or
        another file of the project, may use it by now. A generator that overrides this calls it too.
        """
        kept = dict(generated)
        for path, (written, with_names_of) in self._unused_left_out.items():
            if path in previous and path in generated:
                text = with_names_of(previous[path].decode("utf-8", "replace"))
                kept[path] = generated[path].replace(written.encode("utf-8"), text.encode("utf-8"))
        return kept

    @classmethod
    def _placing_options(cls, paths: Collection[str], read: Callable[[str], str]) -> list[dict[str, Any]]:
        """The options that decide where the files of its output go, such as the name of the project folder, with the
        values that an output of the files ``paths`` was generated with; one dict for each output they can be. Empty
        when the paths of the generator depend on the model only, or none of its output is there.

        Args:
            paths: Relative to the output folder, with ``/``.
            read: The text of one of them.
        """
        return []

    def _without_secrets(self, files: dict[str, bytes]) -> dict[str, bytes]:
        """``files`` as the record holds them: it stays with the code, even once a secret has moved out of it."""
        return files

    def _users_files(self, folder: str) -> "set[str]":
        """The files of its output, relative to ``folder`` with ``/``, that the user wrote there: no generation writes,
        merges or records them."""
        return set()

    def _generated_before(self, recorded: dict[str, bytes], found: dict[str, bytes],
                          generated: dict[str, bytes]) -> dict[str, bytes]:
        """What an earlier run generated, which edits are told from: ``recorded``, and what the files ``found`` in the
        folder say of it themselves. ``generated`` is the new output."""
        return recorded

    def _say_after_run(self, read: "Callable[[str], str | None]", dry_run: bool = False) -> None:
        """Log what the user has to know of the output as a run left it, edits and conflicts included, or as it would with
        ``dry_run``. A run that goes through a scratch folder calls this at its end; ``generate()`` does so itself when it
        writes into the output folder.

        Args:
            read: The text of a file of the output, by path relative to it with ``/``; None when there is none.
        """

    @contextlib.contextmanager
    def _placeholders_pruned(self):
        """Run with ``self.model`` as ``DomainModel.without_placeholders()``: the classes and enumeration
        literals named ``"..."`` (hidden from the editor's diagram) are not generated. The model given to
        the generator is put back afterwards and never modified.

        ``generate()`` is wrapped by it; a generator's other public method that reads the model uses it too.
        """
        original = getattr(self, "model", None)
        if not isinstance(original, DomainModel) or not original.has_placeholders():
            yield
            return
        original_gui = getattr(self, "gui_model", None)
        try:
            # A GUI model refers to the classes of the domain model: copying it in the same pass makes it
            # refer to the copies, which are the ones generated.
            copies: dict = {}
            self.model = original.without_placeholders(copies)
            if original_gui is not None:
                self.gui_model = copy.deepcopy(original_gui, copies)
            yield
        finally:
            self.model = original
            if original_gui is not None:
                self.gui_model = original_gui

    @property
    def traced_files(self) -> Dict[str, "FileTrace"]:
        """dict[str, FileTrace]: What each file the last run wrote was rendered from, by path relative to the
        output directory (``/``-separated). Empty until ``generate()`` writes a traced file, and
        emptied when it starts again."""
        # Created on first use: a subclass need not call this __init__ for its traces to be kept.
        if "_traced_files" not in self.__dict__:
            self._traced_files: Dict[str, "FileTrace"] = {}
        return self._traced_files

    @property
    def _unused_left_out(self) -> Dict[str, "tuple[str, Callable[[str], str]]"]:
        """For each file the last run left something unused out of: its text, and the function that gives the text
        with what an earlier version of the file has. By path, as ``traced_files``."""
        return self.__dict__.setdefault("_unused_left_out_files", {})

    @property
    def ai_files(self) -> Set[str]:
        """set[str]: The files, by path relative to the output directory, an LLM wrote or changed in the
        last run (a generator's optional LLM step). Empty for a deterministic run."""
        if "_ai_files" not in self.__dict__:
            self._ai_files: Set[str] = set()
        return self._ai_files

    @ai_files.setter
    def ai_files(self, paths: Set[str]):
        self._ai_files = set(paths)

    @property
    def ai_llm(self) -> Optional["LLM"]:
        """LLM: The LLM that wrote ``ai_files`` (None when there are none, or it is unknown)."""
        return self.__dict__.get("_ai_llm")

    @ai_llm.setter
    def ai_llm(self, llm: Optional["LLM"]):
        self._ai_llm = llm

    def _write_traced(self, relative_path: str, rendered: str, *sources: Optional["TraceSource"],
                      output_dir: Optional[str] = None) -> str:
        """Write a template render without its trace markers, and record what it was rendered from.

        The file is written as UTF-8 with ``\\n`` line endings, whatever the platform, so its
        lines are the ones the trace counts. Folders on the way are created.

        Args:
            relative_path: Where to write, relative to ``output_dir``; also the key in ``traced_files``.
            rendered: The render of a template (of an environment from
                ``besser.utilities.generation_trace.traced_environment``), with its trace markers.
            *sources: The elements the whole file was generated from (``trace_source(element, rule)``);
                None entries (an element without an id) are skipped.
            output_dir: The folder the generator writes its output to; defaults to
                :meth:`build_generation_dir`. Pass it when the generator has its own default.

        Returns:
            str: The text written (the render without markers).
        """
        from besser.utilities.generation_trace import extract_trace_regions

        code, regions = extract_trace_regions(rendered)
        self._record_file(relative_path, code, regions, sources, output_dir)
        return code

    def _write_python(self, relative_path: str, rendered: str, *sources: Optional["TraceSource"],
                      output_dir: Optional[str] = None, keep: Collection[str] = (),
                      helpers: Collection[str] = ()) -> str:
        """Write the render of a Python file as :meth:`_write_traced` does, without the names that its first lines
        import and it does not use.

        Args:
            keep: Names that stay, used or not, because other files take them from this one.
            helpers: Functions at the top of the file that are left out too when nothing calls them.
        """
        from besser.utilities.generation_trace import extract_trace_regions
        from besser.utilities.unused_imports import head_names, without_unused

        full, _ = extract_trace_regions(rendered)
        written = self._write_traced(relative_path, without_unused(rendered, keep, helpers, parsed=full), *sources,
                                     output_dir=output_dir)
        if written != full:
            self._unused_left_out[relative_path.replace(os.sep, "/")] = (
                written, lambda previous: without_unused(full, {*keep, *head_names(previous)}, helpers))
        return written

    def _packages_left_out(self, relative_path: str, written: str, full: str) -> None:
        """Remember that ``written``, a ``requirements.txt``, leaves out lines of ``full``: a project whose earlier
        version has such a package keeps it (:meth:`_keep_generated_values`)."""
        def with_packages_of(previous: str) -> str:
            before = {_package(line) for line in previous.splitlines()}
            return "\n".join(line for line in full.split("\n") if line in lines or _package(line) in before)

        lines = written.split("\n")
        self._unused_left_out[relative_path.replace(os.sep, "/")] = (written, with_packages_of)

    def _write_file(self, relative_path: str, text: str, *sources: Optional["TraceSource"],
                    output_dir: Optional[str] = None) -> str:
        """Write text that is not a template render (a user's own config or skill) as :meth:`_write_traced` does.

        Nothing is extracted from it: it holds no trace markers, and what looks like one is
        written as it is. Only its whole-file ``sources`` are recorded.

        Returns:
            str: ``text``.
        """
        self._record_file(relative_path, text, (), sources, output_dir)
        return text

    def _record_file(self, relative_path: str, code: str, regions: Sequence["TraceRegion"],
                     sources: Sequence[Optional["TraceSource"]], output_dir: Optional[str]) -> None:
        from besser.utilities.generation_trace import FileTrace

        base = os.path.realpath(output_dir if output_dir is not None else self.build_generation_dir())
        file_path = os.path.realpath(path_inside(base, relative_path))
        try:
            inside = os.path.commonpath([base, file_path]) == base
        except ValueError:  # on different drives
            inside = False
        if not inside:  # a link inside the folder points out of it
            raise UnsafeOutputPathError(f"{relative_path!r} cannot be written: it leads out of the output folder "
                                        "through a link")
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        with open(file_path, mode="w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        key = relative_path.replace(os.sep, "/")
        self.traced_files[key] = FileTrace(tuple(regions), tuple(s for s in sources if s is not None))

    def _merge_traced_files(self, child: "GeneratorInterface", prefix: str = "") -> None:
        """Add the traces of a generator this one ran into its output (a composite's part).

        A file the child's LLM wrote (``child.ai_files``) joins this generator's ``ai_files``
        instead, without its regions: they are not template output.

        Args:
            child: The generator, after its ``generate()``.
            prefix: The folder, relative to this generator's output directory, the child wrote
                into (``"backend"``); empty when it wrote into the same one.
        """
        from besser.utilities.generation_trace import prefixed_traces

        ai_files = set(prefixed_traces(dict.fromkeys(child.ai_files), prefix))
        self._unused_left_out.update(prefixed_traces(child._unused_left_out, prefix))
        self.traced_files.update({path: trace for path, trace in prefixed_traces(child.traced_files, prefix).items()
                                  if path not in ai_files})
        if ai_files:
            self.ai_files.update(ai_files)
            self.ai_llm = child.ai_llm or self.ai_llm

    @property
    def model(self) -> Model:
        return self.__model

    @model.setter
    def model(self, model: Model):
        self.__model = model

    @property
    def output_dir(self) -> str:
        return self.__output_dir

    @output_dir.setter
    def output_dir(self, output_dir: str):
        self.__output_dir = output_dir

    def build_generation_path(self, file_name:str) -> str:
        """``file_name`` in the output folder.

        Raises:
            UnsafeOutputPathError: ``file_name`` leads out of the output folder.
        """
        return path_inside(self.build_generation_dir(), file_name)

    def build_generation_dir(self) -> str:
        if self.output_dir is not None:
            os.makedirs(self.output_dir, exist_ok=True)
            file_path = os.path.join(self.output_dir)
        else:
            working_path = os.path.abspath('')
            os.makedirs(os.path.join(working_path, "output"), exist_ok=True)
            file_path = os.path.join(working_path, "output")
        return file_path
