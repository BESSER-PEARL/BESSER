"""
Project Builder

This module generates Python code for complete BUML projects including all models.
"""

import ast
import functools
import json
import logging
import os
import re
import tempfile
import uuid
import shutil
from collections import Counter
from typing import Dict, List, Optional, Sequence
from besser.BUML.metamodel.structural.structural import DomainModel
from besser.BUML.metamodel.bpmn import BPMNModel
from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.kg import KnowledgeGraph
from besser.BUML.metamodel.nn import NN
from besser.BUML.metamodel.object.object import ObjectModel
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.quantum import QuantumCircuit
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.state_machine.state_machine import StateMachine
from besser.BUML.metamodel.traceability import TraceModel
from besser.BUML.metamodel.uml_component import ComponentModel
from besser.BUML.metamodel.uml_deployment import DeploymentModel
from besser.utilities.buml_code_builder.common import (
    _comment_safe, _escape_python_string, assigned_names, buml_header, domain_element_variables,
)
from besser.utilities.buml_code_builder.domain_model_builder import (
    domain_model_to_code,
    object_model_to_code,
    contains_user_class,
    is_user_object_model,
)
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.state_machine_builder import state_machine_to_code
from besser.utilities.buml_code_builder.quantum_model_builder import quantum_model_to_code
from besser.utilities.buml_code_builder.kg_model_builder import kg_model_to_code
from besser.utilities.buml_code_builder.nn_model_builder import nn_model_to_code
from besser.utilities.buml_code_builder.bpmn_model_builder import bpmn_model_to_code
from besser.utilities.buml_code_builder.component_model_builder import component_model_to_code
from besser.utilities.buml_code_builder.deployment_model_builder import deployment_model_to_code
from besser.utilities.buml_code_builder.trace_model_builder import structural_variables, trace_model_to_code

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _reference_user_domain_model() -> Optional[DomainModel]:
    """The user reference domain model shipped with the editor backend, or ``None`` when it is unavailable.
    Imported when a project is written: the generators import this package, and the backend's is slow to load."""
    try:
        from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import domain_model
    except ImportError:
        return None
    return domain_model


def is_user_reference_domain_model(model: DomainModel) -> bool:
    """Return True if *model* is the user reference domain model (User Modeling Language).

    It is the model itself, or a model with exactly its classes (the
    reference model re-executed from an exported project). A class diagram
    that merely has a class named ``User`` is an ordinary domain model. When
    the reference model is unavailable, any model with a ``User`` class counts.
    """
    reference = _reference_user_domain_model()
    if reference is None:
        return contains_user_class(model)
    if model is reference:
        return True
    reference_names = {cls.name for cls in reference.get_classes()}
    return {cls.name for cls in model.get_classes()} == reference_names


def _is_user_reference_object_model(model: ObjectModel, user_classes: set) -> bool:
    """Return True if every object of *model* instantiates a user reference class.

    *user_classes* holds the classes of the user reference domain model(s).
    When the reference model is unavailable, falls back to the name-based
    ``is_user_object_model`` heuristic.
    """
    if _reference_user_domain_model() is None:
        return is_user_object_model(model)
    objects = model.objects or set()
    return bool(objects) and all(obj.classifier in user_classes for obj in objects)


def _suffixed_name(base_name: str, index: int, total: int) -> str:
    """Return *base_name* with a ``_<index>`` suffix when *total* > 1."""
    if total <= 1:
        return base_name
    return f"{base_name}_{index}"


def _section_label(model, fallback: str) -> str:
    """The title of a section header: the name of its model, on one line and without the ``"`` that ends a title."""
    return (_comment_safe(getattr(model, "name", "")) or fallback).replace('"', "'")


# The fixed "# <KIND> MODEL #" banner a model builder writes, with its borders.
_BUILDER_BANNER = re.compile(r"^#+\n# [A-Z ]+ MODEL #\n#+\n", re.MULTILINE)
# The same with any label: an object model's is numbered and titled.
_SECTION_BANNER = re.compile(r"^#+\n# .* #\n#+\n", re.MULTILINE)


def _editor_id_lines(project: Project) -> list:
    """``# diagram-id`` / ``# diagram-title`` / ``# diagram-references`` /
    ``# class-ids`` / ``# method-diagrams`` comment lines for the web editor.

    ``json_to_buml_project`` records the diagram each model came from; the
    importer restores those ids, titles and object and GUI diagram references (in
    section order per diagram type), the class node ids, which
    cross-diagram references (object ``classId``, component ``realizes`` /
    ``processModelRefs``, ...) point at, and the diagrams methods are
    implemented by.
    """
    diagram_ids = getattr(project, "_diagram_ids", None) or {}
    diagram_references = getattr(project, "_diagram_references", None) or {}
    lines = []
    class_ids = {}
    method_diagrams = {}
    for model in project.models:
        entry = diagram_ids.get(id(model))
        if entry is None:
            continue
        diagram_type, diagram_id, title = entry
        lines.append(f"# diagram-id {diagram_type}: {json.dumps(diagram_id)}")
        # One per id, empty when untitled, so the titles line up with the ids.
        title = title if isinstance(title, str) else ""
        lines.append(f"# diagram-title {diagram_type}: {json.dumps(title)}")
        if diagram_type in ("ObjectDiagram", "GUINoCodeDiagram"):
            references = diagram_references.get(id(model)) or {}
            lines.append(f"# diagram-references {diagram_type}: {json.dumps(references, sort_keys=True)}")
        index = getattr(model, "_wme_class_index", None)
        if diagram_type == "ClassDiagram" and index:
            class_ids[diagram_id] = {cls.name: wid for wid, cls in index.items()}
        method_refs = getattr(model, "method_diagram_refs", None)
        if diagram_type == "ClassDiagram" and method_refs:
            method_diagrams[diagram_id] = [[*method, refs] for method, refs in sorted(method_refs.items())]
    if class_ids:
        lines.append(f"# class-ids {json.dumps(class_ids, sort_keys=True)}")
    if method_diagrams:
        lines.append(f"# method-diagrams {json.dumps(method_diagrams, sort_keys=True)}")
    return lines


def _section_titles(models: Sequence, titles_by_id: Dict[int, str]) -> List[str]:
    """Return the title each model's section banner carries, in order.

    A model's diagram title (``titles_by_id``, keyed by ``id(model)``: the NN
    and KG metamodels store only a sanitized ``name``), else its name. A title
    that siblings share gets the model's 1-based position appended,
    ``"Graph (2)"``, so the re-imported diagrams can be told apart; a title of
    its own is kept as it is, so it survives any number of round trips.
    """
    titles = [titles_by_id.get(id(m)) or getattr(m, "name", "") or "" for m in models]
    counts = Counter(titles)
    return [
        f"{title} ({idx})" if title and counts[title] > 1 else title
        for idx, title in enumerate(titles, start=1)
    ]


class _DomainNames:
    """Which domain model of the file each variable of a structural section is bound to, as the file is written."""

    def __init__(self):
        self._variables: Dict[str, Dict[str, object]] = {}  # domain model variable -> what its section binds
        self._bound: Dict[str, str] = {}  # variable -> the domain model variable it was bound for last

    def add(self, model_var: str, model: DomainModel) -> None:
        self._variables[model_var] = domain_element_variables(model)
        self._bound.update(dict.fromkeys(self._variables[model_var], model_var))

    def owner_of(self, object_model: ObjectModel) -> Optional[str]:
        """The variable of the domain model the objects are instances of."""
        classes = {id(obj.classifier) for obj in object_model.objects}
        return next((model_var for model_var, variables in self._variables.items()
                     if any(id(element) in classes for element in variables.values())), None)

    def rebind(self, code: str, model_var: Optional[str]) -> str:
        """The lines that give ``code``, a section about ``model_var``, the elements of that model where a later
        structural section took their names. Empty unless two class diagrams share a name."""
        used = {node.id for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Name)}
        names = sorted(name for name in used.intersection(self._variables.get(model_var, ()))
                       if self._bound[name] != model_var)
        if not names:
            return ""
        self._bound.update(dict.fromkeys(names, model_var))
        lines = [f'{name} = bind_domain_element({model_var}, "{name}")\n' for name in names]
        return (f"# Another class diagram has these names too: here they are the ones of {model_var}\n"
                "from besser.utilities.buml_code_builder.common import bind_domain_element\n" + "".join(lines) + "\n")


def _write_temp_to_output(temp_path: str, out_file, section_header: str = "", names: Optional[_DomainNames] = None,
                          domain_model_var: Optional[str] = None):
    """Read a temp file and append its content (with optional header) to *out_file*.

    With ``names``, the content is about ``domain_model_var`` and gets the names of that model.
    """
    with open(temp_path, "r", encoding="utf-8") as tmp:
        content = tmp.read()
    # One version header per file: the project writes its own at the top.
    content = content.removeprefix(buml_header())
    rebound = names.rebind(content, domain_model_var) if names else ""
    if rebound:
        banner = _SECTION_BANNER.search(content)
        content = content[:banner.end()] + rebound + content[banner.end():]
    if section_header:
        # The numbered header replaces the builder's banner: with both, the
        # importer reads each model as two sections.
        content = _BUILDER_BANNER.sub("", content, count=1)
        out_file.write(section_header)
    out_file.write(content)
    out_file.write("\n\n")


def project_to_code(project: Project, file_path: str, sm: str = "", emit_ids: bool = False,
                    trace: Optional[TraceModel] = None):
    """
    Generates Python code for a complete B-UML project and writes it to a specified file.

    This function handles projects with multiple models of the same type.  When a
    project contains more than one model of a given kind (e.g. two DomainModels),
    each generated variable receives a numeric suffix (``domain_model_1``,
    ``domain_model_2``, ...).  When there is only one model of a given kind the
    output is identical to the previous single-model behaviour (no suffix).

    Parameters:
        project (Project): The B-UML project containing multiple models
        file_path (str): The path where the generated code will be saved
        sm (str): Deprecated. Legacy state machine code string (kept for backward
                  compatibility). StateMachine objects in the project's model list
                  are now handled automatically.
        emit_ids (bool): Write element ids in the structural models (see
                  ``domain_model_to_code``). Off by default.
        trace (TraceModel): The project trace, written as a TRACEABILITY
                  section bound to ``trace_model``, which references the
                  elements of the structural sections it is about. It is not one
                  of the project's models, so it stays out of ``Project(models=...)``.

    Outputs:
        - A Python file containing all models in the project
    """
    output_dir = os.path.dirname(file_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not file_path.endswith('.py'):
        file_path += '.py'

    # ------------------------------------------------------------------ #
    # Classify every model in the project into typed buckets              #
    # ------------------------------------------------------------------ #
    domain_models = []          # regular DomainModels (no User class)
    object_models = []          # regular ObjectModels (not user-related)
    user_domain_models = []     # DomainModels containing a User class
    user_object_models = []     # ObjectModels for user reference domain
    agent_models = []
    gui_models = []
    quantum_models = []
    kg_models = []
    state_machine_models = []   # StateMachine models
    nn_models = []
    bpmn_models = []
    component_models = []        # ComponentModel models (UML Component diagrams)
    deployment_models = []       # DeploymentModel models (UML Deployment diagrams)

    # A UserDiagram is an ObjectModel over the user reference domain model, so
    # it is recognised by its objects' classes: those of the reference model
    # itself or of a copy of it in the project.
    user_reference_classes = set()
    reference = _reference_user_domain_model()
    if reference is not None:
        user_reference_classes.update(reference.get_classes())
    for model in project.models:
        if isinstance(model, DomainModel) and is_user_reference_domain_model(model):
            user_reference_classes.update(model.get_classes())

    for model in project.models:
        if isinstance(model, DomainModel):
            if is_user_reference_domain_model(model):
                user_domain_models.append(model)
            else:
                domain_models.append(model)
        elif isinstance(model, ObjectModel):
            if _is_user_reference_object_model(model, user_reference_classes):
                user_object_models.append(model)
            else:
                object_models.append(model)
        elif isinstance(model, Agent):
            agent_models.append(model)
        elif isinstance(model, StateMachine):
            state_machine_models.append(model)
        elif isinstance(model, GUIModel):
            gui_models.append(model)
        elif isinstance(model, QuantumCircuit):
            quantum_models.append(model)
        elif isinstance(model, NN):
            nn_models.append(model)
        elif isinstance(model, BPMNModel):
            bpmn_models.append(model)
        elif isinstance(model, KnowledgeGraph):
            kg_models.append(model)
        elif isinstance(model, ComponentModel):
            component_models.append(model)
        elif isinstance(model, DeploymentModel):
            deployment_models.append(model)

    # If we have user object models but no user domain model, use the
    # reference one shipped with the editor backend (when available).
    if user_object_models and not user_domain_models and reference:
        user_domain_models.append(reference)

    # ------------------------------------------------------------------ #
    # Pair regular domain models with their object models.                #
    # When there's exactly one of each, pair them together (old behavior).#
    # Otherwise, keep them separate.                                      #
    # ------------------------------------------------------------------ #
    # Build (domain_model, object_model_or_None) pairs
    domain_pairs = []
    if len(domain_models) == 1 and len(object_models) == 1:
        domain_pairs.append((domain_models[0], object_models[0]))
    else:
        for dm in domain_models:
            domain_pairs.append((dm, None))
        # Standalone object models that were not paired
        # (handled below as extra domain_model_to_code calls with no domain model)

    # Similarly pair user domain models with user object models
    user_pairs = []
    standalone_user_object_models = []
    if len(user_domain_models) == 1 and len(user_object_models) <= 1:
        user_pairs.append((user_domain_models[0], user_object_models[0] if user_object_models else None))
    else:
        for udm in user_domain_models:
            user_pairs.append((udm, None))
        # Written after the user domain model(s), whose classes they reference.
        standalone_user_object_models = user_object_models

    # ------------------------------------------------------------------ #
    # Helper: count totals so we know whether to add numeric suffixes     #
    # ------------------------------------------------------------------ #
    n_domain = len(domain_pairs)
    n_user = len(user_pairs)
    n_agent = len(agent_models)
    n_gui = len(gui_models)
    n_quantum = len(quantum_models)
    n_kg = len(kg_models)
    n_sm = len(state_machine_models)
    n_nn = len(nn_models)
    n_bpmn = len(bpmn_models)

    # Variable names collected for the final Project(...) definition
    model_vars = []

    # Diagram titles json_to_buml_project kept for the NN and KG sections; see
    # _section_titles.
    diagram_titles = getattr(project, "_diagram_titles", {}) or {}

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(buml_header())
        temp_dir = tempfile.mkdtemp(prefix=f"besser_{uuid.uuid4().hex}_")

        try:
            # ---------------------------------------------------------- #
            # DOMAIN MODELS (regular, non-user)                          #
            # ---------------------------------------------------------- #
            # Association variables by association id, for the trace to reference (see structural_variables).
            association_vars: Dict[str, str] = {}
            user_association_vars: Dict[str, str] = {}
            names = _DomainNames()
            for idx, (dm, om) in enumerate(domain_pairs, start=1):
                var_name = _suffixed_name("domain_model", idx, n_domain)
                names.add(var_name, dm)
                obj_var_name = _suffixed_name("object_model", idx, n_domain)
                meta_var_name = _suffixed_name("domain_model_metadata", idx, n_domain) if n_domain > 1 else None

                section = ""
                if n_domain > 1:
                    label = _section_label(dm, f"Model {idx}")
                    section = f"# STRUCTURAL MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"domain_model_{idx}.py")

                if om:
                    domain_model_to_code(
                        model=dm,
                        file_path=tmp_path,
                        objectmodel=om,
                        model_var_name=var_name,
                        metadata_var_name=meta_var_name,
                        emit_ids=emit_ids,
                        object_model_var_name=obj_var_name,
                        variables=association_vars,
                    )
                    _write_temp_to_output(tmp_path, f, section_header=section)
                    model_vars.append(var_name)
                    model_vars.append(obj_var_name)
                else:
                    domain_model_to_code(
                        model=dm,
                        file_path=tmp_path,
                        model_var_name=var_name,
                        metadata_var_name=meta_var_name,
                        emit_ids=emit_ids,
                        variables=association_vars,
                    )
                    _write_temp_to_output(tmp_path, f, section_header=section)
                    model_vars.append(var_name)

            # Standalone object models (when not paired 1:1 with domain models).
            # The domain model these objects reference is already written above
            # (in the domain_pairs loop). Since the whole project is concatenated
            # into ONE file, each object-only section can reference the class and
            # enum variables defined earlier, so we emit just the object portion.
            #
            # object_model_to_code writes the single "# OBJECT MODEL ... #" section
            # banner itself (numbered + titled when there is more than one), so we
            # must NOT add a second section header here: a duplicate header makes
            # the project importer split each model into an extra, empty section on
            # round-trip (WME issue #161).
            if not (len(domain_models) == 1 and len(object_models) == 1):
                n_standalone_obj = len(object_models)
                for idx, om in enumerate(object_models, start=1):
                    obj_var_name = _suffixed_name("object_model", idx, n_standalone_obj)

                    header_label = None
                    if n_standalone_obj > 1:
                        label = _section_label(om, f"Object Model {idx}")
                        header_label = f'OBJECT MODEL {idx}: "{label}"'

                    tmp_path = os.path.join(temp_dir, f"object_model_{idx}.py")
                    object_model_to_code(
                        objectmodel=om,
                        file_path=tmp_path,
                        object_model_var_name=obj_var_name,
                        header_label=header_label,
                    )
                    _write_temp_to_output(tmp_path, f, names=names, domain_model_var=names.owner_of(om))
                    model_vars.append(obj_var_name)

            # ---------------------------------------------------------- #
            # USER DOMAIN MODELS                                         #
            # ---------------------------------------------------------- #
            for idx, (udm, uom) in enumerate(user_pairs, start=1):
                var_name = _suffixed_name("user_model", idx, n_user)
                names.add(var_name, udm)
                meta_var = _suffixed_name("user_metadata", idx, n_user)
                obj_var = _suffixed_name("user_object_model", idx, n_user)

                section = ""
                if n_user > 1:
                    label = _section_label(udm, f"User Model {idx}")
                    section = f"# USER MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"user_model_{idx}.py")
                domain_model_to_code(
                    model=udm,
                    file_path=tmp_path,
                    objectmodel=uom,
                    model_var_name=var_name,
                    metadata_var_name=meta_var,
                    object_model_var_name=obj_var,
                    emit_ids=emit_ids,
                    variables=user_association_vars,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)
                if uom:
                    model_vars.append(obj_var)

            # User object models that could not be paired (several UserDiagrams
            # over the one reference model). Like the standalone object models
            # above, object_model_to_code writes the only section header.
            n_standalone_user = len(standalone_user_object_models)
            for idx, uom in enumerate(standalone_user_object_models, start=1):
                obj_var = _suffixed_name("user_object_model", idx, n_standalone_user)

                header_label = None
                if n_standalone_user > 1:
                    label = _section_label(uom, f"User Diagram {idx}")
                    header_label = f'OBJECT MODEL {idx}: "{label}"'

                tmp_path = os.path.join(temp_dir, f"user_object_model_{idx}.py")
                object_model_to_code(
                    objectmodel=uom,
                    file_path=tmp_path,
                    object_model_var_name=obj_var,
                    header_label=header_label,
                )
                _write_temp_to_output(tmp_path, f)
                model_vars.append(obj_var)

            # ---------------------------------------------------------- #
            # AGENT MODELS                                               #
            # ---------------------------------------------------------- #
            for idx, am in enumerate(agent_models, start=1):
                var_name = _suffixed_name("agent", idx, n_agent)

                section = ""
                if n_agent > 1:
                    label = _section_label(am, f"Agent {idx}")
                    section = f"# AGENT MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"agent_model_{idx}.py")
                agent_model_to_code(
                    model=am,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # GUI MODELS                                                 #
            # ---------------------------------------------------------- #
            if gui_models:
                from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code

                # The GUI section reads the variables above, and so does the trace section after it.
                f.flush()
                with open(file_path, encoding="utf-8") as written:
                    reserved_names = assigned_names(written.read())
                gui_references = getattr(project, "_diagram_references", None) or {}
                diagram_ids = getattr(project, "_diagram_ids", None) or {}
                domain_vars = {diagram_ids[id(dm)][1]: _suffixed_name("domain_model", idx, n_domain)
                               for idx, (dm, _) in enumerate(domain_pairs, start=1) if id(dm) in diagram_ids}
                for idx, gm in enumerate(gui_models, start=1):
                    var_name = _suffixed_name("gui_model", idx, n_gui)

                    section = ""
                    if n_gui > 1:
                        label = _section_label(gm, f"GUI {idx}")
                        section = f"# GUI MODEL {idx}: \"{label}\" #\n\n"

                    tmp_path = os.path.join(temp_dir, f"gui_model_{idx}.py")
                    domain_model_var = domain_vars.get((gui_references.get(id(gm)) or {}).get("ClassDiagram"),
                                                       _suffixed_name("domain_model", 1, n_domain))
                    # domain_model=None because we already wrote structural models above
                    gui_model_to_code(
                        model=gm,
                        file_path=tmp_path,
                        domain_model=None,
                        model_var_name=var_name,
                        reserved_names=reserved_names,
                        domain_model_var=domain_model_var,
                    )
                    _write_temp_to_output(tmp_path, f, section_header=section, names=names,
                                          domain_model_var=domain_model_var)
                    model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # QUANTUM MODELS                                             #
            # ---------------------------------------------------------- #
            for idx, qm in enumerate(quantum_models, start=1):
                var_name = _suffixed_name("quantum_model", idx, n_quantum)

                # quantum_model_to_code writes no section header, and the editor's importer finds a
                # circuit by its header: a lone circuit gets one too.
                label = _section_label(qm, f"Quantum {idx}")
                section = f"# QUANTUM MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"quantum_model_{idx}.py")
                quantum_model_to_code(
                    model=qm,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # KNOWLEDGE GRAPH MODELS                                     #
            # ---------------------------------------------------------- #
            kg_titles = _section_titles(kg_models, diagram_titles)
            for idx, (kgm, title) in enumerate(zip(kg_models, kg_titles), start=1):
                var_name = _suffixed_name("kg_model", idx, n_kg)

                # kg_model_to_code writes the only section header, and it
                # carries the title, which project_to_json reads back as the
                # diagram's title (the NN block below does the same).
                tmp_path = os.path.join(temp_dir, f"kg_model_{idx}.py")
                kg_model_to_code(
                    model=kgm,
                    file_path=tmp_path,
                    model_var_name=var_name,
                    title=title,
                )
                _write_temp_to_output(tmp_path, f)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # STATE MACHINE MODELS                                       #
            # ---------------------------------------------------------- #
            for idx, smm in enumerate(state_machine_models, start=1):
                var_name = _suffixed_name("sm", idx, n_sm)

                section = ""
                if n_sm > 1:
                    label = _section_label(smm, f"State Machine {idx}")
                    section = f"# STATE MACHINE MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"state_machine_{idx}.py")
                state_machine_to_code(
                    model=smm,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # NN MODELS                                                  #
            # ---------------------------------------------------------- #
            nn_titles = _section_titles(nn_models, diagram_titles)
            for idx, (nm, title) in enumerate(zip(nn_models, nn_titles), start=1):
                # Use the static "nn_model" prefix (suffixed when multiple)
                # so the resulting Python identifier in `models=[...]` matches
                # SECTION_CONFIG['nn_model'] in the importer. Previously we
                # used `_name_to_var(nm.name)` which produced names like
                # `neural_netwo_rk`, which the importer didn't recognise,
                # silently dropping the diagram on round-trip.
                var_name = _suffixed_name("nn_model", idx, n_nn)

                # Header is written exclusively by nn_model_to_code, carrying
                # the title, so there is one banner per section.

                tmp_path = os.path.join(temp_dir, f"nn_model_{idx}.py")
                # Thread the suffixed var_name through so the NN builder
                # writes ``my_nn_1 = NN(...)`` instead of ``my_nn = NN(...)``.
                # Previously the Project(...) line referenced ``my_nn_1`` but
                # the actual binding was ``my_nn`` → NameError on exec() when
                # a project held more than one NN.
                nn_model_to_code(model=nm, file_path=tmp_path, model_var_name=var_name, title=title)
                _write_temp_to_output(tmp_path, f)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # BPMN MODELS                                                #
            # ---------------------------------------------------------- #
            for idx, bpmn in enumerate(bpmn_models, start=1):
                # Variable prefix matches SECTION_CONFIG['bpmn_model'] in the importer
                # so the round-trip pairs cleanly.
                var_name = _suffixed_name("bpmn_model", idx, n_bpmn)

                # For n_bpmn == 1, the builder emits its own `# BPMN MODEL #` banner —
                # matching state_machine's pattern. For n_bpmn > 1 a labeled header
                # disambiguates between sections (titles still get lost on round-trip
                # because of the same banner-vs-labeled-header collision the state-
                # machine path has — see project_builder.py NN block for the proper
                # fix; not reproduced here to keep `04-` scope tight).
                section = ""
                if n_bpmn > 1:
                    label = _section_label(bpmn, f"BPMN {idx}")
                    section = f"# BPMN MODEL {idx}: \"{label}\" #\n\n"

                tmp_path = os.path.join(temp_dir, f"bpmn_model_{idx}.py")
                bpmn_model_to_code(
                    model=bpmn,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # COMPONENT MODELS                                           #
            # ---------------------------------------------------------- #
            n_comp = len(component_models)
            for idx, cm in enumerate(component_models, start=1):
                var_name = _suffixed_name("component_model", idx, n_comp)

                section = ""
                if n_comp > 1:
                    label = _section_label(cm, f"Component {idx}")
                    section = f'# COMPONENT MODEL {idx}: "{label}" #\n\n'

                tmp_path = os.path.join(temp_dir, f"component_model_{idx}.py")
                component_model_to_code(
                    model=cm,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # ---------------------------------------------------------- #
            # DEPLOYMENT MODELS                                          #
            # ---------------------------------------------------------- #
            n_dep = len(deployment_models)
            for idx, dm in enumerate(deployment_models, start=1):
                var_name = _suffixed_name("deployment_model", idx, n_dep)

                section = ""
                if n_dep > 1:
                    label = _section_label(dm, f"Deployment {idx}")
                    section = f'# DEPLOYMENT MODEL {idx}: "{label}" #\n\n'

                tmp_path = os.path.join(temp_dir, f"deployment_model_{idx}.py")
                deployment_model_to_code(
                    model=dm,
                    file_path=tmp_path,
                    model_var_name=var_name,
                )
                _write_temp_to_output(tmp_path, f, section_header=section)
                model_vars.append(var_name)

            # Legacy: if a raw code string was passed, include it as-is
            if sm != "" and not state_machine_models:
                f.write(sm)
                model_vars.append("sm")
                f.write("\n\n")

            if trace is not None:
                # The trace references the elements the structural sections above define.
                references = structural_variables(
                    [(dm, _suffixed_name("domain_model", idx, n_domain)) for idx, (dm, _) in enumerate(domain_pairs, start=1)],
                    other_models=[udm for udm, _ in user_pairs],
                    association_variables=association_vars,
                    other_association_variables=user_association_vars.values(),
                )
                tmp_path = os.path.join(temp_dir, "trace_model.py")
                trace_model_to_code(trace, tmp_path, references=references)
                _write_temp_to_output(tmp_path, f)

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        # -------------------------------------------------------------- #
        # PROJECT DEFINITION                                             #
        # -------------------------------------------------------------- #
        f.write("######################\n")
        f.write("# PROJECT DEFINITION #\n")
        f.write("######################\n\n")
        f.write("from besser.BUML.metamodel.project import Project\n")
        f.write("from besser.BUML.metamodel.structural.structural import Metadata\n\n")
        id_lines = _editor_id_lines(project)
        display_name = getattr(project, "_display_name", None)
        if display_name:
            id_lines.insert(0, f"# project-name {json.dumps(display_name)}")
        if id_lines:
            f.write("# Web editor ids, read back on import\n")
            f.write("\n".join(id_lines) + "\n\n")

        # Write metadata and project
        # ``Project(name, models)`` has no metadata, and a Metadata no description, unless given one.
        description = (project.metadata.description if project.metadata else None) or ""
        f.write(f'metadata = Metadata(description="{_escape_python_string(description)}")\n')
        f.write("project = Project(\n")
        f.write(f'    name="{_escape_python_string(project.name)}",\n')
        f.write(f'    models=[{", ".join(model_vars)}],\n')
        f.write(f'    owner="{_escape_python_string(project.owner)}",\n')
        f.write("    metadata=metadata\n")
        f.write(")\n")

    logger.info("Project saved to %s", file_path)
