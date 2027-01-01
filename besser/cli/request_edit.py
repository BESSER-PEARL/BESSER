"""``besser model`` operations for what people ask of almost every business app: a list as a CSV file or as a grouped
summary, a button that moves a record to its next state, and a page for one record with what belongs to it.

Each writes ordinary elements of the model (methods, buttons, a screen), so ``rename``, ``remove``, the editor and the
generators treat them as any other.
"""

from __future__ import annotations

import ast
import keyword
import re
from typing import Any, Callable, Sequence

from besser.BUML.metamodel.gui import Button, ButtonActionType, Screen, Table
from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Enumeration, Method, Property
from besser.cli.model_edit import (
    _CONDITION, EditError, Edited, ModelEditor, _arguments, _attribute_named, _bound_class, _classes,
    _content_code, _content_of, _contents, _end_variable, _field_variables, _filter_expression, _first_menu,
    _followed_by, _has_screen, _label, _navigation_menus, _new_screen, _next_order, _opens_record, _q, _screen_code, _screens, _snake,
    _type_name,
)
from besser.generators.structural_utils import heading_attribute, is_many_valued
from besser.utilities import sort_by_timestamp

_ROUTE = re.compile(r"(/[\w-]+)+/?")
_BUTTON_CLASSES = ("mr-3", "mb-4", "px-4", "py-2", "rounded-lg", "border-0", "bg-blue-700", "text-white", "text-sm",
                   "font-medium")
#: The docstring of an action with a button, by which a page that is added later knows that it has to show one.
_HAS_BUTTON = "Shown as a button."


def add_export(editor: ModelEditor, class_name: str, columns: Sequence[str] = (), route: str | None = None) -> Edited:
    from besser.generators.backend.list_queries import is_hidden, to_one_ends  # noqa: PLC0415 - starts faster without it

    cls = editor.find_type(class_name, Class)
    attributes = [attribute for attribute in sort_by_timestamp(cls.all_attributes())
                  if not is_hidden(attribute) and not keyword.iskeyword(attribute.name)]
    keyed = isinstance(cls, AssociationClass) or any(attribute.is_id for attribute in attributes)
    paths = {} if keyed else {"id": "id"}
    paths |= {attribute.name: attribute.name for attribute in attributes}
    for end in to_one_ends(cls):
        heading = heading_attribute(sort_by_timestamp(end.type.all_attributes()))
        if heading is not None and not is_hidden(heading) and not keyword.iskeyword(heading.name):
            paths.setdefault(end.name, f"{end.name}.{heading.name}")
    if columns:
        paths = {}
        for column in columns:
            label, _, path = column.rpartition("=")
            paths[label.strip() or (column.partition(".")[0] if column.endswith(".name") else column)] = path.strip()
    address, name = _declare(editor, cls, "csv", paths, route)
    return _declared(editor, cls, name, f"added GET {address}: every {class_name} as CSV ({', '.join(paths)}), with the "
                                        f"filters of its lists")


def add_summary(editor: ModelEditor, class_name: str, by: str, of: str | None = None, route: str | None = None) -> Edited:
    from besser.generators.backend.list_queries import column_at  # noqa: PLC0415 - starts faster without it

    cls = editor.find_type(class_name, Class)
    paths = {by.partition(".")[0]: by} | ({of: of} if of else {})
    if of == by:
        raise EditError(f"--by and --of are both {by}: group by one attribute and sum another")
    address, name = _declare(editor, cls, "summary", paths, route)
    keys = ", ".join([by.partition(".")[0], "count", *(["sum", "average"] if of else []), "share"])
    column = column_at(cls, by, by)  # a chart groups by an attribute, not by an id or by what an association class links
    chart = (f"; on a page: besser model add-chart SCREEN TITLE {f'sum:{class_name}.{of}' if of else f'count:{class_name}'} "
             f"--by {by} --kind pie") if column.attribute and column.end in (None, *cls.all_association_ends()) else ""
    return _declared(editor, cls, name, f"added GET {address}: a JSON array, each {{{keys}}}, with the filters of its "
                                        f"lists{chart}")


def _declare(editor: ModelEditor, cls: Class, kind: str, paths: dict[str, str], route: str | None) -> tuple[str, str]:
    """Add the method that declares an address of the list of ``cls``; returns the address and the method's name."""
    from besser.generators.backend.list_queries import (  # noqa: PLC0415 - starts faster without it
        column_at, is_hidden, query_code, summary_problem, to_one_ends,
    )

    columns = []
    for label, path in paths.items():
        column = column_at(cls, label, path)
        if column is None or any(map(keyword.iskeyword, path.split("."))):
            known = ", ".join([*sorted(a.name for a in cls.all_attributes()),
                               *(f"{end.name}.ATTRIBUTE" for end in to_one_ends(cls))])
            raise EditError(f"'{path}' is no value of a {cls.name}: write one of its attributes, or end.attribute of "
                            f"the one record it is linked to ({known})")
        if column.attribute is not None and is_hidden(column.attribute):
            raise EditError(f"{path} is a stored secret: no address answers it")
        columns.append(column)
    problem = summary_problem(columns) if kind == "summary" else None
    if problem:
        raise EditError(problem)
    own = f"/{cls.name.lower()}/"
    name = "export" if kind == "csv" else "summary"
    taken = {method.name for method in cls.methods}
    if route is None and kind == "summary" and name in taken:
        name = f"summary_by_{columns[0].label}"
    address = f"{name}/"
    if route is not None:
        if not _ROUTE.fullmatch(route):
            raise EditError(f"'{route}' is not an address: write /name or /group/name (letters, digits, - and _)")
        address = f"{route.rstrip('/')}/"
        address = address.removeprefix(own) or address
        name = re.sub(r"\W+", "_", address.strip("/")).lower()
    if name in taken:
        raise EditError(f"{cls.name} has a method '{name}' already: besser model remove {cls.name}.{name} first, or "
                        "give another --route")
    shown = address if address.startswith("/") else own + address
    _refuse_taken_address(editor.model, cls, shown)
    _method(editor, cls, name, query_code(name, address, kind, paths))
    return shown, name


def _refuse_taken_address(model: DomainModel, cls: Class, address: str) -> None:
    """Refuse an address that another route of the backend answers. One with an id of ``cls`` comes after it."""
    from besser.generators.backend.api_contract import build_api_contract  # noqa: PLC0415 - starts faster without it

    for route in build_api_contract(model, accounts=True)["routes"]:
        pattern = "/".join("[^/]+" if part.startswith("{") else re.escape(part) for part in route["path"].strip("/").split("/"))
        if route["method"] == "GET" and (route["entity"] != cls.name or "{" not in route["path"]) \
                and re.fullmatch(pattern, address.strip("/"), re.IGNORECASE):
            raise EditError(f"GET {route['path']} answers {address} already: give another --route")


def _method(editor: ModelEditor, cls: Class, name: str, code: str) -> str:
    return editor.add(cls, "methods", f"{editor._structural('Method')}(name={_q(name)}, code={_q(code)})",
                      lambda: editor.free_name(f"{editor.var_of(cls) or _snake(cls.name)}_{name}"), need_var=True,
                      separate=False)


def _declared(editor: ModelEditor, cls: Class, name: str, summary: str) -> Edited:
    class_name = cls.name

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        return None if found and name in {method.name for method in found.methods} else f"{class_name} has no method {name}"

    return Edited(editor.finish(), summary, check, editor.warnings)


def _table_of(editor: ModelEditor, cls: Class) -> tuple[Screen, Table] | None:
    """The list of ``cls`` and its page, not the page of one record: the first that shows every record, else the first."""
    lists = [(screen, element) for gui in editor.gui_models() for screen in _screens(gui) if screen.record_class is None
             for element in _contents(screen) if isinstance(element, Table) and _bound_class(element) is cls]
    return min(lists, key=lambda found: bool(found[1].data_binding.filter_expression), default=None)


def _add_button(editor: ModelEditor, screen: Screen, label: str, base: str, method_var: str, table: Table | None = None,
                on_record: bool = False) -> str:
    """Put a button that runs the method on ``screen``, on the row chosen in ``table`` or on the record of the page;
    returns that, for the summary."""
    content = _content_of(screen)
    editor.add(content, "view_elements", *_button(editor, label, base, method_var, _next_order(content), table, on_record),
               need_var=True, separate=False)
    return f"; button '{label}' on screen {screen.name}"


def _shown_actions(cls: Class) -> list[Method]:
    """The actions of ``cls`` that are to have a button."""
    def is_shown(method: Method) -> bool:
        try:
            function, = ast.parse(method.code or "").body
            return ast.get_docstring(function) == _HAS_BUTTON
        except (SyntaxError, ValueError, TypeError):
            return False  # written by hand
    return [method for method in sort_by_timestamp(cls.methods) if is_shown(method)]


def with_action_buttons(editor: ModelEditor, edited: Edited, cls: Class, filtered: bool) -> Edited:
    """``edited``, which added a page with the list of ``cls``, of all records unless ``filtered``: when it is the first,
    or the first of all records, with the buttons of the actions that were there before it. One that cannot be added is
    a warning."""
    listed = _table_of(editor, cls)
    if listed is not None and (filtered or not listed[1].data_binding.filter_expression):
        return edited
    for method in _shown_actions(cls):
        try:
            edited = _followed_by(editor, edited, _add_list_button, cls.name, method.name)
        except EditError as exc:
            edited.warnings.append(f"the page of {cls.name} has no button for {method.name}: {exc}")
    return edited


def _add_list_button(editor: ModelEditor, class_name: str, name: str) -> Edited:
    cls = editor.find_type(class_name, Class)
    method = next(method for method in cls.methods if method.name == name)
    screen, table = _table_of(editor, cls)
    said = _add_button(editor, screen, _label(name), f"{_snake(class_name)}_{name}_button", _variable_of(editor, method), table)
    return Edited(editor.finish(), said.removeprefix("; "), lambda model: None, editor.warnings)


def _variable_of(editor: ModelEditor, method: Method) -> str:
    var = editor.var_of(method)
    if var is None:
        raise EditError(f"give the method {method.name} a variable in {editor.path.name}")
    return var


def _button(editor: ModelEditor, label: str, base: str, method_var: str, order: int, table: Table | None = None,
            on_record: bool = False) -> tuple[str, Callable[[], str]]:
    """The code of such a button, and its variable."""
    var = editor.free_name(base)
    arguments = [
        f"name={_q(var)}", f"component_id={_q(var)}", f"description={_q(label)}", f"label={_q(label)}",
        f"buttonType={editor._gui('ButtonType')}.CustomizableButton",
        f"actionType={editor._gui('ButtonActionType')}.RunMethod", f"method_btn={method_var}",
        *([f"instance_source={editor.var_of(table) or _q(table.component_id or table.name)}"] if table is not None else []),
        *(["is_instance_method=True"] if table is not None or on_record else []),
        _classes(_BUTTON_CLASSES), f"display_order={order}"]
    return f"{editor._gui('Button')}(\n{_arguments('    ', arguments)}\n)", lambda: var


def add_action(editor: ModelEditor, class_name: str, name: str, changes: Sequence[str], when: str | None = None,
               no_button: bool = False) -> Edited:
    cls = editor.find_type(class_name, Class)
    if isinstance(cls, AssociationClass):
        raise EditError(f"{class_name} is an association class: its records are addressed by the two they link, and an "
                        "action needs one id. Make it a class with an association to each of the two")
    if not re.fullmatch(r"[^\W\d]\w*", name) or keyword.iskeyword(name):
        raise EditError(f"'{name}' is not a name: write one word, such as confirm or mark_paid")
    if name in {member.name for member in (*cls.methods, *cls.all_attributes(), *cls.all_association_ends())}:
        raise EditError(f"{class_name} has a member '{name}' already")
    lines = []
    for condition in (_filter_expression(cls, when) or "").split(" and ") if when else ():
        match = _CONDITION.match(condition)
        attribute, operator = _attribute_named(cls, match["field"]), match["op"]
        text, now = match["value"].strip("'"), f"self.{attribute.name}"
        if _type_name(attribute.type) == "datetime" and re.fullmatch(r"today|\d{4}-\d\d-\d\d", text):
            value, left = _value(editor, attribute, text, "date"), f"{now}.date()"  # the whole day, as the pages read it
        else:
            value, left = _value(editor, attribute, text), now
        unset = f"{now} is None or " if left != now else ""
        refused = {"==": f"{unset}{left} != {value}",
                   "!=": f"{now} is not None and {left} == {value}" if unset else f"{left} == {value}"}.get(
            operator, f"{now} is None or not {left} {operator} {value}")
        if isinstance(attribute.type, Enumeration):
            now += f".name if {now} else None"
        lines += [f"if {refused}:",
                  f"    raise ValueError(f\"{_label(name)} is not possible: {_label(attribute.name).lower()} is {{{now}}}\")"]
    done = []
    for change in changes:
        field, equals, text = change.partition("=")
        attribute = _attribute_named(cls, field.strip())
        if not equals or keyword.iskeyword(attribute.name):
            raise EditError(f"'{change}' is no change: write attribute=value (status=PAID, paid_on=today)")
        if attribute.is_derived or attribute.is_id or is_many_valued(attribute):
            raise EditError(f"{class_name}.{attribute.name} cannot be set: it is computed, the key of the record or a "
                            "list of values")
        value = _value(editor, attribute, text.strip())
        lines.append(f"self.{attribute.name} = {value}")
        done.append(f"{attribute.name} to {text.strip() or 'nothing'}")
    shown = "" if no_button else f'    """{_HAS_BUTTON}"""\n'
    code = f"def {name}(self):\n{shown}" + "".join(f"    {line}\n" for line in lines)
    var = _method(editor, cls, name, code)
    said, listed = "", None if no_button else _table_of(editor, cls)
    if listed is not None:
        said = _add_button(editor, listed[0], _label(name), f"{_snake(class_name)}_{name}_button", var, listed[1])
    elif not no_button:
        said = f"; no page lists {class_name} yet: add-screen {class_name} brings the button"
        if cls.all_specializations():
            said += ", the page of a subclass has none"
    record_page = None if no_button else _record_page(editor, cls)
    if record_page is not None:
        said += _add_button(editor, record_page, _label(name), f"{_snake(class_name)}_{name}_here", var, on_record=True)
    condition = f", only when {_filter_expression(cls, when)} (400 otherwise)" if when else ""
    key = class_name.lower()
    return _declared(editor, cls, name, f"added {class_name}.{name}(): sets {', '.join(done)}{condition}; "
                                        f"POST /{key}/{{{key}_id}}/methods/{name}/{said}")


def _value(editor: ModelEditor, attribute: Property, text: str, type_name: str | None = None) -> str:
    """The Python code of a value an action writes or compares with, checked against the attribute's type (or ``type_name``)."""
    type_name = type_name or _type_name(attribute.type)
    if text in ("", "None", "null"):
        if not attribute.is_optional:
            raise EditError(f"{attribute.owner.name}.{attribute.name} cannot be empty: it is not optional")
        return "None"
    if isinstance(attribute.type, Enumeration):
        literal = re.sub(rf"^{re.escape(type_name)}(\.|::)", "", text)
        editor.default_code(type_name, literal)
        return f"{type_name}.{literal}"
    if type_name in ("date", "datetime") and text in ("today", "now"):
        return "date.today()" if type_name == "date" else "datetime.now()"
    if type_name not in ("str", "int", "float", "bool", "date", "datetime"):
        raise EditError(f"{attribute.owner.name}.{attribute.name} is {type_name}: an action sets a text, a number, true or "
                        "false, a date, a datetime or a literal of an enumeration")
    code = editor.default_code(type_name, text)
    return f"{type_name}.fromisoformat({code})" if type_name in ("date", "datetime") else code


def _record_page(editor: ModelEditor, cls: Class) -> Screen | None:
    return next((screen for gui in editor.gui_models() for screen in _screens(gui) if screen.record_class is cls), None)


def add_record_page(editor: ModelEditor, class_name: str, title: str | None = None, route: str | None = None) -> Edited:
    cls = editor.find_type(class_name, Class)
    there = _record_page(editor, cls)
    if there is not None:
        raise EditError(f"screen {there.name} ({there.route_path}) is the page of one {class_name} already")
    tables = [table for table in editor.tables_of(cls) if editor.var_of(table)]
    if not tables:
        raise EditError(f"no table of {class_name} opens the page of a record: add its screen first (besser model "
                        f"add-screen {class_name})")
    menu = _first_menu(editor)
    if menu is not None:
        return _followed_by(editor, menu, add_record_page, class_name, title, route)
    title = title or class_name
    _, screens, screen_name, route, literal = _new_screen(editor, title, route, retitle=True)
    anchor = editor.src.top_statement(literal)
    base = f"{_snake(class_name)}_record"
    related = [(end, _shown_class(editor, end)) for end in sort_by_timestamp(cls.all_association_ends())
               if end.multiplicity.max > 1 and end.is_navigable]
    columns = {end: _columns(shown, end) for end, shown in related}
    fields = _field_variables(editor, [attribute for found in columns.values() for _, attribute in found])
    ends = {end: _end_variable(editor, end)[0]
            for end in dict.fromkeys([*(end for end, _ in related),
                                      *(path for found in columns.values() for path, _ in found if path)])}
    details = editor.free_name(f"{base}_details")
    class_code = editor.type_code(cls.name, (Class,))
    code = f"{details} = {editor._gui('RecordDetails')}(\n" + _arguments("    ", [
        f"name={_q(details)}", f"component_id={_q(details)}", f"description={_q(title)}",
        f"data_binding={editor._gui('DataBinding')}(domain_concept={class_code})", _classes(["mb-4"]), "display_order=1"]) + "\n)\n"
    elements = [details]
    links = {shown.name for end, shown in related if shown is not end.type}  # a row of these names one record: Student
    # What can be done with a record in its list can be done on its page.
    buttons = {element.method_btn: element.label for screen in screens for element in _contents(screen)
               if isinstance(element, Button) and element.actionType is ButtonActionType.RunMethod
               and element.is_instance_method and element.method_btn in cls.methods and editor.var_of(element.method_btn)}
    if _table_of(editor, cls) is None:  # a table on the page of another record opens this one
        buttons = {method: _label(method.name) for method in _shown_actions(cls)} | buttons
    for order, (method, label) in enumerate(buttons.items(), 2):
        button_code, var = _button(editor, label, f"{_snake(class_name)}_{method.name}_here",
                                   _variable_of(editor, method), order, on_record=True)
        code += f"{var()} = {button_code}\n"
        elements.append(var())
    for end, shown in related:
        table = editor.free_name(f"{base}_{end.name}")
        listed = "".join(
            f"        {editor._gui('LookupColumn')}(label={_q(_label(path.type.name if shown.name in links else path.name))}, "
            f"path={ends[path]}, "
            f"field={fields[id(attribute)]}),\n" if path else
            f"        {editor._gui('FieldColumn')}(label={_q(_label(attribute.name))}, field={fields[id(attribute)]}),\n"
            for path, attribute in columns[end])
        code += (f"{table} = {editor._gui('Table')}(\n    name={_q(table)}, component_id={_q(table)}, "
                 f"title={_q(_label(end.name))},\n    action_buttons=True, show_pagination=True, "
                 f"columns=[\n{listed}    ],\n)\n{table}.data_binding = {editor._gui('DataBinding')}("
                 f"domain_concept={editor.type_code(shown.name, (Class,))}, context_end={ends[end]})\n")
        code += _opens_record(editor, screens, table, shown, anchor)
        elements.append(table)
    content, screen_var = editor.free_name(f"{base}_page"), editor.free_name(f"{base}_screen")
    menus = [alike[0][1] for alike in _navigation_menus(editor, screens)]
    code += _content_code(editor, content, title, elements)
    code += _screen_code(editor, screen_var, screen_name, title, route, False, [*menus, content])
    code += f"{screen_var}.record_class = {class_code}\n"
    code += "".join(f"{editor.var_of(table)}.row_screen = {screen_var}\n" for table in tables if table.row_screen is None)
    editor.src.insert_before(anchor, code, separate=True)
    editor.add_to_literal(literal, screen_var)
    lists = ", ".join(f"{end.name} ({shown.name})" for end, shown in related)
    summary = (f"added screen {screen_name} at {route}/ID: one {class_name}{f' with its {lists}' if lists else ''}; a click "
               f"on a row of {', '.join(table.name for table in tables)} opens it")
    return Edited(editor.finish(), summary, lambda model: None, editor.warnings, gui_check=_has_screen(screen_name))


def _shown_class(editor: ModelEditor, end: Property) -> Class:
    """The class whose records the page of one record lists for ``end``: the links, when they have a class."""
    return next((link for link in editor.model.get_classes() if isinstance(link, AssociationClass)
                 and link.association is editor.association_of(end)), end.type)


def _columns(shown: Class, context: Property) -> list[tuple[Property | None, Property]]:
    """The columns of the table that lists ``shown`` for the end ``context``: the one record each leads to, but not the
    one whose page it is on, and its attributes."""
    from besser.generators.backend.list_queries import is_hidden  # noqa: PLC0415 - starts faster without it

    if isinstance(shown, AssociationClass) and context in shown.association.ends:
        linked = [context]
    else:
        linked = [end for end in sort_by_timestamp(shown.all_association_ends()) if end.multiplicity.max == 1
                  and end.is_navigable and end is not context.opposite_end()]
    found: list[tuple[Any, Any]] = [(end, heading_attribute(sort_by_timestamp(end.type.all_attributes()))) for end in linked]
    own = [(None, attribute) for attribute in sort_by_timestamp(shown.all_attributes()) if not is_hidden(attribute)]
    links = [(end, attribute) for end, attribute in found if attribute is not None]
    return [*links, *own] if isinstance(shown, AssociationClass) else [*own, *links]


# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
REQUEST_OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {
    "add-export": ("add an address that answers a list as CSV: CLASS [COLUMN...] [--route /PATH]", add_export),
    "add-summary": ("add an address that answers count, sum, average and share per group: CLASS --by ATTRIBUTE "
                    "[--of ATTRIBUTE] [--route /PATH]", add_summary),
    "add-action": ("add a button that changes a record, such as its status: CLASS NAME ATTRIBUTE=VALUE... "
                   "[--when CONDITION] [--no-button]", add_action),
    "add-record-page": ("add the page of one record, with its related lists: CLASS [--title TITLE] [--route /PATH]",
                        add_record_page),
}
