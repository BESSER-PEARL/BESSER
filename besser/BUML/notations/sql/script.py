"""What a SQL script says about its tables, read with sqlglot and never executed.

``read_script`` gives the tables with their columns, keys and checks as the script leaves them after its last
statement: a dump declares its keys and defaults with ``ALTER TABLE``, ``CREATE UNIQUE INDEX`` and ``COMMENT ON``.
sqlglot turns every SQL dialect into one syntax tree, so nothing here depends on the database, except the choice of
the dialect, which the script does not name, and the few statements sqlglot keeps as text.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import Token, TokenType

from besser.BUML.notations.left_out import LeftOut

#: The dialects a script is tried in, by their names in sqlglot. The first that reads it best is taken: SQLite is the
#: last, because it takes any word as a type and most ways to quote a name.
_DIALECTS = {"postgres": "PostgreSQL", "mysql": "MySQL", "tsql": "SQL Server", "oracle": "Oracle", "sqlite": "SQLite"}
#: The statements the dialects are compared on; reading a large dump five times takes long.
_COMPARED_STATEMENTS = 60
#: How many words are taken off the end of a part that cannot be read, to read what is before them.
_MAX_TRIES = 40
#: The comment that starts a direction of a migration file of goose (``-- +goose Down``), sql-migrate
#: (``-- +migrate Down``) or dbmate (``-- migrate:down``).
_DIRECTION = re.compile(r"\s*--\s*(?:\+(?:goose|migrate)\s+|migrate:)(up|down)\b", re.IGNORECASE)
#: A call of SQL Server's procedure that renames. The text is matched: after EXEC some dialects keep it as one word.
_SP_RENAME = re.compile(r"(?:exec(?:ute)?\s+)?(?:\[?\w*\]?\.)*\[?sp_rename\b", re.IGNORECASE)
#: What BESSER's SQL generator writes beside the type of an attribute with several values, which is a text with a JSON
#: list: the type of a value, and the literals of an enumeration.
_SEVERAL = re.compile(r"\s*several values of (\w+)(?:: (.+?))?\s*")
_BRACKETS = {TokenType.R_PAREN: 1, TokenType.L_PAREN: -1}
#: Far more tables than a diagram can show.
MAX_TABLES = 500

#: The message for a condition of the script the model does not hold.
CHECKS = "Conditions the model has no place for were left out"
_ROUTINES = "The database's functions, procedures and triggers were left out"

# Statements about data, sessions and permissions: a class diagram has nothing of them, and nobody misses it there.
_KINDS_NAMED = {"VIEW": "The database's views were left out", "FUNCTION": _ROUTINES, "PROCEDURE": _ROUTINES,
                "TRIGGER": _ROUTINES}


class SQLImportError(ValueError):
    """The text is not a SQL script a class diagram can be read from; the message says why."""


@dataclass(eq=False)
class Column:
    name: str
    type: exp.Expression | None  # None: SQLite takes a column without a type
    required: bool = False
    default: exp.Expression | None = None
    #: The database numbers it: SERIAL, IDENTITY, AUTO_INCREMENT.
    numbered: bool = False
    #: It is computed from other columns.
    computed: bool = False
    #: The type of the values it has a list of, and the literals of an enumeration (see ``_SEVERAL``).
    several: tuple[str, list[str]] | None = None
    comment: str = ""


@dataclass(eq=False)
class ForeignKey:
    columns: list[str]
    target: exp.Table
    target_columns: list[str]
    #: ``ON DELETE CASCADE``.
    cascades: bool = False


@dataclass(eq=False)
class Table:
    """A table; its columns, and the column names in its keys, are in lower case (see ``key_of``)."""

    schema: str
    name: str
    columns: dict[str, Column] = field(default_factory=dict)
    primary: list[str] = field(default_factory=list)
    uniques: list[list[str]] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    checks: list[exp.Expression] = field(default_factory=list)
    #: The tables it ``INHERITS`` from (PostgreSQL).
    parents: list[exp.Table] = field(default_factory=list)
    comment: str = ""


@dataclass
class Script:
    dialect: str
    tables: list[Table] = field(default_factory=list)
    #: The values of each enumeration type, by its name in lower case.
    enumerations: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    left_out: LeftOut = field(default_factory=LeftOut)
    #: The tables a later statement drops.
    dropped: list[Table] = field(default_factory=list)

    def find(self, reference: exp.Table, near: str = "") -> Table | None:
        """The table a statement names; ``near`` is the schema a name without one is looked up in first."""
        named = [table for table in self.tables if key_of(table.name) == key_of(reference.name)]
        schema = reference.db or near
        return next((table for table in named if key_of(table.schema) == key_of(schema)),
                    named[0] if len(named) == 1 else None)


def _only_leaves_out_empty(condition: exp.Expression, columns: list[str]) -> bool:
    """Whether the condition of an index says only that its ``columns`` have a value. The index is then a ``UNIQUE``,
    which takes any number of empty values too; SQL Server's takes one, so a script for it has such an index instead."""
    condition = condition.unnest()
    if isinstance(condition, exp.And):
        return all(_only_leaves_out_empty(part, columns) for part in (condition.this, condition.expression))
    is_not = isinstance(condition, exp.Not)
    test = condition.this.unnest() if is_not else condition
    return (isinstance(test, exp.Is) and is_not != bool(test.args.get("negate"))  # PostgreSQL's IS NOT is one node
            and isinstance(test.expression, exp.Null) and isinstance(test.this, exp.Column)
            and key_of(test.this.name) in columns)


def key_of(name: str) -> str:
    """The name as SQL compares it: databases differ in which case they fold to, none tells apart by it."""
    return name.casefold()


def read_script(text: str) -> Script:
    """Read a script in the dialect that fits it best.

    Raises:
        SQLImportError: No statement of it creates a table, or it creates too many.
    """
    text, routines = _without_client_commands(text)
    best: tuple[float, str, list[_Statement]] = (float("inf"), "", [])
    problem = ""
    with _quiet_parser():
        for dialect in _DIALECTS:
            try:
                statements = list(_statements(text, dialect))
            except SqlglotError as exc:
                problem = problem or str(exc).split("\n", maxsplit=1)[0]
                continue
            misfit = _misfit(statements, dialect)
            if misfit < best[0]:  # only the best is kept: the words of a large script take hundreds of megabytes
                best = (misfit, dialect, statements)
        misfit, dialect, statements = best
        if misfit == float("inf"):
            raise SQLImportError(f"The text cannot be read as SQL: {problem}")
        script = Script(dialect)
        for line in routines:
            script.left_out.add(_ROUTINES, f"line {line}")
        for statement in statements:
            _Reader(script, statement).read()
    if not script.tables and script.dropped:  # the way back of a migration, with nothing that marks it
        latest = {(key_of(table.schema), key_of(table.name)): table for table in script.dropped}
        script.tables = list(latest.values())
        for table in script.tables:
            script.left_out.add("The script drops every table it creates, so they were kept", table.name)
    for table in script.dropped:
        if script.find(exp.table_(table.name, db=table.schema or None)) is None:
            script.left_out.add("Tables the script drops again were left out", table.name)
    if not script.tables:
        unread = "; ".join(script.left_out.messages())
        raise SQLImportError("No table was found: the script needs CREATE TABLE statements."
                             + (f" {unread}" if unread else ""))
    return script


def _without_client_commands(text: str) -> tuple[str, list[int]]:
    """The script without the lines that are for the program that runs it, not for the database, and the lines where
    a group of triggers and procedures was taken out.

    Line numbers stay. The part of a migration file that undoes it (``-- +goose Down``, ``-- migrate:down``) is not
    read. The other lines taken out are the commands of psql (``\\connect``, and the rows after
    ``COPY ... FROM stdin;``), ``GO`` of SQL Server's tools, and the statements between ``DELIMITER //`` and
    ``DELIMITER ;`` of MySQL's, which are the bodies of triggers and procedures.
    """
    lines: list[str] = []
    routines: list[int] = []
    in_rows = in_routines = is_named = undoes = False
    for number, line in enumerate(text.removeprefix("\ufeff").splitlines(), start=1):
        words = line.split()
        first = words[0].upper() if words else ""
        if in_rows:
            in_rows = line.strip() != "\\."
            line = ""
        elif direction := _DIRECTION.match(line):
            undoes = direction[1].lower() == "down"
        elif undoes:
            line = ""
        elif first == "DELIMITER":
            in_routines, is_named = words[1:] != [";"], False
            line = ""
        elif in_routines:
            if first == "CREATE" and not is_named:
                routines.append(number)
                is_named = True
            line = ""
        elif line.startswith("\\"):
            line = ""
        elif first in ("GO", "/") and len(words) == 1:
            line = ";"
        elif first == "COPY" and words[-1].lower() == "stdin;":
            in_rows = True
            line = ""
        lines.append(line)
    return "\n".join(lines), routines


@dataclass
class _Statement:
    text: str
    tokens: list[Token]
    dialect: str

    @property
    def line(self) -> int:
        return self.tokens[0].line

    def words(self, count: int) -> list[str]:
        return [token.text.upper() for token in self.tokens[:count]]

    @property
    def is_about_a_table(self) -> bool:
        words = self.words(6)
        return words[0] in ("CREATE", "ALTER") and "TABLE" in words

    @property
    def declared_type(self) -> str | None:
        """The type a ``CREATE TYPE ... AS`` or ``CREATE DOMAIN ... AS`` declares."""
        words = self.words(8)
        if words[:1] == ["CREATE"] and words[1:2] in (["TYPE"], ["DOMAIN"]) and "AS" in words:
            return key_of(self.tokens[words.index("AS") - 1].text)
        return None

    def part(self, start: int, end: int) -> str:
        """The text of the tokens ``start`` to ``end``, the last one included."""
        offset = self.tokens[0].start
        return self.text[self.tokens[start].start - offset:self.tokens[end].end + 1 - offset]

    def table_parts(self) -> tuple[str, list[tuple[int, int]], int]:
        """A CREATE TABLE as the text before its brackets, the first and last token of each column and constraint, and
        the token where a list that never closes breaks off (0 when it closes)."""
        depth = opening = first = 0
        items: list[tuple[int, int]] = []
        for index, token in enumerate(self.tokens):
            if token.token_type == TokenType.L_PAREN:
                depth += 1
                if depth == 1 and not opening:
                    opening = index
                    first = index + 1
            elif opening and depth == 1 and token.token_type in (TokenType.COMMA, TokenType.R_PAREN):
                if index > first:
                    items.append((first, index - 1))
                first = index + 1
            if token.token_type == TokenType.R_PAREN:
                depth -= 1
                if depth == 0:
                    break
        return self.part(0, opening - 1) if opening else "", items, first if depth and first < len(self.tokens) else 0

    def parse(self) -> exp.Expression | None:
        """The syntax tree; None when sqlglot cannot read the statement."""
        return _parse(self.text, self.dialect)


def _statements(text: str, dialect: str) -> Iterator[_Statement]:
    """The statements that can say something about a table, split where one ends or the next begins:
    scripts for SQL Server have no semicolons."""
    tokens = sqlglot.tokenize(text, read=dialect)
    start = depth = 0

    def statement(end: int) -> Iterator[_Statement]:
        if end > start and (tokens[start].text.upper() in ("CREATE", "ALTER", "COMMENT", "DROP", "RENAME")
                            or _SP_RENAME.match(text, tokens[start].start)):
            yield _Statement(text[tokens[start].start:tokens[end - 1].end + 1], tokens[start:end], dialect)

    for index, token in enumerate(tokens):
        if token.token_type == TokenType.L_PAREN:
            depth += 1
        elif token.token_type == TokenType.R_PAREN:
            depth -= 1
        elif token.token_type == TokenType.SEMICOLON:
            yield from statement(index)
            start, depth = index + 1, 0
        elif depth == 0 and index > start and (
                token.text.upper() in ("CREATE", "ALTER", "DROP")
                and index + 1 < len(tokens) and tokens[index + 1].text.upper() == "TABLE"
                or token.text.upper() in ("EXEC", "EXECUTE")
                and _SP_RENAME.match(text, token.start)):
            yield from statement(index)
            start = index
    yield from statement(len(tokens))


def _parse(sql: str, dialect: str) -> exp.Expression | None:
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except (SqlglotError, RecursionError):
        return None
    # What sqlglot does not know it keeps as text, in a Command.
    return None if isinstance(tree, exp.Command) else tree


def _misfit(statements: list[_Statement], dialect: str) -> float:
    """How badly ``dialect`` reads the tables of a script: the statements it does not read, the columns and
    constraints of a table it does not read or sees no name in, and the types neither it nor the script knows."""
    about_tables = [statement for statement in statements if statement.is_about_a_table]
    declared = {statement.declared_type for statement in statements}
    unread = unknown = 0
    for statement in about_tables[:_COMPARED_STATEMENTS]:
        trees = [statement.parse()]
        if trees[0] is None:
            unread += 1
            if statement.words(1) == ["CREATE"]:  # often no dialect reads it whole: then its parts tell them apart
                head, items, _ = statement.table_parts()
                trees = [_parse(f"{head} ({statement.part(*item)})", dialect) for item in items]
                unknown += trees.count(None)
        for tree in trees:
            if not (isinstance(tree, exp.Create) and isinstance(tree.this, exp.Schema)):
                continue
            columns = [item for item in tree.this.expressions if isinstance(item, exp.ColumnDef)]
            unknown += len(tree.this.expressions) == 0
            unknown += sum(not column.name for column in columns)
            unknown += sum(isinstance(column.kind, exp.DataType) and column.kind.this == exp.DataType.Type.USERDEFINED
                           and key_of(column.kind.sql().replace('"', "").split(".")[-1]) not in declared
                           for column in columns)
    # A script without a table fits no dialect better than another.
    return unread * 10 + unknown if about_tables else 0


@contextlib.contextmanager
def _quiet_parser() -> Iterator[None]:
    """sqlglot logs each statement it keeps as text; the reader names the ones that matter itself."""
    log = logging.getLogger("sqlglot")
    level = log.level
    log.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        log.setLevel(level)


class _Reader:
    """Reads one statement into the script."""

    def __init__(self, script: Script, statement: _Statement):
        self.script = script
        self.statement = statement
        self.left_out = script.left_out

    def read(self) -> None:
        if self.statement.words(1)[0] not in ("CREATE", "ALTER", "COMMENT", "DROP"):
            self._unread(self.statement.text, self.statement.line)  # RENAME and sp_rename, which are not applied
            return
        tree = self.statement.parse()
        if tree is None:
            if self.statement.words(2) == ["DROP", "TABLE"]:
                self._unread(self.statement.text, self.statement.line)
            elif not self.statement.is_about_a_table:
                self._name_other_statement()
            elif self.statement.words(1) == ["CREATE"]:
                self._create_without_unread_parts()
            else:
                self._alter_by_parts()
        elif isinstance(tree, exp.Create):
            self._create(tree)
        elif isinstance(tree, exp.Alter):
            table = self.script.find(tree.this)
            if table is not None:
                for action in tree.args.get("actions") or []:
                    self._alter(table, action)
        elif isinstance(tree, exp.Comment):
            self._comment(tree)
        elif isinstance(tree, exp.Drop) and tree.args.get("kind") == "TABLE":
            tables = [self.script.find(name) for name in tree.args.get("tables") or []]
            self.script.dropped += [table for table in tables if table is not None]
            self.script.tables = [table for table in self.script.tables if table not in tables]

    # -- statements sqlglot does not read whole ----------------------------------------------------------------

    def _unread(self, what: str, line: int) -> None:
        self.left_out.add("Not understood", f"line {line} ({_shortened(what)})")

    def _name_other_statement(self) -> None:
        if self.statement.words(2) == ["ALTER", "TYPE"]:
            self._alter_type()
            return
        if self.statement.words(2) == ["CREATE", "UNIQUE"]:  # an index
            self._unread(self.statement.text, self.statement.line)
        kind = next((word for word in self.statement.words(8) if word in _KINDS_NAMED), None)
        if kind and self.statement.words(1) != ["DROP"]:
            self.left_out.add(_KINDS_NAMED[kind], f"line {self.statement.line}")

    def _alter_type(self) -> None:
        """``ALTER TYPE mood ADD VALUE 'sad' AFTER 'ok'`` adds to an enumeration; another change of one is named."""
        tokens = self.statement.tokens
        words = [token.text.upper() for token in tokens]
        end = next((index for index, word in enumerate(words)
                    if index > 2 and word in ("ADD", "RENAME", "DROP")), 0)
        _, values = self.script.enumerations.get(key_of(tokens[end - 1].text) if end else "", ("", None))
        if values is None:
            return  # no enumeration of the script, or nothing a model holds (OWNER TO)
        texts = [index for index in range(end, len(tokens)) if tokens[index].token_type == TokenType.STRING]
        if words[end:end + 2] != ["ADD", "VALUE"] or not texts:
            self._unread(self.statement.text, self.statement.line)
        elif (value := tokens[texts[0]].text) not in values:
            beside = tokens[texts[1]].text if len(texts) > 1 else ""
            at = values.index(beside) + (words[texts[1] - 1] == "AFTER") if beside in values else len(values)
            values.insert(at, value)

    def _readable(self, before: str, start: int, end: int, after: str, kind: type[exp.Expression]) -> int:
        """Where the longest beginning of the tokens ``start`` to ``end`` ends that is a ``kind`` between ``before``
        and ``after``; -1 when there is none. A column then loses the words after it that cannot be read, not itself."""
        tokens, tries, depth = self.statement.tokens, 0, 0
        for last in range(end, min(start, end - 1), -1):  # a name alone is a column only when nothing follows it
            is_inside, depth = depth != 0, depth + _BRACKETS.get(tokens[last].token_type, 0)
            if is_inside or tries == _MAX_TRIES:
                continue
            tries += 1
            if isinstance(_parse(f"{before}{self.statement.part(start, last)}{after}", self.statement.dialect), kind):
                if last < end:
                    self._unread(self.statement.part(last + 1, end), tokens[last + 1].line)
                return last
        self._unread(self.statement.part(start, end), tokens[start].line)
        return -1

    def _create_without_unread_parts(self) -> None:
        """Read a CREATE TABLE without the parts of its columns and constraints, and the storage options, that cannot
        be read."""
        head, items, rest = self.statement.table_parts()
        if rest:
            self._unread(self.statement.part(rest, len(self.statement.tokens) - 1), self.statement.tokens[rest].line)
        read = []
        for start, end in items:
            if (last := self._readable(f"{head} (", start, end, ")", exp.Create)) >= start:
                read.append(self.statement.part(start, last))
        tree = _parse(f"{head} ({', '.join(read)})", self.statement.dialect) if read else None
        if isinstance(tree, exp.Create):
            self._create(tree)
        elif not items:
            self._unread(self.statement.text, self.statement.line)

    def _alter_by_parts(self) -> None:
        """Read what sqlglot does not take of an ALTER TABLE: ``WITH NOCHECK ADD ...`` and ``ADD DEFAULT ... FOR``
        of SQL Server, and ``ALTER COLUMN ... ADD GENERATED`` of PostgreSQL."""
        words, part = [token.text.upper() for token in self.statement.tokens], self.statement.part
        last = len(words) - 1
        end = next((index for index in range(2, len(words)) if words[index] in ("ADD", "ALTER", "WITH", "CHECK")), 0)
        begin = next((index for index in range(2, end) if words[index] not in ("ONLY", "IF", "EXISTS")), 0)
        if not begin or "ADD" not in words[end:]:
            if _CHANGES.intersection(words[3:]):
                self._unread(self.statement.text, self.statement.line)
            return  # or it is nothing a model holds (OWNER TO, ENABLE)
        named = _parse(f"SELECT 1 FROM {part(begin, end - 1)}", self.statement.dialect)
        reference = named.find(exp.Table) if named is not None else None
        table = self.script.find(reference) if reference is not None else None
        if table is None:
            return  # what is altered is no table of the script
        add = words.index("ADD", end)
        if words[add + 1:add + 2] == ["GENERATED"] and key_of(self.statement.tokens[add - 1].text) in table.columns:
            table.columns[key_of(self.statement.tokens[add - 1].text)].numbered = True
            return
        if "DEFAULT" in words[add:] and words[-2] == "FOR":
            column = table.columns.get(key_of(self.statement.tokens[last].text))
            value = _parse(f"SELECT {part(words.index('DEFAULT', add) + 1, last - 2)}", self.statement.dialect)
            if column is not None and value is not None:
                column.default = value.expressions[0]
                return
        head = f"{part(0, end - 1)} "
        if (last := self._readable(head, add, last, "", exp.Alter)) >= add:
            for action in _parse(head + part(add, last), self.statement.dialect).args.get("actions") or []:
                self._alter(table, action)

    # -- statements --------------------------------------------------------------------------------------------

    def _create(self, tree: exp.Create) -> None:
        kind = (tree.args.get("kind") or "").upper()
        if kind == "TYPE" and isinstance(tree.expression, exp.DataType):
            self.script.enumerations[key_of(tree.this.name)] = (tree.this.name, _texts(tree.expression.expressions))
        elif kind.endswith("INDEX") and tree.args.get("unique"):  # SQL Server: CLUSTERED INDEX
            table = self.script.find(tree.this.args["table"])
            params = tree.this.args.get("params")
            columns = self._key(table, params.args.get("columns") if params else None) if table is not None else []
            if columns:
                if (where := params.args.get("where")) and not _only_leaves_out_empty(where.this, columns):
                    self.left_out.add(CHECKS, f"{table.name} (unique {', '.join(columns)}, for some rows)")
                else:
                    table.uniques.append(columns)
        elif kind in _KINDS_NAMED:
            name = tree.this.find(exp.Table)
            self.left_out.add(_KINDS_NAMED[kind], name.name if name else f"line {self.statement.line}")
        elif kind == "TABLE":
            self._create_table(tree)

    def _create_table(self, tree: exp.Create) -> None:
        properties = tree.args.get("properties")
        properties = properties.expressions if properties else []
        name = tree.this.this if isinstance(tree.this, exp.Schema) else tree.this
        if any(isinstance(p, (exp.TemporaryProperty, exp.PartitionedOfProperty)) for p in properties) \
                or name.name.startswith(("#", "sqlite_")):
            return  # a table of one session, a part of another table, or one SQLite keeps for itself
        if not isinstance(tree.this, exp.Schema):
            self.left_out.add("Tables without a list of columns were left out", name.name)
            return
        if any(key_of(name.name) == key_of(t.name) and key_of(name.db) == key_of(t.schema)
               for t in self.script.tables):
            self.left_out.add("Tables created a second time were left out", name.name)
            return
        if len(self.script.tables) == MAX_TABLES:
            raise SQLImportError(f"The script has more than {MAX_TABLES} tables: import a part of it.")
        table = Table(name.db, name.name)
        self.script.tables.append(table)
        for item in tree.this.expressions:
            self._item(table, item)
        self._several_values(table)
        for option in properties:
            if isinstance(option, exp.SchemaCommentProperty):
                table.comment = option.this.name
            elif isinstance(option, exp.InheritsProperty):
                table.parents = [parent for parent in option.expressions if isinstance(parent, exp.Table)]

    def _several_values(self, table: Table) -> None:
        """Note the columns with a list. From the words of the statement: the syntax tree loses some comments."""
        tokens = self.statement.tokens
        for start, end in self.statement.table_parts()[1]:
            said = next(filter(None, (_SEVERAL.fullmatch(comment) for token in tokens[start:end + 1]
                                      for comment in token.comments)), None)
            if said and (column := table.columns.get(key_of(tokens[start].text))) is not None:
                column.several = said[1], said[2].split(", ") if said[2] else []

    def _comment(self, tree: exp.Comment) -> None:
        kind, text = str(tree.args.get("kind")).upper(), tree.expression.name if tree.expression else ""
        if kind == "TABLE":
            table = self.script.find(tree.this)
            if table is not None:
                table.comment = text
        elif kind == "COLUMN" and isinstance(tree.this, exp.Column):
            table = self.script.find(exp.table_(tree.this.table, db=tree.this.db or None))
            column = table.columns.get(key_of(tree.this.name)) if table is not None else None
            if column is not None:
                column.comment = text

    def _alter(self, table: Table, action: exp.Expression) -> None:
        if isinstance(action, exp.AddConstraint):
            for item in action.expressions:
                self._item(table, item)
        elif isinstance(action, exp.AlterColumn):
            column = table.columns.get(key_of(action.this.name))
            if column is not None and action.args.get("default") is not None:
                column.default = action.args["default"]
            elif column is not None and action.args.get("allow_null") is not None:
                column.required = not action.args["allow_null"] and not action.args.get("drop")
            elif column is not None and action.args.get("drop"):
                column.default = None
            if column is not None and action.args.get("dtype") is not None:
                column.type = action.args["dtype"]
        elif isinstance(action, exp.Drop) and action.args.get("kind") == "COLUMN":
            for dropped in action.args.get("tables") or []:
                self._drop_column(table, key_of(dropped.name))
        elif isinstance(action, exp.RenameColumn):
            self._rename_column(table, key_of(action.this.name), action.args["to"].name)
        elif isinstance(action, exp.ModifyColumn):
            if action.args.get("rename_from") is not None:
                self._rename_column(table, key_of(action.args["rename_from"].name), action.this.name)
            self._item(table, action.this)
        elif isinstance(action, exp.AlterRename):
            for other, reference in self._references_to(table):
                reference.target = exp.table_(action.this.name, db=table.schema or other.schema or None)
            table.name = action.this.name
        elif isinstance(action, (exp.ColumnDef, exp.Constraint, exp.ForeignKey, exp.PrimaryKey)):
            self._item(table, action)
        else:
            self.left_out.add("Changes of a table were not applied",
                              f"{table.name} ({_shortened(action.sql(self.statement.dialect))})")

    def _references_to(self, table: Table) -> list[tuple[Table, ForeignKey]]:
        """The foreign keys to a table, each with the table it is in."""
        return [(other, reference) for other in self.script.tables for reference in other.foreign_keys
                if self.script.find(reference.target, other.schema) is table]

    def _drop_column(self, table: Table, name: str) -> None:
        """Take a column out, with the keys and checks it is a part of, as the database does."""
        table.columns.pop(name, None)
        table.primary = [] if name in table.primary else table.primary
        table.uniques = [columns for columns in table.uniques if name not in columns]
        table.foreign_keys = [reference for reference in table.foreign_keys if name not in reference.columns]
        table.checks = [check for check in table.checks
                        if all(key_of(column.name) != name for column in check.find_all(exp.Column))]

    def _rename_column(self, table: Table, old: str, name: str) -> None:
        """Give a column another name, also in the keys and checks that name it."""
        if old not in table.columns:
            return
        new = key_of(name)
        table.columns[old].name = name
        table.columns = {new if key == old else key: column for key, column in table.columns.items()}
        for columns in (table.primary, *table.uniques, *(reference.columns for reference in table.foreign_keys),
                        *(reference.target_columns for _, reference in self._references_to(table))):
            columns[:] = [new if column == old else column for column in columns]
        for check in table.checks:
            for column in check.find_all(exp.Column):
                if key_of(column.name) == old:
                    column.set("this", exp.to_identifier(name))

    # -- what a table is made of -------------------------------------------------------------------------------

    def _item(self, table: Table, item: exp.Expression) -> None:
        """A column, or a constraint of the table."""
        if isinstance(item, (exp.ColumnDef, exp.Identifier)):
            column = Column(item.name, item.args.get("kind"))
            table.columns[key_of(item.name)] = column
            if isinstance(column.type, exp.DataType) and column.type.this in _NUMBERED_TYPES:
                column.numbered = column.required = True
            for constraint in item.args.get("constraints") or []:
                self._column_constraint(table, column, constraint.kind)
        elif isinstance(item, exp.Constraint):
            keys = [part for part in item.expressions if isinstance(part, _CONSTRAINTS)]
            # SQL Server: PRIMARY KEY CLUSTERED (a) comes as a key, and beside it an index with the columns.
            indexed = next((part for part in item.expressions if isinstance(part, _CLUSTERED)), None)
            for key in keys:
                self._table_constraint(table, key, indexed)
        else:
            self._table_constraint(table, item, None)

    def _table_constraint(self, table: Table, item: exp.Expression, indexed: exp.Expression | None) -> None:
        if isinstance(item, (exp.PrimaryKey, exp.PrimaryKeyColumnConstraint)):
            table.primary = self._key(table, item.expressions or (indexed.this if indexed else None)) or table.primary
        elif isinstance(item, exp.UniqueColumnConstraint):
            inner = item.this if item.this is not None else indexed
            items = inner.this if isinstance(inner, _CLUSTERED) else inner.expressions if inner else None
            if columns := self._key(table, items):
                table.uniques.append(columns)
        elif isinstance(item, exp.ForeignKey) and isinstance(item.args.get("reference"), exp.Reference):
            self._foreign_key(table, _column_names(item.expressions), item.args["reference"])
        elif isinstance(item, (exp.CheckColumnConstraint, exp.Check)):
            table.checks.append(item.this)
        elif isinstance(item, exp.ExcludeColumnConstraint):
            self.left_out.add(CHECKS, f"{table.name} (EXCLUDE)")

    def _key(self, table: Table, items: list[exp.Expression] | None) -> list[str]:
        """The columns that are unique together; a key of an expression or of the beginning of a text is named."""
        columns = _column_names(items)
        if items and not columns:
            shown = ", ".join((item.this if isinstance(item, exp.Ordered) else item).sql(self.script.dialect)
                              for item in items)
            self.left_out.add(CHECKS, f"{table.name} (unique {shown})")
        return columns

    def _column_constraint(self, table: Table, column: Column, kind: exp.Expression) -> None:
        name = key_of(column.name)
        if isinstance(kind, exp.NotNullColumnConstraint):
            column.required = not kind.args.get("allow_null")
        elif isinstance(kind, exp.PrimaryKeyColumnConstraint):
            table.primary = [name]
        elif isinstance(kind, exp.UniqueColumnConstraint):
            table.uniques.append([name])
        elif isinstance(kind, exp.DefaultColumnConstraint):
            column.default = kind.this
        elif isinstance(kind, exp.GeneratedAsIdentityColumnConstraint) and kind.expression is None \
                or isinstance(kind, exp.AutoIncrementColumnConstraint):
            column.numbered = True
        elif isinstance(kind, (exp.ComputedColumnConstraint, exp.GeneratedAsIdentityColumnConstraint)):
            column.computed = True
        elif isinstance(kind, exp.CommentColumnConstraint):
            column.comment = kind.this.name
        elif isinstance(kind, exp.CheckColumnConstraint):
            table.checks.append(kind.this)
        elif isinstance(kind, exp.Reference):
            self._foreign_key(table, [name], kind)

    @staticmethod
    def _foreign_key(table: Table, columns: list[str], reference: exp.Reference) -> None:
        target = reference.this.this if isinstance(reference.this, exp.Schema) else reference.this
        target_columns = _column_names(reference.this.expressions if isinstance(reference.this, exp.Schema) else None)
        options = " ".join(str(option).upper() for option in reference.args.get("options") or [])
        if columns and isinstance(target, exp.Table) and all(name in table.columns for name in columns):
            table.foreign_keys.append(ForeignKey(columns, target, target_columns, "ON DELETE CASCADE" in options))


#: The words of an ALTER TABLE that change what is there.
_CHANGES = {"DROP", "RENAME", "MODIFY", "CHANGE"}
_NUMBERED_TYPES = {exp.DataType.Type.SERIAL, exp.DataType.Type.BIGSERIAL, exp.DataType.Type.SMALLSERIAL}
_CLUSTERED = (exp.ClusteredColumnConstraint, exp.NonClusteredColumnConstraint)
_CONSTRAINTS = (exp.PrimaryKey, exp.PrimaryKeyColumnConstraint, exp.UniqueColumnConstraint, exp.ForeignKey,
                exp.CheckColumnConstraint, exp.Check, exp.ExcludeColumnConstraint)


def _column_names(items: list[exp.Expression] | None) -> list[str]:
    """The columns of a key; none when one of them is an expression, as an index can have."""
    names = [item.this if isinstance(item, exp.Ordered) else item for item in items or []]
    return [key_of(name.name) for name in names] \
        if all(isinstance(name, (exp.Identifier, exp.Column)) for name in names) else []


def _texts(literals: list[exp.Expression]) -> list[str]:
    return [literal.name for literal in literals if isinstance(literal, exp.Literal)]


def _shortened(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 60 else f"{text[:60]}..."
