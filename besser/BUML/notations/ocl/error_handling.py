"""OCL parser error handling.

The raw ANTLR diagnostics ("mismatched input 'then' expecting <EOF>", "missing
')' at '<EOF>'", etc.) expose internal parser state and use token names that
mean little to someone writing an OCL constraint. This module sits on top of
ANTLR's error listener and rewrites the diagnostics into hints phrased in OCL
terms — "the 'then' keyword must follow 'if <condition>'", "missing closing
')'", etc. — so users can diagnose their constraints without reading the
grammar.

Relates to BESSER-PEARL/BESSER#202.
"""

import re

from antlr4.error.ErrorListener import ErrorListener


# Human-friendly token labels. Anything not listed here keeps the ANTLR name.
_TOKEN_LABELS = {"<EOF>": "end of expression"}


def _label(token_text: str) -> str:
    """``token_text`` as an error names it."""
    return _TOKEN_LABELS.get(token_text, f"'{token_text}'")


#: How a rule is written, for an error that has no more precise advice.
EXAMPLE = "context Book inv: self.pages > 0"
ITERATE_ADVICE = ("'->iterate' is not supported: use '->sum()', '->collect(x | ...)', '->forAll(x | ...)' or "
                  "'->exists(x | ...)', for example 'self.lines->collect(l | l.quantity * l.price)->sum() > 0'")

#: What programmers write -> the same in OCL.
_FOREIGN_OPERATORS = {
    "!=": "'<>' for \"not equal\": self.status <> 'open'",
    "==": "a single '=' to compare: self.pages = 10",
    "=>": "'>=' for \"at least\", or 'implies': self.pages >= 10",
    "=<": "'<=' for \"at most\": self.pages <= 10",
    "&&": "'and': self.pages > 0 and self.pages < 100",
    "||": "'or': self.pages > 0 or self.draft",
    "!": "'not': not self.draft",
    "%": "'.mod(...)': self.pages.mod(2) = 0",
    "?": "'if <condition> then <value> else <value> endif'",
    "#": "an enumeration literal with its enumeration: Status::OPEN",
}
_FOREIGN_WORDS = {
    "mod": "it after a dot: self.pages.mod(2) = 0",
    "div": "it after a dot: self.pages.div(2) > 0",
    "in": "Set{'a', 'b'}->includes(self.code)",
    "is": "a comparison with null: self.due <> null, or self.due = null",
}
_KEYWORDS = {
    "context", "inv", "pre", "post", "self", "if", "then", "else", "endif", "let", "in",
    "and", "or", "not", "xor", "implies", "true", "false", "null",
}


def _friendly(offending: str, antlr_msg: str, before: str = "") -> str | None:
    """Translate a raw ANTLR diagnostic into an OCL-level hint (``before``: the text up to the offending token).

    Returns None when no targeted hint applies, so the caller can fall back to
    a general message.
    """
    # 0. Notations of programming languages, and keywords in capitals.
    operator = next((o for o in (before[-1:] + offending, offending) if o in _FOREIGN_OPERATORS), None)
    if operator:
        return f"'{operator}' is not OCL. Write {_FOREIGN_OPERATORS[operator]}."
    if offending in _FOREIGN_WORDS and "expecting" in antlr_msg:
        return f"Unexpected '{offending}'. Write {_FOREIGN_WORDS[offending]}."
    if offending not in _KEYWORDS and offending.lower() in _KEYWORDS:
        return f"OCL keywords are in lower case: write '{offending.lower()}', not '{offending}'."
    if offending[:1].isalpha() and not offending[:1].isascii():
        return "A name in a rule has only the letters a to z, digits and '_': rename the element it is about."
    if re.search(r"->\s*iterate\s*\([^()|]*$", before):
        return ITERATE_ADVICE
    if offending == "{" and re.search(r"\b[Dd]ate\s*$", before):
        return "Write a date as text: self.published < '2026-01-31'."

    # 1. Dangling if/then/else keyword pieces.
    if offending == "then" and "expecting <EOF>" in antlr_msg:
        return ("Unexpected 'then'. The 'then' keyword must follow "
                "'if <condition>'. Did you forget the 'if'?")
    if offending == "else" and "expecting <EOF>" in antlr_msg:
        return ("Unexpected 'else' outside of an 'if ... then ... else ... "
                "endif' expression.")
    if offending == "endif" and "expecting <EOF>" in antlr_msg:
        return "Unexpected 'endif' without a matching 'if'."

    # 2. Unterminated if/then/else.
    if "missing 'endif'" in antlr_msg or "expecting 'endif'" in antlr_msg:
        return ("Missing 'endif'. Every 'if ... then ... else ...' expression "
                "must be closed with 'endif'.")
    if offending == "<EOF>" and "expecting 'else'" in antlr_msg:
        return ("Expression ends before the 'else' branch. 'if ... then ...' "
                "requires an 'else ... endif' to complete the expression.")
    if offending == "<EOF>" and "expecting 'then'" in antlr_msg:
        return ("Expression ends before the 'then' branch. 'if <condition>' "
                "must be followed by 'then ... else ... endif'.")

    # 3. Parenthesis balance.
    if "missing ')'" in antlr_msg:
        return "Missing closing ')'."
    if offending == ")" and "expecting <EOF>" in antlr_msg:
        return "Unexpected ')' — there is no matching opening '('."

    # 4. Structural errors at the very top of an OCL file.
    if "expecting 'context'" in antlr_msg:
        return ("OCL constraints must start with 'context <ClassName> inv: "
                "<expression>'.")

    # 5. Incomplete expression trailing an operator.
    if offending == "<EOF>":
        return "Expression ends unexpectedly — the operand on the right is missing."

    # 6. Unknown token, usually a keyword collision or unsupported construct.
    if "no viable alternative" in antlr_msg:
        return (f"Unexpected token near '{offending}' — this construct is not "
                "recognized by B-OCL.")

    return None


class BOCLErrorListener(ErrorListener):
    """Collects syntax errors and rewrites them into OCL-level hints."""

    def __init__(self):
        super().__init__()
        self.errors = []
        self._has_hint = False

    # pylint: disable=unused-argument
    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        offending_text = ""
        if offendingSymbol is not None and hasattr(offendingSymbol, "text"):
            offending_text = offendingSymbol.text or ""

        stream = recognizer.inputStream if offendingSymbol is None else offendingSymbol.getInputStream()
        lines = stream.strdata.splitlines(True)
        start = sum(map(len, lines[:line - 1])) + column
        before, rest = stream.strdata[:start], stream.strdata[start:]
        if offendingSymbol is None:  # a character the lexer does not know, such as the '&' of '&&'
            if self._has_hint and before[-1:] + rest[:1] in _FOREIGN_OPERATORS:
                return  # the second character of an operator already reported
            offending_text = rest[:1]
        if rest[:2] in _FOREIGN_OPERATORS:
            offending_text = rest[:2]
        hint = _friendly(offending_text, msg, before)
        location = f"line {line}, column {column}"

        if hint is not None:
            if not self._has_hint:
                self.errors.clear()  # what the parser said before of the same mistake
                self._has_hint = True
            if not any(error.endswith(hint) for error in self.errors):
                self.errors.append(f"{location}: {hint}")
        elif not self._has_hint:
            what = f"Unexpected {_label(offending_text)}" if offending_text else msg
            self.errors.append(f"{location}: {what}. A rule looks like '{EXAMPLE}'.")

    def has_errors(self):
        return len(self.errors) > 0


class BOCLSyntaxError(Exception):
    """Raised when OCL parsing fails.

    ``missing_element`` names what an unresolved navigation looked for
    (``"Book.pages"``), so callers need not parse the message. It is ``None`` for
    any other error, also when the class to look in is not known.
    """

    def __init__(self, errors, missing_element=None):
        self.errors = errors
        self.missing_element = missing_element
        if len(errors) == 1:
            summary = errors[0]
        else:
            summary = "Multiple OCL syntax errors:\n  - " + "\n  - ".join(errors)
        super().__init__(summary)
