"""Write-time edit guards and change display of the Spec-Driven Agent's tool executor.

Pure helpers behind ``modify_file`` / ``replace_file_lines`` / ``write_file``
in ``agent/tool_executor.py``: the advice and refusals for an anchor the file
does not hold or text carrying read_file's line-number gutter, the
syntax-break check, and the numbered region of a file an edit changed. The
import probe (``_breaks_module_import``) stays in ``tool_executor``, which it
shares the confined runner with.
"""

import re
from difflib import SequenceMatcher

from besser.spec_driven_agent.validation import frontend_source

_DEF_HEADER_RE = re.compile(r"^\s*(?:async\s+)?(def|class)\s+(\w+)", re.MULTILINE)

# Recovery for an anchor the file does not hold. Never "use write_file": that
# wording turns targeted edits into whole-file rewrites of scaffold code
# (see Orchestrator._build_modify_loop_reminder).
_ANCHOR_ADVICE = (
    "To add code that does not exist yet, anchor on a line that IS in the file: "
    "old_text = that line copied from read_file output, new_text = that line "
    "followed by the new code. To change existing code, copy the real lines from "
    "read_file output."
)


_IMPORT_BREAK_ADVICE = (
    "Do not resend it unchanged. Either define the missing name in this same "
    "file before the code that uses it, or call read_file on the file to see "
    "the name it actually exports and use that spelling."
)


def _missing_definition(old_text: str, content: str) -> str:
    """``"There is no `def X` in this file. "`` when old_text quotes a
    definition header the file never had, else ``""``."""
    match = _DEF_HEADER_RE.search(old_text)
    if not match:
        return ""
    keyword, name = match.groups()
    if re.search(rf"^\s*(?:async\s+)?{keyword}\s+{re.escape(name)}\b", content, re.MULTILINE):
        return ""
    return f"There is no `{keyword} {name}` in this file. "


def _occurrence_locations(content: str, old_text: str, limit: int = 10) -> list[str]:
    """``"line N (in <def>)"`` for each occurrence of ``old_text``."""
    lines = content.split("\n")
    starts = [i for i, ln in enumerate(lines) if re.match(r"\s*(?:async\s+def|def|class)\s+\w+", ln)]
    out: list[str] = []
    pos = content.find(old_text)
    while pos != -1 and len(out) < limit:
        line_no = content.count("\n", 0, pos)
        owner = next((lines[i].strip() for i in reversed(starts) if i <= line_no), None)
        out.append(f"line {line_no + 1}" + (f" (in {owner})" if owner else ""))
        pos = content.find(old_text, pos + max(1, len(old_text)))
    return out


def _anchored_occurrences(content: str, old_text: str) -> list[int]:
    """Start offsets of ``old_text`` that do not begin inside a line's
    indentation. A quote whose first line is under-indented still matches as
    a substring a few characters into the file's line; replacing that span
    keeps the file's leading spaces and writes the rest at the quote's indent
    (e.g. a second ``try:`` at the enclosing level). A hit at column 0, or
    after real text (a partial-line edit), is fine."""
    out: list[int] = []
    pos = content.find(old_text)
    while pos != -1:
        line_start = content.rfind("\n", 0, pos) + 1
        if pos == line_start or content[line_start:pos].strip():
            out.append(pos)
        pos = content.find(old_text, pos + max(1, len(old_text)))
    return out


def _new_syntax_error(rel_path: str, before: str, after: str) -> tuple[str, int] | None:
    """``(message, line)`` when ``after`` no longer parses although ``before``
    did; ``None`` otherwise (unsupported language, or already broken).

    Python compiles; TS/TSX/JS/JSX go through the structural scanner in
    ``validation.frontend_source``, so an edit cannot corrupt a frontend file
    that was valid as generated.
    """
    if frontend_source.supports(rel_path):
        return frontend_source.new_syntax_error(before, after)
    if not rel_path.lower().endswith(".py"):
        return None
    try:
        compile(before, rel_path, "exec")
    except Exception:
        return None
    try:
        compile(after, rel_path, "exec")
    except SyntaxError as exc:
        return (exc.msg or "syntax error", exc.lineno or 0)
    except Exception:
        return None
    return None


# Above this (old x new lines between the common head and tail) a whole line
# diff is too slow: 25M cells took ~0.25 s, 400M (20,000 lines) ~4 s. Each end
# of such a region is then diffed within _CHANGED_REGION_END_WINDOW lines.
_CHANGED_REGION_DIFF_MAX_CELLS = 30_000_000
_CHANGED_REGION_END_WINDOW = 200


def _first_hunk_length(old_part: list[str], new_part: list[str], context: int) -> int:
    """Leading lines of ``new_part`` through its first run of changes plus ``context``:
    all of it when no unchanged run longer than ``2 * context`` ends that run."""
    end = 0
    for tag, _i1, _i2, j1, j2 in SequenceMatcher(None, old_part, new_part, autojunk=False).get_opcodes():
        if tag != "equal":
            end = j2
        elif j1 and j2 - j1 > 2 * context:
            return min(end + context, len(new_part))
    return len(new_part)


def _changed_region(old: str, new: str, context: int = 2, cap: int = 60) -> str:
    """The lines of ``new`` that differ from ``old``, numbered, with
    ``context`` lines either side. Separate changes (an edit and the import
    the repair added for it) are shown as separate hunks. A region too large
    to diff shows the change at each end whole and marks the lines between
    as not compared."""
    old_lines, new_lines = old.split("\n"), new.split("\n")
    # The common head and tail are unchanged: diff only what lies between.
    shorter = min(len(old_lines), len(new_lines))
    head = 0
    while head < shorter and old_lines[head] == new_lines[head]:
        head += 1
    tail = 0
    while tail < shorter - head and old_lines[-1 - tail] == new_lines[-1 - tail]:
        tail += 1
    start = max(0, head - context)
    old_end = len(old_lines) - max(0, tail - context)
    new_end = len(new_lines) - max(0, tail - context)
    gap = "   ...|"
    if (old_end - start) * (new_end - start) > _CHANGED_REGION_DIFF_MAX_CELLS:
        window = _CHANGED_REGION_END_WINDOW
        first_end = start + _first_hunk_length(
            old_lines[start:start + window], new_lines[start:start + window], context)
        last_start = new_end - _first_hunk_length(
            old_lines[max(start, old_end - window):old_end][::-1],
            new_lines[max(start, new_end - window):new_end][::-1], context)
        if last_start <= first_end:
            spans = [(start, new_end)]
        else:
            spans = [(start, first_end), (last_start, new_end)]
            gap = f"   ...| (lines {first_end + 1}-{last_start} not compared)"
    else:
        matcher = SequenceMatcher(None, old_lines[start:old_end], new_lines[start:new_end], autojunk=False)
        spans = [(start + group[0][3], start + group[-1][4]) for group in matcher.get_grouped_opcodes(context)]
    rows = []
    for first, last in spans:
        if first >= last:
            continue
        if rows:
            rows.append(gap)
        rows += [f"{i + 1:>4}| {new_lines[i]}" for i in range(first, last)]
    if len(rows) > cap:
        rows = rows[:cap] + [f"   ...| ({len(rows) - cap} more changed lines)"]
    return "\n".join(rows)


_GUTTER_STRIPPED_NOTE = (
    "Your text carried read_file's 'NNN| ' line numbers; they were stripped "
    "before writing. Send the content itself, not the numbered display."
)


def _gutter_refusal(field: str, stray: tuple[int, str]) -> dict:
    """Refuse text carrying a line copied from read_file's numbered display.

    Uniform numbering is stripped (see ``_strip_line_numbers``). A lone copied
    line is usually context from past the selected range; stripped, it would
    duplicate the line it names.
    """
    index, line = stray
    return {
        "error": (
            f"Refused: {field} line {index} carries read_file's line-number gutter: "
            f"{line.strip()[:120]!r}. The 'NNN| ' prefix is display only, not file "
            f"content. No edit applied. Resend {field} with the code alone; a line "
            "shown outside the range you are replacing is already in the file, so "
            "leave it out rather than copying it."
        ),
        "rejection_kind": "line_number_prefix",
    }
