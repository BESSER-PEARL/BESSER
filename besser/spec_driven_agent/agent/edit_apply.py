"""Flexible ``old_text`` -> ``new_text`` application for ``ToolExecutor._modify_file``.

Ported from (github.com/Aider-AI/aider, ``aider/coders/editblock_coder.py``
@ 5dc9490, Apache-2.0 — retain this notice). A lenient apply ladder plus a
*diagnostic* failure message turns "old_text not found" from a multi-turn flail
into a one-round-trip fix.

The ladder, most literal first — every tier is exact-by-construction, never
similarity-scored:

1. exact line-window match (caller handles the plain ``in`` case first)
2. uniform leading-whitespace correction — the model reproduced the block at the
   wrong indent level, which is the single most common miss
3. drop one spurious leading blank line (aider issue #25)
4. blank-line runs compared by presence, not count - every non-blank line
   still exact. Generated scaffolds carry runs of 3-7 blank lines (Jinja
   whitespace) that models collapse when quoting - the largest single cause
   of "old_text not found" on text the model had just read.
5. a uniform line-number prefix (``  12| ``, ``12:``, ``12<tab>``) on EVERY
   non-blank quoted line is stripped - the quote was copied from numbered
   output (modify_file's own post-edit snippet, ``cat -n``).

Tiers 6-7 port one comparator and one boundary rule from sst/opencode's
``edit.ts`` (github.com/sst/opencode, MIT) that aider does not have:

6. leading AND trailing whitespace forgiven per line, not just leading -
   opencode's ``LineTrimmedReplacer``. Tier 2's ``lstrip()`` leaves a quoted
   line that differs from the file ONLY in trailing whitespace unmatched at
   every tier; Jinja-generated scaffold lines often carry it.
7. the spurious-blank-line tolerance of tier 3 is symmetric - a model pads
   the TRAILING end of the block, or both, just as often as the leading end
   that aider issue #25 covers - opencode's ``TrimmedBoundaryReplacer``.

Tier 8 is BESSER's own:

8. a wrong indent on the quote's FIRST line alone is forgiven, in either
   direction, lines 2..n matching exactly. Models reconstruct the opening line
   from a prior instead of copying it (a decorator quoted at indent 4 above a
   body at 0, a JSX tag quoted one space short); the shift is not uniform, so
   tiers 2/6 never take it. The whitespace restored is the FILE's own, never
   invented. The prefix comes off new_text too (most such Python replacements
   would not parse verbatim), and a replacement that does not repeat the
   quote's mistake is refused rather than guessed at - see
   ``_first_line_replacement``. Calibrated over millions of line windows of
   besser/ and generated apps: a quote built this way never landed on a
   window other than its own.

One tier that looks obvious is deliberately absent: un-doubling a regex quoted
with a doubled backslash where the file has one. BESSER's own pydantic
generator emits the same regex twice one line apart - raw in the check,
re-escaped inside the error message - so a quote spanning both carries BOTH
conventions and no whole-quote un-doubling is right. An un-doubled
``new_text`` would also write a DIFFERENT regex into a file that still parses,
which is the silent-corruption failure this module refuses elsewhere.
``describe_escape_mismatch`` names the mistake instead.

Three tiers are deliberately NOT ported. Opencode's
``WhitespaceNormalizedReplacer`` collapses runs of internal whitespace, which
also collapses them inside a string literal: quoting ``BANNER = "Room 101"``
against ``BANNER = "Room    101"`` matches, and the replacement then rewrites
the literal the model never saw - a real corruption risk with no observed
gain. And two of aider's own:

* Its ``SequenceMatcher`` similarity tier (0.8 ratio) — aider disabled it in
  v0.11.2 because silently applying an 80%-similar edit is worse than a clean
  failure with a good hint. We agree, and we have the hint (below).
* Its ``...`` elision tier — in aider ``...`` is prose-level edit-block syntax,
  but ``...`` on its own line is a *valid Python statement* (Protocol/stub
  bodies, ``def f(): ...``). Treating it as an elision marker risks a spurious
  match in exactly the code we generate, for little gain in a JSON tool arg.

``find_similar_lines`` is the other half of the technique: on a miss, show the
model the closest actual lines so its retry can copy them verbatim.
``locate_anchored_span`` goes further where it safely can: it returns the LINE
RANGE the quote brackets, so the executor hands back a pre-filled
``replace_file_lines`` instead of a second guess. It can close on a later
duplicate of the last anchor line - a span that starts right and stops short -
which is tolerable only because it never applies anything.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from difflib import SequenceMatcher


# 1:1 typographic → ASCII map used by modify_file's fallback matching.
# Models routinely type an ASCII apostrophe/quote/dash where the file has
# the typographic variant (’ etc.); the exact match then fails on
# every retry. Every mapping is same-length so match
# indices in the normalized text are valid in the original.
TYPOGRAPHIC_TRANSLATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "\u00a0": " ",
})


@dataclass(frozen=True)
class EditOutcome:
    """Result of applying one ``(old_text, new_text)`` hunk in memory."""

    content: str | None
    matched_by: str = "exact"
    replacements: int = 0
    matched_old_text: str = ""
    completed_spans: tuple[tuple[int, int], ...] = ()
    indent_shifted: bool = False
    ambiguous_exact_locations: tuple[str, ...] = ()
    ambiguous_flexible: bool = False


class AmbiguousEdit(ValueError):
    """More than one eligible window matched at the same apply tier."""


def _prep(text: str) -> tuple[str, list[str]]:
    """Normalize to a trailing newline and split keeping line endings."""
    if text and not text.endswith("\n"):
        text += "\n"
    return text, text.splitlines(keepends=True)


def _perfect_replace(
    whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    """Exact line-window match. First occurrence only (same as ``replace(.., 1)``)."""
    part_tup = tuple(part_lines)
    n = len(part_lines)
    if not n:
        return None
    result = None
    for i in range(len(whole_lines) - n + 1):
        if (tuple(whole_lines[i:i + n]) == part_tup
                and not _protected_window(whole_lines, i, i + n, protected_spans)):
            if result is not None:
                raise AmbiguousEdit("Multiple exact line windows")
            result = "".join(whole_lines[:i] + replace_lines + whole_lines[i + n:])
            if not require_unique:
                return result
    return result


def _match_but_for_leading_whitespace(
    whole_lines: list[str], part_lines: list[str]
) -> str | None:
    """Return the single common indent prefix if the window matches modulo indent.

    Requires (a) every line equal after ``lstrip()`` and (b) exactly ONE distinct
    extra-indent prefix across the non-blank lines — so a block that is uniformly
    shifted matches, while an inconsistently mangled one is refused.
    """
    n = len(whole_lines)
    if n != len(part_lines):
        return None
    if not all(whole_lines[i].lstrip() == part_lines[i].lstrip() for i in range(n)):
        return None
    # A quoted line indented MORE than the file's has no missing prefix. The
    # slice below would go negative and return the file's own text as the
    # "indent", which the caller then prepends to the replacement.
    if any(len(whole_lines[i]) < len(part_lines[i]) for i in range(n) if whole_lines[i].strip()):
        return None
    prefixes = {
        whole_lines[i][: len(whole_lines[i]) - len(part_lines[i])]
        for i in range(n)
        if whole_lines[i].strip()
    }
    return prefixes.pop() if len(prefixes) == 1 else None


def _replace_with_missing_leading_whitespace(
    whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    """Whitespace-flexible tier.

    First remove any indent the model applied uniformly to BOTH old_text and
    new_text (so their relative indentation is preserved), then slide a window
    and re-apply the file's own indent to the replacement. Blank lines are never
    re-indented — that would add trailing whitespace.
    """
    leading = [len(p) - len(p.lstrip()) for p in part_lines if p.strip()]
    leading += [len(p) - len(p.lstrip()) for p in replace_lines if p.strip()]
    if leading and min(leading):
        k = min(leading)
        part_lines = [p[k:] if p.strip() else p for p in part_lines]
        replace_lines = [p[k:] if p.strip() else p for p in replace_lines]

    n = len(part_lines)
    if not n:
        return None
    result = None
    for i in range(len(whole_lines) - n + 1):
        add = _match_but_for_leading_whitespace(whole_lines[i:i + n], part_lines)
        if add is None:
            continue
        if _protected_window(whole_lines, i, i + n, protected_spans):
            continue
        if result is not None:
            raise AmbiguousEdit("Multiple indentation-corrected windows")
        fixed = [add + r if r.strip() else r for r in replace_lines]
        result = "".join(whole_lines[:i] + fixed + whole_lines[i + n:])
        if not require_unique:
            return result
    return result


def _uniform_indent_prefix(whole_lines: list[str], part_lines: list[str]) -> str | None:
    """The single common extra-indent prefix ``whole_lines`` carries over
    ``part_lines``, given a match already known to be equal up to whitespace.

    Shared by the trim tier below - same rule as
    ``_match_but_for_leading_whitespace``: exactly one uniform prefix, widening
    only (the file has never LESS indent than the quote), else ``None``.
    """
    prefixes = set()
    for w, p in zip(whole_lines, part_lines):
        if not w.strip():
            continue
        delta = (len(w) - len(w.lstrip())) - (len(p) - len(p.lstrip()))
        if delta < 0:
            return None
        prefixes.add(w[:delta])
    return prefixes.pop() if len(prefixes) == 1 else None


def _match_but_for_trim(whole_lines: list[str], part_lines: list[str]) -> str | None:
    """Like ``_match_but_for_leading_whitespace``, but a full ``.strip()`` on
    both sides instead of ``lstrip()`` only - opencode's ``LineTrimmedReplacer``
    (MIT). A quoted line differing from the file ONLY in trailing whitespace
    (Jinja-generated scaffolds carry it) matches nothing upstream: tier 2's
    ``lstrip()`` leaves the trailing difference in place."""
    n = len(whole_lines)
    if n != len(part_lines):
        return None
    if not all(whole_lines[i].strip() == part_lines[i].strip() for i in range(n)):
        return None
    return _uniform_indent_prefix(whole_lines, part_lines)


def _first_line_indent_delta(
    whole_lines: list[str], part_lines: list[str]
) -> int | None:
    """Signed leading-whitespace difference on the quote's FIRST line alone.

    Tier 8. Lines 2..n must match the window under tier 6's rule with no
    indent widening at all; only then is the first line matched after
    absorbing a whitespace difference the rest of the quote does not have.
    Positive means the quote is over-indented against the file, negative
    under-indented. ``None`` when the shape does not apply.
    """
    n = len(whole_lines)
    if n != len(part_lines) or n < 2:
        return None
    w0, p0 = whole_lines[0], part_lines[0]
    if not p0.strip() or w0.strip() != p0.strip():
        return None
    delta = (len(p0) - len(p0.lstrip())) - (len(w0) - len(w0.lstrip()))
    if delta == 0:
        return None
    if _match_but_for_trim(whole_lines[1:], part_lines[1:]) != "":
        return None
    return delta


def _base_indent(lines: list[str]) -> int | None:
    """Smallest leading-whitespace width over the non-blank lines, or None."""
    widths = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    return min(widths) if widths else None


def _first_line_replacement(
    delta: int, whole_first: str, part_lines: list[str], replace_lines: list[str],
) -> list[str] | None:
    """``replace_lines`` with its first line re-aligned to the file, or None.

    Both directions require the model to have repeated its own mistake in
    ``new_text``; a replacement that disagrees with the quote is refused
    rather than guessed at, because an edit landing at the wrong indent is
    worse than one that misses.
    """
    if not replace_lines or not replace_lines[0].strip():
        return None
    if delta > 0:
        # Over-indented. The prefix comes off new_text too: a Python
        # replacement whose first line is written verbatim usually would not
        # parse.
        if replace_lines[0][:delta].strip():
            return None
        return [replace_lines[0][delta:]] + replace_lines[1:]
    # Under-indented: the file carries -delta MORE whitespace than the quote.
    add = whole_first[: -delta]
    if add.strip():
        return None
    # (a) the replacement's opening line must sit where the quote's did, and
    if (len(replace_lines[0]) - len(replace_lines[0].lstrip())
            != len(part_lines[0]) - len(part_lines[0].lstrip())):
        return None
    # (b) its body must not sit SHALLOWER than the body the quote matched -
    #     that is a replacement authored against a different indent level, and
    #     shifting only its first line would splice it in broken.
    part_body, replace_body = _base_indent(part_lines[1:]), _base_indent(replace_lines[1:])
    if part_body is not None and replace_body is not None and replace_body < part_body:
        return None
    return [add + replace_lines[0]] + replace_lines[1:]


def _replace_with_first_line_indent(
    whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    """Tier 8: forgive a wrong indent on the quote's first line only.

    The model reconstructs the opening line from a prior instead of copying it
    - a decorator quoted at indent 4 above a body at 0, because "decorated
    functions are methods and methods are indented", or a JSX tag quoted one
    space short of where it sits. Both directions occur; see
    ``_first_line_replacement`` for what the replacement must satisfy.
    """
    n = len(part_lines)
    if n < 2 or not replace_lines or not replace_lines[0].strip():
        return None
    result = None
    for i in range(len(whole_lines) - n + 1):
        delta = _first_line_indent_delta(whole_lines[i:i + n], part_lines)
        if delta is None:
            continue
        fixed = _first_line_replacement(delta, whole_lines[i], part_lines, replace_lines)
        if fixed is None:
            continue
        if _protected_window(whole_lines, i, i + n, protected_spans):
            continue
        if result is not None:
            raise AmbiguousEdit("Multiple first-line-indent-corrected windows")
        result = "".join(whole_lines[:i] + fixed + whole_lines[i + n:])
        if not require_unique:
            return result
    return result


def _replace_with_normalized_lines(
    matcher, whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
    ambiguous_msg: str = "Multiple normalized windows",
) -> str | None:
    """Slide a window, testing each with ``matcher`` (one of the two
    functions above), and re-indent the replacement by its returned prefix."""
    n = len(part_lines)
    if not n:
        return None
    result = None
    for i in range(len(whole_lines) - n + 1):
        add = matcher(whole_lines[i:i + n], part_lines)
        if add is None:
            continue
        if _protected_window(whole_lines, i, i + n, protected_spans):
            continue
        if result is not None:
            raise AmbiguousEdit(ambiguous_msg)
        fixed = [add + r if r.strip() else r for r in replace_lines]
        result = "".join(whole_lines[:i] + fixed + whole_lines[i + n:])
        if not require_unique:
            return result
    return result


def _perfect_or_whitespace(
    whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    result = _perfect_replace(whole_lines, part_lines, replace_lines, protected_spans, require_unique)
    if result is not None:
        return result
    result = _replace_with_missing_leading_whitespace(
        whole_lines, part_lines, replace_lines, protected_spans, require_unique,
    )
    if result is not None:
        return result
    # Tier 6: leading AND trailing whitespace forgiven per line.
    result = _replace_with_normalized_lines(
        _match_but_for_trim, whole_lines, part_lines, replace_lines, protected_spans, require_unique,
        "Multiple trim-normalized windows",
    )
    return result


def _collapse_blank_runs(lines: list[str]) -> tuple[list[str], list[int]]:
    """``lines`` with each run of blank lines reduced to one ``"\\n"``, plus
    the original index of every kept line."""
    kept: list[str] = []
    index: list[int] = []
    prev_blank = False
    for i, line in enumerate(lines):
        blank = not line.strip()
        if blank and prev_blank:
            continue
        kept.append("\n" if blank else line)
        index.append(i)
        prev_blank = blank
    return kept, index


def _replace_with_collapsed_blank_runs(
    whole_lines: list[str], part_lines: list[str], replace_lines: list[str],
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    """Tier 4: forgive only the COUNT of blank lines in a run. Every
    non-blank line must match exactly and every blank the model quoted must
    exist; the match maps back to the original span, so the run's extra
    blank lines are consumed with it."""
    if not any(not line.strip() for line in part_lines):
        return None
    whole_c, index = _collapse_blank_runs(whole_lines)
    part_c, _ = _collapse_blank_runs(part_lines)
    n = len(part_c)
    result = None
    for j in range(len(whole_c) - n + 1):
        if whole_c[j:j + n] != part_c:
            continue
        start = index[j]
        end = index[j + n] if j + n < len(index) else len(whole_lines)
        if _protected_window(whole_lines, start, end, protected_spans):
            continue
        if result is not None:
            raise AmbiguousEdit("Multiple blank-run-normalized windows")
        result = "".join(whole_lines[:start] + replace_lines + whole_lines[end:])
        if not require_unique:
            return result
    return result


# read_file's own ``N| `` form, the only numbering trusted: ``N:`` / ``N\t``
# is also how numeric dict keys and TSV rows start (``200: "OK",``). read_file
# always puts a space after the pipe (gone only with a blank line's trailing
# whitespace), so ``1|Alice`` is pipe-delimited data, not a copied gutter.
# The one description of the gutter: read_file emits ``7| `` (gutter_line);
# the post-edit echo and reads from before that change pad it (``   7| ``).
# A quote of either form must strip the same way.
_PIPE_NUMBERED = re.compile(r"^\s*(\d+)\|(?: |$)")


def gutter_line(number: int, line: str) -> str:
    """One line as read_file displays it. Unpadded: right-aligning the number
    to 4 columns cost ~10% of a read's tokens for nothing a parser needs."""
    return f"{number}| {line}"


def _strip_line_numbers(lines: list[str]) -> list[str] | None:
    """Tier 5: drop a line-number prefix the quote was copied with; ``None``
    when the block is not numbered.

    Every non-blank line numbered is the safe case. Mixed numbering is real
    too (prefixes on all but one line), and left in place it gets written
    into the file. On a mixed block the ``NNN| `` form counts only as a majority of at least two lines, and only with rising numbers.
    Calibrated over 2.27M line windows of besser/ and generated apps: zero
    matches in text that was not already numbered output.

    "Rising" means a MAJORITY of the steps climb, not all: models transcribe
    the gutter by hand and sometimes drop a digit (``228| 229| 30| 231|``),
    and one typo should not refuse a long quote. The real guard is the rule
    above - most content lines carrying ``NNN| `` at all, which unnumbered
    source does not do.
    """
    content = [ln for ln in lines if ln.strip()]
    if not content:
        return None
    if all(_PIPE_NUMBERED.match(ln) for ln in content):
        return [_PIPE_NUMBERED.sub("", ln, count=1) if ln.strip() else ln for ln in lines]
    marked = [(i, m) for i, ln in enumerate(lines) if (m := _PIPE_NUMBERED.match(ln))]
    if len(marked) < 2 or len(marked) * 2 < len(content):
        return None
    numbers = [int(m.group(1)) for _, m in marked]
    pairs = len(numbers) - 1
    rising = sum(1 for a, b in zip(numbers, numbers[1:]) if b > a)
    # A MAJORITY of the steps must rise. Two numbers still have to rise
    # outright (1 pair: 0 rising fails, 1 passes), so a short block is not
    # loosened, and exactly-half (10 3 11 2 12) is refused.
    if pairs and rising * 2 <= pairs:
        return None
    numbered = {i for i, _ in marked}
    return [_PIPE_NUMBERED.sub("", ln, count=1) if i in numbered else ln
            for i, ln in enumerate(lines)]


def strip_read_display(lines: list[str], *, unpadded: bool = True) -> list[str] | None:
    """``lines`` without read_file's gutter when they are exactly its display
    of a whole file, else ``None``.

    For write_file, whose content is a whole file: unlike a quoted edit there
    is no file text to confirm a looser match, and a numbered table or
    pipe-delimited data would lose its first column. So every line must carry
    read_file's exact prefix - ``f"{n}| "``, or the padded ``f"{n:>4}| "`` of
    the post-edit echo and of older reads - numbered 1, 2, 3, ... A final
    empty string (content ending in a newline) is not a line.

    The unpadded form is also how a numbered table reads (``1| setup | done``),
    so a caller passes ``unpadded=False`` when the model had no display to
    copy from: content for a file that does not exist yet.
    """
    body = lines[:-1] if lines and lines[-1] == "" else lines
    if not body:
        return None
    stripped = []
    for number, line in enumerate(body, 1):
        for prefix in ((f"{number}|", f"{number:>4}|") if unpadded else (f"{number:>4}|",)):
            if line == prefix:  # a blank line, its trailing space trimmed
                stripped.append("")
                break
            if line.startswith(prefix + " "):
                stripped.append(line[len(prefix) + 1:])
                break
        else:
            return None
    return stripped + lines[len(body):]


def stray_gutter_line(text: str, file_text: str, existing: str = "") -> tuple[int, str] | None:
    """``(1-based index, line)`` of the first line of ``text`` that is a
    verbatim copy of read_file's display of ``file_text``'s line N
    (``"NNN| <line N>"``), else ``None``.

    Only a copy of the file's own line counts: a lone ``3| x`` that is not
    one is left alone (see test_numbered_new_text.py). Lines already in
    ``existing`` - the text being replaced - are content, not a copy.
    """
    lines = text.split("\n")
    lines = _strip_line_numbers(lines) or lines
    file_lines = file_text.split("\n")
    kept = {line.strip() for line in existing.split("\n")}
    # A gutter on a line _strip_line_numbers left alone because it is a
    # minority - typically one context line copied past the selected range.
    for number, line in enumerate(lines, 1):
        match = _PIPE_NUMBERED.match(line)
        if not match or line.strip() in kept:
            continue
        shown = int(match.group(1))
        if 1 <= shown <= len(file_lines) and file_lines[shown - 1].strip() == line[match.end():].strip():
            return number, line
    return None


def _protected_window(lines, start, end, protected_spans) -> bool:
    """Whether a line window is inside an already-completed replacement."""
    if not protected_spans:
        return False
    offset = sum(map(len, lines[:start]))
    # _prep adds a synthetic final newline. Ignore only that line terminator
    # when comparing boundaries, just as the apply ladder does.
    stop = offset + len("".join(lines[start:end]).rstrip("\r\n"))
    return any(lo <= offset and stop <= hi for lo, hi in protected_spans)


def replacement_spans(whole: str, replacement: str) -> tuple[tuple[int, int], ...]:
    """Locate completed replacement regions, not just replacement text anywhere.

    Used to exclude *enclosed* search anchors from replay. No edit history is
    needed, so this works after resume and leaves unrelated pending sites
    editable. Only exact text, uniform indentation and copied line numbers
    qualify; similarity scoring and arbitrary whitespace stripping do not.
    """
    if not replacement.strip():
        return ()
    _, lines = _prep(whole)
    _, quoted = _prep(replacement)
    stripped = _strip_line_numbers(quoted)
    if stripped is not None:
        replacement = "".join(stripped)
        quoted = stripped
    spans = set()
    start = whole.find(replacement)
    while start >= 0:
        spans.add((start, start + len(replacement)))
        start = whole.find(replacement, start + 1)
    leading = [len(line) - len(line.lstrip()) for line in quoted if line.strip()]
    indent = min(leading, default=0)
    unindented = [line[indent:] if line.strip() else line for line in quoted]
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    n = len(quoted)
    for i in range(len(lines) - n + 1):
        if _match_but_for_leading_whitespace(lines[i:i + n], unindented) is not None:
            spans.add((offsets[i], min(offsets[i + n], len(whole))))
    return tuple(sorted(spans))


def replace_most_similar_chunk(
    whole: str, part: str, replace: str,
    protected_spans: tuple[tuple[int, int], ...] = (),
    require_unique: bool = False,
) -> str | None:
    """Return the edited file text, or ``None`` when no tier matched.

    Pure: never touches disk, never mutates its arguments.

    With require_unique, ambiguity is rejected at every tier, following the
    candidate/uniqueness contract of OpenCode's edit.ts (MIT). We deliberately
    retain BESSER's conservative matching tiers, not its similarity fallbacks.
    """
    whole, whole_lines = _prep(whole)
    part, part_lines = _prep(part)
    replace, replace_lines = _prep(replace)

    res = _perfect_or_whitespace(whole_lines, part_lines, replace_lines, protected_spans, require_unique)
    if res is not None:
        return res

    # Models sometimes prepend a blank line to the block (aider issue #25).
    if len(part_lines) > 2 and not part_lines[0].strip():
        res = _perfect_or_whitespace(whole_lines, part_lines[1:], replace_lines, protected_spans, require_unique)
        if res is not None:
            return res

    # ...or append one, or both (opencode's TrimmedBoundaryReplacer, MIT).
    if len(part_lines) > 2 and not part_lines[-1].strip():
        res = _perfect_or_whitespace(whole_lines, part_lines[:-1], replace_lines, protected_spans, require_unique)
        if res is not None:
            return res

    if len(part_lines) > 2 and not part_lines[0].strip() and not part_lines[-1].strip():
        res = _perfect_or_whitespace(whole_lines, part_lines[1:-1], replace_lines, protected_spans, require_unique)
        if res is not None:
            return res

    res = _replace_with_collapsed_blank_runs(whole_lines, part_lines, replace_lines, protected_spans, require_unique)
    if res is not None:
        return res

    res = _replace_with_first_line_indent(
        whole_lines, part_lines, replace_lines, protected_spans, require_unique,
    )
    if res is not None:
        return res

    stripped = _strip_line_numbers(part_lines)
    if stripped is not None and stripped != part_lines:
        # new_text copied from the same numbered output loses its prefixes too.
        stripped_replace = _strip_line_numbers(replace_lines) or replace_lines
        return replace_most_similar_chunk(
            whole, "".join(stripped), "".join(stripped_replace), protected_spans, require_unique,
        )
    return None


def locate_chunk(whole: str, part: str) -> int | None:
    """1-based line where the lines of ``part`` appear consecutively in
    ``whole``, each line's surrounding whitespace aside, else ``None``.

    For the already-applied checks in ``_modify_file``. A byte-exact check
    goes blind after a tier-2 apply: a block quoted at indent 4 lands in a
    file that holds it at 12, and a re-sent identical call would be told
    "old_text not found". Diagnostic only, never an edit, so
    it is looser than the ladder: a model's copy of a block differs from the
    file's mostly in indentation.
    """
    whole_lines = [line.strip() for line in whole.split("\n")]
    quoted = part.strip("\n").split("\n")
    part_lines = [line.strip() for line in (_strip_line_numbers(quoted) or quoted)]
    n = len(part_lines)
    for i in range(len(whole_lines) - n + 1):
        if whole_lines[i:i + n] == part_lines:
            return i + 1
    return None


def locate_anchored_span(whole: str, part: str) -> tuple[int, int] | None:
    """1-based inclusive line span of ``whole`` that ``part`` brackets, else None.

    The candidate rule of sst/opencode's ``BlockAnchorReplacer``
    (``tool/edit.ts``, MIT): ``part``'s first and last non-empty lines must
    equal candidate lines exactly after ``.strip()``, and the candidate's line
    count must be within 25% of ``part``'s. Two candidates return None rather
    than a guess - opencode scores them by similarity, we refuse.

    A LOCATOR, never an applier. The span is handed to the model so it can
    author the replacement itself against ``replace_file_lines``; see the
    module docstring for why similarity-driven *application* stays out.
    """
    part_lines = part.split("\n")
    part_lines = _strip_line_numbers(part_lines) or part_lines
    filled = [i for i, line in enumerate(part_lines) if line.strip()]
    if not filled:
        return None
    # Compare against the quote's core: boundary blank lines are padding the
    # model added (tiers 3/7), not part of the block it meant to name.
    core = part_lines[filled[0]:filled[-1] + 1]
    n = len(core)
    first, last = core[0].strip(), core[-1].strip()

    whole_lines = whole.split("\n")
    lo = max(1, (3 * n + 3) // 4)   # ceil(0.75n)
    hi = (5 * n) // 4               # floor(1.25n)
    found: tuple[int, int] | None = None
    for i, line in enumerate(whole_lines):
        if line.strip() != first:
            continue
        for j in range(i + lo - 1, min(i + hi, len(whole_lines))):
            if whole_lines[j].strip() != last:
                continue
            if found is not None:
                return None
            found = (i + 1, j + 1)
    return found


_ESCAPE_HINT = (
    "old_text escapes its backslashes twice: it has {q} where line {n} of the "
    "file has {f}. The JSON encoder already escapes them, so copy the line "
    "exactly as read_file printed it - one backslash, not two."
)


def describe_escape_mismatch(whole: str, part: str) -> str | None:
    """Name a doubled-backslash quote that the file spells with one, or None.

    A DIAGNOSTIC, not a tier. Applying the correction is unsafe here in a way
    the other tiers are not: BESSER's pydantic generator emits the same regex
    twice one line apart, raw in the check and re-escaped in the message ::

        if not (re.fullmatch(r'^[^\\s@]+@...', v) is not None):
            raise ValueError("email must match '^[^\\\\s@]+@...'")

    so a quote spanning both carries BOTH conventions and no whole-quote
    un-doubling can be right. Worse, an un-doubled ``new_text`` would write
    ``r'[^\\\\s@]'`` - valid Python, valid regex, and a different regex from
    the one the model read. So the model gets told what it did instead.
    """
    if "\\\\" not in part:
        return None
    file_lines = whole.splitlines()
    stripped = {ln.strip(): n for n, ln in enumerate(file_lines, 1)}
    for q in part.splitlines():
        qs = q.strip()
        if "\\\\" not in qs or qs in stripped:
            continue
        n = stripped.get(qs.replace("\\\\", "\\"))
        if n:
            return _ESCAPE_HINT.format(q=qs[:80], n=n, f=file_lines[n - 1].strip()[:80])
    return None


def find_similar_lines(
    search: str, content: str, threshold: float = 0.6, pad: int = 5
) -> str:
    """Closest line-window in *content* to *search*, as a "did you mean" hint.

    Returns "" when nothing clears *threshold* — a bad hint is worse than none.
    Diagnostic output only; it never drives an edit.

    Divergence from aider (deliberate): aider scores windows with
    ``SequenceMatcher`` over LISTS OF LINES, which compares whole lines for
    *equality*. That works for its multi-line prose edit blocks, but ours arrive
    as a JSON ``old_text`` that is frequently 1-3 lines — there, a single
    mistyped character makes a line unequal and a 2-line block scores 0.5,
    below any useful threshold, so the hint would vanish exactly when it is most
    needed. We score CHARACTER-level similarity of the joined window instead,
    with ``quick_ratio`` as an O(n) prefilter so a large file stays cheap.
    """
    search_lines = search.splitlines()
    content_lines = content.splitlines()
    if not search_lines or not content_lines:
        return ""

    n = len(search_lines)
    search_text = "\n".join(search_lines)
    matcher = SequenceMatcher(None, search_text, "", autojunk=False)

    # Score every window by its cheap upper bound first, then walk them in
    # DESCENDING bound order. Both ratios below are upper bounds on ratio(),
    # so once the incumbent reaches the next window's bound, nothing left can
    # beat it and the scan stops. Same answer as a file-order scan; far less
    # work, because the first exact ratio computed is already a strong
    # incumbent instead of whatever happened to be at the top of the file.
    #
    # In file order the prefilter barely fires: best_ratio starts at 0, so
    # most windows pay for the exact ratio - seconds of latency per missed
    # anchor on a large file, and misses are common on small models.
    windows = []
    for i in range(len(content_lines) - n + 1):
        matcher.set_seq2("\n".join(content_lines[i:i + n]))
        if matcher.real_quick_ratio() <= 0.0:
            continue
        bound = matcher.quick_ratio()
        if bound > 0.0:
            windows.append((bound, i))
    windows.sort(key=lambda pair: (-pair[0], pair[1]))

    best_ratio = 0.0
    best_i = -1
    for bound, i in windows:
        if bound <= best_ratio:
            break
        matcher.set_seq2("\n".join(content_lines[i:i + n]))
        ratio = matcher.ratio()
        # Ties keep the earliest window, as a file-order scan would.
        if ratio > best_ratio or (ratio == best_ratio and 0 <= i < best_i):
            best_ratio, best_i = ratio, i

    if best_i < 0 or best_ratio < threshold:
        return ""

    best = content_lines[best_i:best_i + n]
    # An exactly-anchored window is already the answer; otherwise pad for context.
    if best and best[0] == search_lines[0] and best[-1] == search_lines[-1]:
        return "\n".join(best)
    lo = max(0, best_i - pad)
    hi = min(len(content_lines), best_i + n + pad)
    return "\n".join(content_lines[lo:hi])


# ---------------------------------------------------------------------------
# Elided quotes
# ---------------------------------------------------------------------------

# Phrases that mark a deliberate omission, from Gemini CLI's
# omissionPlaceholderDetector (github.com/google-gemini/gemini-cli, Apache-2.0).
_OMISSION_PHRASES = (
    "rest of",
    "remaining",
    "unchanged",
    "same as before",
    "as above",
    "and so on",
    "etc.",
    "existing code",
    "previous code",
    "no changes",
)

# A CODE line that trails off: "contact_id:..." / "contact = rel...".
# Requires the dots glued to a non-space, non-dot character, which is what
# separates an abbreviation from legitimate Python: `Field(...)`, `Query(...)`,
# a Protocol stub `def f() -> int: ...`, or numpy `a[..., 0]` all have the dots
# preceded by a space, an opening bracket or a comma. A GLUED colon does count:
# `contact_id:...` is a shape models produce, while a stub writes `: ...`.
_GLUED_ELLIPSIS_RE = re.compile(r"[^\s.,(\[{=]\.\.\.\s*$", re.MULTILINE)

# A line that is ONLY "..." means "the rest is unchanged"; aider treats the
# same shape as an elision marker. Legal Python as a stub body, so it costs 2
# false positives across besser/ -- worth it: an edit carrying one can splice
# a second `try:` into an open one and leave a module that fails to import.
_BARE_ELLIPSIS_RE = re.compile(r"^[ 	]*\.\.\.[ 	]*$", re.MULTILINE)


# What an edit refused for an elision may do when the dots are meant.
LITERAL_DOTS_HINT = ("If the dots belong to a text people read, write the character '\u2026' instead of '...'; "
                     "never in code.")

_PROSE_FILES = (".md", ".markdown", ".rst", ".txt")
_COMMENT_LINE_RE = re.compile(r"^\s*(?:# |//|/\*)")
# A line of JSX text: no code punctuation, and the next line closes the element (no statement stands there).
_JSX_TEXT_RE = re.compile(r"^[^{}()\[\]<>=;:]+$")


def _abbreviates(line: str) -> bool:
    return bool(_GLUED_ELLIPSIS_RE.search(line) or _BARE_ELLIPSIS_RE.match(line)) or _omits(line)


# Dots and an omission phrase with nothing but words between them, not `Field(..., description="remaining")`.
_WORDS = r"[\w\s'\u2019()/-]{0,80}"
_PHRASE = "|".join(map(re.escape, _OMISSION_PHRASES))
_DOTS_AND_PHRASE_RE = re.compile(rf"\.\.\.{_WORDS}(?:{_PHRASE})|(?:{_PHRASE}){_WORDS}\.\.\.", re.IGNORECASE)
# The dots of a JS spread or rest of ONE expression: `...remaining,`, `...remaining.map(`, `...(remaining ?? [])`.
# `...rest of the fields` and `...existing code` go on with another word.
_SPREAD_RE = re.compile(r"\.\.\.(?=\(*(?:(?:new|await)\s+)?[\w$]+(?:\.[\w$]+)*"
                        r"(?:\(|\s+as\s+(?:const\b|[A-Z])|\s*(?:(?!\.\.)[^\w\s(]|$)))")
_COMMENT_START_RE = re.compile(r"(?:^|[\s{])(?://|#|/\*|<!--)")


def _omits(line: str) -> bool:
    """Whether ``line`` says it leaves code out: "// ... rest of the code", "{ ...existing code }"."""
    if "..." not in line:
        return False
    start = _COMMENT_START_RE.search(line)
    code, comment = (line[:start.start()], line[start.start():]) if start else (line, "")
    if any(phrase in comment.lower() for phrase in _OMISSION_PHRASES) and (
            "..." in comment or _GLUED_ELLIPSIS_RE.search(code) or _BARE_ELLIPSIS_RE.match(code)):
        return True
    return bool(_DOTS_AND_PHRASE_RE.search(_SPREAD_RE.sub("", code)))


def _is_prose(lines: list[str], index: int, path: str) -> bool:
    """Whether the trailing dots of ``lines[index]`` are punctuation ("Loading books...")."""
    path = path.lower()
    if _BARE_ELLIPSIS_RE.match(lines[index]) or _omits(lines[index]):
        return False
    if path.endswith(_PROSE_FILES) or _COMMENT_LINE_RE.match(lines[index]):
        return True
    following = next((line for line in lines[index + 1:] if line.strip()), "")
    return (path.endswith((".tsx", ".jsx")) and following.lstrip().startswith("</")
            and bool(_JSX_TEXT_RE.match(lines[index])))


def find_elision(text: str) -> tuple[int, str] | None:
    """First line of *text* that abbreviates rather than quotes, or None.

    Returns ``(line_number, line)`` 1-based. Deliberately narrow: calibrated
    over 2,077 files / 400,777 lines of this repo, it flags one prose docstring
    and nothing else. A comment merely STARTING with "..." is not an elision --
    that is this codebase's own continuation style.
    """
    return next(((n, line) for n, line in enumerate(text.splitlines(), 1) if _abbreviates(line)), None)


def added_elision(new_text: str, replaced: str, path: str = "") -> tuple[int, str] | None:
    """First line of *new_text* that abbreviates and is not a line of *replaced* already, or None.

    Prose ending in dots (a comment, JSX text closed on the next line, a text file by ``path``) passes
    only when *new_text* keeps every line of *replaced*: "# other routes..." may stand for those it drops.
    """
    lines, standing = new_text.splitlines(), elided_lines(replaced)
    dropped = _line_counts(replaced) - _line_counts(new_text)
    for index, line in enumerate(lines):
        if _abbreviates(line) and line.strip() not in standing and (dropped or not _is_prose(lines, index, path)):
            return index + 1, line
    return None


def _line_counts(text: str) -> Counter:
    return Counter(line.strip() for line in text.splitlines() if line.strip())


def elided_lines(text: str) -> set[str]:
    """Every elided line in *text*, stripped, for comparing two sides of an edit.

    ``find_elision`` answers "does this abbreviate?"; a rewrite that preserves
    an ellipsis the file already had is legitimate, so the guard needs to know
    *which* lines rather than merely whether any exist.
    """
    return {line.strip() for line in text.splitlines() if _abbreviates(line)}


def occurrence_locations(content: str, old_text: str, limit: int = 10) -> list[str]:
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


def anchored_occurrences(content: str, old_text: str) -> list[int]:
    """Start offsets of ``old_text`` that do not begin inside a line's indentation."""
    out: list[int] = []
    pos = content.find(old_text)
    while pos != -1:
        line_start = content.rfind("\n", 0, pos) + 1
        if pos == line_start or content[line_start:pos].strip():
            out.append(pos)
        pos = content.find(old_text, pos + max(1, len(old_text)))
    return out


def apply_edit(
    content: str,
    old_text: str,
    new_text: str,
    *,
    replace_all: bool = False,
) -> EditOutcome:
    """Apply one ``(old_text, new_text)`` hunk to ``content`` purely in memory.

    Mirrors ``ToolExecutor._modify_file``'s match ladder: exact, typographic
    fallback, line-anchored occurrence check, and ``replace_most_similar_chunk``
    with ``require_unique=True``. Never touches disk.
    """
    old_norm = old_text.replace("\r\n", "\n")
    new_norm = new_text.replace("\r\n", "\n")
    matched_by = "exact"
    effective_old = old_norm
    if effective_old not in content:
        norm_content = content.translate(TYPOGRAPHIC_TRANSLATION)
        norm_old = effective_old.translate(TYPOGRAPHIC_TRANSLATION)
        idx = norm_content.find(norm_old)
        if idx >= 0:
            effective_old = content[idx:idx + len(effective_old)]
            matched_by = "typographic"

    completed = replacement_spans(content, new_norm)
    # A pure re-indent inserts nothing to replay, and its old text always reads like its new one.
    reindents = ([line.strip() for line in effective_old.split("\n")]
                 == [line.strip() for line in new_norm.split("\n")])
    starts = [
        i for i in anchored_occurrences(content, effective_old)
        if reindents or not any(lo <= i and i + len(effective_old) <= hi for lo, hi in completed)
    ]
    indent_shifted = not starts and effective_old in content
    occurrences = len(starts)
    if occurrences:
        if occurrences > 1 and not replace_all:
            return EditOutcome(
                content=None,
                matched_old_text=effective_old,
                completed_spans=completed,
                indent_shifted=indent_shifted,
                ambiguous_exact_locations=tuple(occurrence_locations(content, effective_old)),
            )
        new_content = content
        for i in (reversed(starts) if replace_all else starts[:1]):
            new_content = new_content[:i] + new_norm + new_content[i + len(effective_old):]
        return EditOutcome(
            content=new_content,
            matched_by=matched_by,
            replacements=occurrences if replace_all else 1,
            matched_old_text=effective_old,
            completed_spans=completed,
        )

    try:
        new_content = replace_most_similar_chunk(
            content, effective_old, new_norm, completed, require_unique=True,
        )
    except AmbiguousEdit:
        return EditOutcome(
            content=None,
            matched_old_text=effective_old,
            completed_spans=completed,
            indent_shifted=indent_shifted,
            ambiguous_flexible=True,
        )
    if new_content is None:
        return EditOutcome(
            content=None,
            matched_old_text=effective_old,
            completed_spans=completed,
            indent_shifted=indent_shifted,
        )
    return EditOutcome(
        content=new_content,
        matched_by="flexible",
        replacements=1,
        matched_old_text=effective_old,
        completed_spans=completed,
    )
