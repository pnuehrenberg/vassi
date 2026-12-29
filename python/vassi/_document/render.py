"""Render parsed Entry objects into the plain-text bundle.

rST roles are normalized for a linkless medium: a tilde role expands to its
full dotted path (a leaf name would be ambiguous without a hyperlink, and the
full path doubles as a re-callable document() target), an explicit
``text <target>`` keeps its display text, and a plain target passes through.

Every entry header carries its position as ``[i/total]``, and the whole bundle
sits between two ``vassi-document`` marker lines. The tools in which an AI agent
runs cut the output of a command at a limit that this process does not know. The
marker lines let the agent detect the cut. The start or the end of the text can be
missing, depending on the tool. Both lines therefore state the same totals and the
same check, and one of them is enough. The numbers of the pages do not show a cut: the
last page has its number even if the start is missing, and a guide has no numbers.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence

from .introspect import Entry, first_sentence

_ROLE = re.compile(r":[a-zA-Z_+-]+:`([^`]+)`")


def normalize_roles(text: str) -> str:
    """Rewrite rST cross-reference roles to plain text for the bundle."""

    def repl(match: re.Match[str]) -> str:
        payload = match.group(1)
        if "<" in payload and payload.endswith(">"):
            return payload.split("<", 1)[0].strip()
        if payload.startswith("~"):
            return payload[1:]
        return payload

    return _ROLE.sub(repl, text)


# Entries are separated by a blank line, not a drawn rule. Each one opens with
# its own bracketed number at the start of a line, which marks the boundary
# whether the entry is a few lines of index or a page of prose; a rule on top of
# that is one more thing to read for nothing.
_ENTRY_SEP = "\n\n"


# The kinds whose recorded signature is a call form the reader cannot write. A
# property is read through attribute access, and its header states the return
# type in place of the ``(self)`` its stub declares. That header is the one
# place a property's type is published, because the prose omits the type under
# the rule that the renderer shows it. A constant is uncalled as well and is
# excluded here, because the declaration recorded as its signature is what its
# page prints.
_UNCALLED_KINDS = frozenset({"property"})

# The kinds a header names ahead of the path. A path alone reads as the
# method, function or constant it usually is. Every uncalled kind is named
# too, since its header states the kind before the type.
_NAMED_KINDS = _UNCALLED_KINDS | {"module", "class", "staticmethod", "classmethod"}


def _header(entry: Entry, number: str) -> str:
    """The entry's opening line: its position, its kind, and its path.

    The kind is what tells a reader whether the page is a container worth
    indexing or a leaf worth pulling whole, and, for a leaf, how to reach it:
    a property is read, and a static or class method is called on the class. A
    class names its bases in call form, which says both where the members
    carrying another class's path came from and what to pull to read that
    class on its own. A property closes on the return type its stub declares.
    """
    if entry.kind == "class" and entry.bases:
        return f"{number}class {entry.dotted_path}({', '.join(entry.bases)})"
    if entry.kind not in _NAMED_KINDS:
        return f"{number}{entry.dotted_path}"
    named = f"{number}{entry.kind} {entry.dotted_path}"
    if entry.kind in _UNCALLED_KINDS and entry.returns is not None:
        return f"{named} -> {entry.returns}"
    return named


def render_entry(entry: Entry, *, index: bool = False, number: str = "") -> str:
    """Render a single Entry: header, signatures, then its documentation.

    A property does not render a signature block.

    Under ``index`` the documentation is cut to its first sentence and the
    signatures are kept whole, which is the part a caller cannot infer.
    """
    lines: list[str] = [_header(entry, number)]
    if entry.kind not in _UNCALLED_KINDS:
        lines.extend(f"    {sig}" for sig in entry.signatures)
    if index:
        summary = normalize_roles(first_sentence(entry.docstring))
        if summary:
            lines.append(summary)
    elif entry.docstring:
        lines.append("")
        lines.append(normalize_roles(entry.docstring.strip()))
    return "\n".join(lines)


def _flatten(entry: Entry) -> Iterable[Entry]:
    yield entry
    for member in entry.members:
        yield from _flatten(member)


def unique_entries(
    entries: Iterable[Entry], seen: set[str] | None = None
) -> list[Entry]:
    """Flatten entries to full depth, in order, dropping repeated paths.

    Pass a shared ``seen`` set across calls to de-duplicate across separate
    targets, so a class already listed by its module is not listed again.
    """
    if seen is None:
        seen = set()
    out: list[Entry] = []
    for top in entries:
        for entry in _flatten(top):
            if entry.dotted_path in seen:
                continue
            seen.add(entry.dotted_path)
            out.append(entry)
    return out


def render_entries(
    entries: Sequence[Entry],
    *,
    index: bool = False,
    whole: Collection[str] = (),
    first: int = 1,
    total: int | None = None,
) -> str:
    """Render a de-duplicated run of entries, each numbered ``[i/total]``.

    ``whole`` contains the paths of the entries that ``index`` does not shorten.

    ``first`` and ``total`` place the run inside a larger bundle, so numbering
    stays continuous across several targets rendered separately.
    """
    if total is None:
        total = len(entries)
    return _ENTRY_SEP.join(
        render_entry(
            entry,
            index=index and entry.dotted_path not in whole,
            number=f"[{first + offset}/{total}] ",
        )
        for offset, entry in enumerate(entries)
    )


# Both marker lines start with this, so a bundle on disk can be checked with
# `tail -1` or a grep rather than by reading it.
MARKER = "vassi-document"
END_MARKER = f"{MARKER}-end"


def _plural(count: int, noun: str, plural: str | None = None) -> str:
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {plural or noun + 's'}"


def _totals(body: str, entries: int) -> str:
    # Say what the counts cover. They exclude the marker lines themselves, so a
    # reader who measures the saved file finds more than the count claims, and
    # would read the excess as damage unless told where the count stops.
    counted = (
        f"{_plural(len(body.split()), 'word')}, "
        f"{_plural(len(body), 'character')} between the marker lines"
    )
    if not entries:
        return f"{counted}; no symbol pages"
    return f"{_plural(entries, 'entry', 'entries')}, {counted}"


# The check both marker lines carry, and the one the task map teaches.
CHECK = (
    "Compare these counts against what reached you: anything less means this "
    "copy was cut off in transit."
)


def frame(body: str, entries: int) -> str:
    """Wrap a rendered body in the marker lines that make it checkable.

    Every count is measured, not estimated, and covers ``body`` alone. The
    check is one-way by design: a copy that arrives short is provably partial,
    while one that arrives whole is only unproven, since nothing here can see
    what the reader's harness did to the text in between.
    """
    marked = f"{_totals(body, entries)}. {CHECK}"
    return f"{MARKER}: {marked}\n\n{body}\n\n{END_MARKER}: {marked}"
