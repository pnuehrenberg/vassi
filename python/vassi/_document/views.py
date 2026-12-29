"""The two views of a worked prompt.

A prompt is one file with two readers: an AI agent that `vassi document` prints it
for, and a person who reads it as a guide on the documentation site. Both see the
same text, except for the parts between ``<!-- agent-only -->`` and
``<!-- /agent-only -->``, which the site leaves out. Each marker is a line of its own,
starts in the first column, and stands outside of code blocks. A file has no other HTML
comments: a misspelled marker would show the part for the agent on the site.
"""

from __future__ import annotations

import re

_OPENING = "<!-- agent-only -->"
_CLOSING = "<!-- /agent-only -->"
_COMMENT = re.compile(r"<!--")
_CODE_FENCE = re.compile(r" *(?:```|~~~)")


def agent_view(text: str) -> str:
    """The text of a prompt for an AI agent: all of it, without the marker lines.

    Raises:
        ValueError: If a marker is malformed or has no partner.
    """
    return _without_markers(text, keep_agent_only=True)


def site_view(text: str) -> str:
    """The text of a prompt for the site: without the agent-only parts.

    Raises:
        ValueError: If a marker is malformed or has no partner.
    """
    return _without_markers(text, keep_agent_only=False)


def _without_markers(text: str, *, keep_agent_only: bool) -> str:
    kept: list[str] = []
    opened_at: int | None = None
    in_code = False
    after_removed = False
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        if _COMMENT.search(line):
            opened_at = _next_opened_at(line.rstrip("\n"), number, opened_at, in_code)
            after_removed = True
            continue
        if _CODE_FENCE.match(line):
            in_code = not in_code
        if opened_at is not None and not keep_agent_only:
            continue
        # The blank lines on both sides of what is gone become one.
        if after_removed and not line.strip() and (not kept or not kept[-1].strip()):
            continue
        after_removed = False
        kept.append(line)
    if opened_at is not None:
        raise ValueError(f"line {opened_at}: {_OPENING} is never closed")
    return "".join(kept)


def _next_opened_at(
    marker: str, number: int, opened_at: int | None, in_code: bool
) -> int | None:
    """The line of the marker that is open after this one, or an error."""
    if marker not in (_OPENING, _CLOSING):
        raise ValueError(
            f"line {number}: {marker!r} is not a marker; write {_OPENING} or"
            + f" {_CLOSING} on its own line, from the first column"
        )
    if in_code:
        raise ValueError(f"line {number}: {marker} in a code block")
    if marker == _CLOSING:
        if opened_at is None:
            raise ValueError(f"line {number}: {marker} closes nothing")
        return None
    if opened_at is not None:
        raise ValueError(
            f"line {number}: {marker} inside the part that starts on line {opened_at}"
        )
    return number
