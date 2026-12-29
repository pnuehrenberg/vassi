"""Tests for vassi._document.render."""

from __future__ import annotations

import re

import pytest

from vassi._document import introspect, render

_COUNTS = re.compile(r"([\d,]+) words, ([\d,]+) characters")


def _marker_lines(framed: str) -> tuple[str, str]:
    lines = framed.splitlines()
    return lines[0], lines[-1]


def _payload(line: str) -> str:
    """A marker line with its marker stripped: what that line tells a reader."""
    return line.split(": ", 1)[1]


@pytest.mark.parametrize(
    "src,expected",
    [
        (
            ":class:`~vassi.postural_features.common.Segment`",
            "vassi.postural_features.common.Segment",
        ),
        (
            ":meth:`~vassi.containers.group.Group.predict`",
            "vassi.containers.group.Group.predict",
        ),
        (":class:`int`", "int"),
        (":class:`np.uint8 <numpy.uint8>`", "np.uint8"),
        (":term:`cardinality <Cardinality>`", "cardinality"),
        ("plain text, no roles", "plain text, no roles"),
    ],
)
def test_normalize_roles(src: str, expected: str) -> None:
    assert render.normalize_roles(src) == expected


def test_render_entry_has_path_signatures_and_docstring():
    entry = introspect.entry_for("vassi.containers.group.Group.with_predictions")
    text = render.render_entry(entry)
    assert "vassi.containers.group.Group.with_predictions" in text
    # both overloads present
    assert text.count("with_predictions(") == 2
    # no raw role markup leaks through
    assert ":class:`" not in text


def test_unique_entries_dedupes_and_recurses():
    module = introspect.entry_for("vassi.postural_features.common")
    entries = render.unique_entries([module, module])  # duplicate input
    paths = [entry.dotted_path for entry in entries]
    # BaseSegment appears once despite the module being passed twice
    assert paths.count("vassi.postural_features.common.BaseSegment") == 1
    # recursion reached a method on that class
    assert "vassi.postural_features.common.BaseSegment.cardinality" in paths


def test_unique_entries_shares_a_seen_set_across_calls():
    module = introspect.entry_for("vassi.postural_features.common")
    cls = introspect.entry_for("vassi.postural_features.common.BaseSegment")
    seen: set[str] = set()
    _ = render.unique_entries([module], seen=seen)
    assert render.unique_entries([cls], seen=seen) == []


def test_index_keeps_signatures_and_first_sentence_only():
    entry = introspect.entry_for("vassi.containers.dataset.Dataset.from_view")
    text = render.render_entry(entry, index=True)
    assert "from_view(view: TimestampedView" in text  # the signature survives whole
    assert text.endswith("\nCreate a dataset from a timestamped view.")
    assert "Raises:" not in text  # everything below the first sentence is cut


def test_index_keeps_the_kind_that_tells_container_from_leaf():
    module = introspect.entry_for("vassi.containers.scoring")
    assert render.render_entry(module, index=True).startswith(
        "module vassi.containers.scoring"
    )
    cls = introspect.entry_for("vassi.postural_features.common.BaseSegment")
    assert render.render_entry(cls, index=True).startswith(
        "class vassi.postural_features.common.BaseSegment"
    )


def test_a_class_header_names_the_bases_in_call_form():
    # The members below carry the base's path; the header is what says why, and
    # names the target to pull for the base's own page.
    cls = introspect.entry_for("vassi.trajectory.Schema")
    assert render.render_entry(cls, index=True).startswith(
        "class vassi.trajectory.Schema(vassi.columnar_store.Schema)"
    )


def test_a_class_header_without_bases_is_the_bare_path():
    cls = introspect.entry_for("vassi.postural_features.common.BaseSegment")
    assert render.render_entry(cls, index=True).startswith(
        "class vassi.postural_features.common.BaseSegment\n"
    )


def test_render_entries_numbers_each_entry_against_the_total():
    entries = render.unique_entries(
        [introspect.entry_for("vassi.containers.scoring", recurse=True)]
    )
    text = render.render_entries(entries, index=True)
    assert text.startswith("[1/3] module vassi.containers.scoring")
    assert "[3/3] vassi.containers.scoring.f1_score" in text


def test_render_entries_continues_a_numbering_it_did_not_start():
    entries = render.unique_entries(
        [introspect.entry_for("vassi.containers.scoring", recurse=True)]
    )
    text = render.render_entries(entries, index=True, first=7, total=20)
    assert "[7/20] module vassi.containers.scoring" in text
    assert "[9/20] vassi.containers.scoring.f1_score" in text


def test_frame_counts_exactly_and_says_where_the_count_stops():
    framed = render.frame("one two three", entries=2)
    opening, closing = _marker_lines(framed)
    assert opening.startswith("vassi-document: 2 entries, 3 words, 13 characters")
    assert closing.startswith("vassi-document-end: 2 entries, 3 words, 13 characters")
    # the counts exclude the marker lines themselves, and say so
    assert "between the marker lines" in _payload(opening)
    assert "one two three" in framed


def test_frame_reads_naturally_at_one_and_at_none():
    assert render.frame("word", entries=1).startswith("vassi-document: 1 entry, ")
    assert "no symbol pages" in render.frame("word", entries=0)


def test_both_marker_lines_carry_the_same_totals_and_the_same_check():
    # A harness that truncates keeps one end or the other, so whichever line
    # survives is the only one the reader gets and has to carry the whole check.
    opening, closing = _marker_lines(render.frame("one two three", entries=2))
    assert _payload(opening) == _payload(closing)
    # and the check travels with the counts on each line: counts alone leave a
    # reader holding numbers with no rule to apply to them
    totals, check = _payload(opening).split(". ", 1)
    assert "3 words, 13 characters" in totals
    assert check.strip()


def test_neither_marker_line_defers_its_check_to_the_other():
    # A check that needs both lines fails in the case it exists to catch, since
    # a cut takes one of them with it.
    for line in _marker_lines(render.frame("one two three", entries=2)):
        assert render.MARKER not in _payload(line)


def test_either_marker_line_alone_states_the_totals_of_the_body():
    body = " ".join(f"word{number}" for number in range(400))
    for line in _marker_lines(render.frame(body, entries=3)):
        counts = _COUNTS.search(line)
        assert counts is not None
        words, characters = (int(group.replace(",", "")) for group in counts.groups())
        assert (words, characters) == (len(body.split()), len(body))


def test_the_frame_never_asks_for_the_last_page_number():
    # Truncation that keeps the tail keeps the last page marker with it, so
    # `[n/n]` reads correct on a bundle that lost most of its pages.
    for line in _marker_lines(render.frame("one two three", entries=2)):
        assert "numbered" not in line
        # the rule in both the form it would be written in and the form this
        # bundle would render it as
        assert "[n/n]" not in line
        assert "[2/2]" not in line


# One member of each kind, built from the same entry: the return type its stub
# declares, the header it opens on, and whether its signature follows. The two
# property rows are the pair that matters here, one with a declared return
# type and one without.
_KIND_RENDERINGS = [
    pytest.param(
        "property", "int", "property page.Thing.member -> int", False, id="property"
    ),
    pytest.param(
        "property", None, "property page.Thing.member", False, id="property-untyped"
    ),
    pytest.param(
        "staticmethod", "int", "staticmethod page.Thing.member", True, id="staticmethod"
    ),
    pytest.param(
        "classmethod", "int", "classmethod page.Thing.member", True, id="classmethod"
    ),
    pytest.param("method", "int", "page.Thing.member", True, id="method"),
    pytest.param("function", "int", "page.Thing.member", True, id="function"),
]


@pytest.mark.parametrize("kind,returns,header,signature", _KIND_RENDERINGS)
def test_a_member_renders_the_kind_and_the_call_form_it_has(
    kind: str, returns: str | None, header: str, signature: bool
) -> None:
    entry = introspect.Entry(
        dotted_path="page.Thing.member",
        kind=kind,
        signatures=["member(self) -> int"],
        returns=returns,
        docstring="A member.",
    )
    text = render.render_entry(entry)
    assert text.startswith(f"{header}\n")
    assert ("member(self) -> int" in text) is signature


def test_a_property_page_opens_on_its_path_and_the_type_it_returns() -> None:
    entry = introspect.entry_for("vassi.trajectory.Schema.timestamp_key")
    assert render.render_entry(entry, index=True).startswith(
        "property vassi.trajectory.Schema.timestamp_key -> str | None\n"
    )
