"""Tests of the table, the filters and the order with which the page opens."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vassi.review._project import Project
from vassi.review._session import Session, build_session
from vassi.review._view import Selection


@pytest.fixture
def session(tracks_file: Path, observations_file: Path, tmp_path: Path) -> Session:
    other = tmp_path / "other.csv"
    _ = other.write_text(observations_file.read_text())
    files = {"labels": observations_file, "other": other}
    return build_session(None, tracks_file, files, None)


def test_the_command_and_python_choose_the_same_rows(session: Session) -> None:
    assert session.view() is None
    session.start_with(
        "other",
        {
            "score": (None, 0.6),
            "start": (20, None),
            "stop": (39, 39),
            "category": ["chase", "approach"],
            "actor": [0],
        },
        {"group": "asc", "start": "desc"},
    )
    given = session.view()
    filters = ["category=chase", "score=..0.6", "actor=0", "start=20..", "stop=39"]
    order = ["group", "start:desc"]
    session.start_with_texts("other", [*filters, "category=approach"], order)
    assert session.view() == given
    view = session.view()
    assert view is not None
    categories = session.tables["other"].column("category")["categories"]
    assert view == {
        "table": "other",
        "filters": {
            "score": {"type": "range", "lower": None, "upper": 0.6},
            "start": {"type": "range", "lower": 20, "upper": None},
            "stop": {"type": "range", "lower": 39, "upper": 39},
            "category": {
                "type": "values",
                "selected": [categories.index("chase"), categories.index("approach")],
            },
            "actor": {"type": "values", "selected": [0]},
        },
        "order": [
            {"key": "group", "descending": False},
            {"key": "start", "descending": True},
        ],
    }


def test_the_first_table_is_the_default(session: Session) -> None:
    session.start_with(None, {}, {"duration": "asc"})
    view = session.view()
    assert view is not None
    assert view["table"] == "labels"
    assert view["order"] == [{"key": "duration", "descending": False}]


@pytest.mark.parametrize(
    ("table", "filters", "sort", "message"),
    [
        ("none", [], [], "table none is not open. The tables are labels, other"),
        (None, ["category"], [], "'category' is not a filter such as category=attack"),
        (None, ["behavior=chase"], [], "labels does not have the column 'behavior'"),
        (
            None,
            ["category=bite"],
            [],
            "does not contain 'bite'. Its values are .*chase",
        ),
        (None, ["actor=9"], [], "the column actor does not contain '9'"),
        (None, ["score=high"], [], "'high' is not a number or a range"),
        (None, ["score=(None)"], [], "is not a number or a range"),
        (None, ["score=.."], [], "'..' is not a number or a range"),
        (None, ["score=2..1"], [], "the limits of score are not a range"),
        (None, ["score=nan"], [], "the limits of score are not a range"),
        (None, ["score=1..", "score=..2"], [], "the column score has two ranges"),
        (None, [], ["behavior"], "labels does not have the column 'behavior'"),
        (None, [], ["start", "start:desc"], "the column start sorts the table twice"),
    ],
)
def test_wrong_options_are_explained(
    session: Session,
    table: str | None,
    filters: list[str],
    sort: list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        session.start_with_texts(table, filters, sort)


@pytest.mark.parametrize("selection", [[1, 5], (1,), (1, 2, 3), ("a", 1), "1"])
def test_numbers_need_a_tuple_with_limits(
    session: Session, selection: Selection
) -> None:
    with pytest.raises(TypeError, match="score is a column of numbers"):
        session.start_with(None, {"score": selection}, {})


def test_a_single_string_is_not_a_list_of_values(session: Session) -> None:
    with pytest.raises(TypeError, match=r"needs a list, .*'chase'. Pass \['chase'\]"):
        session.start_with(None, {"category": "chase"}, {})


def test_options_need_a_table() -> None:
    with pytest.raises(ValueError, match="open a table"):
        build_session(None, None, None, None).start_with(None, {}, {"start": "asc"})


def test_labels_can_change_after_the_start(session: Session) -> None:
    session.start_with(None, {"category": ["chase", "approach"]}, {})
    table = session.tables["labels"]
    session.change("labels", lambda labels: labels.set_value(2, "category", "bite"))
    session.change("labels", lambda labels: labels.remove_label("category", "approach"))
    view = session.view()
    assert view is not None
    chase = table.column("category")["categories"].index("chase")
    assert view["filters"] == {"category": {"type": "values", "selected": [chase]}}


def test_other_files_open_without_the_options(session: Session) -> None:
    session.start_with(None, {"category": ["chase"]}, {})
    session.open(session.project)
    assert session.view() is not None
    session.open(Project())
    assert session.view() is None


def test_limits_can_be_numbers_of_numpy(session: Session) -> None:
    limits = (np.int64(20), np.float32(60))
    session.start_with(None, {"start": limits}, {})  # pyright: ignore[reportArgumentType]
    view = session.view()
    assert view is not None
    assert view["filters"] == {"start": {"type": "range", "lower": 20, "upper": 60}}
