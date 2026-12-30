import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests._links import require_links
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.doc_fixtures.containers import annotated_predicted_dataset_two_cages
from vassi.review import _observations
from vassi.review._observations import Observations, Value
from vassi.review._project import (
    Project,
    ProjectChanges,
    list_videos,
    match_videos,
)
from vassi.review._session import (
    Session,
    StaleTableError,
    UnsavedEditsError,
    VideoFiles,
    build_session,
    load_table,
)
from vassi.review._tables import (
    LEADING_COLUMNS,
    label_column,
    read_table,
    with_columns,
    write_table,
)
from vassi.review._tracks import Tracks
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

from .conftest import OBSERVATIONS, write_tracks


def tracks_from_dyads(path: Path) -> Tracks:
    return Tracks.from_dataset(Dataset.from_file(path, element_type="dyad"))


def save(observations: Observations, path: Path) -> None:
    write_table(observations.remaining(), path)
    observations.mark_saved()


@pytest.mark.parametrize("load", [Tracks.from_file, tracks_from_dyads])
def test_window_has_nan_where_an_individual_is_not_tracked(
    tracks_file: Path, load: Callable[[Path], Tracks]
) -> None:
    tracks = load(tracks_file)
    window = tracks.window("one", "pose", -2, 12)
    assert window.shape == (3, 15, 3, 2)
    assert np.isnan(window[0, :2]).all()
    np.testing.assert_allclose(window[0, 2:, 0, 0], np.arange(20, 33))
    assert np.isnan(window[2, :12]).all()
    np.testing.assert_allclose(window[2, 12:, 1], [[238, 90], [239, 90], [240, 90]])


def test_times_in_seconds_become_timestamps(tmp_path: Path) -> None:
    tracks = Tracks.from_file(write_tracks(tmp_path / "t.arrow", timestep=0.04))
    file = tmp_path / "seconds.csv"
    _ = file.write_text(
        "group,actor,recipient,category,start,stop\none,0,1,chase,0.8,1.563\n"
    )
    table = load_table(file, tracks).observations.table
    assert (table.start.tolist(), table.stop.tolist()) == ([20], [39])
    # The times count from the same point in time as those of the tracks.
    later = Tracks.from_file(
        write_tracks(tmp_path / "later.arrow", timestep=0.04, offset=0.41)
    )
    table = load_table(file, later).observations.table
    first = later.groups["one"][0].first
    assert (table.start.tolist(), table.stop.tolist()) == ([first + 10], [first + 29])
    with pytest.raises(ValueError, match="open the tracks"):
        _ = load_table(file, None)


def test_whole_numbers_are_timestamps(tmp_path: Path) -> None:
    """The rule of `with_annotations`, for files and for tables from Python."""
    tracks = Tracks.from_file(write_tracks(tmp_path / "t.arrow", timestep=0.04))
    file = tmp_path / "labels.csv"
    _ = file.write_text("group,actor,category,start,stop\none,0,chase,20.0,39.0\n")
    given = read_table(file)
    assert isinstance(given, IntervalTable)
    for source in (file, given):
        loaded = load_table(source, tracks)
        assert loaded.observations.table.start.tolist() == [20]
        assert not loaded.converted
    times = with_columns(given, {"start": np.array([0.8]), "stop": np.array([1.56])})
    loaded = load_table(times, tracks)
    assert loaded.observations.table.start.tolist() == [20]
    assert loaded.converted


def test_edited_table_survives_saving(observations_file: Path, tmp_path: Path) -> None:
    observations = load_table(observations_file, None).observations
    observations.set_value(0, "category", "bite")
    observations.set_value(1, "stop", 70)
    observations.set_value(2, "score", 1)
    observations.add_column("valid", "checkbox")
    observations.set_value(3, "valid", "True")
    observations.add_column("comment", "text")
    observations.set_value(3, "comment", "too short, see video")
    for name in ("edited.csv", "edited.arrow"):
        save(observations, tmp_path / name)
        table = load_table(tmp_path / name, None).observations
        assert table.table.stop.tolist() == [39, 70, 80, 99]
        assert table.column("score")["values"] == [0.5, 0.9, 1.0, 0.75]
        for key, expected in {
            "valid": "True",
            "comment": "too short, see video",
        }.items():
            column = table.column(key)
            assert column["categories"][int(column["values"][3])] == expected
        category = table.column("category")
        assert category["categories"][int(category["values"][0])] == "bite"


def test_edits_are_compared_with_the_saved_table(
    observations_file: Path, tmp_path: Path
) -> None:
    observations = load_table(observations_file, None).observations
    observations.set_value(0, "category", "bite")
    assert observations.edited
    _ = observations.revert(0, 0)
    assert not observations.edited
    observations.set_value(0, "category", "bite")
    save(observations, tmp_path / "saved.csv")
    assert not observations.edited
    _ = observations.revert(0, 0)
    assert observations.edited
    save(observations, tmp_path / "saved.csv")
    observations.add_column("valid", "checkbox")
    assert observations.edited


def test_deleted_rows_are_left_out_of_the_file(
    observations_file: Path, tmp_path: Path
) -> None:
    observations = load_table(observations_file, None).observations
    observations.set_value(0, "stop", 41)
    observations.set_value(2, "stop", 81)
    observations.set_deleted(1, deleted=True)
    assert observations.edited
    assert observations.remaining().stop.tolist() == [41, 81, 99]
    observations.set_deleted(1, deleted=False)
    assert observations.remaining().stop.tolist() == [41, 59, 81, 99]
    observations.set_deleted(1, deleted=True)
    save(observations, tmp_path / "saved.csv")
    # The rows of the table are those of the file. The history belongs to the same
    # observations.
    assert not observations.edited
    assert not observations.deleted
    assert read_table(tmp_path / "saved.csv").column("stop").tolist() == [41, 81, 99]
    assert list(observations.history) == [0, 1]
    _ = observations.revert(1, 0)
    assert observations.table.stop.tolist() == [41, 80, 99]
    with pytest.raises(ValueError, match="does not have a row 3"):
        observations.set_deleted(3, deleted=True)


def edit(session: Session, name: str = "labels") -> None:
    """Every kind of change."""
    session.change(name, lambda table: table.set_value(0, "category", "bite"))
    session.change(name, lambda table: table.set_value(0, "stop", 41))
    session.change(name, lambda table: table.add_column("valid", "checkbox"))
    session.change(name, lambda table: table.add_column("comment", "text"))
    session.change(name, lambda table: table.set_value(1, "comment", "late"))
    session.change(name, lambda table: table.set_deleted(2, deleted=True))


def test_unsaved_edits_are_restored_in_the_next_session(
    observations_file: Path,
) -> None:
    project = Project(observations={"labels": observations_file})
    first = Session(project, None, {})
    assert first.backup_time("labels") is None
    edit(first)
    second = Session(project, None, {})
    assert first.backup_time("labels") is None
    assert second.backup_time("labels") is not None
    # Edits before the decision do not replace the backup.
    second.change("labels", lambda table: table.set_value(3, "stop", 98))
    assert second.backup_time("labels") is not None
    second.restore_backup("labels", second.backup_time("labels"), discard=["labels"])
    before, after = first.tables["labels"], second.tables["labels"]
    assert after.columns() == before.columns()
    assert (after.history, after.deleted, after.edited) == (before.history, {2}, True)
    assert second.backup_time("labels") is None
    # The restored edits are not lost if this session ends, too.
    third = Session(project, None, {})
    third.restore_backup("labels", third.backup_time("labels"))
    assert third.tables["labels"].columns() == before.columns()
    third.change("labels", revert_first)
    assert third.tables["labels"].value(0, "category") == "chase"


def revert_first(table: Observations) -> None:
    _ = table.revert(0, 0)


def rows_of(session: Session) -> list[list[Value]]:
    """The values of a table, independent of the codes of its labels."""
    table = session.tables["labels"]
    keys = sorted(table.table.columns)
    return [[table.value(row, key) for key in keys] for row in range(len(table.table))]


def test_backup_belongs_to_the_saved_file(
    observations_file: Path, tmp_path: Path
) -> None:
    session = Session(Project(observations={"labels": observations_file}), None, {})
    edit(session)
    session.save_table("labels", tmp_path / "saved.csv")
    assert Session(session.project, None, {}).backup_time("labels") is None
    # The same edits as in the file do not need a backup.
    session.change("labels", revert_first)
    assert Session(session.project, None, {}).backup_time("labels") is not None
    session.change("labels", lambda table: table.set_value(0, "category", "bite"))
    session.change("labels", lambda table: table.set_value(0, "stop", 41))
    assert Session(session.project, None, {}).backup_time("labels") is None

    session.change("labels", revert_first)
    session.change("labels", lambda table: table.set_deleted(1, deleted=True))
    other = Session(session.project, None, {})
    other.restore_backup("labels", other.backup_time("labels"))
    assert rows_of(other) == rows_of(session)
    assert other.tables["labels"].remaining().stop.tolist() == [39, 99]


def test_backup_with_both_boundaries_after_the_old_ones(
    observations_file: Path,
) -> None:
    project = Project(observations={"labels": observations_file})
    session = Session(project, None, {})
    session.change("labels", lambda table: table.set_value(0, "stop", 60))
    session.change("labels", lambda table: table.set_value(0, "start", 50))
    session.change("labels", lambda table: table.set_value(0, "score", float("nan")))
    other = Session(project, None, {})
    other.restore_backup("labels", other.backup_time("labels"))
    assert rows_of(other)[0][-2:] == [50, 60]
    assert np.isnan(other.tables["labels"].table.column("score")[0])


def test_backup_is_not_offered_for_other_data(observations_file: Path) -> None:
    project = Project(observations={"labels": observations_file})
    edit(Session(project, None, {}))
    session = Session(project, None, {})
    session.discard_backup("labels", session.backup_time("labels"))
    assert session.backup_time("labels") is None
    assert Session(project, None, {}).backup_time("labels") is None
    edit(Session(project, None, {}))
    _ = observations_file.write_text(OBSERVATIONS.replace("0.25", "0.35"))
    assert Session(project, None, {}).backup_time("labels") is None


def test_tables_from_python_have_backups(observations_file: Path) -> None:
    table = read_table(observations_file)
    edit(Session(Project(), None, {"given": table}), "given")
    session = Session(Project(), None, {"given": read_table(observations_file)})
    assert session.backup_time("given") is not None


def test_edits_work_without_a_place_for_backups(
    observations_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = tmp_path / "blocked"
    _ = blocked.write_text("")
    monkeypatch.setenv("XDG_STATE_HOME", str(blocked))
    session = Session(Project(observations={"labels": observations_file}), None, {})
    edit(session)
    assert session.tables["labels"].edited
    assert session.backup_time("labels") is None


def test_unused_labels_are_removed(observations_file: Path) -> None:
    observations = load_table(observations_file, None).observations
    labels = [observations.value(row, "category") for row in range(4)]
    observations.set_value(0, "category", "aggression")
    observations.set_value(0, "category", "bite")
    observations.remove_label("category", "aggression")
    assert "aggression" not in observations.column("category")["categories"]
    assert [observations.value(row, "category") for row in range(4)] == [
        "bite",
        *labels[1:],
    ]
    with pytest.raises(ValueError, match="bite is still used"):
        observations.remove_label("category", "bite")
    with pytest.raises(ValueError, match="does not have the label aggression"):
        observations.remove_label("category", "aggression")
    with pytest.raises(ValueError, match="does not have the label 1"):
        observations.remove_label("start", "1")
    # An edit can be taken back to a label that was removed.
    observations.set_value(0, "category", str(labels[1]))
    observations.remove_label("category", "bite")
    _ = observations.revert(0, 2)
    assert observations.value(0, "category") == "bite"


def test_invalid_edits_leave_the_table_unchanged(observations_file: Path) -> None:
    observations = load_table(observations_file, None).observations
    before = observations.columns()
    for row, key, value in ((0, "start", 1000), (0, "start", "x"), (9, "start", 1)):
        with pytest.raises(ValueError):  # noqa: PT011
            observations.set_value(row, key, value)
    assert observations.columns() == before


def test_values_that_do_not_fit_are_refused(observations_file: Path) -> None:
    observations = load_table(observations_file, None).observations
    with pytest.raises(ValueError, match="whole numbers only"):
        observations.set_value(0, "recipient", 0.5)
    with pytest.raises(ValueError, match="already has a column score"):
        observations.add_column("score", "text")
    for key in ("group", "actor"):
        with pytest.raises(ValueError, match="cannot be changed"):
            observations.set_value(0, key, "2")


def test_columns_that_vassi_computes_cannot_be_changed(
    observations_file: Path,
) -> None:
    dataset = annotated_predicted_dataset_two_cages().discretize()
    tables = Session(Project(), dataset, {}).tables.values()
    computed = {
        key: table
        for table in tables
        for key in set(table.table.columns) - set(LEADING_COLUMNS)
    }
    assert len(computed) == 4
    for key, table in computed.items():
        with pytest.raises(ValueError, match=f"the column {key} cannot be changed"):
            table.set_value(0, key, table.value(1, key))
        # Nobody could write into a new column with this name.
        with pytest.raises(ValueError, match=f"vassi computes the column {key}"):
            load_table(observations_file, None).observations.add_column(key, "text")


def test_backup_with_edits_of_a_computed_column(
    observations_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "mean_probability"
    given = {"given": read_table(observations_file).with_column(key, np.full(4, 0.5))}
    with monkeypatch.context() as context:
        context.setattr(_observations, "READ_ONLY_COLUMNS", ())
        first = Session(Project(), None, given)
        first.change("given", lambda table: table.set_value(0, key, 0.7))
    session = Session(Project(), None, given)
    session.restore_backup("given", session.backup_time("given"))
    session.save_table("given", tmp_path / "saved.arrow")
    saved = read_table(tmp_path / "saved.arrow")
    assert saved.column(key).tolist() == [0.7, 0.5, 0.5, 0.5]
    table = session.tables["given"]
    assert table.revert(0, 0) == [key]
    assert table.value(0, key) == 0.5


def test_table_without_actor_is_an_error(tmp_path: Path) -> None:
    file = tmp_path / "table.csv"
    _ = file.write_text("group,category,start,stop\none,chase,1,2\n")
    with pytest.raises(ValueError, match="lacks the columns actor"):
        _ = read_table(file)


def test_group_without_tracks_is_named(tmp_path: Path) -> None:
    tracks = Tracks.from_file(write_tracks(tmp_path / "t.arrow", timestep=0.04))
    file = tmp_path / "seconds.csv"
    _ = file.write_text("group,actor,category,start,stop\nOne,0,chase,0.8,1.5\n")
    with pytest.raises(ValueError, match="do not contain the group One"):
        _ = load_table(file, tracks)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("group,actor,category,start,stop\n", []),
        ("\ufeffgroup,actor,category,start,stop\na,1,x,1,2\n\n", [1]),
        ("group,actor,category,start,stop,p\na,1,x,1,2,\na,1,x,3,4,0.5\n", [1, 3]),
    ],
)
def test_unusual_csv_files_are_read(
    tmp_path: Path, text: str, expected: list[int]
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(text, encoding="utf-8")
    observations = load_table(file, None).observations
    assert observations.column("start")["values"] == expected
    if len(expected) == 2:
        np.testing.assert_equal(observations.column("p")["values"], [np.nan, 0.5])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "lacks the columns group, actor"),
        (
            "group,actor,category,start,stop\na,1,x,1\n",
            "row 1 has 4 values for 5 columns",
        ),
        (
            "group,actor,category,start,stop\na,1,x,,2\n",
            "have to be numbers in every row",
        ),
        ("group,actor,category,start,stop\na,1,x,y,2\n", "have to be numbers"),
        ("group,actor,category,start,stop,p,p\na,1,x,1,2,3,4\n", "same name"),
    ],
)
def test_errors_in_csv_files_are_explained(
    tmp_path: Path, text: str, message: str
) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(text)
    with pytest.raises(ValueError, match=message):
        _ = read_table(file)


def test_a_csv_file_in_another_encoding_is_named(tmp_path: Path) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(f"{HEADER}\nKäfig,1,2,x,1,2\n", encoding="latin-1")
    with pytest.raises(ValueError, match=r"labels\.csv is not a text file in UTF-8"):
        _ = read_table(file)


def test_edits_of_a_row_can_be_taken_back(observations_file: Path) -> None:
    observations = load_table(observations_file, None).observations
    before = observations.columns()
    for key, value in (
        ("stop", 90),
        ("start", 85),
        ("category", "bite"),
        ("category", "bite"),
    ):
        observations.set_value(0, key, value)
    observations.set_value(1, "score", 0.1)
    assert observations.history[0] == [
        {"column": "stop", "before": 39, "after": 90},
        {"column": "start", "before": 20, "after": 85},
        {"column": "category", "before": "chase", "after": "bite"},
    ]
    assert observations.revert(0, 2) == ["category"]
    assert observations.value(0, "category") == "chase"
    assert observations.value(0, "start") == 85
    assert observations.revert(0, 0) == ["start", "stop"]
    assert list(observations.history) == [1]
    _ = observations.revert(1, 0)
    assert observations.columns()[4:] == before[4:]


def test_text_column_takes_any_number_of_edits(observations_file: Path) -> None:
    observations = load_table(observations_file, None).observations
    observations.add_column("comment", "text")
    for number in range(300):
        observations.set_value(0, "comment", f"text {number}")
    assert observations.value(0, "comment") == "text 299"
    assert observations.value(1, "comment") == ""


@pytest.mark.parametrize(
    ("names", "group", "expected"),
    [
        (["a.mp4", "a_old.mp4"], "x/a", ["a.mp4"]),
        (["reenc_a.mp4"], "a", ["reenc_a.mp4"]),
        (["a_10.mp4", "a_2.mp4", "a_1.mp4"], "a", ["a_1.mp4", "a_2.mp4", "a_10.mp4"]),
        (["a_top.mp4", "a_side.mp4"], "a", None),
        (["video_12.mp4"], "2", None),
    ],
)
def test_videos_are_matched_by_name(
    names: list[str], group: str, expected: list[str] | None
) -> None:
    matches = match_videos([group], [Path(name) for name in names])
    assert matches == (
        {} if expected is None else {group: [Path(name) for name in expected]}
    )


def test_groups_with_the_same_last_part_are_not_matched() -> None:
    assert match_videos(
        ["a/one", "b/one", "two"], [Path("one.mp4"), Path("two.mp4")]
    ) == {"two": [Path("two.mp4")]}


def test_edits_stay_when_other_files_change(
    observations_file: Path, tracks_file: Path, videos: dict[str, Path]
) -> None:
    project = Project(observations={"labels": observations_file})
    session = Session(project, None, {})
    session.tables["labels"].set_value(0, "category", "bite")
    project = project.model_copy(update={"videos": {"one": [videos["mpeg4"]]}})
    session.open(project)
    assert session.tables["labels"].value(0, "category") == "bite"
    session.open(project.model_copy(update={"tracks": tracks_file}))
    assert session.tables["labels"].value(0, "category") == "bite"


def test_project_file_with_relative_paths_and_single_videos(tmp_path: Path) -> None:
    file = tmp_path / "project.json"
    _ = file.write_text(
        '{"tracks": "t.arrow", "videos": {"a": "a.mp4", "b": ["1.mp4", "/2.mp4"]}}'
    )
    project = Project.from_file(file)
    assert project.tracks == tmp_path / "t.arrow"
    assert project.videos == {
        "a": [tmp_path / "a.mp4"],
        "b": [tmp_path / "1.mp4", Path(tmp_path.anchor, "2.mp4")],
    }
    with pytest.raises(ValueError, match="must end with .json"):
        project.to_file(tmp_path / "labels.csv")


def test_project_file_with_names_in_any_language(tmp_path: Path) -> None:
    videos = {"Käfig 雄": [tmp_path / "été.mp4"]}
    file = tmp_path / "project.json"
    Project(videos=videos).to_file(file)
    assert Project.from_file(file).videos == videos
    text = file.read_text(encoding="utf-8")
    # Some editors on Windows write a mark at the start of a file in UTF-8.
    _ = file.write_text(text, encoding="utf-8-sig")
    assert Project.from_file(file).videos == videos
    _ = file.write_text(text, encoding="utf-16")
    with pytest.raises(ValueError, match=r"project\.json is not a text file in UTF-8"):
        _ = Project.from_file(file)


def test_reopened_project_keeps_edits_of_unchanged_tables(
    tracks_file: Path, observations_file: Path, tmp_path: Path
) -> None:
    project = Project(tracks=tracks_file, observations={"labels": observations_file})
    project.to_file(tmp_path / "project.json")
    session = Session(Project.from_file(tmp_path / "project.json"), None, {})
    session.tables["labels"].set_value(0, "score", 2)
    other = tmp_path / "other.csv"
    _ = other.write_text(OBSERVATIONS)
    session.open(
        project.model_copy(
            update={"observations": {**project.observations, "b": other}}
        )
    )
    assert session.tables["labels"].column("score")["values"][0] == 2
    assert session.tables["b"].column("score")["values"][0] == 0.5


def test_failed_open_keeps_the_previous_project(
    tracks_file: Path, tmp_path: Path
) -> None:
    session = Session(Project(tracks=tracks_file), None, {})
    with pytest.raises(OSError, match="missing"):
        session.open(Project(tracks=tmp_path / "missing.arrow"))
    assert session.project.tracks == tracks_file
    assert session.group_ids() == ["one", "set/two"]


HEADER = "group,actor,recipient,category,start,stop"


def test_names_that_look_like_numbers_are_kept(tmp_path: Path) -> None:
    file = tmp_path / "labels.csv"
    text = (
        f"{HEADER},note,p\n"
        "2024_01_15,01,1e5,007,1,2,nan,1e-05\n"
        "2024_01_16,02,2e5,7,3,4,inf,\n"
    )
    _ = file.write_text(text)
    session = Session(Project(observations={"labels": file}), None, {})
    assert session.group_ids() == ["2024_01_15", "2024_01_16"]
    session.change("labels", lambda table: table.set_value(1, "stop", 5))
    session.save_table("labels", file)
    table = load_table(file, None).observations
    keys = ("group", "actor", "recipient", "category")
    assert [table.value(0, key) for key in keys] == ["2024_01_15", "01", "1e5", "007"]
    np.testing.assert_equal(table.column("p")["values"], [1e-05, np.nan])
    # A number of 19 digits and more is a name, too.
    _ = file.write_text(f"{HEADER}\n{'9' * 20},1,2,x,1,2\n")
    assert load_table(file, None).observations.value(0, "group") == "9" * 20


def test_missing_recipients_do_not_change_the_others(tmp_path: Path) -> None:
    file = tmp_path / "labels.csv"
    _ = file.write_text(f"{HEADER}\na,1,2,x,1,2\na,1,,x,3,4\n")
    table = load_table(file, None).observations
    assert [table.value(row, "recipient") for row in range(2)] == ["2", ""]


@pytest.mark.parametrize("key", ["group", "actor"])
def test_rows_without_a_group_or_actor_are_an_error(tmp_path: Path, key: str) -> None:
    file = tmp_path / "labels.csv"
    row = {"group": "a", "actor": "1", key: " "}
    _ = file.write_text(
        f"{HEADER}\na,1,2,x,1,2\n{row['group']},{row['actor']},2,x,3,4\n"
    )
    with pytest.raises(ValueError, match=f"the {key} is missing in row 2"):
        _ = read_table(file)


def test_column_with_too_many_texts_is_named(tmp_path: Path) -> None:
    file = tmp_path / "labels.csv"
    rows = "".join(f"a,1,2,x,{n},{n},text {n}\n" for n in range(257))
    _ = file.write_text(f"{HEADER},comment\n{rows}")
    with pytest.raises(ValueError, match="comment: a column can have at most 256"):
        _ = read_table(file)
    _ = file.write_text(f"{HEADER},comment\n{rows}".replace("text 256", "text 1"))
    table = load_table(file, None).observations
    before = table.columns()
    # The text of this row is also in the last one, and stays in use.
    with pytest.raises(ValueError, match="at most 256"):
        table.set_value(1, "comment", "another")
    assert (table.columns(), table.edited) == (before, False)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="chmod does not protect the files in a folder on Windows",
)
def test_failed_save_keeps_the_file(observations_file: Path) -> None:
    session = Session(Project(observations={"labels": observations_file}), None, {})
    edit(session)
    folder = observations_file.parent
    folder.chmod(0o500)
    try:
        with pytest.raises(OSError, match="Permission denied"):
            session.save_table("labels", observations_file)
    finally:
        folder.chmod(0o700)
    assert observations_file.read_text() == OBSERVATIONS
    assert [file.name for file in folder.glob("*labels.csv*")] == ["labels.csv"]
    assert session.tables["labels"].edited


@pytest.mark.skipif(
    sys.platform != "win32", reason="other systems replace an open file"
)
@pytest.mark.parametrize("suffix", [".csv", ".arrow"])
def test_a_file_that_python_has_open_is_not_replaced(
    observations_file: Path, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"open{suffix}"
    write_table(load_table(observations_file, None).observations.table, path)
    session = Session(Project(observations={"labels": path}), None, {})
    edit(session)
    before = path.read_bytes()
    with path.open("rb") as reader:
        with pytest.raises(OSError, match=rf"cannot write .*open\{suffix}") as raised:
            session.save_table("labels", path)
        assert reader.read() == before
    message = str(raised.value)
    assert "Close the software that uses it, or save under another name" in message
    assert ("mmap_threshold=None" in message) == (suffix == ".arrow")
    assert [file.name for file in tmp_path.glob("*open*")] == [path.name]
    assert session.tables["labels"].edited
    # The next attempt succeeds.
    session.save_table("labels", path)
    assert not session.tables["labels"].edited


def test_older_backups_stay_until_they_are_offered(observations_file: Path) -> None:
    project = Project(observations={"labels": observations_file})
    edit(Session(project, None, {}))
    session = Session(project, None, {})
    session.change("labels", lambda table: table.set_value(3, "stop", 98))
    third = Session(project, None, {})
    third.restore_backup("labels", third.backup_time("labels"))
    assert third.tables["labels"].value(3, "stop") == 98
    # The edits of the first session are offered next.
    assert third.backup_time("labels") is not None
    third.restore_backup("labels", third.backup_time("labels"), discard=["labels"])
    assert third.tables["labels"].value(0, "category") == "bite"
    assert third.backup_time("labels") is None


def test_damaged_backups_are_left_out(observations_file: Path, tmp_path: Path) -> None:
    project = Project(observations={"labels": observations_file})
    edit(Session(project, None, {}))
    (backup,) = (tmp_path / "state").rglob("*.json")
    _ = backup.with_name(f"{backup.name.split('-')[0]}-damaged.json").write_text("{")
    session = Session(project, None, {})
    session.restore_backup("labels", session.backup_time("labels"))
    assert session.tables["labels"].value(0, "category") == "bite"


def test_backup_keeps_the_types_of_the_session(observations_file: Path) -> None:
    session = Session(Project(observations={"labels": observations_file}), None, {})
    session.change("labels", lambda table: table.add_column("comment", "text"))
    for row in range(4):
        session.change(
            "labels", lambda table, row=row: table.set_value(row, "comment", "3")
        )
        session.change(
            "labels", lambda table, row=row: table.set_value(row, "score", 1)
        )
    session.save_table("labels", observations_file)
    # In the file, both columns contain whole numbers.
    session.change("labels", lambda table: table.set_value(0, "comment", "unsure"))
    session.change("labels", lambda table: table.set_value(0, "score", 0.25))
    other = Session(session.project, None, {})
    other.restore_backup("labels", other.backup_time("labels"))
    assert rows_of(other) == rows_of(session)


def test_backup_does_not_depend_on_the_name_of_the_table(
    observations_file: Path, tmp_path: Path
) -> None:
    session = Session(Project(observations={"labels": observations_file}), None, {})
    session.save_table("labels", tmp_path / "second.csv")
    edit(session)
    other = Session(Project(observations={"second": tmp_path / "second.csv"}), None, {})
    assert other.backup_time("second") is not None


def test_changed_files_are_not_overwritten(
    observations_file: Path, tmp_path: Path
) -> None:
    project = Project(observations={"labels": observations_file})
    first, second = Session(project, None, {}), Session(project, None, {})
    first.change("labels", lambda table: table.set_value(0, "category", "bite"))
    first.save_table("labels", observations_file)
    second.change("labels", lambda table: table.set_value(1, "category", "bite"))
    with pytest.raises(ValueError, match=r"labels.csv has changed since it was opened"):
        second.save_table("labels", observations_file)
    # Unsaved edits stay when a project is opened, and are saved to another file.
    second.open(project)
    assert second.tables["labels"].value(1, "category") == "bite"
    second.save_table("labels", tmp_path / "second.csv")
    second.open(project)
    assert second.tables["labels"].value(0, "category") == "bite"
    first.save_table("labels", observations_file)


def test_backup_is_not_applied_to_a_changed_file(observations_file: Path) -> None:
    project = Project(observations={"labels": observations_file})
    edit(Session(project, None, {}))
    session = Session(project, None, {})
    lines = OBSERVATIONS.splitlines(keepends=True)
    _ = observations_file.write_text(
        "".join([lines[0], "one,0,1,new,1,2,0.5\n", *lines[1:]])
    )
    with pytest.raises(ValueError, match="has changed since it was opened"):
        session.restore_backup("labels", session.backup_time("labels"))
    assert session.backup_time("labels") is not None


def test_changed_tracks_are_read_again(tmp_path: Path) -> None:
    path = write_tracks(tmp_path / "tracks.arrow")
    session = Session(Project(tracks=path), None, {})
    before = session.tracks
    session.open(session.project)
    assert session.tracks is before
    _ = write_tracks(path, timestep=0.04)
    session.open(session.project)
    assert session.tracks is not before


def test_id_of_a_table_changes_with_its_rows(observations_file: Path) -> None:
    session = Session(Project(observations={"labels": observations_file}), None, {})
    before = session.table_id("labels")
    session.change("labels", lambda table: table.set_value(0, "category", "bite"))
    session.save_table("labels", observations_file)
    assert session.table_id("labels") == before
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    session.save_table("labels", observations_file)
    assert session.table_name(session.table_id("labels")) == "labels"
    with pytest.raises(StaleTableError):
        _ = session.table_name(before)


def test_files_are_not_matched_to_several_groups(tmp_path: Path) -> None:
    names = ["trial_2_cam_1.mp4", "a_1.mp4", "a_2.mp4", "._a_1.mp4", "notes.txt"]
    for name in names:
        _ = (tmp_path / name).write_text("")
    files = list_videos(tmp_path)
    assert [file.name for file in files] == ["a_1.mp4", "a_2.mp4", "trial_2_cam_1.mp4"]
    assert match_videos(["1", "2"], [tmp_path / "trial_2_cam_1.mp4"]) == {}
    assert match_videos(["a"], files) == {"a": files[:2]}
    # A file with the complete name of a group belongs to this group.
    assert match_videos(["a", "a_1"], files) == {"a": files[1:2], "a_1": files[:1]}


def test_project_with_unknown_fields_is_an_error(tmp_path: Path) -> None:
    file = tmp_path / "project.json"
    _ = file.write_text('{"trackz": "t.arrow"}')
    with pytest.raises(ValueError, match="trackz"):
        _ = Project.from_file(file)


def test_session_is_built_from_files_and_objects(
    tracks_file: Path, observations_file: Path, videos: dict[str, Path], tmp_path: Path
) -> None:
    require_links(tmp_path)
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("two_1.mp4", "two_2.mp4", "one.mp4"):
        (folder / name).symlink_to(videos["reordered"])
    session = build_session(None, str(tracks_file), observations_file, folder)
    assert list(session.tables) == ["labels"]
    assert session.project.videos == {
        "one": [folder / "one.mp4"],
        "set/two": [folder / "two_1.mp4", folder / "two_2.mp4"],
    }
    session.project.to_file(tmp_path / "project.json")
    table = read_table(observations_file)
    given: dict[int | str, VideoFiles] = {
        "set/two": [videos["mpeg4"]],
        "one": videos["late"],
    }
    session = build_session(tmp_path / "project.json", None, table, given)
    assert list(session.tables) == ["observations", "labels"]
    assert session.project.videos == {
        "set/two": [videos["mpeg4"]],
        "one": [videos["late"]],
    }
    assert session.tracks is not None
    dataset = Dataset.from_file(tracks_file, element_type="dyad")
    session = build_session(
        None, dataset, {"a": table, "b": str(observations_file)}, None
    )
    assert (session.group_ids(), list(session.tables)) == (
        ["one", "set/two"],
        ["a", "b"],
    )
    with pytest.raises(TypeError, match="int given for tracks"):
        _ = build_session(None, 1, None, None)  # pyright: ignore[reportArgumentType]


def test_labels_of_a_dataset_are_tables(
    tracks_file: Path, observations_file: Path
) -> None:
    dyads = Dataset.from_file(tracks_file, element_type="dyad")
    given = read_table(observations_file)
    given = given.select_metadata_columns(["group", "actor", "recipient", "category"])
    assert isinstance(given, QuantizedIntervalTable)
    config = CategoryConfig(
        ["approach", "background", "chase"], background="background"
    )
    dataset = dyads.with_annotations(given, category_config=config)
    session = Session(Project(), dataset, {})
    table = session.tables["annotations"]
    chases = [
        row
        for row in range(len(table.table))
        if table.value(row, "category") == "chase"
    ]
    assert [table.value(row, "start") for row in chases] == [20, 90]


def test_individuals_have_labels_without_a_recipient(
    tracks_file: Path, observations_file: Path
) -> None:
    individuals = Dataset.from_file(tracks_file, element_type="individual")
    given = read_table(observations_file)
    given = given.select_metadata_columns(["group", "actor", "category"])
    assert isinstance(given, QuantizedIntervalTable)
    config = CategoryConfig(
        ["approach", "background", "chase"], background="background"
    )
    dataset = individuals.with_annotations(given, category_config=config)
    session = Session(Project(), dataset, {})
    table = session.tables["annotations"]
    assert "recipient" not in table.table.columns
    chases = [
        (table.value(row, "actor"), table.value(row, "start"))
        for row in range(len(table.table))
        if table.value(row, "category") == "chase"
    ]
    assert chases == [(0, 20), (2, 90)]
    assert session.tracks is not None
    assert [list(group) for group in session.tracks.groups.values()] == [[0, 1, 2]] * 2

    targets = individuals.with_annotations(
        {"chase": given}, category_config={"chase": config}
    )
    with pytest.raises(TypeError, match="MultiTargetDataset given for tracks"):
        _ = build_session(None, targets, None, None)  # pyright: ignore[reportArgumentType]


def test_labels_inside_the_tracks_are_a_table(tmp_path: Path) -> None:
    path = write_tracks(tmp_path / "tracks.arrow", behavior=True)
    session = Session(Project(tracks=path), None, {})
    table = session.tables["behavior"]
    first = [
        table.value(0, key) for key in ("group", "actor", "category", "start", "stop")
    ]
    assert first == ["one", 0, "rest", 0, 49]


def test_unsaved_edits_are_only_dropped_if_they_are_named(
    tracks_file: Path, observations_file: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.csv"
    _ = other.write_text(OBSERVATIONS)
    project = Project(observations={"labels": observations_file, "other": other})
    session = Session(project, None, {})
    edit(session)
    for changed in (Project(), Project(observations={"labels": other})):
        with pytest.raises(UnsavedEditsError, match="labels") as caught:
            session.open(changed)
        assert caught.value.tables == ["labels"]
    assert session.tables["labels"].value(0, "category") == "bite"
    assert Session(project, None, {}).backup_time("labels") is not None
    # Tracks that are not needed to read the table do not drop anything.
    session.open(project.model_copy(update={"tracks": tracks_file}))
    session.open(Project(), discard=["labels"])
    assert session.tables == {}
    assert Session(project, None, {}).backup_time("labels") is None


def test_restored_edits_replace_others_only_if_they_are_named(
    observations_file: Path,
) -> None:
    project = Project(observations={"labels": observations_file})
    edit(Session(project, None, {}))
    session = Session(project, None, {})
    session.change("labels", lambda table: table.set_value(3, "stop", 98))
    with pytest.raises(UnsavedEditsError, match="labels"):
        session.restore_backup("labels", session.backup_time("labels"))
    assert session.tables["labels"].value(3, "stop") == 98
    session.restore_backup("labels", session.backup_time("labels"), discard=["labels"])
    assert session.tables["labels"].value(0, "category") == "bite"


def test_changes_of_a_project_leave_the_other_files() -> None:
    project = Project(
        tracks=Path("/t.arrow"),
        observations={"a": Path("/a.csv"), "b": Path("/b.csv")},
        videos={"one": [Path("/1.mp4")], "two": [Path("/2.mp4")]},
    )
    changes = ProjectChanges(
        added=[Path("/c.csv"), Path("/other/b.csv")],
        removed=["a"],
        videos={"one": [], "three": [Path("/3.mp4")]},
    )
    assert changes.apply(project, ["a", "b", "c"]) == Project(
        tracks=Path("/t.arrow"),
        observations={
            "b": Path("/b.csv"),
            "c (2)": Path("/c.csv"),
            "b (2)": Path("/other/b.csv"),
        },
        videos={"two": [Path("/2.mp4")], "three": [Path("/3.mp4")]},
    )


@pytest.mark.parametrize("suffix", [".csv", ".arrow"])
def test_saved_tables_keep_their_permissions(
    observations_file: Path, tmp_path: Path, suffix: str
) -> None:
    require_links(tmp_path)
    path = tmp_path / f"private{suffix}"
    write_table(load_table(observations_file, None).observations.table, path)
    path.chmod(0o600)
    mode = path.stat().st_mode
    link = tmp_path / f"link{suffix}"
    link.symlink_to(path)
    session = Session(Project(observations={"labels": link}), None, {})
    session.change("labels", lambda table: table.set_value(0, "stop", 41))
    session.save_table("labels", link)
    assert read_table(path).stop.tolist() == [41, 59, 80, 99]
    assert link.is_symlink()
    assert path.stat().st_mode == mode


@pytest.mark.parametrize("way", ["relative", "link"])
def test_a_changed_file_is_recognized_by_another_path(
    observations_file: Path, tmp_path: Path, way: str
) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    other = folder / ".." / observations_file.name
    if way == "link":
        require_links(tmp_path)
        other = folder / "link.csv"
        other.symlink_to(observations_file)
    session = Session(Project(observations={"labels": other}), None, {})
    session.change("labels", lambda table: table.set_value(0, "stop", 41))
    changed = OBSERVATIONS + "one,0,1,chase,140,149,0.1\n"
    _ = observations_file.write_text(changed)
    with pytest.raises(ValueError, match="has changed since it was opened"):
        session.save_table("labels", observations_file)
    assert observations_file.read_text() == changed


def test_a_file_that_cannot_be_read_again_does_not_move_rows(
    observations_file: Path, tmp_path: Path
) -> None:
    table = read_table(observations_file)
    assert isinstance(table, QuantizedIntervalTable)
    table = with_columns(table, {"group": label_column(["one", "one", "one", ""])})
    session = Session(Project(), None, {"labels": table})
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    before = session.table_id("labels")
    with pytest.raises(ValueError, match="the group is missing"):
        session.save_table("labels", tmp_path / "saved.csv")
    assert session.table_name(before) == "labels"
    session.change("labels", lambda table: table.set_value(1, "stop", 58))
    assert session.tables["labels"].table.stop.tolist() == [39, 58, 80, 99]
    assert session.tables["labels"].deleted == {0}


def test_the_id_of_a_table_changes_after_its_rows(
    observations_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page that reads both in between must not get old rows with the new id."""
    session = Session(Project(observations={"labels": observations_file}), None, {})
    session.change("labels", lambda table: table.set_deleted(0, deleted=True))
    before = session.table_id("labels")
    seen: list[str] = []
    mark_saved = Observations.mark_saved

    def observe(table: Observations) -> None:
        seen.append(session.table_id("labels"))
        mark_saved(table)

    monkeypatch.setattr(Observations, "mark_saved", observe)
    session.save_table("labels", observations_file)
    assert seen == [before]
    assert session.table_id("labels") != before


def test_equal_tables_of_a_session_do_not_share_backups(
    observations_file: Path,
) -> None:
    files = {"a": observations_file, "b": observations_file}
    session = Session(Project(observations=files), None, {})
    edit(session, "a")
    assert session.backup_time("b") is None
    assert Session(Project(observations=files), None, {}).backup_time("b") is not None


def test_a_folder_without_a_matching_video_is_named(
    tracks_file: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "videos"
    folder.mkdir()
    _ = (folder / "another.mp4").write_text("")
    _ = build_session(None, tracks_file, None, folder)
    assert f"no video in {folder} has the name of a group" in caplog.text
