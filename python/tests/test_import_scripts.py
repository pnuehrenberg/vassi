"""Run the scripts of the folder ``scripts`` on small files in the form of each tool.

A test changes only the names at the top of a script, as a reader does.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest
from example_rats import KEYPOINTS, RATS, SESSIONS

from tests._paths import SCRIPTS
from tests._rats_fixtures import (
    check_tracks,
    detected_poses,
    intervals_of,
    write_lines,
    write_rats,
)
from vassi._document.taskmap import prompts_dir
from vassi.columnar_store.store import DataStore
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.tabular_intervals import QuantizedIntervalTable

_N_FRAMES = 120
_ALL_RATS = {(session, rat) for session in SESSIONS for rat in RATS}


@pytest.fixture(autouse=True)
def _folder(  # pyright: ignore[reportUnusedFunction]
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)


def _run(name: str, **changed: object) -> None:
    """Run a script with other values for some of the names at its top."""
    path = SCRIPTS[name]
    program = ast.parse(path.read_text(encoding="utf-8"))
    for statement in program.body:
        match statement:
            case (
                ast.Assign(targets=[ast.Name(id=top)])
                | ast.AnnAssign(target=ast.Name(id=top))
            ) if top in changed:
                value = ast.parse(repr(changed.pop(top)), mode="eval")
                statement.value = value.body
            case _:
                pass
    assert not changed, f"{name}.py does not have {', '.join(changed)}"
    exec(compile(ast.unparse(program), path, "exec"), {})


def _run_guide(name: str) -> dict[str, object]:
    """Run the code of the guide on a script, which loads the file of the script."""
    text = (prompts_dir() / f"{name}.md").read_text(encoding="utf-8")
    names: dict[str, object] = {}
    for block in re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL):
        exec(block, names)
    return names


def _write_sleap_h5(session: str, rats: Sequence[str] = RATS) -> None:
    """Write tracks with the axes ``(tracks, 2, keypoints, frames)``.

    The keypoints are in another order than in the script. The first track is a short
    one without a rat.
    """
    detected = [detected_poses(session, rat)[:, ::-1] for rat in rats]
    short = np.full_like(detected[0], np.nan)
    short[7] = 1.0
    with h5py.File(f"{session}.analysis.h5", "w") as file:
        file["tracks"] = np.stack([poses.T for poses in (short, *detected)])
        file["track_names"] = [name.encode() for name in ("track_7", *rats)]
        file["node_names"] = [name.encode() for name in reversed(KEYPOINTS)]


def _write_sleap_csv(session: str) -> None:
    """Write one row per rat and frame, with the keypoints in alphabetical order.

    A rat that was not detected does not have a row. The frame after the last detection
    has a row without a track.
    """
    parts = ("score", "x", "y")
    header = [f"{keypoint}.{part}" for keypoint in sorted(KEYPOINTS) for part in parts]
    lines = [["track", "frame_idx", "instance.score", *header]]
    poses = {rat: detected_poses(session, rat) for rat in RATS}
    for frame in range(_N_FRAMES):
        for rat in RATS:
            if np.isfinite(poses[rat][frame]).any():
                cells = [
                    "" if np.isnan(value) else str(value)
                    for keypoint in sorted(KEYPOINTS)
                    for value in (0.9, *poses[rat][frame, KEYPOINTS.index(keypoint)])
                ]
                lines.append([rat, str(frame), "0.95", *cells])
    lines.append(["", str(_N_FRAMES), *[""] * (len(header) + 1)])
    write_lines(Path(f"{session}.analysis.csv"), lines)


def _write_deeplabcut_csv(session: str, rats: Sequence[str] = RATS) -> None:
    """Write three columns per keypoint below the rows with their names.

    A missing keypoint has wrong coordinates and a low likelihood. A file with a single
    rat does not name it.
    """
    header = [["scorer"], ["individuals"], ["bodyparts"], ["coords"]]
    columns = [[str(frame) for frame in range(_N_FRAMES)]]
    for rat in rats:
        poses = detected_poses(session, rat)
        for k, keypoint in enumerate(KEYPOINTS):
            missing = np.isnan(poses[:, k, 0])
            for name, values in (
                ("x", np.where(missing, 5000.0, poses[:, k, 0])),
                ("y", np.where(missing, 5000.0, poses[:, k, 1])),
                ("likelihood", np.where(missing, 0.0003, 0.98)),
            ):
                columns.append([str(value) for value in values])
                for row, label in zip(
                    header, ("DLC_resnet50", rat, keypoint, name), strict=True
                ):
                    row.append(label)
    if len(rats) == 1:
        del header[1]
    write_lines(
        Path(f"{session}_deeplabcut.csv"),
        [*header, *map(list, zip(*columns, strict=True))],
    )


@pytest.mark.parametrize("tool", ["sleap_h5", "sleap_csv", "deeplabcut"])
def test_a_script_names_a_keypoint_that_the_file_lacks(tool: str) -> None:
    name, file, write = {
        "sleap_h5": ("import_sleap", "session_01.analysis.h5", _write_sleap_h5),
        "sleap_csv": ("import_sleap", "session_01.analysis.csv", _write_sleap_csv),
        "deeplabcut": (
            "import_deeplabcut",
            "session_01_deeplabcut.csv",
            _write_deeplabcut_csv,
        ),
    }[tool]
    write("session_01")
    message = r"session_01.* does not have \[.*'nose'.*\]\. It has \[.*'snout'"
    with pytest.raises(ValueError, match=message):
        _run(name, KEYPOINTS=["neck", "nose"], FILES={"session_01": file})


def _check_dyads(dataset: object) -> None:
    """Check that the dataset has both directions of three pairs, two with `rat_a`."""
    assert isinstance(dataset, Dataset)
    assert dataset.num_samples == len(SESSIONS) * 2 * (118 + 118 + 120)


def test_import_sleap_runs() -> None:
    for session in SESSIONS:
        _write_sleap_h5(session)
    _run("import_sleap")
    check_tracks("rats.arrow", _ALL_RATS)
    _check_dyads(_run_guide("import_sleap")["dataset"])


def test_import_sleap_reads_a_csv() -> None:
    for session in SESSIONS:
        _write_sleap_csv(session)
    _run("import_sleap", FILES={s: f"{s}.analysis.csv" for s in SESSIONS})
    check_tracks("rats.arrow", _ALL_RATS)


def test_import_sleap_accepts_one_animal_without_a_track() -> None:
    _write_sleap_h5("session_01", ["rat_b"])
    with h5py.File("session_01.analysis.h5", "a") as file:
        poses = np.array(file["tracks"])[1:]
        del file["tracks"], file["track_names"]
        file["tracks"] = poses
        file["track_names"] = np.empty(0, dtype="S1")
    _run("import_sleap", RATS=["rat_b"], FILES={"session_01": "session_01.analysis.h5"})
    check_tracks("rats.arrow", {("session_01", "rat_b")})


def test_import_sleap_keeps_the_frame_numbers_of_a_part_of_the_video() -> None:
    _write_sleap_h5("session_01")
    with h5py.File("session_01.analysis.h5", "a") as file:
        file["first_frame"] = np.int32(5)
    _run("import_sleap", FILES={"session_01": "session_01.analysis.h5"})
    check_tracks("rats.arrow", {("session_01", rat) for rat in RATS}, first_frame=5)


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["rat_a", "rat_b", "rat_b"], "has several tracks with the name rat_b"),
        (
            ["rat_a", "rat_c"],
            r"does not have \['rat_b'\]\. It has \['track_7', 'rat_a'",
        ),
    ],
)
def test_import_sleap_needs_one_track_for_each_rat(
    names: list[str], message: str
) -> None:
    _write_sleap_h5("session_01", RATS[: len(names)])
    with h5py.File("session_01.analysis.h5", "a") as file:
        del file["track_names"]
        file["track_names"] = [name.encode() for name in ("track_7", *names)]
    with pytest.raises(ValueError, match=message):
        _run("import_sleap", RATS=["rat_b"], FILES={"one": "session_01.analysis.h5"})


def test_import_sleap_rejects_axes_in_another_order() -> None:
    _write_sleap_h5("session_01", RATS[:1])
    with h5py.File("session_01.analysis.h5", "a") as file:
        poses = np.array(file["tracks"])
        del file["tracks"]
        # two tracks: the length of the second axis is 2, as in the usual order
        file["tracks"] = poses.transpose(3, 0, 2, 1)
    with pytest.raises(ValueError, match=r"has the axes \(120, 2, 9, 2\)"):
        _run("import_sleap", RATS=RATS[:1], FILES={"one": "session_01.analysis.h5"})


def _write_short_csv(*rows: Sequence[str]) -> None:
    header = ["track", "frame_idx", "instance.score"]
    header += ["neck.x", "neck.y", "snout.x", "snout.y"]
    write_lines(Path("short.csv"), [header, *([*row, "", ""] for row in rows)])


@pytest.mark.parametrize(
    ("track", "message"),
    [
        ("rat_a", "rat_a has several poses for a frame of session_01"),
        # without a track, SLEAP writes one row for each detection
        ("", r"short\.csv does not have \['rat_a'\]\. It has \[None\]"),
    ],
)
def test_import_sleap_rejects_two_detections_in_a_frame(
    track: str, message: str
) -> None:
    _write_short_csv(
        [track, "0", "0.9", "10.5", "20"],
        [track, "1", "0.9", "11.5", "21"],
        [track, "1", "0.2", "300.5", "400"],
        [track, "2", "0.9", "12.5", "22"],
    )
    with pytest.raises(ValueError, match=message):
        _run(
            "import_sleap",
            KEYPOINTS=["neck"],
            RATS=["rat_a"],
            FILES={"session_01": "short.csv"},
        )
    assert not Path("rats.arrow").exists()


def test_import_sleap_accepts_a_keypoint_without_a_detection() -> None:
    # the rows are in another order than the frames, and the frame 1 is missing
    _write_short_csv(["1", "2", "0.9", "11.5", "21"], ["1", "0", "0.9", "10.5", "20"])
    _run(
        "import_sleap",
        KEYPOINTS=["snout", "neck"],
        RATS=["1"],
        FILES={"session_01": "short.csv"},
    )
    stored = DataStore.from_file("rats.arrow")
    np.testing.assert_array_equal(stored.column("timestamp"), [0.0, 2.0])
    nan = [np.nan, np.nan]
    np.testing.assert_array_equal(
        stored.column("keypoints"), [[nan, [10.5, 20.0]], [nan, [11.5, 21.0]]]
    )


def test_import_deeplabcut_runs() -> None:
    for session in SESSIONS:
        _write_deeplabcut_csv(session)
    _run("import_deeplabcut")
    check_tracks("rats.arrow", _ALL_RATS)
    _check_dyads(_run_guide("import_deeplabcut")["dataset"])


def test_import_deeplabcut_accepts_one_animal() -> None:
    _write_deeplabcut_csv("session_01", ["rat_b"])
    files = {"session_01": "session_01_deeplabcut.csv"}
    _run("import_deeplabcut", RATS=["rat_b"], FILES=files, MIN_LIKELIHOOD=0.98)
    check_tracks("rats.arrow", {("session_01", "rat_b")})
    # the likelihood of every detected keypoint is 0.98
    with pytest.raises(ValueError, match="rat_b is not detected in session_01"):
        _run("import_deeplabcut", RATS=["rat_b"], FILES=files, MIN_LIKELIHOOD=0.99)


def test_import_deeplabcut_accepts_another_single_animal_in_each_session() -> None:
    # the files of a project with a single animal do not name it
    _write_deeplabcut_csv("session_01", ["rat_a"])
    _write_deeplabcut_csv("session_02", ["rat_c"])
    _run(
        "import_deeplabcut",
        RATS=["rat_a", "rat_c"],
        ABSENT={"session_01": ["rat_c"], "session_02": ["rat_a"]},
    )
    check_tracks("rats.arrow", {("session_01", "rat_a"), ("session_02", "rat_c")})


def test_import_deeplabcut_keeps_the_numbers_of_the_frames() -> None:
    _write_deeplabcut_csv("session_01", ["rat_c"])
    path = Path("session_01_deeplabcut.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    del lines[3 + 50]  # below three rows of names
    write_lines(path, [line.split(",") for line in lines])
    _run("import_deeplabcut", RATS=["rat_c"], FILES={"session_01": path.name})
    timestamps = DataStore.from_file("rats.arrow").column("timestamp")
    np.testing.assert_array_equal(timestamps, np.delete(np.arange(_N_FRAMES), 50))
    # the keypoints change at a constant speed, and vassi interpolates the frame
    check_tracks("rats.arrow", {("session_01", "rat_c")})


@pytest.mark.parametrize("image", ["labeled-data/v/1.png", "labeled-data,v,1.png"])
def test_import_deeplabcut_rejects_manual_labels_of_images(image: str) -> None:
    # the name of an image is in one or in three columns
    empty = [""] * image.count(",")
    lines = [
        ["scorer", *empty, "me", "me", "me"],
        ["bodyparts", *empty, "neck", "neck", "neck"],
        ["coords", *empty, "x", "y", "likelihood"],
        [image, "1.5", "2.5", "1.0"],
    ]
    write_lines(Path("CollectedData_me.csv"), lines)
    with pytest.raises(pl.exceptions.ComputeError, match="could not parse"):
        _run(
            "import_deeplabcut",
            KEYPOINTS=["neck"],
            RATS=["rat_a"],
            FILES={"session_01": "CollectedData_me.csv"},
        )


def test_import_deeplabcut_rejects_another_csv() -> None:
    write_lines(Path("other.csv"), [["frame", "x"], ["0", "1.5"]])
    with pytest.raises(ValueError, match=r"other\.csv does not have \['coords'\]"):
        _run("import_deeplabcut", FILES={"session_01": "other.csv"})


def test_import_deeplabcut_tells_joined_names_apart() -> None:
    # the left ear of "rat" and the ear of "rat_left"
    write_lines(
        Path("ears.csv"),
        [
            ["scorer", *["DLC"] * 6],
            ["individuals", *["rat"] * 3, *["rat_left"] * 3],
            ["bodyparts", *["left_ear"] * 3, *["ear"] * 3],
            ["coords", *["x", "y", "likelihood"] * 2],
            ["0", "1", "2", "0.9", "3", "4", "0.9"],
        ],
    )
    for rat, keypoint, pose in (
        ("rat", "left_ear", [1, 2]),
        ("rat_left", "ear", [3, 4]),
    ):
        _run(
            "import_deeplabcut",
            RATS=[rat],
            KEYPOINTS=[keypoint],
            FILES={"session_01": "ears.csv"},
        )
        keypoints = DataStore.from_file("rats.arrow").column("keypoints")
        np.testing.assert_array_equal(keypoints, [[pose]])


def test_sessions_can_have_different_rats() -> None:
    _write_sleap_h5("session_01", ["rat_b", "rat_c"])
    _write_sleap_h5("session_02")
    with pytest.raises(ValueError, match=r"does not have \['rat_a'\]"):
        _run("import_sleap")
    _run("import_sleap", ABSENT={"session_01": ["rat_a"]})
    check_tracks("rats.arrow", _ALL_RATS - {("session_01", "rat_a")})


# Subject, behavior, recipient, start and stop by observation. The times of the second
# one have an offset of 10 seconds. A behavior stops 0.001 seconds before the next one,
# and a point event does not have a duration.
_Events = dict[str, list[tuple[str, str, str, str, str]]]
_BORIS_EVENTS: _Events = {
    "session_01": [
        ("rat_a", "approach", "rat_b", "1.010", "1.509"),
        ("rat_a", "attack", "rat_b", "1.510", "3.020"),
        ("rat_b", "attack", "rat_c", "2.000", "2.000"),
        ("rat_a", "rearing", "", "3.100", "3.400"),
    ],
    "session_02": [("rat_c", "following", "rat_a", "11.000", "12.000")],
}


def _write_boris(events: _Events = _BORIS_EVENTS, *, recipient_in_name: bool) -> None:
    """Write the aggregated events of some observations to ``boris.tsv``."""
    rows: list[dict[str, str]] = []
    for session, rows_of_session in events.items():
        for subject, behavior, recipient, start, stop in rows_of_session:
            in_name = f"{behavior}_{recipient}" if recipient else behavior
            modifiers = {"Modifier #1": recipient, "Modifier #2": ""}
            is_point = start == stop
            rows.append(
                {
                    "Observation id": session,
                    "Observation date": "2026-01-01 10:00:00",
                    "Description": "",
                    "Observation type": "Media file",
                    "Source": "player #1:video.mp4",
                    "Time offset (s)": "0" if session == "session_01" else "10.000",
                    "Coding duration": "2.390",
                    "Media duration (s)": "4.000",
                    "FPS (frame/s)": "30.000",
                    "Subject": subject,
                    "Observation duration by subject by observation": "2.00",
                    "Behavior": in_name if recipient_in_name else behavior,
                    "Behavioral category": "social",
                    **({} if recipient_in_name else modifiers),
                    "Behavior type": "POINT" if is_point else "STATE",
                    "Start (s)": start,
                    "Stop (s)": stop,
                    "Duration (s)": "NA" if is_point else "0.500",
                    "Media file name": "video.mp4",
                    "Image index start": "30",
                    "Image index stop": "44",
                    "Image file path start": "",
                    "Image file path stop": "",
                    "Comment start": "",
                    "Comment stop": "",
                }
            )
    lines = ["\t".join(row) for row in (rows[0], *(row.values() for row in rows))]
    _ = Path("boris.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("recipient", ["Modifier #1", "Behavior"])
def test_import_boris_runs(recipient: str) -> None:
    _write_boris(recipient_in_name=recipient == "Behavior")
    _run("import_boris", RECIPIENT=recipient)
    observations = QuantizedIntervalTable.from_file("observations.arrow")
    assert intervals_of(observations) == {
        (30, 44, "session_01", "rat_a", "rat_b", "approach"),
        (45, 90, "session_01", "rat_a", "rat_b", "attack"),
        (60, 60, "session_01", "rat_b", "rat_c", "attack"),
        (30, 59, "session_02", "rat_c", "rat_a", "following"),
    }
    write_rats(Path("rats.arrow"), _N_FRAMES)
    annotated = _run_guide("import_boris")["annotated"]
    assert isinstance(annotated, AnnotatedDataset)
    assert annotated.num_samples_by_category() == {
        "approach": 15,
        "attack": 47,
        "background": 1440 - 15 - 47 - 30,
        "following": 30,
    }


@pytest.mark.parametrize("recipient", ["Modifier #1", "Behavior"])
def test_import_boris_keeps_the_names_of_rats_and_behaviors(recipient: str) -> None:
    # some of the characters have another meaning in a regular expression
    rats = ["1", "11", "rat.1", "m+f", "rat 2", "b", "rat_b"]
    behaviors = ["approach", "contact_1"]
    names = {
        (actor, rat, behavior)
        for actor, rat in zip(rats, [*rats[1:], rats[0]], strict=True)
        for behavior in behaviors
    }
    events = [(a, b, r, "1.000", "2.000") for a, r, b in sorted(names)]
    _write_boris({"session_01": events}, recipient_in_name=recipient == "Behavior")
    _run(
        "import_boris",
        RATS=rats,
        ETHOGRAM=["background", *behaviors],
        RECIPIENT=recipient,
    )
    observations = QuantizedIntervalTable.from_file("observations.arrow")
    assert {row[3:] for row in intervals_of(observations)} == names


def test_import_boris_reads_the_behaviors_of_single_animals() -> None:
    _write_boris(
        {"session_01": [("rat_a", "rearing", "", "1.000", "2.000")]},
        recipient_in_name=False,
    )
    _run(
        "import_boris", RECIPIENT=None, ETHOGRAM=["background", "rearing"], LEFT_OUT=[]
    )
    observations = QuantizedIntervalTable.from_file("observations.arrow")
    write_rats(Path("rats.arrow"), _N_FRAMES)
    individuals = Dataset.from_file("rats.arrow", element_type="individual")
    annotated = individuals.with_annotations(
        observations,
        category_config=CategoryConfig(["background", "rearing"], "background"),
    )
    assert annotated.num_samples_by_category()["rearing"] == 30


@pytest.mark.parametrize("recipient", ["Modifier #1", "Behavior"])
def test_import_boris_leaves_out_a_behavior_with_a_recipient(recipient: str) -> None:
    _write_boris(recipient_in_name=recipient == "Behavior")
    _run("import_boris", RECIPIENT=recipient, LEFT_OUT=["rearing", "attack"])
    observations = QuantizedIntervalTable.from_file("observations.arrow")
    behaviors = {category for *_, category in intervals_of(observations)}
    assert behaviors == {"approach", "following"}


def test_import_boris_names_the_sessions_without_events(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_boris(recipient_in_name=False)
    _run("import_boris", SESSIONS=[*SESSIONS, "session_03"])
    assert "sessions without events: ['session_03']" in capsys.readouterr().out


@pytest.mark.parametrize("time", ["", "NA", "nan", "inf"])
@pytest.mark.parametrize("changed", ["start", "stop"])
def test_import_boris_needs_the_time_of_every_event(time: str, changed: str) -> None:
    times = [time if bound == changed else "1.000" for bound in ("start", "stop")]
    event = ("rat_a", "approach", "rat_b", times[0], times[1])
    _write_boris({"session_01": [event]}, recipient_in_name=False)
    with pytest.raises(ValueError, match=r"(?s)events without a time.*approach"):
        _run("import_boris")
    assert not Path("observations.arrow").exists()


@pytest.mark.parametrize("name", ["session_02", "attack"])
def test_import_boris_rejects_a_name_that_is_not_listed(name: str) -> None:
    _write_boris(recipient_in_name=False)
    with pytest.raises(ValueError, match=f"'{name}' is no category"):
        _run(
            "import_boris",
            SESSIONS=[session for session in SESSIONS if session != name],
            ETHOGRAM=[
                b for b in ("none", "approach", "following", "attack") if b != name
            ],
        )


@pytest.mark.parametrize(
    ("recipient", "text"),
    [
        ("Modifier #1", ""),
        ("Modifier #1", "None"),
        ("Modifier #1", "rat_a"),  # the actor
        ("Modifier #1", "rat_b,rat_c"),
        ("Modifier #1", "not_rat_b"),
        ("Modifier #1", "rat-b"),
        ("Behavior", ""),
        ("Behavior", "rat_a"),
        ("Behavior", "notrat_b"),
        ("Behavior", "rat-b"),
    ],
)
def test_import_boris_names_the_events_without_a_recipient(
    recipient: str, text: str
) -> None:
    _write_boris(
        {
            "session_01": [
                ("rat_a", "approach", "rat_b", "1.000", "2.000"),
                ("rat_a", "contact", text, "3.000", "4.000"),
            ]
        },
        recipient_in_name=recipient == "Behavior",
    )
    # "rat.b" also matches "rat-b" as a regular expression
    with pytest.raises(ValueError, match=r"(?s)another rat.*\(1, 7\).*contact"):
        _run("import_boris", RECIPIENT=recipient, RATS=["rat_a", "rat_b", "rat.b"])
    assert not Path("observations.arrow").exists()
