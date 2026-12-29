"""Small datasets and videos whose frames show their own number."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest
from numpy.typing import NDArray

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import ColumnBuffer, DataStore
from vassi.review import _server
from vassi.trajectory import Schema

WIDTH, HEIGHT = 640, 360
BITS, BIT_WIDTH = 12, 40
TICKS = 90_000


def number_image(number: int) -> NDArray[np.uint8]:
    """An image whose first rows show the binary digits of a number as blocks."""
    image = np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)
    for bit in range(BITS):
        image[:40, bit * BIT_WIDTH : (bit + 1) * BIT_WIDTH] = (
            255 if number >> bit & 1 else 0
        )
    return image


def read_number(image: NDArray[np.uint8]) -> int:
    """The number that an image shows."""
    row = image[20, BIT_WIDTH // 2 : BITS * BIT_WIDTH : BIT_WIDTH]
    return sum(1 << bit for bit in range(BITS) if row[bit].mean() > 127)


def write_video(
    path: Path,
    codec: Literal["libx264", "mpeg4", "mpeg2video"] = "libx264",
    *,
    frames: int = 150,
    durations: Sequence[int] = (3003,),
    start: int = 0,
    gap: int = 0,
    muxer: dict[str, str] | None = None,
) -> Path:
    """Write a video with numbered frames.

    ``durations`` repeat, in 90,000ths of a second.

    A ``gap`` is added to the time of the second half.
    """
    options = (
        {} if codec == "mpeg4" and path.suffix == ".mp4" else {"bf": "3", "g": "60"}
    )
    base = Fraction(1, TICKS)
    with av.open(path, "w", options=muxer or {}) as container:
        rate = Fraction(TICKS, durations[0])
        stream = container.add_stream(codec, rate=rate, options=options)
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        if codec == "libx264":
            stream.time_base = encoder.time_base = base
        time = start
        for number in range(frames):
            frame = av.VideoFrame.from_ndarray(number_image(number), format="rgb24")
            frame.pts, frame.time_base = time, base
            time += durations[number % len(durations)] + (
                gap if number == frames // 2 else 0
            )
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def copy_video(source: Path, target: Path, *options: str) -> Path:
    """Copy a video with other options for reading it, without encoding it again."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        *options,
        "-i",
        source,
        "-c",
        "copy",
        target,
    ]
    _ = subprocess.run(command, check=True)
    return target


def trim(source: Path, target: Path) -> Path:
    """Cut the first second."""
    return copy_video(source, target, "-ss", "1")


def rotate(source: Path, target: Path, angle: int) -> Path:
    """Turn the picture counterclockwise in the metadata."""
    return copy_video(source, target, "-display_rotation", str(angle))


@pytest.fixture(autouse=True)
def state_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Backups in a folder of the test."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture(scope="session")
def videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Videos with reordered frames, irregular times and old formats."""
    folder = tmp_path_factory.mktemp("videos")
    variable = (3000, 3000, 6000, 1500, 4500)
    files = {
        "reordered": write_video(folder / "reordered.mp4"),
        "late": write_video(folder / "late.mp4", start=21_000),
        "variable": write_video(folder / "variable.mp4", durations=variable),
        "mpeg4": write_video(folder / "mpeg4.mp4", "mpeg4", durations=(3000,)),
        "avi": write_video(folder / "avi.avi", "mpeg4", durations=(3000,)),
        "mpg": write_video(folder / "mpg.mpg", "mpeg2video", durations=(3000,)),
        "gap": write_video(folder / "gap.mp4", durations=(3000,), gap=30_000),
        "no_edit_list": write_video(folder / "plain.mp4", muxer={"use_editlist": "0"}),
    }
    for angle in (90, 180, 270):
        files[f"rotated_{angle}"] = rotate(
            files["reordered"], folder / f"{angle}.mp4", angle
        )
    files["trimmed"] = trim(files["reordered"], folder / "trimmed.mp4")
    files["trimmed_variable"] = trim(files["variable"], folder / "trimmed_variable.mp4")
    return files


def write_tracks(
    path: Path, *, timestep: float = 1.0, offset: float = 0.0, behavior: bool = False
) -> Path:
    """Two groups with three individuals.

    Individual 2 is tracked from timestamp 10 to 109 only.

    At timestamp ``t``, the first keypoint of individual ``i`` is at ``(100 * i + t +
    20, 50 + 20 * i)``. With ``behavior``, all rest until timestamp 49.
    """
    groups = CategoricalDType(["one", "set/two"])
    ranges = {0: (0, 150), 1: (0, 150), 2: (10, 110)}
    codes, ids, times, poses = [], [], [], []
    for code in range(2):
        for individual, (first, stop) in ranges.items():
            t = np.arange(first, stop)
            x = 100.0 * individual + t + 20
            y = np.full(len(t), 50.0 + 20 * individual)
            codes.append(np.full(len(t), code, dtype=np.uint8))
            ids.append(np.full(len(t), individual, dtype=np.int64))
            times.append(t * timestep + offset)
            poses.append(
                np.stack([np.stack([x + 8 * k, y], axis=-1) for k in range(3)], axis=1)
            )
    schema = (
        Schema()
        .column("group", groups, None)
        .with_group_key("group")
        .column("id", int, None)
        .with_identity_key("id")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(timestep)
        .column("pose", float, (3, 2))
    )
    buffer = ColumnBuffer(groups, (sum(map(len, codes)),))
    buffer.extend(np.concatenate(codes))
    timestamps = np.concatenate(times)
    columns = {
        "group": buffer.into_column(),
        "id": np.concatenate(ids),
        "timestamp": timestamps,
        "pose": np.ascontiguousarray(np.concatenate(poses)),
    }
    if behavior:
        labels = CategoricalDType(["move", "rest"])
        schema = schema.column("behavior", labels, None)
        buffer = ColumnBuffer(labels, (len(timestamps),))
        buffer.extend((timestamps < 50 * timestep + offset).astype(np.uint8))
        columns["behavior"] = buffer.into_column()
    store = DataStore(schema)
    for key, column in columns.items():
        store = store.with_column(key, column)
    store.to_file(path)
    return path


OBSERVATIONS = """group,actor,recipient,category,start,stop,score
one,0,1,chase,20,39,0.5
one,0,1,background,40,59,0.9
one,1,2,approach,60,80,0.25
set/two,2,0,chase,90,99,0.75
"""


@pytest.fixture
def tracks_file(tmp_path: Path) -> Path:
    """Arrow file with tracks."""
    return write_tracks(tmp_path / "tracks.arrow")


@pytest.fixture
def observations_file(tmp_path: Path) -> Path:
    """CSV file with observations."""
    path = tmp_path / "labels.csv"
    _ = path.write_text(OBSERVATIONS)
    return path


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty page, for tests that do not need the built one."""
    folder = tmp_path / "static"
    folder.mkdir()
    for name in ("index.html", "review.js"):
        _ = (folder / name).write_text("")
    monkeypatch.setattr(_server, "STATIC", folder)
    return folder
