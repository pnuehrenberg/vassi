from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from av import FFmpegError
from numpy.typing import NDArray

from vassi.review._video import Video, VideoSequence, constant_step, nearest_index

from .conftest import read_number, write_video

NAMES = (
    *("reordered", "late", "variable", "mpeg4"),
    *("trimmed", "trimmed_variable", "avi", "mpg", "gap", "no_edit_list"),
)


def shown_frames(path: Path) -> list[tuple[int, float]]:
    """Number in the picture and time of every frame that a player shows."""
    with av.open(path) as container:
        return [
            (
                read_number(frame.to_ndarray(format="rgb24").astype(np.uint8)),
                frame.time or 0.0,
            )
            for frame in container.decode(container.streams.video[0])
        ]


def numbers(frames: list[NDArray[np.uint8]]) -> list[int]:
    return [read_number(frame) for frame in frames]


def test_nearest_index_picks_the_closer_neighbor() -> None:
    times = np.array([0.0, 1.0, 3.0])
    assert [nearest_index(times, t) for t in (-1, 0.4, 0.6, 1.9, 2.1, 9)] == [
        0,
        0,
        1,
        1,
        2,
        2,
    ]


@pytest.mark.parametrize("name", NAMES)
def test_times_are_those_of_the_shown_frames(
    videos: dict[str, Path], name: str
) -> None:
    expected = [time for _, time in shown_frames(videos[name])]
    np.testing.assert_allclose(Video(videos[name]).times, expected, atol=1e-6)


def test_regular_files_are_not_read_completely(videos: dict[str, Path]) -> None:
    regular = []
    for name in NAMES:
        with av.open(videos[name]) as container:
            regular.append((name, constant_step(container.streams.video[0]) > 0))
    assert {name for name, constant in regular if constant} >= {
        "reordered",
        "late",
        "mpeg4",
    }
    assert not dict(regular)["variable"]
    assert not dict(regular)["trimmed"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("first", "count"), [(0, 10), (1, 3), (57, 19), (-10, 10)])
def test_frames_have_the_requested_numbers(
    videos: dict[str, Path], name: str, first: int, count: int
) -> None:
    video = Video(videos[name])
    first %= len(video.times)
    decoded = list(video.frames(first, first + count - 1))
    assert [number for number, _ in decoded] == list(range(first, first + count))
    images = [frame.to_ndarray(format="rgb24").astype(np.uint8) for _, frame in decoded]
    expected = [number for number, _ in shown_frames(videos[name])][
        first : first + count
    ]
    assert numbers(images) == expected


def test_sequence_continues_the_count(videos: dict[str, Path]) -> None:
    sequence = VideoSequence([Video(videos["reordered"]), Video(videos["late"])])
    assert sequence.count == 300
    frames = list(sequence.frames(147, 152))
    images = [frame.to_ndarray(format="rgb24").astype(np.uint8) for _, frame in frames]
    assert numbers(images) == [147, 148, 149, 0, 1, 2]
    times = [time for time, _ in frames]
    np.testing.assert_allclose(times, np.arange(147, 153) * 1001 / 30000, atol=1e-6)
    with pytest.raises(ValueError, match="does not have the frames"):
        _ = list(sequence.frames(299, 300))


def test_parts_must_have_the_same_frame_rate(
    videos: dict[str, Path], tmp_path: Path
) -> None:
    slow = write_video(tmp_path / "slow.mp4", frames=20, durations=(3600,))
    with pytest.raises(ValueError, match="differ in size or frame rate"):
        _ = VideoSequence([Video(videos["reordered"]), Video(slow)])
    # A missing frame changes the average a little.
    parts = [
        write_video(tmp_path / "1.mp4", durations=(3000,)),
        write_video(tmp_path / "2.mp4", durations=(3000,), gap=3000),
    ]
    first, second = map(Video, parts)
    assert first.rate == Fraction(30) != second.rate
    assert VideoSequence([first, second]).count == 300


def test_file_without_frames_is_an_error(tmp_path: Path) -> None:
    empty = write_video(tmp_path / "empty.avi", "mpeg4", frames=1)
    data = empty.read_bytes()
    _ = empty.write_bytes(data[: data.index(b"movi") + 4])
    with pytest.raises((ValueError, FFmpegError)):
        _ = Video(empty)
