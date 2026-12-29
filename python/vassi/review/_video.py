"""Video files with a frame-exact timeline, alone or as a sequence."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from functools import cached_property
from itertools import chain
from pathlib import Path

import av
import numpy as np
from av import VideoFrame, VideoStream
from numpy.typing import NDArray

from ._files import file_id

# A seek can land behind the requested frame by as many frames as the codec reorders.
MAX_REORDERED_FRAMES = 16
# The files of one video can differ this much in their average rate, for example after a
# frame was dropped in one of them.
RATE_TOLERANCE = 0.01


def nearest_index(times: NDArray[np.float64], time: float) -> int:
    """Position of the entry of the sorted ``times`` that is closest to ``time``."""
    right = int(np.searchsorted(times, time))
    if right == 0:
        return 0
    if right == len(times) or time - times[right - 1] <= times[right] - time:
        return right - 1
    return right


def constant_step(stream: VideoStream) -> int:
    """Ticks between two frames, or 0 if the index lists them at different distances.

    The index also contains frames that are not shown because the file was cut without
    encoding it again. Their number is not known without reading the file.
    """
    index = stream.index_entries
    if len(index) < 2 or len(index) != stream.frames:
        return 0
    if any(entry.is_discard for entry in index):
        return 0
    steps = np.unique(np.diff([entry.timestamp for entry in index]))
    return int(steps[0]) if len(steps) == 1 else 0


class Video:
    """A video file. Frames are counted from 0 in the order in which they are shown.

    ``width`` and ``height`` are the size of the upright picture.
    """

    width: int
    height: int

    def __init__(self, path: Path) -> None:
        self.path: Path = path
        self.id: str = file_id(path)
        with av.open(path) as container:
            if not container.streams.video:
                raise ValueError(f"{path} does not contain a video stream")
            stream = container.streams.video[0]
            size = (stream.codec_context.width, stream.codec_context.height)
            frame = next(container.decode(stream), None)
            if frame is None:
                raise ValueError(f"{path} does not contain any frames")
            sideways = frame.rotation % 180 == 90
            self.width, self.height = reversed(size) if sideways else size
            rate = stream.average_rate
            if not rate:
                raise ValueError(f"{path} does not have a frame rate")
            self.rate: Fraction = Fraction(rate.numerator, rate.denominator)

    @cached_property
    def times(self) -> NDArray[np.float64]:
        """Presentation time of every frame in seconds, as the browser reports it.

        The index of the file gives the times if they are regular. Otherwise, all
        packets are read.
        """
        with av.open(self.path) as container:
            stream = container.streams.video[0]
            base = float(stream.time_base or 0)
            step = constant_step(stream)
            if step:
                start = next(container.decode(stream)).pts or 0
                return (
                    start + np.arange(stream.frames, dtype=np.float64) * step
                ) * base
            packets = container.demux(stream)
            stamps = [p.pts for p in packets if p.pts is not None and not p.is_discard]
        return np.sort(np.asarray(stamps, dtype=np.float64)) * base

    def frames(self, first: int, last: int) -> Iterator[tuple[int, VideoFrame]]:
        """Decode the frames from ``first`` to ``last``, both included."""
        margin = MAX_REORDERED_FRAMES
        while True:
            with av.open(self.path) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_type = "AUTO"
                from_start = margin >= first
                if not from_start:
                    target = self.times[first - margin] / float(stream.time_base or 1)
                    container.seek(int(target), stream=stream)
                decoded = container.decode(stream)
                start = next(decoded, None)
                # In some formats, a seek lands at a keyframe behind its target.
                if from_start or (start is not None and self._number(start) <= first):
                    frames = decoded if start is None else chain([start], decoded)
                    yield from self._select(frames, first, last)
                    return
            margin *= 8

    def _number(self, frame: VideoFrame) -> int:
        return nearest_index(self.times, frame.time or 0.0)

    def _select(
        self, frames: Iterator[VideoFrame], first: int, last: int
    ) -> Iterator[tuple[int, VideoFrame]]:
        expected = first
        for frame in frames:
            number = self._number(frame)
            if number < expected:
                continue
            if number > expected:
                break
            yield number, frame
            expected += 1
            if expected > last:
                return
        raise ValueError(f"frame {expected} of {self.path.name} cannot be decoded")


class VideoSequence:
    """Consecutive video files with one count of frames."""

    def __init__(self, videos: list[Video]) -> None:
        first = videos[0]
        for video in videos[1:]:
            same_size = (video.width, video.height) == (first.width, first.height)
            if not same_size or abs(video.rate / first.rate - 1) > RATE_TOLERANCE:
                raise ValueError(
                    f"{first.path.name} and {video.path.name} "
                    + "differ in size or frame rate"
                )
        self.videos: list[Video] = videos
        self.width: int = first.width
        self.height: int = first.height
        self.rate: Fraction = first.rate

    @cached_property
    def count(self) -> int:
        """Number of frames of all files."""
        return sum(len(video.times) for video in self.videos)

    def frames(self, first: int, last: int) -> Iterator[tuple[float, VideoFrame]]:
        """Decode the frames from ``first`` to ``last``, both included.

        The times count from the start of the sequence, in seconds.
        """
        if not 0 <= first <= last < self.count:
            raise ValueError(f"the video does not have the frames {first} to {last}")
        offset, start = 0, 0.0
        for video in self.videos:
            times = video.times
            stop = offset + len(times)
            if first < stop and offset <= last:
                for number, frame in video.frames(
                    max(first - offset, 0), min(last, stop - 1) - offset
                ):
                    yield start + float(times[number] - times[0]), frame
            offset = stop
            start += float(times[-1] - times[0]) + float(1 / video.rate)
