"""H.264 files of short intervals: for playback, or with the overlay for a download."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import Literal

import av
import numpy as np
import skia
from av import VideoFrame
from av.filter import Graph
from numpy.typing import NDArray
from pydantic import BaseModel

from ._errors import explain
from ._video import VideoSequence

TICKS_PER_SECOND = 90_000
MAX_FILES = 32
# Filters that turn a frame upright, by its counterclockwise rotation in degrees.
UPRIGHT_FILTERS = {
    0: [],
    90: ["transpose=cclock"],
    180: ["hflip", "vflip"],
    270: ["transpose=clock"],
}
# Browsers assume this limit between the color matrices BT.601 and BT.709 for unmarked
# videos.
MIN_HD_HEIGHT = 720
# Numbers of the color matrices in video files, from ITU-T H.273.
COLOR_MATRICES = {1: "bt709", 5: "bt601", 6: "bt601", 9: "bt2020"}
BT709 = 1
VIDEO_RANGE, FULL_RANGE = 1, 2
ENCODER_OPTIONS: dict[str, dict[str, str]] = {
    # Without reordered frames and with many keyframes, each frame is quick to reach.
    "playback": {"preset": "superfast", "tune": "zerolatency", "crf": "23", "g": "15"},
    "download": {"preset": "veryfast", "crf": "17"},
}


class Region(BaseModel):
    """Part of the video in pixels of the video."""

    x: int
    y: int
    width: int
    height: int


class Span(BaseModel):
    """Consecutive frames in which colors and labels stay the same.

    ``colors`` contains the position and the color of each individual in the order of
    drawing. ``labels`` is a transparent PNG image of the size of the clip.
    """

    first: int
    last: int
    colors: list[tuple[int, str]]
    labels: str | None


class Overlay(BaseModel):
    """Tracks and labels in front of the video. Lengths are in pixels of the clip."""

    column: str
    keypoints: list[int]
    segments: list[tuple[int, int]]
    line_width: float
    radius: float
    spans: list[Span]


class ClipRequest(BaseModel):
    """Content of a clip.

    Without a ``background`` color, the video of the group is shown.
    """

    group: str
    first: int
    last: int
    purpose: Literal["playback", "download"]
    region: Region
    width: int
    height: int
    background: str | None = None
    rate: float
    overlay: Overlay | None = None


@dataclass(frozen=True)
class Sources:
    """Data for a clip.

    ``tracks`` has the shape ``(individuals, timestamps, keypoints, 2)``.
    """

    video: VideoSequence | None
    tracks: NDArray[np.float32] | None


class Canceled(Exception):
    """The clip is not needed anymore."""


@dataclass
class Clip:
    """A clip that is written in the background."""

    id: str
    content: str
    """Describes the video files and the request.

    Clips with the same content are equal.
    """
    request: ClipRequest
    path: Path
    times: list[float] = field(default_factory=list)
    state: Literal["running", "finished", "failed"] = "running"
    error: str | None = None
    canceled: bool = False

    @property
    def total(self) -> int:
        """Number of frames."""
        return self.request.last - self.request.first + 1


def color_matrix(frame: VideoFrame) -> tuple[str, int]:
    """Name and number of the color matrix of a frame.

    For a frame without this information, it is the matrix that browsers assume.
    """
    unmarked = "bt709" if frame.height >= MIN_HD_HEIGHT else "bt601"
    name = COLOR_MATRICES.get(frame.colorspace, unmarked)
    return name, next(
        number for number, other in COLOR_MATRICES.items() if other == name
    )


def scaled_frames(
    request: ClipRequest, video: VideoSequence, pixel_format: str
) -> Iterator[tuple[float, VideoFrame, int]]:
    """The region of each frame in the size of the clip, with its color matrix."""
    region, graph, matrix, rotation = request.region, None, BT709, 0
    for time, frame in video.frames(request.first, request.last):
        if graph is None or frame.rotation != rotation:
            name, matrix = color_matrix(frame)
            graph, rotation = Graph(), frame.rotation
            graph.link_nodes(
                graph.add_buffer(
                    width=frame.width,
                    height=frame.height,
                    format=frame.format,
                    time_base=Fraction(1, TICKS_PER_SECOND),
                ),
                *(
                    graph.add(*step.split("="))
                    for step in UPRIGHT_FILTERS[rotation % 360]
                ),
                graph.add(
                    "crop",
                    f"{region.width}:{region.height}:{region.x}:{region.y}:exact=1",
                ),
                graph.add(
                    "scale",
                    f"{request.width}:{request.height}:flags=bilinear"
                    + f":in_color_matrix={name}:out_color_matrix={name}:out_range="
                    + ("pc" if pixel_format == "rgba" else "tv"),
                ),
                graph.add("format", pixel_format),
                graph.add("buffersink"),
            ).configure()
        graph.vpush(frame)
        yield time, graph.vpull(), matrix


def plain_frames(
    request: ClipRequest, color: str
) -> Iterator[tuple[float, NDArray[np.uint8]]]:
    """Images of one color at a constant rate."""
    red, green, blue = (int(color[start : start + 2], 16) for start in (1, 3, 5))
    image = np.full(
        (request.height, request.width, 4), (red, green, blue, 255), dtype=np.uint8
    )
    for number in range(request.last - request.first + 1):
        yield number / request.rate, image.copy()


def decode_image(encoded: str) -> skia.Image:
    """Image of a Base64 text.

    Skia decodes the data when it draws, and therefore needs a copy.
    """
    return skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(b64decode(encoded)))


class OverlayPainter:
    """Draws the overlay like `overlay.ts`, with the drawing library of Chrome."""

    def __init__(
        self, request: ClipRequest, tracks: NDArray[np.float32] | None
    ) -> None:
        self._overlay: Overlay | None = request.overlay
        region = request.region
        self._points: NDArray[np.float64] | None = None
        if tracks is not None:
            scale = np.array(
                [request.width / region.width, request.height / region.height]
            )
            self._points = (tracks.astype(np.float64) - [region.x, region.y]) * scale
        self._first: int = request.first
        self._span: Span | None = None
        self._labels: skia.Image | None = None

    def draw(self, image: NDArray[np.uint8], frame: int) -> None:
        """Draw the overlay of a frame on an RGBA image."""
        overlay = self._overlay
        if overlay is None:
            return
        if self._span is None or not self._span.first <= frame <= self._span.last:
            spans = (span for span in overlay.spans if span.first <= frame <= span.last)
            self._span = next(spans, None)
            encoded = self._span and self._span.labels
            self._labels = decode_image(encoded) if encoded else None
        if self._span is None:
            return
        canvas = skia.Canvas(image, colorType=skia.kRGBA_8888_ColorType)
        if self._points is not None:
            for individual, color in self._span.colors:
                self._draw_individual(
                    canvas,
                    overlay,
                    self._points[individual, frame - self._first],
                    color,
                )
        if self._labels is not None:
            canvas.drawImage(self._labels, 0, 0)

    def _draw_individual(
        self,
        canvas: skia.Canvas,
        overlay: Overlay,
        points: NDArray[np.float64],
        color: str,
    ) -> None:
        paint = skia.Paint(AntiAlias=True, Color=skia.Color(*bytes.fromhex(color[1:])))
        missing = np.isnan(points.sum(axis=1))
        path = skia.Path()
        for start, end in overlay.segments:
            if not missing[start] and not missing[end]:
                _ = path.moveTo(*points[start]).lineTo(*points[end])
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(overlay.line_width)
        canvas.drawPath(path, paint)
        paint.setStyle(skia.Paint.kFill_Style)
        for keypoint in overlay.keypoints:
            if not missing[keypoint]:
                canvas.drawCircle(*points[keypoint], overlay.radius, paint)


def painted_frames(
    request: ClipRequest, sources: Sources
) -> Iterator[tuple[float, VideoFrame, int]]:
    """The frames of a clip as they are encoded, with their color matrix."""
    if request.overlay is None and request.background is None and sources.video:
        yield from scaled_frames(request, sources.video, "yuv420p")
        return
    if request.background is not None:
        images = plain_frames(request, request.background)
    elif sources.video is not None:
        images = (
            (time, np.ascontiguousarray(frame.to_ndarray()).astype(np.uint8))
            for time, frame, _ in scaled_frames(request, sources.video, "rgba")
        )
    else:
        raise ValueError("this group does not have a video")
    painter = OverlayPainter(request, sources.tracks)
    for number, (time, image) in enumerate(images, start=request.first):
        painter.draw(image, number)
        frame = VideoFrame.from_ndarray(image, format="rgba").reformat(
            format="yuv420p",
            src_color_range=FULL_RANGE,
            dst_color_range=VIDEO_RANGE,
            dst_colorspace=BT709,
        )
        yield time, frame, BT709


def write_clip(clip: Clip, sources: Sources) -> None:
    """Encode a clip. Its first frame is shown at time 0."""
    request = clip.request
    rate = (
        sources.video.rate
        if sources.video
        else Fraction(request.rate).limit_denominator(1001)
    )
    time_base = Fraction(1, TICKS_PER_SECOND)
    with av.open(
        clip.path, "w", format="mp4", options={"movflags": "faststart"}
    ) as target:
        stream = target.add_stream("libx264", rate=rate)
        stream.time_base = time_base
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = (
            request.width,
            request.height,
            "yuv420p",
        )
        encoder.time_base = time_base
        encoder.options = dict(ENCODER_OPTIONS[request.purpose])
        start = None
        for time, frame, matrix in painted_frames(request, sources):
            if clip.canceled:
                raise Canceled
            if start is None:
                start = time
                encoder.colorspace = matrix
                encoder.color_range = VIDEO_RANGE
            frame.pts = round((time - start) * TICKS_PER_SECOND)
            frame.time_base = time_base
            frame.pict_type = 0
            target.mux(stream.encode(frame))
            clip.times.append(frame.pts / TICKS_PER_SECOND)
        target.mux(stream.encode())


class Clips:
    """Clips in a temporary folder.

    The ones that were not used for the longest time are deleted.
    """

    def __init__(self) -> None:
        self._folder: TemporaryDirectory[str] = TemporaryDirectory(
            prefix="vassi-review-"
        )
        self._clips: dict[str, Clip] = {}
        self._lock: Lock = Lock()

    def __getitem__(self, clip_id: str) -> Clip:
        if clip_id not in self._clips:
            raise ValueError("this clip does not exist anymore")
        return self._clips[clip_id]

    def start(self, request: ClipRequest, sources: Sources) -> Clip:
        """Write a clip in the background, or return an equal one that is finished.

        A running clip is not shared, because it can be canceled.
        """
        if (
            request.width < 2
            or request.height < 2
            or request.width % 2
            or request.height % 2
        ):
            raise ValueError("the size of a clip has to be even")
        files = [video.id for video in sources.video.videos] if sources.video else []
        tracks = b"" if sources.tracks is None else sources.tracks.tobytes()
        content = f"{files}{sha256(tracks).hexdigest()}{request.model_dump_json()}"
        with self._lock:
            for known in self._clips.values():
                if known.content == content and known.state == "finished":
                    # The clips are ordered by their last use.
                    self._clips[known.id] = self._clips.pop(known.id)
                    return known
            clip_id = token_hex(8)
            clip = Clip(
                clip_id, content, request, Path(self._folder.name) / f"{clip_id}.mp4"
            )
            self._clips[clip_id] = clip
            finished = [
                other for other in self._clips.values() if other.state != "running"
            ]
            for old in finished[: max(0, len(self._clips) - MAX_FILES)]:
                del self._clips[old.id]
                old.path.unlink(missing_ok=True)
        Thread(target=self._write, args=(clip, sources), daemon=True).start()
        return clip

    def cancel(self, clip_id: str) -> None:
        """Stop writing a clip."""
        self[clip_id].canceled = self[clip_id].state == "running"

    def close(self) -> None:
        """Stop everything and delete all files."""
        for clip in self._clips.values():
            clip.canceled = True
        self._folder.cleanup()

    @staticmethod
    def _write(clip: Clip, sources: Sources) -> None:
        try:
            write_clip(clip, sources)
        except Exception as error:
            clip.error = "canceled" if isinstance(error, Canceled) else explain(error)
            clip.path.unlink(missing_ok=True)
            clip.state = "failed"
        else:
            clip.state = "finished"
