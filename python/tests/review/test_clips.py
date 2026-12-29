import time
from base64 import b64encode
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest
import skia
from numpy.typing import NDArray

from vassi.review._clips import (
    MAX_FILES,
    Clip,
    ClipRequest,
    Clips,
    Overlay,
    Region,
    Sources,
    Span,
)
from vassi.review._video import Video, VideoSequence

from .conftest import HEIGHT, WIDTH, read_number

FULL = Region(x=0, y=0, width=WIDTH, height=HEIGHT)


@pytest.fixture
def clips() -> Iterator[Clips]:
    clips = Clips()
    yield clips
    clips.close()


def finished(clip: Clip) -> Clip:
    deadline = time.monotonic() + 20
    while clip.state == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return clip


def request(
    first: int,
    last: int,
    purpose: Literal["playback", "download"] = "playback",
    region: Region = FULL,
    background: str | None = None,
    overlay: Overlay | None = None,
) -> ClipRequest:
    return ClipRequest(
        group="one",
        first=first,
        last=last,
        purpose=purpose,
        region=region,
        width=WIDTH,
        height=HEIGHT,
        background=background,
        rate=25,
        overlay=overlay,
    )


def images(path: Path) -> list[tuple[NDArray[np.uint8], float]]:
    with av.open(path) as container:
        return [
            (frame.to_ndarray(format="rgb24").astype(np.uint8), frame.time or 0.0)
            for frame in container.decode(container.streams.video[0])
        ]


@pytest.mark.parametrize(
    "name", ["reordered", "late", "variable", "mpeg4", "avi", "mpg"]
)
@pytest.mark.parametrize("purpose", ["playback", "download"])
def test_clip_has_the_requested_frames_at_their_times(
    videos: dict[str, Path],
    clips: Clips,
    name: str,
    purpose: Literal["playback", "download"],
) -> None:
    video = Video(videos[name])
    sources = Sources(VideoSequence([video]), None)
    clip = finished(clips.start(request(57, 75, purpose), sources))
    assert (clip.state, clip.error) == ("finished", None)
    decoded = images(clip.path)
    assert [read_number(image) for image, _ in decoded] == list(range(57, 76))
    np.testing.assert_allclose([time for _, time in decoded], clip.times, atol=2e-5)
    np.testing.assert_allclose(
        clip.times, video.times[57:76] - video.times[57], atol=2e-5
    )


def test_clip_continues_over_the_end_of_a_file(
    videos: dict[str, Path], clips: Clips
) -> None:
    sequence = VideoSequence([Video(videos["reordered"]), Video(videos["late"])])
    clip = finished(clips.start(request(148, 152), Sources(sequence, None)))
    assert [read_number(image) for image, _ in images(clip.path)] == [148, 149, 0, 1, 2]


def overlay(spans: list[Span]) -> Overlay:
    return Overlay(
        column="pose",
        keypoints=[0],
        segments=[(0, 1)],
        line_width=8,
        radius=12,
        spans=spans,
    )


def test_overlay_is_drawn_in_the_region(clips: Clips) -> None:
    # One individual with two keypoints moves 10 pixels per frame, and is missing in
    # frame 2.
    tracks = np.array([[[100 + 10 * t, 200], [100 + 10 * t, 260]] for t in range(4)])
    tracks = tracks[np.newaxis].astype(np.float32)
    tracks[0, 2] = np.nan
    picture = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    picture[300:340, 500:600] = (255, 255, 255, 255)
    image = skia.Image.fromarray(picture, colorType=skia.kRGBA_8888_ColorType)
    labels = b64encode(bytes(image.encodeToData())).decode()
    spans = [
        Span(first=0, last=2, colors=[(0, "#FF0000")], labels=labels),
        Span(first=3, last=3, colors=[(0, "#0000FF")], labels=None),
    ]
    region = Region(x=50, y=150, width=WIDTH // 2, height=HEIGHT // 2)
    job = request(0, 3, "download", region, "#00FF00", overlay(spans))
    decoded = images(finished(clips.start(job, Sources(None, tracks))).path)
    assert len(decoded) == 4
    np.testing.assert_allclose(
        [time for _, time in decoded], np.arange(4) / 25, atol=2e-5
    )
    for number, color in ((0, (255, 0, 0)), (1, (255, 0, 0)), (3, (0, 0, 255))):
        image = decoded[number][0]
        x, y = 2 * (100 + 10 * number - 50), 2 * (200 - 150)
        for spot in ((y, x), (y + 60, x)):
            np.testing.assert_allclose(image[spot], color, atol=12)
        np.testing.assert_allclose(image[y, x + 30], (0, 255, 0), atol=12)
        label = (255, 255, 255) if number < 3 else (0, 255, 0)
        np.testing.assert_allclose(image[320, 550], label, atol=12)
    without_label = decoded[2][0][:280].astype(int)
    assert np.ptp(without_label, axis=(0, 1)).max() < 12


def test_colors_of_the_video_are_kept(videos: dict[str, Path], clips: Clips) -> None:
    sequence = VideoSequence([Video(videos["reordered"])])
    plain = finished(clips.start(request(5, 5), Sources(sequence, None)))
    painted = finished(
        clips.start(
            request(5, 5, "download", overlay=overlay([])), Sources(sequence, None)
        )
    )
    for clip in (plain, painted):
        np.testing.assert_allclose(
            images(clip.path)[0][0][200, 300], (90, 90, 90), atol=3
        )


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_videos_are_turned_upright(
    videos: dict[str, Path], clips: Clips, angle: int
) -> None:
    video = Video(videos[f"rotated_{angle}"])
    size = (WIDTH, HEIGHT) if angle == 180 else (HEIGHT, WIDTH)
    assert (video.width, video.height) == size
    region = Region(x=0, y=0, width=video.width, height=video.height)
    job = request(7, 8, region=region).model_copy(
        update={"width": size[0], "height": size[1]}
    )
    decoded = images(
        finished(clips.start(job, Sources(VideoSequence([video]), None))).path
    )
    upright = [np.rot90(image, -angle // 90) for image, _ in decoded]
    assert [read_number(image) for image in upright] == [7, 8]


def test_finished_clips_are_reused(videos: dict[str, Path], clips: Clips) -> None:
    sources = Sources(VideoSequence([Video(videos["variable"])]), None)
    first = clips.start(request(0, 149), sources)
    second = clips.start(request(0, 149), sources)
    clips.cancel(first.id)
    assert finished(first).error == "canceled"
    assert not first.path.exists()
    assert finished(second).state == "finished"
    assert clips.start(request(0, 149), sources) is second


def test_other_tracks_need_another_clip(clips: Clips) -> None:
    spans = [Span(first=0, last=0, colors=[(0, "#FF0000")], labels=None)]
    job = request(0, 0, "download", background="#000000", overlay=overlay(spans))
    tracks = np.full((1, 1, 2, 2), 100, dtype=np.float32)
    first = finished(clips.start(job, Sources(None, tracks)))
    assert clips.start(job, Sources(None, tracks.copy())) is first
    assert clips.start(job, Sources(None, tracks + 1)) is not first


def test_clips_in_use_are_kept(videos: dict[str, Path], clips: Clips) -> None:
    sources = Sources(VideoSequence([Video(videos["reordered"])]), None)
    used = finished(clips.start(request(0, 0), sources))
    for frame in range(1, MAX_FILES + 3):
        _ = finished(clips.start(request(frame, frame), sources))
        assert clips.start(request(0, 0), sources) is used
    assert used.path.exists()
    with pytest.raises(ValueError, match="does not exist anymore"):
        _ = clips["unknown"]


def test_error_of_a_clip_is_reported(videos: dict[str, Path], clips: Clips) -> None:
    sources = Sources(VideoSequence([Video(videos["variable"])]), None)
    clip = finished(clips.start(request(140, 150), sources))
    assert clip.error == "the video does not have the frames 140 to 150"
    assert finished(clips.start(request(1, 2), Sources(None, None))).error is not None
