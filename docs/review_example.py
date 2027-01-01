"""The live example of the documentation, as a page without a server.

Three rats move in an arena. The video is drawn from their tracks. The page reads files
with the answers of a server, and does not need the server itself.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import av
import numpy as np
import skia
from example_rats import HEIGHT, KEYPOINTS, RATS, WIDTH, Interval, Points, simulate

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.review._project import Project
from vassi.review._server import STATIC, Server
from vassi.review._session import Session
from vassi.review._tables import label_column
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema

SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (3, 4),
    (3, 5),
    (4, 6),
    (5, 6),
    (6, 7),
    (7, 8),
]
RATE, FRAMES = 25, 1000
# The rats move according to this table.
ANNOTATIONS: list[Interval] = [
    (60, 139, "rat_a", "rat_b", "approach"),
    (140, 289, "rat_a", "rat_b", "following"),
    (330, 409, "rat_c", "rat_a", "approach"),
    (410, 459, "rat_c", "rat_a", "attack"),
    (520, 609, "rat_b", "rat_c", "approach"),
    (610, 729, "rat_b", "rat_c", "following"),
    (780, 859, "rat_a", "rat_c", "approach"),
    (860, 904, "rat_a", "rat_c", "attack"),
]
# What a classifier could have found, with late starts, wrong labels and a false
# prediction.
PREDICTIONS: list[Interval] = [
    (71, 136, "rat_a", "rat_b", "approach"),
    (137, 214, "rat_a", "rat_b", "following"),
    (221, 291, "rat_a", "rat_b", "following"),
    (338, 402, "rat_c", "rat_a", "approach"),
    (403, 461, "rat_c", "rat_a", "attack"),
    (476, 497, "rat_b", "rat_a", "approach"),
    (533, 640, "rat_b", "rat_c", "approach"),
    (641, 725, "rat_b", "rat_c", "following"),
    (792, 851, "rat_a", "rat_c", "approach"),
    (852, 880, "rat_a", "rat_c", "following"),
    (881, 907, "rat_a", "rat_c", "attack"),
]
PROBABILITIES = [0.93, 0.88, 0.71, 0.95, 0.9, 0.52, 0.81, 0.86, 0.97, 0.55, 0.89]
FUR = {"rat_a": "#F2EEE6", "rat_b": "#8A6B4F", "rat_c": "#4A4A50"}


def write_tracks(path: Path, keypoints: Points) -> None:
    """Write the tracks as in the guide on the import of tracks."""
    schema = (
        Schema()
        .column("keypoints", float, (len(KEYPOINTS), 2))
        .column("rat_id", CategoricalDType(RATS), None)
        .with_identity_key("rat_id")
        .column("session", CategoricalDType(["session_01"]), None)
        .with_group_key("session")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    store = (
        DataStore(schema)
        .with_column(
            "keypoints", np.ascontiguousarray(keypoints.reshape(-1, len(KEYPOINTS), 2))
        )
        .with_column("rat_id", np.repeat(np.arange(len(RATS)), FRAMES).astype(np.uint8))
        .with_column("session", np.zeros(len(RATS) * FRAMES, dtype=np.uint8))
        .with_column("timestamp", np.tile(np.arange(float(FRAMES)), len(RATS)))
    )
    store.to_file(path)


def interval_table(rows: Sequence[Interval]) -> QuantizedIntervalTable:
    """A table with one row for each interval."""
    start, stop, *labels = zip(*rows, strict=True)
    table = QuantizedIntervalTable(np.array(start), np.array(stop))
    for key, values in zip(("actor", "recipient", "category"), labels, strict=True):
        table = table.with_column(key, label_column([str(value) for value in values]))
    return table.with_column("group", label_column(["session_01"] * len(rows)))


def draw_rat(
    canvas: skia.Canvas,
    points: Points,
    fur: str,
) -> None:
    """Draw a rat from above."""
    (
        snout,
        left_ear,
        right_ear,
        neck,
        left_hip,
        right_hip,
        tail_base,
        tail_mid,
        tail_tip,
    ) = points
    color = skia.Color4f(skia.ColorSetRGB(*bytes.fromhex(fur[1:])))
    pink = skia.Color4f(skia.ColorSetRGB(214, 160, 150))
    fill = skia.Paint(AntiAlias=True, Color4f=color)
    skin = skia.Paint(AntiAlias=True, Color4f=pink)
    tail = skia.Paint(
        AntiAlias=True, Color4f=pink, Style=skia.Paint.kStroke_Style, StrokeWidth=4
    )
    tail.setStrokeCap(skia.Paint.kRound_Cap)
    # The curve passes through the middle of the tail.
    control = 2 * tail_mid - (tail_base + tail_tip) / 2
    path = skia.Path().moveTo(*tail_base).quadTo(*control, *tail_tip)
    canvas.drawPath(path, tail)
    # The body is a row of circles, which are the largest at the hips.
    hips = (left_hip + right_hip) / 2
    for t in np.linspace(0, 1, 30):
        canvas.drawCircle(*(tail_base + t * (hips - tail_base)), 11 + 7 * t, fill)
        canvas.drawCircle(*(hips + t * (neck - hips)), 18 - 6 * t, fill)
        canvas.drawCircle(*(neck + t * (snout - neck)), 12 - 8 * t, fill)
    for ear in (left_ear, right_ear):
        canvas.drawCircle(*ear, 6, fill)
        canvas.drawCircle(*ear, 3.5, skin)
    canvas.drawCircle(*snout, 3, skin)


def write_video(path: Path, keypoints: Points) -> None:
    """Draw the arena with the rats."""
    floor = skia.Paint(AntiAlias=True, Color=skia.ColorSetRGB(190, 182, 166))
    shelter = skia.Paint(AntiAlias=True, Color=skia.ColorSetRGB(120, 92, 70))
    food = skia.Paint(AntiAlias=True, Color=skia.ColorSetRGB(226, 226, 230))
    image = np.empty((HEIGHT, WIDTH, 4), dtype=np.uint8)
    surface = skia.Surface(image)
    options = {"preset": "slow", "crf": "30", "g": str(RATE), "tune": "animation"}
    with av.open(path, "w", options={"movflags": "faststart"}) as target:
        stream = target.add_stream("libx264", rate=RATE, options=options)
        stream.codec_context.width, stream.codec_context.height = WIDTH, HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for frame in range(FRAMES):
            with surface as canvas:
                canvas.clear(skia.ColorSetRGB(92, 88, 82))
                canvas.drawRoundRect(
                    skia.Rect(16, 16, WIDTH - 16, HEIGHT - 16), 24, 24, floor
                )
                canvas.drawRoundRect(skia.Rect(40, 40, 130, 100), 10, 10, shelter)
                canvas.drawCircle(WIDTH - 60, 60, 20, food)
                for rat, points in zip(RATS, keypoints[:, frame], strict=True):
                    draw_rat(canvas, points, FUR[rat])
            target.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgba")))
        target.mux(stream.encode())


def save_answers(project: Project, folder: Path) -> None:
    """Save everything that the page reads from its server."""
    server = Server()
    server.start()
    path = server.add(Session(project, None, {}))

    def fetch(name: str) -> bytes:
        address = f"http://127.0.0.1:{server.port}{path}api/{name}"
        with urlopen(Request(address, headers={"Range": "bytes=0-"})) as response:
            return response.read()

    def save(name: str, content: bytes) -> None:
        file = folder / "api" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        _ = file.write_bytes(content)

    state = json.loads(fetch("state"))
    for table in state["tables"].values():
        name = f"tables/{table['id']}"
        content = json.loads(fetch(name))
        for column in content["columns"]:
            column["editable"] = False
        save(name, json.dumps(content).encode())
    for group in state["groups"]:
        for track in group["tracks"].values():
            save(f"tracks/{track}", fetch(f"tracks/{track}"))
        if group["video"] is None:
            continue
        sources = project.videos[str(group["id"])]
        for file, source in zip(group["video"]["files"], sources, strict=True):
            save(f"videos/{file}/times", fetch(f"videos/{file}/times"))
            _ = copyfile(source, folder / "api" / "videos" / file / "file")
    # The paths belong to the computer on which the files are written.
    settings = state["project"]["settings"]
    files = {"tracks": None, "observations": {}, "videos": {}}
    state |= {
        "read_only": True,
        "folder": "",
        "project": {**files, "settings": settings},
    }
    save("state", json.dumps(state).encode())
    server.remove(path)


def write_example(folder: Path) -> None:
    """Write the script of the page and its data."""
    rmtree(folder, ignore_errors=True)
    keypoints = simulate(ANNOTATIONS, FRAMES, rate=RATE, seed=3)
    predictions = interval_table(PREDICTIONS)
    predictions = predictions.with_column("probability", np.array(PROBABILITIES))
    with TemporaryDirectory() as temporary:
        source = Path(temporary)
        write_tracks(source / "rats.arrow", keypoints)
        interval_table(ANNOTATIONS).to_file(source / "annotations.arrow")
        predictions.to_file(source / "predictions.arrow")
        write_video(source / "session_01.mp4", keypoints)
        project = Project(
            tracks=source / "rats.arrow",
            observations={
                name: source / f"{name}.arrow"
                for name in ("predictions", "annotations")
            },
            videos={"session_01": [source / "session_01.mp4"]},
            settings={"render": {"segments": [list(segment) for segment in SKELETON]}},
        )
        save_answers(project, folder)
    for file in (STATIC / "review.js", *STATIC.glob("licenses*.md")):
        _ = copyfile(file, folder / file.name)


if __name__ == "__main__":
    write_example(Path(__file__).parent / "_static" / "review")
