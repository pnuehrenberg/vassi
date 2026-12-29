"""Download the training file of task 1 of the CalMS21 dataset, and convert it."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers import extract_observations
from vassi.containers.dataset import Dataset
from vassi.trajectory import Schema
from vassi.trajectory.view import TimestampedView

from ._download import fetch

URL = (
    "https://data.caltech.edu/records/s0vdx-0k302/files/"
    "task1_classic_classification.zip?download=1"
)
SHA256 = "f1cd2f46771cc3834020d187604da53e5ff330121f5a816146f14192fb0bf427"
TRAINING_FILE = "task1_classic_classification/calms21_task1_train.json"

# In the order of the file, which numbers the mice and the categories from 0.
MICE = ["resident", "intruder"]
CATEGORIES = ["attack", "investigation", "mount", "other"]
COLORS = {
    "attack": "#FC8D62",
    "investigation": "#8DA0CB",
    "mount": "#66C2A5",
    "other": "#DDDDDD",
}

# The drawing of a mouse, see `figures.Animal`. The keypoints are at their median
# positions in the tracks, in pixels from the neck. The paper of the dataset lists the
# left ear and the left hip first. In the tracks, the right ones come first, as in MARS,
# the software that made them.
POSE = {
    "nose": (60, 0),
    "right_ear": (15, 27),
    "left_ear": (15, -27),
    "neck": (0, 0),
    "right_hip": (-70, 37),
    "left_hip": (-70, -37),
    "tail_base": (-121, 0),
}
LABELS = {
    "nose": (90, 0),
    "right_ear": (15, 62),
    "left_ear": (15, -62),
    "neck": (-20, 62),
    "right_hip": (-70, 62),
    "left_hip": (-70, -62),
    "tail_base": (-121, 62),
}
TRUNK = ["nose", "neck", "tail_base"]
LINES = [
    TRUNK,
    ["left_ear", "neck", "right_ear"],
    ["left_hip", "tail_base", "right_hip"],
]
SHAPES = {
    "tail": (
        ["neck", "tail_base"],
        0.25,
        [(-105, 0), (-108, -7), (-135, -5), (-200, -4), (-285, -3), (-292, 0)],
    ),
    "trunk": (
        TRUNK,
        0.5,
        [
            (67, 0),
            (64, -7),
            (42, -18),
            (18, -24),
            (-6, -24),
            (-28, -32),
            (-58, -44),
            (-90, -46),
            (-114, -34),
            (-127, -12),
            (-129, 0),
        ],
    ),
    "ears": (
        ["nose", "neck", "left_ear"],
        0.25,
        [(29, -24), (24, -40), (7, -45), (-4, -33), (3, -19), (18, -16)],
    ),
    "eyes": (
        TRUNK,
        0.85,
        [(44, -14), (42, -11), (38, -11.5), (36, -15), (38, -18), (42, -17)],
    ),
}


class Group(TypedDict):
    """The entries of one group in the file that the conversion reads."""

    keypoints: list[list[list[list[float]]]]
    annotations: list[int]


def download(folder: Path) -> tuple[Path, Path]:
    """Download and convert the tracks and annotations, unless they are already there.

    The conversion reads 1.2 GB of text and needs about 3 GB of memory.

    Args:
        folder: Where to write the files. It is created if it does not exist.

    Returns:
        The path of the tracks, for
        :meth:`~vassi.containers.dataset.Dataset.from_file`, and the path of the
        annotated intervals, for
        :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.from_file`.
    """
    tracks = folder / "mice_tracks.arrow"
    annotations = folder / "mice_annotations.arrow"
    if not (tracks.exists() and annotations.exists()):
        archive = fetch(URL, folder / "task1_classic_classification.zip", SHA256)
        _convert(_read(archive), tracks, annotations)
    return tracks, annotations


def _read(archive: Path) -> dict[str, Group]:
    """Read the groups of the training file, without unpacking the archive."""
    with zipfile.ZipFile(archive) as files, files.open(TRAINING_FILE) as file:
        content = cast(dict[str, dict[str, Group]], json.load(file))
    (groups,) = content.values()  # one annotator
    # "task1/train/mouse001_task1_annotator1" becomes "mouse001".
    return {key.split("/")[-1].split("_")[0]: groups[key] for key in groups}


def _convert(groups: dict[str, Group], tracks: Path, annotations: Path) -> None:
    """Write the tracks and the annotated intervals to two Arrow files."""
    group_dtype = CategoricalDType(list(groups))
    mouse_dtype = CategoricalDType(MICE)
    schema = (
        Schema()
        .column("keypoints", float, (7, 2))
        .column("mouse", mouse_dtype, None)
        .with_identity_key("mouse")
        .column("group", group_dtype, None)
        .with_group_key("group")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
        .column("behavior", CategoricalDType(CATEGORIES), None)
    )
    n_rows = sum(len(MICE) * len(group["annotations"]) for group in groups.values())
    buffers = {name: schema.buffer(name, n_rows) for name in schema.keys()}
    for name, group in groups.items():
        keypoints = np.array(group["keypoints"], dtype=np.float64)
        labels = np.array(group["annotations"], dtype=np.uint8)
        length = len(labels)
        for index, mouse in enumerate(MICE):
            # The file has all x before all y.
            buffers["keypoints"].extend(keypoints[:, index].swapaxes(-1, -2))
            buffers["mouse"].fill_repeating(mouse_dtype.encode(mouse), count=length)
            buffers["group"].fill_repeating(group_dtype.encode(name), count=length)
            buffers["timestamp"].extend(np.arange(length, dtype=np.float64))
            buffers["behavior"].extend(labels)

    behavior = buffers.pop("behavior").into_column()
    store = DataStore(schema)
    for name, buffer in buffers.items():
        store = store.with_column(name, buffer.into_column())
    store.to_file(tracks)

    labeled = store.with_column("behavior", behavior)
    dataset = Dataset.from_view(
        TimestampedView(labeled.as_view(), schema), element_type="dyad"
    )
    # The labels describe the behavior of the resident.
    residents = dataset.with_selection(["resident"])
    extract_observations(residents, column="behavior").to_file(annotations)
