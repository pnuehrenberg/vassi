"""Prepare four groups of the FlyMABe2022 dataset for vassi."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers import extract_observations
from vassi.containers.dataset import Dataset
from vassi.trajectory import Schema
from vassi.trajectory.view import TimestampedView

URL = (
    "https://huggingface.co/datasets/kristinbranson/FlyMABe2022/resolve/"
    "c705992fbdd74988f0bf7f40fe82fdd8a9731237/testtrain_v3.npz"
)
# The file has 16.7 GB. Its arrays are not compressed, and a part of an array is a
# range of bytes. These are the positions of the first value of three arrays.
X_START = 183  # float32, (keypoint, x or y, timestamp, fly)
LABELS_START = 3_245_501_130  # float64, (category, timestamp, fly)
IDS_START = 3_085_873_390  # int64, (timestamp, fly)
N_TIMESTAMPS = 1_662_647
N_FLIES = 11

# First timestamp and the timestamp after the last one, and the SHA-256 checksum.
GROUPS = {
    "group_1": (
        946_472,
        991_480,
        "5582e6eb05b5b68c7deb048ba3738bcb91349080e739483237f5b701e8d50742",
    ),
    "group_2": (
        991_480,
        1_036_492,
        "f1d0819f1601e3a7d59b17625d4b49c3aa26cca9e1ea4c4b443fd6399dd012cf",
    ),
    "group_3": (
        1_171_563,
        1_216_573,
        "95793df79d0720269ab79f8fe5d25a9218c0e34edc491845b155d25a074b4e4f",
    ),
    "group_4": (
        1_617_641,
        1_662_647,
        "00a8ec847e8f98669b428a7cd35a657349a9391ee436afee38ef5ce78ada622f",
    ),
}
KEYPOINTS = {"head": 2, "thorax": 7, "abdomen": 8, "left_wing": 0, "right_wing": 1}
BEHAVIORS = {"chase": 86, "wing_extension": 89}
COLORS = {"none": "#DDDDDD", "chase": "#B84D3D", "wing_extension": "#66C2A5"}

# The drawing of a fly, see `figures.Animal`. The keypoints are at their median
# positions in the tracks, in millimeters from the base of the thorax.
POSE = {
    "head": (1.45, 0),
    "thorax": (0, 0),
    "abdomen": (-1.1, 0),
    "left_wing": (-1.96, -0.2),
    "right_wing": (-1.96, 0.2),
}
LABELS = {
    "head": (1.95, 0),
    "thorax": (0, 1.1),
    "abdomen": (-1.1, 1.1),
    "left_wing": (-1.96, -1.1),
    "right_wing": (-1.96, 1.1),
}
TRUNK = ["head", "thorax", "abdomen"]
LINES = [TRUNK, ["left_wing", "thorax", "right_wing"]]
SHAPES = {
    "abdomen": (
        TRUNK,
        0.4,
        [
            (0.15, 0),
            (0.12, -0.34),
            (-0.2, -0.46),
            (-0.62, -0.45),
            (-0.95, -0.28),
            (-1.14, -0.1),
            (-1.17, 0),
        ],
    ),
    "first stripe": (
        TRUNK,
        0.7,
        [(-0.24, 0), (-0.24, -0.4), (-0.3, -0.42), (-0.34, -0.4), (-0.34, 0)],
    ),
    "second stripe": (
        TRUNK,
        0.7,
        [(-0.52, 0), (-0.52, -0.39), (-0.58, -0.41), (-0.62, -0.38), (-0.62, 0)],
    ),
    "third stripe": (
        TRUNK,
        0.7,
        [(-0.8, 0), (-0.8, -0.28), (-0.86, -0.3), (-0.92, -0.23), (-0.92, 0)],
    ),
    "wings": (
        ["thorax", "left_wing"],
        0,
        [
            (0.35, -0.34),
            (0.05, -0.5),
            (-0.7, -0.6),
            (-1.4, -0.56),
            (-1.88, -0.4),
            (-2.06, -0.14),
            (-1.8, 0.2),
            (-1.2, 0.4),
            (-0.6, 0.3),
            (-0.1, 0),
            (0.3, -0.22),
        ],
    ),
    "antennae": (
        TRUNK,
        0.25,
        [(1.4, -0.06), (1.58, -0.06), (1.66, -0.16), (1.58, -0.2), (1.4, -0.14)],
    ),
    "head": (
        TRUNK,
        0.4,
        [(1.5, 0), (1.49, -0.26), (1.25, -0.45), (1.02, -0.34), (1.0, 0)],
    ),
    "eyes": (
        TRUNK,
        0.85,
        [(1.42, -0.18), (1.46, -0.4), (1.24, -0.55), (1.02, -0.45), (1.12, -0.26)],
    ),
    "thorax": (
        TRUNK,
        0.5,
        [
            (1.04, 0),
            (1.03, -0.26),
            (0.75, -0.5),
            (0.3, -0.47),
            (0.08, -0.24),
            (-0.08, -0.12),
            (-0.1, 0),
        ],
    ),
}

GROUP_DTYPE = CategoricalDType(list(GROUPS))


def download(folder: Path) -> tuple[Path, dict[str, Path]]:
    """Download the groups and convert them, unless the files are already there.

    Args:
        folder: Where to write the converted files. The download is not kept.

    Returns:
        The path of the tracks, and for each behavior the path of its annotated
        intervals. Their categories are ``none`` and the name of the behavior.

    Raises:
        OSError: If the server does not send single parts of the file.
        ValueError: If a group has another checksum.
    """
    tracks = folder / "flies_tracks.arrow"
    annotations = {name: folder / f"flies_{name}.arrow" for name in BEHAVIORS}
    if not all(path.exists() for path in (tracks, *annotations.values())):
        folder.mkdir(parents=True, exist_ok=True)
        _convert({group: _read_group(group) for group in GROUPS}, tracks, annotations)
    return tracks, annotations


def _read_group(group: str) -> dict[str, np.ndarray]:
    """Download the keypoints, the labels and the ids of the flies of one group."""
    start, stop, sha256 = GROUPS[group]
    checksum = hashlib.sha256()

    def rows(array_start: int, index: int, dtype: type[np.generic]) -> np.ndarray:
        size = np.dtype(dtype).itemsize * N_FLIES
        first = array_start + (index * N_TIMESTAMPS + start) * size
        last = first + (stop - start) * size - 1
        with urlopen(Request(URL, headers={"Range": f"bytes={first}-{last}"})) as reply:
            if reply.status != 206:  # Partial Content
                raise OSError(f"the server does not send single parts of {URL}")
            data = reply.read()
        checksum.update(data)
        return np.frombuffer(data, dtype).reshape(stop - start, N_FLIES)

    arrays = {"ids": rows(IDS_START, 0, np.int64)}
    arrays["keypoints"] = np.stack(
        [
            np.stack([rows(X_START, 2 * k + axis, np.float32) for axis in (0, 1)], -1)
            for k in KEYPOINTS.values()
        ],
        axis=-2,
    )
    for behavior, index in BEHAVIORS.items():
        arrays[behavior] = rows(LABELS_START, index, np.float64)
    if checksum.hexdigest() != sha256:
        found = checksum.hexdigest()
        raise ValueError(f"{group} has the checksum {found} in place of {sha256}")
    return arrays


def _convert(
    groups: dict[str, dict[str, np.ndarray]],
    tracks: Path,
    annotations: dict[str, Path],
) -> None:
    """Write the tracks of all flies, and the annotated intervals of each behavior."""
    schema = (
        Schema()
        .column("keypoints", float, (len(KEYPOINTS), 2))
        .column("fly", int, None)
        .with_identity_key("fly")
        .column("group", GROUP_DTYPE, None)
        .with_group_key("group")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    for behavior in BEHAVIORS:
        dtype = CategoricalDType(["unlabeled", "none", behavior])
        schema = schema.column(behavior, dtype, None)

    n_rows = sum(int((arrays["ids"] >= 0).sum()) for arrays in groups.values())
    buffers = {name: schema.buffer(name, n_rows) for name in schema.keys()}
    for group, arrays in groups.items():
        # The id is -1 where a column of the arrays does not have a fly.
        for fly in np.unique(arrays["ids"][arrays["ids"] >= 0]):
            times, columns = np.nonzero(arrays["ids"] == fly)
            buffers["keypoints"].extend(
                arrays["keypoints"][times, columns].astype(np.float64)
            )
            buffers["timestamp"].extend(times.astype(np.float64))
            buffers["fly"].fill_repeating(int(fly), count=len(times))
            buffers["group"].fill_repeating(GROUP_DTYPE.encode(group), count=len(times))
            for behavior in BEHAVIORS:
                # NaN is unlabeled, 0 is another behavior or none, 1 is the behavior.
                labels = np.nan_to_num(arrays[behavior][times, columns] + 1, nan=0)
                buffers[behavior].extend(labels.astype(np.uint8))

    labels = {name: buffers.pop(name).into_column() for name in annotations}
    store = DataStore(schema)
    for name, buffer in buffers.items():
        store = store.with_column(name, buffer.into_column())
    store.to_file(tracks)

    for name, column in labels.items():
        store = store.with_column(name, column)
    dataset = Dataset.from_view(
        TimestampedView(store.as_view(), schema), element_type="individual"
    )
    for name, path in annotations.items():
        table = extract_observations(dataset, column=name, exclude=["unlabeled"])
        table.to_file(path)
