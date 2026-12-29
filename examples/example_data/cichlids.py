"""Prepare three groups of the social cichlids dataset for vassi."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema

from ._download import fetch

# The release of vassi with the two files
RELEASE = "https://github.com/pnuehrenberg/vassi/releases/download/example-data"
CHECKSUMS = {
    "cichlids_tracks.npz": (
        "c2554f588036852ab3a42314e6bbf9453615f3dcd9e6601da3213592fec8cd97"
    ),
    "cichlids_annotations.csv": (
        "ccecd99df14adb68effe33755592786257c499b6611620b348ebac620532dedb"
    ),
}

GROUP_DTYPE = CategoricalDType(["A", "B", "C"])
CATEGORY_DTYPE = CategoricalDType(
    [
        "none",
        "approach",
        "chase",
        "dart_bite",
        "frontal_display",
        "lateral_display",
        "quiver",
    ]
)

COLORS = {
    "none": "#DDDDDD",
    "approach": "#66C2A5",
    "chase": "#B84D3D",
    "dart_bite": "#FC8D62",
    "frontal_display": "#4C6688",
    "lateral_display": "#8DA0CB",
    "quiver": "#EEA5CC",
}

# The drawing of a fish, see `figures.Animal`. The keypoints are at their median
# positions in the tracks, in pixels from the center.
POSE = {"head": (34, 0), "center": (0, 0), "tail": (-35, 0)}
LABELS = {"head": (34, -19.8), "center": (0, -19.8), "tail": (-35, -19.8)}
BODY = ["head", "center", "tail"]
LINES = [BODY]
SHAPES = {
    "tail fin": (
        BODY,
        0.25,
        [(-31, 0), (-32, -1.9), (-40, -1.8), (-48, -1.1), (-50, 0)],
    ),
    "pectoral fins": (
        BODY,
        0.25,
        [(18, -4), (15, -9), (10, -14.5), (3, -14.5), (3, -9), (10, -4)],
    ),
    "body": (
        BODY,
        0.5,
        [
            (42, 0),
            (41, -3),
            (34, -5.8),
            (22, -7.6),
            (6, -7.2),
            (-16, -4.6),
            (-32, -2.4),
            (-37, -1.6),
            (-38, 0),
        ],
    ),
    "eyes": (
        BODY,
        0.85,
        [(33.5, -3.2), (34, -6), (29, -7.2), (26.5, -5.4), (28.5, -3.4)],
    ),
    **{
        f"stripe at {x}": (
            BODY,
            0.7,
            [(x + 1.2, 0), (x + 1.2, -y), (x, -y - 0.6), (x - 1.2, -y), (x - 1.2, 0)],
        )
        for x, y in [
            (18, 5.6),
            (11, 5.9),
            (4, 5.6),
            (-3, 4.9),
            (-10, 4.1),
            (-17, 3.1),
            (-24, 2.2),
        ]
    },
}


def download(folder: Path) -> tuple[Path, Path]:
    """Download the data and convert them, unless the converted files are already there.

    Args:
        folder: Where to write the downloaded and the converted files.

    Returns:
        The path of the tracks and the path of the annotations.
    """
    tracks = folder / "cichlids_tracks.arrow"
    annotations = folder / "cichlids_annotations.arrow"
    if not tracks.exists():
        _write_tracks(_fetch_file(folder, "cichlids_tracks.npz"), tracks)
    if not annotations.exists():
        _write_annotations(_fetch_file(folder, "cichlids_annotations.csv"), annotations)
    return tracks, annotations


def _fetch_file(folder: Path, name: str) -> Path:
    """Download one file of the release."""
    return fetch(f"{RELEASE}/{name}", folder / name, CHECKSUMS[name])


def _categorical_column(dtype: CategoricalDType, labels: np.ndarray) -> Column:
    """Convert an array of labels to a column."""
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(labels))
    return buffer.into_column()


def _write_tracks(source: Path, path: Path) -> None:
    """Write the keypoints of all fish, with one row per fish and timestamp."""
    schema = (
        Schema()
        .column("keypoints", float, (3, 2))
        .column("fish", int, None)
        .with_identity_key("fish")
        .column("group", GROUP_DTYPE, None)
        .with_group_key("group")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    with np.load(source) as arrays:
        store = (
            DataStore(schema)
            .with_column("keypoints", arrays["pose"].astype(np.float64))
            .with_column("fish", arrays["individual"].astype(np.int64))
            .with_column("group", _categorical_column(GROUP_DTYPE, arrays["group"]))
            .with_column("timestamp", arrays["timestamp"].astype(np.float64))
        )
    store.to_file(path)


def _write_annotations(source: Path, path: Path) -> None:
    """Write the annotated intervals, whose stops are inclusive in the source too."""
    table = pl.read_csv(source)
    (
        QuantizedIntervalTable(table["start"].to_numpy(), table["stop"].to_numpy())
        .with_column(
            "group", _categorical_column(GROUP_DTYPE, table["group"].to_numpy())
        )
        .with_column("actor", table["actor"].to_numpy())
        .with_column("recipient", table["recipient"].to_numpy())
        .with_column(
            "category",
            _categorical_column(CATEGORY_DTYPE, table["category"].to_numpy()),
        )
        .to_file(path)
    )
