"""Write the tracks of SLEAP to a file from which vassi builds a dataset.

https://vassi.readthedocs.io/en/latest/guides/import_sleap.html explains the script.
"""

from collections.abc import Iterable

import numpy as np
import polars as pl
from write_tracks import Track, check_names, write_tracks

# The names of the keypoints, in the order of the feature config, and of the tracks
KEYPOINTS = [
    "snout",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
    "tail_mid",
    "tail_tip",
]
RATS = ["rat_a", "rat_b", "rat_c"]
# The file of each session
FILES = {
    "session_01": "session_01.analysis.h5",
    "session_02": "session_02.analysis.h5",
}
# The rats that are not in a session, for example {"session_02": ["rat_a"]}
ABSENT: dict[str, list[str]] = {}
# The file to write
STORE = "rats.arrow"


def read(file: str, rats: list[str]) -> Iterable[Track]:
    return read_hdf5(file, rats) if file.endswith(".h5") else read_csv(file, rats)


def read_hdf5(file: str, rats: list[str]) -> Iterable[Track]:
    import h5py  # only for HDF5 files. vassi does not install it.

    with h5py.File(file) as export:
        names = [name.decode() for name in np.array(export["track_names"])]
        keypoints = [name.decode() for name in np.array(export["node_names"])]
        positions = np.array(export["tracks"])  # (tracks, 2, keypoints, frames)
        # A file of a part of the video can contain the number of its first frame.
        first_frame = int(np.array(export.get("first_frame", 0)))
    names = names or rats  # one animal without a track
    if positions.shape[:3] != (len(names), 2, len(keypoints)):
        raise ValueError(
            f"{file} has the axes {positions.shape}, not (tracks, 2, keypoints, frames)"
        )
    check_names(file, rats, names)
    check_names(file, KEYPOINTS, keypoints)
    frames = first_frame + np.arange(positions.shape[3])
    order = [keypoints.index(keypoint) for keypoint in KEYPOINTS]
    for rat in rats:
        if names.count(rat) > 1:
            raise ValueError(f"{file} has several tracks with the name {rat}")
        poses = positions[names.index(rat)].T  # (frames, keypoints, 2)
        yield rat, frames, poses[:, order].astype(np.float64)


def read_csv(file: str, rats: list[str]) -> Iterable[Track]:
    table = pl.read_csv(
        file, schema_overrides={"track": pl.String}, infer_schema_length=None
    )
    check_names(file, rats, table["track"].unique().to_list())
    parts = [column.rpartition(".") for column in table.columns]
    check_names(file, KEYPOINTS, [name for name, _, part in parts if part == "x"])
    columns = [f"{keypoint}.{axis}" for keypoint in KEYPOINTS for axis in "xy"]
    for rat in rats:
        # one row for each frame in which the rat was detected
        rows = table.filter(pl.col("track") == rat)
        coordinates = rows.select(pl.col(columns).cast(pl.Float64)).to_numpy()
        poses = coordinates.reshape(-1, len(KEYPOINTS), 2)
        yield rat, rows["frame_idx"].to_numpy(), poses


write_tracks(read, FILES, RATS, ABSENT, STORE)
