"""Write the tracks of all sessions to a file from which vassi builds a dataset.

The scripts for the files of SLEAP and DeepLabCut import this one.
"""

from collections.abc import Callable, Collection, Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema

# The name of a rat, the numbers of the frames, and the poses in the shape
# (frames, keypoints, 2). A missing keypoint is NaN.
type Track = tuple[str, NDArray[np.int64], NDArray[np.float64]]


def write_tracks(
    read: Callable[[str, list[str]], Iterable[Track]],
    files: dict[str, str],
    rats: list[str],
    absent: dict[str, list[str]],
    store_file: str,
) -> None:
    """Read the file of each session with ``read(file, rats)``, and write the tracks."""
    tracks: list[tuple[str, str, NDArray[np.int64], NDArray[np.float64]]] = []
    for session, file in files.items():
        present = [rat for rat in rats if rat not in absent.get(session, [])]
        for rat, frames, poses in read(file, present):
            # Leave out the frames in which the rat was not detected. vassi fills them.
            detected = np.isfinite(poses).any(axis=(1, 2))
            if not detected.any():
                raise ValueError(f"{rat} is not detected in {session}")
            frames, rows = np.unique(frames[detected], return_index=True)
            if len(rows) != detected.sum():
                raise ValueError(f"{rat} has several poses for a frame of {session}")
            poses = poses[detected][rows]
            fill_keypoints(frames, poses)
            tracks.append((session, rat, frames, poses))

    rat_dtype = CategoricalDType(rats)
    session_dtype = CategoricalDType(list(files))
    schema = (
        Schema()
        .column("keypoints", float, tracks[0][3].shape[1:])
        .column("rat_id", rat_dtype, None)
        .with_identity_key("rat_id")
        .column("session", session_dtype, None)
        .with_group_key("session")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    sessions, names, frames, poses = zip(*tracks, strict=True)
    # the table has one row for each frame of each track
    n_rows = [len(numbers) for numbers in frames]
    session_codes = session_dtype.encode_array(np.array(sessions))
    rat_codes = rat_dtype.encode_array(np.array(names))
    store = (
        DataStore(schema)
        .with_column("keypoints", np.concatenate(poses))
        .with_column("rat_id", np.repeat(rat_codes, n_rows))
        .with_column("session", np.repeat(session_codes, n_rows))
        .with_column("timestamp", np.concatenate(frames).astype(np.float64))
    )
    store.to_file(Path(store_file))


def check_names(file: str, names: Iterable[object], found: Collection[object]) -> None:
    """Raise an error if the file lacks one of the names."""
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError(f"{file} does not have {missing}. It has {list(found)}")


def fill_keypoints(frames: NDArray[np.int64], poses: NDArray[np.float64]) -> None:
    """Interpolate the missing keypoints over time.

    At the start and the end, they get the nearest detected position.
    """
    for keypoint, axis in np.ndindex(poses.shape[1:]):
        values = poses[:, keypoint, axis]
        missing = np.isnan(values)
        if not missing.all():
            values[missing] = np.interp(
                frames[missing], frames[~missing], values[~missing]
            )
