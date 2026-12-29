"""Tracks of a vassi dataset, by group and window of timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from secrets import token_hex

import numpy as np
from numpy.typing import NDArray

from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import extract_observations
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

from ._tables import with_columns

Id = int | str


@dataclass(frozen=True)
class Track:
    """Trajectory of one individual, in pieces that can overlap.

    A dyad only has the timestamps that both of its individuals share. In a dataset of
    dyads, the trajectory of an individual is therefore spread over its dyads.
    """

    pieces: list[QuantizedTrajectoryView]

    @property
    def first(self) -> int:
        """First tracked timestamp."""
        return min(piece.start_timestamp for piece in self.pieces)

    @property
    def last(self) -> int:
        """Last tracked timestamp."""
        return max(piece.end_timestamp for piece in self.pieces)

    def window(self, key: str, first: int, last: int) -> NDArray[np.float32]:
        """Keypoints from ``first`` to ``last``, both included, ``NaN`` if missing.

        The shape is ``(timestamps, keypoints, 2)``.
        """
        count = keypoint_columns(self.pieces[0])[key]
        window = np.full((last - first + 1, count, 2), np.nan, dtype=np.float32)
        for piece in self.pieces:
            start, stop = (
                max(first, piece.start_timestamp),
                min(last, piece.end_timestamp),
            )
            if start <= stop:
                values = piece.slice_window(start, stop).column(key)
                window[start - first : stop - first + 1] = values.reshape(-1, count, 2)
        return window


def keypoint_columns(trajectory: QuantizedTrajectoryView) -> dict[str, int]:
    """Columns with x and y coordinates, and the number of keypoints in each."""
    counts: dict[str, int] = {}
    for key in trajectory.keys():
        values = trajectory.slice(0, 1).column(key)
        if values.dtype == np.float64 and values.ndim > 1 and values.shape[-1] == 2:
            counts[key] = values.shape[1] if values.ndim == 3 else 1
    return counts


def group_tracks(group: Group) -> dict[Id, Track]:
    """Track of every individual of a group, in ascending order of the ids."""
    pieces: dict[Id, dict[tuple[int, int], QuantizedTrajectoryView]] = {}

    def add(individual: Id, piece: QuantizedTrajectoryView) -> None:
        if len(piece) > 0:
            span = (piece.start_timestamp, piece.end_timestamp)
            pieces.setdefault(individual, {})[span] = piece

    for key, element in group:
        if isinstance(key, tuple) and isinstance(element, Dyad):
            add(key[0], element.trajectory)
            add(key[1], element.trajectory_other)
        elif not isinstance(key, tuple):
            add(key, element.trajectory)
    ordered = sorted(
        pieces, key=lambda individual: (isinstance(individual, str), individual)
    )
    return {
        individual: Track(list(pieces[individual].values())) for individual in ordered
    }


@dataclass(frozen=True)
class TrackFile:
    """Keypoints of all individuals of a group as the content of a file.

    It contains 32-bit numbers in the shape ``(timestamps, individuals, keypoints, 2)``,
    from the first tracked timestamp to the last.
    """

    group: Id
    column: str
    tracks: list[Track]

    @cached_property
    def first(self) -> int:
        """First timestamp at which an individual is tracked."""
        return min(track.first for track in self.tracks)

    @cached_property
    def last(self) -> int:
        """Last timestamp at which an individual is tracked."""
        return max(track.last for track in self.tracks)

    def _window(self, first: int, last: int) -> NDArray[np.float32]:
        windows = [track.window(self.column, first, last) for track in self.tracks]
        return np.stack(windows, axis=1).astype("<f4")

    @cached_property
    def _step(self) -> int:
        """Number of bytes for each timestamp."""
        return self._window(self.first, self.first).nbytes

    @property
    def size(self) -> int:
        """Number of bytes."""
        return (self.last - self.first + 1) * self._step

    def read(self, first: int, last: int) -> bytes:
        """The bytes from ``first`` to ``last``, both included."""
        start, stop = first // self._step, last // self._step
        content = self._window(self.first + start, self.first + stop).tobytes()
        return content[first - start * self._step : last + 1 - start * self._step]


@dataclass(frozen=True)
class Tracks:
    """A dataset with direct access to the track of each individual by group."""

    dataset: Dataset
    groups: dict[Id, dict[Id, Track]]

    @cached_property
    def files(self) -> dict[str, TrackFile]:
        """A file for each group and coordinate column.

        Its name is only used for these tracks.
        """
        return {
            token_hex(8): TrackFile(group, column, list(tracks.values()))
            for group, tracks in self.groups.items()
            for column in self.keypoints()
            if tracks
        }

    @staticmethod
    def from_dataset(dataset: Dataset, individuals: Dataset | None = None) -> Tracks:
        """Collect the tracks, from a dataset of individuals if it is given."""
        source = dataset if individuals is None else individuals
        return Tracks(dataset, {key: group_tracks(group) for key, group in source})

    @staticmethod
    def from_file(path: Path) -> Tracks:
        """Read an Arrow file.

        Its labels are those of dyads if every group has two individuals.

        With more individuals, the file does not name the dyad of a label.
        """
        individuals = Dataset.from_file(path, element_type="individual")
        if any(len(group.individuals) != 2 for _, group in individuals):
            return Tracks.from_dataset(individuals)
        return Tracks.from_dataset(
            Dataset.from_file(path, element_type="dyad"), individuals
        )

    def _example(self) -> QuantizedTrajectoryView | None:
        """Any trajectory. All trajectories of a dataset have the same columns."""
        for tracks in self.groups.values():
            for track in tracks.values():
                return track.pieces[0]
        return None

    def keypoints(self) -> dict[str, int]:
        """Coordinate columns with their number of keypoints."""
        example = self._example()
        return {} if example is None else keypoint_columns(example)

    def window(self, group: Id, key: str, first: int, last: int) -> NDArray[np.float32]:
        """Keypoints of a whole group from ``first`` to ``last``, both included.

        The shape is ``(individuals, timestamps, keypoints, 2)``.
        """
        return np.stack(
            [track.window(key, first, last) for track in self.groups[group].values()]
        )

    def label_tables(self) -> dict[str, QuantizedIntervalTable]:
        """One table of intervals for each column of the tracks that contains labels."""
        example = self._example()
        if example is None:
            return {}
        schema = example.schema
        return {
            key: extract_observations(self.dataset, column=key)
            for key in example.keys()
            if key not in (schema.group_key, schema.identity_key)
            and isinstance(schema.dtype_for(key), CategoricalDType)
        }

    def to_timestamps(self, table: IntervalTable) -> QuantizedIntervalTable:
        """Convert boundaries in the time unit of the tracks to timestamps."""
        dtype = table.dtype_for("group")
        ids = table.column("group").astype(np.int64)
        if isinstance(dtype, CategoricalDType):
            ids = np.asarray(dtype.categories, dtype=np.str_)[ids]
        ids = ids.astype(np.str_)
        groups = {str(group): tracks for group, tracks in self.groups.items() if tracks}
        start = table.start.astype(np.float64)
        stop = table.stop.astype(np.float64)
        for group in np.unique(ids).tolist():
            if group not in groups:
                raise ValueError(f"the tracks do not contain the group {group}")
            transform = next(iter(groups[group].values())).pieces[0].timestamp_transform
            if transform is not None:
                rows = ids == group
                start[rows] = (start[rows] - transform.offset) * transform.scale
                stop[rows] = (stop[rows] - transform.offset) * transform.scale
        rounded = with_columns(
            table, {"start": np.round(start), "stop": np.round(stop)}
        )
        return rounded.quantize(1)[0]
