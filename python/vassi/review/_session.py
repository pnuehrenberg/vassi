"""State of one widget: the project, its data and the edits."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from secrets import token_hex

import numpy as np
from numpy.typing import NDArray

from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

from ._backup import Backup, UnsavedEdits
from ._files import file_id, same_file
from ._observations import Observations
from ._project import Project, list_videos, match_videos
from ._tables import Table, read_table, write_table
from ._tracks import Id, TrackFile, Tracks
from ._video import Video, VideoSequence
from ._view import (
    Direction,
    Selection,
    View,
    ViewState,
    create_view,
    parse_filters,
    parse_sort,
    view_state,
)

logger = logging.getLogger(__name__)

VideoFiles = Path | str | Sequence[Path | str]


class StaleTableError(ValueError):
    """A view of the page shows rows or edits that have changed in another view."""


class UnsavedEditsError(ValueError):
    """An action would drop edits that are not saved to a file."""

    def __init__(self, tables: list[str]) -> None:
        super().__init__(f"the unsaved edits of {', '.join(tables)} would be lost")
        self.tables: list[str] = tables


def dataset_tables(dataset: Dataset) -> dict[str, QuantizedIntervalTable]:
    """The tables of annotations and predictions that a dataset contains."""
    if isinstance(dataset, AnnotatedPredictedDataset):
        return {
            "annotations": dataset.annotations_with_predicted_category(),
            "predictions": dataset.predictions_with_true_category(),
        }
    if isinstance(dataset, AnnotatedDataset):
        return {"annotations": dataset.annotations}
    if isinstance(dataset, PredictedDataset):
        return {"predictions": dataset.predictions}
    return {}


def track_tables(tracks: Tracks | None) -> dict[str, QuantizedIntervalTable]:
    """The tables that come with the tracks."""
    if tracks is None:
        return {}
    return {**tracks.label_tables(), **dataset_tables(tracks.dataset)}


def same_source(one: Path | Table, other: Path | Table) -> bool:
    """Whether two tables are the same file or the same object."""
    return one is other or (
        isinstance(one, Path) and isinstance(other, Path) and same_file(one, other)
    )


@dataclass(frozen=True, eq=False)
class LoadedTable:
    """Observations with their origin.

    ``version`` is the version of the file that was read. ``tracks`` is set if they were
    needed to read the table. ``id`` changes with the numbers of the rows.
    """

    source: Path | Table
    version: str | None
    tracks: Tracks | None
    observations: Observations
    backup: Backup
    id: str = field(default_factory=lambda: token_hex(8))

    def is_current(self) -> bool:
        """Whether the file still has the content that was read."""
        return not isinstance(self.source, Path) or file_id(self.source) == self.version

    @property
    def converted(self) -> bool:
        """Whether the boundaries were times."""
        return self.tracks is not None


def load_table(source: Path | Table, tracks: Tracks | None) -> LoadedTable:
    """Read a table. Boundaries with fractions are times and become timestamps.

    Whole numbers are timestamps, as for `Dataset.with_annotations`.
    """
    version = file_id(source) if isinstance(source, Path) else None
    table = read_table(source) if isinstance(source, Path) else source
    if isinstance(table, IntervalTable):
        with suppress(ValueError):
            table = table.quantize(1)[0]
    if isinstance(table, QuantizedIntervalTable):
        return LoadedTable(source, version, None, Observations(table), Backup(table))
    if tracks is None:
        raise ValueError(
            "start and stop are not whole numbers, open the tracks to convert them"
        )
    timestamps = tracks.to_timestamps(table)
    return LoadedTable(
        source, version, tracks, Observations(timestamps), Backup(timestamps)
    )


class Session:
    """Data of one widget.

    ``dataset`` and ``tables`` are given from Python. The files of the project replace a
    dataset, and tables of the same name.
    """

    def __init__(
        self, project: Project, dataset: Dataset | None, tables: Mapping[str, Table]
    ) -> None:
        self._given_tables: dict[str, Table] = dict(tables)
        self._given_tracks: Tracks | None = (
            None if dataset is None else Tracks.from_dataset(dataset)
        )
        self.project: Project = Project()
        self.tracks: Tracks | None = self._given_tracks
        self._tracks_version: str | None = None
        self._track_tables: dict[str, QuantizedIntervalTable] = track_tables(
            self.tracks
        )
        self._loaded: dict[str, LoadedTable] = {}
        self.videos: dict[str, Video] = {}
        self._sequences: dict[str, VideoSequence] = {}
        self._view: View | None = None
        self.open(project)

    def open(self, project: Project, discard: Collection[str] = ()) -> None:
        """Load the files of a project.

        A file is read again if its path or its content is different. Different content
        alone does not replace unsaved edits. After an error, everything stays as it
        was.

        Raises:
            UnsavedEditsError: If a table with unsaved edits would be closed or
                replaced that ``discard`` does not name.
        """
        tracks, tables_of_tracks = self.tracks, self._track_tables
        tracks_version = file_id(project.tracks) if project.tracks else None
        edited = any(table.observations.edited for table in self._loaded.values())
        if project.tracks != self.project.tracks or (
            tracks_version != self._tracks_version and not edited
        ):
            tracks = (
                Tracks.from_file(project.tracks)
                if project.tracks
                else self._given_tracks
            )
            tables_of_tracks = track_tables(tracks)

        sources = {**tables_of_tracks, **self._given_tables, **project.observations}
        loaded: dict[str, LoadedTable] = {}
        for name, source in sources.items():
            known = self._loaded.get(name)
            if (
                known
                and same_source(known.source, source)
                and (known.tracks is None or known.tracks is tracks)
                and (known.observations.edited or known.is_current())
            ):
                loaded[name] = known
                continue
            try:
                loaded[name] = load_table(source, tracks)
            except (LookupError, TypeError, ValueError) as error:
                raise ValueError(f"{name}: {error}") from error
        closed = [
            name
            for name, table in self._loaded.items()
            if loaded.get(name) is not table
        ]
        self._check_edits(closed, discard)

        with ThreadPoolExecutor() as pool:
            files = {file for parts in project.videos.values() for file in parts}
            opened = dict(zip(files, pool.map(self._open_video, files), strict=True))
        videos = {video.id: video for video in opened.values()}
        sequences = {
            group: VideoSequence([opened[file] for file in parts])
            for group, parts in project.videos.items()
        }
        for name in closed:
            self._loaded[name].backup.delete()
            self._view = None
        if tracks is not self.tracks:
            self._tracks_version = tracks_version
        self.project, self.tracks, self._track_tables = (
            project,
            tracks,
            tables_of_tracks,
        )
        self._loaded, self.videos, self._sequences = loaded, videos, sequences

    def _check_edits(self, names: Collection[str], discard: Collection[str]) -> None:
        """Raise an error if edits would be lost that ``discard`` does not name."""
        lost = [
            name
            for name in names
            if self._loaded[name].observations.edited and name not in discard
        ]
        if lost:
            raise UnsavedEditsError(lost)

    def _open_video(self, file: Path) -> Video:
        return self.videos.get(file_id(file)) or Video(file)

    def table_id(self, name: str) -> str:
        """Name for a table with its current rows."""
        return self._loaded[name].id

    def table_name(self, table_id: str) -> str:
        """The table with an id.

        A view that shows other rows would change the wrong ones.
        """
        for name, table in self._loaded.items():
            if table.id == table_id:
                return name
        raise StaleTableError("the rows of this table have changed in another view")

    def save_table(self, name: str, path: Path) -> None:
        """Write a table to a file, which belongs to the project from then on."""
        table = self._loaded[name]
        observations = table.observations
        if same_source(table.source, path) and path.exists() and not table.is_current():
            raise ValueError(
                f"{path.name} has changed since it was opened. "
                + "Save the table to another file"
            )
        write_table(observations.remaining(), path)
        # If the file cannot be read, the rows keep their numbers and their edits.
        saved = replace(load_table(path, self.tracks), observations=observations)
        renumbered = bool(observations.deleted)
        # A page that reads the state now must not get the old rows with the new id.
        observations.mark_saved()
        self._loaded[name] = saved if renumbered else replace(saved, id=table.id)
        table.backup.delete()
        files = {**self.project.observations, name: path}
        self.project = self.project.model_copy(update={"observations": files})

    def change[Result](
        self, name: str, action: Callable[[Observations], Result]
    ) -> Result:
        """Edit a table, and write a backup of its edits."""
        table = self._loaded[name]
        result = action(table.observations)
        _ = table.backup.update(table.observations)
        return result

    def backup_time(self, name: str) -> datetime | None:
        """Time of unsaved edits from another session."""
        edits = self._newest_backup(name)
        return edits and edits.time

    def _newest_backup(self, name: str) -> UnsavedEdits | None:
        """The last edits from another session.

        Equal tables of this session have the same key, but the edits of one are not
        offered in the other.
        """
        own = {table.backup.path for table in self._loaded.values()}
        return self._loaded[name].backup.newest(own)

    def _offered_backup(self, name: str, time: datetime | None) -> UnsavedEdits:
        """The last edits from another session, if they are still those of ``time``."""
        edits = self._newest_backup(name)
        if edits is None or edits.time != time:
            raise StaleTableError("the offered edits have changed in another view")
        return edits

    def restore_backup(
        self, name: str, time: datetime | None, discard: Collection[str] = ()
    ) -> None:
        """Replace the edits of a table by those from another session.

        ``time`` is the `backup_time` that the user has seen.

        Raises:
            StaleTableError: If there are other edits now, or none.
            UnsavedEditsError: If the table has edits, and ``discard`` does not name it.
        """
        table = self._loaded[name]
        edits = self._offered_backup(name, time)
        self._check_edits([name], discard)
        saved = load_table(table.source, self.tracks)
        if saved.backup.key != table.backup.key:
            raise ValueError("the file of this table has changed since it was opened")
        saved.observations.restore(edits.snapshot)
        self._loaded[name] = replace(saved, backup=table.backup, id=table.id)
        if table.backup.update(saved.observations):
            edits.discard()

    def discard_backup(self, name: str, time: datetime | None) -> None:
        """Delete the unsaved edits from another session, see `restore_backup`."""
        self._offered_backup(name, time).discard()

    @property
    def tables(self) -> dict[str, Observations]:
        """The observations by the name of their table."""
        return {name: table.observations for name, table in self._loaded.items()}

    def is_converted(self, name: str) -> bool:
        """Whether the boundaries of the opened table were times."""
        return self._loaded[name].converted

    def _choose_table(self, name: str | None) -> str:
        """The name of an open table. The default is the first one."""
        names = list(self.tables)
        if not names:
            raise ValueError("open a table to choose, filter or sort it")
        if name is not None and name not in names:
            raise ValueError(
                f"the table {name} is not open. The tables are {', '.join(names)}"
            )
        return names[0] if name is None else name

    def start_with(
        self,
        table: str | None,
        filters: Mapping[str, Selection],
        sort: Mapping[str, Direction],
    ) -> None:
        """Choose the table, the filters and the order with which the page opens.

        They apply until other tables are opened.
        """
        name = self._choose_table(table)
        self._view = create_view(name, self.tables[name].table, filters, sort)

    def start_with_texts(
        self, table: str | None, filters: Sequence[str], sort: Sequence[str]
    ) -> None:
        """The same as `start_with`, with the texts of the command."""
        name = self._choose_table(table)
        selections = parse_filters(name, self.tables[name].table, filters)
        self.start_with(name, selections, parse_sort(sort))

    def view(self) -> ViewState | None:
        """The table, the filters and the order with which the page opens."""
        view = self._view
        return view and view_state(view, self.tables[view.table].table)

    def group_ids(self) -> list[Id]:
        """Groups of the tracks, or of the observations if there are no tracks."""
        if self.tracks is not None:
            return list(self.tracks.groups)
        ids: list[Id] = []
        for observations in self.tables.values():
            ids += [group for group in observations.unique("group") if group not in ids]
        return ids

    def video(self, group: Id) -> VideoSequence | None:
        """Video of a group."""
        return self._sequences.get(str(group))

    def track_file(self, name: str) -> TrackFile:
        """Tracks of one group."""
        if self.tracks is None or name not in self.tracks.files:
            raise ValueError("these tracks are not open anymore")
        return self.tracks.files[name]

    def track_window(
        self, group: str, column: str, first: int, last: int
    ) -> NDArray[np.float32]:
        """Keypoints of a group, see `Tracks.window`."""
        ids = {str(key): key for key in self.tracks.groups} if self.tracks else {}
        if self.tracks is None or group not in ids:
            raise ValueError(f"the tracks do not contain the group {group}")
        return self.tracks.window(ids[group], column, first, last)


def build_session(
    project: Path | str | None,
    tracks: Dataset | Path | str | None,
    observations: Mapping[str, Table | Path | str] | Table | Path | str | None,
    videos: Mapping[int | str, VideoFiles] | Path | str | None,
) -> Session:
    """Combine a project file with the given data."""
    files = Project() if project is None else Project.from_file(Path(project))
    dataset = tracks if isinstance(tracks, Dataset) else None
    if isinstance(tracks, Path | str):
        files.tracks = Path(tracks).resolve()
    elif tracks is not None and dataset is None:
        raise TypeError(
            f"{type(tracks).__name__} given for tracks, expected a Dataset or a file"
        )
    if observations is None:
        observations = {}
    elif isinstance(observations, Path | str):
        observations = {Path(observations).stem: observations}
    elif not isinstance(observations, Mapping):
        observations = {"observations": observations}
    tables: dict[str, Table] = {}
    for name, source in observations.items():
        if isinstance(source, Path | str):
            files.observations[name] = Path(source).resolve()
        else:
            tables[name] = source
    if isinstance(videos, Mapping):
        for group, parts in videos.items():
            paths = [parts] if isinstance(parts, Path | str) else parts
            files.videos[str(group)] = [Path(part).resolve() for part in paths]
    session = Session(files, dataset, tables)
    if isinstance(videos, Path | str):
        folder = Path(videos).resolve()
        matches = match_videos(map(str, session.group_ids()), list_videos(folder))
        if not matches:
            logger.warning("no video in %s has the name of a group", folder)
        session.open(files.model_copy(update={"videos": files.videos | matches}))
    return session
