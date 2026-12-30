"""HTTP server for the frontend, the data and the videos."""

# FastAPI calls the functions in `create_app`.
# pyright: reportUnusedFunction=false

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Annotated, Literal, TypedDict, override

import numpy as np
import uvicorn
from fastapi import Body, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, JsonValue, TypeAdapter
from starlette.types import Receive, Scope, Send

from ._clips import Clip, ClipRequest, Clips, Sources
from ._errors import EXPLAINED_ERRORS, explain
from ._files import file_id
from ._observations import (
    READ_ONLY_COLUMNS,
    Change,
    ColumnKind,
    History,
    Observations,
    Value,
)
from ._project import (
    VIDEO_SUFFIXES,
    Project,
    ProjectChanges,
    list_videos,
    match_videos,
)
from ._session import Session, StaleTableError, UnsavedEditsError
from ._tables import ColumnData
from ._tracks import Id
from ._video import Video, VideoSequence
from ._view import ViewState

STATIC = Path(__file__).parent / "static"
MISSING_PAGE = (
    "the review interface is not built. In a clone of vassi, run "
    "`pip install nodejs-wheel`, `npm --prefix frontend ci` and "
    "`npm --prefix frontend run build`. Then install vassi from the clone again. See "
    "https://vassi.readthedocs.io/en/latest/build_from_source.html#build-of-the-review-interface"
)
# Writes the edits of a row as in the answers, with `null` for a missing number.
EDITS = TypeAdapter(list[Change])
# Upper limit of one response with a part of a video. A proxy may keep a whole response
# in memory.
MAX_RANGE_BYTES = 1024 * 1024
RANGE = re.compile(r"bytes=(\d*)-(\d*)")
# Time for running answers after the server was interrupted, in seconds.
SHUTDOWN_TIMEOUT = 1


class VideoState(TypedDict):
    """Properties of the video of a group that the player needs.

    ``files`` contains an id for each of its files. A file with other content has
    another one.
    """

    width: int
    height: int
    rate: float
    files: list[str]


class GroupState(TypedDict):
    """One group with its individuals and its video.

    ``tracks`` contains the id of a file for each coordinate column, see `TrackFile`.
    The individuals are tracked from ``first`` to ``last``.
    """

    id: Id
    individuals: list[Id]
    first: int | None
    last: int | None
    tracks: dict[str, str]
    video: VideoState | None


class TableInfo(TypedDict):
    """A table, and whether it has changes that were not saved.

    ``id`` changes with the numbers of the rows. ``converted`` is true if the
    boundaries were times, which are timestamps now. ``backup`` is the time of unsaved
    changes from another session.
    """

    id: str
    edited: bool
    converted: bool
    backup: datetime | None


class State(TypedDict):
    """Everything the frontend needs besides tables, tracks and videos."""

    project: Project
    folder: str
    video_suffixes: list[str]
    groups: list[GroupState]
    keypoints: dict[str, int]
    tables: dict[str, TableInfo]
    view: ViewState | None


class ColumnState(ColumnData):
    """One column of a table, and whether its values can be changed."""

    editable: bool


class TableState(TypedDict):
    """Columns of a table and the edits of its rows.

    After a change, only what is different.
    """

    columns: list[ColumnState]
    history: History
    deleted: list[int]
    edited: bool


class ClipState(TypedDict):
    """Progress of a clip in frames."""

    id: str
    done: int
    total: int
    state: Literal["running", "finished", "failed"]
    error: str | None


class Entry(TypedDict):
    """One entry of a folder."""

    name: str
    path: str
    folder: bool


class Folder(TypedDict):
    """Content of a folder."""

    path: str
    parent: str
    entries: list[Entry]


class Cell(BaseModel):
    """A new value in a table."""

    row: int
    column: str
    value: Value


class Revert(BaseModel):
    """The number of edits of a row that are not taken back.

    ``shown`` are the edits that the page shows.
    """

    keep: int = Field(ge=0)
    shown: list[dict[str, JsonValue]]


class NewColumn(BaseModel):
    """A column to add to a table."""

    name: str
    kind: ColumnKind


class Label(BaseModel):
    """A label of a column."""

    column: str
    label: str


class Target(BaseModel):
    """Path of a file or folder."""

    path: Path


class Consent(BaseModel):
    """The tables whose unsaved edits the user gives up."""

    discard: list[str] = []


class OfferedBackup(Consent):
    """The time of the unsaved edits that the page offers."""

    shown: datetime


class FileChanges(Consent):
    """Changes of the open project."""

    changes: ProjectChanges


class ProjectFile(Consent):
    """Path of a project file to open."""

    path: Path


class VideoResponse(FileResponse):
    """A video file that is sent in parts of limited size."""

    @override
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        size = Path(self.path).stat().st_size
        headers = [
            (name, limit_range(value, size) if name == b"range" else value)
            for name, value in scope["headers"]
        ]
        await super().__call__({**scope, "headers": headers}, receive, send)


def page_script() -> Path:
    """The script of the page. It is missing if vassi was installed without it."""
    script = STATIC / "review.js"
    if not script.is_file():
        raise FileNotFoundError(MISSING_PAGE)
    return script


def parse_range(value: str, size: int) -> tuple[int, int] | None:
    """First and last byte of a range, or ``None`` if the file does not contain it."""
    match = RANGE.fullmatch(value.strip())
    if match is None or not (match[1] or match[2]):
        return None
    first = int(match[1]) if match[1] else max(0, size - int(match[2]))
    last = min(int(match[2]), size - 1) if match[1] and match[2] else size - 1
    return (first, last) if first <= last else None


def limit_range(value: bytes, size: int) -> bytes:
    """Shorten a requested range to the size limit.

    The browser requests the rest later.
    """
    requested = parse_range(value.decode("latin-1"), size)
    if requested is None:
        return value
    first, last = requested
    return f"bytes={first}-{min(last, first + MAX_RANGE_BYTES - 1)}".encode()


def video_state(video: VideoSequence) -> VideoState:
    """Properties of a video."""
    return VideoState(
        width=video.width,
        height=video.height,
        rate=float(video.rate),
        files=[file.id for file in video.videos],
    )


def group_state(session: Session, group: Id) -> GroupState:
    """Individuals, tracked range and video of a group."""
    tracks = session.tracks.groups[group] if session.tracks else {}
    files = session.tracks.files if session.tracks else {}
    video = session.video(group)
    return GroupState(
        id=group,
        individuals=list(tracks),
        first=min((track.first for track in tracks.values()), default=None),
        last=max((track.last for track in tracks.values()), default=None),
        tracks={
            file.column: name for name, file in files.items() if file.group == group
        },
        video=None if video is None else video_state(video),
    )


def session_state(session: Session) -> State:
    """State of the session for the frontend."""
    return State(
        project=session.project,
        folder=str(Path.cwd()),
        video_suffixes=list(VIDEO_SUFFIXES),
        groups=[group_state(session, group) for group in session.group_ids()],
        keypoints=session.tracks.keypoints() if session.tracks else {},
        tables={
            name: TableInfo(
                id=session.table_id(name),
                edited=table.edited,
                converted=session.is_converted(name),
                backup=session.backup_time(name),
            )
            for name, table in session.tables.items()
        },
        view=session.view(),
    )


def is_text(name: str) -> bool:
    """Whether a file name is valid Unicode, which JSON needs."""
    return os.fsencode(name).decode(errors="replace") == name


def list_folder(path: Path) -> Folder:
    """Folders and files in a folder, without hidden ones."""
    path = path.expanduser().resolve()
    entries = [
        Entry(name=entry.name, path=str(entry), folder=entry.is_dir())
        for entry in path.iterdir()
        if not entry.name.startswith(".") and is_text(entry.name)
    ]
    entries.sort(key=lambda entry: (not entry["folder"], entry["name"].lower()))
    return Folder(path=str(path), parent=str(path.parent), entries=entries)


def column_state(column: ColumnData) -> ColumnState:
    """The state of a column."""
    return ColumnState(**column, editable=column["key"] not in READ_ONLY_COLUMNS)


def table_state(table: Observations) -> TableState:
    """The state of a whole table."""
    return TableState(
        columns=[column_state(column) for column in table.columns()],
        history=table.history,
        deleted=sorted(table.deleted),
        edited=table.edited,
    )


def table_change(
    table: Observations, columns: list[str], row: int | None = None
) -> TableState:
    """The state of a table with only the given columns and the history of one row."""
    return TableState(
        columns=[column_state(table.column(key)) for key in columns],
        history={} if row is None else {row: table.history.get(row, [])},
        deleted=sorted(table.deleted),
        edited=table.edited,
    )


def clip_state(clip: Clip) -> ClipState:
    """Progress of a clip."""
    return ClipState(
        id=clip.id,
        done=len(clip.times),
        total=clip.total,
        state=clip.state,
        error=clip.error,
    )


def array_response(
    values: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
) -> Response:
    """The numbers of an array without a header."""
    return Response(values.tobytes(), media_type="application/octet-stream")


def create_app(session: Session, clips: Clips) -> FastAPI:
    """The application of one widget."""
    app = FastAPI(openapi_url=None)
    lock = Lock()

    def _explain(_: Request, error: Exception) -> JSONResponse:
        content: dict[str, object] = {"detail": explain(error)}
        if isinstance(error, UnsavedEditsError):
            content["tables"] = error.tables
        conflict = isinstance(error, StaleTableError | UnsavedEditsError)
        return JSONResponse(content, status_code=409 if conflict else 422)

    for error_type in EXPLAINED_ERRORS:
        app.add_exception_handler(error_type, _explain)

    def find_video(video_id: str) -> Video:
        if video_id not in session.videos:
            raise ValueError("this video is not open anymore")
        video = session.videos[video_id]
        if file_id(video.path) != video_id:
            raise ValueError(f"{video.path.name} has changed. Choose the video again")
        return video

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state() -> State:
        return session_state(session)

    @app.patch("/api/project")
    def change_project(files: FileChanges) -> State:
        with lock:
            project = files.changes.apply(session.project, session.tables)
            session.open(project, files.discard)
            return session_state(session)

    @app.post("/api/project/load")
    def load_project(file: ProjectFile) -> State:
        with lock:
            session.open(Project.from_file(file.path), file.discard)
            return session_state(session)

    @app.post("/api/project/save")
    def save_project(target: Target) -> None:
        session.project.to_file(target.path)

    @app.put("/api/project/settings")
    def save_settings(settings: dict[str, JsonValue]) -> None:
        session.project.settings = settings

    @app.get("/api/files")
    def files(path: Path) -> Folder:
        return list_folder(path)

    @app.get("/api/videos/match")
    def match(path: Path) -> dict[str, list[Path]]:
        return match_videos(map(str, session.group_ids()), list_videos(path))

    @app.get("/api/tables/{table_id}")
    def table(table_id: str) -> TableState:
        return table_state(session.tables[session.table_name(table_id)])

    @app.patch("/api/tables/{table_id}")
    def edit(table_id: str, cell: Cell) -> TableState:
        with lock:
            name = session.table_name(table_id)
            session.change(
                name, lambda table: table.set_value(cell.row, cell.column, cell.value)
            )
            return table_change(session.tables[name], [cell.column], cell.row)

    @app.post("/api/tables/{table_id}/rows/{row}/revert")
    def revert(table_id: str, row: int, revert: Revert) -> TableState:
        with lock:
            name = session.table_name(table_id)
            edits = session.tables[name].history.get(row, [])
            # JavaScript only has floats. It rounds very long whole numbers.
            known = json.loads(EDITS.dump_json(edits), parse_int=float)
            if known != json.loads(json.dumps(revert.shown), parse_int=float):
                raise StaleTableError(
                    "the edits of this row have changed in another view"
                )
            columns = session.change(name, lambda table: table.revert(row, revert.keep))
            return table_change(session.tables[name], columns, row)

    @app.put("/api/tables/{table_id}/rows/{row}/deleted")
    def delete_row(
        table_id: str, row: int, deleted: Annotated[bool, Body()]
    ) -> TableState:
        with lock:
            name = session.table_name(table_id)
            session.change(name, lambda table: table.set_deleted(row, deleted=deleted))
            return table_change(session.tables[name], [], row)

    @app.post("/api/tables/{table_id}/columns")
    def add_column(table_id: str, column: NewColumn) -> TableState:
        with lock:
            name = session.table_name(table_id)
            session.change(
                name, lambda table: table.add_column(column.name, column.kind)
            )
            return table_change(session.tables[name], [column.name])

    @app.post("/api/tables/{table_id}/labels/remove")
    def remove_label(table_id: str, unused: Label) -> TableState:
        with lock:
            name = session.table_name(table_id)
            session.change(
                name, lambda table: table.remove_label(unused.column, unused.label)
            )
            return table_change(session.tables[name], [unused.column])

    @app.post("/api/tables/{table_id}/backup/restore")
    def restore_backup(table_id: str, backup: OfferedBackup) -> TableState:
        with lock:
            name = session.table_name(table_id)
            session.restore_backup(name, backup.shown, backup.discard)
            return table_state(session.tables[name])

    @app.delete("/api/tables/{table_id}/backup")
    def discard_backup(table_id: str, shown: datetime) -> State:
        with lock:
            session.discard_backup(session.table_name(table_id), shown)
            return session_state(session)

    @app.post("/api/tables/{table_id}/save")
    def save_table(table_id: str, target: Target) -> State:
        with lock:
            session.save_table(session.table_name(table_id), target.path)
            return session_state(session)

    @app.get("/api/tracks/{file}")
    def tracks(file: str, header: Annotated[str, Header(alias="range")]) -> Response:
        tracks = session.track_file(file)
        requested = parse_range(header, tracks.size)
        if requested is None:
            raise HTTPException(
                416, headers={"Content-Range": f"bytes */{tracks.size}"}
            )
        first, last = requested
        headers = {"Content-Range": f"bytes {first}-{last}/{tracks.size}"}
        return Response(
            tracks.read(first, last), 206, headers, "application/octet-stream"
        )

    @app.get("/api/videos/{video_id}/times")
    def times(video_id: str) -> Response:
        return array_response(find_video(video_id).times.astype("<f8"))

    @app.get("/api/videos/{video_id}/file")
    def video(video_id: str) -> VideoResponse:
        return VideoResponse(find_video(video_id).path)

    @app.post("/api/clips")
    def start_clip(request: ClipRequest) -> ClipState:
        overlay = request.overlay
        tracks = None
        if overlay and any(span.colors for span in overlay.spans):
            tracks = session.track_window(
                request.group, overlay.column, request.first, request.last
            )
        return clip_state(
            clips.start(request, Sources(session.video(request.group), tracks))
        )

    @app.get("/api/clips/{clip_id}")
    def clip(clip_id: str) -> ClipState:
        return clip_state(clips[clip_id])

    @app.delete("/api/clips/{clip_id}")
    def cancel_clip(clip_id: str) -> None:
        clips.cancel(clip_id)

    @app.get("/api/clips/{clip_id}/times")
    def clip_times(clip_id: str) -> Response:
        return array_response(np.asarray(clips[clip_id].times, dtype="<f8"))

    @app.get("/api/clips/{clip_id}/file")
    def clip_file(clip_id: str, name: str | None = None) -> VideoResponse:
        return VideoResponse(clips[clip_id].path, filename=name)

    app.mount("/static", StaticFiles(directory=STATIC, check_dir=False))
    return app


class Server:
    """A server on this machine for any number of widgets.

    The path of a widget is a random token. Without it, other users of the machine only
    see that the port is in use.
    """

    def __init__(self, port: int = 0) -> None:
        self._root: FastAPI = FastAPI(openapi_url=None)
        self._clips: dict[str, Clips] = {}
        self._links: dict[str, str] = {}
        self._root.add_api_route("/open/{link}", self._follow)
        self._socket: socket.socket = socket.create_server(("127.0.0.1", port))
        self.port: int = self._socket.getsockname()[1]
        config = uvicorn.Config(
            self._root, log_level="warning", timeout_graceful_shutdown=SHUTDOWN_TIMEOUT
        )
        self._server: uvicorn.Server = uvicorn.Server(config)

    def add(self, session: Session) -> str:
        """Serve a session and return its path."""
        path = f"/{secrets.token_urlsafe(16)}"
        self._clips[path] = Clips()
        self._root.mount(path, create_app(session, self._clips[path]))
        return f"{path}/"

    def link(self, path: str) -> str:
        """Another path that leads to the given one, but only once.

        Other users of the machine can see the address with which a browser is started.
        """
        link = secrets.token_urlsafe(16)
        self._links[link] = path
        return f"/open/{link}"

    def _follow(self, link: str) -> RedirectResponse:
        path = self._links.pop(link, None)
        if path is None:
            raise HTTPException(404, "This link was used before.")
        return RedirectResponse(path)

    def remove(self, path: str) -> None:
        """Stop serving a session, and delete its clips."""
        path = path.rstrip("/")
        routes = self._root.router.routes
        routes[:] = [route for route in routes if getattr(route, "path", None) != path]
        self._clips.pop(path).close()

    def run(self) -> None:
        """Serve until the process is interrupted."""
        self._server.run(sockets=[self._socket])

    def stop(self) -> None:
        """Let `run` return after the running answers. A signal handler can call it."""
        self._server.should_exit = True

    def start(self) -> None:
        """Serve in a background thread."""
        Thread(target=self.run, daemon=True, name="vassi-review").start()
        wait_until(lambda: self._server.started)


def wait_until(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    """Wait for a condition and raise an error if it is not met in time."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("the server did not start")
        time.sleep(0.01)
