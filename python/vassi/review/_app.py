"""The page of ``vassi review``, which runs until the command is stopped."""

from __future__ import annotations

import sys
import webbrowser
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from signal import SIG_IGN, Signals, getsignal, signal
from threading import Timer
from types import FrameType

from ._errors import EXPLAINED_ERRORS, explain
from ._server import Server, page_script
from ._session import build_session


def run(
    project: Path | None = None,
    *,
    tracks: Path | None = None,
    observations: Sequence[Path] = (),
    videos: Path | None = None,
    table: str | None = None,
    filters: Sequence[str] = (),
    sort: Sequence[str] = (),
    port: int = 0,
    browser: bool = True,
) -> int:
    """Start the server, open the page and return the exit code of the command."""
    files = {file.stem: file for file in observations}
    try:
        _ = page_script()
        if len(files) < len(observations):
            raise ValueError("two files with observations have the same name")
        session = build_session(project, tracks, files, videos)
        if table is not None or filters or sort:
            session.start_with_texts(table, filters, sort)
        server = Server(port)
    except EXPLAINED_ERRORS as error:
        print(f"vassi review: {explain(error)}", file=sys.stderr)
        return 2
    address, path = f"http://127.0.0.1:{server.port}", server.add(session)
    print(f"vassi review: {address}{path}\nPress Ctrl+C to stop.", flush=True)
    if browser:
        Timer(0.5, webbrowser.open, [address + server.link(path)]).start()

    def stop(_signal: int, _frame: FrameType | None) -> None:
        server.stop()

    # A normal exit deletes the temporary files. A closed terminal sends SIGHUP, which
    # `nohup` ignores. Ctrl+Break on Windows sends SIGBREAK.
    for name in {"SIGTERM", "SIGHUP", "SIGBREAK"} & set(Signals.__members__):
        if getsignal(Signals[name]) is not SIG_IGN:
            _ = signal(Signals[name], stop)
    with suppress(KeyboardInterrupt):
        server.run()
    return 0
