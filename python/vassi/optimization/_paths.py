"""The paths that a caller passes, and the path of a temporary journal."""

from __future__ import annotations

import sys
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory


def file_path(argument: str, value: Path | str) -> Path:
    """Return ``value`` as a path, or raise an error if it is an empty string.

    ``Path("")`` is the current directory. An error on opening it would name
    a directory that the caller did not pass.

    Args:
        argument: Name of the argument, for the error message.
        value: The path that the caller passed.

    Raises:
        FileNotFoundError: If ``value`` is an empty string.
    """
    if value == "":
        msg = f"{argument} is an empty string. Pass a path."
        raise FileNotFoundError(msg)
    return Path(value)


@contextmanager
def temporary_journal() -> Generator[Path]:
    """Yield the path of a journal in a temporary folder, which is deleted at the end.

    After an error in one rank, the workers of another one can still run. They could
    create files in the folder during the deletion, and the deletion would fail. The
    folder therefore gets another name first, and a worker fails at its next access to
    the journal.

    Windows refuses both while a worker has the journal open. The folder then stays, and
    the caller sees the error of the worker.
    """
    with TemporaryDirectory(
        prefix="optuna_study_", ignore_cleanup_errors=sys.platform == "win32"
    ) as root:
        folder = Path(root, "journal")
        folder.mkdir()
        try:
            yield folder / "study.log"
        finally:
            with suppress(PermissionError):
                _ = folder.rename(folder.with_name("deleted"))
