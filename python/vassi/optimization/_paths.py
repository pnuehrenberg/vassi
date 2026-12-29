"""The paths that a caller passes, and the path of a temporary journal."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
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

    After an error in one worker, another one can still run. It could create files in
    the folder during the deletion, and the deletion would fail. The folder therefore
    gets another name first, and the worker fails at its next access to the journal.
    """
    with TemporaryDirectory(prefix="optuna_study_") as root:
        folder = Path(root, "journal")
        folder.mkdir()
        try:
            yield folder / "study.log"
        finally:
            _ = folder.rename(folder.with_name("deleted"))
