"""Files that are written completely or not at all."""

from __future__ import annotations

from pathlib import Path

from vassi.core import write_text


def write_file(path: Path, text: str) -> None:
    """Create or replace a text file in UTF-8.

    :meth:`~vassi.columnar_store.store.DataStore.to_file` describes the replacement.

    Raises:
        OSError: If the file cannot be written. An existing file does not change.
    """
    write_text(path, text)
