"""Backups of unsaved edits.

Another session can restore them if the table has not changed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from secrets import token_hex

import numpy as np

from vassi._files import write_file
from vassi.columnar_store.dtype import CategoricalDType

from ._observations import Observations, Snapshot
from ._tables import Table

logger = logging.getLogger(__name__)


def backup_folder() -> Path:
    """Folder for the backups, below the one for the state of software."""
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "vassi" / "review"


def fingerprint(table: Table) -> str:
    """Text that depends on every value of a table."""
    digest = sha256()
    for key in sorted(table.columns):
        dtype, values = table.dtype_for(key), np.ascontiguousarray(table.column(key))
        labels = dtype.categories if isinstance(dtype, CategoricalDType) else []
        digest.update(repr((key, values.dtype.str, labels)).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()[:32]


@dataclass(frozen=True)
class UnsavedEdits:
    """Edits from another session, with the time of the last one."""

    file: Path
    time: datetime
    snapshot: Snapshot

    def discard(self) -> None:
        """Delete the file. Older edits from further sessions stay."""
        self.file.unlink(missing_ok=True)


class Backup:
    """Backups of a table with the given saved content.

    Each session writes a separate file.

    ``key`` is equal for tables with the same content.
    """

    def __init__(self, saved: Table) -> None:
        self.key: str = fingerprint(saved)
        self.path: Path = backup_folder() / f"{self.key}-{token_hex(8)}.json"

    def update(self, observations: Observations) -> bool:
        """Write the unsaved edits, or delete the file if there are none.

        Edits also work without a backup. The result is false if the backup failed.
        """
        try:
            if observations.edited:
                content = observations.snapshot().model_dump_json()
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_file(self.path, content)
            else:
                self.path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("the backup of the edits failed: %s", error)
            return False
        return True

    def delete(self) -> None:
        """Delete the file of this session."""
        try:
            self.path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("the backup of the edits was not deleted: %s", error)

    def _others(self, own: Collection[Path]) -> Iterator[UnsavedEdits]:
        """Edits from other sessions, the newest first."""
        times: dict[Path, float] = {}
        for file in backup_folder().glob(f"{self.key}-*.json"):
            # Another session can delete its file at any moment.
            with suppress(FileNotFoundError):
                if file not in own:
                    times[file] = file.stat().st_mtime
        for file in sorted(times, key=lambda file: times[file], reverse=True):
            try:
                snapshot = Snapshot.model_validate_json(
                    file.read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as error:
                logger.warning("the backup %s cannot be read: %s", file, error)
            else:
                yield UnsavedEdits(
                    file, datetime.fromtimestamp(times[file], UTC), snapshot
                )

    def newest(self, own: Collection[Path]) -> UnsavedEdits | None:
        """The last edits from another session. ``own`` are the files of this one."""
        return next(self._others(own), None)
