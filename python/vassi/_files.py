"""Files that are written completely or not at all."""

from __future__ import annotations

import errno
import os
from contextlib import suppress
from pathlib import Path
from secrets import token_hex
from shutil import copymode


def write_file(path: Path, text: str) -> None:
    """Write a text under another name, and then rename the file.

    It has the same permissions as the file that it replaces. After an error, the old
    file is unchanged. A file without write access is not replaced.
    """
    target = path.resolve()
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    unfinished = target.with_name(f".{target.name}.{token_hex(4)}")
    try:
        if target.exists():
            # Other users cannot read the new content before the permissions are set.
            unfinished.touch(0o600)
        _ = unfinished.write_text(text, encoding="utf-8")
        if target.exists():
            # Some drives, for example with exFAT, do not have permissions.
            with suppress(PermissionError):
                copymode(target, unfinished)
        _ = unfinished.replace(target)
    finally:
        unfinished.unlink(missing_ok=True)
