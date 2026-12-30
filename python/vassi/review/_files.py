"""Identity, version and text of files."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def file_id(path: Path) -> str:
    """Name for the current content of a file. A replaced file gets another one."""
    status = path.stat()
    content = f"{path}|{status.st_mtime_ns}|{status.st_size}"
    return sha256(content.encode()).hexdigest()[:16]


def read_text(path: Path) -> str:
    """Read a text file in UTF-8, with or without a byte order mark."""
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{path.name} is not a text file in UTF-8. Save it with this encoding"
        ) from error


def same_file(one: Path, other: Path) -> bool:
    """Whether two paths lead to the same file, also through links."""
    return one.resolve() == other.resolve()
