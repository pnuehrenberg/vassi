"""Identity and version of files."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


def file_id(path: Path) -> str:
    """Name for the current content of a file. A replaced file gets another one."""
    status = path.stat()
    content = f"{path}|{status.st_mtime_ns}|{status.st_size}"
    return sha256(content.encode()).hexdigest()[:16]


def same_file(one: Path, other: Path) -> bool:
    """Whether two paths lead to the same file, also through links."""
    return one.resolve() == other.resolve()
