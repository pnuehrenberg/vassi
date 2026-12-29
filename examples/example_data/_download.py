"""Download one file and check its content."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from urllib.request import Request, urlopen


def fetch(url: str, path: Path, sha256: str) -> Path:
    """Download a file, unless it is already there.

    Args:
        url: Address of the file.
        path: Where to write it. Missing folders are created.
        sha256: The SHA-256 checksum of the complete file.

    Returns:
        ``path``.

    Raises:
        ValueError: If the downloaded file has another checksum. It is deleted then.
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # A stopped download leaves only this file, and the next call starts again.
    partial = path.with_name(f"{path.name}.part")
    # Some servers refuse the default name that Python sends.
    request = Request(url, headers={"User-Agent": "example-data-download/1.0"})
    with urlopen(request, timeout=60) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    with partial.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != sha256:
        partial.unlink()
        raise ValueError(f"{url} is incomplete or has changed. Its checksum is {found}")
    return partial.rename(path)
