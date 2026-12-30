"""Symbolic links, which not every user of Windows can create."""

from __future__ import annotations

import errno
from pathlib import Path

import pytest

# Windows allows links to administrators, and to others in its developer mode.
_NO_PRIVILEGE = 1314


def require_links(folder: Path) -> None:
    """Skip the test if the system does not allow symbolic links in this folder."""
    link = folder / "link-of-the-check"
    try:
        link.symlink_to("missing")
    except OSError as error:
        number: object = getattr(error, "winerror", None)
        if error.errno == errno.EPERM or number == _NO_PRIVILEGE:
            pytest.skip("the system does not allow this user to create symbolic links")
        raise
    link.unlink()
