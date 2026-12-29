"""Add a note to an error, and warn the caller of this package."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def noted(note: str) -> Iterator[None]:
    """Add ``note`` to an error that the block raises."""
    try:
        yield
    except Exception as error:
        error.add_note(note)
        raise


def warn_caller(message: str) -> None:
    """Give a warning that names the line outside of this package."""
    warnings.warn(message, skip_file_prefixes=(str(Path(__file__).parent),))
