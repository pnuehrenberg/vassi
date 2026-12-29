"""Folders of the repository that the tests read."""

from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).resolve().parents[2]

#: Contains the packages ``vassi`` and ``tests``. A Python process that a test starts
#: can import the tests from here.
PYTHON: Final = REPO / "python"
