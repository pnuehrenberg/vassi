"""Every function that takes a path accepts a ``Path`` and a ``str``."""

import re
from pathlib import Path

import pytest

from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema


@pytest.mark.parametrize("path_type", [Path, str])
def test_path_types(
    path_type: type[Path] | type[str], trajectory_store: DataStore, tmp_path: Path
):
    path = tmp_path / "store.arrow"
    trajectory_store.to_file(path)
    assert Schema.from_file(path_type(path)) == Schema.from_store(trajectory_store)

    missing = path_type(tmp_path / "missing" / "store.arrow")
    with pytest.raises(OSError, match=re.escape(f"'{missing}'")):
        _ = Schema.from_file(missing)
