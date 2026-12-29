"""Every function that takes a path accepts a ``Path`` and a ``str``."""

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from vassi.columnar_store import Schema
from vassi.columnar_store.store import ColumnBuffer, DataStore

# Each function with the name of the file or directory that it uses.
CALLS: list[tuple[str, Callable[[DataStore, Path | str], object]]] = [
    ("store.arrow", lambda store, path: store.to_file(path)),
    ("store.arrow", lambda _, path: DataStore.from_file(path)),
    ("store.arrow", lambda _, path: Schema.from_file(path)),
    (
        "scratch",
        lambda store, path: store.with_mmap_policy(0, scratch_dir=path).buffer(float),
    ),
    (
        "scratch",
        lambda store, path: store.schema.buffer(
            "x", 3, mmap_threshold=0, scratch_dir=path
        ),
    ),
    (
        "scratch",
        lambda _, path: ColumnBuffer(float, (3,), mmap_threshold=0, scratch_dir=path),
    ),
]


@pytest.mark.parametrize("path_type", [Path, str])
@pytest.mark.parametrize(
    ("name", "call"),
    CALLS,
    ids=[
        "DataStore.to_file",
        "DataStore.from_file",
        "Schema.from_file",
        "DataStore.with_mmap_policy",
        "Schema.buffer",
        "ColumnBuffer",
    ],
)
def test_path_types(
    name: str,
    call: Callable[[DataStore, Path | str], object],
    path_type: type[Path] | type[str],
    scalar_store: DataStore,
    tmp_path: Path,
):
    scalar_store.to_file(tmp_path / "store.arrow")
    (tmp_path / "scratch").mkdir()
    _ = call(scalar_store, path_type(tmp_path / name))

    missing = path_type(tmp_path / "missing" / name)
    with pytest.raises(OSError, match=re.escape(f"'{missing}'")):
        _ = call(scalar_store, missing)
