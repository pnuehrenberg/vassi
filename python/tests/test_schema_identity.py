"""The two classes with the name ``Schema`` are different.

``vassi.trajectory.Schema`` is a subclass of ``vassi.columnar_store.Schema``. Both are
in the compiled module, where one could replace the other.
"""

from __future__ import annotations

from vassi.columnar_store import Schema as ColumnarStoreSchema
from vassi.trajectory import Schema as TrajectorySchema


def test_schema_classes_are_distinct() -> None:
    assert ColumnarStoreSchema is not TrajectorySchema


def test_trajectory_schema_is_subclass() -> None:
    assert issubclass(TrajectorySchema, ColumnarStoreSchema)
    assert not issubclass(ColumnarStoreSchema, TrajectorySchema)


def test_columnar_store_schema_public_method_count() -> None:
    public = sorted(m for m in dir(ColumnarStoreSchema) if not m.startswith("_"))
    expected = [
        "buffer",
        "column",
        "dtype_for",
        "from_file",
        "is_superset_of",
        "keys",
        "select_keys",
        "shape_for",
    ]
    assert public == expected


def test_trajectory_schema_public_method_count() -> None:
    public = sorted(m for m in dir(TrajectorySchema) if not m.startswith("_"))
    expected = [
        "buffer",
        "column",
        "dtype_for",
        "extra_metadata",
        "from_file",
        "from_store",
        "from_store_schema",
        "group_key",
        "identity_key",
        "is_superset_of",
        "keys",
        "select_keys",
        "shape_for",
        "timestamp_key",
        "timestep",
        "validate_timestamps",
        "with_group_key",
        "with_identity_key",
        "with_timestamp_key",
        "with_timestep",
    ]
    assert public == expected


def test_columnar_store_schema_lacks_trajectory_members() -> None:
    for name in (
        "with_timestamp_key",
        "with_identity_key",
        "with_group_key",
        "with_timestep",
        "validate_timestamps",
        "from_store",
        "from_store_schema",
        "timestamp_key",
        "identity_key",
        "group_key",
        "timestep",
        "extra_metadata",
    ):
        assert not hasattr(ColumnarStoreSchema, name), name
