import tempfile
from pathlib import Path

import numpy as np

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import CategoricalDType, DType
from vassi.columnar_store.store import ColumnBuffer, DataStore


def test_full_workflow():
    """Schema → DataStore → save → load → view → slice → column access."""
    schema = (
        Schema().column("x", DType.float64(), None).column("y", DType.int64(), None)
    )
    store = (
        DataStore(schema)
        .with_column("x", np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        .with_column("y", np.array([10, 20, 30, 40, 50], dtype=np.int64))
    )

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.arrow"
        store.to_file(path)
        loaded = DataStore.from_file(path)

        view = loaded.as_view().slice(1, 4)
        x = view.column("x")
        np.testing.assert_array_equal(x, [2.0, 3.0, 4.0])
        assert not x.flags.writeable


def test_column_buffer_workflow():
    """ColumnBuffer → extend → into_column → DataStore → verify."""
    buf = ColumnBuffer(DType.float64(), (6,))
    buf.extend(np.array([1.0, 2.0, 3.0]))
    buf.extend(np.array([4.0, 5.0, 6.0]))
    col = buf.into_column()

    schema = Schema().column("x", DType.float64(), None)
    store = DataStore(schema).with_column("x", col)
    np.testing.assert_array_equal(store.column("x"), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_categorical_roundtrip():
    """CategoricalDType encode → store → view → decode."""
    cat = CategoricalDType(["cat", "dog", "bird"])
    labels = np.array(["dog", "cat", "bird", "dog"])
    codes = cat.encode_array(labels)

    schema = Schema().column("animal", DType.categorical(["cat", "dog", "bird"]), None)
    store = DataStore(schema).with_column("animal", codes)

    result_codes = store.as_view().column("animal").astype(np.uint8)
    result_labels = cat.decode_array(result_codes)
    np.testing.assert_array_equal(result_labels, ["dog", "cat", "bird", "dog"])


def test_partition_by_sorted_workflow():
    """Build store → sort → partition_by_sorted → verify groups."""
    schema = (
        Schema().column("x", DType.float64(), None).column("g", DType.int64(), None)
    )
    store = (
        DataStore(schema)
        .with_column("x", np.array([10.0, 20.0, 30.0, 40.0]))
        .with_column("g", np.array([2, 1, 2, 1], dtype=np.int64))
    )

    view = store.as_view()
    # Sort by group using numpy
    order = np.argsort(view.column("g"))
    sorted_view = view.select_indices(order)

    groups = sorted_view.partition_by_sorted(["g"])
    assert len(groups) == 2
    assert groups[0][0] == [1]  # group 1 first (sorted)
    assert groups[1][0] == [2]

    # Verify group 1 has the right x values
    g1_view = groups[0][1]
    g1_x = g1_view.column("x")
    np.testing.assert_array_equal(sorted(g1_x), [20.0, 40.0])
