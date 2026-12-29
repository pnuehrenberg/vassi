import numpy as np

from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


def test_full_workflow(simple_table: QuantizedIntervalTable) -> None:
    """sort -> check -> merge -> densify -> aggregate."""
    sorted_t = simple_table.sort()
    sorted_t.check()
    merged = sorted_t.merge()
    dense = merged.densify()
    bouts, with_ids = dense.aggregate(max_gap=5)
    assert len(bouts) > 0
    assert len(with_ids) == len(dense)


def test_quantize_roundtrip():
    """Float -> quantize -> dequantize preserves structure."""
    ft = IntervalTable(
        np.array([0.0, 0.5, 1.0]),
        np.array([0.25, 0.75, 1.25]),
    )
    qt, factor = ft.quantize()
    rt = qt.dequantize(factor)
    np.testing.assert_array_almost_equal(rt.start, ft.start)
    np.testing.assert_array_almost_equal(rt.stop, ft.stop)


def test_columnar_store_interop():
    """An IntervalTable can be read as a CollectionView."""
    from vassi.columnar_store.view import CollectionView

    t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
    v = t.as_view()
    assert isinstance(v, CollectionView)
    t2 = QuantizedIntervalTable.from_view(v)
    assert len(t2) == 2
