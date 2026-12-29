import numpy as np
import pytest

from tests._columns import as_record_field
from tests.tabular_intervals.conftest import (
    FLOAT_TABLE_REJECTS_INT,
    FLOAT_TABLE_REJECTS_INT_STOP,
    QUANTIZED_TABLE_REJECTS_FLOAT,
    two_column_store,
)
from vassi.columnar_store.dtype import FloatDType, IntDType
from vassi.columnar_store.store import DataStore
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


@pytest.mark.parametrize("bounds", [(np.nan, 5.0), (0.0, np.nan), (5.0, 0.0)])
def test_clip_refuses_bounds_without_an_order(bounds: tuple[float, float]):
    table = IntervalTable(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    with pytest.raises(ValueError, match="invalid bounds"):
        _ = table.clip(bounds)


class TestConstruction:
    def test_new(self):
        t = IntervalTable(np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5, 2.5]))
        assert len(t) == 3

    def test_bounds_with_unaligned_elements(self):
        start, stop = np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5, 2.5])
        t = IntervalTable(as_record_field(start), as_record_field(stop))
        assert t.start.tolist() == start.tolist()
        assert t.stop.tolist() == stop.tolist()

    def test_quantized_bounds_with_unaligned_elements(self):
        start, stop = np.array([0, 10, 20]), np.array([5, 15, 25])
        t = QuantizedIntervalTable(as_record_field(start), as_record_field(stop))
        assert t.start.tolist() == start.tolist()
        assert t.stop.tolist() == stop.tolist()

    @pytest.mark.parametrize(
        ("table", "dtype"),
        [(IntervalTable, "float64"), (QuantizedIntervalTable, "int64")],
    )
    def test_rejects_bounds_without_one_axis(
        self, table: type[IntervalTable] | type[QuantizedIntervalTable], dtype: str
    ):
        bounds = np.zeros((2, 2), dtype=dtype)
        for name, start, stop in [
            ("start", bounds, bounds),
            ("stop", bounds.ravel(), bounds),
        ]:
            with pytest.raises(
                TypeError,
                match=f"^{name} must be a 1-D array of dtype {dtype}, got a 2-D array",
            ):
                _ = table(start, stop)

    def test_rejects_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            _ = IntervalTable(np.array([float("nan")]), np.array([1.0]))

    def test_from_view_rejects_nan(self, nan_start_store: DataStore):
        """A NaN boundary is rejected when a view is wrapped."""
        with pytest.raises(
            ValueError,
            match=r"^NaN value at row 0: start and stop must not be NaN$",
        ):
            _ = IntervalTable.from_view(nan_start_store.as_view())


class TestFloatOnly:
    def test_quantize_auto(self):
        t = IntervalTable(np.array([0.0, 0.5, 1.0]), np.array([0.25, 0.75, 1.25]))
        qt, factor = t.quantize()
        assert isinstance(qt, QuantizedIntervalTable)
        assert factor == pytest.approx(0.25)

    def test_quantize_explicit(self):
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        qt, factor = t.quantize(factor=0.5)
        assert isinstance(qt, QuantizedIntervalTable)
        assert factor == 0.5

    def test_repr(self):
        t = IntervalTable(np.array([0.0, 1.0]), np.array([0.5, 1.5]))
        assert "IntervalTable" in repr(t)


class TestPartitionBy:
    def _grouped(self) -> IntervalTable:
        t = IntervalTable(
            np.array([0.0, 10.0, 20.0, 30.0]),
            np.array([5.0, 15.0, 25.0, 35.0]),
        )
        return t.with_column("g", np.array([0, 0, 1, 1], dtype=np.int64))

    def test_partition_by_accepts_keys_keyword(self):
        parts = self._grouped().partition_by(keys=["g"])
        assert len(parts) == 2

    def test_partition_by_sorted_accepts_keys_keyword(self):
        parts = self._grouped().partition_by_sorted(keys=["g"])
        assert len(parts) == 2


class TestBoundaryDtypeErrors:
    """A rejected boundary array names the parameter, the dtype, and what arrived."""

    def test_start_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^start must be a 1-D array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = IntervalTable(
                np.array([0, 1], dtype=np.int64),  # pyright: ignore[reportArgumentType]
                np.array([0.5, 1.5]),
            )

    def test_stop_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^stop must be a 1-D array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = IntervalTable(
                np.array([0.0, 1.0]),
                np.array([1, 2], dtype=np.int64),  # pyright: ignore[reportArgumentType]
            )

    def test_quantized_start_wrong_dtype(self):
        with pytest.raises(
            TypeError,
            match=(
                r"^start must be a 1-D array of dtype int64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = QuantizedIntervalTable(np.array([0.0, 10.0]), np.array([5, 15]))

    def test_start_not_an_array(self):
        with pytest.raises(
            TypeError,
            match=r"^start must be a 1-D array of dtype float64, got list$",
        ):
            _ = IntervalTable([0.0, 1.0], np.array([0.5, 1.5]))  # pyright: ignore[reportArgumentType]


class TestFromViewBoundaryDtypeErrors:
    """A boundary column of the wrong element type is rejected by from_view."""

    def test_float_table_rejects_integer_bounds(self):
        view = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 20])).as_view()
        with pytest.raises(
            TypeError,
            match=f"^{FLOAT_TABLE_REJECTS_INT}$",
        ):
            _ = IntervalTable.from_view(view)

    def test_quantized_table_rejects_float_bounds(self):
        view = IntervalTable(np.array([0.0, 10.0]), np.array([5.0, 20.0])).as_view()
        with pytest.raises(
            TypeError,
            match=f"^{QUANTIZED_TABLE_REJECTS_FLOAT}$",
        ):
            _ = QuantizedIntervalTable.from_view(view)

    def test_mismatched_stop_column(self):
        """``start`` alone matching is not enough; ``stop`` is checked too."""
        store = two_column_store(
            start=(FloatDType(), np.array([0.0, 10.0])),
            stop=(IntDType(), np.array([5, 20])),
        )
        with pytest.raises(
            TypeError,
            match=f"^{FLOAT_TABLE_REJECTS_INT_STOP}$",
        ):
            _ = IntervalTable.from_view(store.as_view())
