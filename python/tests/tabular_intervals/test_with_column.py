import numpy as np
import pytest

from tests._columns import as_record_field
from tests.tabular_intervals.conftest import BoundValues
from vassi.columnar_store import DTypeError
from vassi.tabular_intervals import QuantizedIntervalTable


class TestWithColumn:
    def test_add_int_column(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t2 = t.with_column("score", np.array([1, 2], dtype=np.int64))
        np.testing.assert_array_equal(t2.column("score"), [1, 2])

    def test_add_float_column(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        t2 = t.with_column("weight", np.array([0.5, 1.5]))
        np.testing.assert_array_almost_equal(t2.column("weight"), [0.5, 1.5])

    def test_add_column_object(self):
        """Accepts a pre-built Column from columnar_store."""
        from vassi.columnar_store.dtype import DType
        from vassi.columnar_store.store import ColumnBuffer

        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        dtype = DType.categorical(["a", "b"])
        buf = ColumnBuffer(dtype, (2,))
        buf.append(0)
        buf.append(1)
        col = buf.into_column()
        t2 = t.with_column("cat", col)
        # Categorical columns return uint8 codes
        np.testing.assert_array_equal(t2.column("cat"), [0, 1])

    @pytest.mark.parametrize("base", [np.arange(4.0), np.arange(4)])
    def test_copies_an_array(self, base: BoundValues):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        data = base[1:3]
        t2 = t.with_column("score", data)
        assert data.flags.writeable
        base[:] = 9
        assert t2.column("score").tolist() == [1, 2]

    @pytest.mark.parametrize(
        "data",
        [
            np.arange(4.0)[::2],
            np.array([2.0, 0.0])[::-1],
            as_record_field(np.array([0.0, 2.0])),
        ],
        ids=["strided", "reversed", "unaligned"],
    )
    def test_accepts_every_memory_layout(self, data: BoundValues):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        assert t.with_column("score", data).column("score").tolist() == [0, 2]

    def test_rejects_a_second_dimension(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        with pytest.raises(DTypeError, match=r"^column 'score' has shape \(2, 3\); "):
            _ = t.with_column("score", np.ones((2, 3)))

    def test_rejects_unsupported_dtype(self):
        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        with pytest.raises(
            TypeError,
            match=(
                r"^data for column 'bad' must be an array of dtype float64 or "
                r"int64, or a Column object, got a 1-D array of dtype float32; "
                r"categorical \(uint8\) data must be passed as a Column object "
                r"with explicit labels$"
            ),
        ):
            _ = t.with_column("bad", np.array([1, 2], dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_rejects_raw_categorical_codes(self):
        import pytest

        t = QuantizedIntervalTable(np.array([0, 10]), np.array([5, 15]))
        with pytest.raises(
            TypeError,
            match=(
                r"^data for column 'cat' must be an array of dtype float64 or "
                r"int64, or a Column object, got a 1-D array of dtype uint8; "
                r"categorical \(uint8\) data must be passed as a Column object "
                r"with explicit labels$"
            ),
        ):
            _ = t.with_column("cat", np.array([0, 1], dtype=np.uint8))  # pyright: ignore[reportArgumentType]
