import os
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests._columns import as_record_field
from tests._links import require_links
from tests._system_errors import NO_FOLDER
from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import CategoricalDType, DType, FloatDType, IntDType
from vassi.columnar_store.store import ColumnBuffer, DataStore

MOUNTS = Path("/proc/mounts")


class TestColumnBuffer:
    def test_dtype_float(self):
        buf = ColumnBuffer(float, (3,))
        assert isinstance(buf.dtype, FloatDType)

    def test_dtype_int(self):
        buf = ColumnBuffer(int, (3,))
        assert isinstance(buf.dtype, IntDType)

    def test_dtype_categorical(self):
        cat = DType.categorical(["a", "b"])
        buf = ColumnBuffer(cat, (3,))
        assert isinstance(buf.dtype, CategoricalDType)

    def test_dtype_encode_fill(self):
        """Use buf.dtype.encode() with fill_repeating."""
        cat = DType.categorical(["resident", "intruder"])
        buf = ColumnBuffer(cat, (6,))
        dtype = buf.dtype
        assert isinstance(dtype, CategoricalDType)
        buf.fill_repeating(dtype.encode("resident"), count=3)
        buf.fill_repeating(dtype.encode("intruder"), count=3)
        assert buf.remaining == 0

    def test_construct_and_shape(self):
        buf = ColumnBuffer(DType.float64(), (100,))
        assert buf.shape == (100,)
        assert buf.trailing_shape == ()

    def test_construct_nd(self):
        buf = ColumnBuffer(DType.float64(), (50, 17, 2))
        assert buf.shape == (50, 17, 2)
        assert buf.trailing_shape == (17, 2)

    def test_extend_and_remaining(self):
        buf = ColumnBuffer(DType.float64(), (6,))
        assert buf.remaining == 6
        buf.extend(np.array([1.0, 2.0, 3.0]))
        assert buf.remaining == 3

    def test_extend_by_keyword(self):
        buf = ColumnBuffer(float, (2,))
        buf.extend(chunk=np.array([1.0, 2.0]))
        assert buf.to_numpy().tolist() == [1.0, 2.0]

    def test_append_scalar(self):
        buf = ColumnBuffer(DType.float64(), (3,))
        buf.append(1.0)
        buf.append(2.0)
        buf.append(3.0)
        assert buf.remaining == 0

    def test_append_nd_row(self):
        buf = ColumnBuffer(DType.float64(), (2, 3))
        buf.append(np.array([1.0, 2.0, 3.0]))
        assert buf.remaining == 3  # 3 flattened elements remaining

    def test_to_numpy(self):
        buf = ColumnBuffer(DType.float64(), (4,))
        arr = buf.to_numpy()
        assert arr.shape == (4,)
        assert arr.flags.writeable
        arr[0] = 99.0
        assert arr[0] == 99.0

    def test_to_numpy_writes_propagate(self):
        """Writes to the numpy view must propagate to the buffer."""
        buf = ColumnBuffer(float, (3,))
        arr = buf.to_numpy()
        arr[0] = 10.0
        arr[1] = 20.0
        arr[2] = 30.0
        col = buf.into_column()
        schema = Schema().column("x", float, None)
        store = DataStore(schema).with_column("x", col)
        np.testing.assert_array_equal(store.column("x"), [10.0, 20.0, 30.0])

    def test_to_numpy_nd_writes_propagate(self):
        """Writes to N-D numpy view must propagate to the buffer."""
        buf = ColumnBuffer(float, (2, 3))
        arr = buf.to_numpy()
        arr[0] = [1.0, 2.0, 3.0]
        arr[1] = [4.0, 5.0, 6.0]
        col = buf.into_column()
        schema = Schema().column("x", float, (3,))
        store = DataStore(schema).with_column("x", col)
        result = store.column("x")
        assert result.shape == (2, 3)
        np.testing.assert_array_equal(result[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(result[1], [4.0, 5.0, 6.0])

    def test_fill_repeating(self):
        buf = ColumnBuffer(DType.float64(), (6,))
        buf.fill_repeating(np.array([1.0, 2.0]))
        assert buf.remaining == 0

    def test_fill_repeating_with_count(self):
        buf = ColumnBuffer(DType.float64(), (10,))
        buf.fill_repeating(np.array([1.0, 2.0]), count=3)
        assert buf.remaining == 4  # filled 6, 4 left

    def test_fill_repeating_scalar(self):
        buf = ColumnBuffer(float, (4,))
        buf.fill_repeating(3.14)
        assert buf.remaining == 0

    def test_fill_repeating_scalar_with_count(self):
        buf = ColumnBuffer(int, (10,))
        buf.fill_repeating(42, count=3)
        assert buf.remaining == 7

    def test_fill_repeating_with_count_in_loop(self):
        """Simulates per-sequence fill inside a loop."""
        buf = ColumnBuffer(int, (9,))
        for i in range(3):
            buf.fill_repeating(np.array([i], dtype=np.int64), count=3)
        assert buf.remaining == 0
        col = buf.into_column()

        schema = Schema().column("x", int, None)
        store = DataStore(schema).with_column("x", col)
        np.testing.assert_array_equal(store.column("x"), [0, 0, 0, 1, 1, 1, 2, 2, 2])

    def test_fill_repeating_not_divisible(self):
        buf = ColumnBuffer(DType.float64(), (5,))
        with pytest.raises(ValueError):
            buf.fill_repeating(np.array([1.0, 2.0]))

    def test_into_column(self):
        """into_column produces an opaque Column that DataStore accepts."""
        buf = ColumnBuffer(DType.float64(), (3,))
        buf.extend(np.array([1.0, 2.0, 3.0]))
        col = buf.into_column()
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", col)
        np.testing.assert_array_equal(store.column("x"), [1.0, 2.0, 3.0])

    def test_mmap_backed(self):
        buf = ColumnBuffer(DType.float64(), (1000,), mmap_threshold=1)
        arr = buf.to_numpy()
        assert arr.shape == (1000,)

    def test_mmap_with_scratch_dir(self, tmp_path: Path):
        buf = ColumnBuffer(
            DType.float64(), (1000,), mmap_threshold=1, scratch_dir=tmp_path
        )
        arr = buf.to_numpy()
        assert arr.shape == (1000,)

    # A tmpfs refuses a request beyond its size before it takes any memory.
    @pytest.mark.skipif(
        not MOUNTS.exists() or " /dev/shm tmpfs " not in MOUNTS.read_text(),
        reason="needs a tmpfs",
    )
    @pytest.mark.parametrize("setting", ["scratch_dir", "TMPDIR"])
    def test_mmap_without_enough_space(
        self, setting: str, monkeypatch: pytest.MonkeyPatch
    ):
        space = os.statvfs("/dev/shm")
        length = space.f_blocks * space.f_frsize // 8 + 1
        scratch_dir = "/dev/shm" if setting == "scratch_dir" else None
        monkeypatch.setenv("TMPDIR", "/dev/shm" if scratch_dir is None else "/unused")
        with pytest.raises(
            IOError, match=f"{length * 8} bytes in '/dev/shm' .*{setting}"
        ):
            _ = ColumnBuffer(
                float, (length,), mmap_threshold=0, scratch_dir=scratch_dir
            )


class TestUnalignedElements:
    """Every write copies the values of a field of a record array."""

    @pytest.mark.parametrize("dtype", [float, int])
    def test_append(self, dtype: type[float] | type[int]):
        row = np.array([1, 2, 3], dtype=dtype)
        buf = ColumnBuffer(dtype, (1, 3))
        buf.append(as_record_field(row))
        assert buf.to_numpy().tolist() == [[1, 2, 3]]

    @pytest.mark.parametrize("dtype", [float, int])
    def test_extend(self, dtype: type[float] | type[int]):
        rows = np.arange(6, dtype=dtype).reshape(3, 2)
        buf = ColumnBuffer(dtype, (3, 2))
        buf.extend(as_record_field(rows))
        assert buf.to_numpy().tolist() == [[0, 1], [2, 3], [4, 5]]

    @pytest.mark.parametrize("dtype", [float, int])
    def test_fill_repeating(self, dtype: type[float] | type[int]):
        buf = ColumnBuffer(dtype, (4,))
        buf.fill_repeating(as_record_field(np.array([1, 2], dtype=dtype)))
        assert buf.to_numpy().tolist() == [1, 2, 1, 2]


FORTRAN_ROWS = np.array([[0, 3], [1, 4], [2, 5]], order="F")


@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        (float, FORTRAN_ROWS.astype(np.float64)),
        (int, FORTRAN_ROWS.astype(np.int64)),
        (DType.categorical(list("abcdef")), FORTRAN_ROWS.astype(np.uint8)),
    ],
)
class TestFortranOrder:
    """Every write takes the values in the order of the axes, not of the memory."""

    def test_append(
        self, dtype: type[float] | type[int] | DType, rows: NDArray[np.float64]
    ):
        assert not rows.flags.c_contiguous
        buf = ColumnBuffer(dtype, (1, 3, 2))
        buf.append(rows)
        assert buf.to_numpy().tolist() == [rows.tolist()]

    def test_extend(
        self, dtype: type[float] | type[int] | DType, rows: NDArray[np.float64]
    ):
        buf = ColumnBuffer(dtype, (3, 2))
        buf.extend(rows)
        assert buf.to_numpy().tolist() == rows.tolist()

    def test_fill_repeating(
        self, dtype: type[float] | type[int] | DType, rows: NDArray[np.float64]
    ):
        buf = ColumnBuffer(dtype, (3, 2))
        buf.fill_repeating(rows)
        assert buf.to_numpy().tolist() == rows.tolist()


class TestColumnBufferDtypeErrors:
    """A rejected array names the buffer's element type and what arrived."""

    def test_extend_wrong_dtype(self):
        buf = ColumnBuffer(DType.float64(), (3,))
        with pytest.raises(
            TypeError,
            match=(
                r"^chunk must be an array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            buf.extend(np.array([1, 2, 3], dtype=np.int64))

    def test_extend_int_buffer_wrong_dtype(self):
        buf = ColumnBuffer(DType.int64(), (3,))
        with pytest.raises(
            TypeError,
            match=(
                r"^chunk must be an array of dtype int64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            buf.extend(np.array([1.0, 2.0, 3.0]))

    def test_extend_categorical_wrong_dtype(self):
        buf = ColumnBuffer(DType.categorical(["a", "b"]), (3,))
        with pytest.raises(
            TypeError,
            match=(
                r"^chunk must be an array of dtype uint8, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            buf.extend(np.array([0, 1, 0], dtype=np.int64))

    def test_extend_not_an_array(self):
        buf = ColumnBuffer(DType.float64(), (3,))
        with pytest.raises(
            TypeError,
            match=r"^chunk must be an array of dtype float64, got list$",
        ):
            buf.extend([1.0, 2.0, 3.0])  # pyright: ignore[reportArgumentType]

    def test_append_row_wrong_dtype(self):
        buf = ColumnBuffer(DType.float64(), (2, 3))
        with pytest.raises(
            TypeError,
            match=(
                r"^value must be an array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            buf.append(np.array([1, 2, 3], dtype=np.int64))

    def test_append_int_row_wrong_dtype(self):
        buf = ColumnBuffer(DType.int64(), (2, 3))
        with pytest.raises(
            TypeError,
            match=(
                r"^value must be an array of dtype int64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            buf.append(np.array([1.0, 2.0, 3.0]))

    def test_append_categorical_row_wrong_dtype(self):
        buf = ColumnBuffer(DType.categorical(["a", "b"]), (2, 3))
        with pytest.raises(
            TypeError,
            match=(
                r"^value must be an array of dtype uint8, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            buf.append(np.array([0, 1, 0], dtype=np.int64))

    def test_fill_repeating_int_buffer_names_the_scalar_alternative(self):
        buf = ColumnBuffer(DType.int64(), (6,))
        with pytest.raises(
            TypeError,
            match=(
                r"^pattern must be an array of dtype int64 or an int64 scalar, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            buf.fill_repeating(np.array([1.0, 2.0]))

    def test_fill_repeating_wrong_dtype_names_the_scalar_alternative(self):
        buf = ColumnBuffer(DType.float64(), (6,))
        with pytest.raises(
            TypeError,
            match=(
                r"^pattern must be an array of dtype float64 or a float64 scalar, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            buf.fill_repeating(np.array([1, 2], dtype=np.int64))

    def test_fill_repeating_categorical_wrong_dtype(self):
        buf = ColumnBuffer(DType.categorical(["a", "b"]), (6,))
        with pytest.raises(
            TypeError,
            match=(
                r"^pattern must be an array of dtype uint8 or an integer category "
                r"code, got a 1-D array of dtype float64$"
            ),
        ):
            buf.fill_repeating(np.array([0.0, 1.0]))


class TestToNumpyOwnership:
    """An array of ``to_numpy`` keeps its memory and leaves a finished store alone."""

    @pytest.mark.parametrize("mmap_threshold", [None, 0])
    def test_write_after_into_column(self, mmap_threshold: int | None):
        buf = ColumnBuffer(float, (3,), mmap_threshold=mmap_threshold)
        array = buf.to_numpy()
        tail = array[1:]
        array[:] = [1.0, 2.0, 3.0]
        store = DataStore(Schema().column("x", float, None)).with_column(
            "x", buf.into_column()
        )
        array[0] = 99.0
        tail[0] = 98.0
        assert store.column("x").tolist() == [1.0, 2.0, 3.0]
        assert array.tolist() == [99.0, 98.0, 3.0]

    def test_array_outlives_buffer_and_column(self):
        n = 200_000
        buf = ColumnBuffer(float, (n,))
        array = buf.to_numpy()
        array[:] = 7.0
        column = buf.into_column()
        del buf, column
        others = [np.full(n, 3.0) for _ in range(5)]
        assert (array == 7.0).all()
        assert len(others) == 5

    def test_column_takes_the_memory_when_no_array_is_left(self):
        buf = ColumnBuffer(float, (3,))
        array = buf.to_numpy()
        array[:] = [1.0, 2.0, 3.0]
        address = array.ctypes.data
        del array
        store = DataStore(Schema().column("x", float, None)).with_column(
            "x", buf.into_column()
        )
        assert store.column("x").ctypes.data == address

    def test_buffer_is_kept_if_the_copy_has_no_space(self, tmp_path: Path):
        require_links(tmp_path)
        folder, scratch_dir = tmp_path / "folder", tmp_path / "scratch"
        folder.mkdir()
        scratch_dir.symlink_to(folder, target_is_directory=True)
        buf = ColumnBuffer(float, (2,), mmap_threshold=0, scratch_dir=scratch_dir)
        array = buf.to_numpy()
        array[:] = [1.0, 2.0]
        scratch_dir.unlink()
        with pytest.raises(IOError, match=re.escape(NO_FOLDER)):
            _ = buf.into_column()
        scratch_dir.mkdir()
        store = DataStore(Schema().column("x", float, None)).with_column(
            "x", buf.into_column()
        )
        assert store.column("x").tolist() == [1.0, 2.0]
        with pytest.raises(ValueError, match="already been consumed"):
            _ = buf.into_column()

    @pytest.mark.parametrize("start", [0, 1])
    def test_buffer_array_as_column_data(self, start: int):
        """A store built from an array of an open buffer keeps its own values."""
        buf = ColumnBuffer(float, (3,))
        store = DataStore(Schema().column("x", float, None)).with_column(
            "x", buf.to_numpy()[start:]
        )
        buf.fill_repeating(5.0)
        assert store.column("x").tolist() == [0.0] * (3 - start)

    def test_mixed_writes(self):
        buf = ColumnBuffer(int, (3,))
        buf.append(1)
        buf.to_numpy()[2] = 3
        buf.append(2)
        assert buf.remaining == 1
        assert buf.to_numpy().tolist() == [1, 2, 3]


class TestColumnBufferShapes:
    def test_append_wrong_shape(self):
        buf = ColumnBuffer(float, (3, 2))
        with pytest.raises(
            TypeError, match=r"^value must have shape \(2,\), got \(3,\)$"
        ):
            buf.append(np.ones(3))
        assert buf.remaining == 6

    @pytest.mark.parametrize("shape", [(2, 3), (4,), (1, 2, 1)])
    def test_extend_wrong_shape(self, shape: tuple[int, ...]):
        buf = ColumnBuffer(float, (3, 2))
        with pytest.raises(TypeError, match=r"^chunk must have shape \(n, 2\), got \("):
            buf.extend(np.ones(shape))
        assert buf.remaining == 6

    def test_extend_shaped_chunk_into_scalar_buffer(self):
        buf = ColumnBuffer(float, (4,))
        with pytest.raises(TypeError, match=r"^chunk must have shape \(n,\), got"):
            buf.extend(np.ones((2, 2)))

    def test_shape_beyond_memory(self):
        with pytest.raises(ValueError, match="too large"):
            _ = ColumnBuffer(float, (2**50,))
        with pytest.raises(ValueError, match="too large"):
            _ = ColumnBuffer(float, (2**40, 2**40))

    def test_negative_sizes(self):
        with pytest.raises(ValueError, match="-1"):
            _ = ColumnBuffer(float, (-1,))
        with pytest.raises(ValueError, match="-1"):
            _ = Schema().column("x", float, None).buffer("x", -1)
        with pytest.raises(ValueError, match="-1"):
            _ = Schema().column("x", float, (2, -1))
        with pytest.raises(ValueError, match="-1"):
            _ = DataStore(Schema()).buffer(float, (2, -1))
        with pytest.raises(ValueError, match="-1"):
            ColumnBuffer(float, (3,)).fill_repeating(1.0, count=-1)

    @pytest.mark.parametrize("dtype", [float, CategoricalDType(["a", "b"])])
    def test_fill_count_beyond_capacity(self, dtype: type[float] | CategoricalDType):
        buf = ColumnBuffer(dtype, (8,))
        pattern = np.zeros(8, dtype=float if dtype is float else np.uint8)
        with pytest.raises(ValueError, match="buffer full"):
            buf.fill_repeating(pattern, count=2**61)


class TestCategoryCodes:
    """A code without a category is refused by every write."""

    @pytest.mark.parametrize("code", [2, 256, -1])
    def test_single_code(self, code: int):
        buf = ColumnBuffer(CategoricalDType(["a", "b"]), (2,))
        with pytest.raises(ValueError, match=str(code)):
            buf.append(code)
        with pytest.raises(ValueError, match=str(code)):
            buf.fill_repeating(code)
        assert buf.remaining == 2

    def test_array_of_codes(self):
        codes = np.array([0, 7], dtype=np.uint8)
        dtype = CategoricalDType(["a", "b"])
        buf = ColumnBuffer(dtype, (2,))
        with pytest.raises(ValueError, match="categorical code 7"):
            buf.extend(codes)
        with pytest.raises(ValueError, match="categorical code 7"):
            buf.fill_repeating(codes)
        assert buf.remaining == 2
        with pytest.raises(ValueError, match="categorical code 7"):
            _ = DataStore(Schema().column("c", dtype, None)).with_column("c", codes)

    def test_codes_written_through_to_numpy(self):
        buf = ColumnBuffer(CategoricalDType(["a", "b"]), (2,))
        buf.to_numpy()[:] = 7
        with pytest.raises(ValueError, match="categorical code 7"):
            _ = buf.into_column()

    def test_all_256_codes(self):
        dtype = CategoricalDType([str(i) for i in range(256)])
        buf = ColumnBuffer(dtype, (256,))
        buf.extend(np.arange(256, dtype=np.uint8))
        assert buf.remaining == 0
        _ = buf.into_column()
